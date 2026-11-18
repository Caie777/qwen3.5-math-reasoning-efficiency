#!/usr/bin/env python3
"""Read-only frozen-fulltest audit, paired bootstrap, and atomic report.

API: compare(root=DEFAULT_ROOT, *, write=True) -> JSON-safe dict; analyze is an alias.
Only JSON, streaming adapter hashes/header shapes, and lightweight NumPy statistics
are used. No torch/transformers/model/data loading, generation, or tail repair.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

PROJECT = Path(__file__).resolve().parent
DEFAULT_ROOT = PROJECT / "outputs/research_fulltest"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from efficient_llm.training.evaluation_runner import (verification_protocol, check_evaluation_rows,
    _verification_header, _verification_prefix, _verification_state,
    _completed_verification_result)

N = 1319
SEED = 3407
REPS = 50000
PARAMETERS = {"A": 6389760, "E": 2408448, "G": 5308416}
IDENTITY_KEYS = ("config_hash", "base_identity", "tokenizer_identity", "adapter_sha256",
                 "adapter_config_sha256", "residual_sha256", "residual_metadata_sha256")
LIMITATIONS = [
    "The 95% interval is a paired nonparametric percentile bootstrap over the 1319 fixed question pairs, not independent-sample accuracy intervals.",
    "For each candidate, seed3407 and 50000 Multinomial(1319; candidate-only/N, A-only/N, remainder/N) draws exactly implement the empirical paired-difference bootstrap; both/neither are zero differences.",
    "This single-seed, fixed-protocol comparison is exploratory: the historical test has already been reused and multiple models/comparisons were considered. No confirmatory significance or generalization guarantee is established.",
    "A confidence interval containing zero does not prove equivalence, non-inferiority, or no loss. No equivalence/non-inferiority margin was preregistered; none is invented afterward.",
    "Different target sets have different parameter counts and compute costs; savings alone do not establish that excluded modules are unimportant or one method is universally superior.",
    "All models are LoRA. E is the full-attention-BLOCK historical subset (24 attention projections plus18 FFN), not a pure attention-core ablation. G is the72-FFN subset of A, not a new module placement.",
    "Cap-hit/possible-truncation is the existing generated_tokens>=256 proxy, not proof of semantic truncation.",
    "A is reused read-only. Its recorded generation time is not historical full process wall time; unavailable wall/RSS values remain unknown.",
    "Candidate process wall/RSS comes from the named stage receipt. If a receipt covers only a resumed/reused invocation, it is not silently treated as accumulated wall cost of earlier attempts.",
    "Physical audit hashes adapter/config files and checks recorded base/tokenizer against the frozen manifest. It does not rehash the1.7GB base tensor cache; the original native verify/preflight owns that check.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    json.dumps(value, allow_nan=False)
    return value


def optional(path):
    return read(path) if Path(path).is_file() else {}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def hash_json(value, compact=False):
    options = {"separators": (",", ":")} if compact else {}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, **options).encode()).hexdigest()


def parameters_from_header(path, targets, rank):
    """Header-only factor accounting; no safe_open tensor access or base diagnostics."""
    path = Path(path)
    with path.open("rb") as stream:
        length_raw = stream.read(8)
        require(len(length_raw) == 8, "truncated safetensors header")
        length = struct.unpack("<Q", length_raw)[0]
        require(0 < length <= 32 * 1024 * 1024, "oversized/invalid safetensors header")
        header = json.loads(stream.read(length))
    size = path.stat().st_size - 8 - length
    modules, ranges, total = {}, [], 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", name)
        require(match is not None, f"non-LoRA/magnitude/unexpected adapter tensor: {name}")
        module, factor = match.groups()
        module = module.removeprefix("base_model.model.")
        shape = entry.get("shape", [])
        require(len(shape) == 2 and all(type(v) is int and v > 0 for v in shape), "invalid factor shape")
        width = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}.get(entry.get("dtype"))
        start, end = entry.get("data_offsets", [None, None])
        require(width is not None and type(start) is int and type(end) is int and 0 <= start < end <= size and
                end-start == math.prod(shape)*width, "factor byte/shape mismatch")
        require(factor not in modules.setdefault(module, {}), "duplicate adapter factor")
        modules[module][factor] = shape
        ranges.append((start, end))
        total += math.prod(shape)
    require(bool(modules) and len(targets) == len(set(targets)) and set(modules) == set(targets), "adapter/config module set mismatch")
    for module, pair in modules.items():
        require(set(pair) == {"A", "B"} and pair["A"][0] == pair["B"][1] == rank, f"factor/rank mismatch: {module}")
    ranges.sort()
    require(ranges[0][0] == 0 and ranges[-1][1] == size and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), "unbound/overlapping adapter payload")
    return total


def physical_identity(path, frozen, expected_parameters, baseline=None):
    """Pure equivalent of native checkpoint JSON/hash checks, without importing experiment."""
    path = Path(path).resolve()
    config, provenance = read(path / "config.json"), read(path / "provenance.json")
    require(config.get("method") == "vanilla" and config.get("rank") == 16 and config.get("alpha") == 16, "expected rank16/alpha16 vanilla LoRA")
    spec = {k: v for k, v in config.items() if k not in {"config_hash", "experiment_id"}}
    require(config.get("config_hash") == provenance.get("config_hash") == hash_json(spec, compact=True), "native config identity hash mismatch")
    manifest = frozen["manifest"]
    require(provenance.get("base_identity") == manifest["model_identity"], "base identity differs from frozen manifest")
    # Legacy full manifest stores chat-template hash at top level, whereas the
    # later runtime identity also includes the SAME hash inside tokenizer_identity.
    # Normalize only this documented schema alias; compare all other fields exactly.
    tokenizer = dict(provenance.get("tokenizer_identity") or {})
    frozen_tokenizer = dict(manifest["tokenizer_identity"])
    template = manifest["chat_template_sha256"]
    require(tokenizer.pop("chat_template_sha256", template) == template and
            frozen_tokenizer.pop("chat_template_sha256", template) == template and tokenizer == frozen_tokenizer,
            "tokenizer/template identity differs from frozen manifest")
    require(config.get("model_name_or_path") == manifest["model_identity"].get("name_or_path"), "configured model source differs from frozen base")
    if config.get("base_identity") is not None:
        require(config["base_identity"] == provenance["base_identity"], "config/provenance base mismatch")
    adapter = path / "adapter"
    for name, key in (("adapter_model.safetensors", "adapter_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        require((adapter / name).is_file() and not (adapter / name).is_symlink(), "checkpoint must be regular nonsymlink files")
        require(digest(adapter / name) == provenance.get(key), f"physical adapter hash mismatch: {name}")
    require(provenance.get("residual_sha256") is None and provenance.get("residual_metadata_sha256") is None and
            not any((adapter / name).exists() for name in ("tara_residual.safetensors", "tara_residual.json")), "unexpected residual")
    peft = read(adapter / "adapter_config.json")
    require(peft.get("r") == 16 and peft.get("lora_alpha") == 16 and not peft.get("use_dora", False), "PEFT config rank/alpha/DoRA mismatch")
    count = parameters_from_header(adapter / "adapter_model.safetensors", config.get("resolved_target_modules", []), 16)
    require(count == expected_parameters, f"physical header parameters {count} != expected {expected_parameters}")
    metrics = read(path / "train_metrics.json")
    require(metrics.get("completed_steps") == 128 and metrics.get("completed_epochs") == 1, "not original one-epoch/128-update checkpoint")
    require(read(path / "status.json").get("status") == "completed" and read(path / "integrity.json").get("passed") is True,
            "training completion/integrity not established")
    if metrics.get("trainable_parameters") is not None:
        require(metrics["trainable_parameters"] == count, "training/header parameter count mismatch")
    sample = read(path / "sampling.json")
    require(provenance.get("sampling") == sample and sample.get("split") == "train", "native sampling/provenance mismatch")
    require((config.get("seed"), config.get("sampling_seed"), sample.get("seed"), sample.get("sampling_seed")) == (3407,)*4,
            "not seed3407 training")
    train, dev = sample.get("train_sample_ids", []), sample.get("dev_sample_ids", [])
    require(len(train) == len(set(train)) == 512 and len(dev) == len(set(dev)) == 256 and not set(train).intersection(dev), "not Frozen512/256")
    if baseline:
        require(sample == baseline["sampling"], "candidate sampling differs from A frozen training/dev selection")
    identity = {key: provenance[key] for key in IDENTITY_KEYS}
    identity["experiment_dir"] = str(path)
    return {"path": path, "config": config, "provenance": provenance, "sampling": sample,
            "identity": identity, "parameters": count, "module_count": len(config["resolved_target_modules"])}


@contextmanager
def reader_lock(path):
    """Observe/use only an existing lock inode; never create or rewrite it."""
    path = Path(path)
    if not path.exists():
        yield True
        return
    require(path.is_file() and not path.is_symlink(), "invalid verification lock file")
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def snapshot(paths):
    result = []
    for path in paths:
        try:
            stat = Path(path).stat()
            result.append((str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns))
        except FileNotFoundError:
            result.append((str(path), None))
    return result


def inspect_full(model, frozen):
    folder = model["path"] / "full_verification"
    raw, summary, state, lock = [folder / name for name in ("eval.jsonl", "summary.json", "verification_state.json", "verification_state.lock")]
    result = {"status": "pending", "verified_full_test": False, "progress": {"validated_rows": 0, "expected_rows": N},
              "raw": str(raw), "summary": str(summary), "state": str(state)}
    with reader_lock(lock) as acquired:
        if not acquired:
            result["reason"] = "Native verification writer is active; no scoring during writes."
            result["progress"]["observed_lines_unvalidated"] = raw.read_bytes().count(b"\n") if raw.is_file() else 0
            return result, None
        context = {"phase": "verification", "explicit_verification": True,
                   "manifest_path": frozen["manifest_path"], "provenance": model["provenance"], "experiment_identity": model["identity"]}
        header = _verification_header(context, frozen, raw, summary, frozen["manifest"]["max_new_tokens"])
        watched = [raw, summary, state, lock, model["path"] / "config.json", model["path"] / "provenance.json",
                   model["path"] / "adapter/adapter_model.safetensors", model["path"] / "adapter/adapter_config.json"]
        before = snapshot(watched)
        try:
            prefix, boundary, size = _verification_prefix(raw, None, frozen, header)
            result["progress"].update(validated_rows=len(prefix), trailing_partial_bytes=size-boundary)
            _verification_state(state, header)
            # Same original validation body as public completed_verification_result;
            # public wrapper would create a lock, which this read-only report must not do.
            checked = _completed_verification_result(raw, summary, frozen, context, header)
            if checked is None:
                result["reason"] = "No complete bound summary yet; progress is not an accuracy estimate."
                return result, None
            require(len(prefix) == N and [r["sample_id"] for r in prefix] == list(range(N)) and
                    len({r["sample_id"] for r in prefix}) == N, "not complete unique natural-order1319 IDs")
            original = read(summary)
            integrity = check_evaluation_rows(prefix, original)
            require(original.get("integrity") == integrity, "original integrity receipt mismatch")
            old_context = original.get("context", {})
            require(old_context.get("provenance") == model["provenance"], "full summary provenance differs from physical checkpoint")
            require(old_context.get("manifest_path") == frozen["manifest_path"], "full context is not the designated frozen manifest path")
            require(old_context.get("experiment_identity") == model["identity"], "full summary experiment identity mismatch")
            if old_context.get("dataset_fingerprint") is not None:
                require(old_context["dataset_fingerprint"] == frozen["manifest"]["dataset"]["fingerprint"], "full dataset fingerprint mismatch")
            require(snapshot(watched) == before, "source files changed during read-only verification; retry later")
            result.update(status="verified", verified_full_test=True,
                          correct=original["correct"], total=N, accuracy=original["accuracy"],
                          total_generated_tokens=original["total_generated_tokens"], limit_hit=original["limit_hit"],
                          possible_truncation=original["possible_truncation"], total_generation_seconds=original["total_generation_seconds"],
                          answer_extraction_failure_count=sum(r["pred"] is None for r in prefix),
                          protocol_sha256=frozen["protocol_sha256"], manifest_sha256=frozen["manifest_sha256"],
                          raw_content_sha256=original["raw_sha256"], raw_file_sha256=digest(raw), summary_file_sha256=digest(summary),
                          checkpoint_sha256=model["identity"]["adapter_sha256"], checks=integrity["checks"])
            return result, prefix
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            result.update(status="invalid", reason=str(exc))
            return result, None


def paired_statistics(a_rows, candidate_rows):
    """Three-category multinomial is exactly the paired-difference bootstrap."""
    import numpy as np
    require(len(a_rows) == len(candidate_rows) == N, "paired statistics need both complete1319 sets")
    counts = {"A_only": 0, "candidate_only": 0, "both": 0, "neither": 0}
    for a, b in zip(a_rows, candidate_rows):
        require(all(a.get(key) == b.get(key) for key in ("sample_id", "question", "gt", "prompt_sha256", "prompt_tokens")), "paired question/GT/prompt/ID mismatch")
        require(type(a.get("correct")) is bool and type(b.get("correct")) is bool, "paired correctness must be verified booleans")
        key = "both" if a["correct"] and b["correct"] else "A_only" if a["correct"] else "candidate_only" if b["correct"] else "neither"
        counts[key] += 1
    probability = [counts["candidate_only"] / N, counts["A_only"] / N,
                   (N - counts["candidate_only"] - counts["A_only"]) / N]
    draws = np.random.default_rng(SEED).multinomial(N, probability, size=REPS)
    differences = (draws[:, 0] - draws[:, 1]) / N
    low, high = (float(x) for x in np.quantile(differences, [.025, .975], method="linear"))
    delta_correct = counts["candidate_only"] - counts["A_only"]
    return {**counts, "total": N, "delta_correct_candidate_minus_A": delta_correct,
            "accuracy_difference": delta_correct / N, "accuracy_difference_pp": 100 * delta_correct / N,
            "bootstrap_95_ci": [low, high], "bootstrap_95_ci_pp": [100*low, 100*high],
            "bootstrap_seed": SEED, "bootstrap_repetitions": REPS,
            "bootstrap_method": "paired empirical percentile; Multinomial(N=1319; candidate-only/N,A-only/N,remainder/N)",
            "includes_zero": low <= 0 <= high, "interpretation": "Exploratory paired interval; includes-zero is NOT equivalence or non-inferiority."}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def attach_cost(item, receipt, label):
    # A has no newly measured process: never alias generation seconds to wall time.
    item["process_wall_seconds"] = receipt.get("elapsed_seconds") if finite(receipt.get("elapsed_seconds")) else None
    item["process_wall_source"] = "named suite stage receipt; scope is that receipt's invocation/attempts, not inferred prior wall" if item["process_wall_seconds"] is not None else "not recorded"
    item["stage_status"] = receipt.get("status")
    item["stage_return_code"] = receipt.get("return_code")
    values = [receipt[key] for key in ("peak_rss_bytes", "peak_rss", "sampled_peak_rss_bytes") if finite(receipt.get(key))]
    item["peak_rss_bytes"] = max(values) if values else None
    item["peak_rss_source"] = "suite stage receipt" if values else "not recorded"
    if label == "A":
        item["cost_note"] = "Historical generation seconds only; unrecorded process wall/RSS are unknown, not estimated."


def recommendations(result):
    notes, claims = {}, {}
    a = result["models"].get("A", {})
    for label in ("E", "G"):
        model = result["models"].get(label, {})
        if not a.get("verified_full_test") or not model.get("verified_full_test") or label not in result["paired"]:
            notes[label] = "尚未完成完整绑定验证与同题配对；不能给出可靠的性能/简历结论。"
            continue
        pair = result["paired"][label]
        pp = pair["accuracy_difference_pp"]
        lo, hi = pair["bootstrap_95_ci_pp"]
        reduction = model["parameter_reduction_percent"]
        if label == "E":
            notes[label] = (f"E比A适配器可训练参数减少{reduction:.1f}%，full-test点估计差为{pp:+.3f}个百分点"
                            f"（{pair['delta_correct_candidate_minus_A']:+d}/1319）；paired95%CI[{lo:+.3f},{hi:+.3f}]个百分点。"
                            "这些数值描述点估计的接近程度，不设置事后‘接近’阈值；不是无损、等效或非劣证明。")
        else:
            notes[label] = (f"G的轻量价值须同时看参数减少{reduction:.1f}%、分数差{pp:+.3f}个百分点与实际tokens/time/RSS；"
                            f"paired95%CI[{lo:+.3f},{hi:+.3f}]个百分点。不能仅凭参数更少宣称优越。")
        if hi < 0:
            notes[label] += " 本轮配对区间整体低于0，观察到可分辨的退化方向；实际退化是否‘明显/可接受’仍取决于未预声明的应用容忍度，不据此宣布普遍算法劣势。"
        elif lo > 0:
            notes[label] += " 本轮配对区间整体高于0，未呈现退化方向；历史test复用及单seed仍限制确认性结论。"
        else:
            notes[label] += " 本轮未分辨出明确下降，但区间覆盖的潜在退化仍应如实保留；不能把未检出差异改写为严格等效。"
        claims[label] = (f"在Qwen3.5-0.8B CPU/float32、固定GSM8K natural-order1319 full-test、greedy256协议下，"
                         f"验证{label} LoRA {model['correct']}/1319（{model['accuracy']:.2%}），"
                         f"适配器可训练参数{model['parameters']:,}，较A {a['parameters']:,}减少{reduction:.1f}%；"
                         f"A为{a['correct']}/1319。单seed探索性结果，不声称统计等效或证明无损。")
    return notes, claims


def markdown(result):
    def show(value):
        if value is None:
            return "—"
        return (f"{value:.3f}" if isinstance(value, float) else str(value)).replace("|", "\\|").replace("\n", " ")
    lines = ["# A / E / G Frozen Full-test Comparison", "", f"Updated: {result['updated_at']}", "",
             "Only complete, physically checkpoint-bound, integrity-verified1319-row natural-order outputs are scored. Partial rows are progress, never accuracy.", "",
             "|Model|Correct/1319|Accuracy|LoRA params|Reduction vs A|Tokens|Cap hits / trunc proxy|Generation s|Process wall s|Peak RSS bytes|Status / progress|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for label in ("A", "E", "G"):
        item = result["models"].get(label, {})
        status = item.get("status", "pending")
        if not item.get("verified_full_test"):
            progress = item.get("progress", {})
            status += f" ({progress.get('validated_rows', 0)}/1319 bound prefix; no score)"
        cells = [label, f"{item['correct']}/1319" if item.get("verified_full_test") else None,
                 f"{item['accuracy']:.3%}" if item.get("verified_full_test") else None, item.get("parameters"),
                 f"{item['parameter_reduction_percent']:.1f}%" if "parameter_reduction_percent" in item else None,
                 item.get("total_generated_tokens"), f"{item['limit_hit']} / {item['possible_truncation']}" if item.get("verified_full_test") else None,
                 item.get("total_generation_seconds"), item.get("process_wall_seconds"), item.get("peak_rss_bytes"), status]
        lines.append("|" + "|".join(show(value) for value in cells) + "|")
    lines += ["", "E: full-attention-block historical42 =24 attention projections+18FFN; G:72FFN subset of A96. Parameter reductions refer to trainable adapter parameters, not the entire base model.",
              "", "## Paired on the same1319 questions", "", "|Candidate|A only|Candidate only|Both|Neither|Δ accuracy pp|Paired bootstrap95%CI pp|",
              "|---|---:|---:|---:|---:|---:|---|", ]
    for label, pair in result["paired"].items():
        lines.append("|" + "|".join(show(value) for value in (label, pair["A_only"], pair["candidate_only"], pair["both"], pair["neither"],
                     pair["accuracy_difference_pp"], f"[{pair['bootstrap_95_ci_pp'][0]:+.3f},{pair['bootstrap_95_ci_pp'][1]:+.3f}]")) + "|")
    lines += ["", "## E/G interpretation"] + [f"- {label}: {text}" for label, text in result["recommendations"].items()]
    lines += ["", "## Resume / CV wording (only fully verified candidates)"]
    lines += [f"- {label}: {text}" for label, text in result["resume_claims"].items()] or ["- Pending: no reliable result claim is available before complete validation."]
    lines += ["", "## Methods and limitations"] + ["- " + item for item in LIMITATIONS]
    lines += ["", "## Pending / invalid sources and stage receipts"]
    for label, item in result["models"].items():
        if item.get("reason"):
            lines.append(f"- {label}: {show(item['reason'])}")
    for name, receipt in result["stages"].items():
        lines.append(f"- {name}: {show(receipt.get('status'))}; exit={show(receipt.get('return_code'))}; process wall={show(receipt.get('elapsed_seconds'))}s.")
    lines += ["- " + warning for warning in result["warnings"]]
    return "\n".join(lines) + "\n"


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compare(root=DEFAULT_ROOT, *, write=True):
    root = Path(root).resolve()
    plan = optional(root / "plan.json")
    result = {"schema_version": 1, "updated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
              "suite": str(root), "models": {}, "paired": {}, "warnings": [], "limitations": LIMITATIONS,
              "stages": {p.stem: read(p) for p in sorted((root / "stages").glob("*.json"))},
              "source_coverage": {"read_only": True, "model_or_dataset_loaded": False,
                                  "physical_files_hashed": ["adapter/adapter_model.safetensors", "adapter/adapter_config.json"],
                                  "base_tensors_rehashed": False, "base_cache_validation_owner": "Lead preflight and original native verify",
                                  "base_and_tokenizer_recorded_identity": "strict frozen-manifest comparison; documented same-value chat-template schema alias normalized",
                                  "completion_verifier": "original _completed_verification_result body under existing read lock, plus original check_evaluation_rows; no lock creation or source repair"}}
    frozen = None
    try:
        frozen = verification_protocol(plan["manifest"])
        result["protocol_sha256"], result["manifest_sha256"] = frozen["protocol_sha256"], frozen["manifest_sha256"]
        result["manifest"] = frozen["manifest_path"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["warnings"].append("Frozen manifest unavailable/invalid: " + str(exc))
    baseline, valid_rows = None, {}
    expected = plan.get("expected_parameters", PARAMETERS)
    for label in ("A", "E", "G"):
        receipt = result["stages"].get(label + "_full", {})
        path = plan.get("models", {}).get(label)
        item = {"status": "pending", "verified_full_test": False, "progress": {"validated_rows": 0, "expected_rows": N}}
        result["models"][label] = item
        if not path or frozen is None:
            item["reason"] = "Awaiting model/plan/frozen manifest; no full-test score."
            attach_cost(item, receipt, label)
            continue
        item["experiment_dir"] = str(Path(path).resolve())
        try:
            model = physical_identity(path, frozen, expected[label], baseline=baseline if label != "A" else None)
            if label in plan.get("expected_module_counts", {}):
                require(model["module_count"] == plan["expected_module_counts"][label], "physical module count differs from suite plan")
            if label == "A":
                baseline = model
            inspected, raw = inspect_full(model, frozen)
            item.update(inspected, parameters=model["parameters"], module_count=model["module_count"],
                        parameter_reduction_percent=100*(1-model["parameters"]/expected["A"]),
                        checkpoint_sha256=model["identity"]["adapter_sha256"], target_group=plan.get("target_groups", {}).get(label))
            if raw is not None:
                if label == "A" and plan.get("baseline_expected_correct") is not None:
                    require(item["correct"] == plan["baseline_expected_correct"], "designated baseline score differs from the explicitly frozen plan")
                valid_rows[label] = raw
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            # Do not leave stale score fields if a last identity/baseline check fails.
            result["models"][label] = item = {"status": "invalid", "verified_full_test": False,
                "experiment_dir": str(path), "reason": str(exc), "progress": {"validated_rows": 0, "expected_rows": N}}
        attach_cost(item, receipt, label)
    for label in ("E", "G"):
        if "A" in valid_rows and label in valid_rows:
            try:
                result["paired"][label] = paired_statistics(valid_rows["A"], valid_rows[label])
            except (ValueError, KeyError, TypeError) as exc:
                result["warnings"].append(f"{label} paired analysis rejected: {exc}")
    result["recommendations"], result["resume_claims"] = recommendations(result)
    if write:
        atomic(root / "results.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        atomic(root / "FULLTEST_COMPARISON.md", markdown(result))
    return result


analyze = compare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    result = compare(args.root, write=not args.no_write)
    print(json.dumps({"models": {k: {"status": v["status"], "correct": v.get("correct"), "progress": v.get("progress")} for k, v in result["models"].items()},
                      "paired": result["paired"], "warnings": result["warnings"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
