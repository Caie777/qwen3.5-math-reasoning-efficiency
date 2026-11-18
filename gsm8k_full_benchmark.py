#!/usr/bin/env python3
"""Full GSM8K test-split benchmark: frozen base vs trained vanilla LoRA.

The protocol is the frozen 32-question formal one and is never retuned here:
same math_prompt, enable_thinking=False, greedy decoding, do_sample=False,
max_new_tokens=256, CPU/float32, threads=4 and the same extraction and
ground-truth rules.  The complete test split is used in its natural order
(1319 rows, never reshuffled).

preflight writes an immutable manifest and recomputes it on every later run;
any drift is refused.  base/lora append one flushed+fsynced JSONL row per
question and resume from the exact validated prefix.  check recomputes rows,
summaries and the paired comparison from raw data and never loads a model.

This module never trains, calibrates, balances, merges or edits adapters.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import statistics
from fractions import Fraction
from importlib import metadata as importlib_metadata
from pathlib import Path

import efficient_llm.core.common as common
from efficient_llm.core.common import ROOT
from efficient_llm.evaluation.legacy_gsm8k import (EXTRACTION_RULE, TRUNCATION_RULE,
                                                   extract_ground_truth, extract_prediction)

BASE_NAME = "Qwen/Qwen3.5-0.8B"
LORA_ADAPTER = ROOT / "outputs/tara/formal_v1/vanilla/adapter"
VANILLA_RUN = ROOT / "outputs/tara/formal_v1/vanilla"
DEFAULT_OUTPUT = ROOT / "outputs/gsm8k_full_v1"
REFERENCE_32_MANIFEST = ROOT / "outputs/tara/formal_v1/evaluation_threeway_v1/manifest.json"
METHODS = ("base", "lora")
EXPECTED_ROWS = 1319
SEED = 3407
THREADS = 4
MAX_NEW_TOKENS = 256
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 3407

REQUIRED_ROW_FIELDS = (
    "method", "sample_id", "question", "gt", "pred", "correct", "text",
    "prompt_tokens", "generated_tokens", "limit_hit", "possible_truncation",
    "latency_seconds", "prompt_sha256", "protocol_sha256",
)

_RUNTIME_CONFIGURED = False


# --------------------------------------------------------------------------- #
# hashing / json helpers
# --------------------------------------------------------------------------- #
def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def file_record(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _write_once(path, value):
    """Atomically create an immutable file; never replace an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    """Atomically replace a derived (recomputable) JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


# --------------------------------------------------------------------------- #
# frozen identity: base cache, tokenizer, generation config
# --------------------------------------------------------------------------- #
def cached_base_identity():
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(BASE_NAME, "config.json", **common.model_revision_kwargs(BASE_NAME))
    if not isinstance(config, str):
        raise FileNotFoundError("The base model must already be cached inside this project")
    snapshot = Path(config).parent
    if not snapshot.resolve().is_relative_to(ROOT):
        raise ValueError("Base cache is outside this project")
    weight_files = sorted(snapshot.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError("Cached base weights are missing")
    identity = {"name_or_path": BASE_NAME, "cached_revision": snapshot.name,
                "config_sha256": file_record(config)["sha256"],
                "weight_files": {path.name: file_record(path) for path in weight_files}}
    return identity, snapshot


def cached_snapshot():
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(BASE_NAME, "config.json", **common.model_revision_kwargs(BASE_NAME))
    if not isinstance(config, str):
        raise FileNotFoundError("The base model must already be cached inside this project")
    return Path(config).parent


def tokenizer_identity(tokenizer, snapshot):
    files = {name: file_record(snapshot / name) for name in
             ("tokenizer.json", "tokenizer_config.json") if (snapshot / name).is_file()}
    return {"name_or_path": tokenizer.name_or_path, "class": type(tokenizer).__name__,
            "vocab_size": tokenizer.vocab_size, "length": len(tokenizer),
            "special_token_ids": {key: getattr(tokenizer, key) for key in
                                  ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id")},
            "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side,
            "cached_files": files}


def chat_template_sha256(tokenizer):
    template = tokenizer.chat_template
    text = template if isinstance(template, str) else json.dumps(
        template, sort_keys=True, ensure_ascii=False)
    return _sha256_text(text)


def base_generation_config():
    """Cached-base generation config via transformers' own offline fallback."""
    from transformers import GenerationConfig
    try:
        return GenerationConfig.from_pretrained(BASE_NAME, **common.model_revision_kwargs(BASE_NAME))
    except OSError:
        # The cached snapshot has no generation_config.json, so loading the model
        # itself falls back to config.json with _from_model_config=True.
        return GenerationConfig.from_pretrained(
            BASE_NAME, config_file_name="config.json", _from_model_config=True,
            **common.model_revision_kwargs(BASE_NAME))


def generation_settings(config):
    """Effective decoding settings, with implicit greedy defaults made explicit."""
    settings = {key: value for key, value in config.to_dict().items()
                if key not in {"transformers_version", "_from_model_config", "_commit_hash"}}
    for key, default in (("num_beams", 1), ("num_return_sequences", 1), ("do_sample", False)):
        if settings.get(key) is None:
            settings[key] = default
    return settings


def explicit_generation_kwargs(tokenizer):
    return {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False,
            "temperature": 0.0, "top_p": 1.0, "top_k": 0,
            "pad_token_id": tokenizer.pad_token_id}


# --------------------------------------------------------------------------- #
# dataset and adapter identity
# --------------------------------------------------------------------------- #
def full_dataset():
    """The complete test split in natural order; never shuffled or subsetted."""
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    if dataset.column_names != ["question", "answer"]:
        raise ValueError(f"Unexpected GSM8K columns: {dataset.column_names}")
    if len(dataset) != EXPECTED_ROWS:
        raise ValueError(f"GSM8K test split must contain {EXPECTED_ROWS} rows, got {len(dataset)}")
    return dataset.add_column("sample_id", list(range(len(dataset))))


def _datasets_cache_dir():
    try:
        from datasets import config as datasets_config
        return str(datasets_config.HF_DATASETS_CACHE)
    except Exception:
        return None


def _package_version(name):
    try:
        return importlib_metadata.version(name)
    except Exception:
        return None


def lora_artifact():
    """Verify the formal 50-step vanilla adapter, without loading any model."""
    adapter = LORA_ADAPTER.resolve()
    if not adapter.is_dir():
        raise FileNotFoundError(f"Formal vanilla adapter is missing: {adapter}")
    config = _json(adapter / "adapter_config.json")
    if config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != BASE_NAME:
        raise ValueError("Vanilla adapter is not a LoRA for the frozen base model")
    if config.get("r") != 8:
        raise ValueError("Vanilla adapter rank differs from the formal run")
    weights = file_record(adapter / "adapter_model.safetensors")
    state = _json(adapter / "trainer_state.json")
    if state.get("global_step") != 50:
        raise ValueError("Vanilla adapter was not saved after exactly 50 optimizer steps")
    summary_path = VANILLA_RUN / "training/train_formal_v1_vanilla_summary.json"
    config_path = VANILLA_RUN / "training/train_formal_v1_vanilla_config.json"
    summary, train_config = _json(summary_path), _json(config_path)
    if summary.get("status") != "completed" or summary.get("completed_steps") != 50:
        raise ValueError("Vanilla training summary is not a completed 50-step run")
    if summary.get("config") != train_config.get("cli"):
        raise ValueError("Vanilla training summary/config disagree")
    if Path(train_config["cli"]["output_dir"]).resolve() != adapter:
        raise ValueError("Vanilla trained output directory provenance mismatch")
    if summary.get("initialization", {}).get("method") != "vanilla":
        raise ValueError("Vanilla run did not start from the unmodified base model")
    for name in ("tara_residual.json", "tara_residual.safetensors"):
        if (adapter / name).exists():
            raise ValueError("Vanilla adapter must not carry a TaRA residual")
    initial = ROOT / "outputs/tara/formal_v1/tara/init_checkpoint/adapter_model.safetensors"
    initial_sha = file_record(initial)["sha256"] if initial.is_file() else None
    if initial_sha is not None and weights["sha256"] == initial_sha:
        raise ValueError("Refusing the step-0 initialization adapter as trained weights")
    if REFERENCE_32_MANIFEST.is_file():
        frozen = _json(REFERENCE_32_MANIFEST)["artifacts"]["vanilla"]
        if frozen["trained_adapter_sha256"] != weights["sha256"]:
            raise ValueError("Adapter differs from the frozen 32-question formal evaluation")
    return {"adapter_path": str(adapter), "trained_adapter_sha256": weights["sha256"],
            "adapter_bytes": weights["bytes"], "training_global_step": int(state["global_step"]),
            "initial_adapter_sha256": initial_sha, "residual_path": None, "residual_sha256": None,
            "adapter_config": config, "summary_path": str(summary_path),
            "summary_sha256": file_record(summary_path)["sha256"],
            "train_config_path": str(config_path),
            "train_config_sha256": file_record(config_path)["sha256"]}


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
def protocol_view(manifest):
    return {key: manifest[key] for key in (
        "prompt_rule", "extraction_rule", "truncation_rule", "model_identity",
        "tokenizer_identity", "chat_template_sha256", "model_generation_config",
        "explicit_generation_kwargs", "threads", "seed", "max_new_tokens",
        "device", "dtype", "enable_thinking", "expected_rows", "ordered_sample_ids",
    )} | {"dataset_fingerprint": manifest["dataset"]["fingerprint"]}


def protocol_sha256(manifest):
    return _hash_json(protocol_view(manifest))


def protocol_reference(tokenizer_id, template_sha, generation, explicit):
    """Prove the protocol is identical to the frozen 32-question formal evaluation."""
    if not REFERENCE_32_MANIFEST.is_file():
        return None
    reference = _json(REFERENCE_32_MANIFEST)
    shared, plan = reference["shared_protocol"], reference["plan"]
    differences = {}
    expected = {"prompt_rule": common.math_prompt("{question}"),
                "extraction_rule": EXTRACTION_RULE, "threads": THREADS, "seed": SEED,
                "max_new_tokens": MAX_NEW_TOKENS, "device": "cpu", "dtype": "float32",
                "enable_thinking": False}
    frozen_values = {"prompt_rule": plan["prompt_rule"],
                     "extraction_rule": plan["extraction_rule"]}
    for key, value in expected.items():
        frozen = frozen_values.get(key, shared.get(key))
        if frozen != value:
            differences[key] = {"ours": value, "frozen_32": frozen}
    for key, value in (("tokenizer_identity", tokenizer_id),
                       ("chat_template_sha256", template_sha),
                       ("model_generation_config", generation),
                       ("explicit_generation_kwargs", explicit)):
        if shared.get(key) != value:
            differences[key] = {"ours": value, "frozen_32": shared.get(key)}
    if differences:
        raise ValueError(
            "Protocol differs from the frozen 32-question formal evaluation: "
            + ", ".join(sorted(differences)))
    return {"manifest_path": str(REFERENCE_32_MANIFEST),
            "manifest_sha256": file_record(REFERENCE_32_MANIFEST)["sha256"],
            "compared_fields": ["prompt_rule", "extraction_rule", "threads", "seed",
                                "max_new_tokens", "device", "dtype", "enable_thinking",
                                "tokenizer_identity", "chat_template_sha256",
                                "model_generation_config", "explicit_generation_kwargs"],
            "matches": True}


def build_manifest(limit=EXPECTED_ROWS, scope="full"):
    if scope == "full" and limit != EXPECTED_ROWS:
        raise ValueError(f"A full benchmark manifest must contain {EXPECTED_ROWS} ordered samples")
    if scope == "smoke" and not 1 <= limit <= 8:
        raise ValueError("A smoke manifest must contain between 1 and 8 samples")

    tokenizer = common.load_tokenizer(BASE_NAME)
    model_identity, snapshot = cached_base_identity()
    config = base_generation_config()
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    generation = generation_settings(config)
    explicit = explicit_generation_kwargs(tokenizer)
    tokenizer_id = tokenizer_identity(tokenizer, snapshot)
    template_sha = chat_template_sha256(tokenizer)

    dataset = full_dataset()
    rows = []
    for index in range(limit):
        source = dataset[index]
        prompt = common.math_prompt(source["question"])
        chat = common.chat_text(tokenizer, [{"role": "user", "content": prompt}], True)
        ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
        gt = extract_ground_truth(source["answer"])
        if gt is None:
            raise ValueError(f"sample {index}: unparseable GSM8K ground truth")
        rows.append({"sample_id": index, "question_sha256": _sha256_text(source["question"]),
                     "gt": gt, "gt_sha256": _sha256_text(gt),
                     "prompt_sha256": _sha256_text(prompt), "prompt_tokens": len(ids),
                     "chat_prompt_sha256": _sha256_text(chat),
                     "input_ids_sha256": _hash_json(ids)})

    manifest = {
        "schema_version": 1,
        "scope": scope,
        "expected_rows": limit,
        "dataset": {"name": "openai/gsm8k", "config": "main", "split": "test",
                    "natural_order": True, "num_rows": len(dataset),
                    "fingerprint": getattr(dataset, "_fingerprint", None),
                    "cache_dir": _datasets_cache_dir(),
                    "datasets_version": _package_version("datasets")},
        "ordered_sample_ids": list(range(limit)),
        "rows": rows,
        "content_sha256": _hash_json(rows),
        "prompt_rule": common.math_prompt("{question}"),
        "extraction_rule": EXTRACTION_RULE,
        "truncation_rule": TRUNCATION_RULE,
        "model_identity": model_identity,
        "tokenizer_identity": tokenizer_id,
        "chat_template_sha256": template_sha,
        "model_generation_config": generation,
        "explicit_generation_kwargs": explicit,
        "threads": THREADS,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "device": "cpu",
        "dtype": "float32",
        "enable_thinking": False,
        "lora_artifact": lora_artifact(),
        "reference_32": protocol_reference(tokenizer_id, template_sha, generation, explicit),
        "paired_analysis": {"bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                            "bootstrap_seed": BOOTSTRAP_SEED},
    }
    manifest["protocol_sha256"] = protocol_sha256(manifest)
    return manifest


def validate_output_root(output_dir, scope="full"):
    out = Path(output_dir).resolve()
    outputs = (ROOT / "outputs").resolve()
    if not out.is_relative_to(outputs) or out == outputs:
        raise ValueError("Benchmark output must be a dedicated directory under outputs/")
    if out.is_relative_to((ROOT / "outputs/tara").resolve()):
        raise ValueError("Refusing to write inside the frozen TaRA formal evaluation tree")
    if scope == "smoke" and "smoke" not in out.name.lower():
        raise ValueError("Smoke output directory name must contain 'smoke'")
    if scope != "smoke" and "smoke" in out.name.lower():
        raise ValueError("Full benchmark cannot use a smoke-named output directory")
    if out.exists() and not (out / "manifest.json").is_file():
        raise FileExistsError("Existing output without this benchmark's frozen manifest; use a new directory")
    return out


def preflight(output_dir=DEFAULT_OUTPUT, limit=EXPECTED_ROWS, scope="full"):
    out = validate_output_root(output_dir, scope)
    manifest = build_manifest(limit, scope)
    path = out / "manifest.json"
    if path.exists():
        if _json(path) != manifest:
            raise ValueError("Frozen benchmark manifest drift; refusing to mix runs")
    else:
        _write_once(path, manifest)
    return manifest


# --------------------------------------------------------------------------- #
# resume
# --------------------------------------------------------------------------- #
def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _validate_row(method, index, row, manifest, dataset):
    context = f"{method} row {index}"
    if not isinstance(row, dict):
        raise ValueError(f"{context}: row is not an object")
    for field in REQUIRED_ROW_FIELDS:
        if field not in row:
            raise ValueError(f"{context}: missing field {field}")
    if row["method"] != method:
        raise ValueError(f"{context}: row belongs to method {row['method']!r}")
    if row["sample_id"] != index:
        raise ValueError(f"{context}: expected sample_id {index}, got {row['sample_id']!r}")
    source = dataset[index]
    if row["question"] != source["question"]:
        raise ValueError(f"{context}: question differs from the natural-order dataset")
    gt = extract_ground_truth(source["answer"])
    if row["gt"] != gt or row["gt"] != manifest["rows"][index]["gt"]:
        raise ValueError(f"{context}: ground truth differs from the frozen dataset/manifest")
    if row["prompt_sha256"] != manifest["rows"][index]["prompt_sha256"]:
        raise ValueError(f"{context}: prompt hash differs from the frozen manifest")
    if row["protocol_sha256"] != manifest["protocol_sha256"]:
        raise ValueError(f"{context}: protocol hash differs from the frozen manifest")
    if not _is_int(row["prompt_tokens"]) or row["prompt_tokens"] != manifest["rows"][index]["prompt_tokens"]:
        raise ValueError(f"{context}: prompt token count differs from the frozen manifest")
    if not isinstance(row["text"], str):
        raise ValueError(f"{context}: generated text is not a string")
    if row["pred"] is not None and not isinstance(row["pred"], str):
        raise ValueError(f"{context}: prediction must be a string or null")
    if type(row["correct"]) is not bool:
        raise ValueError(f"{context}: correct must be a boolean")
    if not _is_int(row["generated_tokens"]) or not 1 <= row["generated_tokens"] <= MAX_NEW_TOKENS:
        raise ValueError(f"{context}: invalid generated token count")
    hit = row["generated_tokens"] >= MAX_NEW_TOKENS
    if type(row["limit_hit"]) is not bool or row["limit_hit"] is not hit:
        raise ValueError(f"{context}: limit_hit is inconsistent")
    if type(row["possible_truncation"]) is not bool or row["possible_truncation"] is not hit:
        raise ValueError(f"{context}: possible_truncation is inconsistent")
    if not _finite_positive(row["latency_seconds"]):
        raise ValueError(f"{context}: invalid latency")


def read_resume(path, manifest, dataset, method):
    """Return the validated contiguous prefix length; repair a partial last line."""
    path = Path(path)
    if not path.is_file():
        return 0
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n")
        raw = raw[:cut + 1] if cut >= 0 else b""
        path.write_bytes(raw)
        print(f"{method}: discarded an incomplete trailing JSONL row", flush=True)
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    total = manifest["expected_rows"]
    if len(lines) > total:
        raise ValueError(f"{method}: JSONL has more rows than the frozen {total}")
    seen = set()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{method}: corrupt JSONL row {index}") from exc
        _validate_row(method, index, row, manifest, dataset)
        if row["sample_id"] in seen:
            raise ValueError(f"{method}: duplicate sample_id {row['sample_id']}")
        seen.add(row["sample_id"])
    return len(lines)


def _read_complete_rows(path, total):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing results file: {path}")
    raw = path.read_text(encoding="utf-8")
    if raw and not raw.endswith("\n"):
        raise ValueError(f"{path}: incomplete trailing row")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != total:
        raise ValueError(f"{path}: expected {total} rows, got {len(rows)}")
    return rows


# --------------------------------------------------------------------------- #
# model construction and protocol verification
# --------------------------------------------------------------------------- #
def _configure_runtime():
    global _RUNTIME_CONFIGURED
    if _RUNTIME_CONFIGURED:
        return
    common.configure_runtime(THREADS, SEED)
    _RUNTIME_CONFIGURED = True


def _release_memory():
    gc.collect()
    try:
        import ctypes
        library = ctypes.CDLL(None)
        if hasattr(library, "malloc_trim"):
            library.malloc_trim(0)
    except Exception:
        pass


def load_method_model(method, manifest):
    if method == "base":
        model, tokenizer = common.load_model(BASE_NAME)
        if type(model).__name__.startswith("Peft") or hasattr(model, "peft_config"):
            raise ValueError("Base evaluation must not load a PEFT adapter")
        construction = {"method": "base", "adapter_path": None, "residual_path": None,
                        "residual_sha256": None, "model_class": type(model).__name__,
                        "peft": False, "merged": False, "training_global_step": None}
        return model, tokenizer, construction

    artifact = manifest["lora_artifact"]
    adapter = Path(artifact["adapter_path"]).resolve()
    if adapter != LORA_ADAPTER.resolve():
        raise ValueError("LoRA evaluation adapter differs from the formal vanilla adapter")
    if file_record(adapter / "adapter_model.safetensors")["sha256"] != artifact["trained_adapter_sha256"]:
        raise ValueError("LoRA adapter changed after the frozen manifest")
    model, tokenizer = common.load_model(BASE_NAME, adapter_path=str(adapter))
    if not type(model).__name__.startswith("Peft") or not hasattr(model, "peft_config"):
        raise ValueError("LoRA evaluation did not load a PEFT adapter")
    model.eval()
    construction = {"method": "lora", "adapter_path": str(adapter),
                    "adapter_sha256": artifact["trained_adapter_sha256"],
                    "residual_path": None, "residual_sha256": None,
                    "model_class": type(model).__name__, "peft": True, "merged": False,
                    "training_global_step": artifact["training_global_step"]}
    return model, tokenizer, construction


def verify_loaded_protocol(model, tokenizer, manifest):
    snapshot = cached_snapshot()
    tokenizer_id = tokenizer_identity(tokenizer, snapshot)
    template_sha = chat_template_sha256(tokenizer)
    generation = generation_settings(model.generation_config)
    explicit = explicit_generation_kwargs(tokenizer)
    differences = []
    if tokenizer_id != manifest["tokenizer_identity"]:
        differences.append("tokenizer_identity")
    if template_sha != manifest["chat_template_sha256"]:
        differences.append("chat_template_sha256")
    if generation != manifest["model_generation_config"]:
        differences.append("model_generation_config")
    if explicit != manifest["explicit_generation_kwargs"]:
        differences.append("explicit_generation_kwargs")
    if differences:
        raise ValueError("Loaded model protocol differs from the frozen manifest: "
                         + ", ".join(differences))
    return {"tokenizer_identity": tokenizer_id, "chat_template_sha256": template_sha,
            "model_generation_config": generation, "explicit_generation_kwargs": explicit}


# --------------------------------------------------------------------------- #
# benchmark execution
# --------------------------------------------------------------------------- #
def _row_record(method, index, question, gt, generated, manifest):
    text = generated["text"]
    prediction = extract_prediction(text)
    tokens = int(generated["generated_tokens"])
    limit_hit = tokens >= MAX_NEW_TOKENS
    return {
        "method": method,
        "sample_id": index,
        "question": question,
        "gt": gt,
        "pred": prediction,
        "correct": prediction is not None and prediction == gt,
        "text": text,
        "prompt_tokens": int(generated["prompt_tokens"]),
        "generated_tokens": tokens,
        "limit_hit": limit_hit,
        "possible_truncation": limit_hit,
        "latency_seconds": float(generated["latency_seconds"]),
        "tokens_per_second": float(generated["tokens_per_second"]),
        "prompt_sha256": manifest["rows"][index]["prompt_sha256"],
        "protocol_sha256": manifest["protocol_sha256"],
    }


def _provenance_entry(method, manifest, previous, construction, protocol, done):
    previous = previous or {}
    versions = {name: _package_version(name)
                for name in ("torch", "transformers", "peft", "datasets", "numpy")}
    return {
        "schema_version": 1,
        "method": method,
        "construction": construction,
        "protocol_sha256": manifest["protocol_sha256"],
        "model_generation_config": protocol["model_generation_config"],
        "tokenizer_identity": protocol["tokenizer_identity"],
        "chat_template_sha256": protocol["chat_template_sha256"],
        "runtime_versions": versions,
        "threads": THREADS,
        "device": "cpu",
        "dtype": "float32",
        "invocations": int(previous.get("invocations", 0)) + 1,
        "resumed_from_row": done,
        "rows_written_this_run": 0,
        "peak_rss_bytes": previous.get("peak_rss_bytes"),
        "process_lifetime_peak_rss_bytes": previous.get("process_lifetime_peak_rss_bytes"),
        "last_run_memory": previous.get("last_run_memory"),
    }


def run(method, output_dir=DEFAULT_OUTPUT, manifest=None):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if manifest is None:
        manifest = preflight(output_dir)
    out = Path(output_dir).resolve()
    total = manifest["expected_rows"]
    dataset = full_dataset()
    root = out / method
    root.mkdir(parents=True, exist_ok=True)
    rows_path = root / f"eval_{total}.jsonl"
    done = read_resume(rows_path, manifest, dataset, method)
    if done == total:
        rows = _read_complete_rows(rows_path, total)
        summary = summarize(method, rows)
        _finish_summary(root / "summary.json", summary)
        print(f"{method}: already complete ({total}/{total}); summary verified", flush=True)
        return summary

    _configure_runtime()
    from efficient_llm.core.common import MemoryMonitor
    provenance_path = root / "provenance.json"
    previous = _json(provenance_path) if provenance_path.is_file() else None
    with MemoryMonitor() as memory:
        model, tokenizer, construction = load_method_model(method, manifest)
        protocol = verify_loaded_protocol(model, tokenizer, manifest)
        entry = _provenance_entry(method, manifest, previous, construction, protocol, done)
        _write_json(provenance_path, entry)
        written = 0
        with rows_path.open("a", encoding="utf-8") as output:
            for index in range(done, total):
                source = dataset[index]
                prompt = common.math_prompt(source["question"])
                gt = extract_ground_truth(source["answer"])
                if gt != manifest["rows"][index]["gt"]:
                    raise ValueError(f"{method}: sample {index} ground truth changed")
                generated = common.generate(model, tokenizer, prompt, max_new_tokens=MAX_NEW_TOKENS)
                if generated["prompt_tokens"] != manifest["rows"][index]["prompt_tokens"]:
                    raise ValueError(f"{method}: sample {index} prompt token count differs from manifest")
                record = _row_record(method, index, source["question"], gt, generated, manifest)
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                os.fsync(output.fileno())
                written = index - done + 1
                if total <= 10 or written % 10 == 0 or index + 1 == total:
                    print(f"{method}: {index + 1}/{total} sample_id={index} "
                          f"correct={record['correct']} tokens={record['generated_tokens']}",
                          flush=True)
        entry["rows_written_this_run"] = written
    memory_info = memory.as_dict()
    entry["last_run_memory"] = memory_info
    entry["peak_rss_bytes"] = max(entry.get("peak_rss_bytes") or 0,
                                  memory_info["sampled_peak_rss_bytes"],
                                  memory_info["rss_before_bytes"])
    entry["process_lifetime_peak_rss_bytes"] = max(
        entry.get("process_lifetime_peak_rss_bytes") or 0,
        memory_info["process_lifetime_peak_rss_bytes"])
    _write_json(provenance_path, entry)

    rows = _read_complete_rows(rows_path, total)
    summary = summarize(method, rows)
    _finish_summary(root / "summary.json", summary)
    print(json.dumps({"method": method, "completed": True, "correct": summary["correct"],
                      "total": total, "accuracy": summary["accuracy"],
                      "peak_rss_bytes": entry["peak_rss_bytes"]}, indent=2), flush=True)
    del model, tokenizer
    _release_memory()
    return summary


def _finish_summary(path, summary):
    path = Path(path)
    if path.is_file():
        if _json(path) != summary:
            raise ValueError(f"{path} does not match the recomputed raw rows")
    else:
        _write_json(path, summary)


# --------------------------------------------------------------------------- #
# metrics and paired comparison
# --------------------------------------------------------------------------- #
def summarize(method, rows):
    if not rows:
        raise ValueError("Cannot summarize zero rows")
    total = len(rows)
    correct = sum(1 for row in rows if row["correct"] is True)
    limits = sum(1 for row in rows if row["limit_hit"] is True)
    generated = [row["generated_tokens"] for row in rows]
    latencies = [float(row["latency_seconds"]) for row in rows]
    prompt_tokens = [row["prompt_tokens"] for row in rows]
    total_seconds = math.fsum(latencies)
    total_tokens = sum(generated)
    return {
        "schema_version": 1,
        "method": method,
        "total": total,
        "correct": correct,
        "accuracy": correct / total,
        "limit_hit": limits,
        "possible_truncation": limits,
        "output_tokens": total_tokens,
        "total_generated_tokens": total_tokens,
        "total_prompt_tokens": sum(prompt_tokens),
        "mean_generated_tokens": statistics.fmean(generated),
        "median_generated_tokens": statistics.median(generated),
        "total_generation_seconds": total_seconds,
        "mean_latency_seconds": statistics.fmean(latencies),
        "median_latency_seconds": statistics.median(latencies),
        "tokens_per_second": total_tokens / total_seconds if total_seconds > 0 else None,
        "sample_ids": [row["sample_id"] for row in rows],
        "prompt_rule": common.math_prompt("{question}"),
        "extraction_rule": EXTRACTION_RULE,
        "truncation_rule": TRUNCATION_RULE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "threads": THREADS,
        "device": "cpu",
        "dtype": "float32",
        "enable_thinking": False,
        "seed": SEED,
        "protocol_sha256": rows[0]["protocol_sha256"],
    }


def mcnemar_exact_p(base_correct, lora_correct):
    """Two-sided exact McNemar test (binomial on discordant pairs)."""
    base_only = sum(1 for base, lora in zip(base_correct, lora_correct) if base and not lora)
    lora_only = sum(1 for base, lora in zip(base_correct, lora_correct) if lora and not base)
    pairs = base_only + lora_only
    if pairs == 0:
        return 1.0
    tail = min(base_only, lora_only)
    numerator = 2 * sum(math.comb(pairs, k) for k in range(tail + 1))
    return float(min(Fraction(1, 1), Fraction(numerator, 2 ** pairs)))


def paired_bootstrap(base_correct, lora_correct,
                     resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Paired bootstrap 95% CI for the accuracy delta, in percentage points."""
    import numpy as np
    base = np.asarray(base_correct, dtype=np.int8)
    lora = np.asarray(lora_correct, dtype=np.int8)
    if base.shape != lora.shape or base.size == 0:
        raise ValueError("Paired bootstrap needs two equal, non-empty correctness vectors")
    delta = (lora - base).astype(np.float64)
    size = delta.size
    generator = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=np.float64)
    chunk = 1000
    for start in range(0, resamples, chunk):
        count = min(chunk, resamples - start)
        indices = generator.integers(0, size, size=(count, size))
        estimates[start:start + count] = delta[indices].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return [float(low) * 100.0, float(high) * 100.0]


def compute_comparison(base_rows, lora_rows,
                       resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    if len(base_rows) != len(lora_rows) or not base_rows:
        raise ValueError("Comparison requires two equal, non-empty result sets")
    base_correct = [row["correct"] is True for row in base_rows]
    lora_correct = [row["correct"] is True for row in lora_rows]
    total = len(base_rows)
    base_count = sum(base_correct)
    lora_count = sum(lora_correct)
    base_accuracy = base_count / total
    lora_accuracy = lora_count / total
    base_only = sum(1 for base, lora in zip(base_correct, lora_correct) if base and not lora)
    lora_only = sum(1 for base, lora in zip(base_correct, lora_correct) if lora and not base)
    both_correct = sum(1 for base, lora in zip(base_correct, lora_correct) if base and lora)
    both_wrong = total - base_only - lora_only - both_correct
    delta = lora_accuracy - base_accuracy
    return {
        "schema_version": 1,
        "n_pairs": total,
        "base": {"correct": base_count, "total": total, "accuracy": base_accuracy},
        "lora": {"correct": lora_count, "total": total, "accuracy": lora_accuracy},
        "delta_accuracy_pp": delta * 100.0,
        "relative_improvement": delta / base_accuracy if base_accuracy > 0 else None,
        "relative_improvement_percent": (delta / base_accuracy * 100.0
                                         if base_accuracy > 0 else None),
        "paired": {
            "both_correct": both_correct,
            "base_only": base_only,
            "lora_only": lora_only,
            "both_wrong": both_wrong,
            "mcnemar_exact_p": mcnemar_exact_p(base_correct, lora_correct),
            "bootstrap_delta_95ci": paired_bootstrap(base_correct, lora_correct, resamples, seed),
            "bootstrap": {"resamples": resamples, "seed": seed},
        },
    }


# --------------------------------------------------------------------------- #
# final integrity check
# --------------------------------------------------------------------------- #
def _check_provenance(method, manifest, provenance):
    construction = provenance.get("construction")
    if not isinstance(construction, dict):
        raise ValueError(f"{method}: provenance is missing the model construction record")
    if provenance.get("protocol_sha256") != manifest["protocol_sha256"]:
        raise ValueError(f"{method}: provenance protocol hash differs from the frozen manifest")
    if provenance.get("model_generation_config") != manifest["model_generation_config"]:
        raise ValueError(f"{method}: provenance generation settings differ from the frozen manifest")
    if method == "base":
        if (construction.get("adapter_path") is not None
                or construction.get("residual_path") is not None
                or construction.get("peft")):
            raise ValueError("base: evaluation must use the plain base model with no adapter/residual")
        if construction.get("method") != "base":
            raise ValueError("base: construction method mismatch")
        return
    artifact = manifest["lora_artifact"]
    if construction.get("method") != "lora":
        raise ValueError("lora: construction method mismatch")
    adapter_source = construction.get("adapter_path")
    if not isinstance(adapter_source, str) or not adapter_source:
        raise ValueError("lora: evaluation did not load the formal vanilla trained adapter")
    if Path(adapter_source).resolve() != Path(artifact["adapter_path"]).resolve():
        raise ValueError("lora: evaluation did not load the formal vanilla trained adapter")
    if construction.get("adapter_sha256") != artifact["trained_adapter_sha256"]:
        raise ValueError("lora: adapter fingerprint differs from the frozen formal adapter")
    if construction.get("residual_path") is not None:
        raise ValueError("lora: vanilla LoRA must not restore a TaRA residual")
    if construction.get("training_global_step") != 50:
        raise ValueError("lora: adapter is not the 50-step trained adapter")
    if construction.get("peft") is not True:
        raise ValueError("lora: a PEFT adapter was not loaded")


def _check_method_rows(method, rows, manifest, dataset, provenance):
    _check_provenance(method, manifest, provenance)
    for index, row in enumerate(rows):
        _validate_row(method, index, row, manifest, dataset)
        source = dataset[index]
        gt = extract_ground_truth(source["answer"])
        prediction = extract_prediction(row["text"])
        if row["pred"] != prediction:
            raise ValueError(f"{method} row {index}: prediction is not the re-extracted raw text value")
        recomputed = prediction is not None and prediction == gt
        if row["correct"] is not recomputed:
            raise ValueError(f"{method} row {index}: correctness is not recomputed from raw text")


def check(output_dir=DEFAULT_OUTPUT, manifest=None):
    if manifest is None:
        manifest = preflight(output_dir)
    out = Path(output_dir).resolve()
    total = manifest["expected_rows"]
    dataset = full_dataset()
    if manifest["ordered_sample_ids"] != list(range(total)):
        raise ValueError("Manifest sample IDs are not the natural ordered test split")
    bundles = {}
    for method in METHODS:
        rows_path = out / method / f"eval_{total}.jsonl"
        rows = _read_complete_rows(rows_path, total)
        provenance_path = out / method / "provenance.json"
        if not provenance_path.is_file():
            raise FileNotFoundError(f"{method}: missing provenance.json")
        provenance = _json(provenance_path)
        _check_method_rows(method, rows, manifest, dataset, provenance)
        summary_path = out / method / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"{method}: missing summary.json")
        summary = _json(summary_path)
        if summary != summarize(method, rows):
            raise ValueError(f"{method}: summary.json does not match the recomputed raw rows")
        bundles[method] = {"rows": rows, "summary": summary, "provenance": provenance}

    base_rows, lora_rows = bundles["base"]["rows"], bundles["lora"]["rows"]
    for index, (base, lora) in enumerate(zip(base_rows, lora_rows)):
        if base["sample_id"] != lora["sample_id"]:
            raise ValueError(f"row {index}: sample IDs differ between base and lora")
        for field in ("question", "gt", "prompt_tokens"):
            if base[field] != lora[field]:
                raise ValueError(f"row {index}: {field} differs between base and lora")

    comparison = compute_comparison(base_rows, lora_rows,
                                    manifest["paired_analysis"]["bootstrap_resamples"],
                                    manifest["paired_analysis"]["bootstrap_seed"])
    integrity = {
        "schema_version": 1,
        "passed": True,
        "scope": manifest["scope"],
        "expected_rows": total,
        "methods": list(METHODS),
        "rows_per_method": total,
        "sample_ids_natural_and_equal": True,
        "questions_and_gt_equal": True,
        "prompt_token_counts_equal": True,
        "prompt_token_counts_match_manifest": True,
        "base_has_no_adapter_or_residual": True,
        "lora_uses_formal_50step_vanilla_adapter": True,
        "extraction_rule_equal": True,
        "generation_settings_equal": True,
        "raw_predictions_reextracted": True,
        "raw_correctness_recomputed": True,
        "summaries_recomputed": True,
        "comparison_recomputed": True,
        "protocol_sha256": manifest["protocol_sha256"],
        "reference_32": manifest["reference_32"],
        "resources": {method: {"peak_rss_bytes": bundles[method]["provenance"].get("peak_rss_bytes"),
                               "process_lifetime_peak_rss_bytes": bundles[method]["provenance"].get(
                                   "process_lifetime_peak_rss_bytes")}
                      for method in METHODS},
        "limitations": [
            "limit_hit is the conservative generated_tokens >= max_new_tokens proxy, not proof of semantic truncation.",
            "Greedy CPU/float32 numbers are not comparable to BF16/GPU serving numbers.",
            "The paired bootstrap is a fixed-seed percentile interval, not an analytic test.",
            "This check is a data-consistency receipt; it does not execute any model.",
        ],
    }
    _write_json(out / "comparison.json", comparison)
    _write_json(out / "integrity.json", integrity)
    print(json.dumps({"integrity": {key: integrity[key] for key in
                                    ("passed", "scope", "expected_rows", "protocol_sha256")},
                      "comparison": comparison}, ensure_ascii=False, indent=2), flush=True)
    return {"comparison": comparison, "integrity": integrity}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run_all(output_dir=DEFAULT_OUTPUT):
    manifest = preflight(output_dir)
    run("base", output_dir, manifest)
    run("lora", output_dir, manifest)
    return check(output_dir, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "base", "lora", "check", "all"))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--smoke", type=int, default=0, metavar="N",
                        help="1..8 question smoke manifest; requires a dedicated *smoke* output dir")
    args = parser.parse_args(argv)

    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    os.environ["HF_DATASETS_CACHE"] = str(ROOT / ".cache/huggingface/datasets")
    os.environ["HF_HUB_OFFLINE"] = "1"

    if args.smoke:
        if args.stage == "all":
            parser.error("--smoke cannot run 'all'")
        if not 1 <= args.smoke <= 8:
            parser.error("--smoke must be between 1 and 8 questions")
        limit, scope = args.smoke, "smoke"
    else:
        limit, scope = EXPECTED_ROWS, "full"

    if args.stage == "all":
        return run_all(args.output_dir)

    manifest = preflight(args.output_dir, limit, scope)
    if args.stage == "preflight":
        ids = manifest["ordered_sample_ids"]
        print(json.dumps({"preflight": "passed", "scope": scope,
                          "expected_rows": manifest["expected_rows"],
                          "dataset_fingerprint": manifest["dataset"]["fingerprint"],
                          "ordered_sample_ids_first_last": [ids[0], ids[-1]],
                          "protocol_sha256": manifest["protocol_sha256"],
                          "reference_32_matches": bool(manifest["reference_32"]),
                          "lora_adapter": manifest["lora_artifact"]["adapter_path"],
                          "lora_adapter_sha256": manifest["lora_artifact"]["trained_adapter_sha256"],
                          "formal_benchmark_started": False}, indent=2), flush=True)
        return manifest
    if args.stage == "base":
        return run("base", args.output_dir, manifest)
    if args.stage == "lora":
        return run("lora", args.output_dir, manifest)
    return check(args.output_dir, manifest)


if __name__ == "__main__":
    main()
