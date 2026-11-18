"""Unified evaluator for explicitly selected TRAIN dev rows and opt-in verification.

Importing this module never loads a dataset, model, or tokenizer. Generation stays
in common.generate; the full-test bridge reads the existing frozen manifest and
reuses gsm8k_full_benchmark's protocol verifier, never its hard-coded model loader.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

import efficient_llm.core.common as common  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_ground_truth, extract_prediction  # noqa: E402


def _hash_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hash_json(value):
    # Deliberately match the frozen fullbenchmark's hashing convention.
    return _hash_text(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _ids(values, name):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be an explicit ordered list")
    values = list(values)
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{name} must contain nonnegative integer IDs")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate IDs")
    return values


def _read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def verification_protocol(manifest_path):
    """Read and check an existing *full* frozen manifest, without model/data I/O.

    This does not authorize or start verification. evaluate_samples additionally
    requires phase='verification', explicit_verification=True and split='test'.
    A generic eval_gsm8k CLI is not full verification: it shuffles a test subset.
    The old fullbenchmark CLI cannot select arbitrary experiment adapters.
    """
    import gsm8k_full_benchmark as full

    path = Path(manifest_path)
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("scope") != "full" or manifest.get("expected_rows") != full.EXPECTED_ROWS:
        raise ValueError("verification requires the existing full frozen manifest, not a smoke/subset")
    dataset = manifest.get("dataset", {})
    if any(dataset.get(k) != v for k, v in {
        "name": "openai/gsm8k", "config": "main", "split": "test", "natural_order": True,
        "num_rows": full.EXPECTED_ROWS,
    }.items()):
        raise ValueError("frozen verification dataset must be natural-order full GSM8K test")
    ids = _ids(manifest.get("ordered_sample_ids"), "ordered_sample_ids")
    rows = manifest.get("rows", [])
    if ids != list(range(full.EXPECTED_ROWS)) or len(rows) != len(ids):
        raise ValueError("full verification IDs/rows are incomplete or reordered")
    if [row.get("sample_id") for row in rows] != ids:
        raise ValueError("frozen manifest row IDs disagree")
    if manifest.get("content_sha256") != _hash_json(rows):
        raise ValueError("frozen manifest content hash mismatch")
    if manifest.get("protocol_sha256") != full.protocol_sha256(manifest):
        raise ValueError("frozen protocol hash mismatch")
    expected = {"prompt_rule": common.math_prompt("{question}"),
                "extraction_rule": EXTRACTION_RULE, "truncation_rule": TRUNCATION_RULE,
                "threads": full.THREADS, "seed": full.SEED, "max_new_tokens": full.MAX_NEW_TOKENS,
                "device": "cpu", "dtype": "float32", "enable_thinking": False}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("frozen protocol differs from the existing formal rules")
    explicit = manifest.get("explicit_generation_kwargs", {})
    expected_explicit = {"max_new_tokens": full.MAX_NEW_TOKENS, "do_sample": False,
                         "temperature": 0.0, "top_p": 1.0, "top_k": 0}
    if any(explicit.get(key) != value for key, value in expected_explicit.items()):
        raise ValueError("frozen generation kwargs are not the existing greedy protocol")
    return {"manifest": manifest, "manifest_path": str(path.resolve()),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "protocol_sha256": manifest["protocol_sha256"],
            "execution": "explicit evaluate_samples with the experiment's residual-aware loaded model",
            "legacy_cli_limitation": "fullbenchmark CLI only supports frozen base/formal vanilla; "
                                     "eval_gsm8k CLI uses a shuffled test subset, not this full protocol"}


def _screen_manifest(context):
    """Validate the small, adapter-independent inline test-subset protocol."""
    manifest = context.get("screen_manifest")
    if (context.get("dataset_split") != "test" or not isinstance(manifest, dict)
            or manifest.get("schema_version") != 1 or manifest.get("scope") != "screen"):
        raise ValueError("screen requires an explicit test-subset screen_manifest")
    dataset = manifest.get("dataset", {})
    if any(dataset.get(key) != value for key, value in {"name": "openai/gsm8k", "config": "main", "split": "test"}.items()):
        raise ValueError("screen manifest must describe GSM8K test")
    count = _positive_int(manifest.get("expected_rows"), "screen expected_rows")
    ids = _ids(manifest.get("ordered_sample_ids"), "screen ordered_sample_ids")
    rows = manifest.get("rows")
    if (not isinstance(rows, list) or len(rows) != count or len(ids) != count
            or [row.get("sample_id") for row in rows] != ids
            or manifest.get("samples", count) != count
            or _ids(context.get("sample_ids"), "screen sample_ids") != ids):
        raise ValueError("screen count/ordered sample IDs disagree")
    if manifest.get("content_sha256") != _hash_json(rows) or context.get("data_hash") != manifest["content_sha256"]:
        raise ValueError("screen manifest/context content hash mismatch")
    if "ordered_sample_ids_sha256" in manifest and manifest["ordered_sample_ids_sha256"] != _hash_json(ids):
        raise ValueError("screen ordered IDs hash mismatch")
    rules = {"prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
             "truncation_rule": TRUNCATION_RULE, "max_new_tokens": 256, "enable_thinking": False}
    if any(manifest.get(key) != value for key, value in rules.items()):
        raise ValueError("screen prompt/extraction/truncation/generation protocol drift")
    explicit = manifest.get("explicit_generation_kwargs", {})
    if any(explicit.get(key) != value for key, value in {"max_new_tokens": 256, "do_sample": False,
            "temperature": 0.0, "top_p": 1.0, "top_k": 0}.items()):
        raise ValueError("screen requires the existing greedy256 generation protocol")
    for row in rows:
        _positive_int(row.get("prompt_tokens"), "screen prompt_tokens")
        if not isinstance(row.get("gt"), str) or extract_ground_truth("#### " + row["gt"]) != row["gt"]:
            raise ValueError("screen ground truth must be canonical numeric text")
        if row.get("gt_sha256") != _hash_text(row["gt"]):
            raise ValueError("screen ground truth hash mismatch")
    return manifest


def _validate_screen_rows(rows, manifest, *, raw=False):
    if len(rows) != manifest["expected_rows"]:
        raise ValueError("screen rows differ from manifest count")
    for source, expected in zip(rows, manifest["rows"]):
        question = source.get("question")
        gt = source.get("gt") if raw else extract_ground_truth(source.get("answer", ""))
        if (type(source.get("sample_id")) is not int or source["sample_id"] != expected["sample_id"]
                or not isinstance(question, str) or _hash_text(question) != expected.get("question_sha256")
                or gt != expected["gt"] or _hash_text(common.math_prompt(question)) != expected.get("prompt_sha256")):
            raise ValueError("screen row ID/question/GT/prompt differs from inline manifest")
        if raw and (source.get("prompt_tokens") != expected["prompt_tokens"]
                    or source.get("prompt_sha256") != expected["prompt_sha256"]
                    or source.get("question_sha256", expected["question_sha256"]) != expected["question_sha256"]):
            raise ValueError("screen raw prompt count/hash differs from manifest")


def _validate_selection(dataset, split, context):
    # Reject a test split before touching even an iterable's rows in screening.
    phase = context.get("phase", "screening")
    manifest_info = None
    if phase == "screening":
        if split != "train" or context.get("dataset_split") != "train":
            raise ValueError("screening dev must explicitly come from TRAIN, never test")
        wanted = _ids(context.get("dev_ids"), "dev_ids")
        train_ids = _ids(context.get("train_ids"), "train_ids")
        if set(wanted).intersection(train_ids):
            raise ValueError("TRAIN dev IDs overlap training IDs")
        if not isinstance(context.get("data_hash"), str) or not context["data_hash"]:
            raise ValueError("screening requires data_hash for comparison provenance")
    elif phase == "screen":
        if split != "test":
            raise ValueError("screen requires the explicit test subset split")
        wanted = _screen_manifest(context)["ordered_sample_ids"]
    elif phase == "verification":
        if split != "test" or context.get("explicit_verification") is not True:
            raise ValueError("full test requires explicit_verification=True and verification phase")
        if not context.get("manifest_path"):
            raise ValueError("verification requires manifest_path")
        manifest_info = verification_protocol(context["manifest_path"])
        wanted = manifest_info["manifest"]["ordered_sample_ids"]
    else:
        raise ValueError(f"unknown evaluation phase {phase!r}")
    if not wanted:
        raise ValueError("evaluation selection cannot be empty")
    samples = list(dataset)
    ids = _ids([row["sample_id"] for row in samples], "dataset sample_ids")
    if ids != wanted:
        raise ValueError("dataset sample IDs differ from explicit ordered selection")
    for row in samples:
        if not isinstance(row.get("question"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("dataset rows require question and answer strings")
        if extract_ground_truth(row["answer"]) is None:
            raise ValueError(f"invalid GSM8K ground truth for sample_id={row['sample_id']}")
    if phase == "screen":
        _validate_screen_rows(samples, context["screen_manifest"])
    if manifest_info:
        manifest = manifest_info["manifest"]
        fingerprint = getattr(dataset, "_fingerprint", context.get("dataset_fingerprint"))
        if fingerprint != manifest["dataset"]["fingerprint"]:
            raise ValueError("verification dataset fingerprint differs from frozen manifest")
        for row, frozen in zip(samples, manifest["rows"]):
            gt = extract_ground_truth(row["answer"])
            if (frozen.get("question_sha256") != _hash_text(row["question"])
                    or frozen.get("gt") != gt or frozen.get("gt_sha256") != _hash_text(gt)
                    or frozen.get("prompt_sha256") != _hash_text(common.math_prompt(row["question"]))):
                raise ValueError("verification source content differs from frozen manifest")
    return samples, manifest_info


def summarize_rows(rows, *, max_new_tokens):
    """Pure arbitrary-length raw checker and summary recomputation (no model I/O)."""
    _positive_int(max_new_tokens, "max_new_tokens")
    rows = list(rows)
    if not rows:
        raise ValueError("cannot summarize empty evaluation")
    _ids([row["sample_id"] for row in rows], "row sample IDs")
    for row in rows:
        if not isinstance(row["question"], str) or not isinstance(row["text"], str):
            raise ValueError("question/text must be strings")
        if not isinstance(row["gt"], str) or extract_ground_truth("#### " + row["gt"]) != row["gt"]:
            raise ValueError("ground truth must be a canonical numeric string")
        if row.get("prompt_sha256") != _hash_text(common.math_prompt(row["question"])):
            raise ValueError("raw prompt hash differs from the shared prompt rule")
        pred = extract_prediction(row["text"])
        if row.get("pred") != pred or type(row.get("correct")) is not bool or row["correct"] != (pred is not None and pred == row["gt"]):
            raise ValueError("raw prediction/correct disagrees with extraction")
        _positive_int(row["prompt_tokens"], "prompt_tokens")
        tokens = _positive_int(row["generated_tokens"], "generated_tokens")
        if tokens > max_new_tokens:
            raise ValueError("generated_tokens exceeds max_new_tokens")
        hit = tokens >= max_new_tokens
        if any(type(row.get(key)) is not bool or row[key] != hit for key in ("limit_hit", "possible_truncation")):
            raise ValueError("inconsistent truncation/limit flags")
        seconds = row["latency_seconds"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("latency must be positive and finite")
        if "tokens_per_second" in row and not math.isclose(row["tokens_per_second"], tokens / seconds, rel_tol=1e-9):
            raise ValueError("inconsistent tokens_per_second")
    tokens = [row["generated_tokens"] for row in rows]
    latencies = [row["latency_seconds"] for row in rows]
    correct = sum(row["correct"] for row in rows)
    return {"correct": correct, "total": len(rows), "accuracy": correct / len(rows),
            "output_tokens": sum(tokens), "total_generated_tokens": sum(tokens),
            "mean_generated_tokens": statistics.mean(tokens), "median_generated_tokens": statistics.median(tokens),
            "total_generation_seconds": sum(latencies), "generation_seconds": sum(latencies),
            "mean_latency_seconds": statistics.mean(latencies),
            "median_latency_seconds": statistics.median(latencies),
            "limit_hit": sum(row["limit_hit"] for row in rows),
            "possible_truncation": sum(row["possible_truncation"] for row in rows)}


def check_evaluation_rows(rows, summary):
    """Fail closed on raw/summary/rule drift; return a portable integrity receipt."""
    expected = summarize_rows(rows, max_new_tokens=summary["config"]["max_new_tokens"])
    for key, value in expected.items():
        if key == "generation_seconds" and key not in summary and summary["config"].get("phase") != "screen":
            continue  # Legacy TRAIN-dev/full summaries predate this display alias.
        actual = summary.get(key)
        if type(value) is float:
            valid = type(actual) in (int, float) and math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-12)
        else:
            valid = type(actual) is type(value) and actual == value
        if not valid:
            raise ValueError(f"summary/raw mismatch: {key}")
    if any(summary.get(key) != value for key, value in {
        "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
        "truncation_rule": TRUNCATION_RULE,
    }.items()):
        raise ValueError("summary extraction/prompt/truncation rules drift")
    if summary["config"].get("sample_ids") != [row["sample_id"] for row in rows]:
        raise ValueError("summary sample IDs disagree with raw")
    config, context = summary["config"], summary.get("context", {})
    if config.get("phase") == "screening":
        if config.get("split") != "train" or context.get("dataset_split") != "train":
            raise ValueError("screening summary is not explicitly TRAIN dev")
        dev_ids = _ids(context.get("dev_ids"), "dev_ids")
        train_ids = _ids(context.get("train_ids"), "train_ids")
        if dev_ids != config["sample_ids"] or set(dev_ids).intersection(train_ids):
            raise ValueError("summary TRAIN dev selection is inconsistent or overlaps training")
        if not summary.get("data_hash") or summary["data_hash"] != context.get("data_hash"):
            raise ValueError("summary data hash differs from context")
    elif config.get("phase") == "screen":
        manifest = _screen_manifest(context)
        if config.get("split") != "test" or config.get("max_new_tokens") != 256:
            raise ValueError("screen summary must use test and greedy256")
        if config.get("sample_ids") != manifest["ordered_sample_ids"] or summary.get("data_hash") != manifest["content_sha256"]:
            raise ValueError("screen summary IDs/content hash differ from manifest")
        _validate_screen_rows(rows, manifest, raw=True)
        bindings = _screen_bindings(context)
        if any(any(key in row for key in bindings) and any(row.get(key) != value for key, value in bindings.items()) for row in rows):
            raise ValueError("screen raw manifest/identity binding mismatch")
    elif config.get("phase") == "verification":
        if config.get("split") != "test" or context.get("explicit_verification") is not True:
            raise ValueError("summary verification lacks explicit test opt-in")
        protocol = summary.get("verification", {}).get("protocol_sha256")
        if not protocol or any(row.get("protocol_sha256") != protocol for row in rows):
            raise ValueError("summary/raw verification protocol hash mismatch")
        identity_sha = _hash_json(context.get("experiment_identity"))
        if (summary["verification"].get("experiment_identity_sha256") != identity_sha
                or any(row.get("experiment_identity_sha256") != identity_sha
                       or row.get("question_sha256") != _hash_text(row["question"]) for row in rows)):
            raise ValueError("summary/raw verification experiment identity or question hash mismatch")
    else:
        raise ValueError("unknown summary evaluation phase")
    if summary.get("raw_sha256") != _hash_json(rows):
        raise ValueError("raw content hash mismatch")
    return {"passed": True, "checked_rows": len(rows), "raw_sha256": summary["raw_sha256"],
            "checks": ["ordered_ids", "extraction", "token_counts", "truncation", "latencies", "summary", "rules"]}


def _atomic_json(path, value, *, replace=False):
    """Fsync a same-directory temporary then publish atomically (exclusive by default)."""
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def _verification_writer_lock(path):
    """Advisory process lock; retain its inode so waiters can never lock a new one.

    flock is released by the OS even on process death. The persistent empty lock
    file is not evidence of an active writer and must not be manually unlinked.
    """
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("verification writer is already active") from exc
        yield
    finally:
        os.close(descriptor)


def _verification_header(context, frozen, output_jsonl, summary_path, max_new_tokens):
    identity = context.get("experiment_identity")
    if not isinstance(identity, dict):
        raise ValueError("verification requires stable experiment_identity")
    for key in ("config_hash", "experiment_dir", "adapter_sha256", "adapter_config_sha256"):
        if not isinstance(identity.get(key), str) or not identity[key]:
            raise ValueError(f"experiment_identity requires {key}")
    for key in ("base_identity", "tokenizer_identity"):
        if not isinstance(identity.get(key), dict) or not identity[key]:
            raise ValueError(f"experiment_identity requires nonempty {key}")
    for key in ("residual_sha256", "residual_metadata_sha256"):
        if key not in identity or (identity[key] is not None and (not isinstance(identity[key], str) or not identity[key])):
            raise ValueError(f"experiment_identity requires explicit {key} (null for vanilla)")
    if (identity["residual_sha256"] is None) != (identity["residual_metadata_sha256"] is None):
        raise ValueError("residual weights and metadata identities must both be present or both null")
    # JSON round trip isolates immutable bindings from mutable caller dictionaries.
    identity = json.loads(json.dumps(identity, allow_nan=False))
    return {"experiment_identity": identity, "experiment_identity_sha256": _hash_json(identity),
            "protocol_sha256": frozen["protocol_sha256"], "manifest_sha256": frozen["manifest_sha256"],
            "max_new_tokens": max_new_tokens, "split": "test",
            "ordered_sample_ids_sha256": _hash_json(frozen["manifest"]["ordered_sample_ids"]),
            "output_jsonl": str(output_jsonl.resolve()), "summary_path": str(summary_path.resolve())}


def _validate_verification_row(row, index, samples, frozen, header):
    """Validate the exact natural-order prefix, following fullbenchmark's checks.

    Unlike its legacy method-specific validator this also re-extracts predictions
    and binds arbitrary experiment adapters to their stable identity digest.
    """
    if not isinstance(row, dict):
        raise ValueError(f"verification row {index} is not an object")
    expected = frozen["manifest"]["rows"][index]
    source = samples[index] if samples is not None else {"sample_id": expected["sample_id"], "question": row.get("question")}
    if (type(row.get("sample_id")) is not int or row["sample_id"] != source["sample_id"]
            or not isinstance(row.get("question"), str) or row.get("question") != source["question"]
            or row.get("question_sha256") != expected["question_sha256"]
            or row.get("question_sha256") != _hash_text(row["question"])
            or row.get("gt") != expected["gt"]
            or row.get("prompt_sha256") != expected["prompt_sha256"]
            or row.get("prompt_tokens") != expected["prompt_tokens"]):
        raise ValueError(f"verification row {index} differs from frozen source/prompt/ID")
    if (row.get("protocol_sha256") != header["protocol_sha256"]
            or row.get("experiment_identity_sha256") != header["experiment_identity_sha256"]):
        raise ValueError(f"verification row {index} protocol/experiment identity mismatch")
    summarize_rows([row], max_new_tokens=header["max_new_tokens"])
    _hash_json(row)  # Reject nonfinite extras before any possible tail repair.


def _verification_prefix(path, samples, frozen, header):
    """Read-only validation; return safe newline boundary without repairing yet.

    Only the final unterminated byte segment may be discarded. Every complete
    line must be valid, nonblank and in order before a caller may truncate tail.
    """
    if not path.exists():
        return [], 0, 0
    if not path.is_file() or path.is_symlink():
        raise ValueError("verification raw path must be a regular nonsymlink file")
    raw = path.read_bytes()
    boundary = len(raw) if raw.endswith(b"\n") else raw.rfind(b"\n") + 1
    lines = raw[:boundary].splitlines()
    if len(lines) > len(frozen["manifest"]["rows"]):
        raise ValueError("verification raw has more rows than frozen manifest")
    rows = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
            _validate_verification_row(row, index, samples, frozen, header)
        except (ValueError, KeyError, TypeError, UnicodeError) as exc:
            raise ValueError(f"invalid complete verification prefix row {index}: {exc}") from exc
        rows.append(row)
    return rows, boundary, len(raw)


def _verification_state(state_path, header):
    if not state_path.exists():
        return None
    if state_path.is_symlink() or not state_path.is_file():
        raise ValueError("verification state must be a regular nonsymlink file")
    state = _read_json(state_path)
    if (not isinstance(state, dict) or state.get("schema_version") != 1 or state.get("header") != header
            or state.get("header_sha256") != _hash_json(header)):
        raise ValueError("verification resume header/experiment/protocol/manifest mismatch")
    if state.get("status") not in ("in_progress", "completed"):
        raise ValueError("invalid verification state status")
    return state


def _completed_verification_result(output_jsonl, summary_path, frozen, context, header):
    """Caller holds the writer lock; validate completed files without source/model."""
    state = _verification_state(output_jsonl.parent / "verification_state.json", header)
    rows, boundary, size = _verification_prefix(output_jsonl, None, frozen, header)
    if state is None and size and not rows:
        raise ValueError("cannot infer missing verification header from unbound/partial raw")
    if not summary_path.exists():
        if state and state["status"] == "completed":
            raise ValueError("completed verification is missing its summary")
        return None
    if summary_path.is_symlink() or not summary_path.is_file():
        raise ValueError("verification summary must be a regular nonsymlink file")
    if boundary != size or len(rows) != frozen["manifest"]["expected_rows"]:
        raise ValueError("existing verification summary has incomplete raw results")
    summary = _read_json(summary_path)
    check_evaluation_rows(rows, summary)
    verification = summary.get("verification", {})
    for key, expected in (("protocol_sha256", header["protocol_sha256"]),
                          ("manifest_sha256", header["manifest_sha256"]),
                          ("experiment_identity_sha256", header["experiment_identity_sha256"]),
                          ("header_sha256", _hash_json(header))):
        if verification.get(key) != expected:
            raise ValueError(f"completed verification summary binding mismatch: {key}")
    if (summary["config"].get("phase") != "verification" or summary["config"].get("split") != "test"
            or summary["config"].get("max_new_tokens") != header["max_new_tokens"]
            or summary.get("data_hash") != frozen["manifest"]["content_sha256"]
            or summary.get("context", {}).get("experiment_identity") != context["experiment_identity"]):
        raise ValueError("completed verification summary configuration/identity mismatch")
    if state and state["status"] == "completed":
        if (state.get("completed_rows") != len(rows) or state.get("raw_sha256") != summary["raw_sha256"]
                or state.get("summary_sha256") != hashlib.sha256(summary_path.read_bytes()).hexdigest()):
            raise ValueError("completed verification receipt/hash mismatch")
    # Do not rewrite even an in_progress/missing state when a valid summary is
    # already present (e.g. crash after atomic summary publication).
    return {**summary, "status": "completed", "completed": True, "already_completed": True,
            "zero_generation": True, "rows_generated_this_invocation": 0,
            "verification": {**verification, "rows_generated_this_invocation": 0, "resumed_from_row": len(rows)},
            "generation_seconds": summary["total_generation_seconds"]}


def completed_verification_result(output_jsonl, summary_path, *, frozen, context):
    """Return an integrity-checked completed summary, or None for unfinished work.

    No model, tokenizer or dataset access; callers retain physical model/adapter
    hash checks. Missing headers may be inferred only from existing, valid rows
    already bound to this exact experiment and protocol. No raw/summary rewrite.
    """
    output_jsonl, summary_path = Path(output_jsonl), Path(summary_path)
    if context.get("phase") != "verification" or context.get("explicit_verification") is not True:
        raise ValueError("completed-result inspection requires explicit verification context")
    header = _verification_header(context, frozen, output_jsonl, summary_path, frozen["manifest"]["max_new_tokens"])
    if not output_jsonl.parent.exists():
        return None
    with _verification_writer_lock(output_jsonl.parent / "verification_state.lock"):
        return _completed_verification_result(output_jsonl, summary_path, frozen, context, header)


def _screen_bindings(context):
    return {"screen_manifest_sha256": _hash_json(context["screen_manifest"]),
            "screen_identity_sha256": _hash_json({"experiment_identity": context.get("experiment_identity"),
                                                 "provenance": context.get("provenance")})}


def _screen_prefix(path, context):
    """Validate every complete screen line before permitting tail repair/append."""
    if not path.exists():
        return [], 0, 0
    if path.is_symlink() or not path.is_file():
        raise ValueError("screen raw must be a regular nonsymlink file")
    raw = path.read_bytes()
    boundary = len(raw) if raw.endswith(b"\n") else raw.rfind(b"\n") + 1
    rows = [json.loads(line) for line in raw[:boundary].splitlines()]
    manifest = _screen_manifest(context)
    if len(rows) > manifest["expected_rows"]:
        raise ValueError("screen raw exceeds manifest count")
    _validate_screen_rows(rows, {**manifest, "expected_rows": len(rows)}, raw=True)
    bindings = _screen_bindings(context)
    if any(row.get(key) != value for row in rows for key, value in bindings.items()):
        raise ValueError("screen prefix manifest/experiment/provenance binding mismatch")
    if rows:
        summarize_rows(rows, max_new_tokens=256)
        _hash_json(rows)  # Reject nonfinite extras before truncating a fragment.
    return rows, boundary, len(raw)


def _completed_screen_result(output_jsonl, summary_path, context):
    manifest = _screen_manifest(context)
    if not summary_path.exists():
        return None
    if summary_path.is_symlink() or output_jsonl.is_symlink():
        raise ValueError("screen outputs must not be symlinks")
    raw = output_jsonl.read_bytes()
    if not raw.endswith(b"\n"):
        raise ValueError("completed screen raw has an incomplete trailing line")
    rows = [json.loads(line) for line in raw.splitlines()]
    summary = _read_json(summary_path)
    check_evaluation_rows(rows, summary)
    if (summary.get("config", {}).get("phase") != "screen"
            or summary.get("context", {}).get("screen_manifest") != manifest
            or summary.get("context", {}).get("provenance") != context.get("provenance")
            or summary.get("context", {}).get("experiment_identity") != context.get("experiment_identity")):
        raise ValueError("completed screen manifest/provenance/experiment identity differs from request")
    return {**summary, "status": "completed", "completed": True, "already_completed": True,
            "zero_generation": True, "rows_generated_this_invocation": 0}


def evaluate_samples(model, tokenizer, dataset, output_jsonl, summary_path, *, split,
                     max_new_tokens, context, resume=False):
    """Observe the unchanged evaluator through best-effort manifest tracking."""
    from efficient_llm.training.tracking.hooks import safe_sync_evaluation  # noqa: E402
    safe_sync_evaluation(output_jsonl, summary_path, context=context, event='evaluation_started')
    try:
        result = _evaluate_samples_impl(model, tokenizer, dataset, output_jsonl, summary_path,
            split=split, max_new_tokens=max_new_tokens, context=context, resume=resume)
    except BaseException:
        safe_sync_evaluation(output_jsonl, summary_path, context=context, event='evaluation_failed')
        raise
    safe_sync_evaluation(output_jsonl, summary_path, context=context, event='evaluation_completed')
    return result


def _evaluate_samples_impl(model, tokenizer, dataset, output_jsonl, summary_path, *, split,
                           max_new_tokens, context, resume=False):
    """Run explicit evaluation, automatically continuing verified full prefixes.

    The legacy resume flag is accepted for verification but is no longer needed:
    fresh starts, incomplete resumes and completed idempotent returns are decided
    from validated files. TRAIN-dev and ordinary test-subset screen stay separate,
    with no full-verification state. Callers retain physical artifact hash checks.
    """
    _positive_int(max_new_tokens, "max_new_tokens")
    if type(resume) is not bool:
        raise ValueError("resume must be boolean")
    phase = context.get("phase", "screening")
    if resume and phase != "verification":
        raise ValueError("resume is supported only for explicit verification, never screening")
    output_jsonl, summary_path = Path(output_jsonl), Path(summary_path)
    if output_jsonl.resolve() == summary_path.resolve():
        raise ValueError("raw and summary paths must differ")
    screen_rows = []
    if phase == "screen":
        if split != "test" or max_new_tokens != 256:
            raise ValueError("screen requires test split and max_new_tokens=256")
        completed = _completed_screen_result(output_jsonl, summary_path, context)
        if completed is not None:
            return completed
        screen_rows, _, _ = _screen_prefix(output_jsonl, context)
    if phase == "screening":
        for path in (output_jsonl, summary_path):
            if path.exists():
                raise FileExistsError(f"refusing existing evaluation output: {path}")
    if phase == "verification":
        if split != "test" or context.get("explicit_verification") is not True or not context.get("manifest_path"):
            raise ValueError("full test requires explicit verification context and manifest")
        inspection = verification_protocol(context["manifest_path"])
        if max_new_tokens != inspection["manifest"]["max_new_tokens"]:
            raise ValueError("verification generation length differs from frozen protocol")
        completed = completed_verification_result(output_jsonl, summary_path, frozen=inspection, context=context)
        if completed is not None:
            return completed
    if phase == "screen" and len(screen_rows) == context["screen_manifest"]["expected_rows"]:
        samples, frozen = screen_rows, None  # Complete raw can finalize without model/tokenizer/data.
    else:
        samples, frozen = _validate_selection(dataset, split, context)
    header = None
    if frozen:
        import gsm8k_full_benchmark as full
        manifest = frozen["manifest"]
        if max_new_tokens != manifest["max_new_tokens"]:
            raise ValueError("verification generation length differs from frozen protocol")
        header = _verification_header(context, frozen, output_jsonl, summary_path, max_new_tokens)
        full.verify_loaded_protocol(model, tokenizer, manifest)
        for source, expected in zip(samples, manifest["rows"]):
            chat = common.chat_text(tokenizer, [{"role": "user", "content": common.math_prompt(source["question"])}], True)
            ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            if (expected["chat_prompt_sha256"] != _hash_text(chat)
                    or expected["input_ids_sha256"] != _hash_json(ids) or expected["prompt_tokens"] != len(ids)):
                raise ValueError("verification rendered prompt differs from frozen manifest")
    if phase == "screen" and len(screen_rows) < len(samples):
        screen = context["screen_manifest"]
        explicit = screen["explicit_generation_kwargs"]
        if explicit.get("pad_token_id") != tokenizer.pad_token_id:
            raise ValueError("screen tokenizer pad identity differs from manifest")
        for source, expected in zip(samples, screen["rows"]):
            chat = common.chat_text(tokenizer, [{"role": "user", "content": common.math_prompt(source["question"])}], True)
            ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            if (expected.get("chat_prompt_sha256") != _hash_text(chat)
                    or expected.get("input_ids_sha256") != _hash_json(ids) or expected["prompt_tokens"] != len(ids)):
                raise ValueError("screen rendered prompt/token stream differs from manifest")
    context = json.loads(json.dumps(context, allow_nan=False))
    state_path = output_jsonl.parent / "verification_state.json"
    lock_path = output_jsonl.parent / "verification_state.lock"
    if frozen and any(path.resolve() in (state_path.resolve(), lock_path.resolve()) for path in (output_jsonl, summary_path)):
        raise ValueError("evaluation outputs cannot use reserved verification sidecar paths")
    for path in (output_jsonl, summary_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    lock = _verification_writer_lock(lock_path) if frozen else nullcontext()
    with lock:
        rows = []
        if frozen:
            completed = _completed_verification_result(output_jsonl, summary_path, frozen, context, header)
            if completed is not None:
                return completed
            state = _verification_state(state_path, header)
            rows, boundary, size = _verification_prefix(output_jsonl, samples, frozen, header)
            if state is None:
                if size and not rows:
                    raise ValueError("cannot infer missing verification header from unbound/partial raw")
                state = {"schema_version": 1, "status": "in_progress", "header": header,
                         "header_sha256": _hash_json(header)}
                # Existing nonempty raw was fully validated before inferring any
                # header; fresh absent/empty raw is safe regardless of resume flag.
                _atomic_json(state_path, state)
            if boundary != size:
                with output_jsonl.open("r+b") as stream:
                    stream.truncate(boundary)
                    stream.flush()
                    os.fsync(stream.fileno())
        elif summary_path.exists():
            raise FileExistsError("refusing existing completed evaluation summary")
        elif phase == "screen":
            rows, boundary, size = _screen_prefix(output_jsonl, context)
            if boundary != size:
                with output_jsonl.open("r+b") as stream:
                    stream.truncate(boundary)
                    stream.flush()
                    os.fsync(stream.fileno())
        resumed_from = len(rows)
        mode = "a" if (frozen or phase == "screen") and output_jsonl.exists() else "x"
        with output_jsonl.open(mode, encoding="utf-8") as stream:
            for index in range(resumed_from, len(samples)):
                source = samples[index]
                generated = common.generate(model, tokenizer, common.math_prompt(source["question"]), max_new_tokens=max_new_tokens)
                pred = extract_prediction(generated["text"])
                gt = extract_ground_truth(source["answer"])
                tokens = generated["generated_tokens"]
                row = {"sample_id": source["sample_id"], "question": source["question"], "gt": gt,
                       "text": generated["text"], "pred": pred, "correct": pred is not None and pred == gt,
                       "prompt_tokens": generated["prompt_tokens"], "generated_tokens": tokens,
                       "latency_seconds": generated["latency_seconds"],
                       "limit_hit": tokens >= max_new_tokens, "possible_truncation": tokens >= max_new_tokens,
                       "prompt_sha256": _hash_text(common.math_prompt(source["question"]))}
                if "tokens_per_second" in generated:
                    row["tokens_per_second"] = generated["tokens_per_second"]
                if frozen:
                    row.update(protocol_sha256=header["protocol_sha256"],
                               experiment_identity_sha256=header["experiment_identity_sha256"],
                               question_sha256=_hash_text(source["question"]))
                    _validate_verification_row(row, index, samples, frozen, header)
                else:
                    if phase == "screen":
                        row["question_sha256"] = _hash_text(source["question"])
                        row.update(_screen_bindings(context))
                        if row["prompt_tokens"] != context["screen_manifest"]["rows"][index]["prompt_tokens"]:
                            raise ValueError("screen generated prompt count differs from manifest")
                    summarize_rows([row], max_new_tokens=max_new_tokens)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                rows.append(row)
        if frozen:
            rows, boundary, size = _verification_prefix(output_jsonl, samples, frozen, header)
            if len(rows) != len(samples) or boundary != size:
                raise ValueError("verification raw is not complete after generation")
        else:
            rows = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
        summary = {**summarize_rows(rows, max_new_tokens=max_new_tokens),
                   "config": {"phase": phase, "dataset": "openai/gsm8k", "split": split,
                              "sample_ids": [row["sample_id"] for row in rows], "max_new_tokens": max_new_tokens},
                   "context": context, "data_hash": context.get("data_hash"),
                   "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                   "truncation_rule": TRUNCATION_RULE, "jsonl_path": str(output_jsonl), "raw_sha256": _hash_json(rows)}
        if frozen:
            summary["verification"] = {key: value for key, value in frozen.items() if key != "manifest"}
            summary["verification"].update(experiment_identity_sha256=header["experiment_identity_sha256"],
                                          header_sha256=state["header_sha256"], resumed_from_row=resumed_from,
                                          rows_generated_this_invocation=len(rows) - resumed_from)
            summary["data_hash"] = frozen["manifest"]["content_sha256"]
        if phase == "screen":
            summary.update(resumed_from_row=resumed_from, rows_generated_this_invocation=len(rows) - resumed_from,
                           zero_generation=resumed_from == len(rows))
        summary["integrity"] = check_evaluation_rows(rows, summary)
        _atomic_json(summary_path, summary)
        if frozen:
            state.update(status="completed", completed_rows=len(rows), raw_sha256=summary["raw_sha256"],
                         summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
            _atomic_json(state_path, state, replace=True)
        return summary
