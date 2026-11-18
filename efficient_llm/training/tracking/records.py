"""Read-only, model-free collection of experiment records.

This module deliberately has no MLflow dependency.  It never repairs JSONL tails,
creates evaluator locks, loads datasets/models, or changes source artifacts.
IDs describe recorded identities, not the current availability of weight files.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1
_HASH_FILES = {
    "adapter_model.safetensors": "adapter_sha256",
    "adapter_config.json": "adapter_config_sha256",
    "tara_residual.safetensors": "residual_sha256",
    "tara_residual.json": "residual_metadata_sha256",
}
_METADATA = ("checkpoint_snapshot.json", "epoch_checkpoints.json", "trainer_state.json",
             "config.json", "stage.json", "provenance.json", "sampling.json",
             "effective_sft_config.json", "training_tokens.json", "train_metrics.json",
             "status.json", "integrity.json", "dev_skipped.json", "parent_identity.json",
             "adapter/trainer_state.json")


def _hash(value):
    # Match the existing evaluator, including its default JSON separators.
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def _file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def _read(path, warnings, *, object_only=True):
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        # Fail closed on Python's otherwise permissive NaN parser.
        _hash(value)
        if object_only and not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        if not object_only and not isinstance(value, (dict, list)):
            raise ValueError("expected a JSON object or list")
        return value
    except (OSError, ValueError, TypeError) as exc:
        warnings.append(f"{path}: unreadable metadata: {exc}")
        return {}


def _rows(path):
    raw = Path(path).read_bytes()
    complete = not raw or raw.endswith(b"\n")
    boundary = len(raw) if complete else raw.rfind(b"\n") + 1
    rows = []
    for index, line in enumerate(raw[:boundary].splitlines()):
        if not line.strip():
            raise ValueError(f"blank JSONL row {index}")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row {index} is not an object")
        _hash(row)
        rows.append(row)
    return rows, complete


def _created(path, metadata):
    for value in metadata:
        if not isinstance(value, dict):
            continue
        for key in ("created_at", "started_at", "timestamp"):
            if value.get(key) is not None:
                return value[key]
    try:
        source = Path(path) / "config.json"
        return datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def _scope(config, path):
    # Directory evidence may exclude test artifacts; it NEVER establishes identity/lineage.
    components = {part.lower() for part in Path(path).parts}
    if config.get("synthetic") or any("synthetic" in part for part in components):
        return "synthetic"
    if config.get("smoke") or any("smoke" in part for part in components):
        return "smoke"
    if any(part in {"_mlflow_integration_v1", "_continuation_support_v1"} for part in components):
        return "synthetic"
    return "production"


def _active(path, warnings):
    owner = _read(Path(path) / ".attempt_owner.json", warnings)
    pid = owner.get("pid")
    if type(pid) is not int or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
        # Reject recycled PIDs if the producer recorded a process birth time.
        if owner.get("process_start_time") is not None:
            import psutil
            if abs(psutil.Process(pid).create_time() - owner["process_start_time"]) > 1:
                return None
        return pid
    except (OSError, ImportError, ValueError, ProcessLookupError):
        return None
    except Exception:  # e.g. psutil.NoSuchProcess; no stronger live-process claim.
        return None


def _locked(path):
    """Observe a pre-existing lock only; never open with O_CREAT or write it."""
    import fcntl
    try:
        with Path(path).open("rb") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    return False


def _common(kind, identity, path, config, snapshots):
    scope = _scope(config, path)
    explicit_created = any(isinstance(value, dict) and any(value.get(key) is not None for key in ("created_at", "started_at", "timestamp")) for value in snapshots.values())
    created = _created(path, snapshots.values()) if kind != "evaluation" or explicit_created else None
    created_source = "source_metadata" if explicit_created else ("source_config_mtime" if created is not None else "unknown")
    return {"schema_version": SCHEMA_VERSION, "kind": kind, "id": identity,
            "config": config, "source_paths": [str((Path(path) / name).resolve()) for name in snapshots],
            "snapshots": snapshots, "created_at": created, "created_at_source": created_source,
            "scope": scope, "tags": {"scope": scope}, "smoke": scope != "production",
            "method": config.get("method"), "rank": config.get("rank")}


def _base_record(identity, path, scope="production"):
    base_id = "base-" + _hash(identity)
    record = _common("model", base_id, path, {"base_identity": identity, "method": "base"}, {})
    record.update(model_id=base_id, base_id=base_id, training_id=None, parent_model_id=None,
                  checkpoint_path=None, expected_files={}, checkpoint_status="external",
                  status="external", self_contained=True, incremental=False,
                  scope=scope, tags={"scope": scope}, base_identity=identity,
                  active_writer=False, active_pid=None, created_at=None, created_at_source="unknown",
                  checkpoint_path_relative=None, checkpoint_managed=False)
    return record


def _training_ui(record):
    """Portable scalar UI fields, with original nested receipts left untouched."""
    snapshots = record["snapshots"]
    config = record["config"]
    sft = snapshots.get("effective_sft_config.json") or snapshots.get("config.json", {}).get("sft_config", {})
    sampling = record.get("sampling", {})
    micro = sft.get("per_device_train_batch_size", config.get("batch_size"))
    accum = sft.get("gradient_accumulation_steps", config.get("gradient_accumulation_steps"))
    params = {key: value for key, value in config.items() if type(value) in (str, int, float, bool)}
    for key in ("optim", "lr_scheduler_type", "learning_rate", "weight_decay", "max_steps", "num_train_epochs"):
        if sft.get(key) is not None:
            params[key] = sft[key]
    params.update({"micro_batch_size": micro, "gradient_accumulation_steps": accum,
                   "effective_batch_size": micro * accum if micro and accum else None,
                   "dataset": sampling.get("dataset", "unknown"), "dataset_split": sampling.get("split", "unknown")})
    record["params"] = {k: v for k, v in params.items() if type(v) in (str, int, float, bool)}
    raw_metrics = record.get("metrics", {})
    metrics = {k: v for k, v in raw_metrics.items() if type(v) in (int, float)}
    completed_steps = metrics.get("completed_steps", metrics.get("global_step"))
    if completed_steps is not None:
        metrics["optimizer_steps"] = completed_steps
    trainer = snapshots.get("adapter/trainer_state.json", {})
    if "completed_epochs" in metrics:
        metrics["actual_epochs"] = metrics["completed_epochs"]
    elif type(trainer.get("epoch")) in (int, float):
        metrics["actual_epochs"] = trainer["epoch"]
    if "optimizer_steps" not in metrics and type(trainer.get("global_step")) is int:
        metrics["optimizer_steps"] = trainer["global_step"]
    for key in ("train_seconds", "training_runtime", "train_runtime", "training_seconds"):
        if key in metrics:
            metrics["training_seconds"] = metrics[key]
            break
    record["metrics"] = metrics
    code = record.get("code_identity") or {}
    record["git_commit"] = code.get("git_commit") or "unknown"
    record["git_dirty"] = code.get("git_dirty", bool(code.get("git_worktree_status")))
    return record


def _relative_checkpoint(record, root):
    checkpoint = record.get("checkpoint_path")
    try:
        record["checkpoint_path_relative"] = str(Path(checkpoint).resolve().relative_to(Path(root).resolve())) if checkpoint else None
    except ValueError:
        record["checkpoint_path_relative"] = None
    return record


def _epoch_snapshot_training(path, config, snapshots, model, base, warnings):
    """Bind a checkpoint view to its one real TrainingRun, never another stage."""
    marker = snapshots["checkpoint_snapshot.json"]
    if (marker.get("schema_version") != 1 or marker.get("independent_training_stage") is not False
            or marker.get("optimizer_reinitialized") is not False
            or marker.get("scheduler_reinitialized") is not False):
        raise ValueError(f"{path}: invalid continuous epoch checkpoint marker")
    stage_id, model_id = marker.get("training_stage_id"), marker.get("model_id")
    if (not isinstance(stage_id, str) or not stage_id or not isinstance(model_id, str)
            or model_id != config.get("stage_id") or model_id == stage_id):
        raise ValueError(f"{path}: epoch model ID/training stage ID mismatch")
    for key in ("epoch", "global_step"):
        if type(marker.get(key)) is not int or marker[key] <= 0:
            raise ValueError(f"{path}: checkpoint {key} must be a positive integer")
    if model_id != f"{stage_id}-epoch-{marker['epoch']}":
        raise ValueError(f"{path}: epoch checkpoint identity disagrees with epoch")
    if not isinstance(marker.get("source_experiment"), str):
        raise ValueError(f"{path}: missing source training experiment")
    source = Path(marker["source_experiment"]).resolve()
    if source == Path(path).resolve() or (source / "checkpoint_snapshot.json").exists():
        raise ValueError(f"{path}: epoch snapshot source cannot be self/another snapshot")
    metrics = snapshots.get("train_metrics.json", {})
    state = snapshots.get("trainer_state.json", {})
    if (metrics.get("completed_steps") != marker["global_step"]
            or metrics.get("completed_epochs") != marker["epoch"]
            or (state and (state.get("global_step") != marker["global_step"]
                           or state.get("epoch") != marker["epoch"]))):
        raise ValueError(f"{path}: checkpoint marker differs from saved epoch/step")
    model.update(id=model_id, model_id=model_id, training_id="training-" + stage_id, training_stage_id=stage_id,
                 checkpoint_epoch=marker["epoch"], checkpoint_snapshot=marker,
                 independent_training_stage=False, source_training_experiment=str(source))
    source_config = _read(source / "config.json", warnings)
    if not source_config:
        warnings.append(f"{path}: source training metadata unavailable; retained model link, no invented TrainingRun")
        return None
    from efficient_llm.training.config import spec_hash  # noqa: E402
    clean = lambda value: {k: v for k, v in value.items() if k not in {"config_hash", "experiment_id"}}
    if (source_config.get("stage_id") != stage_id
            or marker.get("source_config_hash") != source_config.get("config_hash")
            or spec_hash(clean(source_config)) != marker["source_config_hash"]
            or spec_hash({**clean(config), "stage_id": stage_id}) != marker["source_config_hash"]
            or spec_hash(clean(config)) != config.get("config_hash")):
        raise ValueError(f"{path}: epoch checkpoint is not bound to the declared source configuration")
    training, source_model, source_base = _describe(source, warnings)
    source_provenance = source_model["snapshots"].get("provenance.json", {})
    provenance = snapshots.get("provenance.json", {})
    if (source_model["id"] != stage_id or base != source_base
            or provenance.get("tokenizer_identity") != source_provenance.get("tokenizer_identity")
            or snapshots.get("sampling.json") != source_model["snapshots"].get("sampling.json")):
        raise ValueError(f"{path}: epoch checkpoint base/tokenizer/data/source identity mismatch")
    model.update(active_pid=training.get("active_pid"), active_writer=training.get("active_writer", False))
    return training


def _describe(path, warnings):
    path = Path(path).resolve()
    snapshots = {name: _read(path / name, warnings, object_only=False) for name in _METADATA if (path / name).is_file()}
    config = snapshots.get("config.json", {})
    provenance = snapshots.get("provenance.json", {})
    stage = snapshots.get("stage.json") or provenance.get("stage", {})
    status = snapshots.get("status.json", {})
    integrity = snapshots.get("integrity.json", {})
    base = provenance.get("base_identity") or config.get("base_identity") or {}
    recorded = dict(stage.get("new_adapter_identity") or {})
    recorded.update({key: provenance[key] for key in _HASH_FILES.values() if key in provenance})
    # Keep identity stable after prune.  Do not fall back to live weight bytes for ID.
    identity = {key: recorded.get(key) for key in _HASH_FILES.values()}
    if stage.get("stage_id") or config.get("stage_id"):
        model_id = str(stage.get("stage_id") or config["stage_id"])
    elif identity.get("adapter_sha256"):
        model_id = "model-" + _hash({"base_identity": base, **identity})
    else:
        stable_config = {k: v for k, v in config.items() if k not in {"experiment_id", "output_dir", "experiment_dir"}}
        model_id = "model-config-" + _hash(stable_config)
        warnings.append(f"{path}: missing recorded adapter identity; model ID uses config content, not directory suffix")
    checkpoint = path / "adapter"
    expected = {}
    # Integrity file records have immutable sizes, even after manual pruning.
    integrity_keys = {"adapter_model.safetensors": "adapter", "adapter_config.json": "adapter_config",
                      "tara_residual.safetensors": "residual"}
    for name, key in _HASH_FILES.items():
        receipt = integrity.get(integrity_keys.get(name, "")) or {}
        sha = recorded.get(key) or receipt.get("sha256")
        if sha:
            expected[name] = {"sha256": sha, "bytes": receipt.get("bytes")}
    checkpoint_status = "available"
    required = {"adapter_model.safetensors", "adapter_config.json"}
    if config.get("guided_rank", 0):
        required |= {"tara_residual.safetensors", "tara_residual.json"}
    if not required.issubset(expected):
        checkpoint_status = "incomplete"
    for name, record in expected.items():
        candidate = checkpoint / name
        if not candidate.is_file():
            if checkpoint_status != "corrupt":
                checkpoint_status = "missing"
            continue
        actual = _file(candidate)
        if actual["sha256"] != record["sha256"] or (record["bytes"] is not None and actual["bytes"] != record["bytes"]):
            checkpoint_status = "corrupt"
            warnings.append(f"{candidate}: checkpoint hash/size mismatch")
        if record["bytes"] is None:
            record["bytes"] = actual["bytes"]
    active_pid = _active(path, warnings)
    training_id = "training-" + model_id
    common = _common("training", training_id, path, config, snapshots)
    metrics = snapshots.get("train_metrics.json", {})
    training_status = "completed" if metrics.get("completed_steps", 0) > 0 and identity.get("adapter_sha256") else "incomplete"
    overall = status.get("status", "incomplete")
    if overall in {"running", "in_progress"} and not active_pid:
        overall = "incomplete"
    common.update(training_id=training_id, model_id=model_id, status=overall,
                  training_status=training_status, overall_status=status.get("status"),
                  metrics=metrics, sampling=snapshots.get("sampling.json", provenance.get("sampling", {})),
                  code_identity={"source_files": provenance.get("source_files", {}),
                                 "git_worktree_status": provenance.get("git_worktree_status"),
                                 "git_commit": provenance.get("git_commit"),
                                 "git_dirty": provenance.get("git_dirty", bool(provenance.get("git_worktree_status")))},
                  active_pid=active_pid, active_writer=bool(active_pid))
    curve = path / "train_curve.jsonl"
    if curve.is_file():
        try:
            common["loss_curve"], _ = _rows(curve)
            common["source_paths"].append(str(curve))
        except (ValueError, OSError, TypeError) as exc:
            warnings.append(f"{curve}: {exc}")
    model = _common("model", model_id, path, config, snapshots)
    model.update(model_id=model_id, training_id=training_id, parent_model_id=None,
                 base_id="base-" + _hash(base) if base else None, base_identity=base,
                 checkpoint_path=str(checkpoint), expected_files=expected,
                 checkpoint_status=checkpoint_status, status=checkpoint_status,
                 self_contained=True, incremental=False, active_pid=active_pid,
                 active_writer=bool(active_pid), training_status=training_status)
    parent_identity = stage.get("parent_adapter_identity") or config.get("parent_identity") or snapshots.get("parent_identity.json")
    parent_path = stage.get("parent_experiment") or config.get("parent_experiment")
    model["parent_identity"] = parent_identity
    model["parent_experiment"] = parent_path
    if not parent_identity and not parent_path:
        model["parent_model_id"] = model["base_id"]
    for record, receipt in ((common, path / "status.json"), (model, path / "train_metrics.json")):
        if receipt.is_file() and (record is model and training_status == "completed" or record is common and overall in {"completed", "failed"}):
            record["completed_at"] = datetime.fromtimestamp(receipt.stat().st_mtime, timezone.utc).isoformat()
            record["completed_at_source"] = "source_" + receipt.stem + "_mtime"
    training = _training_ui(common)
    if "checkpoint_snapshot.json" in snapshots:
        training = _epoch_snapshot_training(path, config, snapshots, model, base, warnings)
    elif config.get("save_each_epoch") and metrics.get("completed_epochs") is not None:
        model["checkpoint_epoch"] = metrics["completed_epochs"]
    return training, model, base


def _resolve_parent(model, models, warnings):
    parent_path, identity = model.get("parent_experiment"), model.get("parent_identity")
    if not parent_path and not identity:
        return
    candidates = []
    files = (identity or {}).get("files", {})
    strong_identity = bool((identity or {}).get("adapter_sha256") or any(
        name.startswith("adapter_model.") and receipt.get("sha256") for name, receipt in files.items()))
    def path_matches(other):
        return bool(parent_path and Path(parent_path).resolve() in {
            Path(other["checkpoint_path"]).resolve(), Path(other["checkpoint_path"]).parent.resolve()})
    for other in models:
        if other["model_id"] == model["model_id"]:
            continue
        # A moved checkpoint retains its content identity. An explicit old/new
        # path is only a hint when adapter fingerprints provide stronger proof.
        if not strong_identity and parent_path and not path_matches(other):
            continue
        if identity and identity.get("base_identity") and identity["base_identity"] != other.get("base_identity"):
            continue
        if files:
            # Match every recorded parent file. Non-checkpoint metadata is also proof.
            good = True
            for filename, receipt in files.items():
                expected = other["expected_files"].get(filename)
                if expected is None:
                    source_name = "config.json" if filename == "experiment_config.json" else filename
                    source = Path(other["checkpoint_path"]) / source_name
                    if not source.is_file():
                        source = source.parent.parent / source_name
                    expected = _file(source) if source.is_file() else {}
                if not receipt.get("sha256") or receipt["sha256"] != expected.get("sha256"):
                    good = False
                    break
            if not good:
                continue
        elif identity:
            expected_sha = identity.get("adapter_sha256")
            if not expected_sha or expected_sha != other["expected_files"].get("adapter_model.safetensors", {}).get("sha256"):
                continue
        candidates.append(other)
    # Byte-identical copies with one stable ID are not multiple identities.
    by_id = {candidate["model_id"]: candidate for candidate in candidates}
    if len(by_id) > 1:
        stage_hint = (identity or {}).get("stage_id") or model["config"].get("parent_stage_id")
        explicit_stage = {key: value for key, value in by_id.items() if key == stage_hint}
        explicit_path = {candidate["model_id"]: candidate for candidate in candidates if path_matches(candidate)}
        if len(explicit_stage) == 1:
            by_id = explicit_stage
        elif len(explicit_path) == 1:
            by_id = explicit_path
    if len(by_id) == 1:
        model["parent_model_id"] = next(iter(by_id))
    else:
        warnings.append(f"{model['id']}: unresolved/ambiguous explicit parent; no rank/path-similarity inference")


def _frozen(root, context, warnings):
    from efficient_llm.training.evaluation_runner import verification_protocol  # noqa: E402
    default = Path(root) / "outputs/gsm8k_full_v1/manifest.json"
    specified = context.get("manifest_path") or default
    info = verification_protocol(specified)
    if default.is_file():
        canonical = verification_protocol(default)
        if info["protocol_sha256"] != canonical["protocol_sha256"] or info["manifest"]["content_sha256"] != canonical["manifest"]["content_sha256"]:
            raise ValueError("evaluation differs from the designated frozen full protocol")
    return info


def _protocol_metadata(phase, summary, context, model):
    import efficient_llm.core.common as common  # noqa: E402
    from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402
    provenance = context.get("provenance") or model["snapshots"].get("provenance.json", {})
    tokenizer = provenance.get("tokenizer_identity") or model["snapshots"].get("provenance.json", {}).get("tokenizer_identity", {})
    decoding = provenance.get("decoding", {})
    max_tokens = summary.get("config", {}).get("max_new_tokens", context.get("max_new_tokens", model["config"].get("max_new_tokens", 256)))
    explicit = {"max_new_tokens": max_tokens, "do_sample": False, "temperature": 0., "top_p": 1., "top_k": 0}
    explicit.update(decoding.get("explicit_generation_kwargs", {}))
    explicit["max_new_tokens"] = max_tokens
    pad = tokenizer.get("special_token_ids", {}).get("pad_token_id")
    if "pad_token_id" not in explicit and pad is not None:
        explicit["pad_token_id"] = pad
    return {"schema_version": 1, "phase": phase, "split": "train" if phase == "screening" else "test",
            "max_new_tokens": max_tokens,
            "prompt_rule": summary.get("prompt_rule", common.math_prompt("{question}")),
            "extraction_rule": summary.get("extraction_rule", EXTRACTION_RULE),
            "truncation_rule": summary.get("truncation_rule", TRUNCATION_RULE),
            "tokenizer_identity": tokenizer, "explicit_generation_kwargs": explicit,
            "enable_thinking": decoding.get("enable_thinking", False), "device": "cpu", "dtype": "float32"}


def _attach_protocol(record, protocol):
    record["protocol"] = protocol
    record["decoding"] = protocol.get("explicit_generation_kwargs", {})
    record["prompt_rule"] = protocol.get("prompt_rule")
    record["tokenizer_identity"] = protocol.get("tokenizer_identity", {})
    record["extraction_rule"] = protocol.get("extraction_rule")
    record["truncation_rule"] = protocol.get("truncation_rule")
    record["protocol_schema_version"] = 1
    record["prompt_rule_sha256"] = _hash(protocol.get("prompt_rule"))
    record["tokenizer_identity_sha256"] = _hash(protocol.get("tokenizer_identity", {}))
    record["extraction_rule_sha256"] = _hash(protocol.get("extraction_rule"))
    record["extractor_version"] = "rule-sha256:" + record["extraction_rule_sha256"]
    record["decoding_sha256"] = _hash(protocol.get("explicit_generation_kwargs", {}))


def _evaluation(raw_path, summary_path, model, root, warnings, *, legacy=None, context_override=None, status_hint=None):
    from efficient_llm.training.evaluation_runner import check_evaluation_rows, verification_protocol, _verification_header, _completed_verification_result  # noqa: E402
    raw_path, summary_path = Path(raw_path), Path(summary_path)
    summary = _read(summary_path, warnings)
    state = _read(raw_path.parent / "verification_state.json", warnings)
    context = summary.get("context") or context_override or {}
    phase = summary.get("config", {}).get("phase") or context.get("phase")
    if legacy or raw_path.parent.name == "full_verification" or state:
        phase = "verification"
    elif raw_path.name == "dev_eval.jsonl":
        phase = "screening"
    else:
        phase = phase or "screen"
    # Use immutable protocol/output identity, never raw length/hash/summary completion.
    protocol_sha = summary.get("verification", {}).get("protocol_sha256") or state.get("header", {}).get("protocol_sha256")
    if phase == "verification" and not protocol_sha:
        manifest_path = (legacy or {}).get("manifest_path") or Path(root) / "outputs/gsm8k_full_v1/manifest.json"
        protocol_sha = _read(manifest_path, warnings).get("protocol_sha256")
    protocol = _protocol_metadata(phase, summary, context, model)
    if phase != "verification":
        protocol_sha = _hash(protocol)
    try:
        output_identity = str(raw_path.resolve().relative_to(Path(root).resolve()))
    except ValueError:
        output_identity = str(raw_path.resolve())
    identity = evaluation_id(model["id"], protocol_sha, output_identity, phase=phase)
    snapshots = {summary_path.name: summary} if summary else {}
    if state:
        snapshots["verification_state.json"] = state
    result = _common("evaluation", identity, raw_path.parent, summary.get("config", {}), snapshots)
    result.update(model_id=model["id"], training_id=model.get("training_id"),
                  scope=model["scope"], tags={"scope": model["scope"]}, smoke=model["smoke"],
                  phase=phase, split="train" if phase == "screening" else "test",
                  evaluation_scope={"screening": "dev", "screen": "screen", "verification": "full"}[phase],
                  protocol_sha256=protocol_sha, manifest_sha256=None, status="incomplete",
                  verified_full_test=False, validation_errors=[], metrics={}, rows_metadata=[],
                  raw_path=str(raw_path.resolve()), summary_path=str(summary_path.resolve()),
                  active_writer=_locked(raw_path.parent / "verification_state.lock") or bool(model.get("active_pid")),
                  active_pid=model.get("active_pid"))
    _attach_protocol(result, protocol)
    result["source_paths"] = sorted(set(result["source_paths"] + [str(raw_path.resolve())]))
    if summary_path.is_file():
        result["completed_at"] = datetime.fromtimestamp(summary_path.stat().st_mtime, timezone.utc).isoformat()
        result["completed_at_source"] = "source_summary_mtime"
    if status_hint in {"running", "started"}:
        # A hook executing in the writer process supplies real process evidence.
        result["active_pid"] = os.getpid()
        result["active_writer"] = True
    try:
        rows, complete = _rows(raw_path) if raw_path.is_file() else ([], False)
        result["rows_metadata"] = rows
        result["observed_rows"] = len(rows)
        result["raw_file"] = _file(raw_path) if raw_path.is_file() else None
        if not complete or not summary:
            result["status"] = "running" if result["active_writer"] else "incomplete"
            result["validation_errors"].append("missing summary or incomplete trailing JSONL row")
            return result
        if legacy:
            import gsm8k_full_benchmark as full
            info = _frozen(root, {"manifest_path": legacy["manifest_path"]}, warnings)
            manifest, provenance, method = info["manifest"], legacy["provenance"], legacy["method"]
            if len(rows) != 1319 or [r.get("sample_id") for r in rows] != list(range(1319)):
                raise ValueError("legacy full evaluation is not the complete 1319 natural-order IDs")
            # Frozen manifest supplies source GT; question bytes are independently hash-bound below.
            dataset = [{"question": row.get("question"), "answer": "#### " + expected["gt"]}
                       for row, expected in zip(rows, manifest["rows"])]
            for row, expected in zip(rows, manifest["rows"]):
                if hashlib.sha256(row["question"].encode()).hexdigest() != expected["question_sha256"]:
                    raise ValueError("legacy question hash differs from frozen source")
            full._check_method_rows(method, rows, manifest, dataset, provenance)
            if summary != full.summarize(method, rows):
                raise ValueError("legacy summary differs from original fullbenchmark recomputation")
            # Lossless in-memory adaptation to the modern generic checker. Original rows unchanged.
            from efficient_llm.training.evaluation_runner import summarize_rows  # noqa: E402
            adapted = {**summarize_rows(rows, max_new_tokens=manifest["max_new_tokens"]),
                       "config": {"max_new_tokens": manifest["max_new_tokens"], "phase": "screening", "split": "train", "sample_ids": list(range(1319))},
                       "context": {"dataset_split": "train", "dev_ids": list(range(1319)), "train_ids": [], "data_hash": manifest["content_sha256"]},
                       "data_hash": manifest["content_sha256"], "raw_sha256": _hash(rows),
                       **{key: summary[key] for key in ("prompt_rule", "extraction_rule", "truncation_rule")}}
            result["integrity"] = check_evaluation_rows(rows, adapted)
            result["legacy_schema_adapter"] = "read-only generic scoring check; original fullbenchmark validators establish full-test provenance"
            result["snapshots"]["provenance.json"] = provenance
            result["snapshots"]["manifest.json"] = manifest
            result["manifest_sha256"] = info["manifest_sha256"]
            _attach_protocol(result, full.protocol_view(manifest))
            result["status"], result["verified_full_test"] = "verified", True
        else:
            result["integrity"] = check_evaluation_rows(rows, summary)
            result["status"] = "completed"
            if phase == "verification":
                info = _frozen(root, context, warnings)
                header = _verification_header(context, info, raw_path, summary_path, info["manifest"]["max_new_tokens"])
                # This private helper is pure read-only. NEVER call its public lock-creating wrapper.
                checked = _completed_verification_result(raw_path, summary_path, info, context, header)
                if checked is None or len(rows) != 1319 or [r["sample_id"] for r in rows] != list(range(1319)):
                    raise ValueError("verification does not contain all 1319 frozen IDs")
                identity_context = context.get("experiment_identity", {})
                recorded_identity = model["snapshots"].get("provenance.json", {})
                for key in ("adapter_sha256", "adapter_config_sha256", "residual_sha256", "residual_metadata_sha256"):
                    if key in recorded_identity and identity_context.get(key) != recorded_identity[key]:
                        raise ValueError("verification adapter identity differs from source model")
                if model.get("base_identity") and identity_context.get("base_identity") != model["base_identity"]:
                    raise ValueError("verification base identity differs from source model")
                if model["config"].get("config_hash") and identity_context.get("config_hash") != model["config"]["config_hash"]:
                    raise ValueError("verification config identity differs from source model")
                if recorded_identity.get("tokenizer_identity") and identity_context.get("tokenizer_identity") != recorded_identity["tokenizer_identity"]:
                    raise ValueError("verification tokenizer identity differs from source model")
                result["manifest_sha256"] = info["manifest_sha256"]
                import gsm8k_full_benchmark as full
                _attach_protocol(result, full.protocol_view(info["manifest"]))
                result["snapshots"]["frozen_manifest.json"] = info["manifest"]
                result["status"], result["verified_full_test"] = "verified", True
        result["metrics"] = {key: value for key, value in summary.items() if type(value) in (int, float)}
        result["metrics"]["answer_extraction_failure_count"] = sum(row.get("pred") is None for row in rows)
        result["answer_extraction_failure_count"] = result["metrics"]["answer_extraction_failure_count"]
        for key in ("accuracy", "correct", "total"):
            result[key] = summary.get(key)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        result["status"] = "invalid" if summary else "incomplete"
        result["verified_full_test"] = False
        result["validation_errors"].append(str(exc))
        warnings.append(f"{raw_path}: evaluation validation failed: {exc}")
    return result


def _evaluations(path, model, root, warnings):
    path = Path(path)
    pairs = set()
    if (path / "dev_eval.jsonl").exists() or (path / "dev_summary.json").exists():
        pairs.add((path / "dev_eval.jsonl", path / "dev_summary.json"))
    for candidate in path.rglob("eval.jsonl"):
        if "adapter" not in candidate.relative_to(path).parts and "init" not in candidate.relative_to(path).parts:
            pairs.add((candidate, candidate.parent / "summary.json"))
    for candidate in path.rglob("summary.json"):
        if candidate.parent != path and "adapter" not in candidate.relative_to(path).parts:
            pairs.add((candidate.parent / "eval.jsonl", candidate))
    # Nested epoch checkpoints own their evaluations, not their enclosing run.
    def owned(raw):
        owner = next((p for p in (raw.parent, *raw.parent.parents)
                      if (p / "config.json").is_file()), None)
        return owner is not None and owner.resolve() == path.resolve()
    return [_evaluation(raw, summary, model, root, warnings)
            for raw, summary in sorted(pairs) if owned(raw)]


def _historical(root, warnings, output=None):
    root = Path(root)
    output = Path(output) if output else root / "outputs/gsm8k_full_v1"
    manifest_path = output / "manifest.json"
    manifest = _read(manifest_path, warnings)
    if not manifest:
        return []
    records = []
    base_identity = manifest.get("model_identity") or manifest.get("base_identity")
    if not base_identity:
        warnings.append(f"{manifest_path}: missing historical base identity")
        return records
    base = _base_record(base_identity, output)
    base["snapshots"] = {"manifest.json": manifest}
    base["source_paths"] = [str(manifest_path.resolve())]
    records.append(base)
    artifact = manifest.get("lora_artifact", {})
    adapter_path = artifact.get("adapter_path")
    models = {"base": base}
    if adapter_path and artifact.get("trained_adapter_sha256"):
        # The frozen manifest, not benchmark folder names, identifies historical formal vanilla.
        adapter = Path(adapter_path)
        config = _read(adapter / "adapter_config.json", warnings) or artifact.get("adapter_config", {})
        model_id = "model-" + _hash({"base_identity": base_identity, "adapter_sha256": artifact["trained_adapter_sha256"]})
        model = _common("model", model_id, adapter.parent,
                        {"method": "vanilla", "rank": config.get("r"), "base_identity": base_identity}, {})
        expected = {"adapter_model.safetensors": {"sha256": artifact["trained_adapter_sha256"], "bytes": artifact.get("adapter_bytes")}}
        if adapter.is_dir() and (adapter / "adapter_config.json").is_file():
            expected["adapter_config.json"] = _file(adapter / "adapter_config.json")
        checkpoint_status = "available" if all((adapter / name).is_file() for name in expected) and (adapter / "adapter_config.json").is_file() else "missing"
        if artifact.get("adapter_config") and config != artifact["adapter_config"]:
            checkpoint_status = "corrupt"
            warnings.append(f"{adapter}: adapter config content differs from frozen historical manifest")
        if not (adapter / "adapter_config.json").is_file():
            warnings.append(f"{adapter}: historical adapter config file missing; frozen config content retained but original byte hash unavailable")
        for name, receipt in expected.items():
            if (adapter / name).is_file() and _file(adapter / name)["sha256"] != receipt["sha256"]:
                checkpoint_status = "corrupt"
        model.update(model_id=model_id, base_id=base["id"], parent_model_id=base["id"],
                     training_id="training-" + model_id, checkpoint_path=str(adapter.resolve()),
                     expected_files=expected, checkpoint_status=checkpoint_status, status=checkpoint_status,
                     self_contained=True, incremental=False, active_pid=None, active_writer=False,
                     snapshots={"frozen_lora_artifact": artifact, "adapter_config.json": config},
                     source_paths=[str(manifest_path.resolve()), str(adapter.resolve())])
        training_snapshots = {}
        for name in ("provenance.json", "train_metrics.json", "config.json", "sampling.json", "train_result.json"):
            value = _read(adapter.parent / name, warnings)
            if value:
                training_snapshots[name] = value
        # Formal-v1 predates PEFT runner filenames; archive its actual nested receipts.
        for candidate in sorted((adapter.parent / "training").glob("*.json")):
            if candidate.name.startswith("train_manifest_"):
                try:
                    value = json.loads(candidate.read_text(encoding="utf-8"))
                    _hash(value)
                    training_snapshots[str(candidate.relative_to(adapter.parent))] = value
                except (OSError, ValueError, TypeError) as exc:
                    warnings.append(f"{candidate}: historical training rows unreadable: {exc}")
            else:
                value = _read(candidate, warnings)
                if value:
                    training_snapshots[str(candidate.relative_to(adapter.parent))] = value
        for name in ("adapter/trainer_state.json", "adapter/train_results.json"):
            value = _read(adapter.parent / name, warnings)
            if value:
                training_snapshots[name] = value
        old_summary = next((value for key, value in training_snapshots.items()
                            if key.endswith("_summary.json") and isinstance(value, dict)), {})
        training_config = {**model["config"], **old_summary.get("config", {})}
        training = _common("training", model["training_id"], adapter.parent, training_config, training_snapshots)
        training.update(training_id=model["training_id"], model_id=model_id, status="completed",
                        training_status="completed", metrics={"completed_steps": artifact.get("training_global_step"),
                        **{k: v for k, v in old_summary.items() if type(v) in (int, float)}},
                        sampling=training_snapshots.get("training/training_subset_identity.json", {}),
                        loss_curve=old_summary.get("steps", []),
                        code_identity=old_summary.get("provenance", old_summary.get("code_identity", {})),
                        limitations=["Historical metadata fields not present in source are not reconstructed or invented."])
        if not old_summary or not training.get("sampling"):
            warnings.append(f"{adapter.parent}: historical training metadata incomplete; frozen checkpoint/50-step evidence retained")
        _training_ui(training)
        if training["git_commit"] == "unknown":
            warnings.append(f"{adapter.parent}: historical git_commit not recorded; retained as unknown, never inferred from current HEAD")
        old_summary_path = next((adapter.parent / key for key in training_snapshots if key.endswith("_summary.json")), None)
        if old_summary_path and old_summary_path.is_file():
            completed = datetime.fromtimestamp(old_summary_path.stat().st_mtime, timezone.utc).isoformat()
            training.update(completed_at=completed, completed_at_source="source_training_summary_mtime")
            model.update(completed_at=completed, completed_at_source="source_training_summary_mtime")
        _relative_checkpoint(model, root)
        records.extend([training, model])
        models["lora"] = model
    else:
        warnings.append(f"{manifest_path}: historical LoRA source path/hash missing")
    for method, model in models.items():
        raw, summary = output / method / "eval_1319.jsonl", output / method / "summary.json"
        if raw.exists() or summary.exists():
            provenance = _read(output / method / "provenance.json", warnings)
            records.append(_evaluation(raw, summary, model, root, warnings,
                                      legacy={"manifest_path": manifest_path, "provenance": provenance, "method": method}))
    return records


def evaluation_id(model_id, protocol_sha256, output_prefix, *, phase="verification"):
    """Stable ID for one resumable output prefix; never include observed row count."""
    return "evaluation-" + _hash([model_id, phase, protocol_sha256, str(output_prefix)])


def collect_evaluation(output_jsonl, summary_path, context=None, root=ROOT, status_hint=None):
    """Collect a hook's eval, including a same-ID stub before output publication.

    status_hint='running' is reserved for a call in the live writer process. It
    supplies process evidence, not evidence that any scoring check has passed.
    """
    raw = Path(output_jsonl).resolve()
    warnings = []
    experiment = next((p for p in [raw.parent, *raw.parent.parents]
                       if (p / "config.json").is_file()), None)
    if experiment is None:
        return {"records": [], "warnings": [f"{raw}: no source experiment config found for evaluation hook"]}
    bundle = collect_experiment(experiment, root=root)
    warnings.extend(bundle["warnings"])
    model = next(item for item in bundle["records"] if item["kind"] == "model"
                 and item.get("checkpoint_path") == str(experiment / "adapter"))
    record = _evaluation(raw, Path(summary_path).resolve(), model, Path(root).resolve(), warnings,
                         context_override=context, status_hint=status_hint)
    # Evaluation first for compatibility; exclude its unspecialized duplicate.
    other = [item for item in bundle["records"] if not (item["kind"] == "evaluation" and item["id"] == record["id"])]
    return {"records": [record, *other], "warnings": list(dict.fromkeys(warnings))}


def _assert_model_identities(models, warnings):
    """Reject stable-ID collisions before dedup can hide contradictory evidence."""
    known = {}
    for model in models:
        previous = known.get(model["id"])
        if previous is None:
            known[model["id"]] = model
            continue
        conflicts = []
        left_base, right_base = previous.get("base_identity"), model.get("base_identity")
        if left_base and right_base and left_base != right_base:
            conflicts.append("base_identity")
        left_files, right_files = previous.get("expected_files", {}), model.get("expected_files", {})
        for name in left_files.keys() & right_files.keys():
            for field in ("sha256", "bytes"):
                left, right = left_files[name].get(field), right_files[name].get(field)
                if left is not None and right is not None and left != right:
                    conflicts.append(f"expected_files.{name}.{field}")
        if conflicts:
            message = (f"conflicting immutable model identity {model['id']!r}: {', '.join(conflicts)}; "
                       f"sources {previous.get('checkpoint_path')!r} vs {model.get('checkpoint_path')!r}; "
                       "collection rejected, never assign a directory-derived replacement ID")
            warnings.append(message)
            raise ValueError(message)
        # Retain the union of known receipts for comparison against a third copy.
        merged = dict(previous)
        merged["base_identity"] = left_base or right_base
        merged["expected_files"] = {name: dict(receipt) for name, receipt in left_files.items()}
        for name, receipt in right_files.items():
            target = merged["expected_files"].setdefault(name, {})
            for field, value in receipt.items():
                if target.get(field) is None:
                    target[field] = value
        known[model["id"]] = merged


def _deduplicate(records, warnings):
    records = [record for record in records if record is not None]
    _assert_model_identities([record for record in records if record["kind"] == "model"], warnings)
    unique = {}
    for record in records:
        key = (record["kind"], record["id"])
        previous = unique.get(key)
        if previous is None:
            unique[key] = record
            continue
        # Scope changes do not change identity; production wins, then an intact
        # checkpoint over a missing copy. All observed source paths survive.
        def preference(item):
            return (item.get("scope") == "production", item.get("checkpoint_status") == "available")
        primary, secondary = (record, previous) if preference(record) > preference(previous) else (previous, record)
        merged = dict(primary)
        merged["source_paths"] = sorted(set(primary.get("source_paths", [])) | set(secondary.get("source_paths", [])))
        if merged["kind"] == "model":
            receipts = {name: dict(receipt) for name, receipt in primary.get("expected_files", {}).items()}
            for name, receipt in secondary.get("expected_files", {}).items():
                target = receipts.setdefault(name, {})
                for field, value in receipt.items():
                    if target.get(field) is None:
                        target[field] = value
            merged["expected_files"] = receipts
        unique[key] = merged
    return list(unique.values())


def collect_experiment(path, root=ROOT):
    """Collect one source experiment, with read-only parent identity resolution."""
    root, path = Path(root).resolve(), Path(path).resolve()
    if path.is_file():
        path = path.parent
    warnings = []
    if (path / "manifest.json").is_file() and ((path / "base").is_dir() or (path / "lora").is_dir()):
        return {"records": _historical(root, warnings, path), "warnings": warnings}
    if not (path / "config.json").is_file():
        return {"records": [], "warnings": [f"{path}: no experiment config.json"]}
    training, model, base = _describe(path, warnings)
    models, ancestors = [model], []
    visited = {path}
    cursor = model
    # Include proven ancestor nodes on first automatic sync; an edge must not
    # silently point at an absent store node. Never recurse by rank/name guesses.
    while cursor.get("parent_experiment"):
        parent = Path(cursor["parent_experiment"]).resolve()
        if not (parent / "config.json").is_file() and (parent.parent / "config.json").is_file():
            parent = parent.parent  # explicit adapter directory reference
        if parent in visited:
            warnings.append(f"{parent}: explicit parent cycle; stopped collection")
            break
        visited.add(parent)
        if not (parent / "config.json").is_file():
            warnings.append(f"{parent}: explicit parent metadata missing")
            break
        p_training, p_model, p_base = _describe(parent, warnings)
        models.append(p_model)
        ancestors.append((p_training, p_model, p_base, parent))
        cursor = p_model
    # An already loaded explicit source with matching fingerprints is sufficient;
    # do not repeatedly hash every unrelated checkpoint for ordinary hooks.
    if model.get("parent_identity"):
        _resolve_parent(model, models, [])
    if model.get("parent_identity") and not model.get("parent_model_id"):
        # Explicit relocated adapter paths may contain no experiment config;
        # fingerprint lookup can still recover the original stable source node.
        for config in (root / "outputs/peft_experiments").rglob("config.json"):
            if config.parent not in visited and (config.parent / "provenance.json").is_file():
                p_training, p_model, p_base = _describe(config.parent, warnings)
                models.append(p_model)
                ancestors.append((p_training, p_model, p_base, config.parent))
    _assert_model_identities(models, warnings)
    for candidate in models:
        _resolve_parent(candidate, models, warnings)
        _relative_checkpoint(candidate, root)
    records = ([_base_record(base, path, model["scope"])] if base else []) + [training, model]
    needed = {model.get("parent_model_id")}
    for _ in range(len(models)):
        needed.update(candidate.get("parent_model_id") for candidate in models if candidate["id"] in needed)
    for p_training, p_model, p_base, parent in ancestors:
        if p_model["id"] in needed:
            records.extend([p_training, p_model])
            if p_base:
                records.append(_base_record(p_base, parent, p_model["scope"]))
    records.extend(_evaluations(path, model, root, warnings))
    if not (path / "checkpoint_snapshot.json").exists():
        for marker_path in sorted(path.glob("epochs/epoch-*/checkpoint_snapshot.json")):
            if (marker_path.parent / "config.json").is_file():
                marker = _read(marker_path, warnings)
                if Path(marker.get("source_experiment", "")).resolve() != path:
                    raise ValueError(f"{marker_path}: snapshot belongs to a different training experiment")
                child = collect_experiment(marker_path.parent, root=root)
                records.extend(child["records"])
                warnings.extend(child["warnings"])
    return {"records": _deduplicate(records, warnings), "warnings": list(dict.fromkeys(warnings))}


def collect_all(root=ROOT):
    """Collect all PEFT outputs and original fullbenchmark base/formal-LoRA results."""
    root = Path(root).resolve()
    warnings, records, models = [], [], []
    candidates = []
    for config in sorted((root / "outputs/peft_experiments").rglob("config.json")):
        path = config.parent
        if "adapter" in path.parts or "init" in path.parts:
            continue
        if not any((path / name).exists() for name in ("provenance.json", "status.json", "stage.json", "train_metrics.json")):
            warnings.append(f"{path}: config without experiment artifacts; not inferred as a trained model")
            continue
        candidates.append(path)
    for path in candidates:
        try:
            training, model, base = _describe(path, warnings)
            records.extend([training, model])
            models.append(model)
            if base:
                records.append(_base_record(base, path, model["scope"]))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            warnings.append(f"{path}: collection failed: {exc}")
    _assert_model_identities(models, warnings)
    for model in models:
        _resolve_parent(model, models, warnings)
        _relative_checkpoint(model, root)
        records.extend(_evaluations(Path(model["checkpoint_path"]).parent, model, root, warnings))
    records.extend(_historical(root, warnings))
    # Base models can be observed in smoke and production: production wins.
    return {"records": _deduplicate(records, warnings), "warnings": list(dict.fromkeys(warnings))}
