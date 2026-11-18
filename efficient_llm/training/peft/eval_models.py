"""Audit three existing trained artifacts and construct explicit evaluation models.

No generation, training, calibration, balancing, merging or model loading occurs
on import or during audit. Model loading is explicit in load_eval_model only.
common.load_model already restores trained-directory TaRA residuals correctly;
this loader additionally pins/records the canonical residual and trained factors.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

import efficient_llm.core.common as common  # noqa: E402
from efficient_llm.training.peft.checkpoint import restore_tara_residual, verify_tara_checkpoint  # noqa: E402

ROOT = common.ROOT
METHODS = ("vanilla", "tara", "balanced_tara")
BASE_NAME = "Qwen/Qwen3.5-0.8B"
_LAYOUT = {"vanilla": ("outputs/tara/formal_v1/vanilla", "training", "formal_v1_vanilla"),
           "tara": ("outputs/tara/tara-study-tara", "results", "tara-study-tara"),
           "balanced_tara": ("outputs/tara/tara-study-tara-balanced", "results", "tara-study-tara-balanced")}
_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def _json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _record(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing artifact: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _inside(path, root):
    path = Path(path)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Artifacts must stay inside the project root")
    return resolved


def _header(path):
    """Validate only the safetensors header/layout, without loading tensor data."""
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Invalid safetensors header")
        size = struct.unpack("<Q", raw)[0]
        if size > 16 * 1024**2 or size + 8 > path.stat().st_size:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(size))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    cursor = 0
    for _, entry in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"][0]):
        shape, offsets = entry["shape"], entry["data_offsets"]
        if (entry["dtype"] != "F32" or len(shape) != 2
                or any(type(d) is not int or d <= 0 for d in shape)
                or len(offsets) != 2 or any(type(v) is not int for v in offsets)
                or offsets != [cursor, cursor + math.prod(shape) * 4]):
            raise ValueError("Invalid float32 matrix safetensors layout")
        cursor = offsets[1]
    if cursor != path.stat().st_size - size - 8:
        raise ValueError("Safetensors payload length mismatch")
    return tensors


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite value in training logs")
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _step_logs(rows, method):
    rows = [r for r in rows if "loss" in r]
    if [r.get("step") for r in rows] != list(range(1, 51)):
        raise ValueError(f"{method}: training log must contain exactly steps 1..50")
    _finite(rows)
    if any(not isinstance(r.get("loss"), (float, int)) or
           not isinstance(r.get("grad_norm"), (float, int)) for r in rows):
        raise ValueError(f"{method}: missing loss/gradient norm evidence")
    return rows


def _adapter_config(config):
    expected = {"r": 8, "lora_alpha": 8, "lora_dropout": .05, "bias": "none",
                "peft_type": "LORA", "task_type": "CAUSAL_LM", "fan_in_fan_out": False,
                "use_dora": False, "use_rslora": False, "use_qalora": False}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected adapter rank/scaling/dropout/convention")
    if (set(config.get("target_modules", [])) != _TARGETS or config.get("modules_to_save")
            or config.get("rank_pattern") or config.get("alpha_pattern") or config.get("lora_bias")):
        raise ValueError("Unexpected adapter targets/variants")
    return {**config, "target_modules": sorted(config["target_modules"])}


def _verified_init(root):
    checkpoint = root / "outputs/tara/formal_v1/tara/init_checkpoint"
    manifest = verify_tara_checkpoint(checkpoint)
    receipt = _json(checkpoint.parent / "init_checkpoint_verified.json")
    if (receipt.get("passed") is not True or receipt.get("checkpoint_manifest") != manifest
            or manifest["metadata"].get("optimizer_steps") != 0
            or manifest["metadata"]["initialization_report"].get("method") != "tara"):
        raise ValueError("Canonical TaRA step-0 checkpoint is not independently verified")
    return checkpoint, manifest


def _base_identity(root):
    cache = root / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
    revision = (cache / "refs/main").read_text().strip()
    if not revision or "/" in revision or ".." in revision:
        raise ValueError("Invalid cached base revision")
    snapshot = cache / "snapshots" / revision
    return {"model_name_or_path": BASE_NAME, "cached_revision": revision,
            "cached_snapshot": str(snapshot), "config": _record(snapshot / "config.json"),
            "training_recorded_commit": None,
            "limitation": "Training configs recorded null commit; current local cache identity is recorded, not retroactively proven."}


def audit_artifacts(root=ROOT):
    """Read/hash actual completed artifacts. Never instantiate a model or tensor.

    Returns exactly the three method keys; each includes its own source facts
    and a shared config comparison. Header checks do not claim tensor finiteness;
    logged training finiteness is weaker for runs with NaN log filtering enabled.
    """
    root = Path(root).resolve()
    if not root.is_relative_to(ROOT):
        raise ValueError("Audit is confined to this project")
    checkpoint, init = _verified_init(root)
    if len(init["target_modules"]) != 96:
        raise ValueError("Canonical initialization must contain 96 targets")
    residual_header = _header(checkpoint / "tara_residual.safetensors")
    if set(residual_header) != set(init["target_modules"]):
        raise ValueError("Canonical residual header/targets mismatch")
    expected_keys = {}
    for name, weight in residual_header.items():
        out_features, in_features = weight["shape"]
        expected_keys[f"base_model.model.{name}.lora_A.weight"] = [8, in_features]
        expected_keys[f"base_model.model.{name}.lora_B.weight"] = [out_features, 8]
    initial_sha = init["files"]["adapter_model.safetensors"]["sha256"]
    canonical_residual = init["files"]["tara_residual.safetensors"]
    base_identity = _base_identity(root)
    results, configs, identities = {}, {}, {}
    for method, (location, subdir, run) in _LAYOUT.items():
        folder = root / location
        adapter, records = folder / "adapter", folder / subdir
        config_path, summary_path = records / f"train_{run}_config.json", records / f"train_{run}_summary.json"
        config, summary = _json(config_path), _json(summary_path)
        state = _json(adapter / "trainer_state.json")
        if (summary.get("status") != "completed" or summary.get("completed_steps") != 50
                or state.get("global_step") != 50 or summary.get("config") != config["cli"]):
            raise ValueError(f"{method}: incomplete/inconsistent 50-step training evidence")
        summary_steps = _step_logs(summary["steps"], method)
        state_steps = _step_logs(state["log_history"], method)
        for a, b in zip(summary_steps, state_steps):
            if any(a.get(k) != b.get(k) for k in ("loss", "grad_norm", "learning_rate")):
                raise ValueError(f"{method}: summary and Trainer logs disagree")
        _finite(state)
        if _inside(config["cli"]["output_dir"], root) != adapter.resolve():
            raise ValueError(f"{method}: trained output directory provenance mismatch")
        if adapter.resolve() == checkpoint.resolve():
            raise ValueError("Refusing step-0 adapter as trained weights")
        weights = adapter / "adapter_model.safetensors"
        record = _record(weights)
        if record["sha256"] == initial_sha:
            raise ValueError("Refusing unchanged step-0 adapter as trained weights")
        header = _header(weights)
        if set(header) != set(expected_keys) or any(header[k]["shape"] != v for k, v in expected_keys.items()):
            raise ValueError(f"{method}: adapter A/B keys or shapes differ from canonical 96 targets")
        normalized_adapter = _adapter_config(_json(adapter / "adapter_config.json"))
        if normalized_adapter["base_model_name_or_path"] != BASE_NAME:
            raise ValueError("Trained adapter base model differs")
        init_report = summary["initialization"]
        if method == "vanilla":
            if (config["cli"]["lora_init"] != "vanilla" or init_report.get("method") != "vanilla"
                    or (adapter / "tara_residual.json").exists() or (adapter / "tara_residual.safetensors").exists()):
                raise ValueError("Vanilla must use the unchanged base, without TaRA residual")
            residual_path = trained_residual = None
        else:
            if (config["cli"]["lora_init"] != "tara" or init_report.get("method") != "tara"
                    or init_report.get("calibration_repeated") is not False
                    or _inside(init_report["restored_from"], root) != checkpoint.resolve()
                    or _inside(config["cli"]["tara_init_checkpoint"], root) != checkpoint.resolve()):
                raise ValueError(f"{method}: not restored from the canonical step-0 initialization")
            metadata = _json(adapter / "tara_residual.json")
            trained_residual = _record(adapter / "tara_residual.safetensors")
            if (trained_residual != canonical_residual or metadata.get("format_version") != 1
                    or metadata.get("weights") != "tara_residual.safetensors"
                    or metadata.get("base_model_name_or_path") != BASE_NAME
                    or metadata.get("base_model_commit") != init["base_model"].get("commit")
                    or set(metadata.get("target_modules", [])) != set(init["target_modules"])):
                raise ValueError(f"{method}: trained residual missing/different from canonical initialization")
            residual_path = str(checkpoint / "tara_residual.safetensors")
            balancing = init_report.get("factor_balance")
            if method == "balanced_tara":
                if (config["cli"].get("tara_factor_balance") != "per_rank_l2" or not balancing
                        or balancing.get("method") != "per_rank_l2"
                        or balancing.get("applied_before_optimizer") is not True
                        or balancing.get("residuals_bitwise_unchanged") is not True
                        or balancing.get("optimizer_state_resumed") is not False):
                    raise ValueError("Missing balanced-TaRA before-optimizer provenance")
            elif config["cli"].get("tara_factor_balance", "none") != "none" or balancing:
                raise ValueError("Original TaRA unexpectedly includes factor balancing")
        configs[method] = config
        identities[method] = _json(records / "training_subset_identity.json")
        results[method] = {"audit_passed": True, "project_root": str(root), "method": method,
            "adapter_path": str(adapter), "trained_adapter_sha256": record["sha256"],
            "trained_adapter_bytes": record["bytes"], "adapter_tensor_count": len(header),
            "adapter_header_sha256": hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest(),
            "adapter_config": normalized_adapter,
            "residual_path": residual_path, "residual_sha256": canonical_residual["sha256"] if residual_path else None,
            "trained_residual_path": str(adapter / "tara_residual.safetensors") if residual_path else None,
            "init_checkpoint": str(checkpoint), "initial_adapter_sha256": initial_sha if residual_path else None,
            "canonical_tara_initial_adapter_sha256": initial_sha,
            "summary_path": str(summary_path), "train_config_path": str(config_path),
            "summary_file": _record(summary_path), "train_config_file": _record(config_path),
            "adapter_config_file": _record(adapter / "adapter_config.json"),
            "trainer_state_file": _record(adapter / "trainer_state.json"),
            "trained_residual_metadata_file": _record(adapter / "tara_residual.json") if residual_path else None,
            "training_global_step": 50, "training_logs_finite": True,
            "base_identity": base_identity,
            "training_outcome": {"first_loss": summary_steps[0]["loss"], "final_loss": summary_steps[-1]["loss"],
                                 "max_logged_loss": max(r["loss"] for r in summary_steps),
                                 "max_logged_gradient_norm": max(r["grad_norm"] for r in summary_steps)},
            "legacy_common_loader_audit": "common.load_model restores residual from trained directory before attaching trained adapter; equivalent when its residual matches canonical"}
    reference = configs["tara"]
    cli_identity = {"preset", "run_name", "output_dir", "results_dir", "formal_run_dir", "tara_init_checkpoint"}
    sft_identity = {"output_dir", "logging_dir", "run_name"}
    comparison = {"optimization_settings_equal": True, "instrumentation_differences": {},
                  "allowed_initialization_differences": ["lora_init", "tara_factor_balance"],
                  "fully_identical_execution": False}
    for method, config in configs.items():
        cli = {"tara_factor_balance": "none", **config["cli"]}
        baseline = {"tara_factor_balance": "none", **reference["cli"]}
        cli_diff = {k: [baseline.get(k), cli.get(k)] for k in baseline.keys() | cli.keys()
                    if k not in cli_identity | {"lora_init", "tara_factor_balance"} and baseline.get(k) != cli.get(k)}
        sft_diff = {k: [reference["sft_config"].get(k), config["sft_config"].get(k)]
                    for k in reference["sft_config"].keys() | config["sft_config"].keys()
                    if k not in sft_identity and reference["sft_config"].get(k) != config["sft_config"].get(k)}
        instrumentation = {k: sft_diff.pop(k) for k in ("logging_nan_inf_filter",) if k in sft_diff}
        if (cli_diff or sft_diff or config["lora"] != reference["lora"]
                or results[method]["adapter_config"] != results["tara"]["adapter_config"]
                or config["runtime_versions"] != reference["runtime_versions"]
                or identities[method] != identities["tara"]):
            raise ValueError(f"{method}: training configuration/subset mismatch: {cli_diff}, {sft_diff}")
        comparison["instrumentation_differences"][method] = instrumentation
    for method in METHODS:
        results[method]["config_comparison"] = comparison
        results[method]["training_subset_identity"] = identities[method]
        results[method]["limitations"] = [
            "Vanilla used formal guards/diagnostic; manual TaRA runs did not. Logging-filter difference is recorded, not called fully identical execution.",
            "Finite saved logs do not exclude transient nonfinite values masked by Trainer logging_nan_inf_filter.",
            "Safetensors headers/checksums are audited without loading tensor values; real-model sanity remains separate.",
            "Historical generic common.load_model already restores TaRA residuals; no blanket old-loader error is asserted."]
    return results


def _validate_for_load(method, artifacts, base_name):
    if method not in METHODS:
        raise ValueError("Unknown evaluation method")
    item = artifacts[method]
    root = Path(item["project_root"]).resolve()
    if not root.is_relative_to(ROOT) or not item.get("audit_passed") or item.get("training_global_step") != 50:
        raise ValueError("Evaluation requires audited 50-step artifacts")
    expected = root / _LAYOUT[method][0] / "adapter"
    adapter = _inside(item["adapter_path"], root)
    if adapter != expected.resolve() or base_name != item["base_identity"]["model_name_or_path"]:
        raise ValueError("Evaluation adapter/base differs from audited source")
    checkpoint, manifest = _verified_init(root)
    initial_sha = manifest["files"]["adapter_model.safetensors"]["sha256"]
    if (item["canonical_tara_initial_adapter_sha256"] != initial_sha
            or item["initial_adapter_sha256"] != (None if method == "vanilla" else initial_sha)
            or _inside(item["init_checkpoint"], root) != checkpoint):
        raise ValueError("Initialization provenance differs from verified canonical source")
    if adapter == checkpoint or item["trained_adapter_sha256"] == initial_sha:
        raise ValueError("Refusing step-0 factors for trained evaluation")
    if _record(adapter / "adapter_model.safetensors") != {
            "sha256": item["trained_adapter_sha256"], "bytes": item["trained_adapter_bytes"]}:
        raise ValueError("Trained adapter changed after audit")
    for filename, record_key in (("adapter_config.json", "adapter_config_file"),
                                 ("trainer_state.json", "trainer_state_file")):
        if _record(adapter / filename) != item[record_key]:
            raise ValueError("Trained configuration/state changed after audit")
    for path_key, record_key in (("summary_path", "summary_file"), ("train_config_path", "train_config_file")):
        if _record(_inside(item[path_key], root)) != item[record_key]:
            raise ValueError("Training evidence changed after audit")
    if _base_identity(root) != item["base_identity"]:
        raise ValueError("Cached base identity changed after audit")
    if method != "vanilla":
        residual = manifest["files"]["tara_residual.safetensors"]
        if (item["residual_sha256"] != residual["sha256"]
                or Path(item["residual_path"]).resolve() != checkpoint / "tara_residual.safetensors"
                or _record(adapter / "tara_residual.safetensors") != residual
                or _record(adapter / "tara_residual.json") != item["trained_residual_metadata_file"]):
            raise ValueError("Missing/different audited TaRA residual")
    elif (item.get("residual_path") is not None or item.get("residual_sha256") is not None
          or (adapter / "tara_residual.json").exists() or (adapter / "tara_residual.safetensors").exists()):
        raise ValueError("Vanilla must not restore a TaRA residual")
    return item, checkpoint


def load_eval_model(method, artifacts, base_name=BASE_NAME):
    """Load ONE audited model: immutable base/residual + that method's trained A/B.

    T/B explicitly restore the canonical residual, not step-0 adapter factors.
    The caller controls offline/cache environment and configures deterministic
    runtime. No merge, calibration, balancing, optimizer or generation is called.
    """
    item, checkpoint = _validate_for_load(method, artifacts, base_name)
    adapter = item["adapter_path"]
    if method == "vanilla":
        model, tokenizer = common.load_model(base_name, adapter_path=adapter)
        order = ["load original base", "attach trained vanilla adapter", "eval"]
    else:
        from peft import PeftModel
        base, tokenizer = common.load_model(base_name, adapter_path=None)
        if not restore_tara_residual(base, checkpoint):
            raise ValueError("Canonical TaRA residual was not restored")
        model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
        order = ["load original base", "restore canonical TaRA residual", "attach trained adapter", "eval"]
    model.eval()
    construction = {"method": method, "trained_adapter_source": adapter,
        "trained_adapter_sha256": item["trained_adapter_sha256"], "training_global_step": 50,
        "initial_adapter_sha256": item["initial_adapter_sha256"],
        "canonical_tara_initial_adapter_sha256": item["canonical_tara_initial_adapter_sha256"],
        "residual_source": item["residual_path"], "residual_sha256": item["residual_sha256"],
        "load_order": order, "merged": False, "calibration_repeated": False, "balancing_repeated": False}
    return model, tokenizer, construction
