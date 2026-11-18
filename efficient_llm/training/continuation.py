"""Read-only parent-adapter inspection and exact, trainable continuation loading.

No calibration, initialization algorithm, model download, optimizer resume or
parent writes happen here. All ML dependencies are imported only when needed.
Only ordinary single-adapter, uniform-rank Linear LoRA CAUSAL_LM is supported;
unsupported PEFT structures fail explicitly rather than silently losing state.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[2]
_FACTOR = re.compile(r"^base_model\.model\.(.+)\.lora_([AB])\.weight$")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"Expected JSON object: {path}")
    return value


def _record(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def _config_check(config):
    _require(config.get("peft_type") == "LORA", "Parent PEFT type must be LORA")
    _require(config.get("task_type") == "CAUSAL_LM", "Parent task_type must be CAUSAL_LM")
    rank = config.get("r")
    _require(type(rank) is int and rank > 0, "Parent r must be a positive integer")
    alpha = config.get("lora_alpha")
    _require(type(alpha) in (int, float) and math.isfinite(alpha) and alpha > 0,
             "Parent lora_alpha must be finite and positive")
    dropout = config.get("lora_dropout", 0.)
    _require(type(dropout) in (int, float) and math.isfinite(dropout) and 0 <= dropout < 1,
             "Parent lora_dropout must satisfy 0 <= p < 1")
    _require(config.get("bias", "none") == "none", "Unsupported parent bias: only pure LoRA bias=none is supported")
    for field in ("modules_to_save", "use_dora", "use_qalora", "lora_bias",
                  "rank_pattern", "alpha_pattern", "fan_in_fan_out", "layer_replication",
                  "target_parameters", "trainable_token_indices", "alora_invocation_tokens",
                  "arrow_config", "megatron_config"):
        _require(not config.get(field), f"Unsupported parent PEFT structure: {field}")
    targets = config.get("target_modules")
    _require((isinstance(targets, str) and bool(targets)) or
             (isinstance(targets, list) and bool(targets) and
              all(isinstance(name, str) and name for name in targets)), "Invalid parent target_modules")


def _state(adapter, weight_name):
    if weight_name.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(adapter / weight_name), device="cpu")
    import torch
    # Never fall back to unrestricted pickle (including on older torch versions).
    value = torch.load(adapter / weight_name, map_location="cpu", weights_only=True)
    _require(isinstance(value, dict) and value and
             all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in value.items()),
             "Parent .bin must be a tensor state dict")
    return value


def _shapes(adapter, weight_name):
    if weight_name.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(str(adapter / weight_name), framework="pt", device="cpu") as stream:
            return {key: list(stream.get_slice(key).get_shape()) for key in stream.keys()}
    return {key: list(value.shape) for key, value in _state(adapter, weight_name).items()}


def _pairs(shapes, rank):
    pairs = {}
    for key, shape in shapes.items():
        match = _FACTOR.fullmatch(key)
        _require(match is not None, f"Unsupported/unexpected parent weight: {key}; only pure Linear LoRA factors are supported")
        name, side = match.groups()
        _require(len(shape) == 2 and all(type(n) is int and n > 0 for n in shape),
                 f"Invalid parent factor shape: {key}")
        _require(shape[0 if side == "A" else 1] == rank,
                 f"Parent factor rank disagrees with config r: {key}")
        pairs.setdefault(name, {})[side] = shape
    _require(bool(pairs), "Parent adapter has no LoRA factors")
    for name, pair in pairs.items():
        _require(set(pair) == {"A", "B"}, f"Parent missing A/B factor: {name}")
    return pairs


def _same_source(left, right):
    if left == right:
        return True
    if not isinstance(left, str) or not isinstance(right, str) or not left or not right:
        return False
    a, b = Path(left), Path(right)
    return (a.exists() or a.is_absolute() or left.startswith(".")) and \
        (b.exists() or b.is_absolute() or right.startswith(".")) and a.resolve() == b.resolve()


def inspect_parent(path):
    """Inspect an experiment root or direct adapter directory, without writes.

    Returned values are JSON serializable, including full actual module names and
    SHA256 records. Safetensors is preferred; .bin is read with weights_only=True.
    Parent directories may be outside the project: they are read-only inputs.
    Individual checkpoint files may not escape the selected adapter directory.
    """
    source = Path(path).resolve()
    _require(source.is_dir(), "Parent must be an experiment or adapter directory")
    adapter = source if (source / "adapter_config.json").is_file() else source / "adapter"
    _require(adapter.resolve().is_relative_to(source), "Parent adapter symlink leaves selected directory")
    _require((adapter / "adapter_config.json").is_file(), "Parent adapter_config.json is missing")
    adapter = adapter.resolve()
    experiment = source if source != adapter else (adapter.parent if adapter.name == "adapter" else None)
    config_path = experiment / "config.json" if experiment else None
    provenance_path = experiment / "provenance.json" if experiment else None
    # Check before opening any referenced file, not merely before hashing it.
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin",
                 "tara_residual.json", "tara_residual.safetensors", "tara_checkpoint.json", "tara_rng.json"):
        target = adapter / name
        if target.exists() or target.is_symlink():
            _require(target.resolve().is_relative_to(adapter), f"Parent adapter file symlink leaves adapter: {name}")
    for target in (config_path, provenance_path):
        if target and (target.exists() or target.is_symlink()):
            _require(target.resolve().is_relative_to(experiment), "Parent metadata symlink leaves experiment directory")
    experiment_config = _json(config_path) if config_path and config_path.is_file() else None
    if experiment_config and "spec" in experiment_config:
        experiment_config = experiment_config["spec"]
        _require(isinstance(experiment_config, dict), "Parent experiment spec must be an object")
    config = _json(adapter / "adapter_config.json")
    _config_check(config)
    weight_name = next((name for name in ("adapter_model.safetensors", "adapter_model.bin")
                        if (adapter / name).is_file()), None)
    _require(weight_name is not None, "Parent adapter weights are missing")
    names = ["adapter_config.json", weight_name]
    residual_info = None
    residual_json, residual_weights = adapter / "tara_residual.json", adapter / "tara_residual.safetensors"
    _require(residual_json.exists() == residual_weights.exists(), "Incomplete parent TaRA residual: metadata/weights pair required")
    shapes = _shapes(adapter, weight_name)
    pairs = _pairs(shapes, config["r"])
    if residual_json.exists():
        residual_info = _json(residual_json)
        _require(residual_info.get("format_version") == 1 and
                 residual_info.get("weights") == "tara_residual.safetensors", "Unsupported parent TaRA residual format")
        residual_names = residual_info.get("target_modules", [])
        _require(isinstance(residual_names, list) and len(set(residual_names)) == len(residual_names)
                 and set(residual_names) == set(pairs), "Parent residual targets disagree with adapter factors")
        from safetensors import safe_open
        with safe_open(str(residual_weights), framework="pt", device="cpu") as stream:
            _require(set(stream.keys()) == set(pairs), "Parent residual weight keys mismatch")
            for name, pair in pairs.items():
                _require(list(stream.get_slice(name).get_shape()) == [pair["B"][0], pair["A"][1]],
                         f"Parent residual shape mismatch: {name}")
        names.extend([residual_json.name, residual_weights.name])
    checkpoint = None
    if (adapter / "tara_checkpoint.json").exists():
        from efficient_llm.training.peft.checkpoint import verify_tara_checkpoint  # noqa: E402
        checkpoint = verify_tara_checkpoint(adapter)
        names.extend(["tara_checkpoint.json", "tara_rng.json"])
    base = (experiment_config or {}).get("base_identity")
    provenance = None
    if provenance_path and provenance_path.is_file():
        provenance = _json(provenance_path)
        recorded_base = provenance.get("base_identity")
        _require(not (base and recorded_base) or base == recorded_base, "Parent config/provenance base identity mismatch")
        base = base or recorded_base
    base = base or (checkpoint or {}).get("metadata", {}).get("base_identity")
    if base is None:
        base = {"name_or_path": config.get("base_model_name_or_path"),
                "revision": config.get("revision"),
                "commit": (residual_info or {}).get("base_model_commit")}
    for record in (experiment_config or {}, residual_info or {}):
        recorded_source = record.get("model_name_or_path", record.get("base_model_name_or_path"))
        if recorded_source and config.get("base_model_name_or_path"):
            _require(_same_source(recorded_source, config["base_model_name_or_path"]), "Parent base model sources disagree")
    if experiment_config:
        _require(experiment_config.get("rank", config["r"]) == config["r"], "Parent experiment rank disagrees with PEFT config")
        _require(experiment_config.get("alpha", config["lora_alpha"]) == config["lora_alpha"], "Parent experiment alpha disagrees with PEFT config")
        recorded_targets = experiment_config.get("resolved_target_modules")
        _require(recorded_targets is None or set(recorded_targets) == set(pairs), "Parent experiment targets disagree with weights")
        _require(not experiment_config.get("guided_rank") or residual_info is not None,
                 "Guided parent is missing TaRA residual weights")
    files = {}
    for name in names:
        target = adapter / name
        _require(target.resolve().is_relative_to(adapter), f"Parent adapter file symlink leaves adapter: {name}")
        files[name] = _record(target)
    for name, target in (("experiment_config.json", config_path), ("provenance.json", provenance_path)):
        if target and target.is_file():
            _require(target.resolve().is_relative_to(experiment), "Parent metadata symlink leaves experiment directory")
            files[name] = _record(target)
    identity = {"files": files, "base_identity": base,
                "use_rslora": bool(config.get("use_rslora", False))}
    identity["sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {"experiment_path": str(experiment) if experiment else None, "adapter_path": str(adapter),
            "config": config, "experiment_config": experiment_config, "identity": identity,
            "weight_shapes": shapes, "module_names": sorted(pairs), "weight_file": weight_name,
            "residual": residual_info, "checkpoint": checkpoint,
            "provenance": provenance}


def defaults_from_parent(parent):
    """Return inherited defaults; callers must only fill absent raw fields.

    Historical direct residuals cannot reveal the original guided/random split;
    absent experiment metadata they are labelled full-rank TaRA, not recalibrated.
    """
    config, experiment = parent["config"], parent.get("experiment_config") or {}
    method = experiment.get("method", "tara" if parent.get("residual") else "vanilla")
    result = {"method": method, "rank": config["r"], "alpha": config["lora_alpha"],
              "lora_dropout": config.get("lora_dropout", 0.),
              "guided_rank": experiment.get("guided_rank", config["r"] if method == "tara" else 0),
              "placement": experiment.get("placement", "custom"),
              "target_modules": experiment.get("target_modules", parent["module_names"])}
    source = experiment.get("model_name_or_path") or config.get("base_model_name_or_path")
    if source:
        result["model_name_or_path"] = source
    return result


def validate_parent(parent, spec, placement, base_identity):
    """Check resolved child rank/alpha/targets/base; return an audit report.

    Dropout may change. Alpha cannot: changing scaling changes the represented
    trained function even with bitwise-identical factors. Full recorded base
    identities are compared exactly; legacy source/revision checks are reported.
    """
    config = parent["config"]
    _require(spec.get("rank") == config["r"],
             f"Continuation rank must equal parent rank: requested={spec.get('rank')}, parent={config['r']}")
    _require(spec.get("alpha") == config["lora_alpha"],
             f"Continuation alpha must equal parent alpha: requested={spec.get('alpha')}, parent={config['lora_alpha']}; scaling changes are unsafe")
    targets = placement.get("target_modules") if isinstance(placement, dict) else placement
    _require(isinstance(targets, (list, tuple)), "Continuation target full-name set must be a list/tuple")
    missing = sorted(set(parent["module_names"]) - set(targets))
    extra = sorted(set(targets) - set(parent["module_names"]))
    _require(len(set(targets)) == len(targets) and not missing and not extra,
             f"Continuation target full-name set must equal parent weights (placement={spec.get('placement')}): "
             f"missing={missing[:5]} ({len(missing)} total), extra={extra[:5]} ({len(extra)} total)")
    defaults = defaults_from_parent(parent)
    _require(spec.get("method", defaults["method"]) == defaults["method"], "Continuation method must preserve parent residual semantics")
    _require(spec.get("guided_rank", defaults["guided_rank"]) == defaults["guided_rank"], "Continuation guided_rank must preserve parent metadata")
    source = config.get("base_model_name_or_path")
    expected_source = source or parent["identity"]["base_identity"].get("name_or_path")
    _require(expected_source and _same_source(expected_source, spec.get("model_name_or_path")),
             "Continuation base model source must equal recorded parent source")
    _require(isinstance(base_identity, dict) and base_identity, "Continuation base identity is required")
    _require(_same_source(expected_source, base_identity.get("name_or_path")), "Runtime base source disagrees with parent")
    recorded = parent["identity"]["base_identity"]
    strong = any(key in recorded for key in ("weight_files", "config_sha256", "config"))
    if strong:
        _require(recorded == base_identity, "Continuation base identity differs from recorded parent identity")
    else:
        for key in ("revision", "commit", "cached_revision"):
            wanted = recorded.get(key)
            if wanted:
                actual = base_identity.get(key) or base_identity.get("cached_revision") or base_identity.get("commit")
                _require(wanted == actual, f"Continuation base {key} differs from parent")
    dropout = spec.get("lora_dropout", config.get("lora_dropout", 0.))
    _require(type(dropout) in (int, float) and math.isfinite(dropout) and 0 <= dropout < 1, "Invalid continuation dropout")
    return {"compatible": True, "rank": config["r"], "alpha": config["lora_alpha"],
            "target_modules": sorted(targets), "base_identity_check": "exact" if strong else "source_and_recorded_revision_only",
            "dropout_changed": dropout != config.get("lora_dropout", 0.),
            "parent_identity": parent["identity"], "calibration_repeated": False}


def _validate_model(model, parent):
    import torch
    _require(not getattr(model, "peft_config", None), "Continuation requires a fresh, unwrapped original base model")
    modules = dict(model.named_modules())
    pairs = _pairs(parent["weight_shapes"], parent["config"]["r"])
    # Let PEFT itself interpret target regex/suffix/layer filters, without wrapping.
    from peft.tuners.lora import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists
    config = LoraConfig.from_pretrained(parent["adapter_path"], local_files_only=True)
    selected = {name for name in modules if check_target_module_exists(config, name)}
    _require(selected == set(pairs), "Parent PEFT target selector does not match actual model target full-name set")
    for name, pair in pairs.items():
        module = modules.get(name)
        _require(isinstance(module, torch.nn.Linear), f"Parent target is missing/not Linear in actual model: {name}")
        _require(pair["A"][1] == module.in_features and pair["B"][0] == module.out_features,
                 f"Parent factor input/output shape disagrees with actual Linear: {name}")
    return config


def load_parent_adapter(model, parent, spec):
    """Return (trainable PEFT model, exact-load report), restoring residual first.

    Must be called on a fresh base after validate_parent with runtime identity.
    Re-inspection detects changed parents; exact state and trainability checks
    reject PEFT missing/unexpected keys and any silent random adapter factors.
    """
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from efficient_llm.training.peft.checkpoint import restore_tara_residual  # noqa: E402
    current = inspect_parent(parent["adapter_path"])
    _require(current["identity"] == parent["identity"], "Parent changed after inspection")
    targets = spec.get("resolved_target_modules") or (spec.get("target_modules")
        if spec.get("placement") == "custom" else parent["module_names"])
    validate_parent(parent, spec, {"target_modules": targets},
                    spec.get("base_identity") or parent["identity"]["base_identity"])
    config = _validate_model(model, parent)
    config.lora_dropout = float(spec.get("lora_dropout", config.lora_dropout))
    # Skip PEFT's algorithmic initialization; all factors must come from state.
    config.init_lora_weights = False
    expected = _state(Path(parent["adapter_path"]), parent["weight_file"])
    _require(all(torch.isfinite(value).all().item() for value in expected.values()), "Parent adapter has nonfinite weights")
    restored = restore_tara_residual(model, parent["adapter_path"])
    wrapped = PeftModel.from_pretrained(model, parent["adapter_path"], config=config,
        is_trainable=True, local_files_only=True, autocast_adapter_dtype=False)
    actual = get_peft_model_state_dict(wrapped, adapter_name="default", save_embedding_layers=False)
    missing, unexpected = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    _require(not missing and not unexpected, f"Strict parent state mismatch: missing={missing}, unexpected={unexpected}")
    dtype_conversions = {}
    for key, value in expected.items():
        loaded = actual[key].detach().cpu()
        # PEFT constructs factors in the base dtype. A fp16/bf16 -> fp32
        # widening preserves every value; do not reject that safe operation.
        # Both numeric equality and round-trip equality are mandatory.
        _require(torch.equal(loaded, value) and torch.equal(loaded.to(value.dtype), value),
                 f"Parent adapter tensor not loaded exactly (lossy cast or changed values): {key}")
        if loaded.dtype != value.dtype:
            dtype_conversions[key] = {"parent_dtype": str(value.dtype), "loaded_dtype": str(loaded.dtype),
                                      "lossless": True}
    trainable = {re.sub(r"\.lora_([AB])\.default\.weight$", r".lora_\1.weight", name)
                 for name, value in wrapped.named_parameters() if value.requires_grad}
    _require(trainable == set(expected), "Unexpected/frozen trainable parameters after parent load")
    # Save the original initialization metadata, not an invented fresh init policy.
    wrapped.peft_config["default"].init_lora_weights = parent["config"].get("init_lora_weights", True)
    wrapped.train()
    inherited = (parent.get("provenance") or {}).get("initialization")
    if inherited is None:
        inherited = {key: value for key, value in (parent.get("experiment_config") or {}).items()
                     if key in {"method", "guided_rank", "random_rank", "guided_artifact", "artifact_identity"}}
    return wrapped, {"loaded_exactly": True, "tensor_count": len(expected),
        "actual_peft_scaling": parent["config"]["lora_alpha"] / (math.sqrt(parent["config"]["r"])
            if parent["config"].get("use_rslora", False) else parent["config"]["r"]),
        "missing_keys": missing, "unexpected_keys": unexpected,
        "tensor_equality": {name: True for name in sorted(expected)},
        "dtype_conversions": dtype_conversions,
        "residual_restored": restored, "calibration_repeated": False,
        "parent_identity": parent["identity"], "inherited_initialization": inherited,
        "method_metadata_inferred": not bool(parent.get("experiment_config")),
        "load_order": ["restore_tara_residual", "PeftModel.from_pretrained(is_trainable=True)", "strict_tensor_equality"]}
