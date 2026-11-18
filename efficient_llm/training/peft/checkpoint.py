"""CPU initialization checkpoints: residual + PEFT factors + metadata + RNG.

A checkpoint resumes initialization, NOT an optimizer/trainer step. Supply the
same original base revision on load; calibration need not be repeated. Legacy
adapter/residual layouts remain supported by restore_tara_residual.
"""
import base64
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile


def restore_tara_residual(model, adapter_path):
    """No-op for historical adapters; fail closed on incomplete TaRA checkpoints."""
    path = Path(adapter_path)
    config_path = path / "tara_residual.json"
    weight_path = path / "tara_residual.safetensors"
    manifest_present = (path / "tara_checkpoint.json").exists()
    if manifest_present:
        verify_tara_checkpoint(path)
    if not config_path.exists():
        if weight_path.exists():
            raise ValueError("TaRA residual weights exist without metadata")
        return False
    import torch
    from safetensors import safe_open
    info = json.loads(config_path.read_text())
    if info.get("format_version") != 1 or info.get("weights") != weight_path.name:
        raise ValueError("Unsupported TaRA residual format")
    if info.get("checkpoint_manifest"):
        if info["checkpoint_manifest"] != "tara_checkpoint.json":
            raise ValueError("Unsupported TaRA checkpoint manifest")
        if not manifest_present:
            verify_tara_checkpoint(path)
    expected_commit = info.get("base_model_commit")
    actual_commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    if expected_commit and expected_commit != actual_commit:
        raise ValueError("TaRA residual requires the recorded original base commit")
    names = info["target_modules"]
    with safe_open(str(weight_path), framework="pt", device="cpu") as reader:
        if len(set(names)) != len(names) or set(reader.keys()) != set(names):
            raise ValueError("TaRA residual key mismatch")
    modules = dict(model.named_modules())
    # Validate ALL targets before mutation, but never retain the full residual
    # mmap/tensor collection. Close/reopen per layer so touched pages can unmap.
    for name in names:
        if name not in modules or not isinstance(modules[name], torch.nn.Linear):
            raise ValueError(f"TaRA residual target missing: {name}")
        target = modules[name].weight
        with safe_open(str(weight_path), framework="pt", device="cpu") as reader:
            weight = reader.get_tensor(name)
            if target.shape != weight.shape or target.dtype != weight.dtype or not torch.isfinite(weight).all():
                raise ValueError(f"Invalid TaRA residual weight: {name}")
            del weight
    with torch.no_grad():
        for name in names:
            with safe_open(str(weight_path), framework="pt", device="cpu") as reader:
                weight = reader.get_tensor(name)
                modules[name].weight.copy_(weight)
                del weight
    return True


def _json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _file_record(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _capture_rng():
    import numpy as np
    import torch
    state = np.random.get_state()
    return {"format_version": 1, "scope": "Python random, NumPy legacy global, torch CPU",
            "python": random.getstate(),
            "numpy": {"algorithm": state[0], "keys": state[1].tolist(),
                      "position": state[2], "has_gauss": state[3], "cached_gaussian": state[4]},
            "torch_cpu": base64.b64encode(bytes(torch.random.get_rng_state().tolist())).decode("ascii")}


def _set_rng(state):
    import numpy as np
    import torch
    if state.get("format_version") != 1:
        raise ValueError("Unsupported TaRA RNG state")
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
    py_state = tuples(state["python"])
    ns = state["numpy"]
    np_state = (ns["algorithm"], np.array(ns["keys"], dtype=np.uint32), ns["position"],
                ns["has_gauss"], ns["cached_gaussian"])
    torch_state = torch.tensor(list(base64.b64decode(state["torch_cpu"], validate=True)), dtype=torch.uint8)
    # Validate on independent generators before mutating any global RNG.
    random.Random().setstate(py_state)
    np.random.RandomState().set_state(np_state)
    torch.Generator(device="cpu").set_state(torch_state)
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.random.set_rng_state(torch_state)


def verify_tara_checkpoint(path):
    """Fail closed on missing/changed files; return the completed manifest.

    SHA256 protects integrity, not authenticity. The manifest is the completion
    marker and is written last before the fresh-directory atomic rename.
    """
    path = Path(path)
    marker = path / "tara_checkpoint.json"
    if not marker.is_file() or marker.is_symlink():
        raise ValueError("Incomplete TaRA checkpoint: missing completion manifest")
    info = json.loads(marker.read_text(encoding="utf-8"))
    if info.get("format_version") != 1 or info.get("status") != "complete":
        raise ValueError("Incomplete/unsupported TaRA checkpoint")
    files = info.get("files", {})
    required = {"adapter_config.json", "adapter_model.safetensors", "tara_residual.json",
                "tara_residual.safetensors", "tara_rng.json"}
    if not required.issubset(files):
        raise ValueError("Incomplete TaRA checkpoint file manifest")
    actual = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    if actual != set(files) | {marker.name}:
        raise ValueError("TaRA checkpoint unexpected/missing files")
    for name, expected in files.items():
        relative = Path(name)
        target = path / relative
        if (relative.is_absolute() or ".." in relative.parts or not target.is_file()
                or target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent != path.parent)):
            raise ValueError(f"Unsafe/missing TaRA checkpoint file: {name}")
        if _file_record(target) != expected:
            raise ValueError(f"TaRA checkpoint checksum/size mismatch: {name}")
    residual = json.loads((path / "tara_residual.json").read_text(encoding="utf-8"))
    if (residual.get("checkpoint_manifest") != marker.name
            or residual.get("target_modules") != info.get("target_modules")):
        raise ValueError("TaRA checkpoint residual manifest mismatch")
    return info


def restore_tara_rng(path):
    """Restore checkpoint CPU RNG AFTER loading models/constructing optimizers.

    Local np.random.Generator instances, dataloader worker RNG, and CUDA RNG are
    outside this CPU initialization-checkpoint contract.
    """
    path = Path(path)
    verify_tara_checkpoint(path)
    _set_rng(json.loads((path / "tara_rng.json").read_text(encoding="utf-8")))


def save_tara_checkpoint(model, tokenizer, path, metadata, *, adapter_name="default"):
    """Atomically save initialized PEFT factors, frozen residuals and CPU RNG.

    ``path`` must not exist. ``tokenizer=None`` is useful for local toy tests.
    Only the ordinary single ``default`` adapter is supported. Target residuals
    must be frozen, contiguous CPU weights; detach aliases storage rather than
    cloning all target matrices. Saving restores all three RNGs even on failure.
    Caller metadata must describe dataset/base/run identity; it is stored intact.
    No full original base, optimizer or Trainer state is saved here.
    """
    import torch
    from safetensors.torch import save_file
    path = Path(path).absolute()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite TaRA checkpoint: {path}")
    if adapter_name != "default" or set(getattr(model, "peft_config", {})) != {adapter_name}:
        raise ValueError("Checkpoint requires a single default PEFT adapter")
    # Fail before writing for non-JSON metadata (including NaN/Inf).
    json.dumps(metadata, allow_nan=False)
    adapter_config = model.peft_config[adapter_name]
    if getattr(adapter_config, "bias", "none") != "none" or getattr(adapter_config, "modules_to_save", None):
        raise ValueError("Checkpoint supports adapter factors only, not extra trainable base/modules_to_save")
    base = model.get_base_model()
    residuals, adapter_parameters = {}, set()
    for name, module in base.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "base_layer"):
            continue
        if (not isinstance(module.base_layer, torch.nn.Linear) or getattr(module, "merged", False)
                or getattr(module, "fan_in_fan_out", False) or getattr(module, "disable_adapters", False)
                or list(getattr(module, "active_adapters", [adapter_name])) != [adapter_name]
                or any(getattr(module, "use_dora", {}).values()) or getattr(module, "lora_variant", {})):
            raise ValueError(f"Unsupported TaRA checkpoint target: {name}")
        weight = module.base_layer.weight
        if (weight.requires_grad or weight.device.type != "cpu" or not weight.is_contiguous()
                or weight.dtype != torch.float32 or not torch.isfinite(weight).all()):
            raise ValueError(f"Residual must be finite frozen contiguous CPU float32: {name}")
        for factors in (module.lora_A, module.lora_B):
            factor = factors[adapter_name]
            if (factor.bias is not None or factor.weight.dtype != torch.float32
                    or factor.weight.device.type != "cpu" or not torch.isfinite(factor.weight).all()):
                raise ValueError(f"Unsupported/nonfinite adapter factor: {name}")
            adapter_parameters.add(factor.weight)
        residuals[name] = weight.detach()
    if not residuals:
        raise ValueError("No TaRA adapter targets to save")
    if any(p.requires_grad and p not in adapter_parameters for p in base.parameters()):
        raise ValueError("All non-adapter base parameters must be frozen")
    rng = _capture_rng()
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=path.name + ".incomplete-", dir=path.parent))
    try:
        model.save_pretrained(staging, safe_serialization=True, selected_adapters=[adapter_name],
                              save_embedding_layers=False)
        if tokenizer is not None:
            tokenizer.save_pretrained(staging)
        save_file(residuals, str(staging / "tara_residual.safetensors"))
        config = getattr(base, "config", None)
        residual_info = {"format_version": 1, "weights": "tara_residual.safetensors",
                         "base_model_name_or_path": getattr(config, "_name_or_path", None),
                         "base_model_commit": getattr(config, "_commit_hash", None),
                         "target_modules": sorted(residuals),
                         "checkpoint_manifest": "tara_checkpoint.json",
                         "load_order": "load original base; replace target weights; load PEFT adapter"}
        _json_write(staging / "tara_residual.json", residual_info)
        _json_write(staging / "tara_rng.json", rng)
        files = {str(p.relative_to(staging)): _file_record(p)
                 for p in sorted(staging.rglob("*")) if p.is_file()}
        model_config = config.to_dict() if hasattr(config, "to_dict") else config
        manifest = {"format_version": 1, "status": "complete", "kind": "TaRA initialization checkpoint",
                    "adapter_name": adapter_name, "target_modules": sorted(residuals),
                    "base_model": {"name_or_path": residual_info["base_model_name_or_path"],
                                   "commit": residual_info["base_model_commit"], "config": model_config},
                    "metadata": metadata, "files": files,
                    "total_file_bytes": sum(record["bytes"] for record in files.values()),
                    "resume": "original base + frozen residual + adapter; no recalibration; no optimizer state"}
        _json_write(staging / "tara_checkpoint.json", manifest)
        manifest = verify_tara_checkpoint(staging)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite TaRA checkpoint: {path}")
        staging.rename(path)
        return manifest
    finally:
        _set_rng(rng)
        if staging.exists():
            shutil.rmtree(staging)


def load_tara_checkpoint(base_model, path, *, is_trainable=True, restore_rng=True):
    """Load on the caller's original base; never loads another large base model.

    Verify all checksums before any model mutation. Loading restores residuals
    before PEFT wrapping, then optionally restores CPU RNG after PEFT construction.
    ``is_trainable`` sets adapter trainability and returned model train/eval mode.
    Caller must provide the same original base revision and non-target weights.
    """
    from peft import PeftModel
    path = Path(path)
    verify_tara_checkpoint(path)
    if getattr(base_model, "peft_config", None):
        raise ValueError("Load requires an original base, not an already wrapped PEFT model")
    restore_tara_residual(base_model, path)
    model = PeftModel.from_pretrained(base_model, str(path), is_trainable=is_trainable)
    model.train(is_trainable)
    if restore_rng:
        restore_tara_rng(path)
    return model
