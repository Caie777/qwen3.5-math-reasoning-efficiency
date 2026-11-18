"""Canonical guided-factor artifacts and one-adapter guided/random LoRA.

New framework only: no automatic calibration or model loading. Imported step-0
artifacts contain balanced low-rank factors, never historical residual weights.
The caller always supplies a fresh W0 for trial initialization. Function
preservation means eval/no-dropout execution; factor SGD geometry is different.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import tempfile
import time

import numpy as np
import torch
from torch import nn

from efficient_llm.training.config import OUTPUT_ROOT  # noqa: E402
from efficient_llm.training.peft.tara import initialize_tara  # noqa: E402
from efficient_llm.training.peft.factor_balance import balance_lora_factors_per_rank_l2  # noqa: E402

# Project root; single source of truth is efficient_llm.core.common.ROOT.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = OUTPUT_ROOT / "_artifacts"
ARTIFACT_KIND = "canonical balanced guided LoRA factors"
FACTOR_FILE = "guided_factors.safetensors"
MARKER_FILE = "guided_artifact.json"


class GuidedInitializationError(ValueError):
    def __init__(self, reason, *, module_name=None):
        self.reason, self.module_name = reason, module_name
        super().__init__(f"module={module_name}: {reason}" if module_name is not None else reason)


def _require(condition, reason, name=None):
    if not condition:
        raise GuidedInitializationError(reason, module_name=name)


def _int(value, name, *, zero=False):
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= (0 if zero else 1),
             f"{name}_must_be_{'nonnegative' if zero else 'positive'}_integer")
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _file_record(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": Path(path).stat().st_size}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _canonical_name(name):
    return name.removeprefix("base_model.model.")


def _tensor_hash(value):
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def _ordered_hash(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _ids(ids, field):
    _require(isinstance(ids, list) and ids and all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids)
             and len(set(ids)) == len(ids), f"invalid_{field}")
    return ids


def _rng():
    return torch.get_rng_state(), random.getstate(), np.random.get_state()


def _restore_rng(state):
    torch.set_rng_state(state[0])
    random.setstate(state[1])
    np.random.set_state(state[2])


def _output_path(path):
    path = Path(path).resolve()
    root = ARTIFACT_ROOT.resolve()
    _require(path != root and path.is_relative_to(root), "artifact_output_must_be_under_new_artifact_root")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing existing guided artifact: {path}")
    return path


def _artifact_path(path):
    path = Path(path).resolve()
    _require(path != ARTIFACT_ROOT.resolve() and path.is_relative_to(ARTIFACT_ROOT.resolve()),
             "guided_artifact_must_be_under_new_artifact_root")
    return path


def _artifact_sampling_seed(metadata):
    """Legacy metadata.seed is calibration sampling seed, never training seed."""
    value = _int(metadata.get("sampling_seed", metadata.get("seed")), "sampling_seed", zero=True)
    if "seed" in metadata:
        _require(_int(metadata["seed"], "seed", zero=True) == value, "artifact_sampling_seed_alias_mismatch")
    return value


def _calibration_check(metadata, expected):
    _require(isinstance(expected, dict), "expected_calibration_identity_required")
    outer = expected
    expected = expected.get("calibration_identity", expected)
    actual = metadata.get("calibration_identity")
    _require(isinstance(actual, dict) and isinstance(expected, dict), "calibration_identity_missing")
    ids = _ids(actual.get("sample_ids"), "calibration_ids")
    requested = _ids(expected.get("sample_ids"), "expected_calibration_ids")
    _require(ids == requested, "calibration_sample_ids_mismatch_no_truncation_allowed")
    _require(_sha(actual.get("content_sha256")) and actual["content_sha256"] == expected.get("content_sha256"),
             "calibration_content_sha256_mismatch")
    ordered = _ordered_hash(ids)
    if "ordered_id_sha256" in actual:
        _require(actual["ordered_id_sha256"] == ordered, "artifact_ordered_calibration_hash_mismatch")
    if "ordered_id_sha256" in expected:
        _require(expected["ordered_id_sha256"] == ordered, "expected_ordered_calibration_hash_mismatch")
    sampling_seed = _artifact_sampling_seed(metadata)
    if "sampling_seed" in expected:
        wanted_seed = _int(expected["sampling_seed"], "expected_sampling_seed", zero=True)
    elif "sampling_seed" in outer:
        wanted_seed = _int(outer["sampling_seed"], "expected_sampling_seed", zero=True)
    else:
        # Backward-compatible callers used seed for this calibration identity.
        # Once sampling_seed is explicit, seed/training_seed do not constrain it.
        wanted_seed = expected.get("seed", outer.get("seed"))
    if wanted_seed is not None:
        _require(sampling_seed == _int(wanted_seed, "expected_sampling_seed", zero=True),
                 "calibration_sampling_seed_mismatch")
    wanted_length = expected.get("calibration_max_seq_length", outer.get("calibration_max_seq_length"))
    if wanted_length is not None:
        _require(metadata.get("calibration_max_seq_length") == wanted_length,
                 "calibration_calibration_max_seq_length_mismatch")
    pool = outer.get("train_pool_sample_ids", expected.get("train_pool_sample_ids"))
    if pool is not None:
        _ids(pool, "train_pool_ids")
        _require(pool[:len(ids)] == ids, "calibration_not_requested_train_pool_prefix")
    for field in ("forbidden_dev_ids", "dev_sample_ids", "dev_pool_sample_ids"):
        forbidden = outer.get(field, expected.get(field))
        if forbidden is not None:
            _require(isinstance(forbidden, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in forbidden),
                     f"invalid_{field}")
            _require(not set(ids).intersection(forbidden), "calibration_overlaps_forbidden_dev")
    wanted_fingerprint = expected.get("dataset_fingerprint", expected.get("fingerprint",
                            outer.get("dataset_fingerprint", outer.get("fingerprint"))))
    recorded = metadata.get("dataset_fingerprint")
    if wanted_fingerprint is not None and recorded is not None:
        _require(recorded == wanted_fingerprint, "calibration_dataset_fingerprint_mismatch")
    return {"sample_ids": list(ids), "content_sha256": actual["content_sha256"],
            "ordered_id_sha256": ordered, "sampling_seed": sampling_seed, "seed": sampling_seed,
            "calibration_max_seq_length": metadata["calibration_max_seq_length"],
            "dataset_fingerprint_checked": wanted_fingerprint is not None and recorded is not None,
            "historical_fingerprint_note": None if recorded is not None else "not recorded by historical source; not inferred"}


def _check_structure(artifact):
    _require(isinstance(artifact, dict), "artifact_must_be_mapping_or_path")
    metadata, factors = artifact.get("metadata"), artifact.get("factors")
    _require(isinstance(metadata, dict) and isinstance(factors, dict), "artifact_metadata_or_factors_missing")
    _json(metadata)
    _require(metadata.get("format_version") == 1 and metadata.get("kind") == ARTIFACT_KIND
             and metadata.get("canonical_scaling") == 1.0, "unsupported_guided_artifact")
    capacity = _int(metadata.get("capacity_rank"), "capacity_rank")
    _int(metadata.get("seed"), "seed", zero=True)
    _artifact_sampling_seed(metadata)
    _int(metadata.get("calibration_max_seq_length"), "calibration_max_seq_length")
    _require(isinstance(metadata.get("base_identity"), dict) and metadata["base_identity"], "base_identity_missing")
    names, modules = metadata.get("target_modules"), metadata.get("modules")
    _require(isinstance(names, list) and names and all(isinstance(n, str) and n for n in names)
             and len(names) == len(set(names)) and set(names) == set(factors)
             and isinstance(modules, dict) and set(modules) == set(names), "artifact_target_set_mismatch")
    for name in names:
        pair = factors[name]
        _require(isinstance(pair, dict) and set(pair) == {"A", "B"}, "artifact_requires_only_A_B_factors", name)
        a, b = pair["A"], pair["B"]
        _require(all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.dtype == torch.float32
                     and t.ndim == 2 and torch.isfinite(t).all() for t in (a, b)), "invalid_artifact_factor", name)
        _require(a.shape[0] == b.shape[1] == capacity and min(a.shape[1], b.shape[0]) >= capacity,
                 "artifact_capacity_shape_mismatch", name)
        info = modules[name]
        _require(isinstance(info, dict), "invalid_artifact_module_metadata", name)
        _require(info.get("A_shape") == list(a.shape) and info.get("B_shape") == list(b.shape)
                 and info.get("weight_shape") == [b.shape[0], a.shape[1]], "artifact_metadata_shape_mismatch", name)
        for label, tensor in (("A", a), ("B", b)):
            _require(info.get("tensor_sha256", {}).get(label) == _tensor_hash(tensor), "artifact_tensor_hash_mismatch", name)
        an = torch.linalg.vector_norm(a, dim=1, dtype=torch.float64)
        bn = torch.linalg.vector_norm(b, dim=0, dtype=torch.float64)
        _require((an > 0).all() and (bn > 0).all() and ((bn / an - 1).abs() <= 1e-5).all(),
                 "artifact_is_not_nonzero_per_rank_balanced", name)
    cal = metadata.get("calibration_identity", {})
    _require(isinstance(cal, dict), "calibration_identity_missing")
    _ids(cal.get("sample_ids"), "calibration_ids")
    _require(_sha(cal.get("content_sha256")), "invalid_calibration_content_hash")
    return artifact


def _balanced_pair(a, b, name):
    new_a, new_b, report = balance_lora_factors_per_rank_l2(a, b, scaling=1.)
    errors = [report["layer"]["ba_invariance"]["relative_error"]]
    errors.extend(rank["outer_product_invariance"]["relative_error"] for rank in report["per_rank"])
    _require(all(isinstance(error, (int, float)) and math.isfinite(error) and 0 <= error <= 1e-5
                 for error in errors), "canonical_balancing_product_invariance_failed", name)
    _require(all(abs(rank["norm_ratio_after"] - 1.) <= 1e-5 for rank in report["per_rank"]),
             "canonical_balancing_norm_invariance_failed", name)
    return new_a.detach(), new_b.detach(), report


def _new_artifact(factors, metadata):
    metadata = copy.deepcopy(metadata)
    metadata["sampling_seed"] = _artifact_sampling_seed(metadata)
    metadata["seed"] = metadata["sampling_seed"]  # New writes keep the legacy alias.
    metadata.update(format_version=1, kind=ARTIFACT_KIND, canonical_scaling=1.0,
                    target_modules=sorted(factors))
    metadata["modules"] = {name: {"A_shape": list(pair["A"].shape), "B_shape": list(pair["B"].shape),
                                  "weight_shape": [pair["B"].shape[0], pair["A"].shape[1]],
                                  "tensor_sha256": {label: _tensor_hash(value) for label, value in pair.items()}}
                           for name, pair in factors.items()}
    return _check_structure({"metadata": metadata, "factors": factors})


def _save_artifact(artifact, outnew):
    from safetensors.torch import save_file
    out = _output_path(outnew)
    _check_structure(artifact)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=out.name + ".incomplete-", dir=out.parent))
    try:
        tensors = {f"{name}.{label}": value.detach().contiguous()
                   for name, pair in artifact["factors"].items() for label, value in pair.items()}
        save_file(tensors, str(staging / FACTOR_FILE))
        metadata = copy.deepcopy(artifact["metadata"])
        metadata["files"] = {FACTOR_FILE: _file_record(staging / FACTOR_FILE)}
        with (staging / MARKER_FILE).open("x", encoding="utf-8") as output:
            output.write(json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
        if out.exists():
            raise FileExistsError(f"Refusing existing guided artifact: {out}")
        staging.rename(out)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return load_guided_artifact(out)


def load_guided_artifact(path):
    """Read only a new-root factor artifact; verify file/tensor hashes and balance."""
    from safetensors.torch import load_file
    path = _artifact_path(path)
    _require(path.is_dir() and {p.name for p in path.iterdir()} == {MARKER_FILE, FACTOR_FILE},
             "incomplete_or_extra_guided_artifact_files")
    _require(not any((path / filename).is_symlink() for filename in (MARKER_FILE, FACTOR_FILE)), "symlink_artifact_file")
    metadata = _read_json(path / MARKER_FILE)
    _require(isinstance(metadata, dict) and isinstance(metadata.get("target_modules"), list), "invalid_artifact_marker")
    record = _file_record(path / FACTOR_FILE)
    _require(metadata.get("files") == {FACTOR_FILE: record}, "artifact_factor_file_hash_mismatch")
    raw = load_file(str(path / FACTOR_FILE), device="cpu")
    expected = {f"{name}.{label}" for name in metadata.get("target_modules", []) for label in ("A", "B")}
    _require(set(raw) == expected, "artifact_safetensors_key_mismatch")
    factors = {name: {label: raw[f"{name}.{label}"] for label in ("A", "B")}
               for name in metadata["target_modules"]}
    identity = {"path": str(path), "metadata_sha256": _file_record(path / MARKER_FILE)["sha256"],
                "factors_sha256": record["sha256"], "capacity_rank": metadata.get("capacity_rank"),
                "base_identity": copy.deepcopy(metadata.get("base_identity")),
                "calibration_identity": copy.deepcopy(metadata.get("calibration_identity"))}
    # Do NOT normalize legacy metadata or extend its identity: existing run
    # bindings/hashes must remain byte-for-byte compatible on every reload.
    if "sampling_seed" in metadata:
        identity.update(sampling_seed=metadata["sampling_seed"], seed=metadata["seed"])
    identity["artifact_sha256"] = _digest(identity)
    return _check_structure({"metadata": metadata, "factors": factors, "identity": identity})


def validate_guided_artifact(artifact_or_path, *, target_modules, guided_rank,
                             expected_calibration_identity=None, expected_base_identity=None):
    artifact = load_guided_artifact(artifact_or_path) if isinstance(artifact_or_path, (str, Path)) else _check_structure(artifact_or_path)
    rank = _int(guided_rank, "guided_rank", zero=True)
    _require(rank <= artifact["metadata"]["capacity_rank"], "guided_rank_exceeds_artifact_capacity")
    _require(isinstance(target_modules, (list, tuple)) and target_modules
             and all(isinstance(name, str) and name for name in target_modules), "invalid_requested_artifact_targets")
    names = [_canonical_name(name) for name in target_modules]
    _require(names and len(set(names)) == len(names) and set(names).issubset(artifact["factors"]),
             "artifact_missing_requested_modules_no_target_reduction_allowed")
    _calibration_check(artifact["metadata"], expected_calibration_identity)
    if expected_base_identity is not None:
        _require(_json(artifact["metadata"]["base_identity"]) == _json(expected_base_identity), "artifact_base_identity_mismatch")
    return artifact


def _source_scaling(config):
    _require(isinstance(config, dict), "invalid_source_adapter_config")
    _require(config.get("peft_type") == "LORA" and config.get("bias", "none") == "none"
             and not any(config.get(k) for k in ("fan_in_fan_out", "use_dora", "use_qalora", "lora_bias", "modules_to_save",
                                                 "rank_pattern", "alpha_pattern", "alora_invocation_tokens", "arrow_config")),
             "unsupported_source_adapter")
    rank = _int(config.get("r"), "source_rank")
    scaling = float(config.get("lora_alpha")) / (math.sqrt(rank) if config.get("use_rslora") else rank)
    _require(math.isfinite(scaling) and scaling > 0, "source_scaling_must_be_finite_positive")
    return rank, scaling


def import_guided_artifact(initcheckpoint, outnew, *, expected_calibration_identity=None,
                           base_identity=None, verification_path=None):
    """Import verified step-0 A/B only; never open or restore historical Wres.

    The independent reload receipt must pin the current checkpoint manifest.
    Only adapter_config/model file bytes are needed/hashed for this derivative.
    Source scaling is absorbed symmetrically before per-rank L2 balancing.
    Historical missing dataset fingerprints are not invented.
    """
    from safetensors.torch import load_file
    _output_path(outnew)  # Fail before source I/O if the output cannot be new.
    source = Path(initcheckpoint).resolve()
    _require(source.is_relative_to(PROJECT_ROOT), "source_checkpoint_outside_project")
    receipt_path = Path(verification_path).resolve() if verification_path is not None else source.parent / "init_checkpoint_verified.json"
    _require(receipt_path.is_relative_to(PROJECT_ROOT), "verification_outside_project")
    info = _read_json(source / "tara_checkpoint.json")
    receipt = _read_json(receipt_path)
    _require(isinstance(info, dict) and isinstance(receipt, dict), "invalid_source_manifest_or_receipt")
    _require(info.get("format_version") == 1 and info.get("status") == "complete"
             and info.get("kind") == "TaRA initialization checkpoint" and info.get("adapter_name") == "default",
             "not_completed_step_zero_tara_checkpoint")
    _require(receipt.get("passed") is True and receipt.get("checkpoint_manifest") == info,
             "source_step_zero_not_independently_verified_or_changed")
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        file = source / filename
        _require(file.is_file() and not file.is_symlink() and info.get("files", {}).get(filename) == _file_record(file),
                 "source_adapter_file_checksum_mismatch")
    config = _read_json(source / "adapter_config.json")
    capacity, scaling = _source_scaling(config)
    original = load_file(str(source / "adapter_model.safetensors"), device="cpu")
    pairs = {}
    for key, tensor in original.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", key)
        _require(match is not None, "source_checkpoint_contains_nonfactor_tensors")
        name, label = _canonical_name(match[1]), match[2]
        _require(label not in pairs.setdefault(name, {}), "duplicate_canonical_source_factor", name)
        pairs[name][label] = tensor
    declared_targets = info.get("target_modules")
    _require(isinstance(declared_targets, list) and len(set(declared_targets)) == len(declared_targets)
             and set(pairs) == set(declared_targets), "source_full_target_manifest_mismatch")
    metadata = info.get("metadata", {})
    cli = metadata.get("cli", {})
    _require(not metadata.get("training_global_step", 0), "source_checkpoint_is_not_step_zero")
    cal = metadata.get("calibration_metadata", metadata.get("initialization_report", {}).get("calibration_subset_identity"))
    _require(isinstance(cal, dict), "source_calibration_metadata_missing")
    source_base = info.get("base_model")
    _require(isinstance(source_base, dict) and source_base, "source_base_identity_missing")
    chosen_base = copy.deepcopy(source_base if base_identity is None else base_identity)
    _require(isinstance(chosen_base, dict) and chosen_base, "base_identity_missing")
    if base_identity is not None:
        supplied_name = base_identity.get("name_or_path", base_identity.get("model_name_or_path", base_identity.get("repo")))
        if supplied_name is not None:
            _require(supplied_name == source_base.get("name_or_path"), "source_base_name_mismatch")
    sampling_seed = cal.get("sampling_seed", metadata.get("sampling_seed", cli.get("sampling_seed", cli.get("seed"))))
    new_metadata = {"capacity_rank": capacity, "base_identity": chosen_base,
                    "source_base_identity": source_base, "calibration_identity": copy.deepcopy(cal),
                    "sampling_seed": sampling_seed, "seed": sampling_seed,
                    "calibration_max_seq_length": cli.get("max_seq_length"),
                    "source": {"kind": "verified step-zero factor import", "checkpoint": str(source),
                               "checkpoint_manifest_sha256": _file_record(source / "tara_checkpoint.json")["sha256"],
                               "verification_sha256": _file_record(receipt_path)["sha256"],
                               "adapter_sha256": info["files"]["adapter_model.safetensors"]["sha256"],
                               "source_scaling": scaling, "historical_residual_read_or_used": False}}
    _calibration_check(new_metadata, expected_calibration_identity)
    balanced, reports = {}, {}
    state = _rng()
    try:
        for name, pair in pairs.items():
            _require(set(pair) == {"A", "B"} and all(t.dtype == torch.float32 and t.ndim == 2
                     and torch.isfinite(t).all() for t in pair.values()) and pair["A"].shape[0] == capacity
                     and pair["B"].shape[1] == capacity, "source_rank_or_factor_pair_mismatch", name)
            a = (pair["A"].double() * math.sqrt(scaling)).float()
            b = (pair["B"].double() * math.sqrt(scaling)).float()
            new_a, new_b, report = _balanced_pair(a, b, name)
            error = _weight_error(new_b @ new_a, scaling * (pair["B"] @ pair["A"]))
            _require(error["relative_error"] != "inf" and error["relative_error"] <= 1e-5,
                     "source_scaling_canonicalization_failed", name)
            report["source_scaling_mapping_error"] = error
            balanced[name], reports[name] = {"A": new_a, "B": new_b}, report
        new_metadata["balancing_reports"] = reports
        return _save_artifact(_new_artifact(balanced, new_metadata), outnew)
    finally:
        _restore_rng(state)


def _model_targets(model, adapter_name, target_modules, *, allow_shared_base=False):
    modules = dict(model.named_modules())
    candidates = {name: module for name, module in modules.items()
                  if hasattr(module, "lora_A") and hasattr(module, "base_layer")}
    if target_modules is None:
        names = list(candidates)
    else:
        _require(not isinstance(target_modules, str), "target_modules_must_be_full_name_sequence")
        by_canonical = {_canonical_name(name): name for name in candidates}
        names = [name if name in candidates else by_canonical.get(_canonical_name(name)) for name in target_modules]
    _require(names and None not in names and len(set(names)) == len(names), "invalid_model_target_selection")
    targets = []
    aliases = {}
    for pname, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(pname)
    for name in names:
        module = candidates[name]
        _require(isinstance(module.base_layer, nn.Linear) and not getattr(module, "merged", False)
                 and not getattr(module, "fan_in_fan_out", False) and not getattr(module, "disable_adapters", False)
                 and not any(getattr(module, "use_dora", {}).values()) and not getattr(module, "lora_variant", {}),
                 "ordinary_enabled_unmerged_linear_required", name)
        _require(set(module.lora_A) == set(module.lora_B) == {adapter_name}
                 and list(getattr(module, "active_adapters", [adapter_name])) == [adapter_name],
                 "single_requested_adapter_required", name)
        la, lb = module.lora_A[adapter_name], module.lora_B[adapter_name]
        _require(isinstance(la, nn.Linear) and isinstance(lb, nn.Linear) and la.bias is None and lb.bias is None,
                 "bias_free_linear_factors_required", name)
        a, b, w = la.weight, lb.weight, module.base_layer.weight
        _require(all(t.device.type == "cpu" and t.dtype == torch.float32 and torch.isfinite(t).all()
                     for t in (a, b, w)), "finite_cpu_float32_targets_required", name)
        _require(a.shape[0] == b.shape[1] and (b.shape[0], a.shape[1]) == tuple(w.shape), "model_factor_shape_mismatch", name)
        _require(a.requires_grad and b.requires_grad and not w.requires_grad, "all_adapter_blocks_must_be_trainable_and_base_frozen", name)
        _require(not torch.count_nonzero(b).item(), "pristine_zero_B_vanilla_adapter_required", name)
        _require(all(len(aliases[id(t)]) == 1 for t in (a, b)), "shared_adapter_factors_unsupported", name)
        _require(allow_shared_base or len(aliases[id(w)]) == 1, "guided_shared_base_weights_unsupported", name)
        scaling = float(module.scaling[adapter_name])
        _require(math.isfinite(scaling) and scaling > 0, "invalid_current_peft_scaling", name)
        targets.append((name, _canonical_name(name), module, a, b, w, scaling))
    _require(len({a.shape[0] for _, _, _, a, _, _, _ in targets}) == 1, "heterogeneous_total_rank_unsupported")
    return targets


def _weight_error(actual, expected):
    diff = actual - expected
    _require(torch.isfinite(actual).all() and torch.isfinite(diff).all(), "nonfinite_weight_reconstruction")
    denominator = float(torch.linalg.vector_norm(expected, dtype=torch.float64))
    numerator = float(torch.linalg.vector_norm(diff, dtype=torch.float64))
    relative = numerator / denominator if denominator else (0. if numerator == 0 else "inf")
    return {"max_abs_error": float(diff.abs().max()), "relative_error": relative}


@torch.no_grad()
def initialize_guided_random_lora(model, artifact_or_none, guided_rank, *, adapter_name="default",
                                   target_modules=None, expected_calibration_identity=None,
                                   expected_base_identity=None):
    """Fill only leading guided rows/columns of a pristine rank-r PEFT adapter.

    rg=0 is a strict no-op (artifact and calibration identities are not read).
    For rg>0 fresh W0 is replaced IN PLACE by W0-s*Bg@Ag; historical Wres is
    never used. Random A tails remain the caller's full-r Kaiming sample and B
    tails stay exactly zero. All normal validation/mathematical failures occur
    before installation. Commit reserves one maximum-layer workspace up front,
    never stages whole-model dense residuals; hardware/forced in-place failures
    during commit are outside this bounded-memory transaction contract.
    """
    guided_rank = _int(guided_rank, "guided_rank", zero=True)
    _require(isinstance(model, nn.Module), "model_must_be_nn_module")
    _require(not any(p.grad is not None for p in model.parameters()), "initialization_requires_no_existing_parameter_gradients")
    targets = _model_targets(model, adapter_name, target_modules, allow_shared_base=guided_rank == 0)
    total_rank = targets[0][3].shape[0]
    _require(guided_rank <= total_rank, "guided_rank_exceeds_total_rank")
    reports = {name: {"weight_shape": list(w.shape), "A_shape": list(a.shape), "B_shape": list(b.shape),
                      "total_rank": total_rank, "guided_rank": guided_rank, "random_rank": total_rank - guided_rank,
                      "scaling": scaling, "base_parameter_identity_preserved": True}
               for name, _, _, a, b, w, scaling in targets}
    if guided_rank == 0:
        return {"method": "guided_random_single_adapter", "no_op": True, "guided_rank": 0,
                "total_rank": total_rank, "random_rank": total_rank, "modules": reports,
                "trainable_parameters_before": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "trainable_parameters_after": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    _require(not getattr(model, "_guided_random_lora_initialized", False), "model_already_guided_initialized")
    artifact = validate_guided_artifact(artifact_or_none, target_modules=[c for _, c, *_ in targets],
                                       guided_rank=guided_rank, expected_calibration_identity=expected_calibration_identity,
                                       expected_base_identity=expected_base_identity)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = getattr(base, "config", None)
    identity = artifact["metadata"]["base_identity"]
    wanted_name = identity.get("name_or_path", identity.get("model_name_or_path", identity.get("repo")))
    actual_name = getattr(config, "_name_or_path", None)
    if wanted_name is not None and actual_name is not None:
        _require(wanted_name == actual_name, "model_base_name_mismatch")
    wanted_commit = identity.get("commit", identity.get("cached_revision"))
    actual_commit = getattr(config, "_commit_hash", None)
    if wanted_commit is not None and actual_commit is not None:
        _require(wanted_commit == actual_commit, "model_base_commit_mismatch")
    state = _rng()
    training = {m: m.training for m in model.modules()}
    requires = {p: p.requires_grad for p in model.parameters()}
    before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pending = []
    try:
        for name, canonical, module, a, b, w, scaling in targets:
            pair = artifact["factors"][canonical]
            _require(pair["A"].shape[1] == a.shape[1] and pair["B"].shape[0] == b.shape[0],
                     "artifact_layer_dimensions_mismatch", name)
            new_a, new_b = a.detach().clone(), torch.zeros_like(b)
            new_a[:guided_rank].copy_(pair["A"][:guided_rank] / math.sqrt(scaling))
            new_b[:, :guided_rank].copy_(pair["B"][:, :guided_rank] / math.sqrt(scaling))
            component = scaling * (new_b[:, :guided_rank] @ new_a[:guided_rank])
            canonical_component = pair["B"][:, :guided_rank] @ pair["A"][:guided_rank]
            mapping = _weight_error(component, canonical_component)
            _require(mapping["relative_error"] != "inf" and mapping["relative_error"] <= 1e-5,
                     "guided_peft_scaling_mapping_failed", name)
            residual = w - component
            preservation = _weight_error(residual + component, w)
            _require(preservation["relative_error"] != "inf" and preservation["relative_error"] <= 1e-5,
                     "fresh_base_function_weight_preservation_failed", name)
            reports[name].update(effective_guided_ba_norm=float(torch.linalg.vector_norm(component, dtype=torch.float64)),
                                 scaling_mapping_error=mapping, function_weight_error=preservation,
                                 random_A_tail_bitwise_preserved=torch.equal(new_a[guided_rank:], a[guided_rank:]),
                                 random_B_tail_exact_zero=not bool(torch.count_nonzero(new_b[:, guided_rank:])))
            pending.append((a, b, w, new_a, new_b, scaling))
            del component, canonical_component, residual
        # Reserve before modifying ANY original parameter, and reuse for every
        # commit. Tensor shapes/dtypes, solves and invariants are already checked.
        workspace = torch.empty(max(w.numel() for _, _, w, _, _, _ in pending), dtype=torch.float32)
        for a, b, w, new_a, new_b, scaling in pending:
            component = workspace[:w.numel()].view_as(w)
            torch.mm(new_b[:, :guided_rank], new_a[:guided_rank], out=component)
            component.mul_(scaling)
            a.copy_(new_a)
            b.copy_(new_b)
            w.sub_(component)
        model._guided_random_lora_initialized = True
    finally:
        for p, flag in requires.items():
            p.requires_grad_(flag)
        for module, flag in training.items():
            module.training = flag
        _restore_rng(state)
    return {"method": "guided_random_single_adapter", "no_op": False, "total_rank": total_rank,
            "guided_rank": guided_rank, "random_rank": total_rank - guided_rank, "modules": reports,
            "artifact_identity": copy.deepcopy(artifact.get("identity")),
            "calibration_compatibility": _calibration_check(artifact["metadata"], expected_calibration_identity),
            "historical_residual_used": False, "requires_new_residual_base_save": True,
            "trainable_parameters_before": before,
            "trainable_parameters_after": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def prepare_guided_artifact(model, tokenizer, batches, rank_capacity, targets, outnew, *,
                            base_identity, calibration_identity, seed, calibration_max_seq_length,
                            target_groups=None, progress_callback=None, lora_dropout=.05):
    """Explicit FUTURE preparation API, never invoked by trial initialization.

    Consumes a disposable fresh base: PEFT rank=alpha=capacity, old Algorithm 1,
    then per-rank balancing and factor-only publication. No old residual is used
    or saved. Caller must explicitly authorize/calibrate via a separate command.
    ``seed`` is calibration/preparation sampling seed, NOT trial training seed.
    Canonical PEFT dropout is recorded/configurable; calibration itself runs eval.
    This function's implementation is exercised with mocked calibration only.
    """
    from peft import LoraConfig, get_peft_model
    _output_path(outnew)
    rank_capacity = _int(rank_capacity, "rank_capacity")
    _int(seed, "sampling_seed", zero=True)
    _int(calibration_max_seq_length, "calibration_max_seq_length")
    _require(isinstance(lora_dropout, (int, float)) and not isinstance(lora_dropout, bool)
             and math.isfinite(lora_dropout) and 0 <= lora_dropout < 1, "lora_dropout_must_be_finite_in_0_1")
    lora_dropout = float(lora_dropout)
    _require(not getattr(model, "peft_config", None), "preparation_requires_fresh_unwrapped_W0")
    _require(isinstance(targets, (list, tuple)) and targets and len(set(targets)) == len(targets), "invalid_prepare_targets")
    base_modules = dict(model.named_modules())
    selected = []
    for selector in targets:
        matches = [name for name, module in base_modules.items()
                   if (name == selector or name.endswith("." + selector)) and isinstance(module, nn.Linear)]
        _require(matches, "requested_prepare_target_not_found_no_target_reduction", selector)
        selected.extend(matches)
    _require(len(set(selected)) == len(selected), "overlapping_prepare_target_selectors")
    for name in selected:
        weight = base_modules[name].weight
        _require(weight.device.type == "cpu" and weight.dtype == torch.float32
                 and rank_capacity <= min(weight.shape), "prepare_capacity_or_dtype_unsupported", name)
    _require(isinstance(calibration_identity, dict), "calibration_identity_missing")
    recorded_calibration = copy.deepcopy(calibration_identity)
    recorded_calibration.pop("training_seed", None)
    if "seed" in recorded_calibration:
        recorded_calibration["seed"] = seed  # Metadata seed aliases always mean sampling.
    if "sampling_seed" in recorded_calibration:
        recorded_calibration["sampling_seed"] = seed
    metadata = {"capacity_rank": rank_capacity, "base_identity": copy.deepcopy(base_identity),
                "calibration_identity": recorded_calibration, "sampling_seed": seed, "seed": seed,
                "calibration_max_seq_length": calibration_max_seq_length, "lora_dropout": lora_dropout,
                "source": {"kind": "explicit fresh Algorithm 1 preparation", "historical_residual_read_or_used": False},
                "tokenizer_identity": None if tokenizer is None else {"class": type(tokenizer).__name__,
                                                                       "name_or_path": getattr(tokenizer, "name_or_path", None)}}
    fingerprint = calibration_identity.get("dataset_fingerprint", calibration_identity.get("fingerprint"))
    if fingerprint is not None:
        metadata["dataset_fingerprint"] = copy.deepcopy(fingerprint)
    _calibration_check(metadata, calibration_identity)
    try:
        _require(len(batches) == len(calibration_identity["sample_ids"]), "prepare_batch_count_must_equal_calibration_count")
    except (TypeError, NotImplementedError):
        pass

    class CheckedBatches:
        def __len__(self):
            return len(batches)

        def __iter__(self):
            for batch in batches:
                if isinstance(batch, dict) and "input_ids" in batch:
                    ids = batch["input_ids"]
                    _require(isinstance(ids, torch.Tensor) and ids.ndim == 2 and ids.shape[0] == 1
                             and 0 < ids.shape[1] <= calibration_max_seq_length,
                             "prepare_inputs_exceed_declared_calibration_length_or_microbatch_one")
                yield batch

    _require(iter(batches) is not batches, "prepare_batches_must_be_reiterable")
    state = _rng()
    try:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        wrapped = get_peft_model(model, LoraConfig(r=rank_capacity, lora_alpha=rank_capacity,
                                  lora_dropout=lora_dropout, bias="none", target_modules=selected))
        names = [name for name, module in wrapped.named_modules() if hasattr(module, "lora_A") and hasattr(module, "base_layer")]
        if target_groups is None:
            grouped = {}
            for name in names:
                match = re.search(r"(?:^|\.)layers\.\d+(?:\.|$)", name)
                key = name[:match.end()].rstrip(".") if match else name
                grouped.setdefault(key, []).append(name)
            groups = list(grouped.values())
        else:
            mapping = {_canonical_name(name): name for name in names}
            groups = [[name if name in names else mapping[_canonical_name(name)] for name in group] for group in target_groups]
        preparation_started = time.perf_counter()
        report = initialize_tara(wrapped, CheckedBatches(), target_modules=names, target_groups=groups,
                                 progress_callback=progress_callback)
        count = len(calibration_identity["sample_ids"])
        _require(set(report["modules"]) == set(names)
                 and all(value["calibration_batches"] == count for value in report["modules"].values()),
                 "actual_calibration_count_or_targets_mismatch")
        factors, balancing_reports = {}, {}
        for name in names:
            module = dict(wrapped.named_modules())[name]
            a, b, balance_report = _balanced_pair(module.lora_A["default"].weight,
                                      module.lora_B["default"].weight, name)
            factors[_canonical_name(name)] = {"A": a.detach(), "B": b.detach()}
            balancing_reports[_canonical_name(name)] = balance_report
        metadata["preparation_report"] = report
        metadata["balancing_reports"] = balancing_reports
        metadata["preparation_seconds"] = time.perf_counter() - preparation_started
        metadata["method_variant"] = "Algorithm 1 plus per-rank L2 balancing; not unmodified paper parameterization"
        return _save_artifact(_new_artifact(factors, metadata), outnew)
    finally:
        _restore_rng(state)
