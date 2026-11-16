"""Independent per-rank ordinary L2 gauge balancing for PEFT LoRA factors.

This is a post-initialization reparameterization, NOT original TaRA Algorithm 1.
It preserves each B[:, i] @ A[i, :] mathematically, but changes the Euclidean
factor-gradient geometry. No calibration, model loading, SVD, or training occurs.
"""
import math
import random
import statistics

import numpy as np
import torch
from torch import nn


class FactorBalanceError(ValueError):
    """Fail-closed balancing error with machine-readable location and reason."""

    def __init__(self, reason, *, rank_index=None, factor=None):
        self.rank_index = rank_index
        self.reason = reason
        self.factor = factor
        where = "layer" if rank_index is None else f"rank_index={rank_index}"
        if factor is not None:
            where += f", factor={factor}"
        super().__init__(f"{where}: {reason}")


def _fail(reason, rank_index=None, factor=None):
    raise FactorBalanceError(reason, rank_index=rank_index, factor=factor)


def _l2(values, *, rank_index=None, factor=None):
    """Stable float64 L2 without squaring unscaled very large/small values."""
    values = values.detach().to(dtype=torch.float64)
    maximum = float(values.abs().max())
    if not math.isfinite(maximum):
        _fail("nonfinite_values", rank_index, factor)
    if maximum == 0:
        return 0.0
    result = maximum * float(torch.linalg.vector_norm(values / maximum))
    if not math.isfinite(result):
        _fail("unrepresentable_l2_norm", rank_index, factor)
    return result


def _ratio(numerator, denominator):
    # Ratios are diagnostics, not the computation of c. Keep strict JSON even
    # when a finite float64 pair has an unrepresentably large/small ratio.
    ratio = numerator / denominator
    if not math.isfinite(ratio):
        return "inf"
    if ratio == 0:
        return "underflow"
    return ratio


def _product_diagnostics(a_before, b_before, a_after, b_after, *, rank_index=None):
    """Compare products with one reference matrix and bounded row workspace.

    Called separately for the layer and each rank; no component matrices are
    retained between calls. Products use the supplied dtype, as PEFT does.
    Float64 norm reductions use chunks rather than a second dense double copy.
    """
    reference = b_before @ a_before
    if not torch.isfinite(reference).all():
        _fail("nonfinite_product_before", rank_index)
    rows_per_chunk = max(1, 262144 // reference.shape[1])
    norm_before = norm_after = norm_difference = max_abs_error = 0.0
    for start in range(0, reference.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, reference.shape[0])
        expected = reference[start:stop]
        actual = b_after[start:stop] @ a_after
        if not torch.isfinite(actual).all():
            _fail("nonfinite_product_after", rank_index)
        norm_before = math.hypot(norm_before, _l2(expected, rank_index=rank_index))
        norm_after = math.hypot(norm_after, _l2(actual, rank_index=rank_index))
        actual.sub_(expected)  # Reuse the sole product workspace for its error.
        if not torch.isfinite(actual).all():
            _fail("nonfinite_product_difference", rank_index)
        max_abs_error = max(max_abs_error, float(actual.abs().max()))
        norm_difference = math.hypot(norm_difference, _l2(actual, rank_index=rank_index))
    if not all(math.isfinite(value) for value in (norm_before, norm_after, norm_difference)):
        _fail("unrepresentable_product_norm", rank_index)
    # A layer can have exact cancellation to zero even when all ranks are valid.
    relative = norm_difference / norm_before if norm_before else (0.0 if norm_difference == 0 else "inf")
    if isinstance(relative, float) and not math.isfinite(relative):
        relative = "inf"
    return {"max_abs_error": max_abs_error, "relative_error": relative}, norm_before, norm_after


@torch.no_grad()
def balance_lora_factors_per_rank_l2(A, B, *, scaling=1.0):
    """Return independent balanced (Anew, Bnew, report); never mutate inputs.

    PEFT shapes are A=(rank, in_features), B=(out_features, rank). Each rank uses
    c_i=sqrt(||B[:,i]||_2 / ||A[i,:]||_2), Anew[i]=c_i*A[i], Bnew[:,i]=B[:,i]/c_i.
    Norms and rescaling use float64, then round to the original float32/float64
    dtype. No epsilon, clipping, SVD, or global/layerwise balancing is applied.
    Any zero/nonfinite rank or unrepresentable transformation fails closed with
    FactorBalanceError(rank_index, reason, factor). Inputs (including flags and
    existing .grad objects) are untouched on success and failure. Returned
    tensors are independent leaves with the corresponding input requires_grad
    flags, no autograd history, and no copied .grad.

    The report uses B-column/A-row for its norm ratios. Invariance is measured
    on dtype-rounded products. A zero reference product has relative error 0
    for zero difference, otherwise the strict-JSON string "inf" (no epsilon).
    Process one layer at a time: diagnostics retain one reference dense product
    plus bounded row workspace, never rank-many or whole-model dense products.
    """
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        _fail("factors_must_be_tensors")
    if (A.ndim != 2 or B.ndim != 2 or not all(A.shape) or not all(B.shape)
            or A.shape[0] != B.shape[1]):
        _fail("invalid_factor_shapes")
    if A.dtype not in (torch.float32, torch.float64) or B.dtype != A.dtype:
        _fail("factors_require_matching_float32_or_float64")
    if A.device != B.device or A.device.type != "cpu":
        _fail("factors_require_matching_cpu_device")
    try:
        scaling = float(scaling)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FactorBalanceError("scaling_must_be_finite_and_positive") from exc
    if not math.isfinite(scaling) or scaling <= 0:
        _fail("scaling_must_be_finite_and_positive")

    new_a, new_b = torch.empty_like(A), torch.empty_like(B)
    per_rank = []
    for index in range(A.shape[0]):
        a, b = A[index], B[:, index]
        a_norm = _l2(a, rank_index=index, factor="A")
        b_norm = _l2(b, rank_index=index, factor="B")
        if a_norm == 0:
            _fail("zero_l2_norm", index, "A")
        if b_norm == 0:
            _fail("zero_l2_norm", index, "B")
        # sqrt(b)/sqrt(a) is the same exact formula, avoiding overflow of b/a.
        c = math.sqrt(b_norm) / math.sqrt(a_norm)
        if not math.isfinite(c) or c <= 0:
            _fail("unrepresentable_balance_coefficient", index)
        new_a[index].copy_(a.double() * c)
        new_b[:, index].copy_(b.double() / c)
        a_after = _l2(new_a[index], rank_index=index, factor="Anew")
        b_after = _l2(new_b[:, index], rank_index=index, factor="Bnew")
        if a_after == 0 or b_after == 0:
            _fail("zero_l2_norm_after_rounding", index, "Anew" if a_after == 0 else "Bnew")
        per_rank.append({"index": index, "c": c,
                         "a_norm_before": a_norm, "b_norm_before": b_norm,
                         "norm_ratio_before": _ratio(b_norm, a_norm),
                         "a_norm_after": a_after, "b_norm_after": b_after,
                         "norm_ratio_after": _ratio(b_after, a_after)})

    ba_error, ba_before, ba_after = _product_diagnostics(A, B, new_a, new_b)
    effective_before, effective_after = scaling * ba_before, scaling * ba_after
    if not math.isfinite(effective_before) or not math.isfinite(effective_after):
        _fail("unrepresentable_effective_ba_norm")
    for index, rank_report in enumerate(per_rank):
        error, _, _ = _product_diagnostics(A[index:index + 1], B[:, index:index + 1],
                                          new_a[index:index + 1], new_b[:, index:index + 1],
                                          rank_index=index)
        rank_report["outer_product_invariance"] = error
    a_frob_before, b_frob_before = _l2(A), _l2(B)
    a_frob_after, b_frob_after = _l2(new_a), _l2(new_b)
    report = {"method": "per-rank ordinary L2 factor gauge balancing",
              "not_original_tara_algorithm": True, "scaling": scaling,
              "dtype": str(A.dtype), "shapes": {"A": list(A.shape), "B": list(B.shape)},
              "ratio_definition": "B column L2 norm / A row L2 norm",
              "per_rank": per_rank,
              "layer": {"factor_a_norm_before": a_frob_before, "factor_b_norm_before": b_frob_before,
                        "factor_a_norm_after": a_frob_after, "factor_b_norm_after": b_frob_after,
                        "factor_b_over_a_before": _ratio(b_frob_before, a_frob_before),
                        "factor_b_over_a_after": _ratio(b_frob_after, a_frob_after),
                        "effective_ba_norm_before": effective_before,
                        "effective_ba_norm_after": effective_after, "ba_invariance": ba_error},
              "memory_strategy": "one layer/reference product and bounded row workspace; rank products processed sequentially"}
    new_a.requires_grad_(A.requires_grad)
    new_b.requires_grad_(B.requires_grad)
    return new_a, new_b, report


def _distribution(values):
    values = list(values)
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def _finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_invariance_for_install(error, *, reason, rank_index=None, tolerance=1e-5):
    if not isinstance(error, dict):
        _fail(reason, rank_index)
    absolute, relative = error.get("max_abs_error"), error.get("relative_error")
    if (not _finite_number(absolute) or absolute < 0 or not _finite_number(relative)
            or relative < 0 or relative > tolerance):
        # In particular, a zero-reference nonzero difference reports "inf"
        # and must fail; there is no epsilon or silent cancellation repair.
        _fail(reason, rank_index)


def _validate_staged_layer_for_install(a, b, new_a, new_b, report, *, tolerance=1e-5):
    if (not isinstance(new_a, torch.Tensor) or not isinstance(new_b, torch.Tensor)
            or new_a.shape != a.shape or new_b.shape != b.shape
            or new_a.dtype != a.dtype or new_b.dtype != b.dtype
            or new_a.device != a.device or new_b.device != b.device
            or not isinstance(report, dict)):
        _fail("invalid_staged_factors_or_report")
    ranks = report.get("per_rank")
    if not isinstance(ranks, list) or len(ranks) != a.shape[0]:
        _fail("invalid_staged_rank_report")
    for index, rank in enumerate(ranks):
        if not isinstance(rank, dict) or rank.get("index") != index:
            _fail("invalid_staged_rank_report", index)
        actual_a = _l2(new_a[index], rank_index=index, factor="Anew")
        actual_b = _l2(new_b[:, index], rank_index=index, factor="Bnew")
        reported_a, reported_b = rank.get("a_norm_after"), rank.get("b_norm_after")
        ratio = rank.get("norm_ratio_after")
        if (actual_a <= 0 or actual_b <= 0 or
                not _finite_number(reported_a) or reported_a <= 0 or
                not _finite_number(reported_b) or reported_b <= 0 or
                not _finite_number(ratio) or ratio <= 0 or
                abs(ratio - 1.) > tolerance or
                abs(actual_b / actual_a - 1.) > tolerance or
                abs(reported_b / reported_a - 1.) > tolerance):
            _fail("post_balance_norm_ratio_out_of_tolerance", index)
        _validate_invariance_for_install(rank.get("outer_product_invariance"),
                                         reason="component_invariance_out_of_tolerance",
                                         rank_index=index, tolerance=tolerance)
    layer = report.get("layer")
    _validate_invariance_for_install(layer.get("ba_invariance") if isinstance(layer, dict) else None,
                                     reason="layer_ba_invariance_out_of_tolerance", tolerance=tolerance)


@torch.no_grad()
def balance_model_lora_factors_per_rank_l2(model, *, adapter_name="default", target_modules=None):
    """Stage and install ordinary PEFT factors once, without optimizer/gradient state.

    Only enabled, single-adapter, unmerged/non-transposed CPU float32 Linear
    LoRA layers without adapter biases or variants are supported. Any existing
    parameter .grad is rejected, including gradients on non-target parameters.
    All validation and balancing completes before any factor is installed.
    The fixed 1e-5 pre-install gate requires balanced rank norms and finite
    per-component/layer BA relative errors <=1e-5; no epsilon or repair is used.
    Only low-rank tensors and numerical reports are staged across layers; base
    weights, frozen residuals and all biases remain untouched. Successful calls
    set _tara_per_rank_l2_balance_applied; repeating on that instance is refused.
    Requires-grad/training flags and Torch CPU/Python/NumPy RNG are preserved on
    success and failure. There is no model forward, calibration or training.
    """
    if not isinstance(model, nn.Module):
        _fail("model_must_be_nn_module")
    if getattr(model, "_tara_per_rank_l2_balance_applied", False):
        _fail("model_already_balanced")
    if any(parameter.grad is not None for parameter in model.parameters()):
        _fail("existing_parameter_gradient")
    if isinstance(target_modules, str):
        _fail("target_modules_must_be_sequence")
    modules = dict(model.named_modules())
    names = list(target_modules) if target_modules is not None else [
        name for name, module in modules.items()
        if hasattr(module, "lora_A") and hasattr(module, "base_layer")]
    if (not names or not all(isinstance(name, str) for name in names)
            or len(set(names)) != len(names)):
        _fail("targets_must_be_unique_nonempty_names")
    targets = []
    for name in names:
        module = modules.get(name)
        if module is None or not isinstance(getattr(module, "base_layer", None), nn.Linear):
            _fail(f"unsupported_target:{name}")
        if getattr(module, "merged", False) or getattr(module, "fan_in_fan_out", False):
            _fail(f"merged_or_transposed_target:{name}")
        if any(getattr(module, "use_dora", {}).values()) or getattr(module, "lora_variant", {}):
            _fail(f"adapter_variant_unsupported:{name}")
        if getattr(module, "disable_adapters", False):
            _fail(f"disabled_adapter:{name}")
        if hasattr(module, "active_adapters") and list(module.active_adapters) != [adapter_name]:
            _fail(f"single_requested_active_adapter_required:{name}")
        if (set(getattr(module, "lora_A", {})) != {adapter_name}
                or set(getattr(module, "lora_B", {})) != {adapter_name}):
            _fail(f"single_requested_adapter_required:{name}")
        a_layer, b_layer = module.lora_A[adapter_name], module.lora_B[adapter_name]
        if any(not isinstance(layer, nn.Linear) or layer.bias is not None for layer in (a_layer, b_layer)):
            _fail(f"bias_free_linear_factors_required:{name}")
        a, b, w = a_layer.weight, b_layer.weight, module.base_layer.weight
        if any(tensor.dtype != torch.float32 or tensor.device.type != "cpu" for tensor in (a, b, w)):
            _fail(f"cpu_float32_targets_required:{name}")
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]
                or (b.shape[0], a.shape[1]) != tuple(w.shape)):
            _fail(f"factor_shape_mismatch:{name}")
        scaling = float(module.scaling[adapter_name])
        if not math.isfinite(scaling) or scaling <= 0:
            _fail(f"invalid_scaling:{name}")
        targets.append((name, a, b, scaling))
    aliases = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    if any(len(aliases[id(parameter)]) != 1 for _, a, b, _ in targets for parameter in (a, b)):
        _fail("shared_target_factors_unsupported")

    training = {module: module.training for module in model.modules()}
    requires = {parameter: parameter.requires_grad for parameter in model.parameters()}
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    pending, reports = [], {}
    try:
        for name, a, b, scaling in targets:
            try:
                new_a, new_b, report = balance_lora_factors_per_rank_l2(a, b, scaling=scaling)
            except FactorBalanceError as exc:
                exc.target_name = name
                exc.args = (f"target={name}: {exc}",)
                raise
            reports[name] = report
            pending.append((a, b, new_a, new_b))
        # Every layer has been staged, but no original parameter is modified.
        # Reject the complete installation if any layer's diagnostics fail.
        for (name, _, _, _), (a, b, new_a, new_b) in zip(targets, pending):
            try:
                _validate_staged_layer_for_install(a, b, new_a, new_b, reports[name])
            except FactorBalanceError as exc:
                exc.target_name = name
                exc.args = (f"target={name}: {exc}",)
                raise
        # Retain only low-rank originals for exceptional copy rollback, not any
        # layer-sized base/residual or diagnostic product matrices.
        originals = [(a, b, a.detach().clone(), b.detach().clone()) for a, b, _, _ in pending]
        try:
            for a, b, new_a, new_b in pending:
                a.copy_(new_a)
                b.copy_(new_b)
        except Exception:
            for a, b, original_a, original_b in originals:
                a.copy_(original_a)
                b.copy_(original_b)
            raise
        model._tara_per_rank_l2_balance_applied = True
    finally:
        for parameter, flag in requires.items():
            parameter.requires_grad_(flag)
        for module, flag in training.items():
            module.training = flag
        torch.set_rng_state(rng[0])
        random.setstate(rng[1])
        np.random.set_state(rng[2])

    ranks = [rank for report in reports.values() for rank in report["per_rank"]]
    rank_keys = ("a_norm_before", "b_norm_before", "norm_ratio_before", "a_norm_after",
                 "b_norm_after", "norm_ratio_after", "c")
    layer_keys = ("factor_a_norm_before", "factor_b_norm_before", "factor_a_norm_after",
                  "factor_b_norm_after", "factor_b_over_a_before", "factor_b_over_a_after",
                  "effective_ba_norm_before", "effective_ba_norm_after")
    # Wrapper inputs are float32, so finite nonzero factor norm ratios fit float64.
    summary = {"per_rank": {key: _distribution(rank[key] for rank in ranks) for key in rank_keys},
               "per_layer": {key: _distribution(report["layer"][key] for report in reports.values())
                             for key in layer_keys},
               "max_component_max_abs_error": max(rank["outer_product_invariance"]["max_abs_error"] for rank in ranks),
               "max_ba_max_abs_error": max(report["layer"]["ba_invariance"]["max_abs_error"]
                                           for report in reports.values())}
    for key, errors in (("max_component_relative_error", [rank["outer_product_invariance"]["relative_error"]
                                                         for rank in ranks]),
                        ("max_ba_relative_error", [report["layer"]["ba_invariance"]["relative_error"]
                                                  for report in reports.values()])):
        summary[key] = "inf" if "inf" in errors else max(errors)
    return {"method": "per-rank ordinary L2 factor gauge balancing",
            "not_original_tara_algorithm": True, "adapter_name": adapter_name,
            "target_modules": names, "module_count": len(reports), "rank_components": len(ranks),
            "modules": reports, "summary": summary,
            "installation_validation": {"passed": True, "relative_tolerance": 1e-5,
                                        "balanced_rank_norms": True, "rank_outer_products": True,
                                        "layer_ba_products": True},
            "one_time_guard": "_tara_per_rank_l2_balance_applied"}
