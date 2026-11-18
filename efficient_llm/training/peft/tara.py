"""Independent Algorithm 1 implementation from https://arxiv.org/html/2609.02639.

Covariances are uncentered sums (not parameter gradients). Only float32 CPU
linear weights are supported. Calibration never changes the original function;
all groups finish collecting before any adapters/residuals are installed.
"""
import copy
import math
import operator
import time

import torch
from torch import nn


def _positive_integer(value, name):
    try:
        integer = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if isinstance(value, bool) or integer < 1:
        raise ValueError(f"{name} must be a positive integer")
    return integer


def _real_cpu_tensor(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ValueError(f"{name} must be a real floating-point tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU")


class StreamingCovariance:
    """Streaming uncentered X.T @ X, never retaining observations or graphs."""
    def __init__(self, features, device="cpu"):
        features = _positive_integer(features, "features")
        if torch.device(device).type != "cpu":
            raise ValueError("Streaming covariance is CPU-only")
        self.matrix = torch.zeros(features, features, dtype=torch.float32, device=device)
        self.count = 0

    @torch.no_grad()
    def update(self, values):
        _real_cpu_tensor(values, "Calibration observations")
        if values.ndim < 1 or values.shape[-1] != self.matrix.shape[0]:
            raise ValueError("Calibration observations have the wrong feature dimension")
        x = values.detach().to(dtype=torch.float32).reshape(-1, self.matrix.shape[0])
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite calibration activations/gradients")
        self.matrix.addmm_(x.T, x)
        self.count += x.shape[0]


def _norm(value):
    # Double reduction avoids overflow/underflow in float32 diagnostic norms.
    return torch.linalg.vector_norm(value, dtype=torch.float64)


def _relative(actual, expected):
    return float(_norm(actual - expected) /
                 _norm(expected).clamp_min(torch.finfo(torch.float64).tiny))


def _spectrum_diagnostics(singular, rows, columns):
    maximum, minimum = float(singular.max()), float(singular.min())
    tolerance = max(rows, columns) * torch.finfo(singular.dtype).eps * maximum
    numerical_rank = int((singular > tolerance).sum())
    is_singular = numerical_rank < min(rows, columns)
    # Strings, not IEEE Infinity, make singular cases valid strict JSON.
    condition = "inf" if is_singular else maximum / minimum
    return {"min_singular": minimum, "max_singular": maximum,
            "numerical_rank": numerical_rank, "rank_tolerance": tolerance,
            "singular": is_singular, "condition_number": condition}


@torch.no_grad()
def _damp(covariance):
    _real_cpu_tensor(covariance, "Covariance")
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not covariance.shape[0]:
        raise ValueError("Covariance must be nonempty and square")
    if not torch.isfinite(covariance).all():
        raise ValueError("Nonfinite covariance")
    covariance = covariance.detach().float()
    if not torch.isfinite(covariance).all():
        raise ValueError("Covariance overflows float32")
    symmetry = _relative(covariance, covariance.T)
    if symmetry > 1e-5:
        raise ValueError("Covariance is not symmetric")
    covariance = torch.lerp(covariance, covariance.T, 0.5)
    # A symmetric matrix's singular values are abs(eigenvalues). One eigensolve
    # supplies beta, raw rank/condition and damped spectrum; M still uses exact SVD.
    eigen = torch.linalg.eigvalsh(covariance)
    if not torch.isfinite(eigen).all():
        raise ValueError("Nonfinite covariance spectrum")
    singular = eigen.abs()
    raw = _spectrum_diagnostics(singular, *covariance.shape)
    eigen_min = float(eigen[0])
    if eigen_min < -1e-5 * raw["max_singular"]:
        raise ValueError("Covariance is not positive semidefinite")
    beta = singular.mean()
    damping = 0.01 * beta
    if not torch.isfinite(damping) or damping <= 0:
        raise ValueError("Zero covariance: fixed mean-singular damping cannot make it invertible")
    shifted = eigen + damping
    if float(shifted[0]) <= 0 or not torch.isfinite(shifted).all():
        raise ValueError("Fixed damping did not produce a positive definite covariance")
    # Shift the private symmetrized copy in place, avoiding an extra dense eye.
    covariance.diagonal().add_(damping)
    report = {"shape": list(covariance.shape),
              "spectrum_method": "eigvalsh; mean singular value = mean abs eigenvalue for symmetric covariance",
              "mean_singular_value": float(beta),
              "damping": float(damping), "raw_min_eigenvalue": eigen_min,
              "symmetry_relative_error": symmetry,
              "damped_min_singular": float(shifted[0]),
              "damped_max_singular": float(shifted[-1]),
              "damped_condition_number": float(shifted[-1] / shifted[0])}
    report.update({f"raw_{key}": value for key, value in raw.items()})
    return covariance, report


@torch.no_grad()
def tara_factors(weight, cov_x, cov_g, rank, scaling=1.0):
    """Return (A, B, W_res, diagnostics), with W_res + scaling*B@A = W0.

    Balanced factors absorb 1/sqrt(scaling) each, so the effective TaRA
    component and residual are independent of PEFT alpha/r (also rsLoRA).
    The right inverse mapping is implemented by a transposed linear solve.
    """
    started = time.perf_counter()
    scaling = float(scaling)
    if not math.isfinite(scaling) or scaling <= 0:
        raise ValueError("PEFT scaling must be finite and positive")
    rank = _positive_integer(rank, "Rank")
    _real_cpu_tensor(weight, "Weight")
    _real_cpu_tensor(cov_x, "Input covariance")
    _real_cpu_tensor(cov_g, "Output-gradient covariance")
    if weight.ndim != 2 or rank > min(weight.shape):
        raise ValueError("Rank must be in [1, min(out_features, in_features)]")
    w = weight.detach().float()
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite weight")
    if cov_x.shape != (w.shape[1], w.shape[1]) or cov_g.shape != (w.shape[0], w.shape[0]):
        raise ValueError("Covariance dimensions do not match weight")
    x, dx = _damp(cov_x)
    g, dg = _damp(cov_g)
    weighted = g @ w @ x
    if not torch.isfinite(weighted).all():
        raise ValueError("Nonfinite curvature-weighted matrix")
    svd_started = time.perf_counter()
    u, s, vh = torch.linalg.svd(weighted, full_matrices=False)
    weighted_svd_seconds = time.perf_counter() - svd_started
    if not torch.isfinite(s).all():
        raise ValueError("Nonfinite weighted singular values")
    if (s < 0).any() or not torch.isfinite(u).all() or not torch.isfinite(vh).all():
        raise ValueError("Invalid weighted SVD output")
    root = s[:rank].sqrt()
    left, right = u[:, :rank] * root, root[:, None] * vh[:rank]
    b0 = torch.linalg.solve(g, left)
    a0 = torch.linalg.solve(x.T, right.T).T
    a, b = a0 / math.sqrt(scaling), b0 / math.sqrt(scaling)
    component = scaling * (b @ a)
    residual = w - component
    truncated = (u[:, :rank] * s[:rank]) @ vh[:rank]
    report = {"rank": rank, "scaling": scaling, "c": 0.01, "cov_x": dx, "cov_g": dg,
              "shapes": {"weight": list(w.shape), "cov_x": list(x.shape), "cov_g": list(g.shape),
                         "factor_a": list(a.shape), "factor_b": list(b.shape),
                         "residual": list(residual.shape)},
              "weighted_spectrum": _spectrum_diagnostics(s, *weighted.shape),
              "weighted_singular_values": s.tolist(),
              "left_solve_relative_error": _relative(g @ b0, left),
              "right_solve_relative_error": _relative(a0 @ x, right),
              "mapping_relative_error": _relative(g @ component @ x, truncated),
              "weighted_truncation_relative_error": _relative(truncated, weighted),
              "function_preservation_relative_error": _relative(residual + component, w),
              "factor_a_norm": float(_norm(a)),
              "factor_b_norm": float(_norm(b)),
              "effective_ba_norm": float(_norm(component)),
              "svd_success": True,
              "residual_norm": float(_norm(residual))}
    if not all(torch.isfinite(t).all() for t in (a, b, residual)):
        raise ValueError("Nonfinite TaRA factors")
    report.update(weighted_svd_seconds=weighted_svd_seconds,
                  total_seconds=time.perf_counter() - started)
    return a, b, residual, report


def initialize_tara(model, calibration_batches, target_modules=None, *, group_size=1,
                    target_groups=None, adapter_name="default", loss_fn=None, damping_c=0.01,
                    progress_callback=None):
    """Initialize pristine ordinary PEFT Linear adapters using Algorithm 1.

    Data must be reiterable, deterministic, and nonempty. ``loss_fn(model,batch)``
    may override the default model(**batch).loss. Padding is included in the
    activation second moment; loss masking is the caller's responsibility.
    ``target_groups`` is an optional exact partition of target module names, for
    example one group per Transformer block; otherwise use ``group_size``.
    All groups observe the original model, in eval mode with parameters frozen.
    Only low-rank factors are cached until every group succeeds. There is no
    dense residual cache, and only one layer's exact SVD runs at a time.
    Function preservation refers to eval/no-dropout execution. Restoring training
    mode also restores adapter dropout, whose stochastic path need not match.
    Save modified base weights separately: a standard PEFT adapter save alone
    does NOT preserve the initialized model.

    ``progress_callback(event)`` receives synchronous, tensor-free JSON snapshots
    for group_start, sample_backward_complete, module_factorization_complete,
    group_end, and all_installed. group_index is zero-based; sample_index is the
    one-based supplied calibration batch index (one sample for microbatch size 1).
    total_samples is len(calibration_batches), or None if unavailable. Callbacks
    must not mutate the model/batches. Exceptions propagate with hooks/flags
    cleaned up. Pre-install exceptions leave weights unchanged; all_installed
    is post-install notification, so its exception does NOT roll weights back.
    """
    started = time.perf_counter()
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback must be callable or None")
    if damping_c != 0.01:
        raise ValueError("Algorithm 1 uses fixed damping_c=0.01")
    group_size = _positive_integer(group_size, "group_size")
    if torch.is_inference_mode_enabled():
        raise ValueError("Calibration requires autograd, not torch.inference_mode")
    if iter(calibration_batches) is calibration_batches:
        raise ValueError("Calibration batches must be reiterable, not an iterator")
    if isinstance(target_modules, str):
        raise ValueError("target_modules must be a sequence of names, not a string")
    modules = dict(model.named_modules())
    names = list(target_modules) if target_modules is not None else [
        n for n, m in modules.items() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
    if not names or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        raise ValueError("Need unique nonempty target modules")
    targets = {}
    for name in names:
        m = modules.get(name)
        if m is None or not isinstance(getattr(m, "base_layer", None), nn.Linear):
            raise ValueError(f"Target {name!r} must have a torch.nn.Linear base layer")
        if m.base_layer.weight.dtype != torch.float32 or m.base_layer.weight.device.type != "cpu":
            raise ValueError("TaRA requires float32 CPU torch.nn.Linear base weights")
        if getattr(m, "merged", False) or getattr(m, "fan_in_fan_out", False):
            raise ValueError("Merged/transposed adapters are unsupported")
        if any(getattr(m, "use_dora", {}).values()):
            raise ValueError("DoRA is not ordinary additive LoRA")
        if (adapter_name not in getattr(m, "lora_A", {}) or
                adapter_name not in getattr(m, "lora_B", {})):
            raise ValueError("Missing requested adapter")
        if getattr(m, "disable_adapters", False):
            raise ValueError("Requested adapter must be enabled")
        if hasattr(m, "active_adapters") and list(m.active_adapters) != [adapter_name]:
            raise ValueError("Exactly the requested adapter must be active")
        a_layer, b_layer = m.lora_A[adapter_name], m.lora_B[adapter_name]
        if any(not isinstance(t, nn.Linear) or t.bias is not None for t in (a_layer, b_layer)):
            raise ValueError("TaRA requires bias-free Linear adapter factors")
        if any(t.weight.dtype != torch.float32 or t.weight.device.type != "cpu"
               for t in (a_layer, b_layer)):
            raise ValueError("TaRA requires float32 CPU adapter factors")
        out_features, in_features = m.base_layer.weight.shape
        rank = a_layer.weight.shape[0]
        if (not 0 < rank <= min(out_features, in_features) or
                a_layer.weight.shape != (rank, in_features) or
                b_layer.weight.shape != (out_features, rank)):
            raise ValueError("Adapter factor shapes do not match the base weight")
        scaling = float(m.scaling[adapter_name])
        if not math.isfinite(scaling) or scaling <= 0:
            raise ValueError("PEFT scaling must be finite and positive")
        if not torch.isfinite(a_layer.weight).all():
            raise ValueError("Nonfinite adapter factors")
        if torch.count_nonzero(b_layer.weight).item():
            raise ValueError("Initialize on pristine zero-B LoRA adapters only")
        targets[name] = m
    # A residual update must not silently alter another tied layer or adapter.
    aliases = {}
    for parameter_name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(parameter_name)
    for m in targets.values():
        for parameter in (m.base_layer.weight, m.lora_A[adapter_name].weight,
                          m.lora_B[adapter_name].weight):
            if len(aliases[id(parameter)]) != 1:
                raise ValueError("Shared/tied target weights are unsupported")
    if target_groups is None:
        groups = [names[start:start + group_size] for start in range(0, len(names), group_size)]
    else:
        if isinstance(target_groups, str):
            raise ValueError("target_groups must be a partition of target module names")
        groups = []
        for group in target_groups:
            if isinstance(group, str):
                raise ValueError("Each target group must be a nonempty sequence of names")
            groups.append(list(group))
        flattened = [name for group in groups for name in group]
        if (not groups or any(not group for group in groups) or
                not all(isinstance(n, str) for n in flattened) or
                len(flattened) != len(names) or set(flattened) != set(names)):
            raise ValueError("target_groups must partition every target exactly once")
    covariance_bytes = [sum(4 * sum(dimension ** 2 for dimension in targets[n].base_layer.weight.shape)
                            for n in group) for group in groups]
    peak_covariance_bytes = max(covariance_bytes)
    try:
        total_samples = len(calibration_batches)
    except (TypeError, NotImplementedError):
        total_samples = None

    def emit(event, *, group_index=None, sample_index=None, target_name=None, **details):
        if progress_callback is None:
            return
        snapshot = {"schema_version": 1, "event": event,
                    "elapsed_seconds": time.perf_counter() - started,
                    "group_index": group_index, "total_groups": len(groups),
                    "sample_index": sample_index, "total_samples": total_samples,
                    "sample_unit": "supplied calibration batch",
                    "target_name": target_name,
                    "target_modules": list(names if group_index is None else groups[group_index])}
        snapshot.update(details)
        # The observer can log/retain/annotate this small snapshot, but must not
        # gain references to mutable reports, activations, factors, or graphs.
        progress_callback(copy.deepcopy(snapshot))

    training = {m: m.training for m in model.modules()}
    requires = {p: p.requires_grad for p in model.parameters()}
    pending, reports, group_reports = [], {}, []
    try:
        model.eval()
        for p in requires:
            p.requires_grad_(False)
        for group_index, group in enumerate(groups):
            emit("group_start", group_index=group_index,
                 covariance_bytes=covariance_bytes[group_index])
            collect_started = time.perf_counter()
            stats, handles = {}, []
            try:
                for name in group:
                    m = targets[name]
                    w = m.base_layer.weight
                    cx = StreamingCovariance(w.shape[1], w.device)
                    cg = StreamingCovariance(w.shape[0], w.device)
                    stats[name] = (cx, cg)
                    def prepare_input(module, args, kwargs):
                        value = args[0] if args else kwargs["input"]
                        if not value.requires_grad:
                            # Do not mutate caller-owned batch requires_grad flags.
                            value = value.detach().requires_grad_(True)
                            if args:
                                return (value, *args[1:]), kwargs
                            return args, dict(kwargs, input=value)
                    def hook(module, args, kwargs, output, cx=cx, cg=cg):
                        cx.update(args[0] if args else kwargs["input"])
                        if not output.requires_grad:
                            raise RuntimeError("Linear output has no gradient")
                        # G is dL/d(linear output), shape [..., out_features],
                        # not the aggregated out_features x in_features weight grad.
                        output.register_hook(lambda grad: cg.update(grad))
                    handles.append(m.base_layer.register_forward_pre_hook(prepare_input, with_kwargs=True))
                    handles.append(m.base_layer.register_forward_hook(hook, with_kwargs=True))
                batches = 0
                with torch.enable_grad():
                    for batch in calibration_batches:
                        loss = loss_fn(model, batch) if loss_fn else model(**batch).loss
                        if not isinstance(loss, torch.Tensor) or loss.ndim or not torch.isfinite(loss):
                            raise ValueError("Calibration loss must be a finite scalar")
                        loss.backward()
                        batches += 1
                        loss_value = float(loss.detach())
                        # Release the last graph and its output-hook covariance
                        # closures before observer sampling / factorization.
                        del loss
                        emit("sample_backward_complete", group_index=group_index,
                             sample_index=batches, loss=loss_value)
                if not batches:
                    raise ValueError("Empty calibration dataset")
            finally:
                for handle in handles:
                    handle.remove()
            del hook, prepare_input, cx, cg
            calibration_collect_seconds = time.perf_counter() - collect_started
            factor_started = time.perf_counter()
            for name in group:
                m = targets[name]
                cx, cg = stats.pop(name)
                if cx.count == 0 or cg.count != cx.count:
                    raise ValueError("Missing or mismatched input/output-gradient observations")
                a, b, residual, report = tara_factors(m.base_layer.weight, cx.matrix, cg.matrix,
                                                     m.lora_A[adapter_name].weight.shape[0],
                                                     float(m.scaling[adapter_name]))
                report.update(input_rows=cx.count, gradient_rows=cg.count,
                              calibration_batches=batches, group_index=group_index)
                reports[name] = report
                pending.append((m, a, b))
                del residual, cx, cg
                emit("module_factorization_complete", group_index=group_index, target_name=name,
                     cov_x=report["cov_x"], cov_g=report["cov_g"],
                     svd_success=report["svd_success"],
                     factor_a_norm=report["factor_a_norm"], factor_b_norm=report["factor_b_norm"],
                     effective_ba_norm=report["effective_ba_norm"],
                     weighted_svd_seconds=report["weighted_svd_seconds"],
                     total_seconds=report["total_seconds"])
            group_reports.append({"group_index": group_index, "target_modules": list(group),
                                  "calibration_batches": batches,
                                  "calibration_collect_seconds": calibration_collect_seconds,
                                  "factorization_seconds": time.perf_counter() - factor_started,
                                  "covariance_bytes": covariance_bytes[group_index]})
            emit("group_end", **{key: value for key, value in group_reports[-1].items()
                                  if key != "target_modules"})
        with torch.no_grad():
            for m, a, b in pending:
                m.lora_A[adapter_name].weight.copy_(a)
                m.lora_B[adapter_name].weight.copy_(b)
                m.base_layer.weight.sub_(float(m.scaling[adapter_name]) * (b @ a))
        emit("all_installed", installed_modules=len(pending))
    finally:
        for p, flag in requires.items():
            p.requires_grad_(flag)
        for m, flag in training.items():
            m.training = flag
    return {"algorithm": "TaRA Algorithm 1", "c": 0.01, "covariance": "uncentered float32 sums",
            "gradient_observation": "linear output gradient dL/dY, not parameter gradient dL/dW",
            "covariance_spectrum": "eigvalsh: singular values = abs(eigenvalues) for symmetric covariance",
            "group_size": group_size, "grouping": "explicit" if target_groups is not None else "group_size",
            "target_groups": groups, "calibration_passes": len(groups), "groups": group_reports,
            "calibration_collect_seconds": sum(g["calibration_collect_seconds"] for g in group_reports),
            "factorization_seconds": sum(g["factorization_seconds"] for g in group_reports),
            "init_seconds": time.perf_counter() - started,
            "peak_covariance_bytes": peak_covariance_bytes,
            "peak_covariance_bytes_scope": "streaming accumulators only; excludes damping/SVD workspace and pending factors",
            "modules": reports,
            "requires_residual_base_save": True}
