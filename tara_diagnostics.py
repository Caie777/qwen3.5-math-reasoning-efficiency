"""Bounded, read-only ordinary-LoRA weight-space gradient diagnostics.

PEFT 0.18.1 ``Linear.forward`` adds ``scaling * B(A(dropout(x)))``;
``Linear.get_delta_weight`` returns ``transpose(B @ A) * scaling`` (installed
``peft/tuners/lora/layer.py`` lines 745-768 and 779-807 respectively). We
support only the non-transposed, unmerged, single-adapter nn.Linear case.
In eval mode dropout is identity and the effective weight is W + s B A.
These are Euclidean/SGD directions, NOT Adam/preconditioned optimizer steps.
No optimizer, model loading, calibration, or experiment is performed here.
"""
import math
from itertools import islice

import torch
from torch import nn


def effective_weight_direction(a, b, grad_a, grad_b, scaling=1.0, *, update=False):
    """Return s*(grad_B@A + B@grad_A), or its negative for an SGD update.

    This is the derivative of the effective weight, not the finite-step change:
    updating both factors also introduces an order-learning_rate**2 term.
    Inputs are detached; this diagnostic does not create an autograd graph.
    """
    if not math.isfinite(scaling) or scaling <= 0:
        raise ValueError("scaling must be finite and positive")
    if (a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]
            or grad_a.shape != a.shape or grad_b.shape != b.shape):
        raise ValueError("Incompatible LoRA factor/gradient shapes")
    tensors = (a, b, grad_a, grad_b)
    if any(t.device != a.device or t.dtype != a.dtype for t in tensors):
        raise ValueError("Factors and gradients must share dtype and device")
    if not all(torch.isfinite(t).all() for t in tensors):
        raise ValueError("Nonfinite LoRA factors or gradients")
    with torch.no_grad():
        direction = grad_b @ a
        direction.addmm_(b, grad_a).mul_(scaling)
        if update:
            direction.neg_()
    if not torch.isfinite(direction).all():
        raise ValueError("Nonfinite effective weight direction")
    return direction


class StreamingWeightGradient:
    """Accumulate sum(g.T@x) per invocation, retaining no token history.

    Each update uses the exact loss output gradient (including loss reduction,
    masks and scaling). This does not divide by rows a second time.
    """
    def __init__(self, out_features, in_features, *, dtype=torch.float32, device="cpu"):
        self.matrix = torch.zeros(out_features, in_features, dtype=dtype, device=device)
        self.rows = 0
        self.calls = 0

    def update(self, inputs, output_gradient):
        if (inputs.shape[:-1] != output_gradient.shape[:-1]
                or inputs.shape[-1] != self.matrix.shape[1]
                or output_gradient.shape[-1] != self.matrix.shape[0]):
            raise ValueError("Input/output-gradient shapes do not match linear weight")
        x = inputs.detach().reshape(-1, self.matrix.shape[1]).to(self.matrix)
        g = output_gradient.detach().reshape(-1, self.matrix.shape[0]).to(self.matrix)
        if not torch.isfinite(x).all() or not torch.isfinite(g).all():
            raise ValueError("Nonfinite diagnostic inputs/output gradients")
        with torch.no_grad():
            self.matrix.addmm_(g.T, x)
        self.rows += x.shape[0]
        self.calls += 1


def _summary(observations):
    values = [r["cosine_positive_gradient"] for r in observations
              if r["cosine_positive_gradient"] is not None]
    summary = {"observations": len(observations), "valid_cosines": len(values),
               "zero_norm_observations": sum(r["zero_norm"] for r in observations),
               "mean": None, "median": None, "p10": None, "p90": None}
    if values:
        t = torch.tensor(values, dtype=torch.float64)
        summary.update(mean=float(t.mean()), median=float(torch.quantile(t, .5)),
                       p10=float(torch.quantile(t, .1)), p90=float(torch.quantile(t, .9)))
    return summary


def _alignment(gradient, direction):
    if not torch.isfinite(gradient).all() or not torch.isfinite(direction).all():
        raise ValueError("Nonfinite weight gradient/direction")
    gn = float(torch.linalg.vector_norm(gradient, dtype=torch.float64))
    dn = float(torch.linalg.vector_norm(direction, dtype=torch.float64))
    zero = gn == 0.0 or dn == 0.0
    # Chunked float64 products/accumulation avoid another dense layer-sized
    # product or casts, and avoid overflow of individual float32 products.
    gf, df = gradient.reshape(-1), direction.reshape(-1)
    dot = math.fsum(float((gf[i:i + 4096].double() * df[i:i + 4096].double()).sum())
                    for i in range(0, gf.numel(), 4096))
    if not all(math.isfinite(v) for v in (gn, dn, dot)):
        raise ValueError("Nonfinite gradient norm or inner product")
    cosine = None if zero else max(-1.0, min(1.0, (dot / gn) / dn))
    return {"full_weight_gradient_norm": gn, "effective_gradient_norm": dn,
            "cosine_positive_gradient": cosine,
            "cosine_negative_update_vs_full_gradient": None if zero else -cosine,
            "zero_norm": zero,
            "zero_full_gradient": gn == 0.0, "zero_effective_gradient": dn == 0.0}


def _targets(model, target_modules, adapter_name):
    modules = dict(model.named_modules())
    names = list(target_modules) if target_modules is not None else [
        n for n, m in modules.items() if hasattr(m, "lora_A") and hasattr(m, "base_layer")]
    if not names or len(set(names)) != len(names):
        raise ValueError("Need unique nonempty target module names")
    targets = []
    for name in names:
        if name not in modules:
            raise ValueError(f"Unknown target module: {name}")
        m = modules[name]
        if not isinstance(getattr(m, "base_layer", None), nn.Linear):
            raise ValueError(f"{name}: only ordinary PEFT nn.Linear is supported")
        if getattr(m, "merged", False) or getattr(m, "fan_in_fan_out", False):
            raise ValueError(f"{name}: merged/transposed LoRA is unsupported")
        if getattr(m, "disable_adapters", False):
            raise ValueError(f"{name}: adapter must be enabled")
        if any(getattr(m, "use_dora", {}).values()) or getattr(m, "lora_variant", {}):
            raise ValueError(f"{name}: LoRA variants are unsupported")
        if hasattr(m, "active_adapters") and list(m.active_adapters) != [adapter_name]:
            raise ValueError(f"{name}: exactly the requested adapter must be active")
        if adapter_name not in m.lora_A or adapter_name not in m.lora_B:
            raise ValueError(f"{name}: missing adapter {adapter_name}")
        la, lb = m.lora_A[adapter_name], m.lora_B[adapter_name]
        if not isinstance(la, nn.Linear) or not isinstance(lb, nn.Linear):
            raise ValueError(f"{name}: expected linear LoRA factors")
        if la.bias is not None or lb.bias is not None:
            raise ValueError(f"{name}: adapter biases are unsupported")
        a, b, w = la.weight, lb.weight, m.base_layer.weight
        if (w.dtype not in (torch.float32, torch.float64)
                or any(t.dtype != w.dtype or t.device != w.device for t in (a, b))):
            raise ValueError(f"{name}: weights must share float32/float64 dtype and device")
        if (a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]
                or (b.shape[0], a.shape[1]) != tuple(w.shape)):
            raise ValueError(f"{name}: incompatible base and adapter shapes")
        scaling = float(m.scaling[adapter_name])
        if not math.isfinite(scaling) or scaling <= 0:
            raise ValueError(f"{name}: scaling must be finite and positive")
        targets.append((name, m, a, b, scaling))
    return targets


def gradient_alignment_diagnostics(model, batches, target_modules=None, *,
                                   adapter_name="default", group_size=1,
                                   loss_fn=None, max_batches=2):
    """Compare full-weight loss gradients with induced LoRA SGD directions.

    ``batches`` must be deterministic/reiterable: it is replayed for every target
    group. The caller must supply the SAME batches when comparing initializers.
    Default loss is ``model(**batch).loss``; override via ``loss_fn(model,batch)``.
    ``modules[name].cosine_similarity`` is cos(sum_batch G, direction(sum_batch G)).
    Global ``summary`` is the distribution of these LAYER-LEVEL cosines, not a
    flattening of layer/batch observations. The summed objective gives each
    supplied batch loss equal weight (no extra token or batch normalization).
    ``observations`` and ``observation_summary`` preserve per-layer/per-batch
    details. Zero-norm cosines are null and excluded from mean/median/p10/p90.

    All model parameters are temporarily frozen and every module is in eval mode
    (dropout disabled). Target input/output hooks collect G = g.T@x. Then
    grad_A=s*B.T@G and grad_B=s*G@A.T, with direction s*(grad_B@A+B@grad_A).
    No parameter .grad is allocated, cleared, or overwritten; existing .grad
    objects, requires_grad/training flags, and hooks are preserved on failure.
    Dense gradient storage is bounded by 2*group_size weights plus one direction;
    activations are retained only for the current batch's backward pass.
    No model weights or optimizer state are changed. Not compatible with
    torch.inference_mode(), activation checkpointing, autocast or adapter variants.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("Diagnostics require autograd, not inference_mode")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if max_batches is not None and (isinstance(max_batches, bool)
            or not isinstance(max_batches, int) or max_batches < 1):
        raise ValueError("max_batches must be None or a positive integer")
    if iter(batches) is batches:
        raise ValueError("batches must be reiterable, not a one-shot iterator")
    targets = _targets(model, target_modules, adapter_name)
    training = {m: m.training for m in model.modules()}
    requires = {p: p.requires_grad for p in model.parameters()}
    reports = {name: {"scaling": s, "observations": []} for name, _, _, _, s in targets}
    expected_batches = None
    try:
        model.eval()
        for p in requires:
            p.requires_grad_(False)
        for start in range(0, len(targets), group_size):
            group = targets[start:start + group_size]
            handles, tensor_handles, stats, totals = [], [], {}, {}
            try:
                for name, m, a, b, _ in group:
                    stats[name] = None
                    totals[name] = torch.zeros_like(m.base_layer.weight)

                    def prehook(module, args, kwargs):
                        if args:
                            x = args[0]
                            if not x.requires_grad:
                                return (x.detach().requires_grad_(True), *args[1:]), kwargs
                        else:
                            key = "x" if "x" in kwargs else "input"
                            x = kwargs[key]
                            if not x.requires_grad:
                                return args, {**kwargs, key: x.detach().requires_grad_(True)}

                    def hook(module, args, kwargs, output, name=name):
                        x = args[0] if args else kwargs.get("x", kwargs.get("input"))
                        if not isinstance(output, torch.Tensor) or not output.requires_grad:
                            raise ValueError(f"{name}: target output must be differentiable Tensor")
                        x = x.detach()
                        tensor_handles.append(output.register_hook(
                            lambda g, x=x, name=name: stats[name].update(x, g)))

                    handles.append(m.register_forward_pre_hook(prehook, with_kwargs=True))
                    handles.append(m.register_forward_hook(hook, with_kwargs=True))
                count = 0
                with torch.enable_grad():
                    for index, batch in enumerate(islice(batches, max_batches)):
                        for name, m, _, _, _ in group:
                            w = m.base_layer.weight
                            stats[name] = StreamingWeightGradient(*w.shape, dtype=w.dtype, device=w.device)
                        loss = loss_fn(model, batch) if loss_fn else model(**batch).loss
                        if (not isinstance(loss, torch.Tensor) or loss.ndim
                                or not torch.isfinite(loss) or not loss.requires_grad):
                            raise ValueError("Diagnostic loss must be a finite differentiable scalar")
                        loss.backward()
                        for name, _, a, b, scaling in group:
                            stream = stats.pop(name)
                            if not stream.calls:
                                raise ValueError(f"{name}: missing output-gradient observations")
                            g = stream.matrix
                            with torch.no_grad():
                                totals[name].add_(g)
                                ga, gb = scaling * (b.T @ g), scaling * (g @ a.T)
                                direction = effective_weight_direction(a, b, ga, gb, scaling)
                            record = _alignment(g, direction)
                            record.update(batch_index=index, rows=stream.rows, calls=stream.calls,
                                          loss=float(loss.detach()))
                            reports[name]["observations"].append(record)
                            del stream, g, ga, gb, direction
                        for h in tensor_handles:
                            h.remove()
                        tensor_handles.clear()
                        del loss
                        count += 1
                if not count:
                    raise ValueError("Empty diagnostic batches")
                if expected_batches is not None and count != expected_batches:
                    raise ValueError("batches must replay the same number of batches for every group")
                expected_batches = count
                for name, _, a, b, scaling in group:
                    g = totals.pop(name)
                    with torch.no_grad():
                        ga, gb = scaling * (b.T @ g), scaling * (g @ a.T)
                        direction = effective_weight_direction(a, b, ga, gb, scaling)
                    layer_alignment = _alignment(g, direction)
                    reports[name]["aggregate"] = layer_alignment
                    reports[name]["cosine_similarity"] = layer_alignment["cosine_positive_gradient"]
                    del g, ga, gb, direction
            finally:
                for h in handles + tensor_handles:
                    h.remove()
                stats.clear()
                totals.clear()
    finally:
        for p, flag in requires.items():
            p.requires_grad_(flag)
        for m, flag in training.items():
            m.training = flag
    all_observations, layer_alignments = [], []
    for report in reports.values():
        report["observation_summary"] = _summary(report["observations"])
        report["summary"] = _summary([report["aggregate"]])
        all_observations.extend(report["observations"])
        layer_alignments.append(report["aggregate"])
    summary = _summary(layer_alignments)
    summary.update(unit="layer", layers=len(layer_alignments))
    return {"direction": "positive Euclidean/SGD gradient: s*(grad_B@A+B@grad_A)",
            "negative_update": "negative direction for unit SGD learning rate; not Adam",
            "full_gradient": "sum_batch sum(g.T@x), exact supplied batch losses; no extra normalization",
            "aggregation": "layer-level cos(sum_batch G, direction(sum_batch G)); equal weight per supplied batch loss",
            "mode": "global eval (dropout disabled)", "group_size": group_size,
            "batches": expected_batches, "modules": reports,
            "summary": summary, "observation_summary": _summary(all_observations)}


def compare_lora_gradient_alignment(vanilla_model, tara_model, batches,
                                    target_modules=None, **kwargs):
    """Convenience for small models; large-model callers can diagnose sequentially.

    Neither model is initialized or modified. Deterministic/reiterable data and
    loss_fn are required for an apples-to-apples same-batch comparison.
    """
    return {"vanilla": gradient_alignment_diagnostics(
                vanilla_model, batches, target_modules, **kwargs),
            "tara": gradient_alignment_diagnostics(
                tara_model, batches, target_modules, **kwargs)}
