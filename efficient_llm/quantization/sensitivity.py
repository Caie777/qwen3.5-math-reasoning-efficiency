"""Layer-wise quantization-sensitivity interface; the measurement math is NOT IMPLEMENTED.

What this module does (framework round only):

* Defines the data shapes a real sensitivity study must produce
  (:class:`LayerSensitivity`, :class:`SensitivityReport`) with every
  *measured* field defaulting to ``None``.  A report with no measurements is
  therefore visibly empty, never accidentally zero.
* IMPLEMENTED, offline: :func:`estimate_noise_to_signal` — a pure-stdlib,
  allocation-lazy error-energy estimate for a single weight tensor following the
  classical ``||W - Q(W)||_F^2 / ||W||_F^2`` HQQ/ZeroQuant-style heuristic, over
  optionally provided scale/zero-point.  It is a *weight-space proxy*, NOT an
  accuracy measurement and NOT layer-wise analysis; it is offered because it is
  correct, cheap and testable, and it needs numpy only if the caller passes a
  numpy array (it is never imported at module load).
* NOT IMPLEMENTED: per-layer error propagation through the network, held-out
  perplexity deltas, activation-aware (AWQ-style) statistics, mixed-precision
  assignment search.  :func:`run_layer_sensitivity` and
  :func:`plan_mixed_precision` raise :class:`NotImplementedError` and report
  ``status="planned"``.

Guarantee: nothing here produces a quality/accuracy number.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

NOT_IMPLEMENTED_REASON = (
    "Layer-wise sensitivity measurement is not implemented in this round: no forward "
    "passes, no held-out loss deltas and no mixed-precision search are performed."
)

#: Field notes shared by every report so a reader cannot confuse proxy with quality.
PROXY_NOTE = (
    "Weight-space Frobenius error ratio only: not measured accuracy, not an "
    "activation or output statistic, no error propagation through layers, and must "
    "never be reported as a quality loss."
)


class SensitivityError(ValueError):
    """The requested sensitivity computation is malformed."""


@dataclass(frozen=True)
class LayerSensitivity:
    """One layer's sensitivity. Measured fields are ``None`` until a real run fills them."""

    layer: str
    weight_rel_error_proxy: Optional[float] = None
    output_rel_error_measured: Optional[float] = None
    perplexity_delta_measured: Optional[float] = None
    heldout_accuracy_delta_measured: Optional[float] = None
    status: str = "planned"

    def as_dict(self) -> dict:
        return {
            "layer": self.layer,
            "weight_rel_error_proxy": self.weight_rel_error_proxy,
            "output_rel_error_measured": self.output_rel_error_measured,
            "perplexity_delta_measured": self.perplexity_delta_measured,
            "heldout_accuracy_delta_measured": self.heldout_accuracy_delta_measured,
            "status": self.status,
        }


@dataclass(frozen=True)
class SensitivityReport:
    """Container for sensitivity results; empty by default and honest about it."""

    model: Optional[str]
    method_registry_key: Optional[str]
    calibrations: tuple = ()
    ranking: tuple = ()
    ranking_metric: Optional[str] = None
    status: str = "planned"
    not_implemented: str = NOT_IMPLEMENTED_REASON
    proxy_note: str = PROXY_NOTE

    @property
    def has_measured_runs(self) -> bool:
        return any(isinstance(item, LayerSensitivity) for item in self.calibrations)

    def as_dict(self) -> dict:
        return {
            "schema_version": 1,
            "kind": "sensitivity_report",
            "status": self.status,
            "model": self.model,
            "method_registry_key": self.method_registry_key,
            "calibrations": [
                item.as_dict() if isinstance(item, LayerSensitivity) else item
                for item in self.calibrations
            ],
            "ranking": list(self.ranking),
            "ranking_metric": self.ranking_metric,
            "has_measured_runs": self.has_measured_runs,
            "accuracy": None,
            "not_implemented": self.not_implemented,
            "proxy_note": self.proxy_note,
        }


def _as_lists(weights, scales=None, zero_points=None):
    """Return (weights, scales, zero_points) as flat float lists without numpy.

    Accepts nested sequences, or objects exposing ``.tolist()``.  numpy is
    never imported: this stays importable under a torch-less system Python.
    """
    def flatten(value, out, depth=0):
        if depth > 16:
            raise SensitivityError("weights nested too deeply; pass a flat sequence or numpy array")
        if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            for item in value:
                flatten(item, out, depth + 1)
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SensitivityError(f"non-numeric weight element: {value!r}")
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise SensitivityError("weights must be finite")
        out.append(number)

    w, s, z = [], [], []
    flatten(weights, w)
    if not w:
        raise SensitivityError("weights must be nonempty")
    if scales is not None:
        flatten(scales, s)
    if zero_points is not None:
        flatten(zero_points, z)
    return w, s, z


def estimate_noise_to_signal(weights, *, bits: int, group_size: int,
                             scales=None, zero_points=None) -> dict:
    """IMPLEMENTED proxy: simulated uniform-quantization error energy on one tensor.

    Computes the Frobenius ratio ``sum((W - Q(W))^2) / sum(W^2)`` where ``Q`` is
    symmetric uniform rounding with the *provided* scales (or, when scales are
    omitted, an idealized full-range symmetric ``2**bits`` grid over
    ``max|W|``).  Every component is an explicit fact, and the returned dict
    labels itself as a proxy.

    This is a mathematical property of one weight tensor.  It is **not** a
    quality metric; no model is loaded and nothing is inferred about accuracy.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 16:
        raise SensitivityError("bits must be an integer in 2..16")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise SensitivityError("group_size must be a positive integer")
    w, s, z = _as_lists(weights, scales, zero_points)
    if s and z and len(s) != len(z):
        raise SensitivityError("scales and zero_points must have equal length")
    # Grouping: round each group with its own scale, so a group boundary cannot
    # borrow precision from its neighbour.
    flat_scale = float(0.0)
    if s:
        if len(w) % len(s) != 0:
            raise SensitivityError(f"{len(w)} weights cannot be split into {len(s)} equal groups")
        per = len(w) // len(s)
        if per != group_size:
            raise SensitivityError(f"group_size {group_size} inconsistent with {len(w)} weights / {len(s)} scales")
    else:
        peak = max(abs(x) for x in w)
        qmax = (1 << (bits - 1)) - 1
        flat_scale = peak / qmax if qmax > 0 and peak > 0 else 0.0
    total = 0.0
    squared_error = 0.0
    groups = len(s) if s else 1
    for g in range(groups):
        chunk = w[g * group_size:(g + 1) * group_size] if s else w
        scale = abs(float(s[g])) if s else flat_scale
        if scale != scale or scale in (float("inf"), float("-inf")):
            raise SensitivityError("scales must be finite")
        qmax = (1 << (bits - 1)) - 1
        qmin = -qmax
        for x in chunk:
            total += x * x
            if scale == 0.0:
                dequantized = 0.0
            else:
                code = int(round(x / scale))
                code = qmax if code > qmax else (qmin if code < qmin else code)
                dequantized = code * scale
            diff = x - dequantized
            squared_error += diff * diff
    ratio = squared_error / total if total > 0 else None
    return {
        "kind": "weight_space_proxy",
        "bits": bits,
        "group_size": group_size,
        "elements": len(w),
        "weight_energy": total,
        "quantization_error_energy": squared_error,
        "noise_to_signal_ratio": ratio,
        "scales_provided": bool(s),
        "zero_points_provided": bool(z),
        "zero_points_used": "ignored: this estimate is symmetric-only; asymmetric offsets are NOT IMPLEMENTED",
        "is_quality_metric": False,
        "note": PROXY_NOTE,
    }


def run_layer_sensitivity(*args, **kwargs) -> SensitivityReport:
    """NOT IMPLEMENTED: measured per-layer sensitivity over a real model."""
    raise NotImplementedError(NOT_IMPLEMENTED_REASON)


def plan_mixed_precision(*args, **kwargs) -> Any:
    """NOT IMPLEMENTED: assign per-layer bit-widths from a sensitivity ranking."""
    raise NotImplementedError(NOT_IMPLEMENTED_REASON)


def empty_report(model: Optional[str] = None, method_registry_key: Optional[str] = None,
                 layers: Sequence[str] = ()) -> SensitivityReport:
    """A report skeleton with all measured fields ``None`` and ``status="planned"``."""
    return SensitivityReport(
        model=model, method_registry_key=method_registry_key,
        calibrations=tuple(LayerSensitivity(layer=str(name)) for name in layers),
        ranking=(), ranking_metric=None,
    )


__all__ = [
    "LayerSensitivity", "NOT_IMPLEMENTED_REASON", "PROXY_NOTE", "SensitivityError",
    "SensitivityReport", "empty_report", "estimate_noise_to_signal",
    "plan_mixed_precision", "run_layer_sensitivity",
]
