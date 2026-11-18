"""Explicit, plugin-free quantization-method registry. Every entry starts ``planned``.

Design rules (deliberate, not provisional):

* No entry-point/path/module discovery. The table below is the whole registry;
  adding a method is an explicit code review, not a side effect of installing a
  package. There is no ``register()`` at import time and no mutable global.
* ``status`` is exactly ``{"planned", "implemented"}``. Every entry starts at
  ``"planned"`` and *this round contains no implemented method* — the PTQ math
  does not exist yet (see :mod:`efficient_llm.quantization.calibration` and
  :mod:`efficient_llm.quantization.sensitivity`), so claiming ``implemented``
  would be a false statement about the repository.
* Nothing here measures quality. A :class:`MethodSpec` carries the *intent*
  (bits, group size, calibration need); it carries no accuracy field at all, so
  no caller can read a fabricated score out of the registry.
* The 9B guard is structural: :func:`resolve` refuses a disabled model route
  before touching the filesystem, a socket, or any other I/O.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

METHOD_STATUSES = ("planned", "implemented")
#: Evidence class expected from a method once implemented. Declared up front so
#: an "implemented" claim can be checked against it later.
EVIDENCE_COMMITMENTS = True

NOT_IMPLEMENTED_REASON = (
    "No quantization method in this registry is implemented in this round. The PTQ "
    "math, calibration execution and builds are FUTURE work; see docs/QUANTIZATION_ROADMAP.md."
)

#: Models whose quantization route is explicitly disabled. Kept as data (not a
#: config read) so the guard also holds when configs are unavailable or altered.
DISABLED_MODEL_IDS = frozenset({"qwen35-9b"})


class UnsupportedModelError(ValueError):
    """The requested model route is disabled or unknown; nothing was executed."""


class RegistryError(ValueError):
    """The registry table itself is malformed (a programming error, not user input)."""


@dataclass(frozen=True)
class MethodSpec:
    """One quantization method's paper configuration. No metric fields, by design."""

    method: str
    bits: Optional[int]
    group_size: Optional[int]
    calib_pool: Optional[str]
    status: str
    kind: str  # "post-training" | "pre-quantized artifact" | "mixed-precision"
    requires_calibration_data: bool
    requires_model_weights: bool
    requires_gguf_toolchain: bool
    notes: str = ""
    #: Structural guard value; see ``METHOD_STATUSES``.
    implemented_in_this_round: bool = False

    def __post_init__(self):
        if self.status not in METHOD_STATUSES:
            raise RegistryError(f"{self.method}: status must be one of {METHOD_STATUSES}")
        if self.status == "implemented" and not self.implemented_in_this_round:
            raise RegistryError(
                f"{self.method}: status='implemented' requires implemented_in_this_round=True"
            )
        if self.bits is not None and (isinstance(self.bits, bool) or not 2 <= self.bits <= 16):
            raise RegistryError(f"{self.method}: bits must be 2..16 or None")
        if self.group_size is not None and (isinstance(self.group_size, bool)
                                            or not isinstance(self.group_size, int)
                                            or self.group_size < 1):
            raise RegistryError(f"{self.method}: group_size must be a positive int or None")
        if self.requires_calibration_data and not self.calib_pool:
            raise RegistryError(f"{self.method}: calibrated method must name a calib_pool")

    def as_dict(self) -> dict:
        return {
            "method": self.method, "bits": self.bits, "group_size": self.group_size,
            "calib_pool": self.calib_pool, "status": self.status, "kind": self.kind,
            "requires_calibration_data": self.requires_calibration_data,
            "requires_model_weights": self.requires_model_weights,
            "requires_gguf_toolchain": self.requires_gguf_toolchain,
            "implemented_in_this_round": self.implemented_in_this_round,
            "notes": self.notes,
        }


def _spec(method, bits, group_size, calib_pool, kind, *, calib, weights, gguf, notes) -> MethodSpec:
    return MethodSpec(
        method=method, bits=bits, group_size=group_size, calib_pool=calib_pool,
        status="planned", kind=kind, requires_calibration_data=calib,
        requires_model_weights=weights, requires_gguf_toolchain=gguf, notes=notes,
    )


#: THE registry. Ordered dict (tuple order = documentation order).
REGISTRY: Mapping[str, MethodSpec] = {
    # Pre-quantized artifacts: no PTQ in this repo, the operator supplies the file.
    "gguf-q4_k_m": _spec(
        "gguf-q4_k_m", 4, 256, None, "pre-quantized artifact", calib=False, weights=False,
        gguf=False, notes="llama.cpp k-quant; producer must be recorded; file_type label is a declaration",
    ),
    "gguf-q5_k_m": _spec(
        "gguf-q5_k_m", 5, 256, None, "pre-quantized artifact", calib=False, weights=False,
        gguf=False, notes="narrower memory saving than Q4_K_M; comparison arm only",
    ),
    "gguf-q8_0": _spec(
        "gguf-q8_0", 8, 32, None, "pre-quantized artifact", calib=False, weights=False, gguf=False,
        notes="round-to-nearest; used as the near-lossless reference arm",
    ),
    "gguf-q3_k_m": _spec(
        "gguf-q3_k_m", 3, 256, None, "pre-quantized artifact", calib=False, weights=False,
        gguf=False, notes="below the Q4 design point; stress arm, risk of large quality loss",
    ),
    "gguf-f16": _spec(
        "gguf-f16", 16, None, None, "pre-quantized artifact", calib=False, weights=False,
        gguf=False, notes="unquantized reference; ~2x the bytes of Q8, likely exceeds the RAM cap",
    ),
    # Calibrated PTQ: the math does not exist yet.
    "ptq-gptq": _spec(
        "ptq-gptq", None, 128, "calibration_v1", "post-training", calib=True, weights=True,
        gguf=True, notes="needs Layer-wise reconstruction; REQUIRES GPU-class memory in practice",
    ),
    "ptq-awq": _spec(
        "ptq-awq", 4, 128, "calibration_v1", "post-training", calib=True, weights=True,
        gguf=True, notes="activation-aware scales; needs both weights and calibration activations",
    ),
    "ptq-rtn": _spec(
        "ptq-rtn", 4, 128, "calibration_v1", "post-training", calib=True, weights=True,
        gguf=False, notes="round-to-nearest baseline; the only PTQ variant plausibly CPU-only",
    ),
    # Mixed precision: depends on a sensitivity ranking that does not exist yet.
    "mixed-precision-plan": _spec(
        "mixed-precision-plan", None, None, "calibration_v1", "mixed-precision", calib=True,
        weights=True, gguf=True, notes="assigns per-layer bit-widths; blocked on sensitivity.py",
    ),
}


def all_methods() -> Tuple[str, ...]:
    return tuple(REGISTRY)


def get(method: str) -> MethodSpec:
    """Look up one method by name. Unknown names raise; no fuzzy matching."""
    if not isinstance(method, str) or method not in REGISTRY:
        raise RegistryError(
            f"unknown quantization method {method!r}; registered: {', '.join(REGISTRY)}"
        )
    return REGISTRY[method]


def resolve(model_id: Any, method: str) -> MethodSpec:
    """Resolve ``model_id`` + ``method`` to a spec, refusing disabled routes first.

    Disabled-model refusal happens before any filesystem/network/config read, so
    a disabled route can never trigger model or data access. An unknown method
    is also refused rather than defaulting to anything.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise UnsupportedModelError("model_id must be a nonempty string")
    if model_id in DISABLED_MODEL_IDS:
        raise UnsupportedModelError(
            f"model route {model_id!r} is disabled (enabled=false in configs/models.json): "
            "no quantization, inspection, download or inference is permitted for it. "
            "No file or network access was attempted."
        )
    return get(method)


def describe(model_id: Optional[str] = None) -> dict:
    """Machine-readable registry dump for docs/roadmap; contains no metrics."""
    if model_id is not None and model_id in DISABLED_MODEL_IDS:
        return {
            "schema_version": 1,
            "model_id": model_id,
            "enabled": False,
            "methods": {},
            "reason": f"{model_id} is disabled; its quantization route is not available",
            "not_implemented": NOT_IMPLEMENTED_REASON,
        }
    return {
        "schema_version": 1,
        "model_id": model_id,
        "enabled": True,
        "methods": {name: spec.as_dict() for name, spec in REGISTRY.items()},
        "status_summary": status_summary(),
        "accuracy_fields": None,
        "not_implemented": NOT_IMPLEMENTED_REASON,
    }


def status_summary() -> dict:
    counts = {status: 0 for status in METHOD_STATUSES}
    for spec in REGISTRY.values():
        counts[spec.status] += 1
    return counts


def implemented_methods() -> Tuple[str, ...]:
    """Names claiming ``implemented``. Empty until real code lands."""
    return tuple(name for name, spec in REGISTRY.items() if spec.status == "implemented")


__all__ = [
    "DISABLED_MODEL_IDS", "EVIDENCE_COMMITMENTS", "METHOD_STATUSES",
    "NOT_IMPLEMENTED_REASON", "MethodSpec", "REGISTRY", "RegistryError",
    "UnsupportedModelError", "all_methods", "describe", "get", "implemented_methods",
    "resolve", "status_summary",
]
