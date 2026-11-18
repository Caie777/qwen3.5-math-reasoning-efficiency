"""Quantization framework for the Qwen3.5 resource-constrained routes.

**Status: framework only.** This package implements what can be done honestly
offline and leaves the rest explicitly unimplemented:

=================  =========================================================
module             what is real
=================  =========================================================
``gguf``           real GGUF header/metadata parser (struct only, bounds checked)
``calibration``    real deterministic calibration-sample selector + provenance
``sensitivity``    real single-tensor noise-to-signal *proxy*; no model analysis
``registry``       real method table; every entry ``status="planned"``
=================  =========================================================

NOT IMPLEMENTED anywhere in this package: weight/activation quantization,
scale or zero-point computation, GPTQ/AWQ/RTN math, layer-wise sensitivity,
mixed-precision search, GGUF conversion, GGUF *writing*, model loading,
downloads, inference. No function here returns an accuracy figure.

Import contract: stdlib only, no numpy/torch at import time, no network, no file
I/O — importing this package must be safe under a bare ``/usr/bin/python3``.
"""
from __future__ import annotations

__all__ = [
    "calibration", "gguf", "registry", "sensitivity",
    # convenience re-exports
    "GGUFError", "GGUFInfo", "CalibrationPlan", "MethodSpec", "REGISTRY",
    "UnsupportedModelError", "inspect_gguf", "status_summary",
]

__version__ = "0.1.0"

from . import calibration, gguf, registry, sensitivity  # noqa: E402  (explicit, no discovery)
from .calibration import CalibrationPlan  # noqa: E402
from .gguf import GGUFError, GGUFInfo, inspect_gguf  # noqa: E402
from .registry import (  # noqa: E402
    REGISTRY, MethodSpec, UnsupportedModelError, status_summary,
)
