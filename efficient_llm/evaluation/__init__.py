"""Task-specific answer checking, task adapters and result reporting (stdlib only).

This package imports nothing heavy at import time: no torch, no numpy, no sympy,
no ``datasets``. Optional dependencies are detected per call, and the fidelity of
every answer check is recorded in the result, so a degraded check is visible
rather than silent.

Public modules
--------------
``legacy_api``  the previously verified, backend-neutral GSM8K evaluation API
                (``evaluate_gsm8k``, ``benchmark``, ``validate_rows``), re-exported
                below so ``efficient_llm.evaluation.<name>`` keeps working.
``legacy_gsm8k`` the verified GSM8K numeric extraction protocol (reused, not rewritten).
``answers``     per-task answer comparison (numeric / symbolic expression / MC).
``protocol``    the shared sample, prompt and generation protocol of one run.
``tasks.*``     one TaskAdapter per benchmark (gsm8k, math, svamp, arc_challenge).
``report``      assembles a run record with FOUR separate accuracies.

The re-export creates no second module object: ``legacy_api`` is imported once and
its functions are bound here, so ``efficient_llm.evaluation.evaluate_gsm8k`` *is*
``efficient_llm.evaluation.legacy_api.evaluate_gsm8k``. Tests that need a fake clock
should patch the injectable seam ``legacy_api._timer`` (never the stdlib ``time``
module object), which is scoped to this package and restored on exit.
"""

from .legacy_api import (
    METHODOLOGY,
    PROMPT_SUFFIX,
    SCHEMA_VERSION,
    benchmark,
    evaluate_gsm8k,
    validate_rows,
)

__all__ = [
    "METHODOLOGY",
    "PROMPT_SUFFIX",
    "SCHEMA_VERSION",
    "benchmark",
    "evaluate_gsm8k",
    "validate_rows",
]
