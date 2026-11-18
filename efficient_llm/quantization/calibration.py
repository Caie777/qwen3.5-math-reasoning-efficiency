"""Calibration pool wiring for PTQ; the PTQ math itself is NOT IMPLEMENTED.

Single source of truth: the calibration pool comes from
:mod:`efficient_llm.data` (``build_calibration_pool`` / ``CalibrationPool``).
This module keeps **no** selection algorithm of its own — an earlier draft had a
local RNG-based selector over a ``SamplePool`` Protocol; it is deleted so there
is exactly one implementation, and ``tests/quantization`` asserts that no
fallback selector survives here.

What is real in this module:

* :func:`pool_status` — surfaces ``efficient_llm.data.calibration_status()``
  verbatim. With no upstream data offline this reports ``status="not_generated"``.
* :func:`plan_calibration` — records a *plan* against a real
  :class:`~efficient_llm.data.CalibrationPool` (or explicitly against no pool),
  embedding ``pool.provenance()`` verbatim so a 4B quantization run record
  carries its calibration lineage.
* :func:`carve_calibration_pool` — a thin, keyword-only delegation to
  ``efficient_llm.data.build_calibration_pool`` (no logic added).

NOT IMPLEMENTED (raise :class:`NotImplementedError`): weight/activation
quantization, scale/zero-point computation, clipping search, error
compensation. :func:`quantize` and :meth:`CalibrationPlan.execute` raise.

Guarantee: nothing here can produce an accuracy number, and a plan can never
claim a pool exists when ``calibration_status`` says ``not_generated``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable, Mapping, Optional, Sequence

from efficient_llm.data import (
    CALIBRATION_VERSION,
    CalibrationPool,
    build_calibration_pool,
    calibration_status,
)

NOT_IMPLEMENTED_REASON = (
    "PTQ calibration is not implemented in this round: no weights are quantized, "
    "no scales are computed and no accuracy is produced."
)

#: Recorded in every plan so two plans are only compared when the selection
#: algorithm AND the pool provenance digest match. This names the upstream
#: implementation; it is not a second algorithm.
SELECTION_ALGORITHM = CALIBRATION_VERSION


class CalibrationError(ValueError):
    """The plan request is malformed (not a pool/protocol violation)."""


def pool_status(pool: Optional[CalibrationPool] = None) -> dict:
    """Verbatim ``efficient_llm.data.calibration_status`` — no reinterpretation.

    Passing ``None`` is the honest default: no pool has been carved, so the
    status is ``not_generated``. This function never upgrades that status.
    """
    if pool is not None and not isinstance(pool, CalibrationPool):
        raise CalibrationError(
            f"expected an efficient_llm.data.CalibrationPool, got {type(pool).__name__}"
        )
    return dict(calibration_status(pool))


def carve_calibration_pool(*, dataset: str, train_rows: Sequence[Mapping],
                          size: int = 128, seed: int, stratify_by: Iterable[str] = (),
                          source_identity: Optional[Mapping] = None,
                          exclude_ids: Iterable[str] = (),
                          pool_version: str = CALIBRATION_VERSION) -> CalibrationPool:
    """Keyword-only delegation to the upstream selector; adds no logic.

    The upstream function enforces the real invariants: carved only from
    ``train_rows``, deterministic via ``sha256(dataset, pool_version, seed)``,
    pairwise-disjoint when ``exclude_ids`` is given, and ``ProtocolError`` when
    ``size`` exceeds the available rows.
    """
    return build_calibration_pool(
        dataset=dataset, train_rows=train_rows, size=size, seed=seed,
        stratify_by=stratify_by, source_identity=source_identity,
        exclude_ids=exclude_ids, pool_version=pool_version,
    )


@dataclass(frozen=True)
class CalibrationPlan:
    """An auditable *plan* to calibrate. Not a result, and not proof a pool exists."""

    status: str
    pool_version: str
    pool_provenance: Optional[dict] = None
    pool_digest: Optional[str] = None
    notes: str = ""
    not_implemented: str = NOT_IMPLEMENTED_REASON

    def __post_init__(self):
        if self.status not in ("planned", "not_generated"):
            raise CalibrationError(f"plan status must be planned/not_generated, not {self.status!r}")
        # A plan cannot claim a pool while reporting not_generated.
        if self.status == "not_generated" and self.pool_provenance is not None:
            raise CalibrationError("status not_generated cannot carry pool provenance")
        if self.status == "planned" and self.pool_provenance is None:
            raise CalibrationError("status planned requires real pool provenance")

    @property
    def pool_exists(self) -> bool:
        return self.pool_provenance is not None

    @property
    def sample_ids(self) -> tuple:
        """Ids from the upstream provenance, or empty when no pool exists."""
        if not self.pool_provenance:
            return ()
        return tuple(self.pool_provenance.get("sample_ids", ()))

    def as_dict(self) -> dict:
        return {
            "schema_version": 1,
            "kind": "calibration_plan",
            "status": self.status,
            "pool_exists": self.pool_exists,
            "selection": {
                "algorithm": SELECTION_ALGORITHM,
                "note": "Selection is performed by efficient_llm.data.build_calibration_pool; "
                        "this module adds no selection logic.",
            },
            # Verbatim upstream provenance: the lineage a quantization record needs.
            "pool_provenance": self.pool_provenance,
            "pool_digest": self.pool_digest,
            "notes": self.notes,
            "not_implemented": self.not_implemented,
            # Explicit nulls: what a real calibration would fill.
            "metrics": None,
            "accuracy": None,
        }

    def execute(self, *args, **kwargs):
        """NOT IMPLEMENTED: running calibration on this pool."""
        raise NotImplementedError(NOT_IMPLEMENTED_REASON)


def plan_calibration(pool: Optional[CalibrationPool] = None) -> CalibrationPlan:
    """Build (but never run) a calibration plan for ``pool``.

    With ``pool=None`` the plan is ``not_generated`` and carries no provenance —
    the honest state while the real training data is absent offline.
    """
    status = pool_status(pool)
    if status.get("status") != "generated":
        return CalibrationPlan(
            status="not_generated", pool_version=str(status.get("pool_version", CALIBRATION_VERSION)),
            pool_provenance=None, pool_digest=None,
            notes=str(status.get("reason", "no calibration pool has been carved")),
        )
    provenance = pool.provenance()
    return CalibrationPlan(
        status="planned", pool_version=pool.pool_version,
        pool_provenance=provenance, pool_digest=pool.digest(),
        notes="Pool exists and is fully described; calibration itself is not implemented.",
    )


def pool_sha256(sample_ids: Sequence[str]) -> str:
    """Length-prefixed digest over sorted ids; identifies a pool's id set only.

    Prefer ``CalibrationPool.digest()`` (upstream) for provenance: it also binds
    dataset, pool_version and seed. This helper exists for external id lists.
    """
    ids = sorted({str(sample_id) for sample_id in sample_ids})
    hasher = hashlib.sha256()
    hasher.update(b"ids-v1")
    hasher.update(str(len(ids)).encode("ascii"))
    for sample_id in ids:
        raw = sample_id.encode("utf-8")
        hasher.update(len(raw).to_bytes(8, "big"))
        hasher.update(raw)
    return hasher.hexdigest()


def quantize(model: Any, plan: CalibrationPlan, spec: Any = None) -> Any:
    """NOT IMPLEMENTED — the PTQ entry point a future round must fill.

    Signature is frozen now so callers, configs and run records can be written
    against it. It raises rather than returning ``None`` so no caller can
    mistake it for a quantized model.
    """
    raise NotImplementedError(NOT_IMPLEMENTED_REASON)


__all__ = [
    "CALIBRATION_VERSION", "CalibrationError", "CalibrationPlan", "CalibrationPool",
    "NOT_IMPLEMENTED_REASON", "SELECTION_ALGORITHM", "carve_calibration_pool",
    "plan_calibration", "pool_sha256", "pool_status", "quantize",
]
