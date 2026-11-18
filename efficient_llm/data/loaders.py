"""Study-local fixtures + upstream loaders + calibration pools (all stdlib at import).

Two clearly separated data paths:

1. **Study fixtures** (``data/fixtures/<task>/*.json``) - small, synthetic, checked-in
   rows used to prove that a task adapter, a prompt and an answer checker work
   end-to-end offline. They are NEVER a benchmark measurement and every record
   built from them says ``source_kind="fixture"``.

2. **Upstream datasets** - only loaded through :func:`load_upstream_rows`, which
   (a) refuses unless the caller explicitly passes ``allow_network=True``,
   (b) forces the HuggingFace offline flags *by default* and only relaxes them for
   that explicit opt-in, and (c) imports ``datasets`` lazily so the package and
   its tests work under a bare interpreter with no ML dependencies.

Calibration pools are carved ONLY from training pools, carry their own version
string, and are never mixed with dev/test rows.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Optional, Sequence

from efficient_llm.core.benchmark import (
    CALIBRATION_POOL,
    ROOT,
    ProtocolError,
    canonical_json,
    permutation,
    sha256_json,
    selection_seed,
)
from efficient_llm.data.manifest import SampleRef

FIXTURE_DIR = ROOT / "data" / "fixtures"
LOCAL_DIR = ROOT / "data" / "local"
CALIBRATION_VERSION = "calibration-pool-v1"
FIXTURE_SCHEMA_VERSION = 1
FIXTURE_TASKS = ("gsm8k", "math", "svamp", "arc_challenge")

FIXTURE_NOTE = (
    "SYNTHETIC study fixture: hand-written rows for offline wire testing. "
    "Not a sample of any official benchmark and never a benchmark accuracy."
)


class DataUnavailable(RuntimeError):
    """The real data is not present offline; this is a status, not a crash."""


# --------------------------------------------------------------------------- #
# Offline enforcement
# --------------------------------------------------------------------------- #
def offline_environment(base: Optional[Mapping[str, str]] = None) -> dict:
    """Environment that forbids HuggingFace network access, explicit keys only."""
    env = dict(os.environ if base is None else base)
    env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def datasets_available() -> bool:
    try:
        importlib.import_module("datasets")
    except Exception:
        return False
    return True


def datasets_version() -> Optional[str]:
    try:
        module = importlib.import_module("datasets")
    except Exception:
        return None
    return getattr(module, "__version__", None)


def local_data_available(path=None) -> bool:
    """True when a caller-supplied local data directory actually exists."""
    target = Path(path or LOCAL_DIR)
    return target.is_dir() and any(target.iterdir())


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FixtureSet:
    task: str
    rows: tuple
    path: Path
    sha256: str

    def as_dict(self) -> dict:
        return {"task": self.task, "count": len(self.rows), "path": str(self.path),
                "sha256": self.sha256, "source_kind": "fixture", "note": FIXTURE_NOTE}


def fixture_path(task: str, directory=None) -> Path:
    if task not in FIXTURE_TASKS:
        raise ValueError(f"unknown fixture task {task!r}; expected one of {FIXTURE_TASKS}")
    return Path(directory or FIXTURE_DIR) / task / "smoke.json"


def load_fixture(task: str, directory=None) -> FixtureSet:
    """Load and validate a study fixture bundle (offline, stdlib only)."""
    path = fixture_path(task, directory)
    if not path.is_file():
        raise DataUnavailable(f"fixture missing for {task}: {path}")
    raw = path.read_bytes()
    body = json.loads(raw.decode("utf-8"))
    if not isinstance(body, dict) or body.get("schema_version") != FIXTURE_SCHEMA_VERSION:
        raise ProtocolError(f"{path}: expected schema_version={FIXTURE_SCHEMA_VERSION}")
    if body.get("task") != task:
        raise ProtocolError(f"{path}: declares task {body.get('task')!r}, expected {task!r}")
    rows = body.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ProtocolError(f"{path}: 'samples' must be a nonempty list")
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ProtocolError(f"{path}: sample {index} must be an object")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ProtocolError(f"{path}: sample {index} needs a nonempty string sample_id")
        if sample_id in seen:
            raise ProtocolError(f"{path}: duplicate sample_id {sample_id!r}")
        seen.add(sample_id)
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError(f"{path}: sample {index} needs a nonempty question")
    import hashlib

    return FixtureSet(task=task, rows=tuple(dict(row) for row in rows), path=path,
                      sha256=hashlib.sha256(raw).hexdigest())


def fixture_refs(task: str, directory=None) -> list[SampleRef]:
    fixture = load_fixture(task, directory)
    return [SampleRef(row["sample_id"], index) for index, row in enumerate(fixture.rows)]


# --------------------------------------------------------------------------- #
# Upstream loaders (lazy, explicit opt-in, never implicit)
# --------------------------------------------------------------------------- #
def load_upstream_rows(spec, upstream_split: str, *, allow_network: bool = False,
                       offline: bool = True, destination=None) -> list[dict]:
    """Load upstream rows for a DatasetSpec, offline by default.

    Raises :class:`DataUnavailable` when the data is not present locally instead of
    downloading it. ``allow_network=True`` is the single, explicit opt-in.
    """
    if getattr(spec, "source_kind", None) == "local_json":
        return _load_local_json(spec, upstream_split)
    if not datasets_available():
        raise DataUnavailable(
            "the optional 'datasets' package is not installed in this interpreter; "
            "upstream split cannot be loaded (no download attempted)"
        )
    if offline and not allow_network:
        os.environ.update(offline_environment())
    module = importlib.import_module("datasets")
    kwargs = {"split": upstream_split, "revision": spec.revision}
    if destination is not None:
        kwargs["cache_dir"] = str(destination)
    try:
        dataset = module.load_dataset(spec.name, spec.config, **kwargs)
    except Exception as exc:
        raise DataUnavailable(
            f"could not load {spec.name}[{spec.config}] split={upstream_split!r} "
            f"revision={spec.revision!r} offline: {type(exc).__name__}: {str(exc)[:300]}"
        ) from exc
    return [dict(row) for row in dataset]


def _load_local_json(spec, upstream_split: str) -> list[dict]:
    path = Path(spec.local_path or "")
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise DataUnavailable(f"local dataset file is absent: {path}")
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if spec.local_sha256 and digest != spec.local_sha256:
        raise ProtocolError(
            f"{path}: sha256 {digest} != pinned {spec.local_sha256}; refusing to use changed local data"
        )
    rows = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        if upstream_split not in rows:
            raise ProtocolError(f"{path}: no split {upstream_split!r}")
        rows = rows[upstream_split]
    if not isinstance(rows, list) or not rows:
        raise ProtocolError(f"{path}: expected a nonempty list of rows")
    return [dict(row) for row in rows]


# --------------------------------------------------------------------------- #
# Calibration pools - STABLE PUBLIC API (imported by efficient_llm.quantization)
# --------------------------------------------------------------------------- #
SAMPLE_ID_ZERO_BASED = "zero_based_row_index"


@dataclass(frozen=True)
class CalibrationPool:
    """A deterministic calibration pool carved only from a training pool.

    Public, stable surface used by the quantization route:

    * ``CalibrationPool.sample_ids``   - ordered tuple[str], the calibration rows
    * ``CalibrationPool.ids``          - same, as a list
    * ``CalibrationPool.provenance()``  - JSON-safe dict for a result record
    * ``CalibrationPool.contains(id)`` - membership check
    """

    dataset: str
    pool_version: str
    seed: int
    size: int
    sample_ids: tuple
    row_indices: tuple
    pool_size: int
    strategy: str
    stratified_by: tuple = ()
    source_identity: Mapping[str, Any] = None

    def __post_init__(self):
        if not self.sample_ids:
            raise ProtocolError("a calibration pool must not be empty")
        if len(self.sample_ids) != len(self.row_indices):
            raise ProtocolError("calibration pool id/index length mismatch")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ProtocolError("calibration pool contains duplicate sample ids")
        if any(index >= self.pool_size for index in self.row_indices):
            raise ProtocolError("calibration pool index outside the source pool")

    @property
    def ids(self) -> list:
        return list(self.sample_ids)

    def contains(self, sample_id) -> bool:
        return str(sample_id) in set(self.sample_ids)

    def digest(self) -> str:
        return sha256_json({"dataset": self.dataset, "pool_version": self.pool_version,
                            "seed": self.seed, "sample_ids": list(self.sample_ids)})

    def provenance(self) -> dict:
        return {
            "pool_version": self.pool_version,
            "dataset": self.dataset,
            "strategy": self.strategy,
            "seed": self.seed,
            "size": self.size,
            "source_pool": "train",
            "source_pool_size": self.pool_size,
            "stratified_by": list(self.stratified_by),
            "sample_ids": list(self.sample_ids),
            "content_sha256": self.digest(),
            "sample_id_convention": SAMPLE_ID_ZERO_BASED,
            "source_identity": dict(self.source_identity or {}),
            "note": ("Carved only from training-pool rows; versioned and separated from "
                     "train/dev/test. Evaluation rows are never used for calibration."),
        }

    def as_dict(self) -> dict:
        return self.provenance()


def build_calibration_pool(
    *,
    dataset: str,
    train_rows: Sequence,
    size: int = CALIBRATION_POOL,
    seed: int,
    stratify_by: Iterable[str] = (),
    source_identity: Optional[Mapping[str, Any]] = None,
    exclude_ids: Iterable[str] = (),
    pool_version: str = CALIBRATION_VERSION,
) -> CalibrationPool:
    """Public calibration selector: disjoint, deterministic, training-pool only.

    ``exclude_ids`` lets a caller pass the already-published train/dev ids so the
    pool can never re-use an evaluation row even if a larger pool is requested.
    """
    if type(size) is not int or size < 1:
        raise ProtocolError("calibration size must be a positive integer")
    keys = tuple(stratify_by)
    excluded = {str(item) for item in exclude_ids}
    indices = [index for index in range(len(train_rows)) if str(index) not in excluded]
    if size > len(indices):
        raise ProtocolError(f"{dataset}: calibration size {size} exceeds available training rows {len(indices)}")
    if keys:
        from efficient_llm.core.benchmark import stratified_select

        subset = [train_rows[index] for index in indices]
        relative = stratified_select(subset, size, seed, stratify_by=keys, dataset=f"{dataset}:calibration")
        chosen = [indices[item] for item in relative]
        strategy = "stratified_from_train"
    else:
        order = permutation(len(indices), selection_seed("calibration", pool_version, dataset, seed))
        chosen = [indices[item] for item in order[:size]]
        strategy = "seeded_from_train"
    return CalibrationPool(
        dataset=dataset,
        pool_version=pool_version,
        seed=seed,
        size=len(chosen),
        sample_ids=tuple(str(index) for index in chosen),
        row_indices=tuple(chosen),
        pool_size=len(train_rows),
        strategy=strategy,
        stratified_by=keys,
        source_identity=dict(source_identity or {}),
    )


def select_calibration_samples(
    *,
    dataset: str,
    train_rows: Sequence,
    size: int = CALIBRATION_POOL,
    seed: int,
    stratify_by: Iterable[str] = (),
    source_identity: Optional[Mapping[str, Any]] = None,
    exclude_ids: Iterable[str] = (),
) -> CalibrationPool:
    """Alias of :func:`build_calibration_pool` with an explicit, descriptive name."""
    return build_calibration_pool(dataset=dataset, train_rows=train_rows, size=size, seed=seed,
                                  stratify_by=stratify_by, source_identity=source_identity,
                                  exclude_ids=exclude_ids)


def calibration_status(pool: Optional[CalibrationPool] = None) -> dict:
    """Honest status: a pool exists only if one was carved from real rows."""
    if pool is None:
        return {"status": "not_generated", "pool_version": CALIBRATION_VERSION,
                "size": None, "sample_ids": [],
                "reason": "no calibration pool has been carved; the real training data is not present offline"}
    return {"status": "generated", **pool.provenance()}


# --------------------------------------------------------------------------- #
# Full data status (what `benchmark-manifest` reports)
# --------------------------------------------------------------------------- #
def data_status(protocol=None, *, fixture_directory=None) -> dict:
    """Per-dataset reality: which upstream data is actually reachable offline."""
    from efficient_llm.core.benchmark import load_protocol

    protocol = protocol or load_protocol()
    have_datasets = datasets_available()
    local_present = local_data_available()
    out = {}
    for name, spec in protocol.datasets.items():
        try:
            fixture = load_fixture(name, fixture_directory)
            fixture_state = {"status": "available", "count": len(fixture.rows), "sha256": fixture.sha256}
        except DataUnavailable:
            fixture_state = {"status": "not_generated", "count": None, "sha256": None}
        out[name] = {
            "dataset": spec.name,
            "config": spec.config,
            "revision": spec.revision,
            "upstream": ("available_locally" if local_present else "not_generated"),
            "upstream_reason": (
                f"no local copy under data/local/ and no verified offline cache for "
                f"{spec.name}@{spec.revision}; no download is attempted"
            ),
            "datasets_package": datasets_version() if have_datasets else None,
            "study_fixture": fixture_state,
        }
    return out


def status_line(status: str) -> str:
    """Human one-liner that never overstates an ungenerated manifest."""
    return {
        "generated": "generated (manifest on disk; reproducible from the pinned identity)",
        "available": "available (local data present; manifest not yet written)",
        "not_generated": "not_generated (no data offline; counts are protocol targets only)",
    }.get(status, status)
