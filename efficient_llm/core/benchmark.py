"""Benchmark Protocol V1: dataclasses, config loader, task registry, deterministic selection.

Dependency-light by design: this module imports only the Python standard library so
that the whole evaluation layer imports under a bare interpreter (no torch, no
numpy, no datasets, no sympy). Optional third-party packages are imported lazily
inside the functions that actually need them.

Nothing here downloads data, loads model weights or fabricates a measurement.
Anything that cannot be computed offline is reported as ``None`` together with a
machine-readable reason, never as a guessed or "reasonable" number.

Four benchmark datasets are always reported SEPARATELY. There is deliberately no
function in this module that combines them into a single accuracy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Optional

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "benchmark-protocol-v1_1"
# V1 stays loadable as HISTORY: its frozen manifests remain on disk and old run
# records must stay interpretable. New runs are built against V1.1.
SUPPORTED_PROTOCOL_VERSIONS = ("benchmark-protocol-v1_1", "benchmark-protocol-v1")
LEGACY_PROTOCOL_VERSION = "benchmark-protocol-v1"
SCHEMA_VERSION = 1
CONFIG_DIR = ROOT / "configs" / "benchmark"
DEFAULT_CONFIG = CONFIG_DIR / "v1.json"
SEED = 3407

# V1 fixed sample counts. These are protocol constants, not measurements.
# Official TEST split sizes. V1.1 uses the official SVAMP Test (300); V1 used a
# 872-row "remainder" of a concatenated 1000-row pool, which is preserved only in
# the historical V1 manifests.
FULL_TEST_ROWS = {"gsm8k": 1319, "math": 500, "svamp": 300, "arc_challenge": 1172}
STANDARD_ROWS = 128
SMOKE_ROWS = 6
FULL_TOTAL = sum(FULL_TEST_ROWS.values())  # 3291 (V1.1 official test)
STANDARD_TOTAL = STANDARD_ROWS * len(FULL_TEST_ROWS)  # 512
CALIBRATION_POOL = 128

# Split status vocabulary. "generated" is only ever used for a manifest that was
# actually written to disk from real data; a plan is never called frozen.
STATUS_GENERATED = "generated"
STATUS_NOT_GENERATED = "not_generated"
STATUS_AVAILABLE = "available"
STATUSES = (STATUS_GENERATED, STATUS_NOT_GENERATED, STATUS_AVAILABLE)

TIERS = ("smoke", "standard", "full")
SPLITS = ("train", "dev", "calibration", "test")

# What each published split is (or would be), so a reader is never misled about a
# frozen test set that does not exist.
SPLIT_PROVENANCE = {
    ("gsm8k", "train"): "256 rows drawn from official `openai/gsm8k` main/train (7473 rows).",
    ("gsm8k", "dev"): "128 further official main/train rows, disjoint from the 256 train rows.",
    ("gsm8k", "test"): "official main/test, all 1319 rows in natural order. Historically used by many "
                       "papers and by this project's own earlier GSM8K work: NOT a blind holdout.",
    ("math", "train"): "256 rows from hendrycks_math train, stratified by `type` (subject) x `level`.",
    ("math", "dev"): "128 further hendrycks_math train rows, disjoint from train.",
    ("math", "test"): "HuggingFaceH4/MATH-500 (500 rows). MATH-500 is a subset of the MATH test "
                      "problems, so it is a curated, published, historically used set.",
    ("svamp", "dev"): "fixed 128 of the ChilleD/SVAMP 1000 rows.",
    ("svamp", "test"): "the remaining 872 SVAMP rows. The dev 128 is contained in the SVAMP 1000 "
                       "total, so a SVAMP-1000 number overlaps dev and must carry overlaps_dev=True.",
    ("arc_challenge", "dev"): "128 rows of official allenai/ai2_arc ARC-Challenge validation.",
    ("arc_challenge", "test"): "official allenai/ai2_arc ARC-Challenge test, all 1172 rows.",
}


class ProtocolError(ValueError):
    """A protocol/manifest violation; never silently repaired."""


# --------------------------------------------------------------------------- #
# Hashing helpers
# --------------------------------------------------------------------------- #
def canonical_json(value: Any) -> str:
    """Deterministic JSON used for every digest in this package."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def config_hash(config: Mapping[str, Any]) -> str:
    """Content digest of a config/protocol/run record."""
    if not isinstance(config, Mapping):
        raise ProtocolError("config must be a mapping")
    return sha256_json(config)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _without(mapping: Mapping, *keys: str) -> dict:
    return {k: v for k, v in mapping.items() if k not in keys}


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DatasetSpec:
    """A pinned upstream dataset identity."""

    name: str
    config: str
    revision: str
    task: str
    split_names: Mapping[str, str]
    source_kind: str = "huggingface"
    local_path: Optional[str] = None
    local_sha256: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ProtocolError("dataset name must be nonempty")
        if not isinstance(self.config, str) or not self.config:
            raise ProtocolError('dataset config must be nonempty (use "default" when upstream has one config)')
        if not isinstance(self.revision, str) or not self.revision:
            raise ProtocolError(
                "dataset revision must be a pinned tag or commit; a floating ref would re-randomise a rerun"
            )
        if self.revision in ("main", "master", "HEAD", "latest"):
            raise ProtocolError(f"dataset revision {self.revision!r} is a floating ref; pin a tag or sha")
        if self.source_kind not in ("huggingface", "local_json"):
            raise ProtocolError(f"unsupported dataset source_kind: {self.source_kind!r}")
        if self.source_kind == "local_json" and not self.local_path:
            raise ProtocolError("local_json datasets require local_path")
        if not dict(self.split_names):
            raise ProtocolError(f"dataset {self.name} must declare at least one split name")
        for split, upstream in dict(self.split_names).items():
            # Upstream split names are free-form (ai2_arc uses "validation");
            # only the protocol-level split names are restricted to SPLITS.
            if not isinstance(split, str) or not split:
                raise ProtocolError(f"{self.name} declares an empty upstream split key")
            if not isinstance(upstream, str) or not upstream:
                raise ProtocolError(f"split {split} of {self.name} needs an upstream split name")

    def as_dict(self) -> dict:
        return asdict(self)

    def identity(self) -> dict:
        """The part of the spec that makes a split re-derivable."""
        return {"name": self.name, "config": self.config, "revision": self.revision,
                "source_kind": self.source_kind, "local_path": self.local_path,
                "local_sha256": self.local_sha256}


@dataclass(frozen=True)
class SplitPlan:
    """The declared V1 composition of one (dataset, split)."""

    dataset: str
    split: str
    count: int
    method: str
    upstream_split: Optional[str] = None
    stratified_by: tuple = ()
    note: str = ""
    overlaps_dev: bool = False
    overlaps_test: bool = False
    blind: Optional[bool] = None
    historical_use: bool = False

    def __post_init__(self):
        if self.split not in SPLITS:
            raise ProtocolError(f"unknown split {self.split!r}")
        if type(self.count) is not int or self.count < 0:
            raise ProtocolError("split count must be a non-negative integer")
        if self.method not in ("full", "seeded_sample", "stratified_sample", "remainder"):
            raise ProtocolError(f"unsupported sampling method {self.method!r}")
        if self.method == "full" and self.count == 0:
            raise ProtocolError("a 'full' split cannot be empty")
        if self.method == "stratified_sample" and not self.stratified_by:
            raise ProtocolError("a stratified split must declare stratified_by keys")
        if not isinstance(self.stratified_by, tuple):
            raise ProtocolError("stratified_by must be a tuple of field names")
        for key in self.stratified_by:
            if not isinstance(key, str) or not key:
                raise ProtocolError("stratified_by keys must be nonempty strings")
        if self.blind is not None and type(self.blind) is not bool:
            raise ProtocolError("blind must be a boolean or null")

    def as_dict(self) -> dict:
        return asdict(self)

    def provenance(self) -> str:
        return SPLIT_PROVENANCE.get((self.dataset, self.split), "")


@dataclass(frozen=True)
class TierSpec:
    """A run tier: which splits, and how many rows of each benchmark.

    ``per_benchmark`` is the default row count; ``counts`` overrides it for
    benchmarks whose own test split is smaller than that default.
    """

    name: str
    per_benchmark: int
    description: str
    splits: tuple
    counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if self.name not in TIERS:
            raise ProtocolError(f"unknown tier {self.name!r}; expected one of {TIERS}")
        if type(self.per_benchmark) is not int or self.per_benchmark < 1:
            raise ProtocolError("tier per_benchmark must be a positive integer")
        if not self.splits:
            raise ProtocolError("a tier must name at least one split")
        for item in self.splits:
            if item not in SPLITS:
                raise ProtocolError(f"tier {self.name} names unknown split {item!r}")
        for key, value in dict(self.counts).items():
            if not isinstance(key, str) or not key:
                raise ProtocolError("tier counts keys must be benchmark names")
            if type(value) is not int or value < 1:
                raise ProtocolError(f"tier counts[{key!r}] must be a positive integer")

    def rows_per_benchmark(self, benchmark: str) -> int:
        return int(self.counts.get(benchmark, self.per_benchmark))

    def total(self, datasets=("gsm8k", "math", "svamp", "arc_challenge")) -> int:
        names = (datasets,) if isinstance(datasets, int) else tuple(datasets)
        return sum(self.rows_per_benchmark(name) for name in names) * len(self.splits)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkProtocol:
    """A validated, versioned benchmark protocol (all of its tiers)."""

    protocol_version: str
    name: str
    seed: int
    tiers: Mapping[str, TierSpec]
    datasets: Mapping[str, DatasetSpec]
    splits: Mapping[str, tuple]
    manifest_status: Mapping[str, str]
    manifest_dir: str
    calibration_pool_size: int
    generation: Mapping[str, Any] = field(default_factory=dict)
    split_policy: Mapping[str, Any] = field(default_factory=dict)
    config_path: Optional[str] = None
    config_sha256: Optional[str] = None
    source_file_sha256: Optional[str] = None

    def __post_init__(self):
        if self.protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ProtocolError(
                f"unsupported protocol_version {self.protocol_version!r}; expected {PROTOCOL_VERSION!r}"
            )
        if type(self.seed) is not int:
            raise ProtocolError("seed must be an integer")
        if type(self.calibration_pool_size) is not int or self.calibration_pool_size < 0:
            raise ProtocolError("calibration_pool_size must be a non-negative integer")
        if not dict(self.datasets):
            raise ProtocolError("a protocol needs at least one dataset")
        for name, dataset in dict(self.datasets).items():
            if dataset.task != name:
                raise ProtocolError(f"dataset {name} declares task {dataset.task!r}")
            if name not in self.splits:
                raise ProtocolError(f"dataset {name} has no split plans")
            for plan in self.splits[name]:
                if plan.dataset != name:
                    raise ProtocolError(f"split {plan.split} of {name} names dataset {plan.dataset!r}")
                if plan.upstream_split is not None and plan.upstream_split not in dataset.split_names:
                    raise ProtocolError(
                        f"{name}:{plan.split} uses upstream split {plan.upstream_split!r} "
                        f"not declared in split_names {sorted(dataset.split_names)}"
                    )
        known = {f"{dataset}:{plan.split}" for dataset, plans in self.splits.items() for plan in plans}
        if not self.manifest_status:
            # Reality is derived from disk, never hand-maintained per config file.
            # A hand-written status map is what made smoke/standard/full configs
            # claim "not_generated" long after the manifests existed (P0-1).
            object.__setattr__(self, "manifest_status", self._probe_manifest_status(known))
        for key, status in dict(self.manifest_status).items():
            if key not in known:
                raise ProtocolError(f"manifest_status names unknown split {key!r}")
            if status not in STATUSES:
                raise ProtocolError(f"manifest_status[{key!r}]={status!r} not in {STATUSES}")
        for key in known:
            if key not in self.manifest_status:
                raise ProtocolError(f"manifest_status is missing {key!r}; every split must state its reality")
        if self.calibration_pool_size and not any(
                "calibration" in status_key for status_key in self.manifest_status) and any(
                plan.split == "calibration" for plans in self.splits.values() for plan in plans):
            raise ProtocolError("calibration splits are declared but have no manifest_status entry")

    # ----- accessors -------------------------------------------------------
    @property
    def dataset_names(self) -> tuple[str, ...]:
        return tuple(self.splits)

    def plans(self, dataset: str) -> tuple:
        try:
            return tuple(self.splits[dataset])
        except KeyError as exc:
            raise ProtocolError(f"unknown benchmark dataset {dataset!r}") from exc

    def plan(self, dataset: str, split: str) -> SplitPlan:
        for item in self.plans(dataset):
            if item.split == split:
                return item
        raise ProtocolError(f"{dataset} has no {split!r} split under this protocol")

    def tier(self, name: str) -> TierSpec:
        try:
            return self.tiers[name]
        except KeyError as exc:
            raise ProtocolError(f"unknown tier {name!r}; expected one of {sorted(self.tiers)}") from exc

    def status(self, dataset: str, split: str) -> str:
        return self.manifest_status.get(f"{dataset}:{split}", STATUS_NOT_GENERATED)

    def is_generated(self, dataset: str, split: str) -> bool:
        """True only if a manifest for this split exists (or local data is present)."""
        return self.status(dataset, split) in STATUSES[:1] + (STATUS_AVAILABLE,)

    def manifest_path(self, dataset: str, split: str) -> Path:
        base = Path(self.manifest_dir)
        base = base if base.is_absolute() else ROOT / base
        return (base / dataset / f"{split}.json").resolve()

    def _probe_manifest_status(self, known) -> dict:
        """Per-split status read from the manifest directory on disk."""
        from pathlib import Path as _Path

        base = _Path(self.manifest_dir)
        base = base if base.is_absolute() else ROOT / base
        status = {}
        for key in sorted(known):
            dataset, split = key.split(":", 1)
            present = (base / dataset / f"{split}.json").is_file()
            status[key] = STATUS_GENERATED if present else STATUS_NOT_GENERATED
        return status

    def as_dict(self) -> dict:
        return {
            "protocol_version": self.protocol_version,
            "split_policy": dict(self.split_policy),
            "name": self.name,
            "seed": self.seed,
            "config_path": self.config_path,
            "config_sha256": self.config_sha256,
            "source_file_sha256": self.source_file_sha256,
            "manifest_dir": self.manifest_dir,
            "calibration_pool_size": self.calibration_pool_size,
            "generation": dict(self.generation),
            "tiers": {name: tier.as_dict() for name, tier in self.tiers.items()},
            "datasets": {name: spec.as_dict() for name, spec in self.datasets.items()},
            "splits": {name: [plan.as_dict() for plan in plans] for name, plans in self.splits.items()},
            "manifest_status": dict(self.manifest_status),
        }

    @property
    def sha256(self) -> Optional[str]:
        """Stable digest of the protocol *content* (not of the file on disk)."""
        return config_hash(self.as_dict())


# --------------------------------------------------------------------------- #
# Config loading
# --------------------------------------------------------------------------- #
_FROZEN_KEYS = {"schema_version", "protocol_version", "split_policy", "name", "seed", "tiers", "datasets",
                "splits", "manifest_status", "manifest_dir", "calibration_pool_size",
                "generation", "sources_note", "inherit_from"}
_TIER_KEYS = {"per_benchmark", "description", "splits", "counts"}
_DATASET_KEYS = {"name", "config", "revision", "split_names", "source_kind", "local_path", "local_sha256"}
_SPLIT_KEYS = {"count", "method", "upstream_split", "stratified_by", "note", "overlaps_dev",
               "overlaps_test", "blind", "historical_use", "inherit_from"}


def _object(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProtocolError(f"benchmark config not found: {path}") from exc
    except (ValueError, OSError) as exc:
        raise ProtocolError(f"benchmark config is not valid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ProtocolError(f"benchmark config must be a JSON object: {path}")
    return value


def _check_keys(data: Mapping, allowed: set, where: str) -> None:
    extra = set(data) - allowed
    if extra:
        raise ProtocolError(f"unknown keys in {where}: {sorted(extra)}")


def _build_tiers(raw, where: str) -> dict:
    if not isinstance(raw, Mapping) or not raw:
        raise ProtocolError(f"{where}: 'tiers' must be a nonempty object")
    tiers = {}
    for name, body in raw.items():
        if not isinstance(body, Mapping):
            raise ProtocolError(f"{where}: tier {name!r} must be an object")
        _check_keys(body, _TIER_KEYS, f"tier {name}")
        missing = _TIER_KEYS - set(body) - {"description", "counts"}
        if missing:
            raise ProtocolError(f"{where}: tier {name!r} is missing {sorted(missing)}")
        try:
            tiers[name] = TierSpec(name=name, per_benchmark=body["per_benchmark"],
                                   description=body.get("description", ""),
                                   splits=tuple(body["splits"]),
                                   counts=dict(body.get("counts") or {}))
        except TypeError as exc:
            raise ProtocolError(f"{where}: tier {name!r}: {exc}") from exc
    return tiers


def _build_datasets(raw, where: str) -> dict:
    if not isinstance(raw, Mapping) or not raw:
        raise ProtocolError(f"{where}: 'datasets' must be a nonempty object")
    datasets = {}
    for name, body in raw.items():
        if not isinstance(body, Mapping):
            raise ProtocolError(f"{where}: dataset {name!r} must be an object")
        _check_keys(body, _DATASET_KEYS, f"dataset {name}")
        missing = {"name", "config", "revision", "split_names"} - set(body)
        if missing:
            raise ProtocolError(f"{where}: dataset {name!r} is missing {sorted(missing)}")
        try:
            datasets[name] = DatasetSpec(task=name, **dict(body))
        except TypeError as exc:
            raise ProtocolError(f"{where}: dataset {name!r}: {exc}") from exc
    return datasets


def _build_splits(raw, datasets: Mapping, base: Optional["BenchmarkProtocol"], where: str) -> dict:
    if not isinstance(raw, Mapping) or not raw:
        raise ProtocolError(f"{where}: 'splits' must be a nonempty object")
    splits = {}
    for dataset, body in raw.items():
        if dataset not in datasets:
            raise ProtocolError(f"{where}: split plans reference unknown dataset {dataset!r}")
        if not isinstance(body, Mapping) or not body:
            raise ProtocolError(f"{where}: splits[{dataset}] must be a nonempty object")
        plans = []
        for split, plan_body in body.items():
            if not isinstance(plan_body, Mapping):
                raise ProtocolError(f"{where}: splits[{dataset}][{split}] must be an object")
            plan_body = dict(plan_body)
            inherit = plan_body.pop("inherit_from", None)
            if inherit is not None:
                if base is None:
                    raise ProtocolError(f"{where}: splits[{dataset}][{split}] inherits but no base protocol")
                try:
                    parent = base.plan(dataset, inherit).as_dict()
                except ProtocolError as exc:
                    raise ProtocolError(f"{where}: splits[{dataset}][{split}] inheritance failed: {exc}") from exc
                parent.pop("dataset", None)
                parent.pop("split", None)
                parent.update(plan_body)
                plan_body = parent
            _check_keys(plan_body, _SPLIT_KEYS - {"inherit_from"}, f"splits[{dataset}][{split}]")
            missing = {"count", "method"} - set(plan_body)
            if missing:
                raise ProtocolError(f"{where}: splits[{dataset}][{split}] is missing {sorted(missing)}")
            if "stratified_by" in plan_body:
                plan_body["stratified_by"] = tuple(plan_body["stratified_by"])
            try:
                plans.append(SplitPlan(dataset=dataset, split=split, **plan_body))
            except TypeError as exc:
                raise ProtocolError(f"{where}: splits[{dataset}][{split}]: {exc}") from exc
        splits[dataset] = tuple(plans)
    return splits


_GENERATION_KEYS = {"temperature", "do_sample", "top_p", "top_k", "enable_thinking",
                    "seed", "max_new_tokens", "note"}


def _merge_generation(base, data: Mapping) -> dict:
    """Generation defaults: inherited, then overridden field by field.

    A tier that only needs a different token budget must not silently drop the
    inherited thinking/greedy settings, so the merge is per field, not per object.
    """
    merged = dict(base.generation) if base is not None else {}
    override = data.get("generation") or {}
    if not isinstance(override, Mapping):
        raise ProtocolError("'generation' must be an object")
    extra = set(override) - _GENERATION_KEYS
    if extra:
        raise ProtocolError(f"unknown generation keys: {sorted(extra)}")
    merged.update(override)
    return merged


def load_protocol(path=None) -> BenchmarkProtocol:
    """Load and validate a benchmark config; strict, no implicit defaults."""
    path = Path(path or DEFAULT_CONFIG).resolve()
    data = _object(path)
    _check_keys(data, _FROZEN_KEYS, str(path))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ProtocolError(f"{path}: expected schema_version={SCHEMA_VERSION}")
    if data.get("protocol_version") not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ProtocolError(f"{path}: expected protocol_version={PROTOCOL_VERSION!r}")
    policy = data.get("split_policy")
    if not isinstance(policy, Mapping):
        raise ProtocolError(f"{path}: 'split_policy' must be an object with a version field")
    if policy.get("version") not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ProtocolError(
            f"{path}: split_policy.version {policy.get('version')!r} != {PROTOCOL_VERSION!r}"
        )
    base = None
    if data.get("inherit_from"):
        base = load_protocol(path.parent / data["inherit_from"])

    if base is not None and data.get("datasets") is None:
        datasets = dict(base.datasets)
    else:
        datasets = _build_datasets(data.get("datasets"), str(path))
        if base is not None:
            datasets = {**dict(base.datasets), **datasets}
    if base is not None and data.get("splits") is None:
        splits = dict(base.splits)
    elif base is not None:
        # Declared split plans extend the inherited ones; declaring a plan for a
        # split that already exists replaces it.
        splits = _build_splits(data.get("splits"), datasets, base, str(path))
        merged = {name: list(plans) for name, plans in base.splits.items()}
        for name, plans in splits.items():
            merged.setdefault(name, [])
            merged[name] = [plan for plan in merged[name]
                            if plan.split not in {item.split for item in plans}] + list(plans)
        splits = {name: tuple(plans) for name, plans in merged.items()}
    else:
        splits = _build_splits(data.get("splits"), datasets, base, str(path))

    status = data.get("manifest_status")
    if status is not None and not isinstance(status, Mapping):
        raise ProtocolError(f"{path}: 'manifest_status' must be an object")
    # Only EXPLICITLY declared status is inherited. A parent's disk-probed status
    # must not be copied down: the child may declare additional splits
    # (calibration) whose reality has to be probed separately.
    merged_status = {}
    merged_status.update(status or {})

    body = {
        "protocol_version": data["protocol_version"],
        "name": data.get("name") or path.stem,
        "seed": data.get("seed", base.seed if base else SEED),
        "tiers": _build_tiers(data.get("tiers"), str(path)),
        "datasets": datasets,
        "splits": splits,
        "manifest_status": merged_status,
        "manifest_dir": data.get("manifest_dir", base.manifest_dir if base else "data/manifests"),
        "calibration_pool_size": data.get("calibration_pool_size",
                                          base.calibration_pool_size if base else 0),
        "generation": _merge_generation(base, data),
        "split_policy": {**(base.split_policy if base else {}), **dict(policy)},
    }
    if base is not None:
        body["tiers"] = {**dict(base.tiers), **body["tiers"]}
    return BenchmarkProtocol(
        **body,
        config_path=str(path),
        config_sha256=sha256_json(data),
        source_file_sha256=file_sha256(path),
    )


# --------------------------------------------------------------------------- #
# TaskAdapter registry
#
# The registry maps a task name to a *class*; importing the class stays cheap
# because each adapter module is stdlib-only. Actual backends/models are never
# created here.
# --------------------------------------------------------------------------- #
_ADAPTERS: dict[str, "type"] = {}
_ADAPTER_MODULES = {
    "gsm8k": "efficient_llm.evaluation.tasks.gsm8k",
    "math": "efficient_llm.evaluation.tasks.math",
    "svamp": "efficient_llm.evaluation.tasks.svamp",
    "arc_challenge": "efficient_llm.evaluation.tasks.arc",
}


def register_adapter(name: str, adapter_cls: type) -> None:
    """Register a TaskAdapter class. Task names are stable public identifiers."""
    if not isinstance(name, str) or not name:
        raise ProtocolError("adapter name must be a nonempty string")
    if name in _ADAPTERS and _ADAPTERS[name] is not adapter_cls:
        raise ProtocolError(f"adapter {name!r} is already registered")
    _ADAPTERS[name] = adapter_cls


def adapter_class(name: str):
    """Return (and memoise) the adapter class for a benchmark task."""
    if name in _ADAPTERS:
        return _ADAPTERS[name]
    module_name = _ADAPTER_MODULES.get(name)
    if module_name is None:
        raise ProtocolError(f"unknown benchmark task {name!r}; expected one of {sorted(_ADAPTER_MODULES)}")
    import importlib

    module = importlib.import_module(module_name)
    return _ADAPTERS.get(name) or module.ADAPTER


def adapter_names() -> tuple[str, ...]:
    return tuple(_ADAPTER_MODULES)


def create_adapter(name: str):
    """Instantiate the adapter for a task (no model, no network)."""
    return adapter_class(name)()


# --------------------------------------------------------------------------- #
# TaskAdapter base class
#
# An adapter owns ONLY task knowledge: how a row is validated, which prompt is
# rendered, how the reference answer is graded and how to read a fixture. It never
# imports a model library and never calls a backend, so every adapter is testable
# under a bare interpreter.
# --------------------------------------------------------------------------- #
class TaskAdapter:
    """Base class for the four benchmark task adapters."""

    name: str = ""
    requires_choices: bool = False
    reference_field: str = "answer"

    # -- required overrides -------------------------------------------------
    def validate_row(self, row: Mapping, index: int = 0) -> tuple:
        """Return (sample_id, question, reference) or raise ProtocolError."""
        raise NotImplementedError

    def extract_reference(self, row: Mapping) -> Any:
        """Dataset-side reference answer (may be pre-normalised)."""
        return row.get(self.reference_field)

    def render_prompt(self, row: Mapping, question: str, protocol) -> str:
        """Task-specific prompt, delegating to the shared protocol renderer."""
        return protocol.render_prompt(self.name, question, row.get("choices"))

    def grade(self, reference: Any, generation: Optional[str], policy, row: Mapping = None) -> dict:
        """Grade one generation; returns a dict with correct/method/fidelity."""
        raise NotImplementedError

    def prompt_rule(self) -> dict:
        from efficient_llm.evaluation.protocol import PROMPT_RULES

        return dict(PROMPT_RULES[self.name])

    # -- optional overrides -------------------------------------------------
    def postprocess_generation(self, text: str) -> str:
        return text

    def choice_texts(self, row: Mapping) -> Optional[dict]:
        choices = row.get("choices")
        if not isinstance(choices, Mapping):
            return None
        labels, texts = choices.get("label"), choices.get("text")
        if not isinstance(labels, (list, tuple)) or not isinstance(texts, (list, tuple)):
            return None
        return {str(label).upper(): str(text) for label, text in zip(labels, texts)}

    def sample_meta(self, row: Mapping) -> dict:
        """Extra per-sample metadata copied into the result (e.g. MATH type/level)."""
        return {}

    def as_dict(self) -> dict:
        return {"name": self.name, "requires_choices": self.requires_choices,
                "reference_field": self.reference_field, "prompt_rule": self.prompt_rule()}


# --------------------------------------------------------------------------- #
# Deterministic selection
#
# Every function here is a pure function of (identity, seed, plan). The RNG is
# seeded from a stable string, never from time, so a rerun reproduces the same
# rows byte for byte and no split is ever re-randomised.
# --------------------------------------------------------------------------- #
def selection_seed(*parts) -> int:
    """Stable 63-bit integer seed derived from an explicit, ordered identity."""
    payload = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:15], 16)


def permutation(count: int, seed: int, *, tag: str = "") -> list[int]:
    """Deterministic permutation of range(count) via a seeded RNG."""
    if type(count) is not int or count < 0:
        raise ProtocolError("permutation needs a non-negative row count")
    rng = random.Random(selection_seed(seed, tag))
    order = list(range(count))
    rng.shuffle(order)
    return order


def _require_keys(rows, keys, dataset):
    missing = [key for key in keys if key not in rows[0]]
    if missing:
        raise ProtocolError(f"{dataset} rows are missing metadata fields {missing}; cannot stratify")
    for index, row in enumerate(rows):
        for key in keys:
            if not isinstance(row[key], str) or not row[key]:
                raise ProtocolError(f"{dataset} row {index} has an unusable {key!r} value")
            if "|" in row[key]:
                raise ProtocolError(f"{dataset} row {index} {key!r} contains the stratum separator '|'")


def stratified_select(rows, count: int, seed: int, *, stratify_by, dataset: str = "dataset") -> list[int]:
    """Round-robin proportional-per-stratum selection, deterministic.

    Strata are `stratify_by` field combinations in sorted order; within a stratum
    rows are visited in a seeded permutation. Hits are the first `count` rows in
    that order, so the result is a fixed prefix of a fixed sequence - re-running
    with a larger count only appends. Returns row indices.
    """
    if type(count) is not int or count < 1:
        raise ProtocolError("stratified selection needs a positive count")
    keys = tuple(stratify_by)
    if not keys:
        raise ProtocolError("stratified selection needs at least one stratification key")
    if not rows:
        raise ProtocolError(f"{dataset} has no rows to select from")
    _require_keys(rows, keys, dataset)
    if count > len(rows):
        raise ProtocolError(f"{dataset}: requested {count} rows but only {len(rows)} available")
    buckets: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        key = "|".join(str(row[k]) for k in keys)
        buckets.setdefault(key, []).append(index)
    ordered: list[int] = []
    # Cursors per stratum: visiting in a seeded permutation keeps the sample
    # stable when a new row count is requested.
    queues = {}
    for key in sorted(buckets):
        queues[key] = [buckets[key][i] for i in permutation(len(buckets[key]), seed, tag=f"{dataset}:{key}")]
    keys_sorted = sorted(queues)
    while len(ordered) < count:
        progressed = False
        for key in keys_sorted:
            if len(ordered) >= count:
                break
            if queues[key]:
                ordered.append(queues[key].pop(0))
                progressed = True
        if not progressed:
            break
    return ordered


def seeded_select(rows, count: int, seed: int, *, dataset: str = "dataset", tag: str = "") -> list[int]:
    """Seeded random sample of row indices (without replacement)."""
    if type(count) is not int or count < 1:
        raise ProtocolError("seeded selection needs a positive count")
    if count > len(rows):
        raise ProtocolError(f"{dataset}: requested {count} rows but only {len(rows)} available")
    order = permutation(len(rows), seed, tag=f"{dataset}:{tag}")
    return sorted(order[:count])


def remainder_select(rows, *, exclude: list[int], dataset: str = "dataset") -> list[int]:
    """All rows not in `exclude`, in upstream order (SVAMP test = 1000-128)."""
    excluded = set(exclude)
    return [index for index in range(len(rows)) if index not in excluded]


POOL_SLICE_ORDER = ("train", "dev", "calibration", "calibration_extra")


def carve_pool(pool_size: int, requests: Mapping[str, int], seed: int, *, dataset: str,
               order: Optional[tuple] = None) -> dict:
    """Split one pool into disjoint, prefix-contiguous slices of a seeded order.

    Slices are handed out in an EXPLICIT order (``POOL_SLICE_ORDER`` by default:
    train, then dev, then calibration), so ``train`` always owns the head of the
    permutation. Alphabetical ordering would have given "train" the *last* slice,
    which silently re-derived different train rows when a new label appeared.

    Because every slice is a contiguous prefix interval of the same permutation,
    slices are pairwise disjoint by construction and a later, larger request only
    appends to the end of the previous allocation.
    """
    order_labels = tuple(order or POOL_SLICE_ORDER)
    unknown = set(requests) - set(order_labels)
    if unknown:
        raise ProtocolError(f"{dataset}: unknown pool slice labels {sorted(unknown)}; "
                            f"expected {list(order_labels)}")
    permutation_order = permutation(pool_size, seed, tag=f"{dataset}:pool")
    result = {}
    for label in order_labels:
        if label not in requests:
            continue
        want = requests[label]
        if type(want) is not int or want < 0:
            raise ProtocolError(f"{label}: slice size must be a non-negative integer")
        # Each slice starts where the labels before it in `order_labels` end, using
        # the CURRENT request sizes: growing `train` pushes `dev` along, growing a
        # later label leaves earlier slices untouched.
        cursor = sum(len(result[other]) for other in order_labels
                     if other in result and order_labels.index(other) < order_labels.index(label))
        if cursor + want > pool_size:
            raise ProtocolError(
                f"{dataset}: pool of {pool_size} cannot supply {cursor + want} rows {sorted(requests)}"
            )
        result[label] = permutation_order[cursor:cursor + want]
    overlap = disjoint(result)
    if not overlap["pairwise_disjoint"]:  # defensive: cannot happen with contiguous slices
        raise ProtocolError(f"{dataset}: carved slices are not disjoint: {overlap}")
    return result


def disjoint(sets: Mapping[str, Iterable]) -> dict:
    """Pairwise-disjointness report for named sample-id collections."""
    items = {name: list(values) for name, values in sets.items()}
    duplicates = {name: len(values) != len(set(map(str, values))) for name, values in items.items()}
    overlaps = {}
    names = sorted(items)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = set(map(str, items[left])) & set(map(str, items[right]))
            overlaps[f"{left}|{right}"] = len(shared)
    return {"counts": {name: len(values) for name, values in items.items()},
            "internal_duplicates": duplicates, "pairwise_overlap": overlaps,
            "pairwise_disjoint": not any(overlaps.values()) and not any(duplicates.values())}


def assert_disjoint(sets: Mapping[str, Iterable]) -> dict:
    report = disjoint(sets)
    if not report["pairwise_disjoint"]:
        raise ProtocolError(f"splits are not disjoint: {report}")
    return report


def train_dev_calibration_plans(rows, seed: int, *, dataset: str, train: int, dev: int,
                                calibration: int = 0, stratify_by=()) -> dict:
    """Deterministic, disjoint train/dev/calibration carve from one training pool.

    ``train`` is the head of the pool order, ``dev`` the next slice, ``calibration``
    the slice after that, so calibration can only ever come from training-pool rows
    and can never touch dev or test. Adding more train/dev rows later leaves the
    earlier slices untouched.
    """
    return carve_pool(len(rows), {"train": train, "dev": dev, "calibration": calibration},
                      seed, dataset=dataset)


# --------------------------------------------------------------------------- #
# Manifest status reporting
# --------------------------------------------------------------------------- #
def describe_split(protocol: BenchmarkProtocol, dataset: str, split: str) -> dict:
    """Machine-readable status of one split; never calls a plan 'frozen'."""
    plan = protocol.plan(dataset, split)
    status = protocol.status(dataset, split)
    manifest = protocol.manifest_path(dataset, split)
    present = manifest.is_file()
    return {
        "dataset": dataset,
        "split": split,
        "status": status,
        "manifest_present": present,
        "manifest_path": str(manifest.relative_to(ROOT)) if manifest.is_relative_to(ROOT) else str(manifest),
        "planned_count": plan.count,
        "materialised_count": None,
        "method": plan.method,
        "upstream_split": plan.upstream_split,
        "stratified_by": list(plan.stratified_by),
        "overlaps_dev": plan.overlaps_dev,
        "overlaps_test": plan.overlaps_test,
        "blind": plan.blind,
        "historical_use": plan.historical_use,
        "provenance": plan.provenance(),
        "note": "" if present else (
            "not generated: no manifest on disk and no local data available offline; "
            "counts below are protocol targets, not measured sizes"
        ),
    }


def manifest_report(protocol: Optional[BenchmarkProtocol] = None) -> dict:
    """The `benchmark-manifest` payload: per-split reality plus tier arithmetic."""
    protocol = protocol or load_protocol()
    datasets = {}
    for dataset in protocol.dataset_names:
        spec = protocol.datasets[dataset]
        datasets[dataset] = {
            "dataset": spec.name,
            "config": spec.config,
            "revision": spec.revision,
            "source_kind": spec.source_kind,
            "splits": {plan.split: describe_split(protocol, dataset, plan.split)
                       for plan in protocol.plans(dataset)},
        }
    generated = [f"{d}:{s}" for d in protocol.dataset_names for s in
                 (p.split for p in protocol.plans(d)) if protocol.status(d, s) == STATUS_GENERATED]
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": protocol.protocol_version,
        "checksum": {
            "config_sha256": protocol.config_sha256,
            "source_file_sha256": protocol.source_file_sha256,
            "config_path": protocol.config_path,
        },
        "seed": protocol.seed,
        "manifest_dir": protocol.manifest_dir,
        # Reality, stated unambiguously at the top level.
        "manifest_status": "all_generated" if len(generated) == sum(
            len(protocol.plans(d)) for d in protocol.dataset_names) else "not_generated",
        "generated_splits": generated,
        "datasets": datasets,
        "tiers": {name: {"per_benchmark": tier.per_benchmark,
                         "per_benchmark_rows": {d: tier.rows_per_benchmark(d) for d in protocol.dataset_names},
                         "splits": list(tier.splits),
                         "total_rows": tier.total(protocol.dataset_names),
                         "description": tier.description,
                         "status": "runnable" if all(protocol.is_generated(d, s) for d in protocol.dataset_names
                                                     for s in tier.splits) else "blocked_not_generated"}
                  for name, tier in protocol.tiers.items()},
        "aggregate_score": None,
        "aggregate_note": "Four benchmark accuracies are reported separately by design; "
                          "no merged total score is ever produced.",
    }
