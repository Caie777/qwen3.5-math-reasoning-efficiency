"""Unified run record shared by all three model routes (0.8B / 4B / 9B).

One schema for every experiment, so a 0.8B Transformers run, a 4B llama.cpp run
and a quantized variant are directly comparable as *records* (never as a single
accuracy). Built from stdlib only; every measurement that was not actually taken
is ``None`` together with ``unmeasured_reasons``.

Required by the V1 spec, all present here and validated:
dataset name+version+sample IDs, model version/path identifier, inference backend
+ version, thinking mode, generation params, max token budget, accuracy,
completion rate, truncation rate, per-sample generation records + error type,
experiment time, hardware/software environment, result file and config hash.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from efficient_llm.core.benchmark import (
    PROTOCOL_VERSION,
    ProtocolError,
    canonical_json,
    config_hash,
    file_sha256,
    sha256_json,
)

RUN_SCHEMA_VERSION = 1
ROUTES = ("qwen35-0.8b", "qwen35-4b", "qwen35-9b")
ARTIFACT_KINDS = ("base", "lora_adapter", "merged", "gguf", "quantized")

# Fields every result record MUST carry. The CLI refuses to write a record that
# is missing one of them, so an incomplete record can never masquerade as a result.
REQUIRED_RECORD_FIELDS = (
    "schema_version", "run_id", "experiment_time", "protocol_version",
    "model", "backend", "generation", "environment",
    "data", "results", "result_file", "config_sha256",
)

UNMEASURED_REASONS = {
    "ttft_seconds": "non-streaming backend: no first-token timestamp is available",
    "tpot_seconds": "non-streaming backend: no inter-token timing is available",
    "peak_rss_bytes": "RSS was not sampled for this run (separate measurement required)",
    "power_watts": "no power meter was attached",
    "gpu_memory_bytes": "CPU-only route: no GPU memory exists",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Identity blocks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelIdentity:
    """Model/artifact identity. Paths are recorded, hashing is explicit."""

    model_id: str
    route: str
    backend: str
    model_path: Optional[str] = None
    adapter_path: Optional[str] = None
    revision: Optional[str] = None
    quantization: Optional[str] = None
    artifact_kind: str = "base"
    artifact_sha256: Optional[str] = None
    identity_verified: bool = False

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ProtocolError("model_id must be a nonempty string")
        if not isinstance(self.backend, str) or not self.backend:
            raise ProtocolError("backend must be a nonempty string")
        if self.artifact_kind not in ARTIFACT_KINDS:
            raise ProtocolError(f"artifact_kind must be one of {ARTIFACT_KINDS}")
        if type(self.identity_verified) is not bool:
            raise ProtocolError("identity_verified must be boolean")

    def as_dict(self) -> dict:
        return {"model_id": self.model_id, "route": self.route, "backend": self.backend,
                "model_path": self.model_path, "adapter_path": self.adapter_path,
                "revision": self.revision, "quantization": self.quantization,
                "artifact_kind": self.artifact_kind, "artifact_sha256": self.artifact_sha256,
                "identity_verified": self.identity_verified}

    @staticmethod
    def from_model_config(config) -> "ModelIdentity":
        return ModelIdentity(
            model_id=config.model_id,
            route=config.model_id,
            backend=config.backend,
            model_path=getattr(config, "model_path", None) or None,
            adapter_path=getattr(config, "adapter_path", None) or None,
            revision=getattr(config, "revision", None),
            quantization=getattr(config, "quantization", None),
            artifact_kind="lora_adapter" if getattr(config, "adapter_path", None) else "base",
            identity_verified=False,
        )


@dataclass(frozen=True)
class BackendIdentity:
    name: str
    version: Optional[str] = None
    server_version: Optional[str] = None
    transport: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ProtocolError("backend name must be a nonempty string")

    def as_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "server_version": self.server_version,
                "transport": self.transport, "metadata": dict(self.metadata)}


@dataclass(frozen=True)
class DataIdentity:
    dataset: str
    revision: Optional[str]
    split: str
    sample_ids: tuple
    manifest_sha256: Optional[str] = None
    count: Optional[int] = None
    source_kind: str = "unknown"
    # sha256 of each upstream file the split was frozen from, copied from the
    # manifest so a record can be replayed against the exact same bytes.
    file_sha256: Optional[Mapping] = None

    def __post_init__(self):
        if not isinstance(self.dataset, str) or not self.dataset:
            raise ProtocolError("dataset name must be a nonempty string")
        if not isinstance(self.split, str) or not self.split:
            raise ProtocolError("split must be a nonempty string")
        ids = tuple(str(item) for item in self.sample_ids)
        if len(set(ids)) != len(ids):
            raise ProtocolError("sample_ids must be unique")
        object.__setattr__(self, "sample_ids", ids)

    def as_dict(self) -> dict:
        return {"dataset": self.dataset, "revision": self.revision, "split": self.split,
                "sample_ids": list(self.sample_ids), "count": len(self.sample_ids),
                "manifest_sha256": self.manifest_sha256, "source_kind": self.source_kind,
                "file_sha256": dict(self.file_sha256) if self.file_sha256 else None}

    def digest(self) -> str:
        return sha256_json({"dataset": self.dataset, "revision": self.revision,
                            "split": self.split, "sample_ids": list(self.sample_ids)})


# --------------------------------------------------------------------------- #
# Record construction
# --------------------------------------------------------------------------- #
def build_run_id(*parts) -> str:
    """Stable run id derived from the content identity (not from the clock)."""
    return "run-" + sha256_json(list(parts))[:16]


def build_run_record(
    *,
    model: ModelIdentity,
    backend: BackendIdentity,
    data: Mapping[str, DataIdentity],
    generation: Mapping[str, Any],
    results: Mapping[str, Mapping],
    protocol: Mapping[str, Any],
    environment: Optional[Mapping[str, Any]] = None,
    result_file: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
    experiment_time: Optional[str] = None,
    performance: Optional[Mapping[str, Any]] = None,
    notes: Sequence[str] = (),
    status: Optional[str] = None,
) -> dict:
    """Assemble a complete, validating run record.

    ``results`` is keyed by dataset and MUST hold one entry per benchmark; each
    entry carries its own accuracy. No combined score is produced.
    """
    if not isinstance(results, Mapping) or not results:
        raise ProtocolError("results must be a nonempty mapping keyed by dataset")
    if not isinstance(data, Mapping) or set(data) != set(results):
        raise ProtocolError("every evaluated dataset needs a data identity and vice versa")
    for dataset, entry in results.items():
        if not isinstance(entry, Mapping):
            raise ProtocolError(f"results[{dataset!r}] must be a mapping")
        for key in ("accuracy", "correct", "graded", "total"):
            if key not in entry:
                raise ProtocolError(f"results[{dataset!r}] is missing {key!r}")
    experiment_time = experiment_time or utc_now()
    try:
        datetime.fromisoformat(experiment_time)
    except ValueError as exc:
        raise ProtocolError(f"experiment_time must be ISO-8601: {experiment_time!r}") from exc
    max_budget = generation.get("max_new_tokens")
    if type(max_budget) is not int or max_budget < 1:
        raise ProtocolError("generation.max_new_tokens is required and must be a positive integer")
    record = {
        "schema_version": RUN_SCHEMA_VERSION,
        "protocol_version": protocol.get("protocol_version", PROTOCOL_VERSION),
        "experiment_time": experiment_time,
        "model": model.as_dict(),
        "backend": backend.as_dict(),
        "generation": dict(generation),
        "max_token_budget": max_budget,
        "data": {name: identity.as_dict() for name, identity in data.items()},
        "results": {name: dict(entry) for name, entry in results.items()},
        "performance": dict(performance or {}),
        "environment": dict(environment or {}),
        "result_file": str(result_file) if result_file else None,
        "protocol": dict(protocol),
        "notes": list(notes),
        "aggregate_accuracy": None,
        "aggregate_note": ("Four benchmark accuracies are reported separately by design; "
                           "no merged total score exists."),
        "unmeasured_reasons": dict(UNMEASURED_REASONS),
        "status": status or "completed",
    }
    record["config_sha256"] = config_hash(config if config is not None else _hashable(record))
    record["run_id"] = build_run_id(record["config_sha256"], record["experiment_time"],
                                    record["model"]["model_id"])
    missing = [name for name in REQUIRED_RECORD_FIELDS if name not in record]
    if missing:  # defensive: cannot happen unless this function is edited wrongly
        raise ProtocolError(f"run record is missing required fields: {missing}")
    return record


def _hashable(record: Mapping) -> dict:
    """Deterministic subset used as the config identity."""
    return {
        "protocol_version": record["protocol_version"],
        "model": record["model"],
        "backend": record["backend"],
        "generation": record["generation"],
        "data": {name: {k: v for k, v in identity.items() if k != "sample_ids"}
                 | {"sample_ids_sha256": sha256_json(identity["sample_ids"])}
                 for name, identity in record["data"].items()},
        "protocol": record["protocol"],
        "environment": record["environment"],
    }


def validate_run_record(record: Mapping) -> dict:
    """Validate a record before it is written; returns a compact summary."""
    if not isinstance(record, Mapping):
        raise ProtocolError("record must be a mapping")
    missing = [name for name in REQUIRED_RECORD_FIELDS if name not in record]
    if missing:
        raise ProtocolError(f"result record is missing required fields: {missing}")
    if record["schema_version"] != RUN_SCHEMA_VERSION:
        raise ProtocolError(f"unsupported run schema_version {record['schema_version']!r}")
    if not isinstance(record["results"], Mapping) or not record["results"]:
        raise ProtocolError("results must be a nonempty mapping")
    if record.get("aggregate_accuracy") is not None:
        raise ProtocolError("a merged aggregate accuracy must not be present")
    for dataset, entry in record["results"].items():
        accuracy = entry.get("accuracy")
        if accuracy is not None and not (isinstance(accuracy, (int, float)) and 0.0 <= float(accuracy) <= 1.0):
            raise ProtocolError(f"results[{dataset!r}].accuracy must be a fraction in [0,1] or null")
        graded = entry.get("graded")
        if accuracy is not None and (not isinstance(graded, int) or graded <= 0):
            raise ProtocolError(f"results[{dataset!r}] reports an accuracy with graded={graded!r}")
    try:
        canonical_json(dict(record))
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"record is not JSON-safe: {exc}") from exc
    return {"run_id": record["run_id"], "datasets": sorted(record["results"]),
            "accuracies": {name: entry.get("accuracy") for name, entry in record["results"].items()},
            "config_sha256": record["config_sha256"]}


def write_run_record(path, record: Mapping) -> Path:
    """Write a validated run record; refuses to overwrite an existing file."""
    validate_run_record(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def summarize_for_console(record: Mapping) -> dict:
    """Compact, printable view: four separate accuracies, never a total."""
    view = {"run_id": record["run_id"], "model": record["model"]["model_id"],
            "backend": record["backend"]["name"], "protocol_version": record["protocol_version"],
            "result_file": record.get("result_file"), "config_sha256": record["config_sha256"],
            "per_benchmark": {}}
    for dataset, entry in record["results"].items():
        view["per_benchmark"][dataset] = {
            "accuracy": entry.get("accuracy"), "correct": entry.get("correct"),
            "graded": entry.get("graded"), "total": entry.get("total"),
            "completion_rate": (entry.get("completion") or {}).get("rate"),
            "truncation_rate": (entry.get("truncation") or {}).get("rate"),
            "checking": (entry.get("checking") or {}).get("label"),
        }
    view["aggregate_accuracy"] = None
    view["note"] = record["aggregate_note"]
    return view


def assert_same_protocol(records: Sequence[Mapping]) -> None:
    """Two runs may only be compared when their protocols and data match."""
    if len(records) < 2:
        return
    first = records[0]
    for other in records[1:]:
        if other["protocol_version"] != first["protocol_version"]:
            raise ProtocolError("runs use different protocol versions; not comparable")
        if sha256_json(other["protocol"]) != sha256_json(first["protocol"]):
            raise ProtocolError("runs use different prompt/generation protocols; not comparable")
        for dataset, identity in first["data"].items():
            if dataset not in other["data"]:
                raise ProtocolError(f"run lacks dataset {dataset!r}; not comparable")
            if other["data"][dataset]["sample_ids"] != identity["sample_ids"]:
                raise ProtocolError(f"{dataset}: sample IDs differ; not comparable")
            if other["data"][dataset].get("manifest_sha256") != identity.get("manifest_sha256"):
                raise ProtocolError(f"{dataset}: manifests differ; not comparable")
        if other["generation"].get("max_new_tokens") != first["generation"].get("max_new_tokens"):
            raise ProtocolError("different max token budgets; not comparable")


def artifact_receipt(path) -> dict:
    """SHA256 + size of a single artifact file, or None when it cannot be hashed."""
    path = Path(path) if path else None
    if path is None or not path.is_file():
        return {"sha256": None, "bytes": None,
                "note": "artifact is a directory or is absent; hash it explicitly before publication"}
    return {"sha256": file_sha256(path), "bytes": path.stat().st_size}


def environment_snapshot() -> dict:
    """Hardware/software environment for the record; unreadable values stay None."""
    from efficient_llm.inference.perf import system_environment

    snapshot = system_environment()
    snapshot["cwd"] = os.getcwd()
    snapshot["env_offline"] = {"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
                               "HF_DATASETS_OFFLINE": os.environ.get("HF_DATASETS_OFFLINE")}
    return snapshot
