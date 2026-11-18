"""Split manifests: the frozen, re-derivable record of WHICH rows a split contains.

A manifest is written only from real data. Until one exists, a split is
``not_generated`` and nothing else may describe it as frozen.

Fields per sample: stable sample id, upstream row index, upstream dataset
identity, plus a per-split-content digest. Nothing here stores question text,
so a manifest is small, diff-able and free of dataset-license surprises.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from efficient_llm.core.benchmark import (
    PROTOCOL_VERSION,
    STATUS_GENERATED,
    ProtocolError,
    canonical_json,
    config_hash,
    file_sha256,
    sha256_json,
)

MANIFEST_SCHEMA_VERSION = 1
SAMPLE_ID_RULE = {
    "rule": "sample_id is the upstream dataset's natural row index within its upstream split, read as a string.",
    "stability": "Row indices of a pinned dataset revision do not change; the revision is recorded in the manifest.",
    "note": "IDs are never re-generated from a random draw at evaluation time.",
}


class ManifestError(ValueError):
    """A manifest that does not match its protocol; never silently repaired."""


@dataclass(frozen=True)
class SampleRef:
    sample_id: str
    row_index: int

    def __post_init__(self):
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ManifestError("sample_id must be a nonempty string")
        if type(self.row_index) is not int or self.row_index < 0:
            raise ManifestError("row_index must be a non-negative integer")

    def as_dict(self) -> dict:
        return {"sample_id": self.sample_id, "row_index": self.row_index}


def _coerce_refs(rows: Sequence) -> list[SampleRef]:
    refs = []
    for row in rows:
        if isinstance(row, SampleRef):
            refs.append(row)
        elif type(row) is int:
            refs.append(SampleRef(str(row), row))
        elif isinstance(row, Mapping) and "sample_id" in row and "row_index" in row:
            refs.append(SampleRef(str(row["sample_id"]), int(row["row_index"])))
        else:
            raise ManifestError(f"cannot interpret {row!r} as a sample reference")
    seen = set()
    for ref in refs:
        if ref.sample_id in seen:
            raise ManifestError(f"duplicate sample_id {ref.sample_id!r} in one split")
        seen.add(ref.sample_id)
    return refs


def build_split_manifest(
    *,
    dataset: str,
    split: str,
    dataset_identity: Mapping[str, Any],
    seed: int,
    selection_rule: Mapping[str, Any],
    samples: Sequence,
    upstream_row_count: Optional[int] = None,
    protocol_version: str = PROTOCOL_VERSION,
    provenance: str = "",
) -> dict:
    """Build a manifest object for one split (pure; writes nothing)."""
    refs = _coerce_refs(samples)
    if not refs:
        raise ManifestError(f"{dataset}:{split} would be an empty manifest")
    body = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "protocol_version": protocol_version,
        "dataset": dataset,
        "split": split,
        "status": STATUS_GENERATED,
        "dataset_identity": dict(dataset_identity),
        "seed": seed,
        "selection_rule": dict(selection_rule),
        "sample_id_rule": dict(SAMPLE_ID_RULE),
        "upstream_row_count": upstream_row_count,
        "count": len(refs),
        "samples": [ref.as_dict() for ref in refs],
        "provenance": provenance,
    }
    body["content_sha256"] = sha256_json({"dataset_identity": body["dataset_identity"],
                                          "seed": seed,
                                          "selection_rule": body["selection_rule"],
                                          "samples": body["samples"]})
    return body


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    return sha256_json(dict(manifest))


def validate_manifest(manifest: Mapping[str, Any], *, expected: Optional[Mapping[str, Any]] = None) -> dict:
    """Structural + consistency validation. Returns a small report, raises on failure."""
    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest must be a JSON object")
    required = {"schema_version", "protocol_version", "dataset", "split", "status",
                "dataset_identity", "seed", "selection_rule", "count", "samples", "content_sha256"}
    missing = required - set(manifest)
    if missing:
        raise ManifestError(f"manifest is missing {sorted(missing)}")
    if manifest["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(f"unsupported manifest schema_version {manifest['schema_version']!r}")
    if manifest["status"] != STATUS_GENERATED:
        raise ManifestError(f"manifest status is {manifest['status']!r}, expected 'generated'")
    samples = manifest["samples"]
    if not isinstance(samples, list) or not samples:
        raise ManifestError("manifest samples must be a nonempty list")
    refs = _coerce_refs(samples)
    if manifest["count"] != len(refs):
        raise ManifestError(f"count {manifest['count']} != {len(refs)} samples")
    _check_file_hashes(manifest["dataset_identity"])
    body = {"dataset_identity": manifest["dataset_identity"], "seed": manifest["seed"],
            "selection_rule": manifest["selection_rule"], "samples": manifest["samples"]}
    if sha256_json(body) != manifest["content_sha256"]:
        raise ManifestError("manifest content_sha256 does not match its own content")
    if expected:
        for key in ("dataset", "split"):
            if key in expected and expected[key] != manifest[key]:
                raise ManifestError(f"manifest {key} {manifest[key]!r} != expected {expected[key]!r}")
        identity = expected.get("dataset_identity")
        if identity is not None:
            for key in ("name", "config", "revision"):
                if key in identity and identity[key] != (manifest["dataset_identity"] or {}).get(key):
                    raise ManifestError(
                        f"manifest was built from {key}={manifest['dataset_identity'].get(key)!r} "
                        f"but the protocol pins {identity[key]!r}; refusing to mix dataset revisions"
                    )
        if "seed" in expected and expected["seed"] != manifest["seed"]:
            raise ManifestError(f"manifest seed {manifest['seed']!r} != protocol seed {expected['seed']!r}")
    return {"dataset": manifest["dataset"], "split": manifest["split"], "count": len(refs),
            "content_sha256": manifest["content_sha256"], "digest": manifest_digest(manifest)}


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _check_file_hashes(identity: Mapping[str, Any]) -> None:
    """Every recorded file hash must be a real 64-hex SHA256.

    This is what catches a manifest whose `file_sha256` is a stringified Python
    dict instead of a hash (the previous MATH-500 defect): the identity would
    look populated while being unverifiable.
    """
    hashes = (identity or {}).get("file_sha256")
    if hashes is None:
        return
    if not isinstance(hashes, Mapping) or not hashes:
        raise ManifestError("dataset_identity.file_sha256 must be a nonempty object")
    for name, digest in hashes.items():
        if not isinstance(digest, str) or not _HEX64.match(digest):
            raise ManifestError(
                f"dataset_identity.file_sha256[{name!r}] is not a 64-char lowercase hex SHA256: "
                f"{str(digest)[:60]!r}"
            )


def write_manifest(path, manifest: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    """Write a manifest; refuses to overwrite an existing one by default."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    validate_manifest(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json(dict(manifest))
    path.write_text(text + "\n", encoding="utf-8")
    return path


def read_manifest(path) -> dict:
    """Read and validate a manifest JSON file."""
    import json

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(value)
    return value


def manifest_ids(manifest: Mapping[str, Any]) -> list[str]:
    return [str(row["sample_id"]) for row in manifest["samples"]]


def manifest_row_indices(manifest: Mapping[str, Any]) -> list[int]:
    return [int(row["row_index"]) for row in manifest["samples"]]


def assert_manifest_disjoint(a: Mapping[str, Any], b: Mapping[str, Any]) -> None:
    """Hard guarantee that two manifests share no sample id (train vs dev)."""
    shared = set(manifest_ids(a)) & set(manifest_ids(b))
    if shared:
        raise ManifestError(
            f"{a['dataset']}:{a['split']} and {b['split']} share {len(shared)} sample ids, "
            f"e.g. {sorted(shared)[:5]}"
        )
