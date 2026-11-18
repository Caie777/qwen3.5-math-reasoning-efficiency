"""Load frozen Benchmark Protocol V1 samples from local, revision-pinned files.

This is the bridge between raw upstream datasets (parquet / jsonl living outside
the git repository) and the normalized row shape the task adapters expect:

    {"sample_id": str, "question": str, "answer": str, ...task metadata}

It does two things and nothing else:

1. Read a *frozen manifest* (``data/manifests/benchmark_protocol_v1/<dataset>/<split>.json``)
   and return exactly the rows it names, in manifest order. Row indices in a
   manifest are upstream row indices, so this is a pure lookup - no re-sampling,
   no randomness, no network.
2. Normalize each dataset's own field names into the adapter contract.

Nothing here downloads. A missing data file or manifest raises ``DataUnavailable``
so a caller can never mistake "no data" for "zero accuracy".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from efficient_llm.data.freeze import (
    DATASET_FILES,
    MATH_SUBJECTS,
    FreezeError,
    _read_jsonl,
    _read_parquet,
    datasets_root,
    file_sha256,
)
from efficient_llm.data.loaders import DataUnavailable

# The ACTIVE freeze version follows the protocol (V1.1 today). V1's manifests stay
# on disk as history and are only read when explicitly requested.
FREEZE_VERSION = "benchmark_protocol_v1_1"
LEGACY_FREEZE_VERSIONS = ("benchmark_protocol_v1",)
DEFAULT_MANIFEST_DIR = Path("data/manifests") / FREEZE_VERSION


def manifest_dir(root: Optional[Path] = None) -> Path:
    """Manifest directory; a relative protocol value is resolved against the repo root."""
    from efficient_llm.core.benchmark import ROOT

    if root is not None:
        candidate = Path(root)
        return candidate if candidate.is_absolute() else Path(ROOT) / candidate
    return Path(ROOT) / DEFAULT_MANIFEST_DIR


# --------------------------------------------------------------------------- #
# Normalization: upstream row -> adapter row
# --------------------------------------------------------------------------- #
def _gsm8k_row(index: int, row: Mapping) -> dict:
    return {"sample_id": str(index), "question": row["question"], "answer": row["answer"]}


def _math_row(index: int, row: Mapping) -> dict:
    # MATH solutions embed the final answer in \boxed{...}; the math adapter
    # extracts it itself, so pass the full solution through unchanged.
    return {
        "sample_id": str(index),
        "question": row["problem"],
        "answer": row["solution"],
        "level": row.get("level"),
        "type": row.get("type"),
    }


def _math500_row(index: int, row: Mapping) -> dict:
    return {
        "sample_id": str(index),
        "question": row["problem"],
        "answer": row["answer"],
        "solution": row["solution"],
        "subject": row.get("subject"),
        "level": row.get("level"),
    }


def _svamp_row(index: int, row: Mapping) -> dict:
    # question_concat carries the full natural-language problem (Body + Question).
    question = row.get("question_concat") or f"{row.get('Body', '')} {row.get('Question', '')}".strip()
    return {
        "sample_id": str(index),
        "question": question,
        "answer": str(row["Answer"]),
        "type": row.get("Type"),
        "equation": row.get("Equation"),
        "upstream_id": row.get("ID"),
    }


_ARC_NUMERIC_LABELS = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E",
                       "6": "F", "7": "G", "8": "H", "9": "I", "10": "J"}


def arc_canonical_label(label) -> str:
    """Map an ARC option label to a canonical letter.

    A few ARC-Challenge rows declare their options as ``"1".."4"`` instead of
    ``"A".."D"``. Those rows previously reached the grader with numeric labels
    and raised, dropping 22/1172 rows from the accuracy denominator. Mapping the
    label position to a letter keeps the question, the options and the key
    identical to the official file - only the label spelling is canonicalised.
    """
    text = str(label).strip()
    if text.upper() in _ARC_NUMERIC_LABELS.values():
        return text.upper()
    if text in _ARC_NUMERIC_LABELS:
        return _ARC_NUMERIC_LABELS[text]
    # Last resort: a numeric string maps by position (1-based), else upper-case.
    if text.isdigit() and 1 <= int(text) <= len(_ARC_NUMERIC_LABELS):
        return _ARC_NUMERIC_LABELS[text]
    return text.upper()


def _arc_row(index: int, row: Mapping) -> dict:
    choices = row.get("choices") or {}
    labels = [arc_canonical_label(label) for label in (choices.get("label") or [])]
    # If the declared labels were numeric, re-letter by POSITION so the key
    # `answerKey` still points at the same option body.
    return {
        "sample_id": str(index),
        "question": row["question"],
        "answer": arc_canonical_label(row["answerKey"]),
        "choices": {"label": labels, "text": list(choices.get("text") or [])},
        # Preserve the raw labels for audit: the run record states that a
        # canonicalisation happened, never silently.
        "raw_labels": [str(label) for label in (choices.get("label") or [])],
    }


NORMALIZERS = {
    "gsm8k": _gsm8k_row,
    "math": _math_row,
    "svamp": _svamp_row,
    "arc_challenge": _arc_row,
}


@dataclass(frozen=True)
class MatchedSample:
    """One frozen sample with both its upstream row and its normalized form."""

    dataset: str
    split: str
    sample_id: str
    row_index: int
    upstream: Mapping
    normalized: dict


class FrozenDataset:
    """A frozen split: manifest + the upstream rows it points at."""

    def __init__(self, manifest: Mapping, upstream_rows: Sequence[Mapping], dataset: str,
                 split: str, normalizer):
        self.manifest = dict(manifest)
        self._upstream = upstream_rows
        self.dataset = dataset
        self.split = split
        self._normalizer = normalizer
        self._ids = [str(s["sample_id"]) for s in self.manifest.get("samples") or []]
        self._indices = [int(s["row_index"]) for s in self.manifest.get("samples") or []]

    def __len__(self) -> int:
        return len(self._ids)

    def __iter__(self) -> Iterable[MatchedSample]:
        for sample_id, row_index in zip(self._ids, self._indices):
            upstream = self._upstream[row_index]
            yield MatchedSample(self.dataset, self.split, sample_id, row_index, upstream,
                                self._normalizer(row_index, upstream))

    def normalized_rows(self) -> list[dict]:
        return [sample.normalized for sample in self]

    def first(self, count: int) -> "FrozenDataset":
        """A deterministic prefix (the smoke tier is a prefix, never a resample)."""
        if type(count) is not int or count < 0:
            raise ValueError("count must be a non-negative integer")
        trimmed = dict(self.manifest)
        trimmed["samples"] = (self.manifest.get("samples") or [])[:count]
        return FrozenDataset(trimmed, self._upstream, self.dataset, self.split, self._normalizer)

    def explain(self) -> dict:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "count": len(self),
            "manifest_content_sha256": self.manifest.get("content_sha256"),
            "provenance": self.manifest.get("provenance"),
            "selection_rule": self.manifest.get("selection_rule"),
        }


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise DataUnavailable(
            f"frozen manifest missing: {path}\n"
            f"Benchmark Protocol V1 manifests are generated by `python3 -m efficient_llm.cli "
            f"benchmark-freeze`; a run must not invent a split on the fly"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen(dataset: str, split: str, *, root: Optional[Path] = None,
                manifests: Optional[Path] = None) -> FrozenDataset:
    """Load one frozen split from local files (offline, manifest-driven)."""
    if dataset not in NORMALIZERS:
        raise DataUnavailable(f"unknown dataset {dataset!r}; expected {sorted(NORMALIZERS)}")
    data_root = Path(root) if root else datasets_root()
    manifest_path = Path(manifest_dir(manifests)) / dataset / f"{split}.json"
    manifest = _read_manifest(manifest_path)

    upstream = _upstream_rows_for(dataset, split, data_root)
    normalizer = NORMALIZERS[dataset]
    highest = max((int(s["row_index"]) for s in manifest.get("samples") or []), default=-1)
    if highest >= len(upstream):
        raise DataUnavailable(
            f"{dataset}:{split} manifest names row {highest} but the local file has only "
            f"{len(upstream)} rows; the data file changed after the split was frozen"
        )
    return FrozenDataset(manifest, upstream, dataset, split, normalizer)


def _upstream_rows_for(dataset: str, split: str, data_root: Path) -> list[dict]:
    """Read the exact upstream row space a split's indices refer to."""
    if dataset == "gsm8k":
        name = "train" if split in ("train", "dev") else "test"
        return _read_parquet(_need(data_root / "gsm8k" / DATASET_FILES["gsm8k"][name]))

    if dataset == "math":
        if split in ("train", "dev"):
            rows: list[dict] = []
            for subject in MATH_SUBJECTS:
                subject_rows = _read_parquet(
                    _need(data_root / "math" / subject / "train-00000-of-00001.parquet"))
                for row in subject_rows:
                    row.setdefault("type", subject)
                    row["type"] = row.get("type") or subject
                rows.extend(subject_rows)
            return rows
        return _read_jsonl(_need(data_root / "math500" / DATASET_FILES["math500"]["test"]))

    if dataset == "svamp":
        return (_read_parquet(_need(data_root / "svamp" / DATASET_FILES["svamp"]["train"]))
                + _read_parquet(_need(data_root / "svamp" / DATASET_FILES["svamp"]["test"])))

    if dataset == "arc_challenge":
        name = "validation" if split == "dev" else "test"
        return _read_parquet(_need(data_root / "arc-challenge" / DATASET_FILES["arc_challenge"][name]))

    raise DataUnavailable(f"no local row space defined for {dataset!r}")


def _need(path: Path) -> Path:
    if not Path(path).is_file():
        raise DataUnavailable(f"missing local data file: {path}")
    return Path(path)


def load_tier(tier: str, *, root: Optional[Path] = None,
              manifests: Optional[Path] = None) -> dict:
    """Resolve a named tier into frozen datasets.

    smoke    : a deterministic 6-row prefix of each dev split
    standard : the full 128-row dev split of each benchmark
    full     : gsm8k Test(1319) + math MATH-500(500) + svamp held-out(872) + arc Test(1172)
    """
    plans = {
        "smoke": [(name, "dev", 6) for name in ("gsm8k", "math", "svamp", "arc_challenge")],
        "standard": [(name, "dev", None) for name in ("gsm8k", "math", "svamp", "arc_challenge")],
        "full": [("gsm8k", "test", None), ("math", "test", None),
                 ("svamp", "test", None), ("arc_challenge", "test", None)],
    }
    if tier not in plans:
        raise DataUnavailable(f"unknown tier {tier!r}; expected {sorted(plans)}")
    out = {}
    for dataset, split, limit in plans[tier]:
        frozen = load_frozen(dataset, split, root=root, manifests=manifests)
        out[dataset] = frozen if limit is None else frozen.first(limit)
    return out


def describe_frozen(root: Optional[Path] = None, manifests: Optional[Path] = None) -> dict:
    """A JSON-safe inventory of every frozen split on disk (no data loading)."""
    base = Path(manifest_dir(manifests))
    report: dict[str, dict] = {}
    for dataset in ("gsm8k", "math", "svamp", "arc_challenge"):
        for split in ("train", "dev", "test"):
            path = base / dataset / f"{split}.json"
            if not path.is_file():
                continue
            manifest = json.loads(path.read_text(encoding="utf-8"))
            report.setdefault(dataset, {})[split] = {
                "count": manifest.get("count"),
                "content_sha256": manifest.get("content_sha256"),
                "manifest_sha256": file_sha256(path),
                "provenance": manifest.get("provenance"),
                "selection_rule": manifest.get("selection_rule"),
            }
    return report
