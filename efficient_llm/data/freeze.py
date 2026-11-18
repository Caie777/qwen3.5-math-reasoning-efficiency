"""Freeze Benchmark Protocol V1 sample manifests from local, revision-pinned data.

This module turns the *declared* protocol (``configs/benchmark/v1.json``) into
*concrete, frozen sample ID manifests* on disk. It is the only place that decides
which upstream rows belong to which split, and it does so deterministically:

    manifest = f(dataset identity, seed, declared split plan)

The RNG is seeded from a stable string (``efficient_llm.core.benchmark.selection_seed``),
never from time, so re-running reproduces the same rows byte for byte. A manifest
is written exactly once; re-freezing requires an explicit V2 protocol.

Local data
----------
Real datasets live OUTSIDE the git repository (``/home/caie/datasets/...`` by
default, overridable with ``$QWEN35_DATASETS``). They are read as pinned parquet /
jsonl files with verified SHA256. Nothing here downloads anything: a missing file
is ``DataUnavailable``, never an implicit fetch.

Split semantics (Benchmark Protocol V1)
---------------------------------------
GSM8K         train=256, dev=128 (both carved from the 7473-row Train pool),
              test = the whole official Test (1319).
MATH          train=256, dev=128 carved from the 7500-row Train pool with
              stratification by (type, level); test = MATH-500 (500).
SVAMP         no training rows; dev=128 from the 1000-row pool, and test = the
              remaining 872 (``remainder``), so dev and held-out are disjoint.
ARC-Challenge dev=128 from the official validation split (299 rows);
              test = the whole official Test (1172).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from efficient_llm.core.benchmark import (
    ROOT,
    ProtocolError,
    carve_pool,
    remainder_select,
    seeded_select,
    stratified_select,
)
from efficient_llm.data.manifest import (
    build_split_manifest,
    manifest_digest,
    write_manifest,
)

MANIFEST_SCHEMA_VERSION = 1
FREEZE_VERSION = "benchmark_protocol_v1"

DEFAULT_DATASETS_ROOT = Path("/home/caie/datasets")

# The exact files each dataset needs, relative to its own directory. Every file
# is hashed before use; a changed file is refused rather than silently re-frozen.
DATASET_FILES = {
    "gsm8k": {
        "train": "main/train-00000-of-00001.parquet",
        "test": "main/test-00000-of-00001.parquet",
    },
    "math": {"train": "<subject>/train-00000-of-00001.parquet"},
    "math500": {"test": "test.jsonl"},
    "svamp": {
        "train": "data/train-00000-of-00001.parquet",
        "test": "data/test-00000-of-00001.parquet",
    },
    "arc_challenge": {
        "train": "ARC-Challenge/train-00000-of-00001.parquet",
        "validation": "ARC-Challenge/validation-00000-of-00001.parquet",
        "test": "ARC-Challenge/test-00000-of-00001.parquet",
    },
}

MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


class FreezeError(RuntimeError):
    """A manifest cannot be frozen for a reason the operator must resolve."""


def datasets_root() -> Path:
    """Local dataset root, overridable via $QWEN35_DATASETS (no hardcoded paths)."""
    import os

    return Path(os.environ.get("QWEN35_DATASETS") or DEFAULT_DATASETS_ROOT)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Row loading (local files only; parquet via pyarrow, jsonl via stdlib)
# --------------------------------------------------------------------------- #
def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise FreezeError(
            "reading parquet requires pyarrow; run this tool in the training environment "
            "(or convert the data to JSON first)"
        ) from exc
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    return [{name: table.column(name)[i].as_py() for name in table.column_names}
            for i in range(table.num_rows)]


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FreezeError(
            f"missing local data file: {path}\n"
            f"benchmark data must be downloaded first (see README 'Model and benchmark assets'); "
            f"nothing is downloaded implicitly"
        )
    return path


def load_gsm8k(root: Path) -> dict:
    base = root / "gsm8k"
    train_path = _require(base / DATASET_FILES["gsm8k"]["train"])
    test_path = _require(base / DATASET_FILES["gsm8k"]["test"])
    return {
        "train": _read_parquet(train_path),
        "test": _read_parquet(test_path),
        "files": {"train": str(train_path), "test": str(test_path)},
        "sha256": {"train": file_sha256(train_path), "test": file_sha256(test_path)},
    }


def load_math(root: Path) -> dict:
    """Concatenate the 7 MATH subjects in a fixed order, recording per-file hashes.

    Row order is subject-then-upstream-order, so a row index is a stable function
    of the file layout. Each row gets its subject as ``type`` when upstream omits it.
    """
    base = root / "math"
    rows_by_subject = {}
    sha = {}
    for subject in MATH_SUBJECTS:
        path = _require(base / f"{subject}/train-00000-of-00001.parquet")
        rows = _read_parquet(path)
        for row in rows:
            row.setdefault("type", subject)
            if not row.get("type"):
                row["type"] = subject
        rows_by_subject[subject] = rows
        sha[subject] = file_sha256(path)
    rows = []
    for subject in MATH_SUBJECTS:
        rows.extend(rows_by_subject[subject])
    return {"train": rows, "files": {k: str(base / f"{k}/train-00000-of-00001.parquet")
                                     for k in MATH_SUBJECTS}, "sha256": sha}


MATH500_REPO = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_FILENAME = "test.jsonl"


def load_math500(root: Path) -> dict:
    """Load MATH-500 with its OWN pinned identity.

    MATH-500 is a 500-row subset of MATH Test published as a separate dataset.
    It must never inherit ``EleutherAI/hendrycks_math``'s revision: replaying a
    record against that repo would point at different questions.
    """
    path = _require(root / "math500" / DATASET_FILES["math500"]["test"])
    return {
        "test": _read_jsonl(path),
        "files": {"test": str(path)},
        "sha256": {"test": file_sha256(path)},
        "repo": MATH500_REPO,
        "revision": MATH500_REVISION,
    }


def load_svamp(root: Path) -> dict:
    """Load the OFFICIAL SVAMP splits, keeping train and test distinct.

    SVAMP's official benchmark is ``train(700)`` / ``test(300)``. Concatenating
    them into one 1000-row pool (the previous V1 behaviour) made 606/872 of the
    "test" split official TRAIN rows, so the resulting number was not a SVAMP
    test accuracy and could not be compared with published results.
    """
    base = root / "svamp"
    train_path = _require(base / DATASET_FILES["svamp"]["train"])
    test_path = _require(base / DATASET_FILES["svamp"]["test"])
    return {
        "train": _read_parquet(train_path),
        "test": _read_parquet(test_path),
        "files": {"train": str(train_path), "test": str(test_path)},
        "sha256": {"train": file_sha256(train_path), "test": file_sha256(test_path)},
    }


def load_arc(root: Path) -> dict:
    base = root / "arc-challenge"
    val_path = _require(base / DATASET_FILES["arc_challenge"]["validation"])
    test_path = _require(base / DATASET_FILES["arc_challenge"]["test"])
    return {
        "validation": _read_parquet(val_path),
        "test": _read_parquet(test_path),
        "files": {"validation": str(val_path), "test": str(test_path)},
        "sha256": {"validation": file_sha256(val_path), "test": file_sha256(test_path)},
    }


# --------------------------------------------------------------------------- #
# Manifest construction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FrozenSplit:
    dataset: str
    split: str
    row_indices: tuple
    manifest: Mapping

    @property
    def count(self) -> int:
        return len(self.row_indices)


# Pinned upstream revisions (resolved 2026-11-18, see configs/benchmark/v1.json).
DATASET_REVISIONS = {
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "svamp": "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef",
    "arc_challenge": "210d026faf9955653af8916fad021475a3f00453",
    "math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
}


def _identity(dataset: str, upstream: Mapping, extra: Optional[Mapping] = None) -> dict:
    """Dataset identity for the manifest: revision + file names + hashes.

    ``revision`` comes from the pinned map so a record can always be replayed
    against the exact upstream commit, not just against a local file (V1 left
    it null for everything except MATH-500).
    """
    identity = {"dataset": dataset,
                "revision": upstream.get("revision") or DATASET_REVISIONS.get(dataset)}
    files = {k: Path(str(v)).name for k, v in dict(upstream.get("files") or {}).items()}
    hashes = dict(upstream.get("sha256") or {})
    if files:
        identity["files"] = files
    # Only record hashes we actually have: an empty object would claim an identity
    # that cannot be verified (validate_manifest rejects it on purpose).
    if hashes:
        identity["file_sha256"] = hashes
    if extra:
        identity.update(extra)
    return identity


def freeze_gsm8k(rows: dict, seed: int, protocol_version: str) -> list[FrozenSplit]:
    train = rows["train"]
    # train and dev are carved from ONE permutation so they are disjoint by
    # construction; 256 + 128 = 384 rows of the 7473-row Train pool.
    carve = carve_pool(len(train), {"train": 256, "dev": 128}, seed, dataset="gsm8k")
    identity = _identity("gsm8k", rows)
    out = []
    for split, indices in (("train", carve["train"]), ("dev", carve["dev"])):
        refs = list(indices)
        out.append(FrozenSplit("gsm8k", split, tuple(indices), build_split_manifest(
            dataset="gsm8k", split=split, dataset_identity=identity, seed=seed,
            selection_rule={"method": "pool_carve", "pool_size": len(train),
                            "requested": {"train": 256, "dev": 128},
                            "slice_order": ["train", "dev"]},
            samples=refs, upstream_row_count=len(train),
            protocol_version=protocol_version,
            provenance="GSM8K Train pool, carved into disjoint train(256)/dev(128)")))
    test = rows["test"]
    out.append(FrozenSplit("gsm8k", "test", tuple(range(len(test))), build_split_manifest(
        dataset="gsm8k", split="test", dataset_identity=identity, seed=seed,
        selection_rule={"method": "full", "note": "official Test, historically reused"},
        samples=list(range(len(test))), upstream_row_count=len(test),
        protocol_version=protocol_version,
        provenance="GSM8K official Test (full); NOT a blind test - used by historical 0.8B work")))
    return out


def freeze_math(train_rows: list[dict], math500: dict, rows: dict, seed: int,
                protocol_version: str) -> list[FrozenSplit]:
    """MATH: stratified train(256) + disjoint dev(128) from the Train pool.

    Train is stratified by (type, level) so the subject/difficulty mix is
    representative. Dev is drawn from the SAME seeded permutation and then
    EXCLUDED from the train selection, which keeps the two splits disjoint while
    still letting the train sample stay stratified.
    """
    if isinstance(math500, list):
        # A bare row list carries NO identity; inventing one is exactly the bug
        # that made V1's math:test hash a stringified dict. Require the loader dict.
        raise FreezeError(
            "math500 must be the dict returned by load_math500() so its repo, "
            "revision and real file sha256 are recorded")
    math500_rows = math500["test"]
    if len(train_rows) < 384:
        raise FreezeError(f"math: Train pool has {len(train_rows)} rows, need >= 384")

    # 1. dev is a fixed slice of the pool permutation.
    carve = carve_pool(len(train_rows), {"dev": 128}, seed, dataset="math", order=("dev",))
    dev_indices = sorted(carve["dev"])
    dev_set = set(dev_indices)

    # 2. stratified train is drawn from the rows dev did NOT take.
    remaining = [row for i, row in enumerate(train_rows) if i not in dev_set]
    remaining_indices = [i for i in range(len(train_rows)) if i not in dev_set]
    picked = stratified_select(remaining, 256, seed, stratify_by=("type", "level"),
                              dataset="math")
    train_indices = sorted(remaining_indices[i] for i in picked)
    if set(train_indices) & dev_set:
        raise FreezeError("math: stratified train selection still collided with dev")

    identity = _identity("math", rows, {"subjects": list(MATH_SUBJECTS)})
    out = []
    for split, indices, rule in (
        ("train", train_indices,
         {"method": "stratified_sample", "stratified_by": ["type", "level"], "count": 256,
          "excluded_dev_count": len(dev_set)}),
        ("dev", dev_indices,
         {"method": "pool_carve", "pool_size": len(train_rows),
          "requested": {"dev": 128}, "slice": "dev"}),
    ):
        out.append(FrozenSplit("math", split, tuple(indices), build_split_manifest(
            dataset="math", split=split, dataset_identity=identity, seed=seed,
            selection_rule=rule, samples=list(indices),
            upstream_row_count=len(train_rows), protocol_version=protocol_version,
            provenance=f"MATH Train pool ({len(train_rows)} rows, 7 subjects), split={split}")))

    # The MATH TEAT split's identity comes from the MATH-500 files themselves -
    # NEVER from the MATH train pool's hashes (the previous code stringified that
    # dict into a bogus `file_sha256`).
    m500_identity = {
        "dataset": "math500",
        "repo": math500.get("repo", MATH500_REPO),
        "revision": math500.get("revision", MATH500_REVISION),
        "files": {"test": MATH500_FILENAME},
        "file_sha256": {"test": math500["sha256"]["test"]},
        "note": "MATH-500 is a 500-row subset of MATH Test, not an independent benchmark",
    }
    out.append(FrozenSplit("math", "test", tuple(range(len(math500_rows))), build_split_manifest(
        dataset="math", split="test", dataset_identity=m500_identity, seed=seed,
        selection_rule={"method": "full", "note": "MATH-500 (official subset of MATH Test)"},
        samples=list(range(len(math500_rows))),
        upstream_row_count=len(math500_rows), protocol_version=protocol_version,
        provenance="MATH-500: 500-row test subset, not an independent benchmark")))
    return out


def freeze_svamp(svamp: dict, seed: int, protocol_version: str) -> list[FrozenSplit]:
    """SVAMP official protocol: dev from official train, test = official test.

    ``dev`` is a seeded 128-row sample of the official Train split (700 rows);
    ``test`` is ALL 300 official Test rows, in upstream order. The two are
    disjoint by construction because they are different upstream files.
    """
    train_rows = svamp["train"]
    test_rows = svamp["test"]
    if len(train_rows) < 128:
        raise FreezeError(f"svamp: official train has {len(train_rows)} rows, need >= 128")
    dev = sorted(seeded_select(train_rows, 128, seed, dataset="svamp", tag="dev"))
    identity = _identity("svamp", svamp, {
        "official_train_rows": len(train_rows),
        "official_test_rows": len(test_rows),
        "note": "official SVAMP train/test kept separate; no concatenated pool",
    })
    dev_manifest = build_split_manifest(
        dataset="svamp",
        split="dev",
        dataset_identity=identity,
        seed=seed,
        selection_rule={"method": "seeded_sample", "count": 128, "tag": "dev",
                        "upstream_split": "train"},
        samples=list(dev),
        upstream_row_count=len(train_rows),
        protocol_version=protocol_version,
        provenance=("SVAMP dev(128) sampled from the OFFICIAL Train split (700); "
                    "disjoint from the official Test split"),
    )
    test_manifest = build_split_manifest(
        dataset="svamp",
        split="test",
        dataset_identity=identity,
        seed=seed,
        selection_rule={"method": "full", "upstream_split": "test",
                        "note": "official SVAMP Test, all 300 rows in upstream order"},
        samples=list(range(len(test_rows))),
        upstream_row_count=len(test_rows),
        protocol_version=protocol_version,
        provenance="SVAMP official Test (300) - directly comparable with published SVAMP results",
    )
    return [
        FrozenSplit("svamp", "dev", tuple(dev), dev_manifest),
        FrozenSplit("svamp", "test", tuple(range(len(test_rows))), test_manifest),
    ]


def freeze_arc(arc: dict, seed: int, protocol_version: str) -> list[FrozenSplit]:
    validation = arc["validation"]
    dev = sorted(seeded_select(validation, 128, seed, dataset="arc_challenge", tag="dev"))
    identity = _identity("arc_challenge", arc, {"validation_size": len(validation)})
    dev_manifest = build_split_manifest(
        dataset="arc_challenge",
        split="dev",
        dataset_identity=identity,
        seed=seed,
        selection_rule={"method": "seeded_sample", "count": 128, "tag": "dev",
                        "upstream_split": "validation"},
        samples=list(dev),
        upstream_row_count=len(validation),
        protocol_version=protocol_version,
        provenance="ARC-Challenge dev(128) from official validation (299); no ARC training",
    )
    test = arc["test"]
    test_manifest = build_split_manifest(
        dataset="arc_challenge",
        split="test",
        dataset_identity=identity,
        seed=seed,
        selection_rule={"method": "full", "note": "official Test"},
        samples=list(range(len(test))),
        upstream_row_count=len(test),
        protocol_version=protocol_version,
        provenance="ARC-Challenge official Test (1172), auxiliary degradation check",
    )
    return [
        FrozenSplit("arc_challenge", "dev", tuple(dev), dev_manifest),
        FrozenSplit("arc_challenge", "test", tuple(range(len(test))), test_manifest),
    ]


def check_disjoint(splits: Sequence[FrozenSplit]) -> dict:
    """Verify row-index disjointness only between splits of the SAME upstream file.

    Row indices are only comparable inside one upstream file: GSM8K train/dev
    come from Train while GSM8K test is a different file whose indices are
    unrelated. Comparing them numerically would report a meaningless overlap
    (an earlier version of this function did exactly that). Splits are therefore
    grouped by the upstream pool they were read from, and the per-dataset view is
    assembled from those groups without ever cross-comparing pools.
    """
    grouped: dict[str, dict[str, set]] = {}
    pool_of_split: dict[tuple, list] = {}
    for split in splits:
        pool = _upstream_pool_of(split)
        grouped.setdefault(pool, {})[split.split] = set(split.row_indices)
        pool_of_split.setdefault((split.dataset, split.split), []).append(pool)
    pools = {}
    for pool, parts in sorted(grouped.items()):
        names = sorted(parts)
        overlaps = {}
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                shared = parts[left] & parts[right]
                if shared:
                    overlaps[f"{left}&{right}"] = len(shared)
        pools[pool] = {"splits": {n: len(parts[n]) for n in names}, "overlaps": overlaps}

    datasets: dict[str, dict] = {}
    for split in splits:
        entry = datasets.setdefault(split.dataset, {"splits": {}, "overlaps": {}, "pools": {}})
        entry["splits"][split.split] = split.count
        pool = _upstream_pool_of(split)
        entry["pools"][split.split] = pool
        # Only this dataset's own pools contribute overlaps.
        bad = pools[pool]["overlaps"]
        for key, count in bad.items():
            left, right = key.split("&", 1)
            if split.split in (left, right):
                entry["overlaps"][key] = count
    return {"pools": pools, "datasets": datasets}


def _upstream_pool_of(split: FrozenSplit) -> str:
    """Which upstream row space a split's indices refer to."""
    rule = dict(split.manifest.get("selection_rule") or {})
    upstream = rule.get("upstream_split")
    dataset = split.dataset
    if dataset == "gsm8k":
        return "gsm8k:train_file" if split.split in ("train", "dev") else "gsm8k:test_file"
    if dataset == "math":
        return "math:train_pool" if split.split in ("train", "dev") else "math500:test_file"
    if dataset == "svamp":
        # Official protocol: dev comes from the Train file, test IS the Test file.
        return "svamp:train_file" if split.split == "dev" else "svamp:test_file"
    if dataset == "arc_challenge":
        return "arc:validation" if split.split == "dev" else "arc:test"
    return f"{dataset}:{upstream or 'unknown'}"


def cross_dataset_duplicate_check(loaded: Mapping[str, object], *, limit: int = 40) -> dict:
    """Look for identical question text across datasets (candidate contamination).

    This is a *report*, never an automatic protocol change: a suspected duplicate
    is recorded with evidence and left for the operator to judge.
    """
    def question_of(dataset: str, row: Mapping) -> Optional[str]:
        for key in ("question", "problem", "question_concat", "Body"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None

    buckets: dict[str, set] = {}
    for dataset, rows in loaded.items():
        for index, row in enumerate(rows):
            text = question_of(dataset, row)
            if not text:
                continue
            normalized = " ".join(text.split()).lower()
            if len(normalized) < 20:
                continue
            buckets.setdefault(normalized, set()).add(f"{dataset}:{index}")
    collisions = []
    for text, where in buckets.items():
        datasets = {item.split(":", 1)[0] for item in where}
        if len(datasets) > 1:
            collisions.append({"datasets": sorted(datasets),
                               "count": len(where),
                               "text_head": text[:120]})
    return {"checked": len(buckets), "cross_dataset_collisions": collisions[:limit],
            "collision_total": len(collisions)}


def math500_vs_math_test(math_test_rows: Sequence[Mapping], math500_rows: Sequence[Mapping]) -> dict:
    """Confirm MATH-500 rows are a subset of MATH Test (relation evidence)."""
    def norm(text: str) -> str:
        return " ".join(str(text).split()).lower()

    test_index = {norm(row.get("problem", "")): i for i, row in enumerate(math_test_rows)}
    matched = []
    unmatched = []
    for i, row in enumerate(math500_rows):
        key = norm(row.get("problem", ""))
        if key in test_index:
            matched.append({"math500_index": i, "math_test_index": test_index[key]})
        else:
            unmatched.append(i)
    return {"math_test_rows": len(math_test_rows), "math500_rows": len(math500_rows),
            "matched": len(matched), "unmatched": len(unmatched),
            "unmatched_indices": unmatched[:20], "sample_matches": matched[:5],
            "is_subset": not unmatched}


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def freeze_all(*, out_dir: Optional[Path] = None, seed: int = 3407, root: Optional[Path] = None,
               protocol_version: str = FREEZE_VERSION, overwrite: bool = False) -> dict:
    """Build and write every V1 manifest. Returns a summary report."""
    root = Path(root or datasets_root())
    out_dir = Path(out_dir or (ROOT / "data" / "manifests" / protocol_version))
    gsm = load_gsm8k(root)
    math = load_math(root)
    m500 = load_math500(root)
    sv = load_svamp(root)
    arc = load_arc(root)

    splits: list[FrozenSplit] = []
    splits += freeze_gsm8k(gsm, seed, protocol_version)
    splits += freeze_math(math["train"], m500, math, seed, protocol_version)
    splits += freeze_svamp(sv, seed, protocol_version)
    splits += freeze_arc(arc, seed, protocol_version)

    disjoint = check_disjoint(splits)
    # Row indices are only comparable inside one upstream pool; check_disjoint
    # already groups them that way, so any reported overlap is a genuine violation.
    problems = {}
    for dataset, entry in disjoint["datasets"].items():
        if entry["overlaps"]:
            problems[dataset] = entry["overlaps"]
    if problems:
        raise FreezeError(f"splits are not disjoint within their upstream pools: {problems}")

    # Evidence-only checks (never silently mutate the protocol).
    cross = cross_dataset_duplicate_check({
        "gsm8k_train": gsm["train"], "gsm8k_test": gsm["test"],
        "math_train": math["train"], "math500": m500["test"],
        "svamp": sv["train"] + sv["test"], "arc_test": arc["test"],
    })

    written = []
    for split in splits:
        path = out_dir / split.dataset / f"{split.split}.json"
        body = dict(split.manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not overwrite:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("content_sha256") != body.get("content_sha256"):
                raise FreezeError(
                    f"{path} already exists with different content; V1 manifests are frozen. "
                    f"Create an explicit V2 protocol instead of overwriting")
            written.append({"path": str(path), "status": "unchanged"})
            continue
        write_manifest(path, body, overwrite=True)
        written.append({"path": str(path), "status": "written"})

    summary = {
        "freeze_version": protocol_version,
        "seed": seed,
        "manifest_dir": str(out_dir),
        "datasets_root": str(root),
        "splits": {f"{s.dataset}:{s.split}": {"count": s.count,
                                             "digest": manifest_digest(s.manifest),
                                             "content_sha256": s.manifest["content_sha256"],
                                             "manifest": dict(s.manifest)}
                   for s in splits},
        "disjointness": disjoint,
        "cross_dataset_duplicates": {"checked": cross["checked"],
                                     "collision_total": cross["collision_total"],
                                     "sample": cross["cross_dataset_collisions"][:5]},
        "written": written,
    }
    return summary
