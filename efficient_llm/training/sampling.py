"""Prefix-stable GSM8K TRAIN-only sampling with an independent fixed tail dev pool.

No dataset downloads, model/framework imports, file writes or global RNG changes.
The permutation depends on seed and full dataset length, not requested counts.
"""
import hashlib
import json

import numpy as np


def _hash(value, *, compact=False):
    kwargs = {"ensure_ascii": False, "sort_keys": True, "allow_nan": False}
    if compact:
        kwargs["separators"] = (",", ":")
    return hashlib.sha256(json.dumps(value, **kwargs).encode("utf-8")).hexdigest()


def ordered_id_sha256(ids):
    """Exact bytes are compact UTF-8 JSON list, e.g. [1,2] -> b'[1,2]'."""
    return _hash(list(ids), compact=True)


def subset_identity(rows):
    """Same content hash as historical tara_prepare.subset_identity, no extras.

    In particular default JSON separators (including spaces) are intentional for
    compatibility. Fingerprints/seed are separate metadata, not hashed into rows.
    """
    canonical = [{"sample_id": row["sample_id"], "question": row["question"], "answer": row["answer"]}
                 for row in rows]
    ids = [row["sample_id"] for row in canonical]
    return {"sample_ids": ids, "content_sha256": _hash(canonical), "ordered_id_sha256": ordered_id_sha256(ids)}


def validate_sampling_identity(samples, expected):
    """Fail closed on a frozen config's identity; never rebind it silently.

    Callers still use sample_train_dev, not a second sampler or an ID selector.
    Expected keys may include exact ordered IDs as well as content/pool hashes.
    """
    if expected is None:
        return
    if not isinstance(expected, dict) or not expected:
        raise ValueError("sampling_identity must be a nonempty object")
    manifest = samples["manifest"]
    drift = [key for key, value in expected.items()
             if key not in manifest or manifest[key] != value]
    if drift:
        raise ValueError(f"Frozen sampling_identity mismatch: {', '.join(sorted(drift))}")


def _count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def sample_train_dev(rows, *, seed=3407, train_samples=256, dev_samples=64,
                     calibration_samples=32, dev_pool_size=1024, split="train",
                     dataset_fingerprint=None):
    """Return train_rows/dev_rows/calibration_rows plus a JSON-only manifest.

    Raw full TRAIN rows lacking sample_id receive their original positional ID;
    partial/mixed missing IDs, duplicate IDs, and non-string content fail closed.
    Supplied IDs are retained and remain distinct from positional permutation
    indices. Output rows are new dictionaries; caller data is never modified.

    Pool definition: p = np.random.default_rng(seed).permutation(N), train_pool
    = p[:-dev_pool_size], dev_pool = p[-dev_pool_size:]. Selections are prefixes
    of the respective pools. Calibration is a prefix of selected train rows.
    Changing requested counts cannot change pools or leak calibration into dev.
    Bounds are strict: never silently truncate.
    """
    if split != "train":
        raise ValueError("Sampling is GSM8K TRAIN only; no test split access")
    actual_split = getattr(rows, "split", None)
    if actual_split is not None and str(actual_split) != "train":
        raise ValueError("Dataset split metadata is not train")
    _count(seed, "seed")
    _count(train_samples, "train_samples", 1)
    _count(dev_samples, "dev_samples")
    _count(calibration_samples, "calibration_samples")
    _count(dev_pool_size, "dev_pool_size", 1)
    if calibration_samples > train_samples:
        raise ValueError("calibration_samples must not exceed selected train_samples")
    original = list(rows)
    n = len(original)
    if dev_pool_size >= n:
        raise ValueError("Fixed dev pool leaves no training pool")
    if train_samples > n - dev_pool_size or dev_samples > dev_pool_size:
        raise ValueError("Requested sample count exceeds its fixed pool; truncation is forbidden")
    if any(not isinstance(row, dict) for row in original):
        raise ValueError("Dataset rows must be dictionaries")
    has_ids = ["sample_id" in row for row in original]
    ids_supplied = all(has_ids)
    if any(has_ids) and not ids_supplied:
        raise ValueError("Dataset has mixed missing sample IDs")
    normalized = []
    for index, row in enumerate(original):
        sample_id = row["sample_id"] if ids_supplied else index
        if (type(sample_id) is not int or sample_id < 0
                or not isinstance(row.get("question"), str) or not isinstance(row.get("answer"), str)):
            raise ValueError("Rows require nonnegative integer IDs and question/answer strings")
        normalized.append({**row, "sample_id": sample_id})
    if len({row["sample_id"] for row in normalized}) != n:
        raise ValueError("Dataset sample IDs must be unique")
    fingerprint = dataset_fingerprint if dataset_fingerprint is not None else getattr(rows, "_fingerprint", None)
    if fingerprint is not None and (not isinstance(fingerprint, str) or not fingerprint):
        raise ValueError("dataset_fingerprint must be a nonempty string or null")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    boundary = n - dev_pool_size
    train_indices, dev_indices = permutation[:boundary], permutation[boundary:]
    train = [dict(normalized[int(i)]) for i in train_indices[:train_samples]]
    dev = [dict(normalized[int(i)]) for i in dev_indices[:dev_samples]]
    calibration = [dict(row) for row in train[:calibration_samples]]
    train_ids, dev_ids, cal_ids = [subset_identity(selected) for selected in (train, dev, calibration)]
    if (set(train_ids["sample_ids"]) & set(dev_ids["sample_ids"])
            or cal_ids["sample_ids"] != train_ids["sample_ids"][:calibration_samples]):
        raise AssertionError("Internal prefix/disjointness invariant failed")
    dataset_identity = subset_identity(normalized)
    manifest = {
        "schema_version": 1, "dataset": "openai/gsm8k", "dataset_config": "main", "split": "train",
        "sampling_seed": seed, "seed": seed,  # seed is the legacy sampling-seed alias.
        "numpy_version": np.__version__, "permutation_algorithm": "numpy.default_rng(seed).permutation(N)",
        "bit_generator": type(rng.bit_generator).__name__, "dataset_size": n, "dataset_fingerprint": fingerprint,
        "dataset_fingerprint_source": "caller/HF Dataset metadata" if fingerprint is not None else "not supplied; ordered content SHA256 recorded instead",
        "dataset_content_sha256": dataset_identity["content_sha256"],
        "dataset_ordered_id_sha256": dataset_identity["ordered_id_sha256"],
        "permutation_sha256": hashlib.sha256(permutation.astype("<u8", copy=False).tobytes()).hexdigest(),
        "pool_policy": "fixed permutation tail for dev; training is prefix before tail; requested counts never move pool boundary",
        "dev_pool_size": dev_pool_size, "train_pool_size": boundary, "train_pool_end_index": boundary,
        "train_pool_sample_ids": [normalized[int(i)]["sample_id"] for i in train_indices],
        "dev_pool_sample_ids": [normalized[int(i)]["sample_id"] for i in dev_indices],
        "train_samples": train_samples, "dev_samples": dev_samples, "calibration_samples": calibration_samples,
        "train_identity": train_ids, "dev_identity": dev_ids, "calibration_identity": cal_ids,
        "train_sample_ids": train_ids["sample_ids"], "dev_sample_ids": dev_ids["sample_ids"],
        "calibration_ids": cal_ids["sample_ids"],
        "train_content_sha256": train_ids["content_sha256"], "dev_content_sha256": dev_ids["content_sha256"],
        "calibration_content_sha256": cal_ids["content_sha256"],
        "train_dev_disjoint": True, "calibration_is_train_prefix": True,
        "calibration_dev_disjoint": True}
    return {"train_rows": train, "dev_rows": dev, "calibration_rows": calibration, "manifest": manifest}
