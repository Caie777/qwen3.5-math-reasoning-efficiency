"""Offline-safe benchmark data layer: fixtures, lazy upstream loaders, split manifests.

Everything here is importable with the Python standard library alone. The optional
``datasets`` package (and the network) is touched only inside
:func:`efficient_llm.data.loaders.load_upstream_rows`, which is offline by default
and refuses to download anything unless a caller explicitly opts in.

STABLE PUBLIC API for the quantization route
--------------------------------------------
``build_calibration_pool`` / ``select_calibration_samples`` return a
:class:`~efficient_llm.data.loaders.CalibrationPool` whose ``sample_ids`` tuple is
the calibration set. The pool is carved ONLY from training-pool rows, is versioned
(``CALIBRATION_VERSION``) and is separated from train/dev/test by construction.
``calibration_status()`` reports ``not_generated`` until a pool actually exists.

FROZEN PROTOCOL V1 SPLITS
-------------------------
``freeze.freeze_all`` turns the declared protocol into concrete manifests;
``frozen.load_tier("smoke"|"standard"|"full")`` returns the exact rows those
manifests name (local files only, never a download). ``describe_frozen()`` is the
inventory used by ``cli benchmark-assets``.
"""
from efficient_llm.data.loaders import (
    CALIBRATION_VERSION,
    CalibrationPool,
    DataUnavailable,
    build_calibration_pool,
    calibration_status,
    datasets_available,
    datasets_version,
    fixture_path,
    fixture_refs,
    load_fixture,
    load_upstream_rows,
    local_data_available,
    offline_environment,
    select_calibration_samples,
)
from efficient_llm.data.frozen import (
    FREEZE_VERSION,
    FrozenDataset,
    MatchedSample,
    describe_frozen,
    load_frozen,
    load_tier,
    manifest_dir,
)
from efficient_llm.data.freeze import (
    FreezeError,
    freeze_all,
)
from efficient_llm.data.manifest import (
    MANIFEST_SCHEMA_VERSION,
    SAMPLE_ID_RULE,
    ManifestError,
    SampleRef,
    assert_manifest_disjoint,
    build_split_manifest,
    manifest_digest,
    manifest_ids,
    manifest_row_indices,
    read_manifest,
    validate_manifest,
    write_manifest,
)

__all__ = [
    "FREEZE_VERSION", "FrozenDataset", "MatchedSample", "FreezeError", "freeze_all",
    "describe_frozen", "load_frozen", "load_tier", "manifest_dir",
    "CALIBRATION_VERSION", "CalibrationPool", "DataUnavailable", "build_calibration_pool",
    "calibration_status", "datasets_available", "datasets_version", "fixture_path",
    "fixture_refs", "load_fixture", "load_upstream_rows", "local_data_available",
    "offline_environment", "select_calibration_samples",
    "MANIFEST_SCHEMA_VERSION", "SAMPLE_ID_RULE", "ManifestError", "SampleRef",
    "assert_manifest_disjoint", "build_split_manifest", "manifest_digest", "manifest_ids",
    "manifest_row_indices", "read_manifest", "validate_manifest", "write_manifest",
]
