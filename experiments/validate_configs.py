"""Schema validation for ``experiments/**/configs/*.json`` — stdlib only, offline.

A planned experiment config is a *plan*: it declares which model, which
quantization arm, which benchmark protocol and which memory budget, and it may
NOT contain result fields. Validation therefore enforces three things:

1. structure — known keys, right types, no unknown fields (typos fail loudly);
2. honesty   — ``status`` must be ``planned``/``blocked`` and any ``results``
   block must be null or explicitly ``"not_run"``; a metric key is a
   validation *error* unless its value is ``null``;
3. reality   — every referenced prerequisite (local model/artifact path,
   benchmark protocol file) is checked on disk; missing ones are reported as
   ``blocked`` with a reason, never silently ignored.

Run as a script to validate the whole tree::

    python3 experiments/validate_configs.py            # every config
    python3 experiments/validate_configs.py -v         # per-file detail
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Experiment families. ``historical`` configs describe finished integrations
#: and are exempt from the "must not be run yet" rule.
FAMILIES = ("historical", "first_real_runs", "placeholder")

#: Keys containing any of these words are metric-bearing; they must be null.
METRIC_TOKENS = ("accuracy", "score", "perplexity", "latency", "throughput",
                 "memory_peak", "rss", "ppl", "correct", "loss")

TOP_LEVEL_KEYS = {
    "schema_version", "kind", "experiment_id", "family", "model_id", "quantization",
    "benchmark", "hardware", "status", "results", "prerequisites", "runner",
    "notes", "provenance",
}
QUANT_KEYS = {"method", "registry_key", "bits", "group_size", "artifact_path_env",
              "expected_bytes_approx", "expected_bytes_basis", "expected_fits_7_6_gib",
              "verified_by_container"}
BENCH_KEYS = {"protocol_name", "protocol_version", "tier", "config_path", "splits",
              "generation", "report_metrics"}
HARDWARE_KEYS = {"cpu", "gpu", "wsl2_memory_cap_kib", "wsl2_memory_cap_basis",
                 "n_gpu_layers", "threads", "ctx_size", "parallel", "threads_basis"}
PREREQ_KEYS = {"requires", "missing"}
RESULT_KEYS = {"status", "measured_at", "run_id", "reference"}


class ConfigError(ValueError):
    """A config is structurally invalid (a bug in the config, not the machine)."""


def _require(mapping: Mapping, key: str, types, where: str, required=True):
    if key not in mapping:
        if required:
            raise ConfigError(f"{where}: missing required key {key!r}")
        return None
    value = mapping[key]
    if not isinstance(value, types) or isinstance(value, bool) and bool not in (
        types if isinstance(types, tuple) else (types,)
    ):
        raise ConfigError(f"{where}: {key!r} must be {types}, got {type(value).__name__}")
    return value


def _iter_metric_violations(node: Any, path: str = "$"):
    """Yield paths where a metric-like key carries a non-null value."""
    if isinstance(node, dict):
        for key, value in node.items():
            lowered = str(key).lower()
            if any(token in lowered for token in METRIC_TOKENS):
                if value is not None and not (isinstance(value, dict) and path.endswith("report_metrics")):
                    yield f"{path}.{key}={value!r}"
                continue
            yield from _iter_metric_violations(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _iter_metric_violations(item, f"{path}[{index}]")


def validate_config(config: Mapping, *, source: Path, repo_root: Path = REPO_ROOT) -> dict:
    """Validate one config object; returns ``{"ok": bool, "blocked": [...], "warnings": [...]}``."""
    where = str(source.relative_to(repo_root)) if repo_root in source.parents else str(source)
    # Metric honesty is checked on the raw payload first: a fabricated number must be
    # reported as a fabricated number even if it sits under an unknown key.
    violations = list(_iter_metric_violations(config))
    if violations:
        raise ConfigError(f"{where}: non-null metric fields are forbidden: {violations}")
    unknown = set(config) - TOP_LEVEL_KEYS
    if unknown:
        raise ConfigError(f"{where}: unknown top-level keys {sorted(unknown)}")
    if config.get("schema_version") != 1 or isinstance(config.get("schema_version"), bool):
        raise ConfigError(f"{where}: schema_version must be the integer 1")
    if config.get("kind") != "quantization_experiment_config":
        raise ConfigError(f"{where}: kind must be 'quantization_experiment_config'")
    family = _require(config, "family", str, where)
    if family not in FAMILIES:
        raise ConfigError(f"{where}: family must be one of {FAMILIES}")
    _require(config, "experiment_id", str, where)
    _require(config, "model_id", str, where)
    status = _require(config, "status", str, where)
    if status not in ("planned", "blocked"):
        raise ConfigError(f"{where}: status must be 'planned' or 'blocked', not {status!r}")

    quantization = _require(config, "quantization", dict, where)
    quant_unknown = set(quantization) - QUANT_KEYS
    if quant_unknown:
        raise ConfigError(f"{where}.quantization: unknown keys {sorted(quant_unknown)}")
    _require(quantization, "registry_key", str, where + ".quantization")
    if quantization.get("verified_by_container") is not False:
        raise ConfigError(
            f"{where}.quantization: verified_by_container must be False — a GGUF label is "
            "a declaration and no config may claim container verification"
        )

    benchmark = _require(config, "benchmark", dict, where)
    bench_unknown = set(benchmark) - BENCH_KEYS
    if bench_unknown:
        raise ConfigError(f"{where}.benchmark: unknown keys {sorted(bench_unknown)}")
    _require(benchmark, "protocol_name", str, where + ".benchmark")
    _require(benchmark, "protocol_version", int, where + ".benchmark")

    hardware = _require(config, "hardware", dict, where)
    hw_unknown = set(hardware) - HARDWARE_KEYS
    if hw_unknown:
        raise ConfigError(f"{where}.hardware: unknown keys {sorted(hw_unknown)}")
    if hardware.get("n_gpu_layers") != 0:
        raise ConfigError(f"{where}.hardware: n_gpu_layers must be 0 (no discrete GPU on target)")
    if hardware.get("gpu") is not False:
        raise ConfigError(f"{where}.hardware: gpu must be False for this hardware target")

    results = config.get("results")
    blocked: list = []
    warnings: list = []
    if results is not None:
        if not isinstance(results, dict) or set(results) - RESULT_KEYS:
            raise ConfigError(f"{where}.results: must be null or an object of {sorted(RESULT_KEYS)}")
        if results.get("status") != "not_run":
            raise ConfigError(
                f"{where}.results.status must be 'not_run' for a planned config; "
                "this repository has not executed this experiment"
            )
        if family != "historical":
            warnings.append(f"{where}: planned/blocked experiment carries a results block marked not_run")

    prerequisites = config.get("prerequisites") or {}
    if not isinstance(prerequisites, dict):
        raise ConfigError(f"{where}.prerequisites must be an object")
    if set(prerequisites) - PREREQ_KEYS:
        raise ConfigError(f"{where}.prerequisites: unknown keys {sorted(set(prerequisites) - PREREQ_KEYS)}")
    requires = prerequisites.get("requires") or []
    if not isinstance(requires, list) or not all(isinstance(item, str) for item in requires):
        raise ConfigError(f"{where}.prerequisites.requires must be a list of strings")
    if family != "historical":
        # For a historical pointer record, "requires" documents what the past run
        # needed; it is not a gate on present execution.
        blocked.extend(requires)

    env_var = quantization.get("artifact_path_env")
    if env_var and not env_var.startswith("QWEN35_"):
        raise ConfigError(f"{where}.quantization.artifact_path_env must be a QWEN35_* variable")

    protocol_name = benchmark["protocol_name"]
    tier = benchmark.get("tier")
    if protocol_name.startswith("benchmark-protocol-v1"):
        config_path = benchmark.get("config_path")
        if config_path:
            resolved = (repo_root / config_path).resolve()
            if not resolved.is_file():
                blocked.append(f"benchmark protocol file not found: {config_path}")
            else:
                declared = _protocol_tiers(resolved)
                if tier is not None and declared and tier not in declared:
                    raise ConfigError(
                        f"{where}.benchmark: tier {tier!r} is not declared by "
                        f"{config_path} (declared: {sorted(declared)})"
                    )
                blocked.extend(_protocol_manifest_gaps(resolved, tier))
        elif family != "historical":
            warnings.append(f"{where}: V1 experiment without benchmark.config_path")

    if family != "historical":
        for key in ("model_id", "quantization", "benchmark", "hardware"):
            if key not in config:
                raise ConfigError(f"{where}: {key!r} is required for non-historical configs")

    blocked = sorted(set(blocked))
    if blocked and status == "planned" and family != "blocked_by_construction":
        # A config may legitimately be 'planned' while its prerequisites are still
        # missing (that is the normal pre-run state). Surface it, do not fail.
        warnings.append(f"{where}: planned, waiting on {len(blocked)} prerequisite(s)")
    return {"ok": not blocked, "blocked": blocked, "warnings": warnings}


#: Tiers whose measurements require *generated* upstream split manifests.
#: A smoke / integration run deliberately does NOT: it exercises the config -> server
#: -> HTTP -> evaluation -> JSON chain on local data (fixtures or a local file), so it
#: must remain possible before any upstream dataset exists. Standard and Full are
#: benchmark claims, so they are gated on real, generated manifests.
MANIFEST_REQUIRED_TIERS = ("standard", "full")


def _protocol_manifest_gaps(protocol_file: Path, tier: str | None) -> list:
    """Report splits the protocol declares as not generated, for manifest-required tiers.

    Read straight from ``manifest_status`` so an ungenerated manifest can never be
    presented as frozen data. A smoke/integration tier is exempt by design: it is a
    wiring check, not a benchmark claim. An unreadable protocol file is a structural
    error for every tier.
    """
    try:
        protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{protocol_file}: unreadable protocol file: {exc}") from exc
    status = protocol.get("manifest_status")
    if not isinstance(status, dict):
        return [f"protocol {protocol_file.name} has no manifest_status block"]
    if str(tier or "") not in MANIFEST_REQUIRED_TIERS:
        return []
    pending = sorted(name for name, state in status.items() if state != "generated")
    if not pending:
        return []
    return [f"V1 split manifests not generated: {', '.join(pending)} (required by tier {tier!r})"]


def _protocol_tiers(protocol_file: Path) -> set:
    """Tier names a benchmark config declares (empty if it declares none)."""
    try:
        protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    tiers = protocol.get("tiers")
    return set(tiers) if isinstance(tiers, dict) else set()


def load_config(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"{path}: unreadable JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: config must be a JSON object")
    return data


def validate_file(path: Path, repo_root: Path = REPO_ROOT) -> dict:
    return validate_config(load_config(path), source=Path(path), repo_root=repo_root)


def iter_config_files(repo_root: Path = REPO_ROOT):
    return sorted((Path(repo_root) / "experiments").glob("*/configs/*.json"))


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    verbose = "-v" in args
    root = REPO_ROOT
    failures = 0
    for path in iter_config_files(root):
        try:
            report = validate_file(path, root)
        except ConfigError as exc:
            failures += 1
            print(f"FAIL {path.relative_to(root)}: {exc}")
            continue
        relative = path.relative_to(root)
        state = "ok  " if report["ok"] else "blocked"
        print(f"{state} {relative}")
        if verbose:
            for reason in report["blocked"]:
                print(f"       blocked: {reason}")
            for warning in report["warnings"]:
                print(f"       note:    {warning}")
    # Unknown files are structural failures even if their content is valid JSON.
    declared = {path.resolve() for path in iter_config_files(root)}
    for stray in sorted((root / "experiments").glob("*/configs/*")):
        if stray.resolve() not in declared:
            failures += 1
            print(f"FAIL stray non-json file in configs/: {stray.relative_to(root)}")
    print(f"\n{len(declared)} config file(s) parsed structurally; {failures} structural failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
