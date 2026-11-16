#!/usr/bin/env python3
"""Read-only comparison of explicitly supplied experiment directories.

No ranking, winner selection, model loading, or experiment launch occurs. Missing
artifacts and incompatible evaluation identities are visible rather than silently
aggregated. Only --output-json creates a new file, exclusively (never replaces).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


FILES = ("config.json", "train_metrics.json", "dev_summary.json", "provenance.json", "integrity.json")


def _read(path):
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _identity(summary, provenance):
    config = summary.get("config", {})
    context = summary.get("context", {})
    sampling = provenance.get("sampling", {})
    return {
        "split": config.get("split", context.get("dataset_split")),
        "data_hash": summary.get("data_hash") or context.get("data_hash") or sampling.get("dev_content_sha256"),
        "ordered_sample_ids": config.get("sample_ids", sampling.get("dev_ids")),
        "max_new_tokens": config.get("max_new_tokens"),
        "prompt_rule": summary.get("prompt_rule"),
        "extraction_rule": summary.get("extraction_rule"),
        "truncation_rule": summary.get("truncation_rule"),
        "base_identity": provenance.get("base_identity"),
        "tokenizer_identity": provenance.get("tokenizer_identity"),
    }


def read_experiment(directory):
    """Return a row with explicit status/errors; never infer missing performance."""
    directory = Path(directory).resolve()
    result = {"experiment_dir": str(directory), "status": "incomplete", "errors": []}
    artifacts = {}
    for filename in FILES:
        try:
            artifacts[filename] = _read(directory / filename)
        except (OSError, ValueError) as exc:
            result["errors"].append(f"{filename}: {exc}")
    if result["errors"]:
        return result
    config, train, dev, provenance, integrity = (artifacts[name] for name in FILES)
    rank, guided = config.get("rank"), config.get("guided_rank")
    random_rank = config.get("random_rank")
    if random_rank is None and type(rank) is int and type(guided) is int:
        random_rank = rank - guided
    result.update({
        "status": "complete", "method": config.get("method"), "placement": config.get("placement"),
        "rank": rank, "guided_rank": guided, "random_rank": random_rank,
        "trainable_parameters": train.get("trainable_parameters"),
        "completed_steps": train.get("completed_steps"),
        "start_loss": train.get("start_loss"), "final_loss": train.get("final_loss"),
        "min_loss": train.get("min_loss"), "train_loss": train.get("train_loss"),
        "dev_correct": dev.get("correct"), "dev_total": dev.get("total"), "dev_accuracy": dev.get("accuracy"),
        "limit_hit": dev.get("limit_hit"), "possible_truncation": dev.get("possible_truncation"),
        "mean_generated_tokens": dev.get("mean_generated_tokens"),
        "median_generated_tokens": dev.get("median_generated_tokens"),
        "train_seconds": train.get("train_seconds"), "generation_seconds": dev.get("total_generation_seconds"),
        "mean_latency_seconds": dev.get("mean_latency_seconds"),
        "median_latency_seconds": dev.get("median_latency_seconds"),
        "peak_rss_bytes": train.get("peak_rss_bytes"), "config_hash": config.get("config_hash"),
        "integrity_passed": integrity.get("passed") is True,
        "dev_integrity_passed": dev.get("integrity", {}).get("passed") is True,
        "evaluation_identity": _identity(dev, provenance),
        "integrity_source": "recorded receipts; comparison does not regenerate or independently hash model artifacts",
    })
    # Catch incoherent summary scalars even when a recorded receipt claims success.
    total, correct, accuracy = dev.get("total"), dev.get("correct"), dev.get("accuracy")
    if (type(total) is not int or total <= 0 or type(correct) is not int or not 0 <= correct <= total
            or not _finite(accuracy) or not math.isclose(accuracy, correct / total, rel_tol=1e-9, abs_tol=1e-12)):
        result["errors"].append("inconsistent dev correct/total/accuracy")
    for key in ("train_seconds", "generation_seconds"):
        if not _finite(result[key]) or result[key] < 0:
            result["errors"].append(f"invalid {key}")
    if not result["integrity_passed"] or not result["dev_integrity_passed"]:
        result["errors"].append("integrity receipt missing or not passed")
    if (not isinstance(config.get("config_hash"), str) or not config["config_hash"]
            or config["config_hash"] != provenance.get("config_hash")):
        result["errors"].append("config/provenance config_hash missing or mismatch")
    ordered_ids = result["evaluation_identity"]["ordered_sample_ids"]
    if (not isinstance(ordered_ids, list) or len(ordered_ids) != total
            or any(type(value) is not int or value < 0 for value in ordered_ids)
            or len(set(ordered_ids)) != len(ordered_ids)):
        result["errors"].append("dev ordered sample IDs missing, duplicated, or inconsistent with total")
    if result["errors"]:
        result["status"] = "invalid"
    return result


def compare_experiments(directories):
    """Display arbitrary sample sets; distinguish protocol and strict pairing.

    Different data hashes, sample counts or ordered IDs do not invalidate a run
    or prohibit descriptive metrics. Strict pairing needs identical ordered IDs,
    content hash and protocol/base/tokenizer. No paired statistics are computed.
    """
    directories = list(directories)
    if not directories:
        raise ValueError("at least one experiment directory is required")
    resolved = [Path(path).resolve() for path in directories]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate experiment directories")
    runs = [read_experiment(path) for path in resolved]
    pairs = []
    for index, left in enumerate(runs):
        for right in runs[index + 1:]:
            display_eligible = left["status"] == "complete" and right["status"] == "complete"
            a, b = left.get("evaluation_identity", {}), right.get("evaluation_identity", {})
            protocol_warnings, data_warnings = [], []
            for key in ("split", "max_new_tokens", "prompt_rule", "extraction_rule", "truncation_rule",
                        "base_identity", "tokenizer_identity"):
                if a.get(key) is None or b.get(key) is None or a.get(key) in ("", [], {}) or b.get(key) in ("", [], {}):
                    protocol_warnings.append(f"unknown:{key}")
                elif a[key] != b[key]:
                    protocol_warnings.append(f"different:{key}")
            for key in ("data_hash", "ordered_sample_ids"):
                if a.get(key) is None or b.get(key) is None or a.get(key) in ("", [], {}) or b.get(key) in ("", [], {}):
                    data_warnings.append(f"unknown:{key}")
                elif a[key] != b[key]:
                    data_warnings.append(f"different:{key}")
            ids_a, ids_b = a.get("ordered_sample_ids"), b.get("ordered_sample_ids")
            known_ids = (isinstance(ids_a, list) and isinstance(ids_b, list) and bool(ids_a) and bool(ids_b)
                         and all(type(value) is int for value in ids_a + ids_b))
            same_ids = bool(known_ids and ids_a == ids_b)
            different_sample_set = bool(known_ids and set(ids_a) != set(ids_b))
            same_hash = bool(a.get("data_hash") and a.get("data_hash") == b.get("data_hash"))
            compatible = display_eligible and not protocol_warnings
            reasons = ([] if display_eligible else ["incomplete_or_invalid_run"]) + protocol_warnings + data_warnings
            pairs.append({"left": left["experiment_dir"], "right": right["experiment_dir"],
                          "display_eligible": display_eligible, "protocol_compatible": not protocol_warnings,
                          "compatible": compatible, "same_ordered_sample_ids": same_ids,
                          "different_sample_set": different_sample_set,
                          "same_sample_set_different_order": bool(known_ids and not same_ids and not different_sample_set),
                          "same_data_hash": same_hash,
                          "paired_comparable": compatible and same_ids and same_hash,
                          "protocol_warnings": protocol_warnings, "data_warnings": data_warnings,
                          "warnings": reasons, "reasons": reasons})
    return {"schema_version": 2, "runs": runs, "compatibility": pairs,
            "all_compatible": all(run["status"] == "complete" for run in runs) and all(pair["compatible"] for pair in pairs),
            "policy": "descriptive metrics allow different sample sets; paired_comparable requires same ordered IDs, "
                      "content hash and protocol; no paired statistics, winner selection or automatic experiment/test execution"}


def _cell(value):
    if value is None:
        return "—"
    if type(value) is float:
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).replace("|", "\\|").replace("\n", " ")


def comparison_table(report):
    columns = [("experiment", "experiment_dir"), ("status", "status"), ("method", "method"),
               ("placement", "placement"), ("r", "rank"), ("guided", "guided_rank"),
               ("random", "random_rank"), ("params", "trainable_parameters"),
               ("loss(start)", "start_loss"), ("loss(final)", "final_loss"), ("loss(train)", "train_loss"),
               ("dev accuracy", "dev_accuracy"), ("limit", "limit_hit"),
               ("tokens(mean)", "mean_generated_tokens"), ("tokens(median)", "median_generated_tokens"),
               ("train(s)", "train_seconds"), ("generation(s)", "generation_seconds")]
    lines = ["| " + " | ".join(label for label, _ in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for run in report["runs"]:
        lines.append("| " + " | ".join(_cell(run.get(key)) for _, key in columns) + " |")
    lines.append("\nCompatibility (descriptive display / protocol / strict pairing):")
    for pair in report["compatibility"]:
        text = (f"display_eligible={pair['display_eligible']}, protocol_compatible={pair['protocol_compatible']}, "
                f"same_ordered_sample_ids={pair['same_ordered_sample_ids']}, "
                f"different_sample_set={pair['different_sample_set']}, paired_comparable={pair['paired_comparable']}")
        if pair["warnings"]:
            text += "; warnings: " + "; ".join(pair["warnings"])
        lines.append(f"- {_cell(pair['left'])} ↔ {_cell(pair['right'])}: {text}")
    for run in report["runs"]:
        if run["errors"]:
            lines.append(f"- {_cell(run['experiment_dir'])}: {'; '.join(run['errors'])}")
    lines.append("\nDescriptive comparison only; no winner selected.")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dirs", nargs="+")
    parser.add_argument("--format", choices=("json", "table"), default="table")
    parser.add_argument("--output-json", help="optional new JSON file; existing files refused")
    args = parser.parse_args(argv)
    if args.output_json and Path(args.output_json).exists():
        parser.error("refusing existing --output-json")
    report = compare_experiments(args.experiment_dirs)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
    print(serialized if args.format == "json" else comparison_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
