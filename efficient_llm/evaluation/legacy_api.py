"""Backend-neutral, serial evaluation with stdlib-only measurement and grading.

No datasets, model libraries or network access are needed to import this module.
All input rows are checked before the first generation. Backend failures propagate;
a partial evaluation is never silently reported as a complete accuracy result.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import statistics
import time

from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, extract_ground_truth, extract_prediction


SCHEMA_VERSION = 1
PROMPT_SUFFIX = '\nPlease solve step by step and end with "#### <number>".'
METHODOLOGY = {
    "execution": "Serial, non-streaming backend.generate calls; no concurrent load.",
    "latency": (
        "External time.perf_counter wall time around each backend.generate call. "
        "Includes client/backend call overhead; model loading and grading are excluded. "
        "Backend-reported latency is retained separately and may use different boundaries."
    ),
    "p95": "Nearest-rank percentile: sorted latency[ceil(0.95 * count) - 1].",
    "throughput": (
        "Sum of measured generated tokens / sum of measured call wall seconds. "
        "Not mean per-request throughput, decode throughput, or a concurrency benchmark."
    ),
    "unknown_tokens": (
        "Missing counts remain null; totals and corresponding rates are null if any "
        "measured call has an unknown count. Counts are never inferred from text."
    ),
    "unmeasured": (
        "TTFT, TPOT and process/server RSS are not measured by this non-streaming "
        "harness. Native backend metrics are retained verbatim, not normalized."
    ),
    "limit_hit": (
        "True for explicit finish_reason length/max_tokens/max_new_tokens or a known "
        "generated_tokens >= max_new_tokens; false for a known lower count or a known "
        "non-limit finish reason; otherwise null. A token limit hit is not proof that "
        "the final answer was cut off."
    ),
    "comparison": (
        "Cross-model quality comparisons require identical full sample IDs, data, "
        "sampling protocol, prompt, extraction and generation limits. Small local "
        "fixtures are smoke tests, not representative benchmark claims."
    ),
}

# Time source, exactly as the verified code calls it. `_timer` exists ONLY so a
# test can substitute a fake clock on this module without patching the stdlib
# `time` module object that every other test and thread shares.
_timer = time.perf_counter


def _now():
    return _timer()


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _token_count(value, name):
    return None if value is None else _integer(value, name, minimum=0)


def _limit_hit(count, finish_reason, max_new_tokens):
    if finish_reason in {"length", "max_tokens", "max_new_tokens"}:
        return True
    if count is not None:
        return count >= max_new_tokens
    return False if finish_reason is not None else None


def _call(backend, prompt, max_new_tokens):
    start = _now()
    result = backend.generate(prompt, max_new_tokens=max_new_tokens)
    elapsed = _now() - start
    if not isinstance(result.text, str):
        raise ValueError("backend result.text must be a string")
    prompt_tokens = _token_count(result.prompt_tokens, "prompt_tokens")
    generated_tokens = _token_count(result.generated_tokens, "generated_tokens")
    latency = result.latency_seconds
    if latency is not None and (
        isinstance(latency, bool) or not isinstance(latency, (int, float))
        or not math.isfinite(latency) or latency < 0
    ):
        raise ValueError("backend latency_seconds must be finite, nonnegative or null")
    reason = result.finish_reason
    if reason is not None and not isinstance(reason, str):
        raise ValueError("backend finish_reason must be a string or null")
    return {
        "text": result.text,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "latency_seconds": elapsed,
        "backend_latency_seconds": latency,
        "finish_reason": reason,
        "limit_hit": _limit_hit(generated_tokens, reason, max_new_tokens),
        "backend_metrics": deepcopy(result.backend_metrics),
    }


def _performance(records):
    latencies = [record["latency_seconds"] for record in records]
    wall_seconds = sum(latencies)

    def total(key):
        values = [record[key] for record in records]
        return None if any(value is None for value in values) else sum(values)

    generated = total("generated_tokens")
    ordered = sorted(latencies)
    return {
        "count": len(records),
        "wall_seconds": wall_seconds,
        "latency_seconds": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "min": ordered[0],
            "max": ordered[-1],
        },
        "total_prompt_tokens": total("prompt_tokens"),
        "total_generated_tokens": generated,
        "generated_tokens_per_second": (
            generated / wall_seconds if generated is not None and wall_seconds > 0 else None
        ),
        "limit_hit_count": sum(record["limit_hit"] is True for record in records),
        "limit_hit_unknown_count": sum(record["limit_hit"] is None for record in records),
        "ttft_seconds": None,
        "tpot_seconds": None,
        "rss_bytes": None,
    }


def _base(backend, task, config):
    metadata = getattr(backend, "metadata", None)
    return {
        "schema_version": SCHEMA_VERSION,
        "task": task,
        "methodology": deepcopy(METHODOLOGY),
        "backend_metadata": deepcopy(metadata()) if callable(metadata) else {},
        "config": config,
    }


def validate_rows(rows):
    """Validate every row without generation or model loading.

    Returns validated (sample_id, question, canonical_ground_truth) tuples so the
    evaluation path can reuse the exact same checks as the CLI preflight.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list of sample dictionaries")
    validated = []
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a dictionary")
        for key in ("sample_id", "question", "answer"):
            if key not in row:
                raise ValueError(f"row {index} is missing {key}")
        sample_id = row["sample_id"]
        if isinstance(sample_id, bool) or not isinstance(sample_id, (int, str)):
            raise ValueError(f"row {index} sample_id must be an integer or nonempty string")
        if isinstance(sample_id, str) and not sample_id.strip():
            raise ValueError(f"row {index} sample_id must be nonempty")
        # Treat textual/numeric representations as the same dataset row identifier.
        canonical_id = str(sample_id)
        if canonical_id in seen:
            raise ValueError(f"duplicate GSM8K sample_id: {sample_id}")
        seen.add(canonical_id)
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError(f"row {index} question must be a nonempty string")
        if not isinstance(row["answer"], str):
            raise ValueError(f"row {index} answer must be a string")
        ground_truth = extract_ground_truth(row["answer"])
        if ground_truth is None:
            raise ValueError(f"invalid GSM8K #### ground truth for sample_id={sample_id}")
        validated.append((sample_id, row["question"], ground_truth))
    return validated


def evaluate_gsm8k(backend, rows, max_new_tokens):
    """Grade all local rows with the existing exact Decimal extraction protocol.

    ``rows`` must be a nonempty list of mappings with sample_id, question, answer.
    The prompt exactly matches common.math_prompt without importing model helpers.
    Unknown token counts do not affect grading and never become zero counts.
    """
    _integer(max_new_tokens, "max_new_tokens")
    validated = validate_rows(rows)
    output = _base(backend, "gsm8k", {"max_new_tokens": max_new_tokens})
    records = []
    for sample_id, question, ground_truth in validated:
        record = _call(backend, question + PROMPT_SUFFIX, max_new_tokens)
        prediction = extract_prediction(record["text"])
        record.update({
            "sample_id": sample_id,
            "question": question,
            "gt": ground_truth,
            "pred": prediction,
            "correct": prediction is not None and prediction == ground_truth,
        })
        records.append(record)
    correct = sum(record["correct"] for record in records)
    output.update({
        "quality": {
            "dataset": "operator-supplied GSM8K-format records",
            "official_dataset_identity_verified": False,
            "sample_ids": [record["sample_id"] for record in records],
            "total": len(records),
            "correct": correct,
            "accuracy": correct / len(records),
            "unparseable_predictions": sum(record["pred"] is None for record in records),
            "prompt_rule": "{question}" + PROMPT_SUFFIX,
            "extraction_rule": deepcopy(EXTRACTION_RULE),
        },
        "performance": _performance(records),
        "samples": records,
    })
    return output


def benchmark(backend, prompt, max_new_tokens, warmup=1, repeats=3):
    """Measure repeated serial calls; warmup records never enter the summary."""
    _integer(max_new_tokens, "max_new_tokens")
    _integer(warmup, "warmup", minimum=0)
    _integer(repeats, "repeats")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    output = _base(backend, "benchmark", {
        "prompt": prompt, "max_new_tokens": max_new_tokens,
        "warmup": warmup, "repeats": repeats,
    })
    warmups = [_call(backend, prompt, max_new_tokens) for _ in range(warmup)]
    measurements = [_call(backend, prompt, max_new_tokens) for _ in range(repeats)]
    for index, record in enumerate(warmups):
        record.update({"run_index": index, "phase": "warmup"})
    for index, record in enumerate(measurements):
        record.update({"run_index": index, "phase": "measurement"})
    output.update({
        "warmup_runs": warmups,
        "measurements": measurements,
        "performance": _performance(measurements),
    })
    return output
