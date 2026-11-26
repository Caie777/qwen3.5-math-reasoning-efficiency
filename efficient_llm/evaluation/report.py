"""Run one benchmark evaluation and assemble a complete, honest result record.

Design rules enforced here (not just documented):

1. **Four accuracies, always separate.** :func:`evaluate_tasks` returns
   ``per_task`` keyed by dataset, and there is no ``accuracy`` field at the top
   level and no function that averages them. Callers that want a score must read
   four numbers.
2. **Unmeasured is None.** Completion/truncation rates are computed only from
   measured token counts; when a backend cannot report a count the rate is
   ``None`` with a reason, never estimated from characters.
3. **Failures are recorded, never hidden.** A backend exception becomes an error
   sample (``error_type`` set) and a failed evaluation is never written as a
   complete accuracy.
4. **Time is injectable.** ``clock`` defaults to ``time.perf_counter`` and can be
   replaced in tests without patching the stdlib module.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import math
import statistics
import time
from typing import Any, Callable, Optional

from efficient_llm.core.benchmark import ProtocolError, config_hash
from efficient_llm.evaluation.answers import AnswerPolicy
from efficient_llm.evaluation.protocol import EVAL_SCHEMA_VERSION, EvaluationProtocol

REPORT_SCHEMA_VERSION = 1

# Error taxonomy: every failed generation gets exactly one of these labels.
ERROR_NONE = None
ERROR_BACKEND = "backend_error"
ERROR_PROTOCOL = "protocol_error"
ERROR_GRADING = "grading_error"
ERROR_EMPTY = "empty_generation"

METHODOLOGY = {
    "execution": "Serial, non-streaming backend.generate calls; no concurrent load.",
    "latency": ("External wall clock around each backend.generate call; includes client/backend "
                "overhead, excludes model loading and grading."),
    "p95": "Nearest-rank percentile: sorted latency[ceil(0.95 * count) - 1].",
    "throughput": ("Sum of measured generated tokens / sum of measured call wall seconds. "
                   "Not decode-only throughput."),
    "accuracy": ("Per benchmark: correct / graded samples. The four benchmarks are reported "
                 "separately and are NEVER merged into one score."),
    "completion_rate": ("Fractions use only measured generated_tokens. A completion is a sample "
                        "with a non-empty generation; it says nothing about correctness."),
    "truncation_rate": ("limit_hit is True when finish_reason is an explicit length reason or a "
                        "known generated_tokens >= max_new_tokens. A length hit is not proof that "
                        "the final answer was cut off."),
    "unknown_counts": ("Missing counts stay null; the corresponding rate is null, never inferred "
                       "from text length."),
    "unmeasured": "TTFT, TPOT, ITL and server RSS are not measured by this non-streaming harness.",
}


@dataclass
class TaskReport:
    """Fully assembled report for one dataset."""

    dataset: str
    split: str
    samples: list
    total: int
    graded: int
    correct: int
    accuracy: Optional[float]
    unparseable: int
    completion: dict
    truncation: dict
    checking: dict
    failures: int = 0
    notes: list = field(default_factory=list)

    @property
    def coverage(self) -> Optional[float]:
        """Fraction of the split that was actually graded (graded / total).

        An accuracy without coverage hides failures: `correct/1150` reported as
        an ARC-Challenge number is not `correct/1172`. When coverage < 1 the
        accuracy is PROVISIONAL and must never be tabulated alone.
        """
        if not self.total:
            return None
        return self.graded / self.total

    @property
    def provisional(self) -> bool:
        return self.coverage is not None and self.coverage < 1.0

    def as_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "accuracy": self.accuracy,
            "coverage": self.coverage,
            "provisional": self.provisional,
            "accuracy_rule": ("correct/graded; read together with coverage"
                              if not self.provisional else
                              "PROVISIONAL: coverage < 1.0, failed samples were excluded from the denominator"),
            "correct": self.correct,
            "graded": self.graded,
            "total": self.total,
            "unparseable_predictions": self.unparseable,
            "failed_samples": self.failures,
            "completion": dict(self.completion),
            "truncation": dict(self.truncation),
            "checking": dict(self.checking),
            "notes": list(self.notes),
        }


def _rate(numerator: int, denominator: int) -> Optional[float]:
    return None if denominator == 0 else numerator / denominator


def _token_count(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or null")
    return value


def _limit_hit(count, finish_reason, max_new_tokens):
    if finish_reason in ("length", "max_tokens", "max_new_tokens"):
        return True
    if count is not None:
        return count >= max_new_tokens
    return False if finish_reason is not None else None


def _call(backend, prompt, max_new_tokens, clock):
    started = clock()
    result = backend.generate(prompt, max_new_tokens=max_new_tokens)
    elapsed = clock() - started
    if not isinstance(result.text, str):
        raise ValueError("backend result.text must be a string")
    latency = getattr(result, "latency_seconds", None)
    if latency is not None and (isinstance(latency, bool) or not isinstance(latency, (int, float))
                                or not math.isfinite(latency) or latency < 0):
        raise ValueError("backend latency_seconds must be finite, nonnegative or null")
    reason = getattr(result, "finish_reason", None)
    if reason is not None and not isinstance(reason, str):
        raise ValueError("backend finish_reason must be a string or null")
    generated = _token_count(getattr(result, "generated_tokens", None), "generated_tokens")
    return {
        "text": result.text,
        "prompt_tokens": _token_count(getattr(result, "prompt_tokens", None), "prompt_tokens"),
        "generated_tokens": generated,
        "latency_seconds": elapsed,
        "backend_latency_seconds": latency,
        "finish_reason": reason,
        "limit_hit": _limit_hit(generated, reason, max_new_tokens),
        "backend_metrics": deepcopy(getattr(result, "backend_metrics", {}) or {}),
    }


def _performance(records: Sequence[Mapping]) -> dict:
    # Reasoning-only completions still consumed real tokens and time, even
    # though they had no final answer for the grader.
    measured = [record for record in records if record.get("error_type") is None or (
        record.get("error_type") == ERROR_EMPTY and (record.get("generated_tokens") or 0) > 0)]
    if not measured:
        return {"count": 0, "wall_seconds": None, "latency_seconds": None,
                "total_prompt_tokens": None, "total_generated_tokens": None,
                "generated_tokens_per_second": None, "ttft_seconds": None,
                "tpot_seconds": None, "rss_bytes": None}
    latencies = [record["latency_seconds"] for record in measured]
    wall = sum(latencies)
    generated = ([record["generated_tokens"] for record in measured])
    total_generated = None if any(value is None for value in generated) else sum(generated)
    prompt = [record["prompt_tokens"] for record in measured]
    ordered = sorted(latencies)
    native = [(record.get("backend_metrics") or {}).get("server_timings") for record in measured]
    decode_rate = None
    if all(isinstance(t, dict) and type(t.get("predicted_n")) is int and t["predicted_n"] > 0
           and type(t.get("predicted_ms")) in (int, float) and math.isfinite(t["predicted_ms"])
           and t["predicted_ms"] > 0 for t in native):
        decode_rate = 1000 * sum(t["predicted_n"] for t in native) / sum(t["predicted_ms"] for t in native)
    return {
        "count": len(measured),
        "wall_seconds": wall,
        "latency_seconds": {
            "mean": statistics.mean(latencies),
            "median": statistics.median(latencies),
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
            "min": ordered[0],
            "max": ordered[-1],
        },
        "total_prompt_tokens": None if any(v is None for v in prompt) else sum(prompt),
        "total_generated_tokens": total_generated,
        "generated_tokens_per_second": (total_generated / wall
                                        if total_generated is not None and wall > 0 else None),
        "server_decode_tokens_per_second": decode_rate,
        "ttft_seconds": None,
        "tpot_seconds": None,
        "rss_bytes": None,
    }


def evaluate_task(adapter, rows, backend, protocol: EvaluationProtocol, *, clock=time.perf_counter,
                  split: str = "test", dataset_meta: Optional[Mapping] = None,
                  journal=None) -> TaskReport:
    """Evaluate one task over an ordered list of rows (validation happens first).

    ``journal`` (a :class:`~efficient_llm.evaluation.journal.SampleJournal`) makes
    the run RESUMABLE: every completed sample is appended to disk immediately and
    a restart reuses it instead of calling the backend again. A CPU 4B run over
    thousands of rows takes hours, so losing all of it to one crash is not
    acceptable.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("rows must be a nonempty sequence")
    # Validate every row before the first generation: a bad row must not burn a run.
    prepared = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ProtocolError(f"row {index} must be a mapping")
        sample_id, question, reference = adapter.validate_row(row, index)
        prepared.append((sample_id, row, question, reference))
    seen = set()
    for sample_id, *_ in prepared:
        if sample_id in seen:
            raise ProtocolError(f"duplicate sample_id {sample_id!r} in one evaluation")
        seen.add(sample_id)

    policy = protocol.answer_policy
    max_new_tokens = protocol.generation.max_new_tokens
    samples = []
    reused = 0
    for sample_id, row, question, reference in prepared:
        prompt = adapter.render_prompt(row, question, protocol)
        base_record = {"sample_id": sample_id, "question": question, "prompt": prompt,
                       "reference": reference if isinstance(reference, str) else str(reference),
                       "meta": adapter.sample_meta(row)}
        if journal is not None:
            cached = journal.get(sample_id)
            if cached is not None and cached.get("prompt") == prompt:
                # Same sample, same prompt -> reuse the recorded result verbatim.
                samples.append({**base_record, **cached})
                reused += 1
                continue
        record = dict(base_record)
        try:
            call = _call(backend, prompt, max_new_tokens, clock)
        except Exception as exc:  # a backend failure is recorded, not swallowed
            record.update({"error_type": ERROR_BACKEND, "error": f"{type(exc).__name__}: {exc}"[:500],
                           "text": None, "correct": None, "prediction": None,
                           "generated_tokens": None, "prompt_tokens": None,
                           "latency_seconds": None, "finish_reason": None, "limit_hit": None})
            # NOT journaled: a failed backend call must be retried on resume.
            samples.append(record)
            continue
        record.update(call)
        text = adapter.postprocess_generation(call["text"])
        record["text"] = text
        try:
            verdict = adapter.grade(reference, text, policy, row)
        except Exception as exc:
            record.update({"error_type": ERROR_GRADING, "error": f"{type(exc).__name__}: {exc}"[:500],
                           "correct": None, "prediction": None})
            samples.append(record)
            continue
        record.update({"correct": bool(verdict.get("correct")), "prediction": verdict.get("predicted"),
                       "grading": verdict, "error_type": ERROR_NONE if text.strip() else ERROR_EMPTY})
        if journal is not None:
            journal.append(record)
        samples.append(record)

    graded = sum(record["correct"] is not None for record in samples)
    correct = sum(record["correct"] is True for record in samples)
    failures = sum(record["error_type"] in (ERROR_BACKEND, ERROR_GRADING) for record in samples)
    known = [record["generated_tokens"] for record in samples if record.get("generated_tokens") is not None]
    completed = sum(1 for record in samples if isinstance(record.get("text"), str) and record["text"].strip())
    limit_known = [record["limit_hit"] for record in samples if record.get("limit_hit") is not None]

    methods = sorted({(record.get("grading") or {}).get("method") for record in samples
                      if (record.get("grading") or {}).get("method")})
    fidelities = sorted({(record.get("grading") or {}).get("fidelity") for record in samples
                         if (record.get("grading") or {}).get("fidelity")})
    note = []
    if any(record["error_type"] == ERROR_BACKEND for record in samples):
        note.append("at least one backend call failed; accuracy covers only the graded samples and "
                    "this run must not be reported as a complete evaluation")
    if any(record.get("grading") and record["grading"].get("fidelity") == "low" for record in samples):
        note.append("at least one answer was graded at LOW fidelity; see checking.methods")
    if reused:
        note.append(f"{reused} sample(s) reused from the run journal (resume); not regenerated")
    return TaskReport(
        dataset=adapter.name, split=split, samples=samples,
        total=len(samples), graded=graded, correct=correct,
        accuracy=(correct / graded) if graded else None,
        unparseable=sum(1 for record in samples if (record.get("grading") or {}).get("predicted") is None
                        and record["error_type"] is None),
        completion={"measured": len(known), "completed": completed,
                    "rate": _rate(completed, len(known)) if known and len(known) == len(samples) else None,
                    "reason": None if len(known) == len(samples) else "generated token counts were not "
                    "reported for every sample, so the completion rate is not computable"},
        truncation={"measured": len(limit_known),
                    "hit": sum(1 for value in limit_known if value is True),
                    "rate": (_rate(sum(1 for value in limit_known if value is True), len(limit_known))
                             if limit_known and len(limit_known) == len(samples) else None),
                    "reason": None if len(limit_known) == len(samples) else "finish_reason/token counts "
                    "were not reported for every sample, so the truncation rate is not computable"},
        checking={"methods": methods, "fidelities": fidelities,
                  "label": " + ".join(methods) if methods else None,
                  "policy": protocol.answer_policy.as_dict()},
        failures=failures, notes=note,
    )


def evaluate_tasks(adapters: Mapping, datasets: Mapping, backend, protocol: EvaluationProtocol, *,
                   clock=time.perf_counter, split: str = "test",
                   journals: Optional[Mapping] = None) -> dict:
    """Evaluate several tasks; returns a record with FOUR separate accuracies.

    ``journals`` maps dataset -> :class:`SampleJournal`, enabling resume.
    """
    if not adapters:
        raise ValueError("at least one adapter is required")
    reports = {}
    ordered_samples = {}
    for task, adapter in adapters.items():
        rows = datasets.get(task)
        if rows is None:
            raise ValueError(f"no rows supplied for task {task!r}")
        journal = (journals or {}).get(task)
        report = evaluate_task(adapter, rows, backend, protocol, clock=clock, split=split,
                               journal=journal)
        reports[task] = report
        ordered_samples[task] = report.samples
    backend_meta = {}
    metadata = getattr(backend, "metadata", None)
    if callable(metadata):
        backend_meta = deepcopy(metadata())
    return build_result(reports, protocol, backend_metadata=backend_meta,
                        collected=[record for task in ordered_samples for record in ordered_samples[task]])


def build_result(reports: Mapping[str, TaskReport], protocol: EvaluationProtocol, *,
                 backend_metadata: Mapping[str, Any], collected: Sequence[Mapping]) -> dict:
    """Assemble the JSON-safe result: per_task accuracies + shared performance."""
    per_task = {task: report.as_dict() for task, report in reports.items()}
    performance = _performance(collected)
    failed = sum(report.failures for report in reports.values())
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "eval_schema_version": EVAL_SCHEMA_VERSION,
        "protocol": protocol.as_dict(),
        "protocol_sha256": protocol.sha256,
        "methodology": deepcopy(METHODOLOGY),
        "backend_metadata": dict(backend_metadata or {}),
        "per_task": per_task,
        "aggregate_accuracy": None,
        "aggregate_note": ("Four benchmark accuracies are reported separately; a merged score is "
                           "deliberately not produced."),
        "performance": performance,
        "status": "completed_with_errors" if failed else "completed",
        "failed_samples": failed,
        "samples": [dict(record) for record in collected],
        "config_sha256": config_hash({"protocol": protocol.as_dict()}),
    }


def describe_records() -> dict:
    """Field documentation for the run-record schema (used by docs and the CLI)."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "per_task_fields": ["dataset", "split", "accuracy", "correct", "graded", "total",
                            "unparseable_predictions", "failed_samples", "completion", "truncation",
                            "checking", "notes"],
        "sample_fields": ["sample_id", "question", "prompt", "reference", "text", "prediction",
                          "correct", "grading", "generated_tokens", "prompt_tokens",
                          "latency_seconds", "finish_reason", "limit_hit", "error_type", "error"],
        "never_merged": True,
    }
