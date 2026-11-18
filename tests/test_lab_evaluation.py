"""Offline evaluation contract tests: no models, downloads or serving processes."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from efficient_llm.evaluation import benchmark, evaluate_gsm8k, legacy_api, validate_rows


def result(text="#### 2", tokens=2, prompt_tokens=5, reason="stop", metrics=None):
    return SimpleNamespace(
        text=text, generated_tokens=tokens, prompt_tokens=prompt_tokens,
        latency_seconds=0.25, finish_reason=reason,
        backend_metrics={} if metrics is None else metrics,
    )


class FakeBackend:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def generate(self, prompt, max_new_tokens):
        self.calls.append((prompt, max_new_tokens))
        return next(self.results)

    def metadata(self):
        return {"backend": "fake", "measurement": "not a real model"}


def ticks(*durations):
    current = 100.0
    values = []
    for duration in durations:
        values.extend((current, current + duration))
        current += duration + 1
    return values

def fake_clock(*durations):
    """Substitute the module's own ``_timer`` hook with a scripted fake clock.

    ``legacy_api`` reads the clock through its module-level ``_timer`` (bound once to
    ``time.perf_counter``), so patching that single attribute is both effective and
    local: the stdlib ``time`` module object shared by every other test and thread is
    never mutated.
    """
    return Mock(side_effect=ticks(*durations))


class EvaluationTests(unittest.TestCase):
    def test_public_validate_rows_is_side_effect_free(self):
        rows = [{"sample_id": 1, "question": "q", "answer": "#### 2.00"}]
        before = json.dumps(rows, sort_keys=True)
        self.assertEqual(validate_rows(rows), [(1, "q", "2")])
        self.assertEqual(json.dumps(rows, sort_keys=True), before)
        with self.assertRaises(ValueError):
            validate_rows(rows + [{"sample_id": 2, "question": "q", "answer": "bad"}])

    def test_quality_prompt_extraction_and_serial_timing(self):
        backend = FakeBackend([
            result("step 99; final \\boxed{\\frac{1}{2}}", tokens=3),
            result("#### 10", tokens=10, reason="length"),
            result("no numerical answer", tokens=1),
        ])
        rows = [
            {"sample_id": 9, "question": "Half?", "answer": "steps #### 0.50"},
            {"sample_id": "second", "question": "Ten?", "answer": "#### 10"},
            {"sample_id": 11, "question": "Two?", "answer": "#### 2"},
        ]
        with patch.object(legacy_api, "_timer", fake_clock(1, 2, 3)):
            output = evaluate_gsm8k(backend, rows, 10)
        self.assertEqual(output["quality"]["correct"], 2)
        self.assertEqual(output["quality"]["accuracy"], 2 / 3)
        self.assertEqual(output["quality"]["sample_ids"], [9, "second", 11])
        self.assertEqual(output["quality"]["unparseable_predictions"], 1)
        self.assertEqual(output["samples"][0]["pred"], "0.5")
        self.assertEqual(output["samples"][1]["limit_hit"], True)
        self.assertEqual(output["performance"]["total_generated_tokens"], 14)
        self.assertEqual(output["performance"]["generated_tokens_per_second"], 14 / 6)
        self.assertEqual(output["samples"][0]["backend_latency_seconds"], 0.25)
        self.assertEqual(backend.calls[0], (
            'Half?\nPlease solve step by step and end with "#### <number>".', 10,
        ))
        self.assertEqual(output["schema_version"], 1)
        self.assertEqual(output["backend_metadata"]["backend"], "fake")
        json.dumps(output, allow_nan=False)

    def test_all_rows_validated_before_any_generation(self):
        valid = {"sample_id": 1, "question": "Question", "answer": "#### 2"}
        invalid_rows = [
            [], {}, [valid, dict(valid)],
            [valid, {"sample_id": "1", "question": "x", "answer": "#### 2"}],
            [valid, {"sample_id": 2, "question": "x", "answer": "reasoning 2"}],
            [valid, {"sample_id": 2, "question": "x", "answer": "#### 1/0"}],
            [valid, {"sample_id": 2, "question": "", "answer": "#### 2"}],
            [valid, {"sample_id": 2, "question": 4, "answer": "#### 2"}],
            [valid, {"sample_id": 2, "question": "x", "answer": None}],
            [valid, {"sample_id": [], "question": "x", "answer": "#### 2"}],
            [valid, {"sample_id": True, "question": "x", "answer": "#### 2"}],
            [valid, {"sample_id": " ", "question": "x", "answer": "#### 2"}],
            [valid, {"question": "x", "answer": "#### 2"}], [valid, None],
        ]
        for rows in invalid_rows:
            with self.subTest(rows=rows):
                backend = FakeBackend([])
                with self.assertRaises(ValueError):
                    evaluate_gsm8k(backend, rows, 10)
                self.assertEqual(backend.calls, [])

    def test_unknown_counts_do_not_change_quality_or_become_zero(self):
        backend = FakeBackend([result(tokens=None, prompt_tokens=None, reason=None)])
        with patch.object(legacy_api, "_timer", fake_clock(1)):
            output = evaluate_gsm8k(backend, [
                {"sample_id": 1, "question": "q", "answer": "#### 2"},
            ], 10)
        self.assertEqual(output["quality"]["accuracy"], 1)
        for key in ("total_generated_tokens", "total_prompt_tokens", "generated_tokens_per_second"):
            self.assertIsNone(output["performance"][key])
        self.assertIsNone(output["samples"][0]["limit_hit"])
        self.assertEqual(output["performance"]["limit_hit_unknown_count"], 1)

    def test_backend_failure_propagates(self):
        backend = FakeBackend([])
        with self.assertRaises(StopIteration):
            evaluate_gsm8k(backend, [
                {"sample_id": 1, "question": "q", "answer": "#### 2"},
            ], 10)


class BenchmarkTests(unittest.TestCase):
    def test_warmup_excluded_and_native_metrics_preserved(self):
        native = {"server_decode_ms": 23, "nested": {"note": "native units"}}
        backend = FakeBackend([
            result(tokens=999), result(tokens=1, metrics=native),
            result(tokens=3), result(tokens=9),
        ])
        with patch.object(legacy_api, "_timer", fake_clock(99, 1, 3, 9)):
            output = benchmark(backend, "prompt", 20)
        performance = output["performance"]
        self.assertEqual(len(backend.calls), 4)
        self.assertEqual(performance["count"], 3)
        self.assertEqual(performance["wall_seconds"], 13)
        self.assertEqual(performance["latency_seconds"]["mean"], 13 / 3)
        self.assertEqual(performance["latency_seconds"]["median"], 3)
        self.assertEqual(performance["latency_seconds"]["p95"], 9)
        self.assertEqual(performance["total_generated_tokens"], 13)
        self.assertEqual(performance["total_prompt_tokens"], 15)
        self.assertEqual(performance["generated_tokens_per_second"], 1)
        self.assertEqual(output["warmup_runs"][0]["phase"], "warmup")
        self.assertEqual(output["measurements"][0]["phase"], "measurement")
        self.assertEqual(output["measurements"][0]["backend_metrics"], native)
        self.assertIsNot(output["measurements"][0]["backend_metrics"], native)
        for key in ("ttft_seconds", "tpot_seconds", "rss_bytes"):
            self.assertIsNone(performance[key])
        self.assertNotIn("quality", output)
        json.dumps(output, allow_nan=False)

    def test_p95_nearest_rank_not_interpolation(self):
        backend = FakeBackend([result() for _ in range(20)])
        with patch.object(legacy_api, "_timer", fake_clock(*range(1, 21))):
            output = benchmark(backend, "prompt", 30, warmup=0, repeats=20)
        self.assertEqual(output["performance"]["latency_seconds"]["p95"], 19)

    def test_partial_unknown_usage_makes_total_unknown(self):
        backend = FakeBackend([result(), result(tokens=None, reason="length")])
        output = benchmark(backend, "p", 2, warmup=0, repeats=2)
        self.assertIsNone(output["performance"]["total_generated_tokens"])
        self.assertIsNone(output["performance"]["generated_tokens_per_second"])
        self.assertEqual(output["performance"]["total_prompt_tokens"], 10)
        self.assertEqual(output["performance"]["limit_hit_count"], 2)
        self.assertEqual(output["measurements"][1]["limit_hit"], True)

    def test_stop_reason_with_unknown_tokens(self):
        backend = FakeBackend([result(tokens=None, reason="stop")])
        output = benchmark(backend, "p", 2, warmup=0, repeats=1)
        self.assertIs(output["measurements"][0]["limit_hit"], False)

    def test_zero_wall_time_does_not_invent_a_rate(self):
        with patch.object(legacy_api, "_timer", Mock(side_effect=[1, 1])):
            output = benchmark(FakeBackend([result(tokens=0)]), "p", 2, warmup=0, repeats=1)
        self.assertIsNone(output["performance"]["generated_tokens_per_second"])

    def test_invalid_arguments_fail_without_generation(self):
        for kwargs in (
            {"warmup": -1}, {"warmup": True}, {"repeats": 0},
            {"repeats": 1.5}, {"max_new_tokens": 0}, {"prompt": ""},
            {"max_new_tokens": True},
        ):
            with self.subTest(kwargs=kwargs):
                backend = FakeBackend([])
                params = {"prompt": "p", "max_new_tokens": 2, **kwargs}
                with self.assertRaises(ValueError):
                    benchmark(backend, **params)
                self.assertEqual(backend.calls, [])

    def test_invalid_backend_counts_and_latency_are_rejected(self):
        for field, value in (
            ("generated_tokens", -1), ("prompt_tokens", 1.5),
            ("generated_tokens", True), ("latency_seconds", float("nan")),
            ("latency_seconds", -1), ("text", None), ("finish_reason", 3),
        ):
            with self.subTest(field=field, value=value):
                generated = result()
                setattr(generated, field, value)
                with self.assertRaises(ValueError):
                    benchmark(FakeBackend([generated]), "p", 2, warmup=0, repeats=1)


if __name__ == "__main__":
    unittest.main()
