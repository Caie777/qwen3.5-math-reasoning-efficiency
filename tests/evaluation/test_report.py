"""Result record honesty: separate accuracies, completion/truncation rates, None metrics."""
import json
import unittest

from tests.evaluation.support import MockBackend, ScriptedClock, gsm8k_row

from efficient_llm.evaluation.protocol import EvaluationProtocol, GenerationSettings
from efficient_llm.evaluation.report import evaluate_task, evaluate_tasks, evaluate_tasks as run_all
from efficient_llm.evaluation.tasks import create_adapter

TASKS = ("gsm8k", "math", "svamp", "arc_challenge")


def protocol(tasks=("gsm8k",), max_new_tokens=10):
    return EvaluationProtocol(tasks=tuple(tasks), generation=GenerationSettings(max_new_tokens=max_new_tokens))


class SeparateAccuracyTests(unittest.TestCase):
    def test_four_accuracies_are_never_merged(self):
        from efficient_llm.data.loaders import load_fixture

        datasets = {task: [dict(row) for row in load_fixture(task).rows] for task in TASKS}
        adapters = {task: create_adapter(task) for task in TASKS}
        backend = MockBackend(["#### 24"] * 6 + [r"$\boxed{5/6}$"] * 6 + ["#### 7"] * 6 + ["B"] * 6)
        result = evaluate_tasks(adapters, datasets, backend, protocol(tasks=TASKS))
        self.assertIsNone(result["aggregate_accuracy"])
        text = json.dumps(result, allow_nan=False)
        self.assertIn("aggregate_note", text)
        # Each benchmark's accuracy is derivable from its own counts, independently.
        for task, entry in result["per_task"].items():
            with self.subTest(task=task):
                self.assertAlmostEqual(entry["accuracy"], entry["correct"] / entry["graded"])


class RateTests(unittest.TestCase):
    def test_completion_and_truncation_rates_from_measured_counts(self):
        backend = MockBackend(["#### 2", "", "#### 2"], tokens=10, reason="stop")
        report = evaluate_task(create_adapter("gsm8k"), [gsm8k_row(i) for i in range(3)], backend,
                               protocol(max_new_tokens=10))
        entry = report.as_dict()
        self.assertEqual(entry["completion"]["measured"], 3)
        self.assertEqual(entry["completion"]["completed"], 2)
        self.assertAlmostEqual(entry["completion"]["rate"], 2 / 3)
        # tokens == max_new_tokens on every sample -> every sample hit the limit
        self.assertAlmostEqual(entry["truncation"]["rate"], 1.0)

    def test_unknown_token_counts_make_rates_none(self):
        backend = MockBackend(["#### 2"], tokens=None, reason=None)
        entry = evaluate_task(create_adapter("gsm8k"), [gsm8k_row(1)], backend,
                              protocol(max_new_tokens=10)).as_dict()
        self.assertIsNone(entry["completion"]["rate"])
        self.assertIsNone(entry["truncation"]["rate"])
        self.assertIn("not computable", entry["completion"]["reason"])
        self.assertIn("not computable", entry["truncation"]["reason"])

    def test_explicit_length_reason_counts_as_truncation(self):
        backend = MockBackend(["#### 2"], tokens=2, reason="length")
        entry = evaluate_task(create_adapter("gsm8k"), [gsm8k_row(1)], backend,
                              protocol(max_new_tokens=10)).as_dict()
        self.assertAlmostEqual(entry["truncation"]["rate"], 1.0)


class FailureTests(unittest.TestCase):
    def test_backend_failure_is_recorded_not_swallowed(self):
        backend = MockBackend([], failure=RuntimeError("server exploded"))
        report = evaluate_task(create_adapter("gsm8k"), [gsm8k_row(1)], backend, protocol())
        entry = report.as_dict()
        self.assertEqual(entry["failed_samples"], 1)
        self.assertIsNone(entry["accuracy"])
        self.assertEqual(report.samples[0]["error_type"], "backend_error")
        self.assertIn("server exploded", report.samples[0]["error"])
        self.assertIsNone(report.samples[0]["correct"])

    def test_status_reflects_failures(self):
        from efficient_llm.data.loaders import load_fixture

        adapter = create_adapter("gsm8k")
        datasets = {"gsm8k": [dict(row) for row in load_fixture("gsm8k").rows]}
        result = evaluate_tasks({"gsm8k": adapter}, datasets,
                                MockBackend([], failure=RuntimeError("boom")), protocol())
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual(result["failed_samples"], 6)

    def test_partial_failure_keeps_graded_accuracy_of_the_rest(self):
        class Flaky:
            def __init__(self):
                self.n = 0

            def generate(self, prompt, max_new_tokens=256):
                self.n += 1
                if self.n == 2:
                    raise RuntimeError("transient")
                return MockBackend(["#### 2"]).generate(prompt, max_new_tokens)

            def metadata(self):
                return {"backend": "flaky"}

        report = evaluate_task(create_adapter("gsm8k"), [gsm8k_row(i) for i in range(3)], Flaky(),
                               protocol(max_new_tokens=4))
        entry = report.as_dict()
        self.assertEqual(entry["graded"], 2)
        self.assertEqual(entry["correct"], 2)
        self.assertEqual(entry["accuracy"], 1.0)
        self.assertEqual(entry["failed_samples"], 1)


class PerformanceTests(unittest.TestCase):
    def test_measured_latency_and_tokens_with_unmeasurable_metrics_none(self):
        result = run_all({"gsm8k": create_adapter("gsm8k")}, {"gsm8k": [gsm8k_row(i) for i in range(3)]},
                         MockBackend(["#### 2"] * 3, tokens=4), protocol(), clock=ScriptedClock([1, 2, 3]))
        perf = result["performance"]
        self.assertEqual(perf["count"], 3)
        self.assertEqual(perf["wall_seconds"], 6)
        self.assertEqual(perf["latency_seconds"]["p95"], 3)
        self.assertEqual(perf["total_generated_tokens"], 12)
        self.assertEqual(perf["total_prompt_tokens"], 36)
        for key in ("ttft_seconds", "tpot_seconds", "rss_bytes"):
            with self.subTest(key=key):
                self.assertIsNone(perf[key])
        json.dumps(result, allow_nan=False)

    def test_unknown_token_counts_keep_totals_none(self):
        backend = MockBackend(["#### 2"] * 2, tokens=None)
        result = run_all({"gsm8k": create_adapter("gsm8k")}, {"gsm8k": [gsm8k_row(i) for i in range(2)]},
                         backend, protocol(), clock=ScriptedClock([1, 1]))
        perf = result["performance"]
        self.assertIsNone(perf["total_generated_tokens"])
        self.assertIsNone(perf["generated_tokens_per_second"])
        self.assertIsNotNone(perf["wall_seconds"])

    def test_zero_wall_time_does_not_invent_a_rate(self):
        backend = MockBackend(["#### 2"], tokens=5)
        result = run_all({"gsm8k": create_adapter("gsm8k")}, {"gsm8k": [gsm8k_row(1)]},
                         backend, protocol(), clock=ScriptedClock([0]))
        self.assertIsNone(result["performance"]["generated_tokens_per_second"])


class RecordShapeTests(unittest.TestCase):
    def test_required_protocol_identity_is_present(self):
        result = run_all({"gsm8k": create_adapter("gsm8k")}, {"gsm8k": [gsm8k_row(1)]},
                         MockBackend(["#### 2"]), protocol(), clock=ScriptedClock([1]))
        self.assertEqual(result["protocol"]["generation"]["max_new_tokens"], 10)
        self.assertIn("max_new_tokens", result["protocol"]["generation"])
        self.assertEqual(result["protocol"]["split"], "test")
        self.assertEqual(len(result["protocol_sha256"]), 64)
        self.assertIn("methodology", result)
        self.assertIsNotNone(result["protocol"]["answer_policy"]["math_checker"]["method"])

    def test_per_sample_records_carry_grading_evidence(self):
        result = run_all({"gsm8k": create_adapter("gsm8k")}, {"gsm8k": [gsm8k_row(1)]},
                         MockBackend(["#### 2"]), protocol(), clock=ScriptedClock([1]))
        sample = result["samples"][0]
        for key in ("sample_id", "question", "prompt", "text", "prediction", "correct",
                    "grading", "generated_tokens", "latency_seconds", "limit_hit", "error_type"):
            with self.subTest(key=key):
                self.assertIn(key, sample)
        self.assertIsNone(sample["error_type"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
