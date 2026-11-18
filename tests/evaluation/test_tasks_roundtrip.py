"""All four task adapters round-trip a mock backend, offline, with fixtures."""
import json
import unittest

from tests.evaluation.support import MockBackend, ScriptedClock, arc_row, math_row, svamp_row, gsm8k_row

from efficient_llm.data.loaders import load_fixture
from efficient_llm.evaluation.protocol import EvaluationProtocol, GenerationSettings
from efficient_llm.evaluation.report import evaluate_task, evaluate_tasks
from efficient_llm.evaluation.tasks import create_adapter

TASKS = ("gsm8k", "math", "svamp", "arc_challenge")


def protocol(*, tasks=TASKS, max_new_tokens=64):
    return EvaluationProtocol(tasks=tuple(tasks), generation=GenerationSettings(max_new_tokens=max_new_tokens))


class AdapterRegistryTests(unittest.TestCase):
    def test_every_task_has_an_adapter(self):
        for task in TASKS:
            with self.subTest(task=task):
                adapter = create_adapter(task)
                self.assertEqual(adapter.name, task)
                self.assertIn("{question}", adapter.prompt_rule()["template"])

    def test_adapters_are_pure_and_reusable(self):
        first, second = create_adapter("gsm8k"), create_adapter("gsm8k")
        self.assertIs(type(first), type(second))
        self.assertEqual(first.as_dict(), second.as_dict())


class RoundTripTests(unittest.TestCase):
    def run_task(self, task, answers, **kwargs):
        rows = [dict(row) for row in load_fixture(task).rows]
        backend = MockBackend(answers)
        report = evaluate_task(create_adapter(task), rows, backend, protocol(tasks=[task], **kwargs))
        return report, backend, rows

    def test_gsm8k_round_trip(self):
        report, backend, rows = self.run_task("gsm8k", ["#### 24"] * 6)
        self.assertEqual(report.total, 6)
        self.assertEqual(report.correct, 1)
        self.assertEqual(report.checking["methods"], ["numeric_decimal"])
        self.assertIn("Please solve step by step", backend.calls[0]["prompt"])

    def test_svamp_round_trip(self):
        report, _, _ = self.run_task("svamp", ["#### 7"] * 6)
        self.assertEqual(report.total, 6)
        self.assertEqual(report.correct, 1)
        self.assertEqual(report.graded, 6)

    def test_math_round_trip_records_method(self):
        report, backend, _ = self.run_task("math", [r"$\boxed{5/6}$"] * 6)
        self.assertEqual(report.total, 6)
        self.assertIn("boxed", backend.calls[0]["prompt"])
        self.assertTrue(report.checking["methods"])

    def test_arc_round_trip(self):
        report, backend, rows = self.run_task("arc_challenge", ["B"] * 6)
        self.assertEqual(report.total, 6)
        # Fixture answers are B, A, C, B, B, B: four of the six are B.
        self.assertEqual(report.correct, 4)
        self.assertIn("A. ", backend.calls[0]["prompt"])
        self.assertIn("letter", backend.calls[0]["prompt"])

    def test_all_four_together_keep_accuracies_separate(self):
        datasets = {task: [dict(row) for row in load_fixture(task).rows] for task in TASKS}
        adapters = {task: create_adapter(task) for task in TASKS}
        backend = MockBackend(["#### 24"] * 6 + [r"$\boxed{5/6}$"] * 6 + ["#### 7"] * 6 + ["B"] * 6)
        result = evaluate_tasks(adapters, datasets, backend, protocol())
        self.assertEqual(sorted(result["per_task"]), sorted(TASKS))
        self.assertIsNone(result["aggregate_accuracy"])
        self.assertNotIn("accuracy", result)
        for task in TASKS:
            entry = result["per_task"][task]
            self.assertIsInstance(entry["accuracy"], float)
        accuracies = {task: result["per_task"][task]["accuracy"] for task in TASKS}
        self.assertEqual(accuracies["gsm8k"], 1 / 6)
        self.assertEqual(accuracies["arc_challenge"], 4 / 6)
        json.dumps(result, allow_nan=False)

    def test_prompt_order_follows_rows_and_budget_is_declared(self):
        report, backend, rows = self.run_task("gsm8k", ["#### 24"] * 6, max_new_tokens=99)
        self.assertEqual(len(backend.calls), 6)
        self.assertTrue(all(call["max_new_tokens"] == 99 for call in backend.calls))
        self.assertIn(rows[0]["question"], backend.calls[0]["prompt"])


class ValidationTests(unittest.TestCase):
    def test_bad_rows_fail_before_any_generation(self):
        adapter = create_adapter("gsm8k")
        for bad in ({"sample_id": 1, "question": "q", "answer": "no answer"},
                    {"sample_id": 1, "question": "", "answer": "#### 2"},
                    {"sample_id": True, "question": "q", "answer": "#### 2"},
                    {"sample_id": 1, "question": "q"}):
            with self.subTest(bad=bad):
                backend = MockBackend([])
                with self.assertRaises(ValueError):
                    evaluate_task(adapter, [bad], backend, protocol(tasks=["gsm8k"]))
                self.assertEqual(backend.calls, [])

    def test_duplicate_ids_are_refused(self):
        backend = MockBackend([])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_task(create_adapter("gsm8k"), [gsm8k_row(1), gsm8k_row(1)], backend,
                          protocol(tasks=["gsm8k"]))
        self.assertEqual(backend.calls, [])

    def test_arc_row_without_choices_is_refused(self):
        backend = MockBackend([])
        with self.assertRaises(ValueError):
            evaluate_task(create_adapter("arc_challenge"),
                          [{"sample_id": 1, "question": "q", "answer": "A"}], backend,
                          protocol(tasks=["arc_challenge"]))
        self.assertEqual(backend.calls, [])

    def test_math_row_without_box_is_refused(self):
        backend = MockBackend([])
        with self.assertRaises(ValueError):
            evaluate_task(create_adapter("math"), [math_row(answer="")], backend, protocol(tasks=["math"]))
        self.assertEqual(backend.calls, [])

    def test_math_bare_answer_falls_back_to_the_whole_string(self):
        # A missing \\boxed{} must not crash validation; the unboxed answer becomes
        # the reference, which is recorded rather than silently repaired.
        backend = MockBackend(["5"])
        report = evaluate_task(create_adapter("math"), [math_row(answer="5")], backend,
                               protocol(tasks=["math"]))
        self.assertEqual(report.correct, 1)

    def test_svamp_bare_number_answer_is_accepted(self):
        backend = MockBackend(["#### 7"])
        report = evaluate_task(create_adapter("svamp"), [svamp_row(answer="7")], backend,
                               protocol(tasks=["svamp"]))
        self.assertEqual(report.correct, 1)


if __name__ == "__main__":
    unittest.main()
