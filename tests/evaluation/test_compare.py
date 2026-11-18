"""Tests for paired run comparison (McNemar + paired bootstrap CI)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from efficient_llm.evaluation.compare import (  # noqa: E402
    ComparisonError,
    assert_comparable,
    compare_records,
    mcnemar_exact,
    minimum_detectable_difference,
    paired_bootstrap,
    wilson_interval,
)

TASKS = ("gsm8k", "math", "svamp", "arc_challenge")


def make_record(*, correct_by_task, split="dev", tier="smoke", budget=512, ids=None):
    """A minimal run record with per-sample correctness."""
    ids = ids or [str(i) for i in range(6)]
    per_task, data = {}, {}
    for task in TASKS:
        answers = correct_by_task.get(task, [True] * len(ids))
        per_task[task] = {
            "dataset": task, "split": split, "total": len(ids),
            "samples": [{"sample_id": sid, "correct": answers[i]} for i, sid in enumerate(ids)],
        }
        data[task] = {"dataset": task, "split": split, "sample_ids": list(ids)}
    return {
        "protocol_version": "benchmark-protocol-v1_1",
        "protocol": {"protocol_version": "benchmark-protocol-v1_1", "split": split,
                     "tier": {"name": tier}},
        "generation": {"max_new_tokens": budget, "temperature": 0.0, "do_sample": False,
                       "top_p": 1.0, "top_k": 0},
        "max_token_budget": budget,
        "model": {"model_id": "qwen35-4b", "quantization": "GGUF"},
        "data": data, "per_task": per_task,
    }


def write(record):
    handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(record, handle)
    handle.close()
    return Path(handle.name)


class ComparabilityTests(unittest.TestCase):
    def test_identical_protocol_is_comparable(self):
        a = make_record(correct_by_task={})
        self.assertTrue(assert_comparable(a, a)["ok"])

    def test_different_budget_is_refused(self):
        a = make_record(correct_by_task={}, budget=512)
        b = make_record(correct_by_task={}, budget=64)
        with self.assertRaisesRegex(ComparisonError, "max_new_tokens"):
            assert_comparable(a, b)

    def test_different_tier_is_refused(self):
        a = make_record(correct_by_task={}, tier="smoke")
        b = make_record(correct_by_task={}, tier="full", split="test")
        with self.assertRaises(ComparisonError):
            assert_comparable(a, b)

    def test_different_sample_ids_are_refused(self):
        a = make_record(correct_by_task={}, ids=[str(i) for i in range(6)])
        b = make_record(correct_by_task={}, ids=[str(i) for i in range(3, 9)])
        with self.assertRaisesRegex(ComparisonError, "sample IDs"):
            assert_comparable(a, b)

    def test_different_protocol_version_is_refused(self):
        a = make_record(correct_by_task={})
        b = make_record(correct_by_task={})
        b["protocol_version"] = "benchmark-protocol-v1"
        b["protocol"]["protocol_version"] = "benchmark-protocol-v1"
        with self.assertRaisesRegex(ComparisonError, "protocol_version"):
            assert_comparable(a, b)


class StatisticsTests(unittest.TestCase):
    def test_mcnemar_uses_discordant_pairs(self):
        # symmetric discordance -> p = 1
        self.assertAlmostEqual(mcnemar_exact(5, 5), 1.0)
        # all discordance one way -> strongly significant
        self.assertLess(mcnemar_exact(0, 10), 0.01)
        self.assertIsNone(mcnemar_exact(0, 0))

    def test_bootstrap_is_deterministic_for_a_fixed_seed(self):
        pairs = [(True, False), (False, True), (True, True), (False, False)] * 5
        first = paired_bootstrap(pairs, seed=3407, resamples=500)
        second = paired_bootstrap(pairs, seed=3407, resamples=500)
        self.assertEqual(first["ci95"], second["ci95"])

    def test_bootstrap_rejects_absurd_resample_counts(self):
        with self.assertRaises(ComparisonError):
            paired_bootstrap([(True, False)], resamples=5)

    def test_wilson_interval_brackets_the_estimate(self):
        low, high = wilson_interval(50, 100)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)

    def test_resolution_shrinks_with_n(self):
        small = minimum_detectable_difference(6)
        large = minimum_detectable_difference(1319)
        self.assertGreater(small, large)


class CompareReportTests(unittest.TestCase):
    def test_four_separate_benchmarks_and_no_aggregate(self):
        a = make_record(correct_by_task={})
        b = make_record(correct_by_task={"gsm8k": [False] * 6})
        report = compare_records(write(a), write(b), resamples=500)
        self.assertIsNone(report["aggregate"])
        self.assertEqual(sorted(report["per_benchmark"]), sorted(TASKS))
        gsm = report["per_benchmark"]["gsm8k"]
        self.assertAlmostEqual(gsm["accuracy"]["A"], 1.0)
        self.assertAlmostEqual(gsm["accuracy"]["B"], 0.0)
        self.assertAlmostEqual(gsm["delta"], 1.0)
        self.assertEqual(gsm["paired"]["only_A"], 6)

    def test_ci_and_p_value_present(self):
        a = make_record(correct_by_task={})
        b = make_record(correct_by_task={"gsm8k": [False, False, False, True, True, True]})
        report = compare_records(write(a), write(b), resamples=500)
        gsm = report["per_benchmark"]["gsm8k"]
        self.assertEqual(len(gsm["bootstrap_ci95"]), 2)
        self.assertIsNotNone(gsm["mcnemar_exact_p"])
        self.assertEqual(gsm["n_paired"], 6)
        self.assertIn("min_detectable_difference_95", gsm)

    def test_identical_runs_show_zero_difference(self):
        a = make_record(correct_by_task={})
        report = compare_records(write(a), write(a), resamples=300)
        for task, body in report["per_benchmark"].items():
            with self.subTest(task=task):
                self.assertEqual(body["delta"], 0.0)
                self.assertEqual(body["paired"]["only_A"], 0)
                self.assertEqual(body["paired"]["only_B"], 0)

    def test_unscored_samples_are_skipped_not_counted_as_wrong(self):
        a = make_record(correct_by_task={})
        b = make_record(correct_by_task={})
        b["per_task"]["gsm8k"]["samples"][0]["correct"] = None
        report = compare_records(write(a), write(b), resamples=300)
        gsm = report["per_benchmark"]["gsm8k"]
        self.assertEqual(gsm["n_paired"], 5)
        self.assertEqual(gsm["skipped_unscored"], 1)

    def test_incomparable_runs_raise(self):
        a = make_record(correct_by_task={}, budget=512)
        b = make_record(correct_by_task={}, budget=64)
        with self.assertRaises(ComparisonError):
            compare_records(write(a), write(b), resamples=300)


if __name__ == "__main__":
    unittest.main()
