"""Integration checks against the REAL local datasets, skipped when absent.

These are the only tests that read actual benchmark data. They verify that the
frozen manifests point at real rows and that every row satisfies the task
adapter contract. When the data is not installed (a clean clone, CI), they skip
rather than fail - the frozen manifests and the offline fixtures already cover
the pure logic elsewhere.
"""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DATA_ROOT = Path(os.environ.get("QWEN35_DATASETS") or "/home/caie/datasets")


def _have_data() -> bool:
    return (DATA_ROOT / "gsm8k").is_dir() and (DATA_ROOT / "svamp").is_dir()


def _have_pyarrow() -> bool:
    try:
        import pyarrow.parquet  # noqa: F401
        return True
    except ImportError:
        return False


REASON = "real benchmark data or pyarrow not installed on this machine"


@unittest.skipUnless(_have_data() and _have_pyarrow(), REASON)
class RealFrozenSplitTests(unittest.TestCase):
    def test_standard_tier_resolves_to_512_rows(self):
        from efficient_llm.data.frozen import load_tier

        tier = load_tier("standard", root=DATA_ROOT)
        self.assertEqual(sorted(tier), ["arc_challenge", "gsm8k", "math", "svamp"])
        self.assertEqual(sum(len(d) for d in tier.values()), 512)
        for name, dataset in tier.items():
            self.assertEqual(len(dataset), 128, name)

    def test_full_tier_resolves_to_the_declared_sizes(self):
        from efficient_llm.data.frozen import load_tier

        tier = load_tier("full", root=DATA_ROOT)
        self.assertEqual(len(tier["gsm8k"]), 1319)
        self.assertEqual(len(tier["math"]), 500)
        self.assertEqual(len(tier["svamp"]), 300)  # V1.1: official SVAMP Test
        self.assertEqual(len(tier["arc_challenge"]), 1172)
        self.assertEqual(sum(len(d) for d in tier.values()), 3291)

    def test_every_full_tier_row_satisfies_its_adapter(self):
        """3291 real rows must all validate; a bad row would poison a run."""
        from efficient_llm.core.benchmark import create_adapter
        from efficient_llm.data.frozen import load_tier
        import efficient_llm.evaluation.tasks  # noqa: F401  (registers adapters)

        tier = load_tier("full", root=DATA_ROOT)
        checked = 0
        for name, dataset in tier.items():
            adapter = create_adapter(name)
            for index, row in enumerate(dataset.normalized_rows()):
                adapter.validate_row(row, index)
                checked += 1
        self.assertEqual(checked, 3291)

    def test_perfect_answers_round_trip_through_each_checker(self):
        from efficient_llm.core.benchmark import create_adapter
        from efficient_llm.data.frozen import load_tier
        from efficient_llm.evaluation.answers import AnswerPolicy
        import efficient_llm.evaluation.tasks  # noqa: F401

        policy = AnswerPolicy()
        tier = load_tier("smoke", root=DATA_ROOT)
        for name, dataset in tier.items():
            adapter = create_adapter(name)
            for row in dataset.normalized_rows():
                sample_id, question, reference = adapter.validate_row(row)
                if name == "arc_challenge":
                    generation = f"The answer is {reference}."
                elif name == "math":
                    generation = f"So the answer is \\boxed{{{reference}}}."
                else:
                    generation = f"Reasoning...\n#### {reference}"
                verdict = adapter.grade(reference, generation, policy=policy, row=row)
                with self.subTest(dataset=name, sample=sample_id):
                    self.assertTrue(verdict["correct"])

    def test_full_split_gold_selfcheck_is_perfect(self):
        """Gold emitted verbatim must score 1.0 on every V1.1 test split."""
        from efficient_llm.core.benchmark import create_adapter
        from efficient_llm.data.frozen import load_tier
        from efficient_llm.evaluation.answers import AnswerPolicy
        from efficient_llm.evaluation.protocol import EvaluationProtocol, GenerationSettings
        from efficient_llm.evaluation.report import evaluate_task
        import efficient_llm.evaluation.tasks  # noqa: F401
        from types import SimpleNamespace

        class GoldBackend:
            def __init__(self, rows, adapter):
                self.gold = []
                for row in rows:
                    _, _, ref = adapter.validate_row(row)
                    if adapter.name == "arc_challenge":
                        self.gold.append(f"The answer is {ref}.")
                    elif adapter.name == "math":
                        self.gold.append(f"\\boxed{{{ref}}}")
                    else:
                        self.gold.append(f"#### {ref}")
                self.index = 0

            def generate(self, prompt, max_new_tokens, **kwargs):
                text = self.gold[self.index]
                self.index += 1
                return SimpleNamespace(text=text, generated_tokens=5, prompt_tokens=10,
                                       latency_seconds=0.01, finish_reason="stop",
                                       backend_metrics={})

            def metadata(self):
                return {"backend": "gold"}

        tasks = ("gsm8k", "math", "svamp", "arc_challenge")
        protocol = EvaluationProtocol(tasks=tasks,
                                      generation=GenerationSettings(max_new_tokens=512),
                                      split="test", answer_policy=AnswerPolicy())
        for name, dataset in load_tier("full", root=DATA_ROOT).items():
            rows = dataset.normalized_rows()
            adapter = create_adapter(name)
            report = evaluate_task(adapter, rows, GoldBackend(rows, adapter), protocol).as_dict()
            with self.subTest(dataset=name):
                self.assertEqual(report["accuracy"], 1.0)
                self.assertEqual(report["coverage"], 1.0)
                self.assertEqual(report["unparseable_predictions"], 0)
                self.assertFalse(report["provisional"])

    def test_wrong_answers_are_rejected(self):
        from efficient_llm.core.benchmark import create_adapter
        from efficient_llm.data.frozen import load_tier
        from efficient_llm.evaluation.answers import AnswerPolicy
        import efficient_llm.evaluation.tasks  # noqa: F401

        policy = AnswerPolicy()
        tier = load_tier("smoke", root=DATA_ROOT)
        for name, dataset in tier.items():
            adapter = create_adapter(name)
            for row in dataset.normalized_rows():
                sample_id, question, reference = adapter.validate_row(row)
                if name == "arc_challenge":
                    wrong = "A" if str(reference) != "A" else "B"
                    generation = f"The answer is {wrong}."
                elif name == "math":
                    generation = "So the answer is \\boxed{9999999}."
                else:
                    generation = "Reasoning...\n#### 9999999"
                verdict = adapter.grade(reference, generation, policy=policy, row=row)
                with self.subTest(dataset=name, sample=sample_id):
                    self.assertFalse(verdict["correct"])

    def test_smoke_prefix_is_stable(self):
        from efficient_llm.data.frozen import load_tier

        a = {k: [s.sample_id for s in d] for k, d in load_tier("smoke", root=DATA_ROOT).items()}
        b = {k: [s.sample_id for s in d] for k, d in load_tier("smoke", root=DATA_ROOT).items()}
        self.assertEqual(a, b)
        for name, ids in a.items():
            self.assertEqual(len(ids), 6, name)


if __name__ == "__main__":
    unittest.main()
