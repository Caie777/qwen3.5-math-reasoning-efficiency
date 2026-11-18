"""Pure synthetic experiment artifacts; no models, datasets, or generation."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import compare_experiments as comparison
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402
import efficient_llm.core.common as common  # noqa: E402


def fixture(method="hybrid", data_hash="same-dev"):
    return {
        "config.json": {"method": method, "placement": "qv", "rank": 8, "guided_rank": 3,
                        "random_rank": 5, "alpha": 8, "config_hash": "config-" + method},
        "train_metrics.json": {"completed_steps": 7, "start_loss": 2.2, "final_loss": 1.8,
                               "min_loss": 1.5, "train_loss": 1.9, "trainable_parameters": 1234,
                               "train_seconds": 30, "peak_rss_bytes": 1024},
        "dev_summary.json": {"config": {"split": "train", "sample_ids": [5, 7, 9], "max_new_tokens": 128},
                             "data_hash": data_hash, "correct": 2, "total": 3, "accuracy": 2 / 3,
                             "limit_hit": 1, "possible_truncation": 1, "mean_generated_tokens": 80,
                             "median_generated_tokens": 70, "total_generation_seconds": 60,
                             "mean_latency_seconds": 20, "median_latency_seconds": 18,
                             "prompt_rule": common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE,
                             "truncation_rule": TRUNCATION_RULE, "integrity": {"passed": True}},
        "provenance.json": {"sampling": {"dev_content_sha256": data_hash}, "base_identity": {"sha256": "base"},
                            "tokenizer_identity": {"sha256": "tokenizer"}, "config_hash": "config-" + method},
        "integrity.json": {"passed": True},
    }


class TestCompareExperiments(unittest.TestCase):
    def setUp(self):
        temporary_root = common.ROOT / "outputs/peft_experiments/_patch_v2"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_run(self, name, artifacts=None):
        root = self.root / name
        root.mkdir()
        for filename, value in (fixture() if artifacts is None else artifacts).items():
            (root / filename).write_text(json.dumps(value))
        return root

    def test_arbitrary_dirs_all_metrics_and_compatibility(self):
        a = self.write_run("run-a")
        b = self.write_run("run-b", fixture("vanilla"))
        before = {p: p.read_bytes() for root in (a, b) for p in root.iterdir()}
        report = comparison.compare_experiments([a, b])
        self.assertTrue(report["all_compatible"])
        run = report["runs"][0]
        self.assertEqual(run["random_rank"], 5)
        self.assertEqual(run["trainable_parameters"], 1234)
        self.assertEqual(run["dev_total"], 3)
        self.assertEqual(run["train_seconds"], 30)
        self.assertEqual(run["generation_seconds"], 60)
        self.assertEqual(run["start_loss"], 2.2)
        self.assertEqual(run["final_loss"], 1.8)
        self.assertNotIn("winner", report)
        table = comparison.comparison_table(report)
        self.assertIn("tokens(median)", table)
        self.assertIn("no winner selected", table)
        self.assertEqual(before, {p: p.read_bytes() for p in before})

    def test_different_split_hash_order_length_or_protocol_incompatible(self):
        a = self.write_run("base")
        for index, (key, value) in enumerate([("data_hash", "other"), ("split", "test"),
                                            ("sample_ids", [9, 7, 5]), ("max_new_tokens", 256),
                                            ("prompt_rule", "different")]):
            data = fixture()
            target = data["dev_summary.json"] if key in ("data_hash", "prompt_rule") else data["dev_summary.json"]["config"]
            target[key] = value
            b = self.write_run(f"different-{index}", data)
            result = comparison.compare_experiments([a, b])
            pair = result["compatibility"][0]
            self.assertEqual(result["all_compatible"], key in ("data_hash", "sample_ids"))
            self.assertFalse(pair["paired_comparable"])
            self.assertTrue(pair["display_eligible"])
            self.assertTrue(any(reason.startswith("different:") for reason in pair["reasons"]))

    def test_different_sample_sets_and_sizes_display_unpaired_without_invalidating(self):
        a = self.write_run("first")
        data = fixture("vanilla", "different-content")
        data["dev_summary.json"].update(total=2, correct=1, accuracy=.5)
        data["dev_summary.json"]["config"]["sample_ids"] = [11, 12]
        b = self.write_run("second", data)
        result = comparison.compare_experiments([a, b])
        pair = result["compatibility"][0]
        self.assertTrue(result["all_compatible"])
        self.assertTrue(all(run["status"] == "complete" for run in result["runs"]))
        self.assertTrue(pair["display_eligible"])
        self.assertTrue(pair["compatible"])
        self.assertFalse(pair["same_ordered_sample_ids"])
        self.assertTrue(pair["different_sample_set"])
        self.assertFalse(pair["paired_comparable"])
        self.assertFalse(pair["protocol_warnings"])
        table = comparison.comparison_table(result)
        self.assertIn("paired_comparable=False", table)
        self.assertIn("different_sample_set=True", table)
        self.assertNotIn("winner", result)

    def test_same_ids_need_matching_hash_and_protocol_for_strict_pairing(self):
        a = self.write_run("first")
        b = self.write_run("same", fixture("vanilla"))
        pair = comparison.compare_experiments([a, b])["compatibility"][0]
        self.assertTrue(pair["same_ordered_sample_ids"])
        self.assertTrue(pair["paired_comparable"])
        self.assertFalse(pair["different_sample_set"])
        data = fixture("tara", "changed-hash")
        c = self.write_run("changed", data)
        pair = comparison.compare_experiments([a, c])["compatibility"][0]
        self.assertTrue(pair["same_ordered_sample_ids"])
        self.assertTrue(pair["compatible"])
        self.assertFalse(pair["paired_comparable"])
        self.assertIn("different:data_hash", pair["data_warnings"])

    def test_reordered_same_set_distinct_from_different_sample_set(self):
        a = self.write_run("first")
        data = fixture()
        data["dev_summary.json"]["config"]["sample_ids"].reverse()
        b = self.write_run("reordered", data)
        pair = comparison.compare_experiments([a, b])["compatibility"][0]
        self.assertTrue(pair["compatible"])
        self.assertTrue(pair["same_sample_set_different_order"])
        self.assertFalse(pair["different_sample_set"])
        self.assertFalse(pair["same_ordered_sample_ids"])
        self.assertFalse(pair["paired_comparable"])

    def test_unknown_identity_never_claims_compatible(self):
        a = self.write_run("base")
        data = fixture()
        del data["provenance.json"]["tokenizer_identity"]
        b = self.write_run("unknown", data)
        result = comparison.compare_experiments([a, b])
        self.assertIn("unknown:tokenizer_identity", result["compatibility"][0]["reasons"])
        self.assertFalse(result["all_compatible"])

    def test_incomplete_and_failed_integrity_visible_not_silently_dropped(self):
        missing = fixture()
        del missing["train_metrics.json"]
        a = self.write_run("missing", missing)
        failed = fixture()
        failed["integrity.json"]["passed"] = False
        b = self.write_run("failed", failed)
        report = comparison.compare_experiments([a, b])
        self.assertEqual(len(report["runs"]), 2)
        self.assertEqual(report["runs"][0]["status"], "incomplete")
        self.assertEqual(report["runs"][1]["status"], "invalid")
        self.assertIn("incomplete_or_invalid_run", report["compatibility"][0]["reasons"])

    def test_incoherent_metrics_and_config_receipts_invalid(self):
        for index, mutation in enumerate(("accuracy", "runtime", "config", "dev_integrity")):
            data = fixture()
            if mutation == "accuracy":
                data["dev_summary.json"]["accuracy"] = 1
            elif mutation == "runtime":
                data["train_metrics.json"]["train_seconds"] = -1
            elif mutation == "config":
                data["provenance.json"]["config_hash"] = "changed"
            else:
                data["dev_summary.json"]["integrity"] = {}
            run = self.write_run(str(index), data)
            self.assertEqual(comparison.read_experiment(run)["status"], "invalid")

    def test_rank_fallback_and_table_escaping(self):
        data = fixture()
        del data["config.json"]["random_rank"]
        data["config.json"]["placement"] = "custom|q\nv"
        run = self.write_run("custom", data)
        report = comparison.compare_experiments([run])
        self.assertEqual(report["runs"][0]["random_rank"], 5)
        self.assertIn("custom\\|q v", comparison.comparison_table(report))

    def test_cli_json_exclusive_output_and_stdout_table(self):
        run = self.write_run("run")
        out = self.root / "comparison.json"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(comparison.main([str(run), "--output-json", str(out)]), 0)
        self.assertIn("dev accuracy", stdout.getvalue())
        result = json.loads(out.read_text())
        self.assertEqual(len(result["runs"]), 1)
        original = out.read_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            comparison.main([str(run), "--output-json", str(out)])
        self.assertEqual(out.read_bytes(), original)
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            comparison.main([str(run), "--format", "json"])
        self.assertEqual(json.loads(stdout.getvalue())["runs"][0]["method"], "hybrid")

    def test_empty_and_duplicate_input_refused(self):
        with self.assertRaises(ValueError):
            comparison.compare_experiments([])
        run = self.write_run("run")
        with self.assertRaises(ValueError):
            comparison.compare_experiments([run, run])


if __name__ == "__main__":
    unittest.main()
