"""Synthetic/mocked tests for the full GSM8K base-vs-LoRA benchmark.

No real dataset, model, tokenizer, generation or 1319-question run is used.
"""
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gsm8k_full_benchmark as bench
from efficient_llm.core.common import ROOT  # noqa: E402


class FakeTokenizer:
    name_or_path = bench.BASE_NAME
    vocab_size = 11
    bos_token_id = 1
    eos_token_id = 7
    pad_token_id = 7
    unk_token_id = None
    padding_side = truncation_side = "right"
    chat_template = "frozen-template"

    def __len__(self):
        return 11

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["add_generation_prompt"] is True
        return "user:" + messages[0]["content"] + "assistant:"

    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        return {"input_ids": [1, 2, 3, len(text) % 5 + 1]}


class FakeGeneration:
    def __init__(self):
        self.eos_token_id = self.pad_token_id = None

    def to_dict(self):
        return {"num_beams": None, "num_return_sequences": None, "do_sample": None,
                "eos_token_id": self.eos_token_id, "pad_token_id": self.pad_token_id,
                "use_cache": True, "transformers_version": "metadata-only",
                "_from_model_config": True}


class FakeDataset:
    column_names = ["question", "answer"]

    def __init__(self, size):
        self.rows = [{"question": f"question {index}",
                      "answer": f"work #### {100 + index}", "sample_id": index}
                     for index in range(size)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def fake_lora(root):
    return {"adapter_path": str(Path(root) / "fake_lora_adapter"),
            "trained_adapter_sha256": "a" * 64, "adapter_bytes": 1,
            "training_global_step": 50, "initial_adapter_sha256": "b" * 64,
            "residual_path": None, "residual_sha256": None}


class BenchmarkTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / "outputs", prefix="smoke_test_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.snapshot = self.root / "snapshot/revision"
        self.snapshot.mkdir(parents=True)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.snapshot / name).write_text("{}")

    def frozen_environment(self, size=1319):
        stack = ExitStack()
        stack.enter_context(patch.object(
            bench, "cached_base_identity",
            return_value=({"name_or_path": bench.BASE_NAME, "cached_revision": "revision"},
                          self.snapshot)))
        stack.enter_context(patch.object(bench, "cached_snapshot", return_value=self.snapshot))
        stack.enter_context(patch.object(bench.common, "load_tokenizer",
                                         return_value=FakeTokenizer()))
        stack.enter_context(patch.object(bench, "base_generation_config",
                                         return_value=FakeGeneration()))
        stack.enter_context(patch.object(bench, "full_dataset",
                                         return_value=FakeDataset(size)))
        stack.enter_context(patch.object(bench, "lora_artifact",
                                         return_value=fake_lora(self.root)))
        stack.enter_context(patch.object(bench, "protocol_reference", return_value=None))
        stack.enter_context(patch.object(bench, "_datasets_cache_dir", return_value="/cache"))
        return stack


class ManifestTests(BenchmarkTestCase):
    def test_manifest_is_deterministic_and_uses_natural_order(self):
        with self.frozen_environment(1319):
            first = bench.build_manifest(3, "smoke")
            second = bench.build_manifest(3, "smoke")
        self.assertEqual(first, second)
        self.assertEqual(first["ordered_sample_ids"], [0, 1, 2])
        self.assertEqual([row["sample_id"] for row in first["rows"]], [0, 1, 2])
        self.assertEqual(first["rows"][1]["gt"], "101")
        self.assertEqual(first["scope"], "smoke")
        self.assertEqual(first["expected_rows"], 3)
        self.assertEqual(first["content_sha256"], bench._hash_json(first["rows"]))
        self.assertEqual(first["protocol_sha256"], bench.protocol_sha256(first))
        self.assertEqual(first["dataset"]["num_rows"], 1319)
        self.assertEqual(first["dataset"]["natural_order"], True)

    def test_greedy_defaults_are_recorded_explicitly(self):
        with self.frozen_environment(1319):
            manifest = bench.build_manifest(1, "smoke")
        generation = manifest["model_generation_config"]
        self.assertEqual(generation["num_beams"], 1)
        self.assertEqual(generation["num_return_sequences"], 1)
        self.assertIs(generation["do_sample"], False)
        kwargs = manifest["explicit_generation_kwargs"]
        self.assertIs(kwargs["do_sample"], False)
        self.assertEqual(kwargs["max_new_tokens"], bench.MAX_NEW_TOKENS)
        self.assertEqual(manifest["threads"], bench.THREADS)
        self.assertEqual(manifest["max_new_tokens"], 256)

    def test_full_scope_requires_1319_and_smoke_is_bounded(self):
        with self.frozen_environment(1319):
            with self.assertRaises(ValueError):
                bench.build_manifest(3, "full")
            with self.assertRaises(ValueError):
                bench.build_manifest(0, "smoke")
            with self.assertRaises(ValueError):
                bench.build_manifest(9, "smoke")


class PreflightTests(BenchmarkTestCase):
    def test_manifest_is_immutable_and_drift_is_refused(self):
        out = self.root / "smoke_out"
        with self.frozen_environment(1319):
            manifest = bench.preflight(out, 2, "smoke")
            self.assertTrue((out / "manifest.json").is_file())
            self.assertEqual(bench.preflight(out, 2, "smoke"), manifest)
            tampered = json.loads((out / "manifest.json").read_text())
            tampered["content_sha256"] = "0" * 64
            (out / "manifest.json").write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError, "drift"):
                bench.preflight(out, 2, "smoke")

    def test_output_root_protects_formal_tree_and_smoke_names(self):
        with self.assertRaises(ValueError):
            bench.validate_output_root(ROOT / "outputs/tara/new_benchmark", "full")
        bench.validate_output_root(self.root / "smoke_ok", "smoke")
        with self.assertRaises(ValueError):
            bench.validate_output_root(self.root / "plain_dir", "smoke")
        with self.assertRaises(ValueError):
            bench.validate_output_root(self.root / "plain_smoke", "full")

    def test_existing_unrelated_directory_is_refused(self):
        out = self.root / "smoke_existing"
        out.mkdir()
        (out / "notes.txt").write_text("x")
        with self.assertRaises(FileExistsError):
            bench.validate_output_root(out, "smoke")


class ResumeTests(BenchmarkTestCase):
    def make_row(self, manifest, dataset, index, method="base", **overrides):
        gt = bench.extract_ground_truth(dataset[index]["answer"])
        row = {"method": method, "sample_id": index, "question": dataset[index]["question"],
               "gt": gt, "pred": gt, "correct": True, "text": f"#### {gt}",
               "prompt_tokens": manifest["rows"][index]["prompt_tokens"],
               "generated_tokens": 5, "limit_hit": False, "possible_truncation": False,
               "latency_seconds": 0.1, "tokens_per_second": 50.0,
               "prompt_sha256": manifest["rows"][index]["prompt_sha256"],
               "protocol_sha256": manifest["protocol_sha256"]}
        row.update(overrides)
        return row

    def write_rows(self, path, rows, trailing=""):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows) + trailing)

    def test_resume_reads_prefix_and_repairs_partial_tail(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(4, "smoke")
        dataset = FakeDataset(10)
        path = self.root / "eval_4.jsonl"
        self.assertEqual(bench.read_resume(path, manifest, dataset, "base"), 0)
        rows = [self.make_row(manifest, dataset, index) for index in range(2)]
        self.write_rows(path, rows, trailing=json.dumps(self.make_row(manifest, dataset, 2)))
        self.assertEqual(bench.read_resume(path, manifest, dataset, "base"), 2)
        self.assertTrue(path.read_bytes().endswith(b"\n"))
        self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_resume_rejects_out_of_order_duplicate_and_mismatch(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(4, "smoke")
        dataset = FakeDataset(10)
        path = self.root / "eval_4.jsonl"
        self.write_rows(path, [self.make_row(manifest, dataset, 1)])
        with self.assertRaisesRegex(ValueError, "sample_id 0"):
            bench.read_resume(path, manifest, dataset, "base")
        self.write_rows(path, [self.make_row(manifest, dataset, 0),
                               self.make_row(manifest, dataset, 0)])
        with self.assertRaisesRegex(ValueError, "sample_id 1"):
            bench.read_resume(path, manifest, dataset, "base")
        self.write_rows(path, [self.make_row(manifest, dataset, 0, question="other")])
        with self.assertRaisesRegex(ValueError, "question"):
            bench.read_resume(path, manifest, dataset, "base")
        self.write_rows(path, [self.make_row(manifest, dataset, 0, protocol_sha256="0" * 64)])
        with self.assertRaisesRegex(ValueError, "protocol"):
            bench.read_resume(path, manifest, dataset, "base")
        self.write_rows(path, [self.make_row(manifest, dataset, 0, prompt_tokens=999)])
        with self.assertRaisesRegex(ValueError, "prompt token"):
            bench.read_resume(path, manifest, dataset, "base")
        self.write_rows(path, [self.make_row(manifest, dataset, 0, method="lora")])
        with self.assertRaisesRegex(ValueError, "method"):
            bench.read_resume(path, manifest, dataset, "base")

    def test_complete_rows_reject_incomplete_trailing_line(self):
        path = self.root / "eval_4.jsonl"
        path.write_text('{"partial": true}')
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench._read_complete_rows(path, 1)


class RunAndCheckTests(BenchmarkTestCase):
    def setUp(self):
        super().setUp()
        self.dataset = FakeDataset(10)

    def _fake_generate(self, manifest, calls):
        def generate(model, tokenizer, prompt, max_new_tokens=256):
            index = int(prompt.split("question ")[1].split("\n")[0])
            gt = bench.extract_ground_truth(self.dataset[index]["answer"])
            calls.append(index)
            return {"text": f"work #### {gt}", "prompt_tokens": manifest["rows"][index]["prompt_tokens"],
                    "generated_tokens": 5, "latency_seconds": 0.1, "tokens_per_second": 50.0}
        return generate

    def _install_run_patches(self, stack, manifest, calls):
        base_construction = {"method": "base", "adapter_path": None, "residual_path": None,
                             "residual_sha256": None, "model_class": "Fake", "peft": False,
                             "merged": False, "training_global_step": None}
        lora_construction = {"method": "lora",
                             "adapter_path": manifest["lora_artifact"]["adapter_path"],
                             "adapter_sha256": manifest["lora_artifact"]["trained_adapter_sha256"],
                             "residual_path": None, "residual_sha256": None,
                             "model_class": "PeftModel", "peft": True, "merged": False,
                             "training_global_step": 50}
        stack.enter_context(patch.object(bench, "full_dataset", return_value=self.dataset))
        stack.enter_context(patch.object(bench, "_configure_runtime", return_value=None))
        stack.enter_context(patch.object(bench, "load_method_model",
                                         side_effect=lambda method, m: (
                                             object(), FakeTokenizer(),
                                             base_construction if method == "base" else lora_construction)))
        stack.enter_context(patch.object(
            bench, "verify_loaded_protocol",
            side_effect=lambda model, tokenizer, m: {
                "model_generation_config": m["model_generation_config"],
                "tokenizer_identity": m["tokenizer_identity"],
                "chat_template_sha256": m["chat_template_sha256"],
                "explicit_generation_kwargs": m["explicit_generation_kwargs"]}))
        stack.enter_context(patch.object(bench.common, "generate",
                                         side_effect=self._fake_generate(manifest, calls)))
        stack.enter_context(patch.object(bench, "preflight", return_value=manifest))

    def test_run_writes_resumable_rows_and_check_recomputes_everything(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(4, "smoke")
        out = self.root / "smoke_run"
        calls = []
        with ExitStack() as stack:
            self._install_run_patches(stack, manifest, calls)
            bench.run("base", out, manifest)
            bench.run("lora", out, manifest)
            self.assertEqual(calls, [0, 1, 2, 3, 0, 1, 2, 3])
            bench.run("base", out, manifest)
            self.assertEqual(len(calls), 8)
            result = bench.check(out, manifest)
        self.assertEqual(result["comparison"]["base"]["correct"], 4)
        self.assertEqual(result["comparison"]["lora"]["correct"], 4)
        self.assertEqual(result["comparison"]["delta_accuracy_pp"], 0.0)
        self.assertEqual(result["comparison"]["paired"]["mcnemar_exact_p"], 1.0)
        self.assertEqual(result["comparison"]["paired"]["bootstrap_delta_95ci"], [0.0, 0.0])
        self.assertTrue(result["integrity"]["passed"])
        for method in bench.METHODS:
            rows = bench._read_complete_rows(out / method / "eval_4.jsonl", 4)
            self.assertEqual([row["sample_id"] for row in rows], [0, 1, 2, 3])
            self.assertTrue((out / method / "summary.json").is_file())
            self.assertTrue((out / method / "provenance.json").is_file())
        self.assertTrue((out / "comparison.json").is_file())
        self.assertTrue((out / "integrity.json").is_file())

    def test_run_all_orders_base_then_lora_then_check(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(2, "smoke")
        calls = []
        with patch.object(bench, "preflight", return_value=manifest), \
             patch.object(bench, "run", side_effect=lambda method, out, m=None: calls.append(method)), \
             patch.object(bench, "check", side_effect=lambda out, m=None: calls.append("check")):
            bench.run_all(self.root / "smoke_order")
        self.assertEqual(calls, ["base", "lora", "check"])

    def test_check_rejects_retampered_raw_prediction(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(4, "smoke")
        out = self.root / "smoke_tamper"
        calls = []
        with ExitStack() as stack:
            self._install_run_patches(stack, manifest, calls)
            bench.run("base", out, manifest)
            bench.run("lora", out, manifest)
            rows = bench._read_complete_rows(out / "base/eval_4.jsonl", 4)
            rows[0]["pred"] = "999"
            (out / "base/eval_4.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "re-extracted"):
                bench.check(out, manifest)

    def test_check_rejects_tampered_summary_and_provenance(self):
        with self.frozen_environment(10):
            manifest = bench.build_manifest(4, "smoke")
        out = self.root / "smoke_tamper2"
        calls = []
        with ExitStack() as stack:
            self._install_run_patches(stack, manifest, calls)
            bench.run("base", out, manifest)
            bench.run("lora", out, manifest)
            summary_path = out / "base/summary.json"
            summary = json.loads(summary_path.read_text())
            summary["correct"] = 3
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "summary"):
                bench.check(out, manifest)
            summary_path.unlink()
            bench.run("base", out, manifest)  # rows complete: summary is regenerated
            self.assertEqual(json.loads(summary_path.read_text())["correct"], 4)
            provenance_path = out / "lora/provenance.json"
            provenance = json.loads(provenance_path.read_text())
            provenance["construction"]["adapter_path"] = None
            provenance_path.write_text(json.dumps(provenance))
            with self.assertRaisesRegex(ValueError, "adapter"):
                bench.check(out, manifest)


class StatisticsTests(unittest.TestCase):
    def test_mcnemar_exact_known_value(self):
        base = [True] * 10 + [False] * 2
        lora = [False] * 10 + [True] * 2
        expected = float(2 * (1 + 12 + 66) / 2 ** 12)
        self.assertAlmostEqual(bench.mcnemar_exact_p(base, lora), expected, places=12)
        self.assertEqual(bench.mcnemar_exact_p([True, False], [True, False]), 1.0)

    def test_bootstrap_is_deterministic_and_brackets_point_estimate(self):
        base = [True] * 10 + [False] * 10
        lora = [True] * 15 + [False] * 5
        first = bench.paired_bootstrap(base, lora, resamples=2000, seed=3407)
        second = bench.paired_bootstrap(base, lora, resamples=2000, seed=3407)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], 25.0)
        self.assertGreaterEqual(first[1], 25.0)
        self.assertLess(first[0], first[1])

    def test_summarize_recomputes_metrics_from_rows(self):
        def row(index, correct, tokens, limit, latency):
            return {"sample_id": index, "correct": correct, "limit_hit": limit,
                    "generated_tokens": tokens, "latency_seconds": latency,
                    "prompt_tokens": 10, "protocol_sha256": "c" * 64}
        rows = [row(0, True, 10, False, 1.0), row(1, False, 256, True, 3.0),
                row(2, True, 20, False, 2.0)]
        summary = bench.summarize("base", rows)
        self.assertEqual(summary["correct"], 2)
        self.assertEqual(summary["total"], 3)
        self.assertAlmostEqual(summary["accuracy"], 2 / 3)
        self.assertEqual(summary["limit_hit"], 1)
        self.assertEqual(summary["possible_truncation"], 1)
        self.assertEqual(summary["output_tokens"], 286)
        self.assertAlmostEqual(summary["mean_generated_tokens"], 286 / 3)
        self.assertEqual(summary["median_generated_tokens"], 20)
        self.assertAlmostEqual(summary["total_generation_seconds"], 6.0)
        self.assertAlmostEqual(summary["mean_latency_seconds"], 2.0)
        self.assertAlmostEqual(summary["median_latency_seconds"], 2.0)
        self.assertAlmostEqual(summary["tokens_per_second"], 286 / 6.0)


if __name__ == "__main__":
    unittest.main()
