"""Mock-only three-way evaluator orchestration: no real model or generation."""
import copy
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.peft.formal_eval as driver  # noqa: E402
from efficient_llm.core.common import ROOT  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE, extract_prediction  # noqa: E402

class Rows:
    _fingerprint = "frozen-synthetic"
    column_names = ["question", "answer"]
    def __init__(self, rows): self.rows = rows
    def __iter__(self): return iter(self.rows)
    def __len__(self): return len(self.rows)
    def add_column(self, name, values):
        return Rows([{**row, name: value} for row, value in zip(self.rows, values)])
    def select(self, ids):
        return Rows([self.rows[i] for i in ids])
    def shuffle(self, *args, **kwargs):
        raise AssertionError("Frozen evaluation must never reshuffle")

class Tokenizer:
    name_or_path = driver.BASE_NAME
    vocab_size = 10
    bos_token_id = 1
    eos_token_id = pad_token_id = 7
    unk_token_id = None
    padding_side = truncation_side = "right"
    chat_template = "frozen-template"
    def __len__(self): return 10
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        assert kwargs["add_generation_prompt"] is True
        return "user:" + messages[0]["content"] + "assistant:"
    def __call__(self, text, **kwargs):
        assert kwargs["add_special_tokens"] is False
        return {"input_ids": [ord(c) % 10 for c in text]}

class Generation:
    def __init__(self): self.eos_token_id = self.pad_token_id = 7
    def to_dict(self):
        return {"num_beams": 1, "eos_token_id": self.eos_token_id,
                "pad_token_id": self.pad_token_id, "transformers_version": "metadata-only",
                "_from_model_config": False, "use_cache": True}

class Context:
    def __init__(self, *args): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False

class EvalDriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / "outputs/tara")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "outputs/tara/formal_v1/evaluation_threeway"
        self.plan_path = self.root / "evaluation_plan.json"
        self.plan = {"samples": 32, "sample_ids": list(reversed(range(32))), "seed": 3407,
                     "threads": 4, "max_new_tokens": 256,
                     "prompt_rule": driver.common.math_prompt("{question}"), "extraction_rule": EXTRACTION_RULE}
        self.plan_path.write_text(json.dumps(self.plan))
        self.dataset = Rows([{"question": f"question {i}", "answer": "answer #### 42"} for i in range(32)])
        self.snapshot = self.root / "snapshot/revision"
        self.snapshot.mkdir(parents=True)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (self.snapshot / name).write_text("{}")
        initial = self.root / "outputs/tara/formal_v1/tara/init_checkpoint"
        self.artifacts = {}
        for method in driver.METHODS:
            folder = (self.root / "outputs/tara/formal_v1/vanilla" if method == "vanilla"
                      else self.root / "outputs/tara" / method)
            self.artifacts[method] = {"adapter_path": str(folder / "adapter"),
                "trained_adapter_sha256": {"vanilla": "1", "tara": "2", "balanced_tara": "3"}[method] * 64,
                "init_checkpoint": str(initial), "training_global_step": 50,
                "residual_path": None if method == "vanilla" else str(initial / "tara_residual.safetensors"),
                "residual_sha256": None if method == "vanilla" else "4" * 64}
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(driver, "ROOT", self.root))
        self.stack.enter_context(patch.object(driver, "PLAN_PATH", self.plan_path))
        self.stack.enter_context(patch("efficient_llm.training.peft.eval_models.audit_artifacts", side_effect=lambda: copy.deepcopy(self.artifacts)))
        self.stack.enter_context(patch("datasets.load_dataset", return_value=self.dataset))
        self.stack.enter_context(patch.object(driver, "_cached_base_identity", return_value=(
            {"name_or_path": driver.BASE_NAME, "cached_revision": "fixture"}, self.snapshot)))
        self.stack.enter_context(patch("efficient_llm.core.common.load_tokenizer", return_value=Tokenizer()))
        self.stack.enter_context(patch("transformers.GenerationConfig.from_pretrained", side_effect=lambda *a, **k: Generation()))
        self.stack.enter_context(patch("efficient_llm.core.common.generate", side_effect=AssertionError("No real generation in tests")))

    def test_preflight_selects_frozen_ids_without_redraw_and_preserves_plan(self):
        before = self.plan_path.read_bytes()
        with patch("efficient_llm.training.peft.eval_models.load_eval_model", side_effect=AssertionError("No model load in preflight")):
            manifest, ds, _, _ = driver.preflight(self.out)
        self.assertEqual([r["sample_id"] for r in ds], self.plan["sample_ids"])
        self.assertEqual(manifest["plan"]["sample_ids"], self.plan["sample_ids"])
        self.assertEqual(manifest["content_sha256"], driver._hash(manifest["rows"]))
        self.assertEqual(before, self.plan_path.read_bytes())
        self.assertEqual(driver.preflight(self.out)[0], manifest)

    def test_frozen_artifact_drift_refused_without_overwriting_manifest(self):
        driver.preflight(self.out)
        before = (self.out / "manifest.json").read_bytes()
        self.artifacts["tara"]["trained_adapter_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "drift"):
            driver.preflight(self.out)
        self.assertEqual(before, (self.out / "manifest.json").read_bytes())

    def test_output_cannot_pollute_source_or_existing_unknown_directory(self):
        init = self.artifacts["tara"]["init_checkpoint"]
        with self.assertRaisesRegex(ValueError, "source checkpoint"):
            driver.validate_output_root(Path(init) / "new_eval", self.artifacts)
        self.out.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            driver.preflight(self.out)

    def test_mutated_prompt_protocol_refused(self):
        self.plan["prompt_rule"] = "different"
        self.plan_path.write_text(json.dumps(self.plan))
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            driver.preflight(self.out)

    def test_manual_run_pins_trained_method_order_and_restores_common_hooks(self):
        original_load = driver.common.load_model
        original_subset = driver.common.gsm8k_subset
        calls = []
        def loader(method, artifacts, base_name):
            self.assertIs(driver.common.load_model, original_load)
            calls.append(method)
            a = artifacts[method]
            construction = {"method": method, "trained_adapter_source": a["adapter_path"],
                            "trained_adapter_sha256": a["trained_adapter_sha256"],
                            "residual_source": a["residual_path"], "residual_sha256": a["residual_sha256"]}
            return type("Model", (), {"generation_config": Generation()})(), Tokenizer(), construction
        def fake_eval(argv):
            self.assertIn(self.artifacts["balanced_tara"]["adapter_path"], argv)
            ds = driver.common.gsm8k_subset("test", 32, seed=3407)
            self.assertEqual([r["sample_id"] for r in ds], self.plan["sample_ids"])
            with self.assertRaises(ValueError):
                driver.common.gsm8k_subset("test", 32, seed=99)
            driver.common.load_model(driver.BASE_NAME, adapter_path=self.artifacts["balanced_tara"]["adapter_path"])
            return 0
        with patch("efficient_llm.training.peft.eval_models.load_eval_model", side_effect=loader), patch("efficient_llm.evaluation.legacy_gsm8k.main", side_effect=fake_eval), \
             patch("efficient_llm.training.peft.formal_runtime.FormalMonitor", Context):
            driver.run("balanced", self.out)
        self.assertEqual(calls, ["balanced_tara"])
        self.assertIs(driver.common.load_model, original_load)
        self.assertIs(driver.common.gsm8k_subset, original_subset)
        self.assertTrue((self.out / "balanced_tara/generation_provenance.json").is_file())
        with self.assertRaises(FileExistsError):
            driver.run("balanced", self.out)

    def test_eval_failure_restores_common_hooks(self):
        original_load, original_subset = driver.common.load_model, driver.common.gsm8k_subset
        with patch("efficient_llm.evaluation.legacy_gsm8k.main", side_effect=RuntimeError("mock failure")), \
             patch("efficient_llm.training.peft.formal_runtime.FormalMonitor", Context):
            with self.assertRaisesRegex(RuntimeError, "mock failure"):
                driver.run("tara", self.out)
        self.assertIs(driver.common.load_model, original_load)
        self.assertIs(driver.common.gsm8k_subset, original_subset)

    def test_existing_generic_common_loader_restores_residual_before_trained_adapter(self):
        order = []
        class Base:
            config = SimpleNamespace()
            generation_config = SimpleNamespace()
            def to(self, device): return self
        class Adapted:
            def eval(self):
                order.append("eval")
                return self
        base, adapted = Base(), Adapted()
        adapter_path = self.artifacts["tara"]["adapter_path"]
        def load_base(*args, **kwargs):
            order.append("base")
            return base
        def residual(model, path):
            self.assertIs(model, base)
            self.assertEqual(path, adapter_path)
            order.append("residual")
            return True
        def attach(model, path):
            self.assertIs(model, base)
            self.assertEqual(path, adapter_path)
            self.assertEqual(order[-1], "residual")
            order.append("trained_adapter")
            return adapted
        with patch("transformers.AutoModelForCausalLM.from_pretrained", side_effect=load_base), \
             patch("efficient_llm.training.peft.checkpoint.restore_tara_residual", side_effect=residual), \
             patch("peft.PeftModel.from_pretrained", side_effect=attach):
            model, _ = driver.common.load_model(driver.BASE_NAME, adapter_path)
        self.assertIs(model, adapted)
        self.assertEqual(order, ["base", "residual", "trained_adapter", "eval"])

    def _write_bundle(self, manifest, method, *, construction_overrides=None, summary_overrides=None):
        artifact = self.artifacts[method]
        rows = []
        for frozen in manifest["rows"]:
            text = f"The answer is #### {frozen['gt']}"
            pred = extract_prediction(text)
            rows.append({"sample_id": frozen["sample_id"], "question": frozen["question"],
                         "gt": frozen["gt"], "prompt": frozen["prompt"], "text": text,
                         "pred": pred, "correct": pred == frozen["gt"],
                         "prompt_tokens": frozen["prompt_tokens"], "generated_tokens": 5,
                         "latency_seconds": 0.01, "tokens_per_second": 500.0,
                         "limit_hit": False, "possible_truncation": False})
        construction = {
            "method": method, "trained_adapter_source": artifact["adapter_path"],
            "trained_adapter_sha256": artifact["trained_adapter_sha256"], "training_global_step": 50,
            "initial_adapter_sha256": None if method == "vanilla" else "9" * 64,
            "canonical_tara_initial_adapter_sha256": "9" * 64,
            "residual_source": artifact["residual_path"], "residual_sha256": artifact["residual_sha256"],
            "load_order": (["load original base", "attach trained vanilla adapter", "eval"] if method == "vanilla"
                           else ["load original base", "restore canonical TaRA residual",
                                 "attach trained adapter", "eval"])}
        construction.update(construction_overrides or {})
        summary = {"config": {"samples": 32, "sample_ids": manifest["plan"]["sample_ids"],
                    "seed": 3407, "threads": 4, "max_new_tokens": 256, "device": "cpu",
                    "dtype": "float32", "dataset": "openai/gsm8k", "dataset_config": "main",
                    "split": "test"}, "prompt_rule": manifest["plan"]["prompt_rule"],
                    "extraction_rule": EXTRACTION_RULE, "truncation_rule": TRUNCATION_RULE,
                    "correct": 32, "total": 32, "accuracy": 1.0,
                    "total_generation_seconds": 32 * 0.01, "output_tokens": 32 * 5,
                    "limit_hit": 0, "possible_truncation": 0}
        summary.update(summary_overrides or {})
        root = self.out / method
        root.mkdir(parents=True)
        (root / "eval_32.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (root / "eval_summary.json").write_text(json.dumps(summary))
        (root / "generation_provenance.json").write_text(json.dumps(
            {"shared_protocol": manifest["shared_protocol"], "construction": construction,
             "full_model_generation_config": {}}))

    def test_check_all_accepts_consistent_three_way_bundles(self):
        manifest, _, _, _ = driver.preflight(self.out)
        for method in driver.METHODS:
            self._write_bundle(manifest, method)
        driver.check_all(self.out)
        summary = json.loads((self.out / "three_way_summary.json").read_text())
        integrity = json.loads((self.out / "all_integrity.json").read_text())
        self.assertEqual(set(summary), set(driver.METHODS))
        for method in driver.METHODS:
            self.assertEqual(summary[method]["correct"], 32)
            self.assertEqual(summary[method]["total"], 32)
            self.assertEqual(summary[method]["accuracy"], 1.0)
            self.assertEqual(summary[method]["output_tokens"], 160)
        self.assertTrue(integrity["passed"])
        self.assertTrue(integrity["tara_balanced_residual_fingerprint_equal"])

    def test_check_all_rejects_construction_that_differs_from_audited_artifacts(self):
        manifest, _, _, _ = driver.preflight(self.out)
        for method in driver.METHODS:
            overrides = ({"trained_adapter_source": self.artifacts["vanilla"]["adapter_path"]}
                         if method == "balanced_tara" else None)
            self._write_bundle(manifest, method, construction_overrides=overrides)
        with self.assertRaisesRegex(ValueError, "audited trained artifacts"):
            driver.check_all(self.out)

    def test_check_all_rejects_summary_that_disagrees_with_raw_rows(self):
        manifest, _, _, _ = driver.preflight(self.out)
        for method in driver.METHODS:
            overrides = {"correct": 31} if method == "tara" else None
            self._write_bundle(manifest, method, summary_overrides=overrides)
        with self.assertRaisesRegex(ValueError, "summary"):
            driver.check_all(self.out)

    def test_metadata_bookkeeping_is_not_generation_configuration(self):
        config = Generation()
        normalized = driver._generation_settings(config)
        self.assertNotIn("transformers_version", normalized)
        self.assertNotIn("_from_model_config", normalized)
        self.assertEqual(normalized["num_beams"], 1)
        self.assertEqual(normalized["eos_token_id"], 7)

    def test_implicit_greedy_defaults_are_recorded_explicitly(self):
        # transformers>=5 leaves greedy defaults as None; effective decoding is
        # still greedy single-sequence, and the frozen protocol records that.
        class Implicit:
            def to_dict(self):
                return {"num_beams": None, "num_return_sequences": None,
                        "do_sample": None, "eos_token_id": 7, "pad_token_id": 7}
        normalized = driver._generation_settings(Implicit())
        self.assertEqual(normalized["num_beams"], 1)
        self.assertEqual(normalized["num_return_sequences"], 1)
        self.assertIs(normalized["do_sample"], False)

    def test_base_generation_config_uses_offline_config_json_fallback(self):
        calls = []
        sentinel = Generation()
        def from_pretrained(name, *args, **kwargs):
            calls.append((name, kwargs))
            if "config_file_name" not in kwargs:
                raise OSError("generation_config.json is not cached")
            return sentinel
        with patch("transformers.GenerationConfig.from_pretrained", side_effect=from_pretrained):
            self.assertIs(driver._base_generation_config(), sentinel)
        self.assertEqual(calls[0], (driver.BASE_NAME, {}))
        self.assertEqual(calls[1][1], {"config_file_name": "config.json", "_from_model_config": True})

    def test_preflight_records_explicit_greedy_generation_settings(self):
        manifest, _, _, _ = driver.preflight(self.out)
        generation = manifest["shared_protocol"]["model_generation_config"]
        self.assertEqual(generation["num_beams"], 1)
        self.assertEqual(generation["num_return_sequences"], 1)
        self.assertIs(generation["do_sample"], False)
        kwargs = manifest["shared_protocol"]["explicit_generation_kwargs"]
        self.assertEqual(kwargs["max_new_tokens"], 256)
        self.assertIs(kwargs["do_sample"], False)

if __name__ == "__main__":
    unittest.main()
