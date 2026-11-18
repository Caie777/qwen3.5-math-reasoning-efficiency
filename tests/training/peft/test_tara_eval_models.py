"""Synthetic files + mock-only loaders. No torch tensors, Qwen, or generation."""
import copy
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.peft.eval_models as models  # noqa: E402

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))

def write_matrices(path, shapes, value):
    header, cursor, parts = {}, 0, []
    for key, shape in shapes.items():
        count = shape[0] * shape[1]
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [cursor, cursor + 4 * count]}
        cursor += 4 * count
        parts.append(struct.pack("<f", value) * count)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(parts))

class EvalModelsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=models.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cp = self.root / "outputs/tara/formal_v1/tara/init_checkpoint"
        self.targets = [f"model.layers.{i}.mlp.up_proj" for i in range(96)]
        self.shapes = {f"base_model.model.{n}.lora_{factor}.weight": shape
                       for n in self.targets for factor, shape in (("A", [8, 3]), ("B", [2, 8]))}
        write_matrices(self.cp / "adapter_model.safetensors", self.shapes, .01)
        write_matrices(self.cp / "tara_residual.safetensors", {n: [2, 3] for n in self.targets}, .2)
        self.manifest = {"target_modules": self.targets,
            "metadata": {"optimizer_steps": 0, "initialization_report": {"method": "tara"}},
            "base_model": {"commit": None},
            "files": {n: models._record(self.cp / n) for n in
                      ("adapter_model.safetensors", "tara_residual.safetensors")}}
        write_json(self.cp.parent / "init_checkpoint_verified.json",
                   {"passed": True, "checkpoint_manifest": self.manifest})
        cache = self.root / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
        (cache / "refs").mkdir(parents=True)
        (cache / "refs/main").write_text("abc123")
        write_json(cache / "snapshots/abc123/config.json", {"model_type": "synthetic"})
        self.configs, self.summaries, self.adapters = {}, {}, {}
        for index, (method, (location, subdir, run)) in enumerate(models._LAYOUT.items()):
            folder = self.root / location
            adapter, record_dir = folder / "adapter", folder / subdir
            self.adapters[method] = adapter
            cli = {"lora_init": "vanilla" if method == "vanilla" else "tara", "max_steps": 50,
                   "lora_r": 8, "lora_alpha": 8, "max_seq_length": 384, "seed": 3407,
                   "train_samples": 256, "learning_rate": .0002, "threads": 4,
                   "output_dir": str(adapter), "results_dir": str(record_dir), "run_name": run,
                   "preset": run, "formal_run_dir": str(folder) if method == "vanilla" else None,
                   "tara_init_checkpoint": None if method == "vanilla" else str(self.cp)}
            if method == "balanced_tara":
                cli["tara_factor_balance"] = "per_rank_l2"
            config = {"cli": cli, "sft_config": {"output_dir": str(adapter), "learning_rate": .0002,
                      "logging_dir": str(folder / "logs") if method == "vanilla" else None,
                      "logging_nan_inf_filter": method != "vanilla", "max_steps": 50},
                      "lora": {"r": 8, "alpha": 8, "dropout": .05},
                      "runtime_versions": {"torch": "synthetic"}}
            steps = [{"step": n, "loss": 1.0, "grad_norm": 2.0, "learning_rate": .0002}
                     for n in range(1, 51)]
            init = {"method": cli["lora_init"]}
            if method != "vanilla":
                init.update(restored_from=str(self.cp), calibration_repeated=False)
            if method == "balanced_tara":
                init["factor_balance"] = {"method": "per_rank_l2", "applied_before_optimizer": True,
                    "residuals_bitwise_unchanged": True, "optimizer_state_resumed": False}
            summary = {"status": "completed", "completed_steps": 50, "config": cli,
                       "steps": steps, "initialization": init}
            self.configs[method] = record_dir / f"train_{run}_config.json"
            self.summaries[method] = record_dir / f"train_{run}_summary.json"
            write_json(self.configs[method], config)
            write_json(self.summaries[method], summary)
            write_json(adapter / "trainer_state.json", {"global_step": 50,
                "log_history": [*steps, {"train_loss": 1.0, "step": 50}]})
            write_json(record_dir / "training_subset_identity.json", {"sample_ids": [1, 3], "content_sha256": "a" * 64})
            adapter_config = {"r": 8, "lora_alpha": 8, "lora_dropout": .05, "bias": "none",
                "base_model_name_or_path": models.BASE_NAME, "peft_type": "LORA", "task_type": "CAUSAL_LM",
                "fan_in_fan_out": False, "use_dora": False, "use_rslora": False, "use_qalora": False,
                "target_modules": sorted(models._TARGETS), "modules_to_save": None,
                "rank_pattern": {}, "alpha_pattern": {}, "lora_bias": False}
            write_json(adapter / "adapter_config.json", adapter_config)
            write_matrices(adapter / "adapter_model.safetensors", self.shapes, .3 + index)
            if method != "vanilla":
                shutil.copyfile(self.cp / "tara_residual.safetensors", adapter / "tara_residual.safetensors")
                write_json(adapter / "tara_residual.json", {"format_version": 1,
                    "weights": "tara_residual.safetensors", "target_modules": self.targets,
                    "base_model_name_or_path": models.BASE_NAME, "base_model_commit": None})
        self.verify = patch.object(models, "verify_tara_checkpoint", return_value=self.manifest)
        self.verify.start()
        self.addCleanup(self.verify.stop)

    def audit(self):
        return models.audit_artifacts(self.root)

    def update_json(self, path, change):
        value = json.loads(path.read_text())
        change(value)
        write_json(path, value)

    def test_audit_sources_keys_configs_and_honest_instrumentation_limitations(self):
        artifacts = self.audit()
        self.assertEqual(set(artifacts), set(models.METHODS))
        for method, item in artifacts.items():
            self.assertEqual(item["training_global_step"], 50)
            self.assertEqual(item["adapter_tensor_count"], 192)
            self.assertNotEqual(item["trained_adapter_sha256"], item["canonical_tara_initial_adapter_sha256"])
            self.assertTrue(item["config_comparison"]["optimization_settings_equal"])
            self.assertFalse(item["config_comparison"]["fully_identical_execution"])
            self.assertIn("already restores", item["limitations"][-1])
        self.assertIsNone(artifacts["vanilla"]["initial_adapter_sha256"])
        self.assertIsNone(artifacts["vanilla"]["residual_sha256"])
        self.assertEqual(artifacts["tara"]["residual_sha256"], artifacts["balanced_tara"]["residual_sha256"])
        self.assertIn("logging_nan_inf_filter", artifacts["vanilla"]["config_comparison"]["instrumentation_differences"]["vanilla"])
        json.dumps(artifacts, allow_nan=False)

    def test_vanilla_loader_keeps_common_loader_and_never_restores_canonical_residual(self):
        artifacts = self.audit()
        model, tokenizer = Mock(), Mock()
        with patch.object(models.common, "load_model", return_value=(model, tokenizer)) as load, \
                patch.object(models, "restore_tara_residual") as restore:
            actual, tok, construction = models.load_eval_model("vanilla", artifacts)
        self.assertIs(actual, model)
        self.assertIs(tok, tokenizer)
        load.assert_called_once_with(models.BASE_NAME, adapter_path=str(self.adapters["vanilla"]))
        restore.assert_not_called()
        model.eval.assert_called_once_with()
        self.assertIsNone(construction["initial_adapter_sha256"])
        self.assertIsNone(construction["residual_source"])

    def test_tara_and_balanced_load_order_uses_canonical_residual_but_trained_factors(self):
        artifacts = self.audit()
        for method in ("tara", "balanced_tara"):
            events = []
            base, tokenizer, model = Mock(), Mock(), Mock()
            def load(name, adapter_path):
                events.append(("base", name, adapter_path))
                return base, tokenizer
            def restore(actual, checkpoint):
                self.assertIs(actual, base)
                events.append(("residual", str(checkpoint)))
                return True
            def attach(actual, adapter, is_trainable):
                self.assertIs(actual, base)
                events.append(("adapter", adapter, is_trainable))
                return model
            model.eval.side_effect = lambda: events.append(("eval",))
            peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(side_effect=attach)))
            with patch.object(models.common, "load_model", side_effect=load), \
                    patch.object(models, "restore_tara_residual", side_effect=restore), \
                    patch.dict(sys.modules, {"peft": peft}):
                loaded, tok, construction = models.load_eval_model(method, artifacts)
            self.assertIs(loaded, model)
            self.assertIs(tok, tokenizer)
            self.assertEqual(events, [("base", models.BASE_NAME, None), ("residual", str(self.cp)),
                                      ("adapter", str(self.adapters[method]), False), ("eval",)])
            self.assertNotEqual(construction["trained_adapter_source"], str(self.cp))
            self.assertEqual(construction["residual_source"], str(self.cp / "tara_residual.safetensors"))
            self.assertFalse(construction["balancing_repeated"])
            self.assertFalse(construction["calibration_repeated"])
            self.assertFalse(construction["merged"])

    def test_missing_or_modified_residual_rejected_before_any_model_load(self):
        for method in ("tara", "balanced_tara"):
            artifacts = self.audit()
            path = self.adapters[method] / "tara_residual.safetensors"
            original = path.read_bytes()
            path.unlink()
            with patch.object(models.common, "load_model") as load:
                with self.assertRaisesRegex(ValueError, "Missing artifact"):
                    models.load_eval_model(method, artifacts)
                load.assert_not_called()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "missing/different"):
                self.audit()
            path.write_bytes(original)

    def test_step_zero_adapter_or_source_substitution_is_refused(self):
        artifacts = self.audit()
        wrong = copy.deepcopy(artifacts)
        wrong["tara"]["adapter_path"] = str(self.cp)
        with patch.object(models.common, "load_model") as load:
            with self.assertRaisesRegex(ValueError, "differs from audited source"):
                models.load_eval_model("tara", wrong)
            load.assert_not_called()
        shutil.copyfile(self.cp / "adapter_model.safetensors", self.adapters["tara"] / "adapter_model.safetensors")
        with self.assertRaisesRegex(ValueError, "unchanged step-0"):
            self.audit()

    def test_incomplete_or_nonfinite_training_evidence_rejected(self):
        path = self.summaries["tara"]
        original = path.read_text()
        self.update_json(path, lambda d: d.update(completed_steps=49))
        with self.assertRaisesRegex(ValueError, "50-step"):
            self.audit()
        path.write_text(original)
        self.update_json(path, lambda d: d["steps"][1].update(grad_norm=float("nan")))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.audit()

    def test_optimizer_config_drift_rejected_not_silently_called_identical(self):
        self.update_json(self.configs["balanced_tara"], lambda d: d["sft_config"].update(learning_rate=.1))
        with self.assertRaisesRegex(ValueError, "configuration/subset mismatch"):
            self.audit()

    def test_wrong_adapter_keys_or_shapes_rejected(self):
        shapes = dict(self.shapes)
        shapes.pop(next(iter(shapes)))
        write_matrices(self.adapters["tara"] / "adapter_model.safetensors", shapes, .5)
        with self.assertRaisesRegex(ValueError, "A/B keys or shapes"):
            self.audit()

    def test_missing_balance_or_recalibration_provenance_rejected(self):
        path = self.summaries["balanced_tara"]
        self.update_json(path, lambda d: d["initialization"]["factor_balance"].update(applied_before_optimizer=False))
        with self.assertRaisesRegex(ValueError, "before-optimizer"):
            self.audit()

    def test_changed_evidence_or_cache_after_audit_rejected_before_loading(self):
        artifacts = self.audit()
        self.update_json(self.adapters["tara"] / "adapter_config.json", lambda d: d.update(lora_alpha=16))
        with patch.object(models.common, "load_model") as load:
            with self.assertRaisesRegex(ValueError, "configuration/state changed"):
                models.load_eval_model("tara", artifacts)
            load.assert_not_called()
        cache = self.root / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B"
        (cache / "refs/main").write_text("different")
        with self.assertRaises((ValueError, FileNotFoundError)):
            models.load_eval_model("vanilla", artifacts)

    def test_missing_verification_and_accidental_vanilla_residual_fail_closed(self):
        receipt = self.cp.parent / "init_checkpoint_verified.json"
        original = receipt.read_text()
        self.update_json(receipt, lambda d: d.update(passed=False))
        with self.assertRaisesRegex(ValueError, "independently verified"):
            self.audit()
        receipt.write_text(original)
        artifacts = self.audit()
        (self.adapters["vanilla"] / "tara_residual.json").write_text("{}")
        with patch.object(models.common, "load_model") as load:
            with self.assertRaisesRegex(ValueError, "must not restore"):
                models.load_eval_model("vanilla", artifacts)
            load.assert_not_called()

    def test_failed_residual_restore_never_attaches_adapter(self):
        artifacts = self.audit()
        peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock()))
        with patch.object(models.common, "load_model", return_value=(Mock(), Mock())), \
                patch.object(models, "restore_tara_residual", return_value=False), \
                patch.dict(sys.modules, {"peft": peft}):
            with self.assertRaisesRegex(ValueError, "was not restored"):
                models.load_eval_model("tara", artifacts)
        peft.PeftModel.from_pretrained.assert_not_called()

if __name__ == "__main__":
    unittest.main()
