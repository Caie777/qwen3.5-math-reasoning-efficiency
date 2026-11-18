"""Offline tiny-Llama adapter loading tests; no training/evaluation/calibration."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.continuation as continuation  # noqa: E402
from efficient_llm.training.continuation import defaults_from_parent, inspect_parent, load_parent_adapter, validate_parent  # noqa: E402
from efficient_llm.training.runtime import save_residuals  # noqa: E402

FIXTURES = continuation.ROOT / "outputs/peft_experiments/_continuation_support_v1"

def tiny():
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                      num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=32)
    cfg._name_or_path = "unit-tiny-llama"
    return LlamaForCausalLM(cfg)

class TestExperimentContinuation(unittest.TestCase):
    def setUp(self):
        FIXTURES.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="parent-", dir=FIXTURES)
        self.root = Path(self.temporary.name)
        torch.manual_seed(73)
        self.original = tiny()
        self.adapter = self.root / "adapter"
        wrapped = get_peft_model(copy.deepcopy(self.original), LoraConfig(
            task_type="CAUSAL_LM", r=2, lora_alpha=3, lora_dropout=.05,
            target_modules=["q_proj", "v_proj"]))
        with torch.no_grad():
            for name, value in wrapped.named_parameters():
                if "lora_B" in name:
                    value.copy_(torch.randn_like(value))
        wrapped.save_pretrained(self.adapter, save_embedding_layers=False)
        self.wrapped = wrapped
        self.base_identity = {"name_or_path": "unit-tiny-llama", "config_sha256": "a" * 64,
                              "weight_files": {"model.safetensors": {"sha256": "b" * 64, "bytes": 17}}}

    def tearDown(self):
        self.temporary.cleanup()

    def parent(self):
        return inspect_parent(self.root)

    def spec(self, parent=None, **changes):
        parent = parent or self.parent()
        return {**defaults_from_parent(parent), "base_identity": parent["identity"]["base_identity"], **changes}

    def change_config(self, **changes):
        path = self.adapter / "adapter_config.json"
        data = json.loads(path.read_text())
        data.update(changes)
        path.write_text(json.dumps(data))

    def experiment(self, method="vanilla", guided_rank=0):
        parent = self.parent()
        data = {"method": method, "guided_rank": guided_rank, "rank": 2, "alpha": 3,
                "placement": "qv", "target_modules": [], "lora_dropout": .05,
                "model_name_or_path": "unit-tiny-llama", "base_identity": self.base_identity,
                "resolved_target_modules": parent["module_names"]}
        if guided_rank:
            data.update(guided_artifact="missing/historical/artifact", artifact_identity={"old": True})
        (self.root / "config.json").write_text(json.dumps(data))
        return data

    def residual(self):
        with torch.no_grad():
            for module in self.wrapped.modules():
                if hasattr(module, "lora_A"):
                    module.base_layer.weight.add_(.75)
        save_residuals(self.wrapped, self.adapter, "unit-tiny-llama")

    def test_inspection_is_read_only_and_paths_accept_root_or_adapter(self):
        before = {str(path.relative_to(self.root)): continuation._record(path)
                  for path in self.root.rglob("*") if path.is_file()}
        parent = self.parent()
        direct = inspect_parent(self.adapter)
        self.assertEqual(parent, direct)
        self.assertEqual(len(parent["module_names"]), 2)
        self.assertEqual(len(parent["weight_shapes"]), 4)
        self.assertEqual(set(parent["identity"]["files"]), {"adapter_config.json", "adapter_model.safetensors"})
        after = {str(path.relative_to(self.root)): continuation._record(path)
                 for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        json.dumps(parent, allow_nan=False)

    def test_standalone_adapter_default_uses_actual_full_names(self):
        parent = self.parent()
        defaults = defaults_from_parent(parent)
        self.assertEqual(defaults["placement"], "custom")
        self.assertEqual(defaults["target_modules"], parent["module_names"])
        self.assertEqual(defaults["method"], "vanilla")
        self.assertEqual(defaults["guided_rank"], 0)
        self.assertTrue(all(name.startswith("model.layers.") for name in defaults["target_modules"]))

    def test_experiment_defaults_inherit_method_not_guided_artifact(self):
        self.residual()
        self.experiment(method="hybrid", guided_rank=1)
        parent = self.parent()
        defaults = defaults_from_parent(parent)
        self.assertEqual(defaults["method"], "hybrid")
        self.assertEqual(defaults["guided_rank"], 1)
        self.assertEqual(defaults["placement"], "qv")
        self.assertNotIn("guided_artifact", defaults)
        self.assertNotIn("artifact_identity", defaults)
        self.assertIn("tara_residual.safetensors", parent["identity"]["files"])

    def test_exact_trainable_load_calls_from_pretrained_once_and_no_reinit(self):
        parent = self.parent()
        with (mock.patch.object(PeftModel, "from_pretrained", wraps=PeftModel.from_pretrained) as loader,
              mock.patch("peft.get_peft_model", side_effect=AssertionError("Do not initialize"))):
            loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(loader.call_args.kwargs["is_trainable"])
        self.assertTrue(report["loaded_exactly"])
        self.assertFalse(report["residual_restored"])
        self.assertEqual(report["missing_keys"], [])
        expected = load_file(str(self.adapter / "adapter_model.safetensors"))
        actual = get_peft_model_state_dict(loaded, save_embedding_layers=False)
        self.assertEqual(set(expected), set(actual))
        for key in expected:
            self.assertTrue(torch.equal(expected[key], actual[key]))
        self.assertEqual(sum(p.numel() for p in loaded.parameters() if p.requires_grad),
                         sum(p.numel() for p in expected.values()))
        self.assertTrue(loaded.training)

    def test_dropout_change_is_applied_without_changing_factors(self):
        parent = self.parent()
        spec = self.spec(parent, lora_dropout=.3)
        validation = validate_parent(parent, spec, {"target_modules": parent["module_names"]}, spec["base_identity"])
        self.assertTrue(validation["dropout_changed"])
        loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, spec)
        self.assertEqual(loaded.peft_config["default"].lora_dropout, .3)
        for module in loaded.modules():
            if hasattr(module, "lora_A"):
                self.assertEqual(module.lora_dropout["default"].p, .3)
        self.assertTrue(report["loaded_exactly"])

    def test_residual_restores_before_adapter_and_preserves_hybrid_metadata(self):
        self.residual()
        self.experiment(method="hybrid", guided_rank=1)
        (self.root / "provenance.json").write_text(json.dumps({
            "base_identity": self.base_identity, "initialization": {"method": "hybrid", "guided_rank": 1}}))
        parent = self.parent()
        residuals = load_file(str(self.adapter / "tara_residual.safetensors"))
        original_loader = PeftModel.from_pretrained
        def assert_restored(model, *args, **kwargs):
            modules = dict(model.named_modules())
            for key, value in residuals.items():
                self.assertTrue(torch.equal(modules[key].weight, value))
            return original_loader(model, *args, **kwargs)
        with (mock.patch.object(PeftModel, "from_pretrained", side_effect=assert_restored),
              mock.patch("efficient_llm.training.initialization.initialize_guided_random_lora", side_effect=AssertionError("No calibration"))):
            loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))
        self.assertTrue(report["residual_restored"])
        self.assertFalse(report["calibration_repeated"])
        self.assertEqual(report["inherited_initialization"], {"method": "hybrid", "guided_rank": 1})
        for name, module in loaded.named_modules():
            canonical = name.removeprefix("base_model.model.")
            if canonical in residuals:
                self.assertTrue(torch.equal(module.base_layer.weight, residuals[canonical]))

    def test_rslora_keeps_original_scaling(self):
        self.change_config(use_rslora=True)
        parent = self.parent()
        loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))
        self.assertTrue(parent["identity"]["use_rslora"])
        self.assertAlmostEqual(report["actual_peft_scaling"], 3 / 2 ** .5)
        for module in loaded.modules():
            if hasattr(module, "lora_A"):
                self.assertAlmostEqual(module.scaling["default"], 3 / 2 ** .5)

    def test_safe_bin_fallback_and_safetensors_precedence(self):
        tensors = load_file(str(self.adapter / "adapter_model.safetensors"))
        (self.adapter / "adapter_model.bin").write_bytes(b"not a pickle")
        self.assertEqual(self.parent()["weight_file"], "adapter_model.safetensors")
        (self.adapter / "adapter_model.safetensors").unlink()
        torch.save(tensors, self.adapter / "adapter_model.bin")
        real_load = torch.load
        with mock.patch("torch.load", wraps=real_load) as loader:
            parent = self.parent()
            self.assertTrue(loader.call_args.kwargs["weights_only"])
        self.assertEqual(parent["weight_file"], "adapter_model.bin")
        loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))
        self.assertTrue(report["loaded_exactly"])

    def test_reject_rank_alpha_target_base_source_and_method_changes(self):
        parent = self.parent()
        for change, pattern in (({"rank": 3}, "rank"), ({"alpha": 7}, "alpha"),
                                ({"model_name_or_path": "wrong/base"}, "source"),
                                ({"method": "tara"}, "method"), ({"guided_rank": 1}, "guided_rank")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, pattern):
                spec = self.spec(parent, **change)
                validate_parent(parent, spec, parent["module_names"], spec["base_identity"])
        with self.assertRaisesRegex(ValueError, "target full-name"):
            validate_parent(parent, self.spec(parent), ["q_proj", "v_proj"], self.spec(parent)["base_identity"])

    def test_full_identity_mismatch_fails_and_legacy_strength_is_reported(self):
        parent = self.parent()
        report = validate_parent(parent, self.spec(parent), parent["module_names"], parent["identity"]["base_identity"])
        self.assertEqual(report["base_identity_check"], "source_and_recorded_revision_only")
        self.experiment()
        parent = self.parent()
        wrong = {**self.base_identity, "config_sha256": "c" * 64}
        with self.assertRaisesRegex(ValueError, "base identity differs"):
            validate_parent(parent, self.spec(parent), parent["module_names"], wrong)
        report = validate_parent(parent, self.spec(parent), parent["module_names"], self.base_identity)
        self.assertEqual(report["base_identity_check"], "exact")

    def test_revision_mismatch_fails(self):
        self.change_config(revision="specific-revision")
        parent = self.parent()
        with self.assertRaisesRegex(ValueError, "revision differs"):
            validate_parent(parent, self.spec(parent), parent["module_names"],
                            {"name_or_path": "unit-tiny-llama", "cached_revision": "other"})

    def test_reject_unsupported_structures(self):
        for field, value in (("peft_type", "IA3"), ("task_type", "SEQ_CLS"),
                             ("bias", "all"), ("modules_to_save", ["lm_head"]),
                             ("use_dora", True), ("rank_pattern", {"q_proj": 1}),
                             ("alpha_pattern", {"q_proj": 5}), ("lora_bias", True)):
            path = self.adapter / "adapter_config.json"
            original = path.read_text()
            with self.subTest(field=field):
                self.change_config(**{field: value})
                with self.assertRaises(ValueError):
                    self.parent()
            path.write_text(original)

    def test_missing_or_unexpected_weights_fail_before_wrapping(self):
        file = self.adapter / "adapter_model.safetensors"
        tensors = load_file(str(file))
        missing = dict(tensors)
        missing.pop(next(key for key in missing if ".lora_B." in key))
        save_file(missing, str(file))
        with self.assertRaisesRegex(ValueError, "missing A/B"):
            self.parent()
        save_file({**tensors, "base_model.model.lm_head.weight": torch.zeros(1)}, str(file))
        with self.assertRaisesRegex(ValueError, "unexpected parent weight"):
            self.parent()

    def test_wrong_tensor_rank_is_rejected(self):
        file = self.adapter / "adapter_model.safetensors"
        tensors = load_file(str(file))
        key = next(key for key in tensors if ".lora_A." in key)
        tensors[key] = tensors[key][:1]
        save_file(tensors, str(file))
        with self.assertRaisesRegex(ValueError, "rank disagrees"):
            self.parent()

    def test_actual_linear_dimensions_are_checked_before_wrapping(self):
        parent = self.parent()
        base = copy.deepcopy(self.original)
        base.model.layers[0].self_attn.q_proj = torch.nn.Linear(7, 9)
        with mock.patch.object(PeftModel, "from_pretrained", side_effect=AssertionError("Must fail before wrapping")):
            with self.assertRaisesRegex(ValueError, "input/output shape"):
                load_parent_adapter(base, parent, self.spec(parent))

    def test_target_selector_cannot_silently_attach_extra_random_factors(self):
        self.change_config(target_modules=["q_proj", "v_proj", "k_proj"])
        parent = self.parent()
        with self.assertRaisesRegex(ValueError, "selector"):
            load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))

    def test_changed_parent_is_rejected(self):
        parent = self.parent()
        self.change_config(lora_dropout=.2)
        with self.assertRaisesRegex(ValueError, "changed after inspection"):
            load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))

    def test_silent_load_corruption_is_rejected_by_torch_equal(self):
        parent = self.parent()
        real_load = PeftModel.from_pretrained
        def corrupt(*args, **kwargs):
            model = real_load(*args, **kwargs)
            with torch.no_grad():
                next(p for n, p in model.named_parameters() if "lora_A" in n).add_(1)
            return model
        with mock.patch.object(PeftModel, "from_pretrained", side_effect=corrupt):
            with self.assertRaisesRegex(ValueError, "not loaded exactly"):
                load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))

    def test_already_wrapped_model_is_rejected(self):
        parent = self.parent()
        with self.assertRaisesRegex(ValueError, "fresh, unwrapped"):
            load_parent_adapter(self.wrapped, parent, self.spec(parent))

    def test_nonfinite_adapter_is_rejected_before_model_mutation(self):
        file = self.adapter / "adapter_model.safetensors"
        tensors = load_file(str(file))
        tensors[next(iter(tensors))].flatten()[0] = float("nan")
        save_file(tensors, str(file))
        parent = self.parent()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))

    def test_partial_residual_and_missing_guided_residual_are_rejected(self):
        (self.adapter / "tara_residual.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Incomplete parent TaRA"):
            self.parent()
        (self.adapter / "tara_residual.json").unlink()
        self.experiment(method="tara", guided_rank=2)
        with self.assertRaisesRegex(ValueError, "missing TaRA residual"):
            self.parent()

    def test_parent_source_metadata_disagreement_is_rejected(self):
        self.experiment()
        self.change_config(base_model_name_or_path="wrong/base")
        with self.assertRaisesRegex(ValueError, "sources disagree"):
            self.parent()

    def test_read_only_parent_may_be_outside_project(self):
        # All fixtures still live in the permitted support directory. Changing
        # the declared project root proves inspection has no project confinement.
        with mock.patch.object(continuation, "ROOT", self.root / "different-project"):
            self.assertEqual(inspect_parent(self.adapter)["adapter_path"], str(self.adapter))
        with self.assertRaisesRegex(ValueError, "directory"):
            inspect_parent(self.adapter / "adapter_config.json")

    def test_adapter_file_symlink_escape_is_rejected_before_reading(self):
        config = self.adapter / "adapter_config.json"
        moved = self.root / "moved_config.json"
        config.rename(moved)
        config.symlink_to(moved)
        with mock.patch.object(continuation, "_json", side_effect=AssertionError("Must not read escaped metadata")):
            with self.assertRaisesRegex(ValueError, "symlink leaves adapter"):
                self.parent()

    def test_fp16_and_bfloat16_parents_widen_losslessly_on_fp32_base(self):
        file = self.adapter / "adapter_model.safetensors"
        original = load_file(str(file))
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                expected = {key: value.to(dtype) for key, value in original.items()}
                save_file(expected, str(file))
                parent = self.parent()
                loaded, report = load_parent_adapter(copy.deepcopy(self.original), parent, self.spec(parent))
                actual = get_peft_model_state_dict(loaded, save_embedding_layers=False)
                for key, value in expected.items():
                    self.assertTrue(torch.equal(actual[key], value))
                    self.assertEqual(actual[key].dtype, torch.float32)
                    self.assertTrue(report["dtype_conversions"][key]["lossless"])
                self.assertTrue(report["loaded_exactly"])

    def test_lossy_dtype_cast_is_rejected(self):
        parent = self.parent()
        # A half-precision base forces PEFT to narrow the full-fp32 factors.
        with self.assertRaisesRegex(ValueError, "lossy cast"):
            load_parent_adapter(copy.deepcopy(self.original).half(), parent, self.spec(parent))

if __name__ == "__main__":
    unittest.main()
