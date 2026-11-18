"""Checkpoint-only balancing integration; tiny local PEFT, no Qwen/training run."""
import copy
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from transformers import PretrainedConfig

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.balance_prepare import (INIT, apply_balance_before_optimizer,  # noqa: E402
                                  balance_config_check, load_verified_tara_init,
                                  validate_preparation_output)
from efficient_llm.training.peft.checkpoint import save_tara_checkpoint  # noqa: E402
from efficient_llm.training.sft import build_sft_config, main as train_main, parse_args  # noqa: E402

class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.first = nn.Linear(4, 3)
        self.second = nn.Linear(3, 2)

    def forward(self, x):
        return SimpleNamespace(logits=self.second(torch.tanh(self.first(x))))

class BalanceIntegrationTests(unittest.TestCase):
    def setUp(self):
        Path("outputs/tara").mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir="outputs/tara")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_default_off_and_existing_presets_unchanged(self):
        self.assertEqual(parse_args([]).tara_factor_balance, "none")
        for name in ("tara-study-vanilla", "tara-study-tara"):
            args = parse_args(["--preset", name])
            self.assertEqual(args.tara_factor_balance, "none")
            self.assertIsNone(args.tara_init_checkpoint)
        new = parse_args(["--preset", "tara-study-tara-balanced"])
        self.assertEqual(new.lora_init, "tara")
        self.assertEqual(new.tara_factor_balance, "per_rank_l2")
        self.assertEqual(Path(new.tara_init_checkpoint), INIT)
        self.assertEqual((new.lora_r, new.lora_alpha, new.max_steps, new.train_samples), (8, 8, 50, 256))
        self.assertEqual(new.tara_calibration_samples, 32)

    def test_balancing_without_checkpoint_or_on_vanilla_is_rejected(self):
        for argv in (["--tara_factor_balance", "per_rank_l2"],
                     ["--preset", "tara-study-tara", "--tara_factor_balance", "per_rank_l2"]):
            with self.assertRaises(SystemExit):
                parse_args(argv)

    def _reference_config(self):
        old = parse_args(["--preset", "tara-study-tara", "--tara_calibration_samples", "32",
                          "--tara_init_checkpoint", str(INIT)])
        cli = vars(old).copy()
        cli.pop("tara_factor_balance")  # Historical metadata predates this option.
        reference = {"cli": cli, "sft_config": build_sft_config(old).to_dict(),
                     "runtime_versions": {n: version(n) for n in ("torch", "peft", "trl")}}
        path = self.root / "original_config.json"
        path.write_text(json.dumps(reference))
        return path

    def test_actual_config_diff_is_only_balance_not_hyperparameters(self):
        new = parse_args(["--preset", "tara-study-tara-balanced"])
        result = balance_config_check(new, self._reference_config())
        self.assertTrue(result["passed"])
        self.assertEqual(result["sft_nonidentity_diff"], {})
        self.assertEqual(list(result["cli_diff"]), ["tara_factor_balance"])
        new.learning_rate *= .5
        with self.assertRaises(ValueError):
            balance_config_check(new, self._reference_config())

    def test_other_checkpoint_is_not_silently_substituted(self):
        new = parse_args(["--preset", "tara-study-tara-balanced"])
        new.tara_init_checkpoint = str(self.root / "different")
        with self.assertRaisesRegex(ValueError, "same existing"):
            balance_config_check(new, self._reference_config())

    def _checkpoint(self, optimizer_steps=0, method="tara"):
        torch.manual_seed(271)
        original = TinyBase()
        model = get_peft_model(copy.deepcopy(original), LoraConfig(
            r=2, lora_alpha=2, lora_dropout=.05, bias="none", target_modules=["first", "second"]))
        with torch.no_grad():
            for m in model.modules():
                if hasattr(m, "lora_A"):
                    m.lora_A["default"].weight.normal_(std=1e-4)
                    m.lora_B["default"].weight.normal_(std=1e3)
                    m.base_layer.weight.sub_(m.lora_B["default"].weight @ m.lora_A["default"].weight)
        path = self.root / "init_checkpoint"
        manifest = save_tara_checkpoint(model, None, path, {
            "optimizer_steps": optimizer_steps, "initialization_report": {"method": method}})
        (path.parent / "init_checkpoint_verified.json").write_text(json.dumps({
            "passed": True, "checkpoint_manifest": manifest}))
        return original, path

    def test_verified_checkpoint_balance_function_then_fresh_empty_adamw(self):
        original, path = self._checkpoint()
        loaded, _ = load_verified_tara_init(copy.deepcopy(original), path)
        loaded.train()
        modes = {m: m.training for m in loaded.modules()}
        parameters = {n: p for n, p in loaded.named_parameters()}
        report = apply_balance_before_optimizer(loaded, {"x": torch.randn(2, 4)})
        self.assertTrue(report["residuals_bitwise_unchanged"])
        self.assertFalse(report["calibration_repeated"])
        self.assertFalse(report["optimizer_created"])
        self.assertLess(report["full_model_logits_invariance"]["max_abs_error"], 1e-6)
        self.assertTrue(all(p is dict(loaded.named_parameters())[n] for n, p in parameters.items()))
        self.assertTrue(all(m.training == state for m, state in modes.items()))
        optimizer = torch.optim.AdamW((p for p in loaded.parameters() if p.requires_grad), lr=2e-4)
        self.assertEqual(len(optimizer.state), 0)
        self.assertTrue(all(p.grad is None for p in loaded.parameters()))
        with self.assertRaises(ValueError):
            apply_balance_before_optimizer(loaded, {"x": torch.randn(2, 4)})

    def test_failed_verification_cannot_fallback_to_calibration(self):
        original, path = self._checkpoint()
        receipt = path.parent / "init_checkpoint_verified.json"
        state = json.loads(receipt.read_text())
        state["passed"] = False
        receipt.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "independent reload"):
            load_verified_tara_init(original, path)

    def test_no_output_can_pollute_source_checkpoint(self):
        inside = INIT / "must_not_be_created_by_preparation"
        with self.assertRaisesRegex(ValueError, "inside the source checkpoint"):
            validate_preparation_output(inside, INIT)
        self.assertFalse(inside.exists())
        fresh = self.root / "fresh_output"
        self.assertEqual(validate_preparation_output(fresh, INIT), fresh.resolve())
        self.assertFalse(fresh.exists())

    def test_nonzero_optimizer_step_checkpoint_is_rejected(self):
        original, path = self._checkpoint(optimizer_steps=50)
        with self.assertRaisesRegex(ValueError, "step-0"):
            load_verified_tara_init(original, path)

    def test_non_tara_initialization_is_rejected(self):
        original, path = self._checkpoint(method="vanilla")
        with self.assertRaisesRegex(ValueError, "not a TaRA"):
            load_verified_tara_init(original, path)

    def test_probe_restores_all_rng_and_modes_on_success_and_forward_failure(self):
        original, path = self._checkpoint()
        restored, _ = load_verified_tara_init(copy.deepcopy(original), path)
        inputs = {"x": torch.randn(2, 4)}
        for fail in (False, True):
            model = copy.deepcopy(restored).train()
            base = model.get_base_model()
            original_forward = base.forward
            def consumes_rng(*args, **kwargs):
                torch.rand(1)
                random.random()
                np.random.rand()
                if fail:
                    raise RuntimeError("toy forward failure")
                return original_forward(*args, **kwargs)
            states = (torch.get_rng_state().clone(), random.getstate(), np.random.get_state())
            modes = {m: m.training for m in model.modules()}
            with patch.object(base, "forward", side_effect=consumes_rng):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "toy forward failure"):
                        apply_balance_before_optimizer(model, inputs)
                else:
                    apply_balance_before_optimizer(model, inputs)
            self.assertTrue(torch.equal(states[0], torch.get_rng_state()))
            self.assertEqual(states[1], random.getstate())
            current = np.random.get_state()
            np.testing.assert_array_equal(states[2][1], current[1])
            self.assertEqual(states[2][0], current[0])
            self.assertEqual(states[2][2:], current[2:])
            self.assertTrue(all(m.training == value for m, value in modes.items()))

    def test_one_call_is_before_trainer_and_optimizer_creation(self):
        source = inspect.getsource(train_main)
        self.assertEqual(source.count("apply_balance_before_optimizer(model, probe)"), 1)
        self.assertLess(source.index("apply_balance_before_optimizer(model, probe)"),
                        source.index("trainer = trainer_class("))
        self.assertLess(source.index("apply_balance_before_optimizer(model, probe)"),
                        source.index("result = trainer.train()"))

if __name__ == "__main__":
    unittest.main()
