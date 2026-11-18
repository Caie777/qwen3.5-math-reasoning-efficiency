"""Formal instrumentation tests; never load Qwen, calibrate, or train it."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.formal import effective_configs  # noqa: E402
from efficient_llm.training.peft.formal_runtime import FormalMonitor, make_guarded_trainer, make_training_callback  # noqa: E402

class FormalTests(unittest.TestCase):
    def test_authorized_pair_exact_training_config_and_cal32(self):
        configs, diff = effective_configs()
        self.assertEqual(diff["sft_nonidentity_diff"], {})
        self.assertEqual(list(diff["cli_diff"]), ["lora_init"])
        for config in configs.values():
            c, s = config["cli"], config["sft_config"]
            self.assertEqual((c["lora_r"], c["lora_alpha"], c["train_samples"], c["max_steps"]), (8, 8, 256, 50))
            self.assertEqual(c["tara_calibration_samples"], 32)
            self.assertEqual(c["tara_damping_c"], .01)
            self.assertEqual(s["learning_rate"], 2e-4)
            self.assertEqual(s["per_device_train_batch_size"], 1)
            self.assertEqual(s["gradient_accumulation_steps"], 4)
            self.assertEqual(s["max_length"], 384)
            self.assertEqual(s["optim"], "adamw_torch")
            self.assertEqual(s["lr_scheduler_type"], "constant")

    def test_guarded_trainer_rejects_loss_and_gradient_before_optimizer(self):
        class FakeTrainer:
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                return inputs["loss"]
            def training_step(self, model, inputs, *args, **kwargs):
                for p in model.parameters():
                    p.grad = torch.full_like(p, float("nan"))
                return torch.tensor(1.)
        trainer = make_guarded_trainer(FakeTrainer)()
        model = nn.Linear(2, 2)
        with self.assertRaises(FloatingPointError):
            trainer.compute_loss(model, {"loss": torch.tensor(float("nan"))})
        with self.assertRaises(FloatingPointError):
            trainer.training_step(model, {})

    def test_monitor_writes_rss_events_and_failure_without_real_formal_directory(self):
        with tempfile.TemporaryDirectory(dir="outputs/tara") as tmp, patch("efficient_llm.training.peft.formal_runtime.ROOT", Path(tmp)):
            root = Path(tmp) / "outputs/tara/formal_v1/toy"
            with self.assertRaisesRegex(ValueError, "toy failure"):
                with FormalMonitor(root, "toy") as monitor:
                    monitor.emit({"event": "toy_check", "finite": True})
                    raise ValueError("toy failure")
            failure = json.loads((root / "failure.json").read_text())
            self.assertEqual(failure["exception_type"], "ValueError")
            lines = [json.loads(x) for x in (root / "toy_events.jsonl").read_text().splitlines()]
            self.assertEqual(lines[-1]["success"], False)
            self.assertTrue(all("rss_bytes" in line for line in lines))

    def test_only_sustained_order_of_magnitude_loss_explosion_stops(self):
        class Callback: pass
        class Monitor:
            step_peak = 123
            process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100))
            def emit(self, row): return row
        with tempfile.TemporaryDirectory(dir="outputs/tara") as tmp:
            callback = make_training_callback(Callback, Monitor(), tmp, 2.)
            state = SimpleNamespace(global_step=1)
            for loss in (2., 8., 30., 2., 30., 30.):
                callback.on_log(None, state, None, logs={"loss": loss, "learning_rate": .0002})
                state.global_step += 1
            with self.assertRaisesRegex(FloatingPointError, "Sustained loss explosion"):
                callback.on_log(None, state, None, logs={"loss": 30., "learning_rate": .0002})
            callback.output.close()
            rows = [json.loads(x) for x in (Path(tmp) / "training_steps.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(row["nonfinite_gradient"] is False for row in rows))

if __name__ == "__main__":
    unittest.main()
