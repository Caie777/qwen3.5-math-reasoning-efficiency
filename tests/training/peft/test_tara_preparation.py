"""Offline inventory/checkpoint tests, no model download or experiment."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from safetensors.torch import save_file

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.checkpoint import restore_tara_residual  # noqa: E402
from efficient_llm.training.peft.prepare import block_groups, errors, inventory, subset_identity  # noqa: E402
from efficient_llm.training.peft.presets import validate_study_pair  # noqa: E402
from efficient_llm.training.sft import parse_args  # noqa: E402

class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(3, 4)
        self.up_proj = nn.Linear(3, 6)

class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([TinyBlock(), TinyBlock()])
        self.config = SimpleNamespace(hidden_size=3, intermediate_size=6,
                                      num_hidden_layers=2, layer_types=["full_attention"] * 2)

class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        Path("outputs/tara").mkdir(parents=True, exist_ok=True)

    def test_preservation_gate_rejects_nonfinite_or_wrong_shapes(self):
        for bad in (torch.tensor([float("nan")]), torch.tensor([float("inf")]), torch.zeros(2)):
            with self.assertRaises(ValueError):
                errors(bad, torch.zeros(1))
        self.assertEqual(errors(torch.zeros(1), torch.zeros(1))["max_abs_error"], 0)

    def test_inventory_bytes_and_block_grouping(self):
        model = TinyModel()
        structure, memory = inventory(model, ["q_proj", "up_proj"])
        self.assertEqual(structure["matched_module_count"], 4)
        self.assertEqual(len(structure["actual_layers"]), 2)
        self.assertEqual(memory["all_targets_covariance_bytes"], 2 * 4 * (9 + 16 + 9 + 36))
        self.assertEqual(memory["full_target_calibration_passes"], 2)
        self.assertEqual(block_groups(model, ["q_proj", "up_proj"]),
                         [["layers.0.q_proj", "layers.0.up_proj"],
                          ["layers.1.q_proj", "layers.1.up_proj"]])

    def test_subset_fingerprint_records_content_and_order(self):
        rows = [{"sample_id": i, "question": f"q{i}", "answer": f"a{i}"} for i in range(2)]
        identity = subset_identity(rows)
        self.assertEqual(identity["sample_ids"], [0, 1])
        self.assertEqual(identity, subset_identity(rows.copy()))
        self.assertNotEqual(identity, subset_identity(rows[::-1]))
        changed = [{**row, "answer": "different"} for row in rows]
        self.assertNotEqual(identity["content_sha256"], subset_identity(changed)["content_sha256"])

    def test_checkpoint_rejects_different_recorded_base_commit(self):
        model = TinyModel()
        model.config._commit_hash = "actual"
        with tempfile.TemporaryDirectory(dir="outputs/tara") as tmp:
            (Path(tmp) / "tara_residual.json").write_text(json.dumps({"format_version": 1,
                "weights": "tara_residual.safetensors", "target_modules": [],
                "base_model_commit": "wrong"}))
            with self.assertRaisesRegex(ValueError, "base commit"):
                restore_tara_residual(model, tmp)

    def test_actual_cli_metadata_matches_only_init(self):
        left, right = [vars(parse_args(["--preset", name]))
                       for name in ["tara-study-vanilla", "tara-study-tara"]]
        validate_study_pair(left, right)
        self.assertEqual(left["max_steps"], 50)
        self.assertEqual(left["train_samples"], 256)
        self.assertEqual(left["seed"], 3407)
        self.assertEqual(left["lora_alpha"], left["lora_r"])

    def test_residual_restore_roundtrip_and_historical_noop(self):
        model = TinyModel()
        with tempfile.TemporaryDirectory(dir="outputs/tara") as tmp:
            self.assertFalse(restore_tara_residual(model, tmp))
            name = "layers.0.q_proj"
            original = model.layers[0].q_proj.weight.detach().clone()
            residual = original - 0.1
            save_file({name: residual}, str(Path(tmp) / "tara_residual.safetensors"))
            with self.assertRaises(ValueError):
                restore_tara_residual(model, tmp)
            meta = {"format_version": 1, "weights": "tara_residual.safetensors", "target_modules": [name]}
            (Path(tmp) / "tara_residual.json").write_text(json.dumps(meta))
            self.assertTrue(restore_tara_residual(model, tmp))
            torch.testing.assert_close(model.layers[0].q_proj.weight, residual)
            # Adapter is additive on the restored residual, not original W0.
            torch.testing.assert_close(model.layers[0].q_proj.weight + .1, original)

    def test_residual_validation_is_atomic(self):
        model = TinyModel()
        old = model.layers[0].q_proj.weight.detach().clone()
        with tempfile.TemporaryDirectory(dir="outputs/tara") as tmp:
            weights = {"layers.0.q_proj": torch.zeros_like(old), "layers.1.up_proj": torch.zeros(1, 1)}
            save_file(weights, str(Path(tmp) / "tara_residual.safetensors"))
            (Path(tmp) / "tara_residual.json").write_text(json.dumps({"format_version": 1,
                "weights": "tara_residual.safetensors", "target_modules": list(weights)}))
            with self.assertRaises(ValueError):
                restore_tara_residual(model, tmp)
            torch.testing.assert_close(model.layers[0].q_proj.weight, old)

if __name__ == "__main__":
    unittest.main()
