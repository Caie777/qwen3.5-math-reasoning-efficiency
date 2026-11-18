"""Tiny locally constructed real PEFT roundtrips; no model downloads/experiments."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import PretrainedConfig

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.peft.checkpoint import load_tara_checkpoint, restore_tara_residual, restore_tara_rng, save_tara_checkpoint, verify_tara_checkpoint  # noqa: E402

class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig()
        self.config._name_or_path = "tiny-local-no-download"
        self.config._commit_hash = "tiny-test-commit"
        self.first = nn.Linear(4, 3, bias=True)
        self.second = nn.Linear(3, 2, bias=True)

    def forward(self, x):
        return self.second(torch.tanh(self.first(x)))

class TestTaRACheckpoint(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(725)
        random.seed(725)
        np.random.seed(725)
        self.original = TinyBase()
        self.model = get_peft_model(copy.deepcopy(self.original), LoraConfig(
            r=2, lora_alpha=5, lora_dropout=.3, bias="none", target_modules=["first", "second"]))
        with torch.no_grad():
            for module in self.model.get_base_model().modules():
                if hasattr(module, "lora_A"):
                    a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
                    a.normal_(std=.2)
                    b.normal_(std=.2)
                    module.base_layer.weight.sub_(module.scaling["default"] * (b @ a))
        self.model.eval()
        self.x = torch.randn(5, 4)
        self.metadata = {"run": "tiny", "calibration_ids": [4, 9], "optimizer_steps": 0,
                         "initialization_report": {"modules": ["first", "second"]}}
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3])
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "init"

    def _save(self, tokenizer=None):
        return save_tara_checkpoint(self.model, tokenizer, self.path, self.metadata)

    def _assert_equal_state(self, actual, expected):
        self.assertEqual(set(actual), set(expected))
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_real_peft_roundtrip_logits_all_residual_factors_and_trainability(self):
        with torch.no_grad():
            expected = self.model(self.x)
            torch.testing.assert_close(expected, self.original(self.x), rtol=1e-6, atol=1e-7)
        manifest = self._save()
        self.assertEqual(manifest, verify_tara_checkpoint(self.path))
        self.assertEqual(manifest["metadata"], self.metadata)
        self.assertEqual(manifest["base_model"]["commit"], "tiny-test-commit")
        self.assertEqual(manifest["base_model"]["name_or_path"], "tiny-local-no-download")
        self.assertIsInstance(manifest["base_model"]["config"], dict)
        self.assertEqual(manifest["target_modules"], ["first", "second"])
        self.assertGreater(manifest["total_file_bytes"], 0)
        for name, record in manifest["files"].items():
            self.assertEqual(record["bytes"], (self.path / name).stat().st_size)
            self.assertEqual(len(record["sha256"]), 64)
        restored = load_tara_checkpoint(copy.deepcopy(self.original), self.path, is_trainable=True)
        self.assertTrue(restored.training)
        trainable = [name for name, p in restored.named_parameters() if p.requires_grad]
        self.assertEqual(len(trainable), 4)
        self.assertTrue(all("lora_A.default.weight" in n or "lora_B.default.weight" in n for n in trainable))
        self._assert_equal_state(restored.state_dict(), self.model.state_dict())
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(self.x), expected, rtol=0, atol=0)
        inference = load_tara_checkpoint(copy.deepcopy(self.original), self.path,
                                         is_trainable=False, restore_rng=False)
        self.assertFalse(inference.training)
        self.assertFalse(any(p.requires_grad for p in inference.parameters()))
        self._assert_equal_state(inference.state_dict(), self.model.state_dict())

    def test_save_preserves_weights_grad_objects_flags_and_modes(self):
        self.model.train()
        self.model.get_base_model().second.eval()
        before = copy.deepcopy(self.model.state_dict())
        modes = {m: m.training for m in self.model.modules()}
        requires = {p: p.requires_grad for p in self.model.parameters()}
        for p in self.model.parameters():
            p.grad = torch.full_like(p, .2)
        grads = {p: p.grad for p in self.model.parameters()}
        self._save()
        self._assert_equal_state(self.model.state_dict(), before)
        for m, expected in modes.items():
            self.assertEqual(m.training, expected)
        for p, expected in requires.items():
            self.assertEqual(p.requires_grad, expected)
            self.assertIs(p.grad, grads[p])
            torch.testing.assert_close(p.grad, torch.full_like(p, .2))

    def test_rng_python_numpy_torch_exact_restore_after_model_construction(self):
        self._save()
        expected = (random.random(), np.random.random(5), torch.rand(6))
        for _ in range(3):
            random.random()
            np.random.random(5)
            torch.rand(6)
        restored = load_tara_checkpoint(copy.deepcopy(self.original), self.path,
                                        is_trainable=True, restore_rng=True)
        self.assertIsNotNone(restored)
        self.assertEqual(random.random(), expected[0])
        np.testing.assert_array_equal(np.random.random(5), expected[1])
        torch.testing.assert_close(torch.rand(6), expected[2], rtol=0, atol=0)
        restore_tara_rng(self.path)
        self.assertEqual(random.random(), expected[0])
        np.testing.assert_array_equal(np.random.random(5), expected[1])
        torch.testing.assert_close(torch.rand(6), expected[2], rtol=0, atol=0)

    def test_residual_save_aliases_target_storage_without_dense_clones(self):
        pointers = {name: module.base_layer.weight.data_ptr()
                    for name, module in self.model.get_base_model().named_modules()
                    if hasattr(module, "lora_A")}
        seen = []
        def checked(tensors, filename, *args, **kwargs):
            if str(filename).endswith("tara_residual.safetensors"):
                seen.append(True)
                self.assertEqual(set(tensors), set(pointers))
                for name, tensor in tensors.items():
                    self.assertEqual(tensor.data_ptr(), pointers[name])
                    self.assertFalse(tensor.requires_grad)
            return save_file(tensors, filename, *args, **kwargs)
        with patch("safetensors.torch.save_file", side_effect=checked):
            self._save()
        self.assertEqual(seen, [True])

    def test_restore_releases_each_mmap_tensor_before_reading_next_layer(self):
        from safetensors import safe_open
        self._save()
        references, reads = [], []
        testcase = self
        @contextmanager
        def checked(*args, **kwargs):
            with safe_open(*args, **kwargs) as reader:
                class Reader:
                    def keys(self):
                        return reader.keys()

                    def get_tensor(self, name):
                        testcase.assertTrue(all(ref() is None for ref in references))
                        tensor = reader.get_tensor(name)
                        references.append(weakref.ref(tensor))
                        reads.append(name)
                        return tensor
                yield Reader()
        with patch("safetensors.safe_open", side_effect=checked):
            restore_tara_residual(copy.deepcopy(self.original), self.path)
        self.assertEqual(reads, ["first", "second", "first", "second"])
        self.assertTrue(all(ref() is None for ref in references))

    def test_checksum_corruption_rejected_before_base_mutation(self):
        self._save()
        weights = self.path / "tara_residual.safetensors"
        content = weights.read_bytes()
        weights.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
        base = copy.deepcopy(self.original)
        before = copy.deepcopy(base.state_dict())
        with self.assertRaisesRegex(ValueError, "checksum/size"):
            load_tara_checkpoint(base, self.path)
        self._assert_equal_state(base.state_dict(), before)
        with self.assertRaisesRegex(ValueError, "checksum/size"):
            restore_tara_residual(base, self.path)

    def test_missing_marker_not_treated_as_historical_adapter(self):
        self._save()
        (self.path / "tara_checkpoint.json").unlink()
        with self.assertRaisesRegex(ValueError, "completion manifest"):
            verify_tara_checkpoint(self.path)
        with self.assertRaisesRegex(ValueError, "completion manifest"):
            restore_tara_residual(copy.deepcopy(self.original), self.path)

    def test_missing_both_residual_files_with_manifest_is_not_a_legacy_noop(self):
        self._save()
        (self.path / "tara_residual.json").unlink()
        (self.path / "tara_residual.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "unexpected/missing"):
            restore_tara_residual(copy.deepcopy(self.original), self.path)

    def test_wrong_base_commit_and_wrapped_base_rejected(self):
        self._save()
        wrong = copy.deepcopy(self.original)
        wrong.config._commit_hash = "wrong"
        with self.assertRaisesRegex(ValueError, "base commit"):
            load_tara_checkpoint(wrong, self.path)
        with self.assertRaisesRegex(ValueError, "original base"):
            load_tara_checkpoint(self.model, self.path)

    def test_refuses_overwrite_and_unexpected_files(self):
        self._save()
        original = (self.path / "tara_checkpoint.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self._save()
        self.assertEqual((self.path / "tara_checkpoint.json").read_bytes(), original)
        (self.path / "extra.bin").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "unexpected/missing"):
            verify_tara_checkpoint(self.path)

    def test_failure_is_atomic_cleans_staging_and_restores_rng(self):
        class BrokenTokenizer:
            def save_pretrained(self, path):
                random.random()
                np.random.random()
                torch.rand(2)
                raise RuntimeError("tokenizer failure")
        py, ns, ts = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
        with self.assertRaisesRegex(RuntimeError, "tokenizer failure"):
            self._save(BrokenTokenizer())
        self.assertFalse(self.path.exists())
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])
        self.assertEqual(random.getstate(), py)
        self.assertEqual(np.random.get_state()[0], ns[0])
        np.testing.assert_array_equal(np.random.get_state()[1], ns[1])
        self.assertEqual(np.random.get_state()[2:], ns[2:])
        torch.testing.assert_close(torch.random.get_rng_state(), ts, rtol=0, atol=0)

    def test_tokenizer_and_metadata_saved_without_pickle(self):
        class ToyTokenizer:
            def save_pretrained(self, path):
                (path / "tokenizer_config.json").write_text('{"tiny": true}')
        manifest = self._save(ToyTokenizer())
        self.assertIn("tokenizer_config.json", manifest["files"])
        self.assertIn("tara_rng.json", manifest["files"])
        self.assertFalse(any(Path(n).suffix in (".pkl", ".pt", ".bin") for n in manifest["files"]))
        json.loads((self.path / "tara_rng.json").read_text())

    def test_legacy_residual_restore_and_historical_adapter_noop(self):
        self.assertFalse(restore_tara_residual(copy.deepcopy(self.original), self.tmp.name))
        legacy = Path(self.tmp.name)
        weight = torch.zeros_like(self.original.first.weight)
        save_file({"first": weight}, str(legacy / "tara_residual.safetensors"))
        (legacy / "tara_residual.json").write_text(json.dumps({"format_version": 1,
            "weights": "tara_residual.safetensors", "target_modules": ["first"]}))
        original = copy.deepcopy(self.original)
        self.assertTrue(restore_tara_residual(original, legacy))
        torch.testing.assert_close(original.first.weight, weight)

    def test_invalid_metadata_or_nonfrozen_residual_rejected(self):
        with self.assertRaises(ValueError):
            save_tara_checkpoint(self.model, None, self.path, {"loss": float("nan")})
        self.assertFalse(self.path.exists())
        self.model.get_base_model().first.base_layer.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            self._save()
        self.assertFalse(self.path.exists())

if __name__ == "__main__":
    unittest.main()
