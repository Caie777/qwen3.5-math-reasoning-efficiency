"""Tiny real fresh TaRA calibration smoke + read-only telemetry, no Qwen/generation."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model
from efficient_llm.training.runtime import initialization_norms  # noqa: E402
from efficient_llm.training.initialization import ARTIFACT_ROOT, prepare_guided_artifact, initialize_guided_random_lora  # noqa: E402


class NightPreflightTests(unittest.TestCase):
    def test_real_tiny_calibration_balance_scaling_and_base_preservation(self):
        torch.set_num_threads(1)
        torch.manual_seed(3407)
        base = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
        base.config._name_or_path = 'synthetic-night-base'
        base.config.use_cache = False
        batch = {'input_ids': torch.tensor([[1, 2, 3, 4, 5]]), 'labels': torch.tensor([[1, 2, 3, 4, 5]])}
        batches = [batch, {'input_ids': torch.tensor([[2, 4, 6, 8, 3]]), 'labels': torch.tensor([[2, 4, 6, 8, 3]])}]
        cal = {'sample_ids': [7, 9], 'content_sha256': hashlib.sha256(b'two synthetic train rows').hexdigest(),
               'ordered_id_sha256': hashlib.sha256(b'[7,9]').hexdigest(), 'seed': 3407,
               'calibration_max_seq_length': 384, 'train_pool_sample_ids': [7, 9, 11], 'forbidden_dev_ids': [8, 10]}
        identity = {'name_or_path': 'synthetic-night-base'}
        parent = ARTIFACT_ROOT / '_night_smoke_tests'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='synthetic-', dir=parent) as directory:
            artifact = prepare_guided_artifact(copy.deepcopy(base), None, batches, 2, ['q_proj', 'v_proj'],
                Path(directory) / 'artifact', base_identity=identity, calibration_identity=cal,
                seed=3407, calibration_max_seq_length=384, lora_dropout=.05)
            self.assertEqual(artifact['metadata']['capacity_rank'], 2)
            self.assertIn('not unmodified', artifact['metadata']['method_variant'])
            self.assertEqual(len(artifact['metadata']['balancing_reports']), 2)
            self.assertGreater(artifact['metadata']['preparation_seconds'], 0)
            base.eval()
            with torch.no_grad():
                expected = base(**batch).logits.clone()
            wrapped = get_peft_model(copy.deepcopy(base), LoraConfig(r=2, lora_alpha=2,
                                     lora_dropout=.05, target_modules=['q_proj', 'v_proj']))
            initialize_guided_random_lora(wrapped, artifact, 2, expected_calibration_identity=cal,
                                         expected_base_identity=identity)
            wrapped.eval()
            with torch.no_grad():
                actual = wrapped(**batch).logits
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            before = {name: value.clone() for name, value in wrapped.state_dict().items()}
            rng = torch.get_rng_state().clone()
            observation = initialization_norms(wrapped)
            self.assertEqual(observation['module_count'], 2)
            self.assertEqual({row['scaling'] for row in observation['modules'].values()}, {1.})
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertTrue(all(torch.equal(value, before[name]) for name, value in wrapped.state_dict().items()))

    def test_invalid_norm_is_fail_closed(self):
        base = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=['q_proj']))
        module = next(m for m in model.modules() if hasattr(m, 'lora_A'))
        with torch.no_grad():
            module.lora_A['default'].weight[0, 0] = float('nan')
        with self.assertRaises(FloatingPointError):
            initialization_norms(model)


if __name__ == '__main__':
    unittest.main()
