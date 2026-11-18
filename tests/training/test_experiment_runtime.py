"""Protocol and persistence adapters, without Qwen/training/generation."""
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.core.common import ROOT  # noqa: E402
from efficient_llm.training.config import resolve_spec  # noqa: E402
from efficient_llm.training.runtime import format_training_rows, sft_config, save_residuals, train_adapter  # noqa: E402

PATCH_ROOT = ROOT / 'outputs/peft_experiments/_patch_v2'
from efficient_llm.training.peft.checkpoint import restore_tara_residual  # noqa: E402

class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert len(messages) == 2 and messages[1]['role'] == 'assistant'
        assert kwargs['enable_thinking'] is False
        return 'full user prompt plus full assistant answer'
    def __call__(self, text, **kwargs):
        assert kwargs['add_special_tokens'] is False
        return {'input_ids': [1, 2, 3, 4, 5, 6]}

class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        PATCH_ROOT.mkdir(parents=True, exist_ok=True)

    def test_format_is_full_sequence_labels_and_same_truncation(self):
        dataset, lengths = format_training_rows(Tokenizer(),
            [{'sample_id': 7, 'question': 'q', 'answer': 'chain #### 4'}], 4)
        self.assertEqual(dataset[0], {'input_ids': [1, 2, 3, 4], 'labels': [1, 2, 3, 4],
                                      'attention_mask': [1, 1, 1, 1]})
        self.assertEqual(lengths[0], {'sample_id': 7, 'raw_length': 6, 'training_length': 4})

    def test_sft_defaults_reuse_historical_optimizer_loss_and_batch_protocol(self):
        spec = resolve_spec({'method': 'vanilla'})
        cfg = sft_config(spec, PATCH_ROOT / '_unit_no_output')
        self.assertEqual(cfg.per_device_train_batch_size, 1)
        self.assertEqual(cfg.gradient_accumulation_steps, 4)
        self.assertEqual(cfg.learning_rate, 2e-4)
        self.assertEqual(cfg.max_length, 384)
        self.assertEqual(cfg.optim.value, 'adamw_torch')
        self.assertEqual(cfg.lr_scheduler_type.value, 'constant')
        self.assertEqual((cfg.adam_beta1, cfg.adam_beta2, cfg.adam_epsilon), (.9, .999, 1e-8))
        self.assertEqual(cfg.weight_decay, 0.)
        self.assertEqual(cfg.max_grad_norm, 1.)
        self.assertFalse(cfg.fp16 or cfg.bf16 or cfg.packing or cfg.padding_free)
        self.assertFalse(cfg.completion_only_loss or cfg.assistant_only_loss)
        self.assertTrue(cfg.gradient_checkpointing)
        self.assertEqual(cfg.gradient_checkpointing_kwargs, {'use_reentrant': False})
        self.assertEqual((cfg.seed, cfg.data_seed), (3407, 3407))
        self.assertEqual(cfg.dataset_kwargs, {'skip_prepare_dataset': True})

    def test_checkpointing_override_keeps_sampling_seed_out_of_training_rng_config(self):
        spec = resolve_spec({'seed': 17, 'sampling_seed': 3407,
                             'gradient_checkpointing': False, 'lora_dropout': 0})
        cfg = sft_config(spec, PATCH_ROOT / '_unit_no_output')
        self.assertFalse(cfg.gradient_checkpointing)
        self.assertEqual((cfg.seed, cfg.data_seed), (17, 17))
        self.assertEqual(cfg.gradient_checkpointing_kwargs, {'use_reentrant': False})
        self.assertEqual(cfg.optim.value, 'adamw_torch')
        self.assertEqual(cfg.lr_scheduler_type.value, 'constant')
        self.assertEqual((cfg.adam_beta1, cfg.adam_beta2, cfg.adam_epsilon), (.9, .999, 1e-8))
        self.assertEqual((cfg.learning_rate, cfg.max_grad_norm, cfg.weight_decay), (2e-4, 1., 0.))

    def test_mock_train_adapter_input_gradient_hook_follows_checkpoint_flag(self):
        # The entire Trainer/optimizer lifecycle is mocked; no train or backward
        # operation executes. Only metadata files under _patch_v2 are written.
        for enabled in (False, True):
            spec = resolve_spec({'steps': 2, 'gradient_checkpointing': enabled})
            model, tokenizer = Mock(), Mock()
            model.parameters.return_value = []
            model.config = SimpleNamespace(use_cache=True)
            trainer = Mock()
            trainer.state = SimpleNamespace(global_step=2)
            trainer.train.return_value = SimpleNamespace(metrics={'train_loss': 1.1})
            factory = Mock(return_value=trainer)
            curve = SimpleNamespace(rows=[{'loss': 1.3}, {'loss': 1.1}], close=Mock())
            memory = SimpleNamespace(peak=123, as_dict=lambda: {'sampled_peak_rss_bytes': 123})
            monitor = MagicMock()
            monitor.__enter__.return_value = memory
            config = SimpleNamespace(to_dict=lambda: {'gradient_checkpointing': enabled})
            with tempfile.TemporaryDirectory(dir=PATCH_ROOT) as temp, ExitStack() as stack:
                stack.enter_context(patch('efficient_llm.training.runtime.sft_config', return_value=config))
                stack.enter_context(patch('efficient_llm.training.runtime.format_training_rows', return_value=(Mock(), [])))
                stack.enter_context(patch('efficient_llm.training.runtime._training_callback', return_value=curve))
                stack.enter_context(patch('efficient_llm.training.runtime.MemoryMonitor', return_value=monitor))
                guarded = stack.enter_context(patch('efficient_llm.training.peft.formal_runtime.make_guarded_trainer', return_value=factory))
                stack.enter_context(patch('transformers.DataCollatorForSeq2Seq', return_value=Mock()))
                result = train_adapter(model, tokenizer, [], spec, temp)
            self.assertEqual(result['completed_steps'], 2)
            self.assertEqual(model.enable_input_require_grads.call_count, int(enabled))
            self.assertFalse(model.config.use_cache)
            guarded.assert_called_once()
            trainer.train.assert_called_once_with()
            curve.close.assert_called_once_with()

    def test_new_residual_layout_is_readable_by_existing_restore_helper(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        cfg = LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
        model = get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=2, lora_alpha=5,
                    target_modules=['q_proj'], bias='none'))
        module = model.base_model.model.model.layers[0].self_attn.q_proj
        with torch.no_grad(): module.base_layer.weight.sub_(.1)
        with tempfile.TemporaryDirectory(dir=PATCH_ROOT) as temp:
            record = save_residuals(model, temp, 'unit')
            self.assertEqual(len(record['sha256']), 64)
            metadata = json.loads((Path(temp) / 'tara_residual.json').read_text())
            self.assertEqual(metadata['target_modules'], ['model.layers.0.self_attn.q_proj'])
            fresh = LlamaForCausalLM(cfg)
            self.assertTrue(restore_tara_residual(fresh, temp))
            self.assertTrue(torch.equal(fresh.model.layers[0].self_attn.q_proj.weight,
                                        module.base_layer.weight))

if __name__ == '__main__': unittest.main()
