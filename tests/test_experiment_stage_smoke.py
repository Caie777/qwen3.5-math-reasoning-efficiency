"""Real tiny-Llama 1-epoch CPU smoke (2 steps), never Qwen/full GSM8K training."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from efficient_llm.core.common import ROOT, write_json  # noqa: E402
import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.training.continuation import inspect_parent  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev  # noqa: E402


class Rows(list):
    split = 'train'
    _fingerprint = 'tiny-real-epoch'


class TinyEpochSmoke(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('PEFT_RUN_TRAINING_SMOKE') == '1', 'opt-in tiny training; not part of no-training unit checks')
    def test_real_epoch_updates_saves_reloads_without_touching_parent(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from efficient_llm.core.common import load_model  # noqa: E402
        from safetensors.torch import load_file
        namespace = ROOT / 'outputs/peft_experiments/_continuation_support_v1'
        namespace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=namespace) as temp:
            root = Path(temp)
            base_path = root / 'tiny-base'
            torch.manual_seed(3407)
            torch.set_num_threads(1)
            base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                max_position_embeddings=64, eos_token_id=2, pad_token_id=0))
            base.save_pretrained(base_path)
            backend = Tokenizer(WordLevel({'<pad>': 0, '<s>': 1, '</s>': 2, '<unk>': 3,
                'q': 4, '2': 5, '####': 6}, unk_token='<unk>'))
            backend.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='<pad>',
                bos_token='<s>', eos_token='</s>', unk_token='<unk>')
            tok.chat_template = '{% for message in messages %}{{ message["content"] }} {% endfor %}'
            tok.save_pretrained(base_path)
            base, tok = load_model(str(base_path))
            wrapped = get_peft_model(base, LoraConfig(r=2, lora_alpha=2,
                target_modules=['q_proj'], task_type='CAUSAL_LM', lora_dropout=0.))
            with torch.no_grad():
                for name, value in wrapped.named_parameters():
                    if 'lora_' in name:
                        value.normal_(0, .02)
            parent_path = root / 'parent'
            wrapped.save_pretrained(parent_path / 'adapter')
            before = inspect_parent(parent_path)
            rows = Rows([{'sample_id': i, 'question': 'q 2', 'answer': '#### 2'} for i in range(24)])
            selected = sample_train_dev(rows, train_samples=8, dev_samples=2,
                                        calibration_samples=0, dev_pool_size=4)
            m = selected['manifest']
            config_path = root / 'data.json'
            write_json(config_path, {**{k: m[k] for k in
                ('train_samples', 'dev_samples', 'sampling_seed', 'dev_pool_size', 'calibration_samples')},
                'sampling_identity': {k: m[k] for k in
                ('train_sample_ids', 'dev_sample_ids', 'train_content_sha256', 'dev_content_sha256')}})
            args = experiment.parser().parse_args(['run', '--parent-experiment', str(parent_path),
                '--config', str(config_path), '--epochs', '1', '--max-seq-len', '16',
                '--no-gradient-checkpointing', '--no-dev-evaluation', '--threads', '1',
                '--output-root', str(root / 'children')])
            with patch.object(experiment, 'configure_runtime', side_effect=lambda threads, seed: torch.manual_seed(seed)), \
                 patch.object(experiment, 'load_train_dataset', return_value=rows), \
                 patch('efficient_llm.training.evaluation_runner.evaluate_samples', side_effect=AssertionError('No generation')), \
                 patch('efficient_llm.training.initialization.initialize_guided_random_lora', side_effect=AssertionError('No reinit')):
                child = experiment.run(args)
            stage = json.loads((child / 'stage.json').read_text())
            budget = json.loads((child / 'training_budget.json').read_text())
            self.assertEqual((budget['mode'], budget['requested_epochs'], budget['trainer_max_steps'],
                              budget['completed_steps'], budget['completed_epochs']), ('epochs', 1., 2, 2, 1.))
            self.assertEqual(budget['dataloader_batches'], 8)
            self.assertTrue(budget['optimizer_scheduler_reinitialized'])
            self.assertFalse(budget['optimizer_state_resumed'])
            self.assertEqual(inspect_parent(parent_path)['identity'], before['identity'])
            self.assertTrue(stage['parent_checkpoint_unchanged'])
            old = load_file(str(parent_path / 'adapter/adapter_model.safetensors'))
            new = load_file(str(child / 'adapter/adapter_model.safetensors'))
            self.assertTrue(any(not torch.equal(old[k], new[k]) for k in old))
            reloaded, _ = load_model(str(base_path), str(child / 'adapter'))
            state = get_peft_model_state_dict(reloaded)
            self.assertEqual(set(state), set(new))
            self.assertTrue(all(torch.equal(state[k], new[k]) for k in new))
            self.assertTrue((child / 'dev_skipped.json').is_file())
            self.assertFalse((child / 'dev_eval.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
