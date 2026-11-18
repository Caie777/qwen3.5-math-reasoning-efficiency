"""Offline miniature Llama only: 8 rows x 2 epochs = 4 CPU updates; no generation."""
import copy
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from trl import SFTTrainer

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.core.common import ROOT, write_json  # noqa: E402
from efficient_llm.training.config import resolve_spec, spec_hash  # noqa: E402
from efficient_llm.training.epoch_checkpoints import EpochCheckpointCallback  # noqa: E402
from efficient_llm.training.runtime import file_record, train_adapter  # noqa: E402
from efficient_llm.training.sampling import subset_identity  # noqa: E402

FIXTURES = ROOT / 'outputs/peft_experiments/_epoch_checkpoint_tests_v1'

class EpochCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FIXTURES.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='synthetic-fixture-', dir=FIXTURES)
        self.root = Path(self.temporary.name)
        self.tracking_disabled = patch.dict(os.environ, PEFT_TRACKING_DISABLED='1', HF_HUB_OFFLINE='1')
        self.tracking_disabled.start()
        self.addCleanup(self.tracking_disabled.stop)
        self.addCleanup(self.temporary.cleanup)

    def test_restricts_opt_in_to_integer_vanilla_cpu_complete_epochs(self):
        trainer = SimpleNamespace(args=SimpleNamespace(dataloader_drop_last=False, world_size=1, use_cpu=True))
        for spec in ({'method': 'vanilla', 'epochs': None}, {'method': 'vanilla', 'epochs': 1.5},
                     {'method': 'tara', 'epochs': 2}, {'method': 'vanilla', 'epochs': 0}):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, 'integer epochs'):
                EpochCheckpointCallback(trainer, None, spec, self.root, {})
        for field, value in (('dataloader_drop_last', True), ('world_size', 2), ('use_cpu', False)):
            previous = getattr(trainer.args, field)
            setattr(trainer.args, field, value)
            with self.assertRaisesRegex(ValueError, 'CPU world_size=1'):
                EpochCheckpointCallback(trainer, None, {'method': 'vanilla', 'epochs': 2}, self.root, {})
            setattr(trainer.args, field, previous)

    def test_continuity_guard_and_final_completion_wait_for_save(self):
        trainer = SimpleNamespace(args=SimpleNamespace(dataloader_drop_last=False, world_size=1, use_cpu=True))
        callback = EpochCheckpointCallback(trainer, None,
            {'method': 'vanilla', 'epochs': 1}, self.root, {'optimizer_steps_per_epoch': 2})
        optimizer = SimpleNamespace(state={0: {'step': torch.tensor(2)}})
        scheduler = SimpleNamespace(last_epoch=2)
        state = SimpleNamespace(epoch=1., global_step=2)
        with self.assertRaisesRegex(RuntimeError, 'Not all requested epochs'):
            callback.final_saved()
        callback.on_train_begin(None, state, None, optimizer=optimizer, lr_scheduler=scheduler)
        with self.assertRaisesRegex(RuntimeError, 'continuity changed'):
            callback.on_epoch_end(None, state, None, optimizer=object(), lr_scheduler=scheduler)
        self.assertEqual(callback.epoch_checkpoints, [])
        callback.on_epoch_end(None, state, None, optimizer=optimizer, lr_scheduler=scheduler)
        self.assertEqual(callback.epoch_checkpoints[0]['status'], 'pending')
        self.assertFalse(callback.epoch_checkpoints[0]['completed'])
        self.assertFalse((self.root / 'adapter').exists())
        callback.final_saved()
        self.assertEqual(callback.epoch_checkpoints[0]['status'], 'completed')

    def _inputs(self):
        rows = [{'sample_id': index, 'question': f'q{index}', 'answer': '1 #### 1'} for index in range(8)]
        dataset = Dataset.from_list([{'input_ids': [index + 4, 3, 2],
            'attention_mask': [1, 1, 1], 'labels': [index + 4, 3, 2]} for index in range(8)])
        raw = Tokenizer(WordLevel({'<pad>': 0, '<unk>': 1, '</s>': 2, 'answer': 3,
                                  **{f'id{i}': i + 4 for i in range(8)}}, unk_token='<unk>'))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token='<pad>',
                                            unk_token='<unk>', eos_token='</s>')
        tokenizer.chat_template = '{{ messages }}'
        base_dir = self.root / 'synthetic-base'
        cfg = LlamaConfig(vocab_size=12, hidden_size=8, intermediate_size=16,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                          max_position_embeddings=32, pad_token_id=0, eos_token_id=2)
        cfg._name_or_path = str(base_dir)
        cfg.save_pretrained(base_dir)
        torch.manual_seed(73)
        base = LlamaForCausalLM(cfg)
        wrapped = get_peft_model(copy.deepcopy(base), LoraConfig(task_type='CAUSAL_LM', r=2,
            lora_alpha=4, lora_dropout=.05, target_modules=['q_proj', 'v_proj']))
        identity = subset_identity(rows)
        spec = resolve_spec({'method': 'vanilla', 'epochs': 2, 'rank': 2, 'alpha': 4,
            'model_name_or_path': str(base_dir), 'gradient_checkpointing': False,
            'train_samples': 8, 'calibration_samples': 0, 'dev_samples': 1,
            'max_seq_len': 16, 'batch_size': 1, 'gradient_accumulation_steps': 4,
            'dev_evaluation': False}, stage_id='synthetic-stage',
            sampling_identity={'train_identity': identity}, base_identity={'name_or_path': str(base_dir)})
        return rows, dataset, tokenizer, base, wrapped, spec

    def _metadata(self, root, spec):
        root.mkdir()
        write_json(root / 'config.json', {**spec, 'config_hash': spec_hash(spec), 'experiment_id': root.name})
        write_json(root / 'sampling.json', {'train_sample_ids': list(range(8)), 'dev_sample_ids': [8]})
        write_json(root / 'stage.json', {'stage_id': spec['stage_id'], 'training_config': spec,
                                      'optimizer_reinitialized': True, 'scheduler_reinitialized': True})
        write_json(root / 'provenance.json', {'base_identity': spec['base_identity'],
            'tokenizer_identity': {'fixture': True}, 'sampling': {'fixture': True},
            'config_hash': spec_hash(spec), 'parent_identity': {'preserved': 'fixture'}})

    @unittest.skipUnless(os.environ.get('PEFT_RUN_TRAINING_SMOKE') == '1', 'opt-in tiny training; not part of no-training unit checks')
    def test_uninterrupted_two_epochs_snapshot_reload_rng_and_native_equivalence(self):
        rows, dataset, tokenizer, base, initial, spec = self._inputs()
        recorded = []
        trainers = []
        saves = []
        callbacks = []

        class AuditedTrainer(SFTTrainer):
            def __init__(trainer, *args, **kwargs):
                super().__init__(*args, **kwargs)
                trainers.append(trainer)
            def training_step(trainer, model, inputs, *args, **kwargs):
                recorded.append((id(trainer), int(inputs['input_ids'][0, 0]) - 4))
                return super().training_step(model, inputs, *args, **kwargs)
            def save_model(trainer, output_dir=None, *args, **kwargs):
                saves.append(str(output_dir))
                return super().save_model(output_dir, *args, **kwargs)

        def snapshot_write(path, value):
            path = Path(path)
            if path.name == 'checkpoint_snapshot.json':
                self.assertFalse((path.parent / 'config.json').exists())
            if path.name == 'config.json':
                self.assertTrue((path.parent / 'checkpoint_snapshot.json').exists())
                self.assertTrue((path.parent / 'provenance.json').exists())
                self.assertTrue((path.parent / 'trainer_state.json').exists())
            write_json(path, value)

        def tracking_hook(*args, **kwargs):
            # A hostile instrumentation consumer cannot perturb dropout or sampling.
            random.random()
            np.random.rand()
            torch.rand(7)
            return {'disabled': True}

        class AuditedCallback(EpochCheckpointCallback):
            def __init__(callback, *args, **kwargs):
                super().__init__(*args, **kwargs)
                callbacks.append(callback)
            def _save_snapshot(callback, target, entry):
                python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
                modes = [module.training for module in callback.trainer.model.modules()]
                # Outer on_epoch_end context owns restoration; validate after it below.
                super()._save_snapshot(target, entry)
                callback.expected_rng = (python_rng, numpy_rng, torch_rng, modes)
            def on_epoch_end(callback, *args, **kwargs):
                result = super().on_epoch_end(*args, **kwargs)
                if len(callback.epoch_checkpoints) == 1:
                    python_rng, numpy_rng, torch_rng, modes = callback.expected_rng
                    self.assertEqual(random.getstate(), python_rng)
                    self.assertEqual(np.random.get_state()[0], numpy_rng[0])
                    np.testing.assert_array_equal(np.random.get_state()[1], numpy_rng[1])
                    self.assertEqual(np.random.get_state()[2:], numpy_rng[2:])
                    self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
                    self.assertEqual([module.training for module in callback.trainer.model.modules()], modes)
                    self.assertTrue(callback.epoch_checkpoints[-1]['completed'])
                else:
                    self.assertFalse(callback.epoch_checkpoints[-1]['completed'])
                return result

        final_hashes = []
        for enabled in (False, True):
            root = self.root / ('snapshot' if enabled else 'native')
            run_spec = {**spec, 'save_each_epoch': True} if enabled else spec
            self._metadata(root, run_spec)
            model = copy.deepcopy(initial)
            with (patch('efficient_llm.training.runtime.format_training_rows', return_value=(dataset, [])),
                  patch('efficient_llm.training.peft.formal_runtime.make_guarded_trainer', return_value=AuditedTrainer),
                  patch('efficient_llm.training.epoch_checkpoints.EpochCheckpointCallback', AuditedCallback),
                  patch('efficient_llm.training.epoch_checkpoints.write_json', side_effect=snapshot_write),
                  patch('efficient_llm.training.tracking.hooks.safe_sync_experiment', side_effect=tracking_hook) as sync):
                metrics = train_adapter(model, tokenizer, rows, run_spec, root)
            self.assertEqual(metrics['completed_steps'], 4)
            self.assertEqual(metrics['completed_epochs'], 2)
            self.assertEqual(metrics['training_budget']['dataloader_batches'], 8)
            self.assertEqual(metrics['training_budget']['optimizer_steps_per_epoch'], 2)
            final_hashes.append(file_record(root / 'adapter/adapter_model.safetensors')['sha256'])
            seen = [sample_id for trainer_id, sample_id in recorded if trainer_id == id(trainers[-1])]
            self.assertEqual(len(seen), 16)
            self.assertEqual(sorted(seen[:8]), list(range(8)))
            self.assertEqual(sorted(seen[8:]), list(range(8)))
            if not enabled:
                self.assertNotIn('epoch_checkpoints', metrics)
                self.assertNotIn('continuity', metrics)
                self.assertFalse((root / 'epochs').exists())
                sync.assert_not_called()
                continue
            self.assertEqual(sync.call_count, 1)
            self.assertEqual(len(callbacks), 1)
            entries, proof = metrics['epoch_checkpoints'], metrics['continuity']
            self.assertEqual([entry['global_step'] for entry in entries], [2, 4])
            self.assertEqual([entry['model_id'] for entry in entries], ['synthetic-stage-epoch-1', 'synthetic-stage'])
            self.assertTrue(all(entry['completed'] and entry['status'] == 'completed' for entry in entries))
            self.assertEqual({row['optimizer_object_id'] for row in proof['epochs']}, {proof['optimizer_object_id']})
            self.assertEqual({row['scheduler_object_id'] for row in proof['epochs']}, {proof['scheduler_object_id']})
            self.assertEqual([row['adam_state_step_min'] for row in proof['epochs']], [2., 4.])
            self.assertEqual([row['adam_state_step_max'] for row in proof['epochs']], [2., 4.])
            self.assertEqual([row['scheduler_last_epoch'] for row in proof['epochs']], [2, 4])
            self.assertFalse((root / 'checkpoint_snapshot.json').exists())
            self.assertFalse((root / 'epochs/epoch-2').exists())
            self.assertEqual([path for path in saves if path.startswith(str(root))],
                             [str(root / 'epochs/epoch-1/adapter'), str(root / 'adapter')])
            snapshot = root / 'epochs/epoch-1'
            marker = json.loads((snapshot / 'checkpoint_snapshot.json').read_text())
            self.assertFalse(marker['independent_training_stage'])
            self.assertEqual(marker['source_experiment'], str(root.resolve()))
            self.assertEqual(marker['source_config_hash'], spec_hash(run_spec))
            trainer_state = json.loads((snapshot / 'trainer_state.json').read_text())
            self.assertEqual((trainer_state['epoch'], trainer_state['global_step']), (1., 2))
            config = json.loads((snapshot / 'config.json').read_text())
            bound = {key: value for key, value in config.items() if key not in ('config_hash', 'experiment_id')}
            self.assertEqual(config['config_hash'], spec_hash(bound))
            self.assertEqual(config['stage_id'], 'synthetic-stage-epoch-1')
            provenance = json.loads((snapshot / 'provenance.json').read_text())
            self.assertEqual(provenance['config_hash'], config['config_hash'])
            self.assertEqual(provenance['parent_identity'], {'preserved': 'fixture'})
            self.assertEqual(provenance['tokenizer_identity'], {'fixture': True})
            self.assertEqual(provenance['adapter_sha256'], file_record(snapshot / 'adapter/adapter_model.safetensors')['sha256'])
            self.assertTrue(json.loads((snapshot / 'integrity.json').read_text())['passed'])
            self.assertEqual(json.loads((snapshot / 'status.json').read_text())['status'], 'completed')
            from efficient_llm.training.runner import _evaluation_checkpoint  # noqa: E402
            with patch('gsm8k_full_benchmark.cached_base_identity', return_value=(spec['base_identity'], None)):
                checked_spec, checked_provenance, identity, adapter_path = _evaluation_checkpoint(snapshot)
            self.assertEqual(checked_spec, config)
            self.assertEqual(checked_provenance, provenance)
            self.assertEqual(identity['config_hash'], config['config_hash'])
            self.assertEqual(adapter_path, snapshot / 'adapter')
            for checkpoint in (snapshot, root):
                restored = PeftModel.from_pretrained(copy.deepcopy(base), checkpoint / 'adapter')
                actual = load_file(str(checkpoint / 'adapter/adapter_model.safetensors'))
                from peft import get_peft_model_state_dict
                restored_state = get_peft_model_state_dict(restored)
                for key in actual:
                    self.assertTrue(torch.equal(restored_state[key], actual[key]))
            first, last = (load_file(str(path / 'adapter/adapter_model.safetensors')) for path in (snapshot, root))
            self.assertTrue(any(not torch.equal(first[key], last[key]) for key in first))
        self.assertEqual(len(trainers), 2)  # Exactly one Trainer for each independent test run.
        self.assertEqual(final_hashes[0], final_hashes[1])

if __name__ == '__main__':
    unittest.main()
