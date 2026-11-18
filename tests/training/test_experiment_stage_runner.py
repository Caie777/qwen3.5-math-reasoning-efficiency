"""Tiny/mocked stage integration; no Qwen, generation, calibration or full training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.runner as runner  # noqa: E402
import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.core.common import ROOT, write_json  # noqa: E402
from efficient_llm.training.config import spec_hash  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev  # noqa: E402

class Rows(list):
    split = 'train'
    _fingerprint = 'stage-unit'

class StageRunnerTests(unittest.TestCase):
    def setUp(self):
        namespace = ROOT / 'outputs/peft_experiments/_continuation_support_v1'
        namespace.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=namespace)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = Rows([{'sample_id': i, 'question': f'q{i}', 'answer': '#### 2'} for i in range(24)])
        selected = sample_train_dev(self.rows, train_samples=8, dev_samples=2,
                                    calibration_samples=0, dev_pool_size=4)
        manifest = selected['manifest']
        self.frozen = self.root / 'frozen.json'
        write_json(self.frozen, {**{key: manifest[key] for key in
                   ('train_samples', 'dev_samples', 'sampling_seed', 'dev_pool_size', 'calibration_samples')},
                   'sampling_identity': {key: manifest[key] for key in
                   ('train_sample_ids', 'dev_sample_ids', 'train_content_sha256', 'dev_content_sha256',
                    'dataset_content_sha256', 'permutation_sha256')}})
        self.addCleanup(patch.stopall)
        patch.object(experiment, 'FROZEN_DATA_CONFIG', self.frozen).start()

    def parent(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, get_peft_model
        from efficient_llm.training.runtime import file_record  # noqa: E402
        torch.manual_seed(101)
        base_path = self.root / 'base'
        base = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=32))
        base.save_pretrained(base_path)
        fresh = copy.deepcopy(base)
        adapter = get_peft_model(base, LoraConfig(r=2, lora_alpha=2,
            target_modules=['q_proj'], lora_dropout=0., task_type='CAUSAL_LM'))
        with torch.no_grad():
            for name, value in adapter.named_parameters():
                if 'lora_' in name:
                    value.normal_(0, .02)
        path = self.root / 'parent'
        adapter.save_pretrained(path / 'adapter')
        # Preserve the source name as a normal real saved adapter does.
        config_path = path / 'adapter/adapter_config.json'
        config = json.loads(config_path.read_text())
        config['base_model_name_or_path'] = str(base_path)
        write_json(config_path, config)
        base_id = {'name_or_path': str(base_path), 'config': file_record(base_path / 'config.json'),
                   'weight_files': {'model.safetensors': file_record(base_path / 'model.safetensors')}}
        write_json(path / 'config.json', {'method': 'vanilla', 'rank': 2, 'alpha': 2,
            'guided_rank': 0, 'placement': 'custom', 'target_modules': ['q_proj'],
            'model_name_or_path': str(base_path), 'base_identity': base_id})
        return path, fresh, base_id

    def test_new_cli_defaults_epoch_and_frozen_data_and_no_parent(self):
        spec = experiment._spec_from_args(experiment.parser().parse_args(['run']))
        self.assertEqual((spec['epochs'], spec['steps']), (1., None))
        self.assertNotIn('parent_experiment', spec)
        with patch.object(experiment, 'load_train_dataset', return_value=self.rows):
            selected = experiment._sample(spec)
        self.assertEqual(len(selected['train_rows']), 8)
        self.assertEqual(len(selected['dev_rows']), 2)

    def test_guided_subcommands_keep_tara_default_with_other_cli_options(self):
        for argv in (['prepare-guided', '--rank', '4'],
                     ['import-guided', '--init-checkpoint', 'unused', '--rank', '4']):
            spec = experiment._spec_from_args(experiment.parser().parse_args(argv))
            self.assertEqual((spec['method'], spec['guided_rank']), ('tara', 4))

    def test_explicit_budgets_are_mutually_exclusive_in_cli_and_config(self):
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            experiment._spec_from_args(experiment.parser().parse_args(['run', '--epochs', '1', '--steps', '2']))
        config = self.root / 'steps.json'
        write_json(config, {'steps': 3})
        with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
            experiment._spec_from_args(experiment.parser().parse_args(['run', '--config', str(config), '--epochs', '1']))
        explicit = experiment._spec_from_args(experiment.parser().parse_args(['run', '--steps', '2']))
        self.assertEqual(explicit['steps'], 2)
        self.assertNotIn('epochs', explicit)

    def test_custom_data_cli_allowed_but_explicit_frozen_binding_not_discarded(self):
        auto = experiment._spec_from_args(experiment.parser().parse_args(['run', '--train-samples', '9']))
        self.assertNotIn('sampling_identity', auto)
        frozen = experiment._spec_from_args(experiment.parser().parse_args([
            'run', '--config', str(self.frozen), '--train-samples', '9']))
        with patch.object(experiment, 'load_train_dataset', return_value=self.rows):
            with self.assertRaisesRegex(ValueError, 'sampling_identity'):
                experiment._sample(frozen)

    def test_parent_defaults_inherited_and_conflicts_before_training(self):
        parent, base, identity = self.parent()
        args = experiment.parser().parse_args(['run', '--parent-experiment', str(parent)])
        spec = experiment._spec_from_args(args)
        self.assertEqual((spec['rank'], spec['alpha'], spec['placement'], spec['epochs']), (2, 2., 'custom', 1.))
        self.assertEqual(spec['train_samples'], 8)  # Not the parent's old sample budget.
        self.assertIn('parent_identity', spec)
        with patch.object(experiment, 'load_train_dataset', return_value=self.rows):
            samples = experiment._sample(spec)
        for override in ({'rank': 3}, {'placement': 'mlp', 'target_modules': []}):
            bad = experiment.resolve_spec({**spec, **override})
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, 'rank|target'):
                experiment._bound(bad, copy.deepcopy(base), samples, {'base_identity': identity})

    def test_parent_stage_branches_twice_without_reinitializing_or_second_adapter(self):
        from efficient_llm.training.continuation import inspect_parent  # noqa: E402
        from peft import get_peft_model_state_dict
        parent, base, base_id = self.parent()
        before = inspect_parent(parent)['identity']
        tokenizer = type('TokenStub', (), {'eos_token_id': 2, 'pad_token_id': 2})()
        seen = []
        def fake_train(model, tokenizer, rows, spec, root):
            self.assertEqual(len(model.peft_config), 1)
            self.assertEqual([r['sample_id'] for r in rows], spec['sampling_identity'].get('train_sample_ids',
                [r['sample_id'] for r in rows]))
            seen.append(copy.deepcopy(get_peft_model_state_dict(model)))
            model.save_pretrained(root / 'adapter')
            return {'completed_steps': 2, 'training_budget': {'trainer_max_steps': 2}}
        args = experiment.parser().parse_args(['run', '--parent-experiment', str(parent),
            '--no-dev-evaluation', '--output-root', str(self.root / 'children')])
        with patch.object(experiment, 'configure_runtime'), \
             patch.object(experiment, 'load_model', side_effect=lambda *a, **k: (copy.deepcopy(base), tokenizer)), \
             patch.object(experiment, 'runtime_identity', return_value={'base_identity': base_id}), \
             patch.object(experiment, 'load_train_dataset', return_value=self.rows), \
             patch.object(experiment, 'train_adapter', side_effect=fake_train), \
             patch('efficient_llm.training.initialization.initialize_guided_random_lora', side_effect=AssertionError('no init')) as init, \
             patch('peft.get_peft_model', side_effect=AssertionError('no second adapter')) as attach, \
             patch('efficient_llm.training.evaluation_runner.evaluate_samples', side_effect=AssertionError('no generation')) as evaluate:
            one = experiment.run(args)
            two = experiment.run(args)
        self.assertNotEqual(one, two)
        self.assertEqual(len(seen), 2)
        for key in seen[0]:
            self.assertTrue(torch.equal(seen[0][key], seen[1][key]))
        self.assertEqual(inspect_parent(parent)['identity'], before)
        for child in (one, two):
            config = json.loads((child / 'config.json').read_text())
            self.assertEqual(config['config_hash'], spec_hash({k: v for k, v in config.items()
                if k not in ('config_hash', 'experiment_id')}))
            stage = json.loads((child / 'stage.json').read_text())
            self.assertTrue(stage['parent_checkpoint_unchanged'])
            self.assertFalse(stage['adapter_reinitialized'])
            self.assertTrue(stage['optimizer_reinitialized'] and stage['scheduler_reinitialized'])
            self.assertFalse(stage['exact_resume'])
            self.assertTrue((child / 'dev_skipped.json').is_file())
        for mocked in (init, attach, evaluate):
            mocked.assert_not_called()

if __name__ == '__main__':
    unittest.main()
