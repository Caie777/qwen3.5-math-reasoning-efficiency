"""Epoch checkpoint identity/CLI tests. Synthetic metadata, no model generation."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.core.common import ROOT, write_json  # noqa: E402
from efficient_llm.training.config import resolve_spec, spec_hash  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev  # noqa: E402
import efficient_llm.training.tracking.records as records  # noqa: E402
from efficient_llm.training.evaluation_runner import summarize_rows  # noqa: E402
from efficient_llm.evaluation.legacy_gsm8k import EXTRACTION_RULE, TRUNCATION_RULE  # noqa: E402
from efficient_llm.core.common import math_prompt  # noqa: E402
import hashlib


class EpochTrackingTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT / 'outputs/peft_experiments/_epoch_checkpoint_tests_v1'
        parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='synthetic-tracking-', dir=parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / 'outputs/peft_experiments/group'
        self.first = self.run / 'epochs/epoch-1'
        self.spec = resolve_spec({'method': 'vanilla', 'rank': 16, 'alpha': 16,
            'epochs': 2, 'save_each_epoch': True, 'train_samples': 8, 'dev_samples': 1,
            'calibration_samples': 0, 'dev_evaluation': False}, stage_id='synthetic-stage',
            base_identity={'name_or_path': 'fixture-base', 'config_sha256': 'fixture-base-sha'})
        self.sampling = {'train_sample_ids': list(range(8)), 'dev_sample_ids': [8]}
        self.make_metadata(self.run, self.spec, b'final synthetic weights', 4, 2)
        first_spec = {**self.spec, 'stage_id': 'synthetic-stage-epoch-1'}
        self.make_metadata(self.first, first_spec, b'epoch one synthetic weights', 2, 1)
        write_json(self.first / 'checkpoint_snapshot.json', {
            'schema_version': 1, 'model_id': first_spec['stage_id'], 'training_stage_id': self.spec['stage_id'],
            'source_experiment': str(self.run), 'source_config_hash': spec_hash(self.spec),
            'epoch': 1, 'global_step': 2, 'optimizer_reinitialized': False,
            'scheduler_reinitialized': False, 'independent_training_stage': False})
        self.env = patch.dict(os.environ, {'PEFT_TRACKING_DISABLED': '1'})
        self.env.start()
        self.addCleanup(self.env.stop)

    def make_metadata(self, path, spec, weights, steps, epoch):
        adapter = path / 'adapter'
        adapter.mkdir(parents=True)
        (adapter / 'adapter_model.safetensors').write_bytes(weights)
        write_json(adapter / 'adapter_config.json', {'r': 16, 'lora_alpha': 16, 'peft_type': 'LORA'})
        sha = records._file(adapter / 'adapter_model.safetensors')
        cfg = records._file(adapter / 'adapter_config.json')
        stage = {'stage_id': spec['stage_id'], 'parent_experiment': None}
        write_json(path / 'config.json', {**spec, 'config_hash': spec_hash(spec), 'experiment_id': path.name})
        write_json(path / 'stage.json', stage)
        write_json(path / 'provenance.json', {'base_identity': spec['base_identity'],
            'tokenizer_identity': {'fixture': True}, 'stage': stage,
            'config_hash': spec_hash(spec), 'adapter_sha256': sha['sha256'],
            'adapter_config_sha256': cfg['sha256'], 'residual_sha256': None, 'residual_metadata_sha256': None})
        write_json(path / 'sampling.json', self.sampling)
        write_json(path / 'status.json', {'status': 'completed'})
        write_json(path / 'train_metrics.json', {'completed_steps': steps, 'completed_epochs': epoch, 'train_loss': 1.})
        write_json(path / 'trainer_state.json', {'global_step': steps, 'epoch': float(epoch)})
        write_json(path / 'integrity.json', {'passed': True, 'adapter': sha, 'adapter_config': cfg})

    def models_and_training(self, bundle):
        training = [r for r in bundle['records'] if r['kind'] == 'training']
        models = [r for r in bundle['records'] if r['kind'] == 'model' and r.get('checkpoint_path')]
        return models, training

    def test_one_real_training_stage_two_models_in_root_and_all_sync(self):
        for bundle in (records.collect_experiment(self.run, root=self.root), records.collect_all(root=self.root)):
            models, training = self.models_and_training(bundle)
            self.assertEqual(len(training), 1)
            self.assertEqual(training[0]['id'], 'training-synthetic-stage')
            self.assertEqual(training[0]['config']['epochs'], 2)
            self.assertEqual(training[0]['metrics']['completed_steps'], 4)
            self.assertEqual({m['id'] for m in models}, {'synthetic-stage', 'synthetic-stage-epoch-1'})
            self.assertEqual({m['training_id'] for m in models}, {'training-synthetic-stage'})
            self.assertEqual(len({m['parent_model_id'] for m in models}), 1)
            self.assertTrue(all(m['checkpoint_status'] == 'available' for m in models))
            self.assertEqual({m['checkpoint_epoch'] for m in models}, {1, 2})
            reversed_bundle = records._deduplicate(list(reversed(bundle['records'])), [])
            self.assertEqual([r['metrics']['completed_steps'] for r in reversed_bundle if r['kind'] == 'training'], [4])

    def test_snapshot_only_sync_uses_source_training_facts_and_active_owner(self):
        write_json(self.run / 'status.json', {'status': 'running'})
        with patch.object(records, '_active', side_effect=lambda p, w: 1234 if Path(p) == self.run else None):
            models, training = self.models_and_training(records.collect_experiment(self.first, root=self.root))
        self.assertEqual(len(training), 1)
        self.assertEqual(training[0]['status'], 'running')
        self.assertEqual(training[0]['metrics']['completed_steps'], 4)
        self.assertEqual(training[0]['config']['stage_id'], 'synthetic-stage')
        self.assertEqual(models[0]['active_pid'], 1234)
        self.assertEqual(models[0]['id'], 'synthetic-stage-epoch-1')
        write_json(self.run / 'status.json', {'status': 'failed'})
        models, training = self.models_and_training(records.collect_experiment(self.first, root=self.root))
        self.assertEqual(training[0]['status'], 'failed')
        self.assertEqual(models[0]['checkpoint_status'], 'available')

    def test_bad_model_source_step_and_cycle_markers_rejected(self):
        marker_path = self.first / 'checkpoint_snapshot.json'
        good = json.loads(marker_path.read_text())
        for override in ({'model_id': 'synthetic-stage'}, {'training_stage_id': 'unrelated'},
                         {'global_step': 3}, {'epoch': True}, {'source_config_hash': 'wrong'},
                         {'source_experiment': str(self.first)}, {'independent_training_stage': True}):
            write_json(marker_path, {**good, **override})
            with self.subTest(override=override), self.assertRaises(ValueError):
                records.collect_experiment(self.first, root=self.root)
        write_json(marker_path, good)
        # A copied producer stage dict cannot override a valid checkpoint model ID.
        stage = json.loads((self.first / 'stage.json').read_text())
        write_json(self.first / 'stage.json', {**stage, 'stage_id': 'synthetic-stage'})
        models, _ = self.models_and_training(records.collect_experiment(self.first, root=self.root))
        self.assertEqual(models[0]['id'], 'synthetic-stage-epoch-1')

    def write_dev(self, path):
        question = 'What is 1+1?'
        row = {'sample_id': 8, 'question': question, 'gt': '2', 'pred': '2', 'correct': True,
               'text': '#### 2', 'prompt_sha256': hashlib.sha256(math_prompt(question).encode()).hexdigest(),
               'prompt_tokens': 10, 'generated_tokens': 3, 'latency_seconds': 1.,
               'limit_hit': False, 'possible_truncation': False}
        raw = path / 'dev_eval.jsonl'
        raw.write_text(json.dumps(row) + '\n')
        summary = {**summarize_rows([row], max_new_tokens=256),
                   'config': {'phase': 'screening', 'split': 'train', 'sample_ids': [8], 'max_new_tokens': 256},
                   'context': {'dataset_split': 'train', 'dev_ids': [8], 'train_ids': list(range(8)), 'data_hash': 'data'},
                   'data_hash': 'data', 'raw_sha256': records._hash([row]),
                   'prompt_rule': math_prompt('{question}'), 'extraction_rule': EXTRACTION_RULE,
                   'truncation_rule': TRUNCATION_RULE}
        write_json(path / 'dev_summary.json', summary)

    def test_nested_epoch_evaluation_never_binds_to_final_model(self):
        self.write_dev(self.first)
        self.write_dev(self.run)
        bundle = records.collect_experiment(self.run, root=self.root)
        evaluations = [r for r in bundle['records'] if r['kind'] == 'evaluation']
        self.assertEqual(len(evaluations), 2)
        self.assertEqual({r['model_id'] for r in evaluations}, {'synthetic-stage', 'synthetic-stage-epoch-1'})
        self.assertTrue(all(r['status'] == 'completed' and not r['verified_full_test'] for r in evaluations))
        hooked = records.collect_evaluation(self.first / 'dev_eval.jsonl', self.first / 'dev_summary.json', root=self.root)
        self.assertEqual(hooked['records'][0]['model_id'], 'synthetic-stage-epoch-1')

    @unittest.skipUnless(os.environ.get('MLFLOW_REAL_TESTS') == '1', 'opt-in isolated MLflow')
    def test_real_mlflow_one_training_run_two_checkpoint_model_ids(self):
        from efficient_llm.training.tracking.mlflow_store import TrackingStore  # noqa: E402
        store = TrackingStore(tracking_dir=self.root / 'tracking')
        bundle = records.collect_experiment(self.run, root=self.root)
        first = store.upsert(bundle['records'])
        ids = {(r['kind'], r['id']): r['mlflow_run_id'] for r in first}
        second = store.upsert(records.collect_all(root=self.root)['records'])
        self.assertEqual(ids, {(r['kind'], r['id']): r['mlflow_run_id'] for r in second})
        self.assertEqual(len(store.records('training')), 1)
        adapters = [r for r in store.records('model') if r.get('checkpoint_path')]
        self.assertEqual(len(adapters), 2)
        self.assertEqual({r['training_id'] for r in adapters}, {'training-synthetic-stage'})
        self.assertEqual(store.records('training')[0]['metrics']['completed_steps'], 4)


class EpochConfigTests(unittest.TestCase):
    def test_opt_in_validation_and_historical_default_hash(self):
        self.assertEqual(resolve_spec({}), resolve_spec({'save_each_epoch': False}))
        self.assertEqual(resolve_spec({'save_each_epoch': True, 'epochs': 2})['steps'], None)
        for args in ({'save_each_epoch': 'yes'}, {'save_each_epoch': True, 'steps': 5},
                     {'save_each_epoch': True, 'epochs': 1.5}, {'save_each_epoch': True, 'epochs': 2, 'method': 'tara'}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                resolve_spec(args)

    def test_three_cli_specs_use_base_same_fixed_data_and_only_lr_differs(self):
        specs = []
        for lr in ('2e-4', '1e-4', '5e-5'):
            args = experiment.parser().parse_args(['run', '--method', 'vanilla', '--rank', '16', '--alpha', '16',
                '--placement', 'historical', '--epochs', '2', '--save-each-epoch', '--learning-rate', lr,
                '--seed', '3407', '--sampling-seed', '3407', '--batch-size', '1', '--gradient-accumulation-steps', '4',
                '--no-dev-evaluation', '--config', str(experiment.PUBLIC_FROZEN_DATA_CONFIG)])
            spec = experiment._spec_from_args(args)
            self.assertFalse(spec.get('parent_experiment'))
            self.assertEqual((spec['train_samples'], spec['dev_samples'], spec['sampling_seed']), (512, 256, 3407))
            self.assertEqual((spec['batch_size'], spec['gradient_accumulation_steps']), (1, 4))
            self.assertEqual((spec['epochs'], spec['steps'], spec['save_each_epoch']), (2., None, True))
            specs.append({k: v for k, v in spec.items() if k != 'learning_rate'})
        self.assertTrue(specs[0] == specs[1] == specs[2])


if __name__ == '__main__':
    unittest.main()
