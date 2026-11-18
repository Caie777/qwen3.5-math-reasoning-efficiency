"""Non-invasive hooks plus real isolated-MLflow synthetic registration.

No model training/generation. All fixtures, simulated weights, and DBs are scratch.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.runner as experiment  # noqa: E402

import efficient_llm.training.tracking.hooks as hooks  # noqa: E402
import efficient_llm.training.evaluation_runner as evaluation  # noqa: E402
from tests.training.tracking import test_experiment_tracking_records as collector_fixtures

class TrackingHookTests(unittest.TestCase):
    def setUp(self):
        self.fixture = collector_fixtures.CollectorTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root = self.fixture.root
        self.tracking = self.root / 'tracking'
        self.env = patch.dict(os.environ, {'PEFT_TRACKING_DISABLED': '0',
            'PEFT_TRACKING_INCLUDE_NONPRODUCTION': '1',
            'PEFT_MLFLOW_TRACKING_DIR': str(self.tracking)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_disabled_hook_has_no_collector_or_store_side_effects(self):
        with patch.dict(os.environ, {'PEFT_TRACKING_DISABLED': '1'}), \
             patch('efficient_llm.training.tracking.records.collect_experiment') as collect:
            self.assertEqual(hooks.safe_sync_experiment('unused'), {'disabled': True})
            self.assertEqual(hooks.safe_sync_evaluation('unused', 'unused'), {'disabled': True})
        collect.assert_not_called()
        self.assertFalse(self.tracking.exists())

    def test_backend_failure_preserves_successful_files_and_writes_retry_receipt(self):
        path = self.fixture.experiment(stage_id='failure-safe-stage')
        files = {p: p.read_bytes() for p in path.rglob('*') if p.is_file()}
        with patch('efficient_llm.training.tracking.mlflow_store.TrackingStore.upsert', side_effect=RuntimeError('simulated SQLite failure')):
            result = hooks.safe_sync_experiment(path, event='training_completed')
        self.assertTrue(result['tracking_failed'])
        self.assertEqual({p: p.read_bytes() for p in files}, files)
        receipts = list((self.tracking / 'sync_failures').glob('*.json'))
        self.assertEqual(len(receipts), 1)
        self.assertEqual(json.loads(receipts[0].read_text())['event'], 'training_completed')

    def test_eval_wrapper_preserves_exact_return_and_observes_events(self):
        result = {'same_object': True}
        with patch('efficient_llm.training.evaluation_runner._evaluate_samples_impl', return_value=result) as impl, \
             patch('efficient_llm.training.tracking.hooks.safe_sync_evaluation') as track:
            actual = evaluation.evaluate_samples(None, None, [], 'raw', 'summary', split='train',
                max_new_tokens=256, context={'phase': 'screening'})
        self.assertIs(actual, result)
        self.assertEqual([call.kwargs['event'] for call in track.call_args_list],
                         ['evaluation_started', 'evaluation_completed'])
        impl.assert_called_once()

    def test_eval_wrapper_preserves_original_failure_and_marks_incomplete(self):
        failure = RuntimeError('original evaluator failure')
        with patch('efficient_llm.training.evaluation_runner._evaluate_samples_impl', side_effect=failure), \
             patch('efficient_llm.training.tracking.hooks.safe_sync_evaluation') as track:
            with self.assertRaises(RuntimeError) as caught:
                evaluation.evaluate_samples(None, None, [], 'raw', 'summary', split='test',
                    max_new_tokens=256, context={'phase': 'verification'})
        self.assertIs(caught.exception, failure)
        self.assertEqual([call.kwargs['event'] for call in track.call_args_list],
                         ['evaluation_started', 'evaluation_failed'])

    def test_cached_verify_return_also_registers_without_loading_model(self):
        import efficient_llm.training.runner as runner  # noqa: E402
        root = self.root / 'cached-experiment'
        result = {'already_completed': True}
        args = SimpleNamespace(experiment_dir=str(root), manifest='fixture-manifest', resume=True)
        with patch('efficient_llm.training.evaluation_runner.verification_protocol', return_value={'manifest': {'model_identity': {'id': 'base'}}}), \
             patch.object(experiment, '_evaluation_checkpoint', return_value=({}, {}, {}, root / 'adapter')), \
             patch('efficient_llm.training.evaluation_runner.completed_verification_result', return_value=result), \
             patch.object(experiment, 'safe_sync_evaluation') as track, \
             patch.object(experiment, 'load_model', side_effect=AssertionError('Must not load model')):
            self.assertIs(experiment.verify(args), result)
        track.assert_called_once()
        self.assertEqual(track.call_args.kwargs['event'], 'evaluation_completed')

    @unittest.skipUnless(os.environ.get('MLFLOW_REAL_TESTS') == '1', 'opt-in real isolated SQLite')
    def test_real_training_and_eval_registration_persist_and_are_idempotent(self):
        from efficient_llm.training.tracking.mlflow_store import TrackingStore  # noqa: E402
        path = self.fixture.experiment(stage_id='simulated-saved-stage')
        first = hooks.safe_sync_experiment(path)
        self.assertFalse(first.get('tracking_failed'), first)
        store = TrackingStore(tracking_dir=self.tracking)
        before = store.records()
        hooks.safe_sync_experiment(path)
        self.assertEqual([(r['kind'], r['id'], r['mlflow_run_id']) for r in store.records()],
                         [(r['kind'], r['id'], r['mlflow_run_id']) for r in before])
        started = hooks.safe_sync_evaluation(path / 'dev_eval.jsonl', path / 'dev_summary.json',
            context={'phase': 'screening', 'dataset_split': 'train'}, event='evaluation_started')
        self.assertFalse(started.get('tracking_failed'), started)
        running = store.records('evaluation')
        self.assertEqual(len(running), 1)
        self.assertEqual(running[0]['status'], 'running')
        self.fixture.dev(path)
        done = hooks.safe_sync_evaluation(path / 'dev_eval.jsonl', path / 'dev_summary.json')
        self.assertFalse(done.get('tracking_failed'), done)
        persisted = TrackingStore(tracking_dir=self.tracking).records('evaluation')
        self.assertEqual(len(persisted), 1)
        self.assertEqual(persisted[0]['id'], running[0]['id'])
        self.assertEqual(persisted[0]['status'], 'completed')
        self.assertFalse(persisted[0]['verified_full_test'])
        self.assertEqual(persisted[0]['metrics']['accuracy'], 1.)
        # Persisted metadata survives deleting original fixture weight bytes.
        (path / 'adapter/adapter_model.safetensors').unlink()
        hooks.safe_sync_experiment(path)
        model = store.get('model', 'simulated-saved-stage')
        self.assertEqual(model['checkpoint_status'], 'missing')
        self.assertTrue(model['snapshots']['sampling.json']['train_sample_ids'])
        self.assertEqual(store.records('evaluation')[0]['metrics']['correct'], 1)

if __name__ == '__main__':
    unittest.main()
