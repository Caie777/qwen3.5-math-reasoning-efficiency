"""Stage budgets and provenance only: no model loading, training or evaluation."""
from contextlib import ExitStack
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from efficient_llm.training.config import ExperimentSpec, OUTPUT_ROOT, canonical_json, create_run_directory, experiment_id, resolve_spec, spec_hash  # noqa: E402
from efficient_llm.training.runtime import _training_budget, sft_config, train_adapter  # noqa: E402

SUPPORT_ROOT = OUTPUT_ROOT / '_continuation_support_v1'

class StageBudgetConfigTests(unittest.TestCase):
    def test_legacy_schema_one_hashes_and_default_are_unchanged(self):
        fixtures = [({}, 'f69b6f41c12cc0490585b1057935fb59d87308efa1777a3210533093336306b0'),
                    ({'method': 'tara'}, 'fc197e2ac9459eea7b1f1f82102c224da1af070049efb059d9fc1134bb85a4c9'),
                    ({'method': 'hybrid', 'guided_rank': 3, 'steps': 7},
                     '3b3dc9db8835bdf5ba1b275488b692a0e9b573caa3fd6be56bf0d56cb80b1158')]
        for source, frozen_hash in fixtures:
            with self.subTest(source=source):
                self.assertEqual(spec_hash(source), frozen_hash)
                resolved = resolve_spec(source)
                self.assertNotIn('epochs', resolved)
                self.assertNotIn('parent_experiment', resolved)
                self.assertEqual(resolve_spec(resolved), resolved)
        self.assertEqual(resolve_spec(ExperimentSpec())['steps'], 25)
        self.assertEqual(spec_hash({'epochs': None, 'parent_experiment': None}), spec_hash({}))
        # Sampling identity still has exactly the original seven keys.
        identity = dict.fromkeys(('dataset_fingerprint', 'dataset_content_sha256', 'permutation_sha256',
                                  'train_content_sha256', 'dev_content_sha256',
                                  'calibration_content_sha256', 'dev_pool_size'), 'fixture')
        self.assertEqual(resolve_spec({}, sampling_identity=identity)['sampling_identity'], identity)

    def test_epoch_budget_defaults_steps_to_null_and_round_trips(self):
        for epochs in (1, .25, 1.5):
            resolved = resolve_spec({'epochs': epochs})
            self.assertIsNone(resolved['steps'])
            self.assertEqual(resolved['epochs'], float(epochs))
            self.assertIs(type(resolved['epochs']), float)
            self.assertEqual(resolve_spec(json.loads(canonical_json(resolved))), resolved)
        explicit = resolve_spec(ExperimentSpec(steps=None, epochs=1))
        self.assertEqual(explicit, resolve_spec({'epochs': 1}))
        self.assertNotEqual(spec_hash(explicit), spec_hash({'steps': 1}))
        self.assertNotEqual(spec_hash(explicit), spec_hash({'epochs': 2}))

    def test_budgets_fail_closed_on_conflict_missing_or_nonpositive_values(self):
        cases = [{'steps': 2, 'epochs': 1}, {'steps': None}, {'steps': None, 'epochs': None},
                 asdict(ExperimentSpec(epochs=1))]
        cases += [{'epochs': value} for value in (True, False, 0, -.1, '1', float('nan'), float('inf'))]
        cases += [{'steps': value} for value in (True, 0, -1, 1.5)]
        for source in cases:
            with self.subTest(source=source), self.assertRaises(ValueError):
                resolve_spec(source)
        with self.assertRaisesRegex(ValueError, 'smoke'):
            resolve_spec({'epochs': 1, 'smoke': True, 'dev_samples': 2})
        self.assertTrue(resolve_spec({'steps': 2, 'smoke': True, 'dev_samples': 2})['smoke'])

    def test_parent_and_stage_bindings_are_copied_preserved_and_hashed(self):
        parent = {'experiment_id': 'parent', 'files': {'adapter': 'a' * 64}}
        resolved = resolve_spec({'epochs': 1, 'parent_experiment': 'outputs/peft_experiments/parent'},
                                parent_identity=parent, stage_id='new-stage')
        self.assertEqual(resolve_spec(resolved), resolved)
        parent['files']['adapter'] = 'changed'
        self.assertEqual(resolved['parent_identity']['files']['adapter'], 'a' * 64)
        for changed in (resolve_spec(resolved, parent_identity={'experiment_id': 'other'}),
                        resolve_spec(resolved, stage_id='other-stage')):
            self.assertNotEqual(spec_hash(changed), spec_hash(resolved))
            self.assertNotEqual(experiment_id(changed), experiment_id(resolved))
        for source in ({'parent_experiment': ''}, {'parent_experiment': 1},
                       {'parent_identity': {}}, {'parent_identity': {'bad': float('nan')}},
                       {'stage_id': ''}, {'stage_id': 1}):
            with self.subTest(source=source), self.assertRaises(ValueError):
                resolve_spec(source)

    def test_dev_evaluation_is_opt_out_and_preserves_legacy_default_hash(self):
        self.assertNotIn('dev_evaluation', resolve_spec({}))
        self.assertEqual(spec_hash({'dev_evaluation': True}), spec_hash({}))
        disabled = resolve_spec({'dev_evaluation': False})
        self.assertIs(disabled['dev_evaluation'], False)
        self.assertEqual(resolve_spec(disabled), disabled)
        self.assertNotEqual(spec_hash(disabled), spec_hash({}))
        for value in (None, 0, 1, 'false'):
            with self.assertRaisesRegex(ValueError, 'dev_evaluation'):
                resolve_spec({'dev_evaluation': value})

    def test_parent_rslora_scaling_follows_verified_binding(self):
        ordinary = resolve_spec({'rank': 16, 'alpha': 32})
        self.assertEqual(ordinary['peft_scaling'], 2.)
        inherited = resolve_spec(ordinary, parent_identity={'use_rslora': True})
        self.assertEqual(inherited['peft_scaling'], 8.)
        self.assertEqual(resolve_spec(inherited), inherited)
        self.assertEqual(resolve_spec(ordinary, parent_identity={'use_rslora': False})['peft_scaling'], 2.)
        with self.assertRaisesRegex(ValueError, 'use_rslora'):
            resolve_spec(ordinary, parent_identity={'use_rslora': 1})

    def test_parent_guided_run_does_not_require_calibration_artifact(self):
        SUPPORT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SUPPORT_ROOT) as temp:
            run = create_run_directory({'method': 'tara', 'epochs': 1,
                                        'parent_experiment': 'parent'}, temp)
            self.assertTrue(run.is_dir())
            with self.assertRaises(FileExistsError):
                create_run_directory({'method': 'tara', 'epochs': 1, 'parent_experiment': 'parent'}, temp)
            with self.assertRaisesRegex(ValueError, 'Bind'):
                create_run_directory({'method': 'tara', 'epochs': 1}, temp)

class StageBudgetRuntimeTests(unittest.TestCase):
    def test_sft_config_sets_epoch_mode_without_touching_step_mode(self):
        for source, expected_max_steps, expected_epochs in (({'epochs': 1.5}, -1, 1.5),
                                                            ({'steps': 7}, 7, 3.0)):
            config = SimpleNamespace(num_train_epochs=3.0)
            with patch('efficient_llm.training.sft.build_sft_config', return_value=config) as build:
                actual = sft_config(resolve_spec(source), 'unused')
            self.assertEqual(build.call_args.args[0].max_steps, expected_max_steps)
            self.assertEqual(actual.num_train_epochs, expected_epochs)
            self.assertEqual(actual.per_device_train_batch_size, 1)

    def test_budget_uses_actual_loader_and_rounds_partial_accumulation_up(self):
        # Nine batches, not the 256 requested rows, control the update budget.
        trainer = SimpleNamespace(get_train_dataloader=lambda: list(range(9)))
        budget = _training_budget(trainer, resolve_spec({'epochs': 1.5}))
        self.assertEqual(budget['dataloader_batches'], 9)
        self.assertEqual(budget['optimizer_steps_per_epoch'], 3)
        self.assertEqual(budget['estimated_max_steps'], 5)
        for batches in (1, 3, 4, 5):
            trainer.get_train_dataloader = lambda batches=batches: list(range(batches))
            actual = _training_budget(trainer, resolve_spec({'epochs': 1}))
            self.assertEqual(actual['optimizer_steps_per_epoch'], (batches + 3) // 4)
        trainer.get_train_dataloader = lambda: iter(range(9))
        with self.assertRaisesRegex(ValueError, 'sized'):
            _training_budget(trainer, resolve_spec({'epochs': 1}))
        self.assertIsNone(_training_budget(trainer, resolve_spec({'steps': 2}))['dataloader_batches'])
        trainer.get_train_dataloader = lambda: []
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            _training_budget(trainer, resolve_spec({'epochs': 1}))

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'optional installed Transformers check')
    def test_installed_transformers_matches_ceil_budget_without_training(self):
        from transformers import Trainer
        # Call only arithmetic setup on a fake receiver: no Trainer/model/optimizer construction.
        receiver = SimpleNamespace(get_total_train_batch_size=lambda args: 4,
                                   get_sp_size=lambda: 1, num_examples=lambda loader: 9)
        args = SimpleNamespace(max_steps=-1, gradient_accumulation_steps=4, num_train_epochs=1.5)
        values = Trainer.set_initial_training_values(receiver, args, list(range(9)))
        self.assertEqual(values[1], 3)
        self.assertEqual(values[-1], 5)

    def _run_mock(self, source, *, batches=9, global_step=5, max_steps=5):
        spec = resolve_spec(source)
        model = Mock(config=SimpleNamespace(use_cache=True))
        model.parameters.return_value = []
        tokenizer = Mock()
        trainer = Mock()
        trainer.state = SimpleNamespace(global_step=global_step, max_steps=max_steps, epoch=1.5)
        trainer.get_train_dataloader.return_value = list(range(batches))
        trainer.train.return_value = SimpleNamespace(metrics={'train_loss': 1.1})
        factory = Mock(return_value=trainer)
        curve = SimpleNamespace(rows=[{'loss': 1.3}, {'loss': 1.1}], close=Mock())
        monitor = MagicMock()
        monitor.__enter__.return_value = SimpleNamespace(peak=123, as_dict=lambda: {'peak': 123})
        config = SimpleNamespace(to_dict=lambda: {'max_steps': -1 if spec.get('epochs') else spec['steps']})
        modules = {name: ModuleType(name) for name in ('transformers', 'trl', 'efficient_llm.training.peft.formal_runtime')}
        modules['transformers'].DataCollatorForSeq2Seq = Mock()
        modules['transformers'].TrainerCallback = object
        modules['trl'].SFTTrainer = object
        modules['efficient_llm.training.peft.formal_runtime'].make_guarded_trainer = Mock(return_value=factory)
        SUPPORT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SUPPORT_ROOT) as temp, ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch('efficient_llm.training.runtime.sft_config', return_value=config))
            stack.enter_context(patch('efficient_llm.training.runtime.format_training_rows', return_value=([], [])))
            stack.enter_context(patch('efficient_llm.training.runtime._training_callback', return_value=curve))
            stack.enter_context(patch('efficient_llm.training.runtime.MemoryMonitor', return_value=monitor))
            try:
                result = train_adapter(model, tokenizer, [], spec, temp)
            except Exception:
                trainer.save_model.assert_not_called()
                curve.close.assert_called_once_with()
                raise
            saved_budget = json.loads((Path(temp) / 'training_budget.json').read_text())
            self.assertEqual(saved_budget, result['training_budget'])
        trainer.train.assert_called_once_with()  # Never passes resume_from_checkpoint.
        self.assertNotIn('optimizers', factory.call_args.kwargs)
        curve.close.assert_called_once_with()
        return result, trainer

    def test_epoch_training_mock_records_fresh_stage_and_state_completion(self):
        result, trainer = self._run_mock({'epochs': 1.5, 'parent_experiment': 'parent'})
        self.assertEqual(result['completed_steps'], 5)
        self.assertEqual(result['completed_epochs'], 1.5)
        budget = result['training_budget']
        self.assertEqual(budget['estimated_max_steps'], 5)
        self.assertEqual(budget['trainer_max_steps'], 5)
        self.assertTrue(result['optimizer_scheduler_reinitialized'])
        self.assertFalse(result['optimizer_state_resumed'])
        self.assertFalse(result['scheduler_state_resumed'])
        self.assertIsNone(budget['resume_from_checkpoint'])
        trainer.save_model.assert_called_once()

    def test_epoch_completion_uses_state_not_our_estimate(self):
        # State is authoritative should a framework's rounding behavior change.
        result, _ = self._run_mock({'epochs': 1.5}, global_step=6, max_steps=6)
        self.assertEqual(result['training_budget']['estimated_max_steps'], 5)
        self.assertEqual(result['completed_steps'], 6)
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            self._run_mock({'epochs': 1.5}, global_step=4, max_steps=5)

    def test_explicit_steps_ignore_epoch_state_budget_but_detect_early_stop(self):
        result, _ = self._run_mock({'steps': 2}, global_step=2, max_steps=2)
        self.assertEqual(result['training_budget']['requested_steps'], 2)
        self.assertIsNone(result['training_budget']['requested_epochs'])
        with self.assertRaisesRegex(RuntimeError, 'budget'):
            self._run_mock({'steps': 2}, global_step=1, max_steps=2)

    def test_actual_training_content_drift_rejected_before_format_or_trainer(self):
        from efficient_llm.training.sampling import subset_identity  # noqa: E402
        rows = [{'sample_id': 1, 'question': 'q', 'answer': 'a'}]
        identity = subset_identity(rows)
        spec = resolve_spec({'epochs': 1}, sampling_identity={'train_content_sha256': identity['content_sha256']})
        rows[0]['answer'] = 'changed'
        modules = {name: ModuleType(name) for name in ('transformers', 'trl', 'efficient_llm.training.peft.formal_runtime')}
        modules['transformers'].DataCollatorForSeq2Seq = Mock()
        modules['transformers'].TrainerCallback = object
        modules['trl'].SFTTrainer = object
        modules['efficient_llm.training.peft.formal_runtime'].make_guarded_trainer = Mock()
        with patch.dict(sys.modules, modules), patch('efficient_llm.training.runtime.format_training_rows') as formatter:
            with self.assertRaisesRegex(ValueError, 'Actual training rows'):
                train_adapter(Mock(), Mock(), rows, spec, SUPPORT_ROOT / '_must_not_exist')
        formatter.assert_not_called()
        modules['efficient_llm.training.peft.formal_runtime'].make_guarded_trainer.assert_not_called()

if __name__ == '__main__':
    unittest.main()
