"""Data-only audit/runner guards; never train, generate, calibrate or load a model."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev, validate_sampling_identity  # noqa: E402
from gsm8k_sampling_audit import IDENTITY_KEYS, measurements, ks_distance, summarize


class Rows(list):
    split = 'train'
    _fingerprint = 'unit-train'


class SamplingAuditTests(unittest.TestCase):
    def setUp(self):
        self.rows = Rows([{'sample_id': i, 'question': f'Question {i}: 2 apples?',
                           'answer': 'Two plus one <<2+1=3>>3. #### 3'} for i in range(100)])
        self.spec = experiment.resolve_spec({'train_samples': 30, 'dev_samples': 10,
                                             'dev_pool_size': 20, 'calibration_samples': 4})
        self.samples = sample_train_dev(self.rows, seed=3407, train_samples=30, dev_samples=10,
                                       dev_pool_size=20, calibration_samples=4)
        self.binding = {key: self.samples['manifest'][key] for key in IDENTITY_KEYS}

    def test_every_frozen_key_verified_and_unknown_key_fails_closed(self):
        validate_sampling_identity(self.samples, self.binding)
        for key in self.binding:
            changed = {**self.binding, key: None}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_sampling_identity(self.samples, changed)
        with self.assertRaisesRegex(ValueError, 'unknown'):
            validate_sampling_identity(self.samples, {'unknown': 1})
        for bad in ({}, [], 'hash'):
            with self.assertRaises(ValueError):
                validate_sampling_identity(self.samples, bad)

    def test_replay_with_frozen_config_consumes_exact_ordered_rows(self):
        frozen = experiment.resolve_spec({**self.spec, 'sampling_identity': self.binding})
        with patch.object(experiment, 'load_train_dataset', return_value=self.rows):
            replay = experiment._sample(frozen)
            self.assertEqual(replay, self.samples)
            # Training RNG seed and optimization settings don't alter this set.
            replay2 = experiment._sample({**frozen, 'seed': 99, 'steps': 128})
            self.assertEqual(replay2, replay)
            # Unbound historical CLI remains backward compatible.
            self.assertEqual(experiment._sample(self.spec), replay)
            legacy_keys = ('dataset_fingerprint', 'dataset_content_sha256', 'permutation_sha256',
                           'train_content_sha256', 'dev_content_sha256',
                           'calibration_content_sha256', 'dev_pool_size')
            legacy = {key: self.binding[key] for key in legacy_keys}
            self.assertEqual(experiment._sample({**self.spec, 'sampling_identity': legacy}), replay)
            for override in ({'sampling_seed': 3408}, {'train_samples': 31},
                             {'dev_samples': 11}, {'dev_pool_size': 21}):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    experiment._sample({**frozen, **override})

    def test_source_content_or_order_drift_fails(self):
        for kind in ('content', 'order'):
            changed = Rows(copy.deepcopy(self.rows))
            if kind == 'content':
                changed[0]['question'] += ' changed'
            else:
                changed.reverse()
            with patch.object(experiment, 'load_train_dataset', return_value=changed):
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'sampling_identity'):
                    experiment._sample({**self.spec, 'sampling_identity': self.binding})

    def test_run_and_plan_reject_drift_before_runtime_or_model_or_output(self):
        bad = {**self.spec, 'sampling_identity': {**self.binding, 'train_sample_ids': [999]}}
        for command, entrypoint in (('run', experiment.run), ('plan', experiment.plan)):
            args = experiment.parser().parse_args([command])
            with patch.object(experiment, '_spec_from_args', return_value=bad), \
                 patch.object(experiment, 'load_train_dataset', return_value=self.rows), \
                 patch.object(experiment, 'configure_runtime') as runtime, \
                 patch.object(experiment, 'load_model') as load_model, \
                 patch.object(experiment, '_claim_run_directory') as claim, \
                 patch.object(experiment, '_bound') as bound:
                with self.subTest(command=command), self.assertRaisesRegex(ValueError, 'train_sample_ids'):
                    entrypoint(args)
                for side_effect in (runtime, load_model, claim, bound):
                    side_effect.assert_not_called()

    def test_real_sized_synthetic_prefixes_without_rng_reimplementation(self):
        rows = Rows([{'question': str(i), 'answer': '#### 0'} for i in range(7473)])
        old = sample_train_dev(rows, train_samples=256, dev_samples=128)
        new = sample_train_dev(rows, train_samples=512, dev_samples=256)
        for name, n in (('train', 256), ('dev', 128)):
            self.assertEqual(new[name + '_rows'][:n], old[name + '_rows'])
        self.assertFalse(set(new['manifest']['train_sample_ids']) & set(new['manifest']['dev_sample_ids']))

    def test_metric_units_numeric_literals_and_tied_bands(self):
        row = {'question': 'Pay $1,200.50 for 3/4 of 20 items, then 10% and two gifts.',
               'answer': 'A <<1+2=3>> B <<3*4=12>> #### 12'}
        values = measurements(row)
        self.assertEqual(values['question_chars'], len(row['question']))
        self.assertEqual(values['answer_words'], len(row['answer'].split()))
        self.assertEqual(values['calculation_steps'], 2)
        self.assertEqual(values['question_numbers'], 4)
        self.assertAlmostEqual(values['numbers_per_100_question_words'], 400 / len(row['question'].split()))
        tied = summarize([2, 2, 2], [2, 2, 2, 2, 2])
        self.assertEqual(tied['band_counts'], [3, 0, 0, 0, 0, 0])
        self.assertEqual(tied['ks_D_vs_full_train'], 0)
        self.assertEqual(tied['screening_flags'], [])
        self.assertEqual(ks_distance(np.array([1, 2]), np.array([3, 4])), 1)
        self.assertEqual(sum(tied['band_shares']), 1)


if __name__ == '__main__':
    unittest.main()
