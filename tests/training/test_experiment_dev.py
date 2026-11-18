"""Independent TRAIN-dev contract tests: mocks only, no model/training/download."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.runner as runner  # noqa: E402
import efficient_llm.training.runner as experiment  # noqa: E402
import efficient_llm.core.common as common  # noqa: E402
import efficient_llm.training.dev_eval as dev_eval  # noqa: E402
import efficient_llm.training.dev_eval as experiment_dev  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev  # noqa: E402

class Dataset(list):
    _fingerprint = 'unit-train-dev'
    split = 'train'

class DevTests(unittest.TestCase):
    def setUp(self):
        namespace = experiment.OUTPUT / '_patch_dev_tests'
        namespace.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=namespace)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = Dataset([{'question': f'question {i}', 'answer': 'solution #### 2'} for i in range(12)])
        self.samples = sample_train_dev(self.dataset, seed=3407, train_samples=4, dev_samples=2,
            calibration_samples=1, dev_pool_size=4, dataset_fingerprint=self.dataset._fingerprint)
        manifest = self.samples['manifest']
        binding = {key: manifest[key] for key in ('dataset_fingerprint', 'dataset_content_sha256',
            'permutation_sha256', 'train_content_sha256', 'dev_content_sha256',
            'calibration_content_sha256', 'dev_pool_size')}
        self.spec = experiment.resolve_spec({'train_samples': 4, 'dev_samples': 2,
            'calibration_samples': 1, 'dev_pool_size': 4, 'steps': 1,
            'dev_evaluation': False}, sampling_identity=binding)
        self.base = {'name_or_path': self.spec['model_name_or_path'], 'fixture': True}
        self.tokenizer_identity = {'fixture': True}
        (self.root / 'adapter').mkdir()
        (self.root / 'adapter/adapter_model.safetensors').write_bytes(b'fixture-only-not-a-model')
        self.save('adapter/adapter_config.json', {'r': 8})
        self.provenance = {'config_hash': experiment.spec_hash(self.spec), 'seed': 3407,
            'sampling_seed': 3407, 'sampling': manifest, 'base_identity': self.base,
            'tokenizer_identity': self.tokenizer_identity,
            'adapter_sha256': experiment.file_record(self.root / 'adapter/adapter_model.safetensors')['sha256'],
            'adapter_config_sha256': experiment.file_record(self.root / 'adapter/adapter_config.json')['sha256'],
            'residual_sha256': None, 'residual_metadata_sha256': None,
            'decoding': {'model_generation_config': {'num_beams': 1, 'num_return_sequences': 1},
                'enable_thinking': False, 'explicit_generation_kwargs': {'max_new_tokens': 256,
                    'do_sample': False, 'temperature': 0., 'top_p': 1., 'top_k': 0, 'pad_token_id': 2}}}
        self.save_config()
        self.save('provenance.json', self.provenance)
        self.save('sampling.json', manifest)
        # Existing failed training status/dev_skipped marker are not inference gates.
        self.save('status.json', {'status': 'failed', 'error': 'after saving checkpoint'})
        self.save('dev_skipped.json', {'skipped': True})
        self.model = Mock()
        self.model.generation_config.to_dict.return_value = {'num_beams': 1, 'num_return_sequences': 1}
        self.model.config = SimpleNamespace(use_cache=False)
        self.tokenizer = SimpleNamespace(pad_token_id=2)
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch('gsm8k_full_benchmark.cached_base_identity', return_value=(self.base, None)))
        stack.enter_context(patch.object(experiment, 'load_train_dataset', return_value=self.dataset))
        self.runtime = stack.enter_context(patch.object(experiment, 'configure_runtime'))
        self.loader = stack.enter_context(patch.object(experiment, 'load_model', return_value=(self.model, self.tokenizer)))
        stack.enter_context(patch.object(experiment, 'runtime_identity', return_value={
            'base_identity': self.base, 'tokenizer_identity': self.tokenizer_identity}))
        self.sync = stack.enter_context(patch.object(experiment, 'safe_sync_evaluation'))
        stack.enter_context(patch('efficient_llm.training.tracking.hooks.safe_sync_evaluation'))
        self.generate = stack.enter_context(patch('efficient_llm.core.common.generate', return_value={'text': '#### 2',
            'prompt_tokens': 8, 'generated_tokens': 3, 'latency_seconds': .5, 'tokens_per_second': 6.}))
        stack.enter_context(patch('builtins.print'))
        stack.enter_context(patch('gsm8k_full_benchmark.full_dataset', side_effect=AssertionError('no TEST access')))
        stack.enter_context(patch.object(experiment, 'train_adapter', side_effect=AssertionError('no training')))

    def save(self, name, value):
        (self.root / name).write_text(json.dumps(value) + '\n', encoding='utf-8')

    def save_config(self):
        digest = experiment.spec_hash(self.spec)
        self.save('config.json', {**self.spec, 'config_hash': digest, 'experiment_id': self.root.name})
        self.provenance['config_hash'] = digest

    def test_fresh_output_preserves_partial_attempt_and_cached_return(self):
        partial = b'{"unfinished":'
        (self.root / 'dev_eval.jsonl').write_bytes(partial)
        output = self.root / 'dev_runs' / 'fresh-attempt'
        args = SimpleNamespace(experiment_dir=str(self.root), output_dir=str(output))
        first = experiment_dev.dev(args)
        self.assertEqual(first['total'], 2)
        self.assertEqual((self.root / 'dev_eval.jsonl').read_bytes(), partial)
        self.assertTrue((output / 'eval.jsonl').exists())
        self.assertTrue((output / 'summary.json').exists())
        experiment_dev.dev(args)
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(self.generate.call_count, 2)

    def test_output_cannot_target_weights_full_test_or_another_experiment(self):
        for output in (self.root, self.root / 'adapter' / 'unsafe',
                       self.root / 'full_verification' / 'unsafe', self.root.parent / 'outside'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                experiment_dev.dev(SimpleNamespace(experiment_dir=str(self.root), output_dir=str(output)))
        self.loader.assert_not_called()

    def invoke(self):
        return experiment_dev.dev(SimpleNamespace(experiment_dir=str(self.root)))

    def test_new_evaluation_reuses_original_train_dev_and_residual_aware_loader(self):
        result = self.invoke()
        self.loader.assert_called_once_with(self.spec['model_name_or_path'], adapter_path=str(self.root / 'adapter'))
        self.runtime.assert_called_once_with(self.spec['threads'], 3407)
        self.assertEqual(self.generate.call_count, 2)
        self.assertEqual(result['config']['sample_ids'], self.samples['manifest']['dev_sample_ids'])
        self.assertEqual(result['config']['split'], 'train')
        self.assertEqual(result['config']['max_new_tokens'], 256)
        self.assertEqual(result['context']['provenance'], self.provenance)
        self.assertTrue(result['integrity']['passed'])
        self.assertTrue(self.model.config.use_cache)
        self.assertEqual(json.loads((self.root / 'status.json').read_text())['status'], 'failed')
        self.assertTrue((self.root / 'dev_skipped.json').exists())
        self.sync.assert_called_once()

    def test_complete_result_idempotent_without_model_or_runtime_and_no_rewrite(self):
        self.invoke()
        paths = [self.root / name for name in ('dev_eval.jsonl', 'dev_summary.json')]
        before = [p.read_bytes() for p in paths]
        self.loader.reset_mock()
        self.runtime.reset_mock()
        self.generate.reset_mock()
        result = self.invoke()
        self.assertTrue(result['already_completed'])
        self.assertTrue(result['zero_generation'])
        self.loader.assert_not_called()
        self.runtime.assert_not_called()
        self.generate.assert_not_called()
        self.assertEqual(before, [p.read_bytes() for p in paths])

    def test_legacy_run_result_without_extra_identity_is_accepted(self):
        self.invoke()
        path = self.root / 'dev_summary.json'
        summary = json.loads(path.read_text())
        summary['context'].pop('experiment_identity')
        self.save('dev_summary.json', summary)
        self.loader.reset_mock()
        result = self.invoke()
        self.assertTrue(result['zero_generation'])
        self.loader.assert_not_called()

    def test_partial_outputs_refused_byte_for_byte_before_model_load(self):
        raw = self.root / 'dev_eval.jsonl'
        raw.write_bytes(b'partial evidence')
        with self.assertRaisesRegex(ValueError, 'incomplete existing'):
            self.invoke()
        self.assertEqual(raw.read_bytes(), b'partial evidence')
        self.loader.assert_not_called()

    def test_summary_only_refused_without_model_load(self):
        self.save('dev_summary.json', {'incomplete': True})
        with self.assertRaisesRegex(ValueError, 'incomplete existing'):
            self.invoke()
        self.loader.assert_not_called()

    def test_complete_cache_drift_refused_without_rewrite_or_model(self):
        original = self.invoke()
        raw = self.root / 'dev_eval.jsonl'
        before = raw.read_bytes()
        for field in ('provenance', 'dev_ids', 'data_hash', 'experiment_identity'):
            with self.subTest(field=field):
                summary = json.loads(json.dumps(original))
                summary['context'][field] = {'changed': True} if field in ('provenance', 'experiment_identity') else []
                self.save('dev_summary.json', summary)
                self.loader.reset_mock()
                with self.assertRaises((ValueError, KeyError, TypeError)):
                    self.invoke()
                self.loader.assert_not_called()
                self.assertEqual(raw.read_bytes(), before)

    def test_bad_integrity_receipt_and_partial_tail_are_rejected(self):
        result = self.invoke()
        result['integrity']['passed'] = False
        self.save('dev_summary.json', result)
        self.loader.reset_mock()
        with self.assertRaisesRegex(ValueError, 'integrity receipt'):
            self.invoke()
        self.loader.assert_not_called()
        raw = self.root / 'dev_eval.jsonl'
        raw.write_bytes(raw.read_bytes() + b'{')
        with self.assertRaisesRegex(ValueError, 'incomplete trailing'):
            self.invoke()
        self.assertTrue(raw.read_bytes().endswith(b'{'))

    def test_protocol_and_seed_fail_closed_before_loading(self):
        for change in ('seed', 'thinking', 'beams', 'greedy'):
            with self.subTest(change=change):
                original = json.loads(json.dumps(self.provenance))
                if change == 'seed': self.provenance['seed'] = 2
                elif change == 'thinking': self.provenance['decoding']['enable_thinking'] = True
                elif change == 'beams': self.provenance['decoding']['model_generation_config']['num_beams'] = 2
                else: self.provenance['decoding']['explicit_generation_kwargs']['do_sample'] = True
                self.save('provenance.json', self.provenance)
                with self.assertRaises(ValueError): self.invoke()
                self.loader.assert_not_called()
                self.provenance = original
        self.save('provenance.json', self.provenance)
        self.spec['max_new_tokens'] = 128
        self.save_config()
        self.save('provenance.json', self.provenance)
        with self.assertRaisesRegex(ValueError, 'max_new_tokens=256'): self.invoke()
        self.loader.assert_not_called()

    def test_physical_checkpoint_and_frozen_sampling_fail_closed(self):
        weights = self.root / 'adapter/adapter_model.safetensors'
        original = weights.read_bytes()
        weights.write_bytes(b'changed checkpoint')
        with self.assertRaisesRegex(ValueError, 'adapter weights'): self.invoke()
        weights.write_bytes(original)
        self.dataset[0]['question'] = 'dataset changed'
        with self.assertRaisesRegex(ValueError, 'sampling_identity mismatch'): self.invoke()
        self.loader.assert_not_called()

    def test_stored_sampling_identity_drift_is_refused(self):
        manifest = dict(self.samples['manifest'], dev_sample_ids=[999])
        self.save('sampling.json', manifest)
        with self.assertRaisesRegex(ValueError, 'sampling_identity mismatch'): self.invoke()
        self.loader.assert_not_called()

    def test_loaded_generation_protocol_and_tokenizer_checked_before_generation(self):
        self.model.generation_config.to_dict.return_value = {'num_beams': 2}
        with self.assertRaisesRegex(ValueError, 'greedy single-sequence'): self.invoke()
        self.generate.assert_not_called()
        self.model.generation_config.to_dict.return_value = {}
        self.tokenizer.pad_token_id = 7
        with self.assertRaisesRegex(ValueError, 'pad identity'): self.invoke()
        self.generate.assert_not_called()

    def test_writer_lock_blocks_second_invocation(self):
        with experiment_dev._writer_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, 'writer is already active'): self.invoke()
        self.loader.assert_not_called()

if __name__ == '__main__':
    unittest.main()
