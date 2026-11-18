"""Tiny/mocked runner integration; never loads Qwen or runs real training/dev."""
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

class Tokenizer:
    eos_token_id = pad_token_id = 2
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['enable_thinking'] is False
        return 'fixed full-sequence template'
    def __call__(self, text, **kwargs):
        return {'input_ids': [1, 3, 4, 5, 6, 7, 8, 2]}

def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    return LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=32)).eval()

def samples():
    rows = [{'sample_id': i, 'question': f'q{i}', 'answer': 'solution #### 2'} for i in range(4)]
    manifest = {'dataset_fingerprint': 'unit', 'dataset_content_sha256': '1'*64,
        'permutation_sha256': '2'*64, 'train_content_sha256': '3'*64,
        'dev_content_sha256': '4'*64, 'calibration_content_sha256': '5'*64, 'dev_pool_size': 2,
        'calibration_identity': {'sample_ids': [], 'content_sha256': '5'*64},
        'dev_pool_sample_ids': [2, 3], 'train_sample_ids': [0, 1], 'dev_sample_ids': [2]}
    return {'train_rows': rows[:2], 'dev_rows': rows[2:3], 'calibration_rows': [], 'manifest': manifest}

class RunnerTests(unittest.TestCase):
    def setUp(self):
        namespace = ROOT / 'outputs/peft_experiments/_patch_v3'
        namespace.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=namespace)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def args(self, *extra):
        return experiment.parser().parse_args(['run', '--method', 'vanilla', '--rank', '2',
            '--alpha', '5', '--target-modules', 'q_proj', '--train-samples', '2', '--dev-samples', '1',
            '--calibration-samples', '0', '--dev-pool-size', '2', '--steps', '1',
            '--max-seq-len', '8', '--max-new-tokens', '4', '--smoke',
            '--output-root', str(self.root), *extra])

    def test_config_json_and_cli_overrides_resolve_without_model_execution(self):
        p = self.root / 'spec.json'
        p.write_text(json.dumps({'method': 'hybrid', 'rank': 4, 'guided_rank': 2,
            'target_modules': ['q_proj'], 'train_samples': 40, 'dev_samples': 2, 'steps': 2}))
        args = experiment.parser().parse_args(['plan', '--config', str(p), '--alpha', '7', '--seed', '51'])
        resolved = experiment._spec_from_args(args)
        self.assertEqual((resolved['rank'], resolved['guided_rank'], resolved['random_rank']), (4, 2, 2))
        self.assertEqual(resolved['alpha'], 7)
        self.assertEqual(resolved['seed'], 51)
        self.assertEqual(resolved['placement'], 'custom')

    def test_training_seed_changes_neither_sampling_nor_calibration_identity(self):
        class Rows(list):
            _fingerprint = 'unit-train'
            split = 'train'
        rows = Rows([{'sample_id': i, 'question': str(i), 'answer': '#### 2'} for i in range(24)])
        common = {'train_samples': 8, 'dev_samples': 2, 'calibration_samples': 2, 'dev_pool_size': 4}
        a = experiment.resolve_spec({**common, 'seed': 11})
        b = experiment.resolve_spec({**common, 'seed': 29})
        c = experiment.resolve_spec({**common, 'seed': 11, 'sampling_seed': 3408})
        with patch.object(experiment, 'load_train_dataset', return_value=rows):
            selected = [experiment._sample(spec) for spec in (a, b, c)]
        for key in ('train_sample_ids', 'dev_sample_ids', 'calibration_ids'):
            self.assertEqual(selected[0]['manifest'][key], selected[1]['manifest'][key])
            self.assertNotEqual(selected[0]['manifest'][key], selected[2]['manifest'][key])
        self.assertEqual(experiment._calibration_identity(a, selected[0]),
                         experiment._calibration_identity(b, selected[1]))
        self.assertEqual(experiment._calibration_identity(a, selected[0])['sampling_seed'], 3407)
        self.assertNotEqual(experiment.spec_hash(a), experiment.spec_hash(b))
        cli = experiment._spec_from_args(self.args('--sampling-seed', '72', '--lora-dropout', '.2',
                                                  '--no-gradient-checkpointing'))
        self.assertEqual(cli['sampling_seed'], 72)
        self.assertEqual(cli['lora_dropout'], .2)
        self.assertFalse(cli['gradient_checkpointing'])
        self.assertEqual(experiment.spec_hash(experiment._spec_from_args(self.args())),
                         experiment.spec_hash(experiment._spec_from_args(self.args('--retry-failed'))))

    def _failed_run(self, parent=None):
        bound = experiment._spec_from_args(self.args())
        root = experiment._claim_run_directory(bound, parent or self.root)
        write_json(root / 'config.json', {**bound, 'config_hash': experiment.spec_hash(bound),
                                         'experiment_id': root.name})
        write_json(root / 'status.json', {'status': 'failed', 'error': 'synthetic OOM'})
        (root / 'train_curve.jsonl').write_text('preserve this failed prefix\n')
        return bound, root

    def test_retry_archives_failed_attempt_and_restarts_same_config_without_deletion(self):
        bound, root = self._failed_run()
        before = (root / 'train_curve.jsonl').read_bytes()
        with self.assertRaises(FileExistsError):
            experiment._claim_run_directory(bound, self.root)
        fresh = experiment._claim_run_directory(bound, self.root, retry_failed=True)
        self.assertEqual(fresh, root)
        archive = self.root / (root.name + '.failed-attempt-0001')
        self.assertEqual((archive / 'train_curve.jsonl').read_bytes(), before)
        self.assertFalse((fresh / 'train_curve.jsonl').exists())
        owner = json.loads((fresh / '.attempt_owner.json').read_text())
        self.assertEqual(owner['archived_failed_attempt'], str(archive))
        with self.assertRaisesRegex(ValueError, 'process is alive'):
            experiment._claim_run_directory(bound, self.root, retry_failed=True)

    def test_retry_rejects_success_signals_and_config_drift(self):
        from safetensors.torch import save_file
        for kind in ('completed', 'adapter', 'dev_summary', 'config_drift'):
            parent = self.root / kind
            bound, root = self._failed_run(parent)
            if kind == 'completed': write_json(root / 'status.json', {'status': 'completed'})
            elif kind == 'adapter':
                (root / 'adapter').mkdir()
                write_json(root / 'adapter/adapter_config.json', {'r': 2})
                save_file({'lora_A.weight': torch.ones(2, 3)}, str(root / 'adapter/adapter_model.safetensors'))
            elif kind == 'dev_summary': write_json(root / 'dev_summary.json', {'correct': 0, 'total': 1})
            else:
                config = json.loads((root / 'config.json').read_text())
                config['seed'] += 1
                write_json(root / 'config.json', config)
            before = (root / 'train_curve.jsonl').read_bytes()
            with self.assertRaises(ValueError):
                experiment._claim_run_directory(bound, parent, retry_failed=True)
            self.assertEqual((root / 'train_curve.jsonl').read_bytes(), before)
            self.assertFalse((parent / (root.name + '.failed-attempt-0001')).exists())

    def test_retry_allows_partial_adapter_and_stale_incomplete_owner(self):
        bound, root = self._failed_run()
        (root / 'adapter').mkdir()
        write_json(root / 'adapter/adapter_config.json', {'r': 2})
        (root / 'adapter/adapter_model.safetensors').write_bytes(b'partial serialization')
        write_json(root / 'status.json', {'status': 'running'})
        owner = json.loads((root / '.attempt_owner.json').read_text())
        owner['process_start_time'] -= 10  # Stale process identity, not the live owner.
        write_json(root / '.attempt_owner.json', owner)
        experiment._claim_run_directory(bound, self.root, retry_failed=True)
        archive = self.root / (root.name + '.failed-attempt-0001')
        self.assertEqual((archive / 'adapter/adapter_model.safetensors').read_bytes(), b'partial serialization')

    def test_smoke_guard_and_no_implicit_guided_calibration(self):
        with self.assertRaises(ValueError):
            experiment._spec_from_args(self.args('--steps', '25'))
        spec = experiment.resolve_spec({'method': 'hybrid', 'rank': 4, 'guided_rank': 2})
        with self.assertRaisesRegex(ValueError, 'NEVER starts calibration'):
            experiment._artifact(spec, samples(), {'base_identity': {'name': 'unit'}}, ['q_proj'])
        args = experiment.parser().parse_args(['prepare-guided', '--smoke', '--steps', '1', '--dev-samples', '1'])
        with self.assertRaisesRegex(ValueError, 'Smoke never performs calibration'):
            experiment.guided_artifact(args)

    def test_resume_and_verification_phase_rejected_before_model_loading(self):
        with patch.object(experiment, 'load_model', side_effect=AssertionError('must not load')):
            for args in (self.args('--resume'), self.args('--phase', 'verification')):
                with self.assertRaises(ValueError):
                    experiment.run(args)

    def test_local_model_traversal_refused_before_loading(self):
        with self.assertRaisesRegex(ValueError, 'inside this project'):
            experiment._guard_model_source('../outside-model')
        experiment._guard_model_source('Qwen/Qwen3.5-0.8B')

    def test_verification_fails_closed_before_model_or_test_loading(self):
        from types import SimpleNamespace
        base = {'name_or_path': 'Qwen/Qwen3.5-0.8B', 'unit': True}
        frozen = {'model_identity': base, 'threads': 4, 'seed': 3407}
        for variant in ('base_drift', 'config_drift', 'unexpected_residual'):
            root = self.root / variant
            (root / 'adapter').mkdir(parents=True)
            write_json(root / 'integrity.json', {'passed': True})
            write_json(root / 'config.json', {'model_name_or_path': 'Qwen/Qwen3.5-0.8B'})
            (root / 'adapter/adapter_model.safetensors').write_bytes(b'unit')
            write_json(root / 'adapter/adapter_config.json', {'unit': True})
            provenance = {'base_identity': base, 'residual_sha256': None,
                'adapter_sha256': experiment.file_record(root / 'adapter/adapter_model.safetensors')['sha256'],
                'adapter_config_sha256': experiment.file_record(root / 'adapter/adapter_config.json')['sha256']}
            if variant == 'base_drift': provenance['base_identity'] = {'different': True}
            if variant == 'config_drift': (root / 'adapter/adapter_config.json').write_text('{}')
            if variant == 'unexpected_residual': (root / 'adapter/tara_residual.json').write_text('{}')
            write_json(root / 'provenance.json', provenance)
            with patch('efficient_llm.training.evaluation_runner.verification_protocol', return_value={'manifest': frozen}), \
                 patch('gsm8k_full_benchmark.cached_base_identity', return_value=(base, None)), \
                 patch.object(experiment, 'load_model', side_effect=AssertionError('No model load')), \
                 patch('gsm8k_full_benchmark.full_dataset', side_effect=AssertionError('No test access')):
                with self.assertRaises((ValueError, FileExistsError)):
                    experiment.verify(SimpleNamespace(experiment_dir=str(root), manifest='unit'))

    def test_verify_resume_delegates_stable_experiment_identity_without_running_test(self):
        root = self.root / 'verification_resume_fixture'
        (root / 'adapter').mkdir(parents=True)
        (root / 'full_verification').mkdir()
        (root / 'full_verification/verification_state.lock').touch()  # Existing directory is not a conflict.
        bound = experiment._spec_from_args(self.args())
        config_hash = experiment.spec_hash(bound)
        write_json(root / 'config.json', {**bound, 'config_hash': config_hash, 'experiment_id': root.name})
        (root / 'adapter/adapter_model.safetensors').write_bytes(b'unit-only placeholder')
        write_json(root / 'adapter/adapter_config.json', {'r': 2})
        base = {'name_or_path': bound['model_name_or_path'], 'unit': True}
        provenance = {'config_hash': config_hash, 'base_identity': base, 'tokenizer_identity': {'unit': True},
            'adapter_sha256': experiment.file_record(root / 'adapter/adapter_model.safetensors')['sha256'],
            'adapter_config_sha256': experiment.file_record(root / 'adapter/adapter_config.json')['sha256'],
            'residual_sha256': None, 'residual_metadata_sha256': None}
        write_json(root / 'provenance.json', provenance)
        class Dataset(list): _fingerprint = 'unit-test-fixture'
        dataset = Dataset([{'sample_id': 0, 'question': 'q', 'answer': '#### 2'}])
        frozen = {'model_identity': base, 'threads': 4, 'seed': 3407, 'max_new_tokens': 256}
        args = experiment.parser().parse_args(['verify', '--experiment-dir', str(root), '--resume'])
        with patch('efficient_llm.training.evaluation_runner.verification_protocol', return_value={'manifest': frozen}), \
             patch('gsm8k_full_benchmark.cached_base_identity', return_value=(base, None)), \
             patch.object(experiment, 'configure_runtime'), \
             patch.object(experiment, 'load_model', return_value=(object(), Tokenizer())) as model, \
             patch('gsm8k_full_benchmark.full_dataset', return_value=dataset), \
             patch('efficient_llm.training.evaluation_runner.completed_verification_result', return_value=None), \
             patch('efficient_llm.training.evaluation_runner.evaluate_samples', return_value={'mock': True}) as evaluate:
            experiment.verify(args)
        self.assertTrue(evaluate.call_args.kwargs['resume'])
        identity = evaluate.call_args.kwargs['context']['experiment_identity']
        self.assertEqual(identity['config_hash'], config_hash)
        self.assertEqual(identity['experiment_dir'], str(root))
        self.assertEqual(identity['adapter_sha256'], provenance['adapter_sha256'])
        model.assert_called_once()

    def test_completed_verify_exits_without_loading_model_or_dataset(self):
        base = {'name_or_path': 'Qwen/Qwen3.5-0.8B'}
        done = {'status': 'completed', 'already_completed': True, 'total': 3,
                'rows_generated_this_invocation': 0}
        args = experiment.parser().parse_args(['verify', '--experiment-dir', str(self.root)])
        with patch('efficient_llm.training.evaluation_runner.verification_protocol', return_value={'manifest': {'model_identity': base}}), \
             patch.object(experiment, '_evaluation_checkpoint', return_value=({}, {}, {'unit': True}, self.root)), \
             patch('efficient_llm.training.evaluation_runner.completed_verification_result', return_value=done), \
             patch.object(experiment, 'load_model', side_effect=AssertionError('No model load')) as model, \
             patch('gsm8k_full_benchmark.full_dataset', side_effect=AssertionError('No dataset load')) as dataset:
            self.assertEqual(experiment.verify(args), done)
        model.assert_not_called()
        dataset.assert_not_called()

    def test_screen_cli_existing_eval_needs_no_checkpoint_or_model(self):
        class Rows(list):
            _fingerprint = 'toy-test'
            def add_column(self, name, values):
                return Rows([{**row, name: value} for row, value in zip(self, values)])
        dataset = Rows([{'question': f'q{i}', 'answer': '#### 2'} for i in range(4)])
        selected = [{'sample_id': i, 'question': f'q{i}', 'answer': '#### 2'} for i in (3, 1)]
        manifest = {'expected_rows': 2, 'sampling_seed': 7, 'ordered_sample_ids': [3, 1],
                    'content_sha256': 'b'*64}
        summary = {'correct': 1, 'total': 2, 'accuracy': .5, 'generation_seconds': 0}
        args = experiment.parser().parse_args(['screen', '--experiment-dir', str(self.root / 'g0_reference'),
            '--samples', '2', '--sampling-seed', '7', '--existing-eval', str(self.root / 'source.jsonl')])
        with patch('efficient_llm.core.common.load_tokenizer', return_value=Tokenizer()), \
             patch('datasets.load_dataset', return_value=dataset), \
             patch('efficient_llm.training.screening.prepare_screen_manifest', return_value=(manifest, selected)), \
             patch('efficient_llm.training.screening.save_screen_manifest'), \
             patch('efficient_llm.training.screening.record_existing_eval', return_value=summary) as extract, \
             patch.object(experiment, '_evaluation_checkpoint', side_effect=AssertionError('No checkpoint needed')), \
             patch.object(experiment, 'load_model', side_effect=AssertionError('No model load')) as model:
            self.assertEqual(experiment.screen(args), summary)
        model.assert_not_called()
        self.assertEqual(extract.call_args.args[1]['ordered_sample_ids'], [3, 1])
        self.assertEqual(extract.call_args.args[2], selected)

    def test_screen_cli_uses_shared_subset_and_256_without_full_protocol(self):
        from types import SimpleNamespace
        class Rows(list):
            _fingerprint = 'toy-test'
            def add_column(self, name, values): return self
        dataset = Rows([{'sample_id': i, 'question': f'q{i}', 'answer': '#### 2'} for i in range(4)])
        selected = [dataset[3], dataset[1]]
        manifest = {'expected_rows': 2, 'sampling_seed': 7, 'ordered_sample_ids': [3, 1],
                    'content_sha256': 'b'*64}
        config = {'model_name_or_path': 'Qwen/Qwen3.5-0.8B', 'threads': 4, 'seed': 5}
        model = SimpleNamespace(generation_config=SimpleNamespace(num_beams=1, num_return_sequences=1))
        args = experiment.parser().parse_args(['screen', '--experiment-dir', str(self.root / 'g1'),
            '--manifest', str(self.root / 'g2_shared_manifest.json')])
        with patch.object(experiment, '_evaluation_checkpoint', return_value=(config, {}, {'checkpoint': 'g1'}, self.root)), \
             patch.object(experiment, 'configure_runtime'), patch.object(experiment, 'load_model', return_value=(model, Tokenizer())), \
             patch('efficient_llm.core.common.load_tokenizer', return_value=Tokenizer()), patch('datasets.load_dataset', return_value=dataset), \
             patch('efficient_llm.training.screening.prepare_screen_manifest', return_value=(manifest, selected)), \
             patch('efficient_llm.training.screening.save_screen_manifest'), \
             patch('efficient_llm.training.evaluation_runner.evaluate_samples', return_value={'correct': 1, 'total': 2}) as evaluate, \
             patch('efficient_llm.training.evaluation_runner.verification_protocol', side_effect=AssertionError('Not full verify')):
            experiment.screen(args)
        self.assertEqual(evaluate.call_args.kwargs['max_new_tokens'], 256)
        self.assertEqual(evaluate.call_args.kwargs['split'], 'test')
        self.assertEqual(evaluate.call_args.kwargs['context']['sample_ids'], [3, 1])
        self.assertEqual(evaluate.call_args.kwargs['context']['phase'], 'screen')

    def test_one_config_runner_preserves_budget_and_never_auto_full_verifies(self):
        calls = {'train': 0, 'dev': 0}
        def fake_train(model, tokenizer, rows, spec, root):
            calls['train'] += 1
            self.assertEqual(spec['guided_rank'], 0)
            self.assertEqual(len(rows), 2)
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 32)
            (root / 'adapter').mkdir()
            (root / 'adapter/adapter_model.safetensors').write_bytes(b'synthetic unit artifact, not a model')
            write_json(root / 'adapter/adapter_config.json', {'unit_fixture': True})
            metrics = {'completed_steps': 1, 'start_loss': 1., 'final_loss': 1., 'min_loss': 1.,
                       'train_loss': 1., 'train_seconds': .01, 'peak_rss_bytes': 1,
                       'trainable_parameters': 32}
            write_json(root / 'train_metrics.json', metrics)
            return metrics
        def fake_dev(model, tokenizer, rows, raw, summary_path, **kwargs):
            calls['dev'] += 1
            self.assertEqual(kwargs['split'], 'train')
            self.assertEqual(kwargs['context']['dev_ids'], [2])
            self.assertFalse(set(kwargs['context']['dev_ids']) & set(kwargs['context']['train_ids']))
            result = {'correct': 0, 'total': 1, 'integrity': {'passed': True}}
            write_json(summary_path, result)
            raw.write_text('synthetic unit row\n')
            return result
        identity = {'base_identity': {'name': 'unit'}, 'tokenizer_identity': {'class': 'unit'}}
        with patch.object(experiment, 'configure_runtime', side_effect=lambda threads, seed: torch.manual_seed(seed)), \
             patch.object(experiment, 'load_model', side_effect=lambda *a, **k: (tiny_model(), Tokenizer())), \
             patch.object(experiment, 'runtime_identity', return_value=identity), \
             patch.object(experiment, '_sample', side_effect=lambda spec: samples()), \
             patch.object(experiment, 'train_adapter', side_effect=fake_train), \
             patch('efficient_llm.training.evaluation_runner.evaluate_samples', side_effect=fake_dev), \
             patch.object(experiment, 'verify', side_effect=AssertionError('No auto test')):
            root = experiment.run(self.args())
            before = (root / 'config.json').read_bytes()
            branch = experiment.run(self.args())
            self.assertNotEqual(branch, root)
            self.assertEqual(before, (root / 'config.json').read_bytes())
        self.assertEqual(calls, {'train': 2, 'dev': 2})
        config = json.loads((root / 'config.json').read_text())
        self.assertEqual(config['peft_scaling'], 2.5)
        self.assertTrue(json.loads((root / 'integrity.json').read_text())['passed'])
        self.assertEqual(json.loads((root / 'status.json').read_text())['status'], 'completed')

if __name__ == '__main__': unittest.main()
