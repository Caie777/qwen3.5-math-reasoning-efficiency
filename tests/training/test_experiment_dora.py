"""Native PEFT DoRA on tiny synthetic CPU models only; no optimizer or Qwen."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.runner as runner  # noqa: E402
import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.core.common import ROOT  # noqa: E402
from efficient_llm.training.config import canonical_json, resolve_spec, spec_hash  # noqa: E402
from efficient_llm.training.placement import resolve_placement  # noqa: E402
from efficient_llm.training.runtime import inventory_model  # noqa: E402

TARGETS = ['model.layers.0.self_attn.q_proj', 'model.layers.0.self_attn.v_proj']

def tiny_model():
    return LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64)).eval()

def fixture(method='dora'):
    base = tiny_model()
    placement = resolve_placement(inventory_model(base), 'custom', TARGETS)
    spec = resolve_spec({'method': method, 'rank': 16, 'alpha': 32,
                         'placement': 'custom', 'target_modules': TARGETS,
                         'lora_dropout': 0}, resolved_targets=placement['target_modules'])
    options = {'use_dora': True} if method == 'dora' else {}
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
        bias='none', target_modules=placement['target_modules'], task_type=TaskType.CAUSAL_LM,
        **options))
    return model, spec, placement

class DoraConfigTests(unittest.TestCase):
    def test_dora_rank16_defaults_and_idempotent_serialization(self):
        spec = resolve_spec({'method': 'dora', 'rank': 16})
        self.assertEqual((spec['guided_rank'], spec['random_rank'], spec['alpha']), (0, 16, 16.))
        self.assertEqual(resolve_spec(json.loads(canonical_json(spec))), spec)
        self.assertNotIn('use_dora', spec)  # Method is the identity; no new default-false field.
        args = experiment.parser().parse_args(['run', '--method', 'dora', '--rank', '16'])
        self.assertEqual(experiment._spec_from_args(args)['guided_rank'], 0)

    def test_dora_rejects_guidance_artifacts_parent_and_epoch_snapshots(self):
        bad = [{'guided_rank': 1}, {'guided_rank': 8}, {'guided_artifact': 'unused'},
               {'artifact_identity': {'weights_sha256': 'a' * 64}},
               {'parent_experiment': 'unused'}, {'parent_identity': {'unit': True}},
               {'save_each_epoch': True, 'steps': None, 'epochs': 1}]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                resolve_spec({'method': 'dora', 'rank': 16, **fields})
        for binding in ({'artifact_identity': {'unit': True}}, {'parent_identity': {'unit': True}}):
            with self.assertRaises(ValueError):
                resolve_spec({'method': 'dora'}, **binding)
        with patch('efficient_llm.training.continuation.inspect_parent', side_effect=AssertionError('no parent read')):
            args = experiment.parser().parse_args(['run', '--method', 'dora', '--parent-experiment', 'unused'])
            with self.assertRaisesRegex(ValueError, 'DoRA'):
                experiment._spec_from_args(args)
        for argv in (['prepare-guided', '--method', 'dora'],
                     ['import-guided', '--method', 'dora', '--init-checkpoint', 'unused']):
            with self.assertRaisesRegex(ValueError, 'DoRA'):
                experiment._spec_from_args(experiment.parser().parse_args(argv))

    def test_all_legacy_method_json_and_hashes_are_unchanged(self):
        # Captured before adding DoRA: historical schema-1 serialization, byte for byte.
        vanilla_json = ('{"alpha":8.0,"artifact_identity":null,"batch_size":1,'
            '"calibration_max_seq_len":384,"calibration_samples":32,"dev_pool_size":1024,'
            '"dev_samples":64,"gradient_accumulation_steps":4,"gradient_checkpointing":true,'
            '"guided_artifact":null,"guided_rank":0,"learning_rate":0.0002,"lora_dropout":0.05,'
            '"max_new_tokens":256,"max_seq_len":384,"method":"vanilla",'
            '"model_name_or_path":"Qwen/Qwen3.5-0.8B","peft_scaling":1.0,"phase":"screening",'
            '"placement":"historical","random_rank":8,"rank":8,"sampling_seed":3407,'
            '"schema_version":1,"seed":3407,"smoke":false,"steps":25,"target_modules":[],'
            '"threads":4,"train_samples":256}')
        cases = [({}, 'f69b6f41c12cc0490585b1057935fb59d87308efa1777a3210533093336306b0', {}),
            ({'method': 'tara', 'rank': 16},
             'bbf6e25f8c9b340c7582bdc19ab83462f6b23d69be790c4fcc2ee728d8ac558f',
             {'method': 'tara', 'rank': 16, 'alpha': 16., 'guided_rank': 16, 'random_rank': 0}),
            ({'method': 'hybrid', 'rank': 16, 'guided_rank': 8},
             '3e9098eeb5f43bd9c2372af98f92dc1a41c8bfb7d1c9962ffaf0c1875db07e80',
             {'method': 'hybrid', 'rank': 16, 'alpha': 16., 'guided_rank': 8, 'random_rank': 8})]
        self.assertEqual(canonical_json(resolve_spec({})), vanilla_json)
        for source, frozen_hash, changes in cases:
            with self.subTest(method=source.get('method', 'vanilla')):
                expected = {**json.loads(vanilla_json), **changes}
                self.assertEqual(canonical_json(resolve_spec(source)), canonical_json(expected))
                self.assertEqual(spec_hash(source), frozen_hash)
                self.assertEqual(spec_hash(json.loads(canonical_json(expected))), frozen_hash)

class DoraNativeTests(unittest.TestCase):
    def test_rank16_noop_report_budget_scaling_and_all_selected_magnitudes(self):
        model, spec, placement = fixture()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        report = experiment._dora_initialization_report(model, spec, placement)
        self.assertTrue(report['no_op'])
        self.assertEqual(report['method'], 'peft_dora_single_adapter')
        self.assertEqual(report['total_rank'], 16)
        self.assertEqual(report['lora_parameters'], 16 * (8 + 8 + 8 + 4))
        self.assertEqual(report['magnitude_parameters'], 8 + 4)
        self.assertEqual(report['expected_trainable_parameters'], 460)
        self.assertEqual(report['trainable_parameters_before'], report['trainable_parameters_after'])
        self.assertEqual(report['trainable_parameters_after'], 460)
        self.assertEqual(len(report['modules']), len(TARGETS))
        self.assertEqual({row['scaling'] for row in report['modules'].values()}, {2.})
        self.assertEqual(sorted(row['magnitude_shape'] for row in report['modules'].values()), [[4], [8]])
        json.dumps(report, allow_nan=False)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)

    def test_strict_trainable_allowlist_rejects_misleading_names_and_missing_magnitude(self):
        for kind in ('extra', 'base', 'frozen_magnitude', 'alias'):
            model, spec, placement = fixture()
            module = model.get_base_model().model.layers[0].self_attn.q_proj
            if kind == 'extra':
                model.register_parameter('pretend_lora_A', torch.nn.Parameter(torch.ones(1)))
            elif kind == 'base':
                module.base_layer.weight.requires_grad_(True)
            elif kind == 'frozen_magnitude':
                module.lora_magnitude_vector['default'].weight.requires_grad_(False)
            else:
                model.register_parameter('lora_B_alias', module.lora_B['default'].weight)
            with self.subTest(kind=kind), self.assertRaisesRegex(RuntimeError, 'trainable|frozen base'):
                experiment._dora_initialization_report(model, spec, placement)

    def test_exact_peft_targets_and_manifest_checks_also_apply_to_vanilla(self):
        for method in ('vanilla', 'dora'):
            model, spec, placement = fixture(method)
            actual = experiment._assert_adapter_targets(model, spec, placement)
            self.assertEqual(set(actual), set(TARGETS))
            narrower = {**placement, 'target_modules': TARGETS[:1]}
            bound = {**spec, 'resolved_target_modules': TARGETS[:1]}
            with self.subTest(method=method), self.assertRaisesRegex(RuntimeError, 'Actual PEFT adapter targets'):
                experiment._assert_adapter_targets(model, bound, narrower)
            with self.assertRaisesRegex(RuntimeError, 'manifest differs'):
                experiment._assert_adapter_targets(model, bound, placement)

    def test_report_rejects_tampered_budget_and_selected_shapes(self):
        model, spec, placement = fixture()
        with self.assertRaisesRegex(RuntimeError, 'per-rank budget'):
            experiment._dora_initialization_report(model, spec,
                {**placement, 'trainable_parameters_per_rank': placement['trainable_parameters_per_rank'] + 1})
        selected = copy.deepcopy(placement['selected_modules'])
        selected[0]['weight_shape'][0] += 1
        with self.assertRaisesRegex(RuntimeError, 'dimensions'):
            experiment._dora_initialization_report(model, spec, {**placement, 'selected_modules': selected})

    def test_native_save_reload_finite_forward_backward_without_optimizer(self):
        torch.manual_seed(9)
        base = tiny_model()
        clean_base = copy.deepcopy(base)
        placement = resolve_placement(inventory_model(base), 'custom', TARGETS)
        model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS,
            lora_dropout=0, use_dora=True, task_type=TaskType.CAUSAL_LM))
        tokens = torch.tensor([[1, 3, 4, 5, 2]])
        with torch.no_grad():
            baseline = clean_base(input_ids=tokens).logits
            pristine = model.eval()(input_ids=tokens).logits
        torch.testing.assert_close(pristine, baseline, atol=2e-6, rtol=2e-5)
        # Nontrivial native checkpoint: change only PEFT factors/magnitudes, no optimizer.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if '.lora_B.' in name:
                    parameter.normal_(0, .01)
                elif '.lora_magnitude_vector.' in name:
                    parameter.mul_(1.01)
        def forward_backward(adapter):
            adapter.train()
            result = adapter(input_ids=tokens, labels=tokens)
            self.assertTrue(torch.isfinite(result.logits).all())
            self.assertTrue(torch.isfinite(result.loss))
            result.loss.backward()
            trainable = [p for p in adapter.parameters() if p.requires_grad]
            self.assertTrue(trainable)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable))
            adapter.zero_grad(set_to_none=True)
            with torch.no_grad():
                return adapter.eval()(input_ids=tokens).logits
        expected = forward_backward(model)
        with tempfile.TemporaryDirectory() as temporary:
            model.save_pretrained(temporary)
            config = json.loads((Path(temporary) / 'adapter_config.json').read_text())
            self.assertTrue(config['use_dora'])
            self.assertEqual(config['r'], 16)
            self.assertFalse((Path(temporary) / 'tara_residual.safetensors').exists())
            reloaded = PeftModel.from_pretrained(clean_base, temporary, is_trainable=True)
            self.assertEqual(set(experiment._assert_adapter_targets(reloaded,
                {'resolved_target_modules': TARGETS}, placement)), set(TARGETS))
            actual = forward_backward(reloaded)
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

class DoraRunnerTests(unittest.TestCase):
    def test_runner_passes_native_use_dora_only_and_checks_32_token_step0(self):
        class Tokenizer:
            pad_token_id = eos_token_id = 2
        rows = [{'sample_id': 0, 'question': 'unit', 'answer': '#### 2'}]
        samples = {'train_rows': rows, 'dev_rows': [], 'calibration_rows': [], 'manifest': {
            'dataset_fingerprint': 'unit', 'dataset_content_sha256': '1' * 64,
            'permutation_sha256': '2' * 64, 'train_content_sha256': '3' * 64,
            'dev_content_sha256': '4' * 64, 'calibration_content_sha256': '5' * 64,
            'dev_pool_size': 2}}
        identity = {'base_identity': {'name': 'tiny-unit'}, 'tokenizer_identity': {'unit': True}}
        with tempfile.TemporaryDirectory(dir=ROOT / 'outputs/peft_experiments') as temporary:
            for method in ('vanilla', 'dora'):
                args = experiment.parser().parse_args(['run', '--method', method, '--rank', '16',
                    '--alpha', '32', '--target-modules', ','.join(TARGETS), '--train-samples', '1',
                    '--dev-samples', '1', '--calibration-samples', '0', '--dev-pool-size', '2',
                    '--steps', '1', '--max-seq-len', '64', '--no-dev-evaluation',
                    '--output-root', temporary])
                def save_only(model, tokenizer, selected, spec, root):
                    self.assertEqual(spec['method'], method)
                    model.save_pretrained(root / 'adapter')
                    return {'completed_steps': 0, 'training_budget': {'unit': True}}
                def batches(tokenizer, selected, limit):
                    self.assertEqual(limit, 32)
                    tokens = torch.tensor([[1, 3, 4, 5, 2]])
                    return [{'input_ids': tokens, 'labels': tokens}]
                with patch.object(experiment, 'configure_runtime'), \
                     patch.object(experiment, 'load_model', side_effect=lambda *a, **k: (tiny_model(), Tokenizer())), \
                     patch.object(experiment, 'runtime_identity', return_value=identity), \
                     patch.object(experiment, '_sample', return_value=samples), \
                     patch.object(experiment, 'safe_sync_experiment'), \
                     patch.object(experiment, 'train_adapter', side_effect=save_only), \
                     patch('efficient_llm.training.peft.prepare.make_batches', side_effect=batches) as probe, \
                     patch('peft.LoraConfig', wraps=LoraConfig) as config, \
                     patch('efficient_llm.training.initialization.initialize_guided_random_lora',
                           wraps=__import__('efficient_llm.training.initialization',
                                    fromlist=['initialize_guided_random_lora']).initialize_guided_random_lora) as guided, \
                     patch('torch.optim.AdamW', side_effect=AssertionError('no optimizer')), \
                     patch('efficient_llm.training.evaluation_runner.evaluate_samples', side_effect=AssertionError('no generation')):
                    root = experiment.run(args)
                kwargs = config.call_args.kwargs
                self.assertEqual(kwargs['r'], 16)
                self.assertEqual(kwargs['target_modules'], TARGETS)
                if method == 'dora':
                    self.assertIs(kwargs['use_dora'], True)
                    guided.assert_not_called()
                else:
                    self.assertNotIn('use_dora', kwargs)
                    guided.assert_called_once()
                probe.assert_called_once()
                report = json.loads((root / 'init/initialization.json').read_text())
                self.assertEqual(report['trainable_parameters'], 460 if method == 'dora' else 448)
                self.assertEqual(report['initialization_variant'],
                    'native PEFT DoRA (use_dora=True)' if method == 'dora' else 'Vanilla LoRA')
                self.assertLessEqual(report['full_model_function_preservation']['relative_error'], 2e-5)
                self.assertFalse(report['optimizer_created'])
                self.assertEqual(json.loads((root / 'status.json').read_text())['status'], 'completed')

if __name__ == '__main__':
    unittest.main()
