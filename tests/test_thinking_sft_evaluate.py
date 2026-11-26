"""Mock-only tests. No model, tokenizer weights, torch, or downloads are used."""
from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/evaluate_thinking_sft.py'
spec = importlib.util.spec_from_file_location('thinking_sft_eval', SCRIPT)
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)
sys.dont_write_bytecode = True
parser, extractor = evaluate.legacy_parser()


class FakeTokenizer:
    eos_token_id, pad_token_id, unk_token_id = 99, 98, 97
    all_special_ids = [99, 98]
    tokens = {11: '<think>', 12: '</think>', 21: 'estimate 7\n#### 42', 22: '\n#### 42',
              23: '\n#### 1', 24: ' ', 25: 'no answer', 99: '<eos>', 98: '<pad>'}

    def encode(self, text, add_special_tokens=False):
        return [self.convert_tokens_to_ids(text)]

    def convert_tokens_to_ids(self, text):
        return {value: token for token, value in self.tokens.items()}[text]

    def decode(self, ids, **kwargs):
        return ''.join(self.tokens.get(i, 'a') for i in ids)


def score(ids, mode='on', override=None):
    return evaluate.score(FakeTokenizer(), ids, mode, '42', 99, override, parser, extractor)


class DependencyTests(unittest.TestCase):
    def test_public_helpers_do_not_require_historical_checkout(self):
        with patch.object(evaluate, 'OLD', Path('/nonexistent-archive')), \
             patch.object(evaluate, 'PARSER', evaluate._PUBLIC_PARSER), \
             patch.object(evaluate, 'EXTRACTOR', evaluate._PUBLIC_EXTRACTOR), \
             patch.object(evaluate, 'COMMON', evaluate._PUBLIC_COMMON):
            selected_parser, selected_extractor = evaluate.legacy_parser()
            self.assertEqual(Path(selected_parser.__file__), evaluate._PUBLIC_PARSER)
            self.assertEqual(Path(selected_extractor.__file__), evaluate._PUBLIC_EXTRACTOR)
            self.assertEqual(Path(evaluate.runtime_common().__file__), evaluate._PUBLIC_COMMON)

    def test_explicit_legacy_parser_uses_selected_extractor_without_leaking_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'legacy.py'
            extractor_file = (Path(temp) / 'extractor.py')
            source.write_text('import eval_gsm8k\nloaded = eval_gsm8k\n', encoding='utf-8')
            extractor_file.write_text('token = 37\n', encoding='utf-8')
            before = sys.modules.get('eval_gsm8k')
            with patch.object(evaluate, 'PARSER', source), patch.object(evaluate, 'EXTRACTOR', extractor_file):
                selected_parser, selected_extractor = evaluate.legacy_parser()
            self.assertIs(selected_parser.loaded, selected_extractor)
            self.assertEqual(selected_extractor.token, 37)
            self.assertIs(sys.modules.get('eval_gsm8k'), before)

    def test_hub_cache_precedence_and_relative_env_paths(self):
        with patch.dict('os.environ', {'HF_HUB_CACHE': 'custom-cache', 'HF_HOME': 'ignored'}, clear=True):
            self.assertEqual(evaluate.hub_cache(), (Path.cwd() / 'custom-cache').resolve())
        with patch.dict('os.environ', {'HF_HOME': 'custom-home'}, clear=True):
            self.assertEqual(evaluate.hub_cache(), (Path.cwd() / 'custom-home/hub').resolve())


class ScoringTests(unittest.TestCase):
    def test_real_token_parser_never_promotes_internal_answer(self):
        row = score([21, 99])
        self.assertEqual(row['thinking_internal_marker_pred'], '42')
        self.assertTrue(row['thinking_internal_marker_matches_gt'])
        self.assertTrue(row['eos_terminated'])
        self.assertFalse(row['valid_close'])
        self.assertFalse(row['final_answer_produced'])
        self.assertFalse(row['strict'])
        self.assertIsNone(row['correct'])

    def test_close_final_eos_correct_different_axes(self):
        row = score([21, 12, 23, 99])
        self.assertTrue(row['valid_close'])
        self.assertTrue(row['strict'])
        self.assertFalse(row['correct'])
        self.assertEqual(row['pred'], '1')
        self.assertEqual(row['raw_generated_ids'], [21, 12, 23, 99])
        self.assertEqual(row['raw_generated_text'], 'estimate 7\n#### 42</think>\n#### 1<eos>')
        self.assertTrue(score([21, 12, 22, 99])['correct'])
        self.assertFalse(score([21, 12, 24, 99])['strict'])
        row = score([21, 12, 22])
        self.assertTrue(row['final_parseable'])
        self.assertEqual(row['pred'], '42')
        self.assertFalse(row['strict'])
        self.assertTrue(row['correct'])
        self.assertFalse(row['strict_correct'])
        self.assertTrue(score([21, 12, 22, 99])['strict_correct'])

    def test_duplicate_close_and_text_after_eos_fail_closed(self):
        for ids in ([21, 12, 12, 22, 99], [21, 12, 22, 99, 23]):
            with self.subTest(ids=ids):
                row = score(ids)
                self.assertTrue(row['parse_error'])
                self.assertFalse(row['strict'])
                self.assertIsNone(row['pred'])
                self.assertIsNone(row['correct'])

    def test_off_has_no_generated_thinking_path(self):
        row = score([22, 99], 'off')
        self.assertTrue(row['strict'])
        self.assertTrue(row['correct'])
        self.assertIsNone(row['valid_close'])
        self.assertEqual(row['thinking_tokens'], 0)
        self.assertIsNone(row['thinking_internal_marker_pred'])
        for ids in ([11, 21, 12, 22, 99], [99, 22], [98, 22, 99]):
            row = score(ids, 'off')
            self.assertTrue(row['parse_error'])
            self.assertIsNone(row['pred'])
        self.assertFalse(score([22], 'off')['strict'])

    def test_exact_token_repetition_and_budget(self):
        row = score([50] * 1024)
        self.assertEqual(row['stop_reason'], 'max_new_tokens')
        self.assertTrue(row['limit_hit'])
        self.assertIsNotNone(row['repetition']['consecutive_block_witness'])
        self.assertIsNone(row['correct'])
        self.assertTrue(score([22] * 255 + [99], 'off')['strict'])
        limited = score([21, 12, 22, 99], override='resource_stop')
        self.assertEqual(limited['stop_reason'], 'resource_stop')
        self.assertFalse(limited['strict'])
        self.assertTrue(limited['correct'])
        self.assertFalse(limited['strict_correct'])


def dev_payload():
    return {f'dev_{mode}': [{'sample_id': f'{mode}-{i}', 'question': f'What is question {mode} {i}?',
                              'answer': 'Example rationale\n#### 42' if i % 2 else '42.0'} for i in range(n)]
            for mode, n in [('on', 16), ('off', 8)]}


def fake_result(req, policy):
    mode, model, i = req['mode'], req['model'], req['index']
    if mode == 'off':
        ids = [22, 99]
    elif policy == 'pass':
        ids = [21, 12, 22, 99] if model == 'adapter' or i == 0 else [21, 99]
    elif policy == 'extra_wrong_completions':
        ids = [21, 12, 22, 99] if i == 0 else ([21, 12, 23, 99] if model == 'adapter' else [21, 99])
    elif policy == 'drops_correct':
        # Base gets two right after valid close at its cap, without EOS;
        # adapter gets only one right but terminates normally.
        ids = ([21, 12, 22, 99] if i == 0 else [21, 99]) if model == 'adapter' else (
            [21] * (evaluate.CAP['on'] - 2) + [12, 22] if i < 2 else [21, 99])
    else:
        ids = [21, 99]
    result = score(ids, mode)
    result.update({k: req['entry']['question'] for k in ('input_ids_sha256', 'rendered_chat_sha256', 'prompt_sha256')})
    return result


class JournalTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.out = self.root / 'evaluation_v1'
        self.dev = evaluate.load_dev(dev_payload(), extractor)
        self.calls = []

    def run_case(self, policy='pass', *, resume=False, identity=None, custom=None):
        def worker(req):
            self.calls.append((req['mode'], req['model'], req['index']))
            return custom(req) if custom else fake_result(req, policy)
        with redirect_stdout(io.StringIO()):
            return evaluate.run_trial(self.out, identity or {'id': 'test'}, self.dev, self.root / 'adapter',
                                      resume=resume, worker=worker)

    def test_fail_gate_still_runs_off_never_extends(self):
        summary = self.run_case('tie')
        self.assertFalse(summary['gate']['expand_on'])
        self.assertEqual(summary['on']['Base']['n'], 8)
        self.assertEqual(summary['off']['adapter']['n'], 8)
        self.assertEqual(len(self.calls), 32)
        self.assertEqual(self.calls[16], ('off', 'Base', 0))

    def test_extra_wrong_completions_do_not_extend(self):
        gate = self.run_case('extra_wrong_completions')['gate']
        self.assertGreater(gate['strict_delta'], 0)
        self.assertEqual(gate['strict_correct_delta'], 0)
        self.assertEqual(gate['correct_delta'], 0)
        self.assertFalse(gate['expand_on'])
        self.assertIn(('off', 'adapter', 7), self.calls)
        self.assertNotIn(('on', 'Base', 8), self.calls)

    def test_improved_strict_correct_with_final_correctness_drop_does_not_extend(self):
        gate = self.run_case('drops_correct')['gate']
        self.assertGreater(gate['strict_delta'], 0)
        self.assertGreater(gate['strict_correct_delta'], 0)
        self.assertLess(gate['correct_delta'], 0)
        self.assertFalse(gate['expand_on'])
        self.assertIn(('off', 'adapter', 7), self.calls)
        self.assertNotIn(('on', 'Base', 8), self.calls)

    def test_pass_serial_extension_and_idempotent_resume(self):
        summary = self.run_case()
        self.assertTrue(summary['gate']['expand_on'])
        self.assertEqual(len(self.calls), 48)
        self.assertEqual(summary['on']['Base']['n'], 16)
        self.assertEqual(self.calls[:4], [('on', 'Base', 0), ('on', 'adapter', 0), ('on', 'Base', 1), ('on', 'adapter', 1)])
        self.assertEqual(self.calls[32], ('on', 'Base', 8))
        self.calls.clear()
        self.assertEqual(self.run_case(resume=True), summary)
        self.assertEqual(self.calls, [])
        with self.assertRaises(FileExistsError):
            self.run_case()
        with self.assertRaisesRegex(ValueError, 'artifact differs'):
            self.run_case(resume=True, identity={'id': 'different checkpoint'})

    def test_resume_rejects_tampered_row(self):
        self.run_case('tie')
        path = self.out / 'records/on/Base/00.json'
        row = evaluate.read_json(path)
        row['result']['strict'] = True
        path.write_text(evaluate.dump(row))
        with self.assertRaisesRegex(ValueError, 'identity/digest mismatch'):
            self.run_case(resume=True)

    def test_partial_failure_resumes_after_only_published_records(self):
        def fail(req):
            if req['model'] == 'adapter':
                raise RuntimeError('simulated process failure')
            return fake_result(req, 'tie')
        with self.assertRaisesRegex(RuntimeError, 'simulated'):
            self.run_case(custom=fail)
        self.calls.clear()
        self.run_case('tie', resume=True)
        self.assertEqual(self.calls[0], ('on', 'adapter', 0))
        self.assertEqual(len(self.calls), 31)

    def test_resource_stop_keeps_evidence_and_fails_closed(self):
        def stopped(req):
            return {**fake_result(req, 'tie'), 'stop_reason': 'resource_stop'}
        with self.assertRaisesRegex(RuntimeError, 'abnormal stop recorded'):
            self.run_case(custom=stopped)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue((self.out / 'records/on/Base/00.json').is_file())
        self.assertFalse((self.out / 'gate.json').exists())

    def test_mismatched_prompt_fails_closed(self):
        def mismatch(req):
            row = fake_result(req, 'tie')
            row['input_ids_sha256'] = req['model']
            return row
        with self.assertRaisesRegex(RuntimeError, 'Unpaired input_ids_sha256'):
            self.run_case(custom=mismatch)
        self.assertEqual(len(self.calls), 2)

    def test_freeze_asset_changes_and_duplicate_examples(self):
        fixture = self.root / 'fixture.bin'
        fixture.write_bytes(b'a')
        hashes, check = evaluate.inventory({'fixture': fixture})
        self.assertEqual(len(hashes['fixture']['fixture.bin']), 64)
        check()
        fixture.write_bytes(b'B')
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            check()
        data = dev_payload()
        data['dev_off'][0]['question'] = data['dev_on'][0]['question'].upper() + ' '
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            evaluate.load_dev(data, extractor)

    def test_child_command_is_local_and_single_process(self):
        with patch.object(evaluate.subprocess, 'run') as child:
            child.return_value.stdout = '{"test": true}'
            self.assertEqual(evaluate.subprocess_worker({'mock': 1}), {'test': True})
        args, kwargs = child.call_args
        self.assertEqual(args[0][-1], '--worker')
        self.assertEqual(kwargs['env']['HF_HUB_OFFLINE'], '1')
        self.assertEqual(kwargs['env']['TRANSFORMERS_OFFLINE'], '1')
        self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '4')
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(kwargs['timeout'], 900)


if __name__ == '__main__':
    unittest.main()
