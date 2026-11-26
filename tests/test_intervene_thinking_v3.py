import tempfile
import unittest
from pathlib import Path

from scripts.intervene_thinking_v1 import CLOSE, EOS
from scripts.intervene_thinking_v3 import ProtocolError, run_pairs, validate_pair
from scripts.evaluate_thinking_sft import read_json


class V3ResumeTests(unittest.TestCase):
    def test_interrupt_between_arms_and_resume_without_duplicate_call(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            samples = [{'sample_id': str(i)} for i in range(2)]
            calls = []
            def execute(arm, sample, p, a):
                key = (sample['sample_id'], arm)
                calls.append(key)
                if calls == [('0', 'A'), ('0', 'B')]:
                    raise KeyboardInterrupt()
                ids = [1] * 1024 if arm == 'A' else [1] * 768 + [CLOSE, EOS]
                return dict(error=None, result={'raw_generated_ids': ids}, metrics={'primary': False}, seconds=1,
                            reused_full_A=False, actual_new_decodes=1024 if arm == 'A' else 1)
            def context(sample):
                return [], {'prompt_ids_sha256': sample['sample_id']}
            with self.assertRaises(KeyboardInterrupt):
                run_pairs(root, samples, 'run', context, execute)
            run_pairs(root, samples, 'run', context, execute)
            self.assertEqual(calls.count(('0', 'A')), 1)
            self.assertTrue(read_json(root / 'smoke.json')['passed'])
            path = root / 'records/000-A.json'
            path.write_text(path.read_text().replace('"seconds":1', '"seconds":2'))
            with self.assertRaises(ProtocolError):
                run_pairs(root, samples, 'run', context, execute)

    def test_natural_close_reuses_full_trajectory(self):
        record = dict(index=0, sample={}, prompt_ids_sha256='p', run_id='r', error=None,
                      result={'raw_generated_ids': [1, CLOSE, 2, EOS]}, actual_new_decodes=4, reused_full_A=False)
        other = {**record, 'actual_new_decodes': 0, 'reused_full_A': True}
        validate_pair(record, other)
        with self.assertRaises(ProtocolError):
            validate_pair(record, {**other, 'result': {'raw_generated_ids': [1, CLOSE, 3, EOS]}})

    def test_failed_smoke_does_not_start_third_pair(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            def execute(arm, sample, p, a):
                calls.append((arm, sample['sample_id']))
                return dict(error={'kind': 'test'}, seconds=0, result=None, metrics=None)
            with self.assertRaises(ProtocolError):
                run_pairs(Path(d), [{'sample_id': str(i)} for i in range(3)], 'r',
                          lambda s: ([], {'prompt_ids_sha256': 'p'}), execute)
            self.assertEqual(calls, [('A', '0'), ('B', '0')])
            self.assertTrue((Path(d) / 'records/000-pair.json').exists())
