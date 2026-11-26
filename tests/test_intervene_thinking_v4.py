import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from scripts.intervene_thinking_v4 import CUTS, hard_prefix, score_record, run_pairs
from scripts.intervene_thinking_v1 import CLOSE, EOS


class V4Tests(unittest.TestCase):
    def test_cuts_and_natural_boundary(self):
        for cut in CUTS.values():
            self.assertEqual(hard_prefix([1]*1024, cut), [1]*cut+[CLOSE])
            self.assertIsNone(hard_prefix([1]*(cut-1)+[CLOSE, 9, EOS], cut))
            self.assertEqual(hard_prefix([1]*cut+[CLOSE, EOS], cut), [1]*cut+[CLOSE])
            self.assertIsNone(hard_prefix([1, EOS], cut))
            self.assertEqual(1024-len(hard_prefix([1]*1024, cut)), 1023-cut)

    def test_forced_close_never_autonomous(self):
        for cut in CUTS.values():
            parsed = dict(raw_generated_ids=[1]*cut+[CLOSE, EOS], final_text='#### 22', stop_reason='eos',
                          eos_terminated=True, strict=True, strict_correct=True, normal_termination=True)
            scored = score_record(parsed, '22', SimpleNamespace(normalize_number=str), [1]*cut+[CLOSE])
            self.assertTrue(scored['primary'])
            self.assertIsNone(scored['autonomous_close_position'])
            self.assertEqual(scored['close_positions'], [cut+1])
            self.assertNotIn('strict', parsed)

    def test_resume_after_b_before_c(self):
        samples=[{'sample_id': str(i)} for i in range(2)]
        calls=[]
        def execute(arm, sample, p, a, smoke):
            step=(sample['sample_id'], arm); calls.append(step)
            if len(calls)==3: raise KeyboardInterrupt
            cut=CUTS.get(arm)
            ids=[1]*cut+[CLOSE,EOS] if cut else [1]*1024
            return dict(error=None, seconds=1, result={'raw_generated_ids':ids}, reused_full_A=False,
                        actual_new_decodes=1 if cut else len(ids), kv_check={'ok':True},
                        metrics={'primary':False,'forced_close':bool(cut),'autonomous_close_position':None})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def context(s): return [], {'prompt_ids_sha256':s['sample_id']}
            with self.assertRaises(KeyboardInterrupt): run_pairs(root,samples,'run',context,execute)
            run_pairs(root,samples,'run',context,execute)
            self.assertEqual(calls.count(('0','A')),1)
            self.assertEqual(calls.count(('0','B')),1)
            self.assertTrue((root/'smoke.json').is_file())
