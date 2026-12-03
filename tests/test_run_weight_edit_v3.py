import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_weight_edit_v3 as v


class BatchV3Tests(unittest.TestCase):
    def test_per_row_eos_even_when_same_as_pad(self):
        self.assertEqual(v.suffix([9,1,2,9,9,9],[9,1],4,9,9),([2,9],None))
        self.assertEqual(v.suffix([5,1,2,3,4,5],[5,1],4,9,9),([2,3,4,5],None))
        self.assertEqual(v.suffix([8,2,4],[8,2],4,9,9,True),([4],'wall_timeout'))
        with self.assertRaises(ValueError):v.suffix([1,2,9,3],[1],3,9,9)
        with self.assertRaises(ValueError):v.suffix([2,3,4],[1],3,9,9)
        with self.assertRaises(ValueError):v.suffix([1,3,4],[1],3,9,9)

    def test_committed_batch_is_not_replayed(self):
        loads=[]; calls=[]
        class Fake:
            edit=None
            def __init__(self, arm, threads):loads.append((arm,threads))
            def generate(self,samples,*args):
                calls.append([s['sample_id'] for s in samples]);return [dict(sample=s) for s in samples],{'n':len(samples),'effective_tokens_per_second':1.0}
        cfg={'test':1}; cohort=[{'sample_id':str(i)} for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp,patch.object(v,'Engine',Fake):
            root=Path(tmp); args=(root,cfg,'on','on','base',2,4,4096)
            v.batches(*args,0,2,cohort);v.batches(*args,0,4,cohort);v.batches(*args,0,4,cohort)
            rows,_=v.read_batches(root,'on','base')
            self.assertEqual([x['index'] for x in rows],list(range(4)))
            self.assertEqual(calls,[['0','1'],['2','3']])
            self.assertEqual(len(loads),2)
            for row in rows:
                self.assertEqual(row['arm_sha256'],v.io.digest({k:z for k,z in row.items() if k!='arm_sha256'}))
            with self.assertRaises(ValueError):v.batches(*args,0,2,list(reversed(cohort)))

    def test_aggregate_excludes_post_eos_padding_and_weights_time(self):
        common=dict(prompt_padding_slots=2,minimum_available_bytes=100,swap_growth_bytes=0,threads=4,
                    sampled_peak_rss_bytes=150,cpu_core_equivalents=3)
        chunks=[dict(common,n=2,effective_tokens=15,decode_slots=20,post_eos_padding_slots=5,generation_seconds=1,end_to_end_seconds=2),
                dict(common,n=1,effective_tokens=5,decode_slots=5,post_eos_padding_slots=0,generation_seconds=1,end_to_end_seconds=3)]
        r=v.performance(chunks);self.assertEqual(r['effective_tokens_per_second'],10)
        self.assertEqual(r['questions_per_hour'],2160); self.assertEqual(r['single_question_delivery_seconds']['median'],2)
        self.assertEqual(r['post_eos_padding_slots'],5)


if __name__=='__main__':unittest.main()
