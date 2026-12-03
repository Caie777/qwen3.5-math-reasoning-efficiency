from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import lswe_v2 as v


class PlanTests(unittest.TestCase):
    def data(self,num=24,num_val=4,passed=True,seconds=300):
        cfg={'unit':1}; rid=v.io.digest(cfg)
        rows=lambda n:[dict(index=i,sample_id=str(i),chosen=1800+i,rejected=4180+i,prompt=84) for i in range(n)]
        def load(p):
            name=Path(p).name
            if name=='lengths.json':return dict(train=rows(num),val=rows(num_val))
            if name=='equivalence.json':return dict(run_id=rid,status='passed')
            return dict(run_id=rid,status='passed' if passed else 'failed',sample={'rejected':4235},step_seconds=seconds,reference_seconds=100)
        with patch.object(v.io,'read_json',side_effect=load):return v.make_plan(cfg)

    def test_freezes_only_complete_pairs(self):
        x=self.data();self.assertEqual(x['status'],'ready');self.assertEqual(len(x['train']),24);self.assertEqual(len(set(x['train'])),24)
        self.assertEqual(len(x['val']),4);self.assertEqual(x['max_total_tokens'],4235)
        self.assertEqual(x,self.data())

    def test_fallback_and_fail_closed(self):
        self.assertEqual(len(self.data(num=20)['train']),16)
        self.assertEqual(self.data(num=15)['status'],'blocked');self.assertEqual(self.data(num_val=3)['status'],'blocked')
        self.assertEqual(self.data(passed=False)['status'],'blocked');self.assertEqual(self.data(seconds=2200)['status'],'blocked')

    def test_preserves_v1_parameters(self):
        self.assertEqual(v.old.BETA,.1);self.assertEqual(v.old.LR,.02);self.assertEqual(v.RSS,int(7.5*2**30))

if __name__=='__main__':unittest.main()
