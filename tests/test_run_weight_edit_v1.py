"""Model-free tests of durable orchestration and paired integrity."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_weight_edit_v1 as r


class PairTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.cfg = {'revision': 'test'}
        self.sample = dict(sample_id='7',question='q',answer='#### 1',gt='1')
        m = patch.object(r, 'data', return_value=[self.sample])
        m.start()
        self.addCleanup(m.stop)

    def record(self, arm, prompt='same'):
        row = dict(run_id=r.old.digest(self.cfg), cap=1024, index=0, arm=arm, sample=self.sample,
                   prompt_ids_sha256=prompt)
        row['arm_sha256'] = r.old.digest(row)
        p = r.path(self.root,1024,0,arm)
        r.old.publish(p,row)
        return row

    def test_progress_commit_idempotently(self):
        self.record('base')
        self.assertEqual(r.seal_pairs(self.root,self.cfg,1024),0)
        self.record('astra'); self.record('clc')
        self.assertEqual(r.seal_pairs(self.root,self.cfg,1024),1)
        self.assertEqual(r.seal_pairs(self.root,self.cfg,1024),1)
        with self.assertRaises(FileExistsError): self.record('base')

    def test_mixed_prompt_rejected(self):
        self.record('base'); self.record('astra'); self.record('clc','different')
        with self.assertRaisesRegex(ValueError,'Prompt identity'):r.seal_pairs(self.root,self.cfg,1024)
        self.assertFalse(r.path(self.root,1024,0,'pair').exists())

    def test_arm_mutation_and_missing_arm_rejected(self):
        row=self.record('base'); self.record('astra'); self.record('clc')
        self.assertEqual(r.seal_pairs(self.root,self.cfg,1024),1)
        row['prompt_ids_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'Durable identity'):r.verify(row,self.cfg,1024,0,'base',self.sample)
        r.path(self.root,1024,0,'clc').unlink()
        with self.assertRaisesRegex(ValueError,'inconsistent'):r.seal_pairs(self.root,self.cfg,1024)


if __name__=='__main__': unittest.main()
