import json
import tempfile
import unittest
from pathlib import Path

from scripts import activation_analysis_v1 as v


def row(ids, close=False, correct=None, eos=False, invalid=False):
    pos=ids.index(v.CLOSE) if close else len(ids)
    return dict(error=None,result=dict(raw_generated_ids=ids,thinking_ids=ids[:pos],parse_error=invalid,valid_close=close),
                metrics=dict(close_positions=[pos+1] if close else [],forced_close=False,natural_eos=eos,
                             explicit_prediction=None if correct is None else ('5' if correct else '6'),
                             explicit_correct=bool(correct),primary=bool(correct and eos)))


class ActivationTests(unittest.TestCase):
    def test_first_nonoverlap_by_recurrence_then_first(self):
        self.assertEqual(v.first_repeat([7]*10,4),(0,4))
        self.assertEqual(v.first_repeat([1,2,3,4,5,2,3,4,1,2,3],3),(1,5))
        self.assertIsNone(v.first_repeat([1,1,1,1,1],3))

    def test_windows_preserve_provenance_and_match_preclose(self):
        base=row(list(range(64))*2); edit=row(list(range(70))+[v.CLOSE,17,v.EOS],True,False,True)
        jobs,why=v.windows(base,edit)
        self.assertEqual(why,{'C_base':'invalid_or_no_close'})
        self.assertEqual(jobs,[dict(source='base',windows=[['F',0,64],['R',64,128]]),
                              dict(source='clc',windows=[['C',6,70],['C-',6,70]])])
        native=row(list(range(64))+[v.CLOSE,19],True,True,False)
        jobs,_=v.windows(native,edit)
        self.assertEqual(jobs,[dict(source='base',windows=[['C',0,64]])])

    def test_atomic_npz_and_rank_one(self):
        try:import numpy as np
        except ImportError:self.skipTest('NumPy not available')
        W=np.ones((4,65)); u=np.array([1.,0.,0.,0.]); cols=np.arange(64)
        changed=v.update_columns(W,u,cols)-W[:,cols]
        self.assertEqual(np.linalg.matrix_rank(changed),1)
        self.assertTrue((changed[0]==-6).all())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.npz';v.atomic_npz(p,v=changed)
            with self.assertRaises(FileExistsError):v.atomic_npz(p,v=np.zeros((4,64)))
            with np.load(p,allow_pickle=False) as z:np.testing.assert_equal(z['v'],changed)

    def test_validate_receipt_integrity(self):
        cfg={'example':1}; samples=[{'sample_id':i} for i in range(4)]
        expected=dict(run_id=v.store.digest(cfg),arm='self',indices=list(range(4)),sample_digest=v.store.digest(samples))
        data={'test':5}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json'; v.store.publish(p,dict(identity=expected,data=data,digest=v.store.digest(data)))
            self.assertEqual(v.expected_batch(p,cfg,'self',0,samples),data)
            with self.assertRaises(ValueError):v.expected_batch(p,cfg,'correct',0,samples)


if __name__=='__main__':unittest.main()
