"""Exercise online commits and the reused objective without a model load."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t

from scripts import thinking_grpo_v1_online as o
from scripts import thinking_grpo_v1_formal_eval as ev


class FormalTests(unittest.TestCase):
    def test_commit_then_crash_before_receipt_and_keep_milestones(self):
        with tempfile.TemporaryDirectory() as d,patch.object(o,'INTERVAL',1):
            folder=Path(d); run='trial'; prev=None
            for i in range(3):
                w=dict(lora=t.tensor([i],dtype=t.float32));h=o.c.tensor_hash(w.items(),t)
                g=dict(index=i-1,run_id=run,policy=i-1,policy_next=i,updated=True,adapter_hash=prev,adapter_next_hash=h) if i else None
                s=dict(run_id=run,cursor=i,policy_version=i,receipt=g,adapter=w,adapter_hash=h,optimizer={'step':i},torch_rng=t.get_rng_state())
                p=o.journal_path(folder,i)
                o.m.save(t,p,s)  # Simulated exit immediately after durable commit.
                source,recovery=o.load_state(t,folder,run)
                self.assertEqual(recovery['cursor'],i)
                self.assertEqual(recovery['optimizer']['step'],i)
                o.export_commit(folder,source,recovery);o.export_commit(folder,source,recovery);o.verify_history(folder,recovery)
                self.assertTrue(o.archive_path(folder,i).is_file());prev=h
            self.assertTrue(t.equal(t.load(o.archive_path(folder,0),weights_only=True)['adapter']['lora'],t.tensor([0.])))
            self.assertEqual({p.name for p in (folder/'groups').iterdir()},{'000.json','001.json'})

    def test_partial_rollout_must_use_committed_policy(self):
        model=SimpleNamespace(e=SimpleNamespace(tok=SimpleNamespace(eos_token_id=9)))
        def generate(_e,_r,seed):return dict(seed=seed,reply=[1,9],old_logps=[-1.,-2.],tokens=2,eos=True,cap=False,reward=1,
                   explicit_prediction='3',autonomous_close=True,wrong_eos=False,seconds=1.)
        with tempfile.TemporaryDirectory() as d,patch.object(o.c,'generate',side_effect=generate) as new:
            root=Path(d);cfg={'seed':1}; row=dict(sample_id='i',prompt=[2]); o.rollout_group(root,cfg,row,0,3,'a',model)
            self.assertEqual(new.call_count,4);o.rollout_group(root,cfg,row,0,3,'a',model);self.assertEqual(new.call_count,4)
            with self.assertRaisesRegex(ValueError,'wrong-policy'):o.rollout_group(root,cfg,row,0,4,'b',model)
            self.assertEqual(new.call_count,4)

    def test_tiled_gradient_matches_dense_same_policy_ratio(self):
        t.manual_seed(22); h=t.randn(7,5,requires_grad=True); w=t.nn.Linear(5,13,bias=False).requires_grad_(False)
        e=SimpleNamespace(t=t,head=w,profile={'tile':2},hidden=lambda _r,_t:h)
        reply=[1,3,5,7,2,6,4];q=-t.nn.functional.cross_entropy(w(h)/o.c.TEMP,t.tensor(reply),reduction='none');old=q.detach();ref=old-.05
        z,_,_=o.c.objective(q,old,ref,-.6);(z.mean()/4).backward();g=h.grad.detach().clone();h.grad=None
        metrics=o.seq_gradient(e,{'reply':reply},-.6,old.tolist(),ref.tolist());self.assertAlmostEqual(metrics['ratio_mean'],1.,places=6)
        self.assertEqual(metrics['clip_fraction'],0.);self.assertEqual(metrics['effective_clip_fraction'],0.)
        t.testing.assert_close(h.grad,g,rtol=1e-5,atol=1e-7)

    def test_strata_bootstrap_constant(self):
        self.assertEqual(ev.ci_mean([0,0],1),[0.,0.]);self.assertEqual(ev.ci_mean([1,1],1),[1.,1.])
