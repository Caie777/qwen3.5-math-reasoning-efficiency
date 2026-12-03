"""Mathematical and sampler tests, without loading the actual checkpoint."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch as t

from scripts import thinking_grpo_v1_core as c


class Tests(unittest.TestCase):
    def test_group_advantage_and_zero_variance(self):
        self.assertIsNone(c.advantages([0,0,0,0]));self.assertIsNone(c.advantages([1,1,1,1]))
        a=c.advantages([1,0,0,0]); self.assertAlmostEqual(sum(a),0.);self.assertAlmostEqual(sum(x*x for x in a)/4,1.)
        self.assertGreater(a[0],0.);self.assertLess(a[-1],0.)

    def test_ratio_clip_kl_mask_and_grad(self):
        q=t.tensor([math.log(1.5),math.log(.5),0.,float('nan')],requires_grad=True)
        old=t.tensor([0.,0.,0.,float('nan')]);ref=q.detach().clone();mask=t.tensor([True,True,True,False])
        a=t.tensor([1.,-1.,1.]); z,r,k=c.objective(q,old,ref,a,mask)
        t.testing.assert_close(z,t.tensor([-1.2,.8,-1.]))
        t.testing.assert_close(r,t.tensor([1.5,.5,1.]))
        t.testing.assert_close(k,t.zeros(3));z.sum().backward();t.testing.assert_close(q.grad,t.tensor([0.,0.,-1.,0.]))
        _,_,k=c.objective(t.zeros(1),t.zeros(1),t.tensor([.7]),0.)
        self.assertAlmostEqual(float(k),math.expm1(.7)-.7,places=6)

    def test_real_transformers_sampling_tape(self):
        from transformers import GPT2Config,GPT2LMHeadModel
        t.manual_seed(91)
        model=GPT2LMHeadModel(GPT2Config(n_positions=32,n_embd=24,n_head=3,n_layer=1,vocab_size=17,bos_token_id=1,eos_token_id=2,pad_token_id=0)).eval()
        e=SimpleNamespace(model=model,torch=t,pad=0,tok=SimpleNamespace(eos_token_id=2,bos_token_id=1),resource=lambda:None)
        row=dict(prompt=[1,5,6],gt='4')
        with patch.object(c,'CAP',6),patch.object(c,'grade',return_value={'reward':0}):
            r=c.generate(e,row,1142);r2=c.generate(e,row,1142)
        self.assertEqual(r['reply'],r2['reply']);self.assertEqual(r['old_logps'],r2['old_logps'])
        with t.no_grad():
            h=model(t.tensor([row['prompt']+r['reply'][:-1]])).logits[0,len(row['prompt'])-1:]/c.TEMP
            ref=h.log_softmax(-1)[t.arange(len(r['reply'])),t.tensor(r['reply'])]
        t.testing.assert_close(t.tensor(r['old_logps']),ref,rtol=0,atol=2e-6)

    def test_atomic_resume_equivalence(self):
        p=t.nn.Parameter(t.tensor([.4,.1]));ref=p.detach().clone();o=t.optim.AdamW([p],lr=c.LR,weight_decay=0.)
        def step(p,opt):
            opt.zero_grad(); q=p.log_softmax(-1); b=ref.log_softmax(-1); z,_,_=c.objective(q,b,b,t.tensor([1.,-1.]))
            z.mean().backward();opt.step()
        step(p,o)
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'temp.pt';c.m.save(t,f,dict(adapter=p.detach().clone(),opt=o.state_dict(),rng=t.get_rng_state()))
            r=t.load(f,map_location='cpu',weights_only=True);q=t.nn.Parameter(r['adapter']);o2=t.optim.AdamW([q],lr=c.LR,weight_decay=0.);o2.load_state_dict(r['opt']);t.set_rng_state(r['rng'])
            step(p,o);step(q,o2); t.testing.assert_close(p,q,rtol=0,atol=0)
            self.assertNotEqual(c.tensor_hash([('p',p)],t),c.tensor_hash([('p',ref)],t));t.testing.assert_close(ref,t.tensor([.4,.1]))
