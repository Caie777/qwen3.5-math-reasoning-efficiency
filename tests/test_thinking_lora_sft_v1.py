"""No real model load; adapter/CE math and pipeline gates on tiny cases."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts import thinking_lora_sft_v1_eval as evaluation
from scripts import thinking_lora_sft_v1_model as m
from scripts import thinking_lora_sft_v1_perf as perf


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=torch.nn.Module()
        self.mlp.gate_proj=torch.nn.Linear(12, 16, bias=False)
        self.mlp.up_proj=torch.nn.Linear(12, 16, bias=False)
        self.mlp.down_proj=torch.nn.Linear(16, 12, bias=False)
        self.layer_type='full_attention';self.gradient_checkpointing=False

    def forward(self, x):
        return x+self.mlp.down_proj(torch.nn.functional.silu(self.mlp.gate_proj(x))*self.mlp.up_proj(x))


class TinyBody(torch.nn.Module):
    def __init__(self):
        super().__init__();self.layers=torch.nn.ModuleList(TinyLayer() for _ in range(24));self.emb=torch.nn.Embedding(48,12)
        self.config=SimpleNamespace(attention_dropout=0)

    def forward(self, input_ids, **kwargs):
        x=self.emb(input_ids)
        for f in self.layers:x=f(x)
        return SimpleNamespace(last_hidden_state=x)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.model=TinyBody();self.head=torch.nn.Linear(12,48,bias=False)

    def forward(self, input_ids, **kwargs):return SimpleNamespace(logits=self.head(self.model(input_ids).last_hidden_state))
    def get_input_embeddings(self):return self.model.emb
    def get_output_embeddings(self):return self.head

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
        self.hook=self.model.emb.register_forward_hook(lambda _m,_i,y:y.requires_grad_(True))
        for x in self.model.layers:x.gradient_checkpointing=True

    def disable_input_require_grads(self):self.hook.remove()


class Tests(unittest.TestCase):
    def test_model_equivalence_and_checkpoint_roundtrip(self):
        torch.manual_seed(3407)
        engine=SimpleNamespace(torch=torch,model=TinyModel(),psutil=SimpleNamespace(swap_memory=lambda:SimpleNamespace(used=0)))
        row=dict(prompt=[1,2,3],reply=[4,5,6,7,8])
        with patch.object(m.v3,'Engine',return_value=engine):
            e=m.Trainer({**m.BASELINE,'tile':2,'prefix_cache':True},zero_probe=row['prompt'])
        assert 'L19.down_proj.A' not in e.params
        assert all(not name.startswith('L15.') for name in e.params)
        r=m.probe(e,row,dense_check=True,burn=1)
        assert r['optimizer_completed'] and r['dense_ce_checked'] and r['prefix_cache_hits'] and e.prefix_verified
        assert all(p.grad is None for p in engine.model.parameters() if not p.requires_grad)
        with tempfile.TemporaryDirectory() as path:
            f=Path(path)/'slot.pt';saved=e.adapter(); m.save(torch,f,{'adapter':saved,'step':1})
            state=torch.load(f,weights_only=True);m.restore(torch,e.params,state['adapter']);assert state['step']==1

    def test_perf_gate_rejects_changed_gradient(self):
        a={'loss':2.,'grad':[1.,.2],'grad_norms':[1.02]}
        perf.compare(a,a)
        with self.assertRaisesRegex(ValueError,'gradient'):
            perf.compare(a,{**a,'grad':[1.,.5]})

    def test_compact_scores_and_pair_report(self):
        with tempfile.TemporaryDirectory() as path:
            out=Path(path); rows=[dict(sample_id='test01',question='q',gt='4')]
            cfg={'seed':3407,'eval':{'cap':4096,'batch':4}}
            fake=SimpleNamespace(generate=lambda *_:([
                dict(sample=rows[0],result=dict(raw_generated_ids=[4,5,6],normal_termination=True,valid_close=True,
                     observed_close_boundary=True,stop_reason='eos'),metrics=dict(primary=True,natural_eos=True,explicit_prediction='4',
                     explicit_correct=True,autonomous_close_position=1),error=None,prompt_ids_sha256='hash')],dict(generation_seconds=1,effective_tokens=3)))
            b={'dev':rows,'cross':[dict(sample_id='c01')]}
            for arm in ('clc','sft'):
                for split,p,_,identity in evaluation.batch_iter(out,b,cfg,arm):
                    if split=='dev':
                        vals,w=evaluation.dev_batch(fake,rows,arm,cfg)
                    else:vals=[dict(sample_id='c01',prompt_hash='x',ids=[2],tokens=1,correct=True,correct_eos=True,cap=False)];w=dict(generation_seconds=1,effective_tokens=1)
                    body=dict(rows=vals,performance=w);m.io.publish(p,dict(identity=identity,result=body,digest=m.io.digest(body)))
            evaluation.report(out,b,cfg)
            assert m.io.read_json(out/'evaluation.json')['dev']['paired']['strict_correct']['both']==1
