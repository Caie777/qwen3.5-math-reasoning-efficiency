"""Exact assistant CE, non-reentrant suffix recompute and CLC-sel LoRA adapters."""
from functools import partial
import hashlib
import math
import os
from pathlib import Path
import resource
import tempfile
import time

from scripts import lswe_v2_lowmem as low
from scripts import run_weight_edit_v3 as v3

io=low.v.io
FIRST=16
RANK=8
LORA_ALPHA=16
LR=1e-4
SEED=3407
BASELINE=dict(delta=128,tile=8,threads=12,ckpt='layer',packed=True,prefix_cache=False)


def hash_file(f):
    with f.open('rb') as blob: return hashlib.file_digest(blob,'sha256').hexdigest()


def install(e):
    """No PEFT heuristic target discovery; explicit named frozen-base projections."""
    t=e.torch; m=e.model; m.requires_grad_(False); selected={}
    for i,layer in enumerate(m.model.layers):
        if i<FIRST: continue
        for key in ('gate_proj','up_proj','down_proj'):
            if key=='down_proj' and i in (15,19): continue
            linear=getattr(layer.mlp,key)
            if type(linear) is not t.nn.Linear: raise TypeError('Unexpected MLP ABI')
            name=f'L{i}.{key}'; base=linear.forward
            lora=t.nn.ModuleDict({'A':t.nn.Linear(linear.in_features,RANK,bias=False),
                                  'B':t.nn.Linear(RANK,linear.out_features,bias=False)})
            t.nn.init.kaiming_uniform_(lora['A'].weight,a=math.sqrt(5))
            t.nn.init.zeros_(lora['B'].weight)
            linear.add_module('thinking_lora',lora)
            def patched(x,base=base,lora=lora):return base(x)+(LORA_ALPHA/RANK)*lora['B'](lora['A'](x))
            linear.forward=patched
            for k, factor in lora.items():selected[f'{name}.{k}']=factor.weight
    got={id(p) for p in m.parameters() if p.requires_grad}
    if got!={id(p) for p in selected.values()} or len(selected)!=46:raise ValueError('Wrong trainable set')
    return selected


class Trainer:
    def __init__(self,profile, *, zero_probe=None):
        self.e=v3.Engine('clc',profile['threads']); self.t=self.e.torch
        t=self.t; m=self.e.model; self.body=m.model; self.head=m.get_output_embeddings()
        self.profile=profile; self.cached=None; self.cache_key=None; self.cache_hit=False; self.boundary=None
        self.cache_hits=0;self.prefix_verified=False
        if (len(self.body.layers)!=24 or any(isinstance(a,t.nn.Dropout) and a.p for a in m.modules())
                or getattr(self.body.config,'attention_dropout',0)):
            raise ValueError('Unexpected model ABI or stochastic backbone')
        if zero_probe is not None:
            ids=t.tensor([zero_probe[:64]])
            with t.no_grad():before=m(input_ids=ids,use_cache=False,logits_to_keep=4).logits
            self.params=install(self.e)
            with t.no_grad():after=m(input_ids=ids,use_cache=False,logits_to_keep=4).logits
            t.testing.assert_close(before,after,rtol=0,atol=0)
        else:self.params=install(self.e)
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        m.disable_input_require_grads()
        embed=m.get_input_embeddings(); original=embed.forward
        def frozen_embedding(*a,**k):
            with t.no_grad(): return original(*a,**k)
        embed.forward=frozen_embedding
        pack_count=0; saved=0
        # LoRA wrappers captured the original linear methods, so those linears are kept FP32.
        edited={id(self.body.layers[i].mlp.down_proj.weight) for i in (15,19)}
        shared={id(embed.weight),id(self.head.weight)}
        if profile['packed']:
            with t.no_grad():
                for lin in self.body.layers.modules():
                    if (type(lin) is not t.nn.Linear or lin.weight.requires_grad or hasattr(lin,'thinking_lora') or
                        id(lin.weight) in edited|shared or lin.weight.dtype!=t.float32 or lin.weight.numel()<256*1024):continue
                    packed=lin.weight.bfloat16()
                    if not t.equal(lin.weight,packed.float()):continue
                    lin.weight.data=packed;pack_count+=1;saved+=packed.numel()*2
                    lin.forward=partial(lambda mod,x:t.nn.functional.linear(x,mod.weight.float(),mod.bias),lin)
        self.packed=dict(linears=pack_count,saved_bytes=saved)
        low.GROUP_TOKENS=profile['delta']
        for i,layer in enumerate(self.body.layers):
            delta=getattr(layer,'linear_attn',None)
            if delta is not None:
                kernel=delta.chunk_gated_delta_rule
                if kernel.__name__!='torch_chunk_gated_delta_rule':raise ValueError('Unexpected DeltaNet kernel')
                delta.chunk_gated_delta_rule=partial(low.grouped_rule,kernel)
            if i<FIRST:
                layer.gradient_checkpointing=False; forward=layer.forward
                def frozen(h,*a,fn=forward,j=i,**k):
                    if h.requires_grad or h.grad_fn is not None:raise ValueError('Frozen prefix received a graph')
                    with t.no_grad():
                        if self.cache_hit:out=self.cached[1] if j==FIRST-1 else h
                        else:
                            out=fn(h,*a,**k)
                            if j==FIRST-1 and self.cache_key is not None:self.cached=(self.cache_key,out.detach())
                        if out.requires_grad or out.grad_fn is not None:raise ValueError('Frozen prefix retained a graph')
                        return out.detach()
                layer.forward=frozen
            elif profile['ckpt']=='selective' and layer.layer_type=='full_attention':
                layer.gradient_checkpointing=False
            layer.register_forward_pre_hook(lambda *_:low.v.release())
        def edge(_m,args):
            h=args[0]
            if h.requires_grad or h.grad_fn is not None:raise ValueError('Prefix isolation failed at L16')
            self.prefix_verified=True
        self.body.layers[FIRST].register_forward_pre_hook(edge)
        low.v.release(True)

    def hidden(self,row,train):
        t=self.t;p=row['prompt'];r=row['reply']
        if not p or not r:raise ValueError('Empty assistant split')
        ids=t.tensor([p+r[:-1]],dtype=t.long)
        self.e.model.train(train)
        if self.profile['prefix_cache']:
            # Bound to one complete teacher-forced sequence. Not an incremental KV cache.
            self.cache_key=hashlib.sha256(ids.numpy().tobytes()).hexdigest()
            self.cache_hit=self.cached is not None and self.cached[0]==self.cache_key
            self.cache_hits+=int(self.cache_hit)
        with t.set_grad_enabled(train):
            result=self.body(input_ids=ids,use_cache=False,output_hidden_states=False,return_dict=True).last_hidden_state[0,len(p)-1:]
        if result.shape[0]!=len(r) or result.requires_grad!=train or not self.prefix_verified:raise ValueError('Assistant causal alignment or graph')
        return result

    def ce(self,row,train=False, *, dense=False):
        t=self.t;f=t.nn.functional; h=self.hidden(row,train); targets=t.tensor(row['reply'],dtype=t.long)
        n=len(row['reply']); values=[]
        if dense:
            if not train:raise ValueError('Dense reference is train-time probe only')
            loss=f.cross_entropy(self.head(h).float(),targets,reduction='mean');loss.backward()
            return float(loss.detach())
        derivative=t.empty_like(h) if train else None
        tile=self.profile['tile']
        for i in range(0,n,tile):
            x=h[i:i+tile].detach().requires_grad_(train)
            with t.set_grad_enabled(train):
                z=f.cross_entropy(self.head(x).float(),targets[i:i+tile],reduction='sum')
                values.append(float(z.detach()))
                if train:derivative[i:i+tile]=t.autograd.grad(z,x)[0]/n
        if train:h.backward(derivative)
        loss=math.fsum(values)/n
        if not math.isfinite(loss):raise ValueError('Non-finite assistant CE')
        return loss

    def grad(self):
        t=self.t; samples=[]; norms=[]
        for n,p in self.params.items():
            if p.grad is None or not p.grad.isfinite().all():raise ValueError(f'Invalid gradient: {n}')
            x=p.grad.detach().flatten();norms.append(float(x.norm()))
            samples.extend(x[::max(1,x.numel()//16)][:16].tolist())
        if not any(norms):raise ValueError('All LoRA gradients are zero')
        return math.sqrt(math.fsum(v*v for v in norms)),samples,norms

    def adapter(self):return {k:v.detach().clone() for k,v in self.params.items()}


def restore(t,params,state):
    if set(state)!=set(params) or any(state[k].shape!=v.shape or state[k].dtype!=v.dtype or not state[k].isfinite().all() for k,v in params.items()):
        raise ValueError('Bad adapter identity, shape, dtype or value')
    with t.no_grad():
        for k,v in params.items():v.copy_(state[k])


def save(t,path,state):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='.pending-',dir=path.parent,delete=False) as tmp:
        name=tmp.name
        try:
            t.save(state,tmp);tmp.flush();os.fsync(tmp.fileno());os.replace(name,path)
            fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)
        finally:
            if os.path.exists(name):os.unlink(name)


def probe(e,row,*,dense_check=False,burn=0):
    t=e.t; params=list(e.params.values()); opt=t.optim.AdamW(params,lr=LR,weight_decay=0.)
    if dense_check:
        d=e.ce(row,True,dense=True); dgrad=[p.grad.detach().clone() for p in params]
        opt.zero_grad(set_to_none=True); z=e.ce(row,True)
        if abs(d-z)>3e-5:raise ValueError('Tiled CE does not match dense reference')
        for p,ref in zip(params,dgrad):t.testing.assert_close(p.grad,ref,rtol=8e-4,atol=2e-6)
        opt.zero_grad(set_to_none=True)
    # At zero B, A should have zero gradient. Seed tiny nonzero B only in probes to test both factors.
    with t.no_grad():
        for k,p in e.params.items():
            if k.endswith('.B'):p.fill_(0.0002)
    for _ in range(burn):e.ce(row,True);opt.zero_grad(set_to_none=True)
    low.v.release(); before=e.adapter(); start=time.perf_counter(); vm=e.e.psutil.swap_memory().used
    z=e.ce(row,True); norm,grads,norms=e.grad();opt.step(); elapsed=time.perf_counter()-start
    if not all(any(not t.equal(p,before[k]) for k,p in e.params.items() if k.endswith(s)) for s in ('.A','.B')):
        raise ValueError('Probe did not update both LoRA factors')
    return dict(loss=z,grad=grads,grad_norms=norms,grad_norm=norm,seconds=elapsed,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                swap_before=vm,swap_after=e.e.psutil.swap_memory().used,packed=e.packed,
                prefix_cache_hits=e.cache_hits, target_tokens=len(row['reply']),tokens=len(row['prompt'])+len(row['reply']),
                trainable=sum(p.numel() for p in params),dense_ce_checked=dense_check,optimizer_completed=True)


def train(out,bundle,cfg):
    run=io.digest(cfg); t0=time.perf_counter(); base=bundle['train']; val=bundle['val']; root=out/'training'
    e=Trainer(cfg['profile']);t=e.t; params=list(e.params.values());opt=t.optim.AdamW(params,lr=cfg['lr'],weight_decay=0.)
    slots=[root/'step-slot-0.pt',root/'step-slot-1.pt']; hist=[]
    # One previous atomic slot retained; no base weights or separate full-model checkpoints.
    states=[t.load(f,map_location='cpu',weights_only=True) for f in slots if f.exists()]
    if states:
        if any(s['run_id']!=run or len(s['history'])!=s['step'] or not 0<s['step']<=len(base) for s in states):raise ValueError('Bad checkpoint identity')
        q=max(states,key=lambda q:q['step']);restore(t,e.params,q['adapter']);opt.load_state_dict(q['optimizer']);t.set_rng_state(q['rng']);hist=q['history'];del states,q
    def validation(tag):
        path=root/f'{tag}.json'
        if path.exists():
            q=io.read_json(path)
            if q['run_id']!=run:raise ValueError('Bad validation identity')
            return q
        rows=[dict(sample_id=r['sample_id'],loss=e.ce(r),tokens=len(r['reply'])) for r in val]
        q=dict(run_id=run,rows=rows,assistant_token_mean_ce=math.fsum(r['loss']*r['tokens'] for r in rows)/sum(r['tokens'] for r in rows))
        io.publish(path,q);return q
    before=validation('validation-before')
    for i,row in enumerate(base[len(hist):],len(hist)+1):
        begin=time.perf_counter();opt.zero_grad(set_to_none=True);loss=e.ce(row,True);g,_,_=e.grad();opt.step()
        seconds=time.perf_counter()-begin
        m=dict(step=i,sample_id=row['sample_id'],loss=loss,lr=opt.param_groups[0]['lr'],grad_norm=g,
               target_tokens=len(row['reply']),tokens=len(row['prompt'])+len(row['reply']),seconds=seconds,
               rss_bytes=e.e.process.memory_info().rss,lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
               target_tokens_per_second=len(row['reply'])/seconds)
        hist.append(m);save(t,slots[i%2],dict(run_id=run,step=i,history=hist,adapter=e.adapter(),optimizer=opt.state_dict(),rng=t.get_rng_state()))
        low.v.release();print(f'TRAIN {i}/{len(base)} ce={loss:.6f} grad={g:.5f} sec={seconds:.2f}',flush=True)
    after=validation('validation-after'); artifact=root/'adapter.pt';save(t,artifact,e.adapter())
    seconds=math.fsum(r['seconds'] for r in hist); y=sum(r['target_tokens'] for r in hist)
    io.publish(root/'complete.json',dict(run_id=run,adapter_sha256=hash_file(artifact),steps=len(hist),epoch=1,
        parameters=sum(p.numel() for p in params),train_assistant_tokens=y,train_total_tokens=sum(r['tokens'] for r in hist),
        compute_seconds=seconds,last_invocation_wall_seconds=time.perf_counter()-t0,
        assistant_tokens_per_second=y/seconds,peak_rss_bytes=max(r['lifetime_peak_rss_bytes'] for r in hist),
        validation_before=before['assistant_token_mean_ce'],validation_after=after['assistant_token_mean_ce'],history=hist))
