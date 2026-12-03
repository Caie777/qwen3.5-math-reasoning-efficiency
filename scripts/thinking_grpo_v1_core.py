"""Temperature-matched rollout logging and memory-bounded GRPO on the SFT LoRA."""
import hashlib
import math
import resource
import time

from scripts import thinking_lora_sft_v1_model as m

TEMP=.8
GROUP=4
CAP=2048
LR=1e-5
BETA=.01
CLIP=.2
DRIFT_MAX=.015
DRIFT_MEAN=.002
io=m.io


def advantages(rewards):
    if len(rewards)!=GROUP or any(type(r) is not int or r not in (0,1) for r in rewards):raise ValueError('Binary reward group of four required')
    avg=sum(rewards)/GROUP; std=math.sqrt(sum((r-avg)**2 for r in rewards)/GROUP)
    return None if std==0 else [(r-avg)/std for r in rewards]


def objective(q,old,ref,adv,mask=None):
    """Per valid token: negative clipped advantage plus pointwise k3 KL."""
    import torch as t
    if mask is not None:q,old,ref=q[mask],old[mask],ref[mask]
    # Behavior/reference probabilities and rewards are constants of this update.
    r=(q-old.detach()).exp(); d=ref.detach()-q
    kl=t.expm1(d)-d
    gain=t.minimum(r*adv,r.clamp(1-CLIP,1+CLIP)*adv)
    return -gain+BETA*kl, r, kl


class TemperatureTape:
    """HF sees these same scaled logits; keep only one vocab row and selected logps."""
    def __init__(self,t,prompt):self.t=t;self.prompt=prompt;self.pending=None;self.logps=[]

    def __call__(self,input_ids,scores):
        n=input_ids.shape[-1]-self.prompt
        if input_ids.shape[0]!=1 or n!=len(self.logps)+int(self.pending is not None):raise ValueError('Unexpected sampler tape alignment')
        if self.pending is not None:self.logps.append(float(self.pending[input_ids[0,-1]]))
        logits=scores.float()/TEMP
        self.pending=logits[0].log_softmax(-1)
        return logits

    def finish(self,reply):
        if self.pending is None or len(reply)!=len(self.logps)+1:raise ValueError('Missing final sampling log probability')
        self.logps.append(float(self.pending[reply[-1]]));self.pending=None
        if not all(math.isfinite(x) and x<=1e-6 for x in self.logps):raise ValueError('Nonfinite behavior log probability')
        return self.logps


def grade(e,reply,gold):
    io.CAP['on']=CAP
    p=io.score(e.tok,reply,'on',gold,e.tok.eos_token_id,None,e.parser,e.extractor)
    s=m.v3.scoring.score_record(p,gold,e.extractor,False)
    valid=bool(p['valid_close'] and s['autonomous_close_position'] is not None)
    eos=bool(reply[-1]==e.tok.eos_token_id)
    return dict(reward=int(s['primary'] and p['normal_termination'] and valid and eos),
        autonomous_close=valid,observed_close=bool(p['observed_close_boundary']),
        wrong_eos=bool(eos and s['explicit_prediction'] is not None and not s['explicit_correct']),
        eos=eos,cap=len(reply)==CAP,stop='eos' if eos else 'max_new_tokens',
        explicit_prediction=s['explicit_prediction'],final_correct=bool(s['explicit_correct']),
        raw_text=p['raw_generated_text'])


def generate(e,row,seed):
    from transformers import GenerationConfig,LogitsProcessorList,StoppingCriteriaList
    from transformers import StoppingCriteria
    t=e.torch; prompt=row['prompt']; inputs=t.tensor([prompt],dtype=t.long); tape=TemperatureTape(t,len(prompt))
    # A fresh config disables inherited processors. Temperature is applied exactly once by the tape.
    cfg=GenerationConfig(max_new_tokens=CAP,do_sample=True,num_beams=1,top_k=0,top_p=1.,temperature=1.,
        use_cache=True,eos_token_id=e.tok.eos_token_id,pad_token_id=e.pad,bos_token_id=e.tok.bos_token_id)
    start=time.perf_counter(); last=[-1.]
    class ResourceCheck(StoppingCriteria):
        def __call__(self,input_ids,scores,**kw):
            now=time.perf_counter()-start
            if now-last[0]>=.5:last[0]=now;e.resource()
            return t.zeros(input_ids.shape[0],dtype=t.bool)
    with t.random.fork_rng(devices=[]),t.inference_mode():
        t.manual_seed(seed)
        full=e.model.generate(input_ids=inputs,attention_mask=t.ones_like(inputs),generation_config=cfg,
            logits_processor=LogitsProcessorList([tape]),stopping_criteria=StoppingCriteriaList([ResourceCheck()]))[0].tolist()
    seconds=time.perf_counter()-start
    if full[:len(prompt)]!=prompt:raise ValueError('Unexpected generated prompt')
    reply=full[len(prompt):]
    if not reply or len(reply)>CAP or e.tok.eos_token_id in reply[:-1] or (len(reply)!=CAP and reply[-1]!=e.tok.eos_token_id):
        raise ValueError('Completion stopped without EOS or cap')
    logps=tape.finish(reply)
    return dict(seed=seed,reply=reply,old_logps=logps,seconds=seconds,tokens=len(reply),**grade(e,reply,row['gt']))


def tensor_hash(named,t):
    h=hashlib.sha256()
    for name,x in sorted(named):
        a=x.detach(); h.update(io.dump([name,list(a.shape),str(a.dtype)]).encode()); h.update(b'\0')
        if not a.is_contiguous():raise ValueError(f'Unexpected non-contiguous frozen tensor {name}')
        h.update(memoryview(a.reshape(-1).view(t.uint8).numpy()))
    return h.hexdigest()


def readout(e,row, *, train=False, old=None, ref=None, adv=None):
    t=e.t; f=t.nn.functional; h=e.hidden(row,train); reply=row['reply']; n=len(reply); ids=t.tensor(reply,dtype=t.long)
    grads=t.empty_like(h) if train else None; logps=[]; sums=[[],[],[]]; tile=e.profile['tile']
    for i in range(0,n,tile):
        sl=slice(i,i+tile); x=h[sl].detach().requires_grad_(train)
        with t.set_grad_enabled(train):
            logp=-f.cross_entropy(e.head(x).float()/TEMP,ids[sl],reduction='none')
            logps.extend(logp.detach().tolist())
            if train:
                z,r,k=objective(logp,old[sl],ref[sl],adv)
                losses=z.sum()/(GROUP*n)
                grads[sl]=t.autograd.grad(losses,x)[0]
                sums[0].append(float(losses.detach())); sums[1].append(float(r.detach().sum()));sums[2].append(float(k.detach().sum()))
    if train:h.backward(grads)
    if not all(math.isfinite(v) for v in logps) or any(not math.isfinite(v) for s in sums for v in s):raise ValueError('Nonfinite objective/log probabilities')
    return logps,dict(weighted_loss=math.fsum(sums[0]),ratio_mean=math.fsum(sums[1])/n,kl_mean=math.fsum(sums[2])/n)


def drift(a,b):
    if len(a)!=len(b) or not a:raise ValueError('Probability shape mismatch')
    d=[abs(x-y) for x,y in zip(a,b)]
    if not all(math.isfinite(x) for x in d) or max(d)>DRIFT_MAX or math.fsum(d)/len(d)>DRIFT_MEAN:
        raise ValueError(f'Cached sampler and teacher-forced probabilities disagree: max={max(d)} mean={math.fsum(d)/len(d)}')
    return dict(max=max(d),mean=math.fsum(d)/len(d))


def update(out,cfg,bundle,group,initial_path):
    """A single atomic, resumable trial update; never write the SFT input adapter."""
    import torch as t
    run=io.digest(cfg); source=io.digest(group); file=out/'temporary_grpo_step.pt'
    initial=t.load(initial_path,map_location='cpu',weights_only=True)
    initial_hash=tensor_hash(initial.items(),t)
    active=group['rows']; av=advantages([r['reward'] for r in active]); picked=bundle['rows'][group['index']]
    work=active if av is not None else active[:1]
    if file.exists():
        q=t.load(file,map_location='cpu',weights_only=True)
        keys_valid=(set(q['adapter'])==set(initial) and all(v.shape==initial[k].shape and v.dtype==initial[k].dtype and v.isfinite().all() for k,v in q['adapter'].items()))
        if (q['run_id'],q['rollout_digest'],q['reference_hash'],q['step'])!=(run,source,initial_hash,int(av is not None)) or not keys_valid or tensor_hash(q['adapter'].items(),t)!=q['metrics']['adapter_hash'] or (av is not None and not q['optimizer']['state']):
            raise ValueError('Temporary checkpoint integrity or identity changed')
        return q['metrics']
    e=m.Trainer(cfg['profile']); m.restore(t,e.params,initial)
    if sum(x.numel() for x in e.params.values())!=847872 or tensor_hash(e.params.items(),t)!=initial_hash:raise ValueError('Policy initialization mismatch')
    frozen=[(k,p) for k,p in e.e.model.named_parameters() if not p.requires_grad]; frozen_before=tensor_hash(frozen,t)
    ref_store={k:x.detach().clone() for k,x in initial.items()}; opt=t.optim.AdamW(e.params.values(),lr=LR,weight_decay=0.)
    rn=[]; old_checks=[]; refs=[]; stats=[]; policy_lp=[]; verification_start=time.perf_counter()
    for r in work:
        # Restore a separate immutable SFT adapter before computing reference. Never switch with a live graph.
        m.restore(t,e.params,ref_store); row=dict(prompt=picked['prompt'],reply=r['reply'])
        ref,_=readout(e,row); refs.append(ref); old_checks.append(drift(ref,r['old_logps']))
        m.restore(t,e.params,initial); q,_=readout(e,row); rn.append(drift(q,ref))
        if rn[-1]['max']!=0:raise ValueError('Initial policy/ref teacher-forced logps are not identical')
    verification_seconds=time.perf_counter()-verification_start
    seconds=None; grad=None; max_change=0.; updated=initial
    if av is not None:
        m.restore(t,e.params,initial); opt.zero_grad(set_to_none=True); begin=time.perf_counter()
        for r,ref,a in zip(active,refs,av):
            row=dict(prompt=picked['prompt'],reply=r['reply'])
            q,info=readout(e,row,train=True,old=t.tensor(r['old_logps']),ref=t.tensor(ref),adv=a)
            drift(q,ref); stats.append(info);policy_lp.append(q)
            m.low.v.release(True)
        if any(x.grad is not None for _,x in frozen):raise ValueError('Frozen weight acquired a gradient')
        grad,_,_=e.grad(); opt.step(); seconds=time.perf_counter()-begin; updated=e.adapter()
        max_change=max(float((p-initial[k]).abs().max()) for k,p in updated.items())
        if not 0<max_change<1 or any(not p.isfinite().all() for p in updated.values()):raise ValueError('No finite GRPO adapter update')
        m.restore(t,e.params,ref_store)
        repeat,_=readout(e,dict(prompt=picked['prompt'],reply=active[0]['reply']))
        if repeat!=refs[0]:raise ValueError('Reference output changed after policy update')
        m.restore(t,e.params,updated)
    if tensor_hash(frozen,t)!=frozen_before or tensor_hash(ref_store.items(),t)!=initial_hash or m.hash_file(initial_path)!=cfg['sft_adapter_sha256']:
        raise ValueError('Frozen backbone or SFT reference changed')
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    metrics=dict(status='updated' if av is not None else 'no_mixed_group',sample_id=picked['sample_id'],advantages=av,
         old_consistency=old_checks,initial_policy_ref_consistency=rn,reference_logps=refs,current_logps=policy_lp,
         statistics=stats,group_loss=math.fsum(x['weighted_loss'] for x in stats) if av is not None else None,
         step_seconds=seconds,verification_seconds=verification_seconds,
         update_completion_tokens=sum(r['tokens'] for r in active) if av is not None else 0,
         gradient_norm=grad,max_parameter_change=max_change,peak_rss_bytes=peak,frozen_sha256=frozen_before,
         reference_hash=initial_hash,adapter_hash=tensor_hash(updated.items(),t))
    m.save(t,file,dict(run_id=run,rollout_digest=source,reference_hash=initial_hash,step=int(av is not None),
        adapter=updated,optimizer=opt.state_dict(),rng=t.get_rng_state(),metrics=metrics))
    loaded=t.load(file,map_location='cpu',weights_only=True)
    if (loaded['run_id']!=run or loaded['metrics']!=metrics or not all(t.equal(v,loaded['adapter'][k]) for k,v in updated.items())):
        raise ValueError('Temporary checkpoint readback failed')
    opt.load_state_dict(loaded['optimizer']);t.set_rng_state(loaded['rng'])
    return metrics
