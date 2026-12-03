"""LSWE V1: 8 bounded strengths, exact tiled likelihood, sequential CPU phases."""
import argparse
from datetime import datetime
import fcntl
import io as bytesio
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from scripts import freeze_lswe_v1 as data
from scripts import activation_analysis_v1 as aa
from scripts import run_weight_edit_v3 as v3
from scripts import weight_edit_clc as clc
from scripts import report_weight_edit_v2 as rep
from scripts import report_weight_edit_v1 as score_report

io=v3.io
ROOT=data.ROOT
THREADS=12
DEADLINE=datetime.fromisoformat('2026-11-28T17:00:00+08:00').timestamp()
TILE=32
LR=.02
BETA=.1
SEED=3407
CAP=4096
WINDOWS=(512,1024,2048,4224,4300)


def left(): return DEADLINE-time.time()


def check_time(estimate):
    if left()<estimate+300: raise TimeoutError('Deadline: insufficient margin to start this work')


def group_ids(s,cols):
    return sorted(range(len(cols)),key=lambda i:(-abs(float(s[i])),int(cols[i])))


def alpha(t): return 6+2*t.tanh()


def dpo_logps(c,r,refc,refr):
    import torch
    import torch.nn.functional as f
    margin=(c-r)-(refc-refr)
    return -f.logsigmoid(torch.as_tensor(BETA*margin,dtype=torch.float64)).item(), -BETA*torch.sigmoid(torch.as_tensor(-BETA*margin,dtype=torch.float64)).item(),margin


def npz_bytes(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(value);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        d=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(d)
        finally:os.close(d)
    finally:os.unlink(tmp)


def config():
    prior,_=aa.source(); plan=io.read_json(ROOT/'frozen.json'); dev=io.read_json(aa.ROOT/'plan.json')
    if (dev['dev_ids']!=plan['dev_ids'] or aa.sha(aa.ROOT/'plan.json')!=plan['dev_plan_sha256'] or len(plan['holdout'])!=24 or
        len({x['sample']['sample_id'] for k in ('train','val') for x in plan[k]} | set(plan['dev_ids']) | {p['sample_id'] for p in plan['holdout']})
        !=len(plan['train'])+len(plan['val'])+40):raise ValueError('Data isolation mismatch')
    import importlib.metadata
    version={p:importlib.metadata.version(p) for p in prior['versions']}
    if version!=prior['versions'] or len(os.sched_getaffinity(0))<THREADS:raise ValueError('Historical software or CPU affinity changed')
    files=dict(model=io.SNAPSHOT,legacy_common=io.COMMON,legacy_extractor=io.EXTRACTOR,parser=io.PARSER,evaluator=Path(io.__file__),
        runner=Path(__file__),v3=Path(v3.__file__),v2=Path(v3.v2.__file__),score=Path(v3.scoring.__file__),edit=Path(clc.__file__),patch=v3.PATCH,
        protocol=ROOT/'PROTOCOL.md',audit=ROOT/'DATA_AUDIT.md',data=ROOT/'frozen.json',author=ROOT/'source',dev=aa.ROOT/'plan.json')
    h,seal=io.inventory(files)
    for k in ('model','legacy_common','legacy_extractor','parser','evaluator','v2','score','edit','patch'):
        if h[k]!=prior['hashes'][k]:raise ValueError(f'V3 assets changed: {k}')
    if h['v3']!=prior['hashes']['runner']:raise ValueError('V3 runner mismatch')
    return dict(hashes=h,deadline=DEADLINE,threads=THREADS,beta=BETA,lr=LR,epoch=1,seed=SEED,grouping='Descending abs(W.T@u) within published mask; index tie break (proxy, not authors loop score)',source_v3=io.digest(prior)),seal


class Editable:
    def __init__(self):
        import numpy as np
        from safetensors import safe_open
        self.e=v3.Engine('clc',THREADS); m=self.e.model; t=self.t=self.e.torch
        m.requires_grad_(False)
        self.theta=t.nn.Parameter(t.zeros(8, dtype=t.float32));m.register_parameter('lswe_theta',self.theta)
        self.parts=[];self.hooks=[]
        spec=clc._load_spec(v3.PATCH)
        with safe_open(io.SNAPSHOT/clc.SHARD_NAME,framework='pt',device='cpu') as f:
            for k,l in enumerate(clc.LAYERS):
                key=clc._checkpoint_key(l);s=spec[key];cols=s['cols']; raw=f.get_tensor(key)
                if clc._bf16_sha(raw,t)!=clc.BASE_BF16[l]:raise ValueError('Unedited W not pinned')
                u=np.array(s['u'],np.float64);u/=np.linalg.norm(u)
                s=u@raw[:,cols].float().numpy().astype('float64');order=group_ids(s,cols)
                gid=[None]*64
                for rank,j in enumerate(order):gid[j]=k*4+(0 if rank==0 else 1 if rank<8 else 2 if rank<32 else 3)
                name,weight=clc._parameter(m,l)
                mod=m.get_submodule(name.rsplit('.',1)[0]); idx=t.tensor(cols,dtype=t.long)
                part=dict(layer=l,u=t.from_numpy(u.astype('float32')), u64=u, s=t.from_numpy(s.astype('float32')),s64=s,idx=idx,gid=t.tensor(gid,dtype=t.long),weight=weight)
                if tuple(weight.shape)!=(1024,3584):raise ValueError('Unexpected down_proj shape')
                self.parts.append(part)
                self.hooks.append(mod.register_forward_hook(self.hook(part)))
        self.body=m.model; self.head=m.get_output_embeddings()
        if [n for n,p in m.named_parameters() if p.requires_grad]!=['lswe_theta'] or self.theta.numel()!=8:raise ValueError('Trainable isolation failed')
        if any(isinstance(x,t.nn.Dropout) and x.p for x in m.modules()) or getattr(self.body.config,'attention_dropout',0):raise ValueError('Nonzero dropout not permitted in sequential DPO replay')
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    def hook(self,p):
        def apply(_m,args,out):
            if not getattr(self,'enabled',True):return out
            coeff=2*self.theta.tanh()[p['gid']]*p['s']
            return out-(args[0].index_select(-1,p['idx'])@coeff)[...,None]*p['u']
        return apply

    def prompt(self,row):
        sample=row['sample'];tok=self.e.tok
        chat=tok.apply_chat_template([dict(role='user',content=self.e.common.math_prompt(sample['question']))],tokenize=False,add_generation_prompt=True,enable_thinking=True)
        ids=tok(chat,add_special_tokens=False)['input_ids']
        if io.digest(ids)!=row['prompt_hash']:raise ValueError('Archived tokenized prompt mismatch')
        return ids

    def logp(self,p,reply,*,grad=False):
        """Exact sum over response labels. Tile full-vocab CE and stage dL/dhidden separately."""
        t=self.t;model=self.e.model
        if len(reply)<1:raise ValueError('Empty response')
        labels=t.tensor(reply,dtype=t.long)
        ids=t.tensor([p+reply[:-1]],dtype=t.long)
        model.train(grad)  # no stochastic layers; enables checkpointing
        self.e.resource()
        if grad:
            hidden=self.body(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,len(p)-1:]
        else:
            with t.no_grad():hidden=self.body(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,len(p)-1:]
        if len(hidden)!=len(labels):raise ValueError('Shifted target alignment')
        deriv=t.empty_like(hidden) if grad else None; totals=[]
        for off in range(0,len(labels),TILE):
            x=hidden[off:off+TILE].detach(); x.requires_grad_(grad)
            with t.set_grad_enabled(grad):
                nll=t.nn.functional.cross_entropy(self.head(x).float(),labels[off:off+TILE],reduction='sum')
                totals.append(-float(nll.detach()))
                if grad:deriv[off:off+TILE]=-t.autograd.grad(nll,x)[0]
            self.e.resource()
        return math.fsum(totals), (hidden,deriv) if grad else None

    def loss(self,method,row,ref=None,grad=True):
        p=self.prompt(row);a,b=row['positive'],row['negative']
        if method=='sft':
            c,state=self.logp(p,a,grad=grad)
            if grad:state[0].backward(-state[1]/len(a))
            return dict(loss=-c/len(a),chosen_logp=c,chosen_tokens=len(a))
        # Evaluate both logps under the same theta, then differentiate DPO exactly with sequential recomputations.
        c,_=self.logp(p,a);r,_=self.logp(p,b);rc,rr=ref
        val,scale,margin=dpo_logps(c,r,rc,rr)
        if grad:
            for reply,expected,factor in ((a,c,scale),(b,r,-scale)):
                actual,state=self.logp(p,reply,grad=True)
                if abs(actual-expected)>max(.02,abs(expected)*1e-6):raise ValueError('Training recompute logp differs from no-grad pass')
                state[0].backward(state[1]*factor);del state
        return dict(loss=val,chosen_logp=c,rejected_logp=r,chosen_tokens=len(a),rejected_tokens=len(b),reference_chosen=rc,reference_rejected=rr,
                    chosen_reward=BETA*(c-rc),rejected_reward=BETA*(r-rr),chosen_logp_dropped=c<rc,preference_correct=margin>0,margin=margin)

    def serialize_merged(self,apply=False):
        import numpy as np
        t=self.t; ed={}; bits={}
        with t.no_grad():
            for p in self.parts:
                l=p['layer']; idx=p['idx']; W=p['weight']; old=W[:,idx].contiguous(); u=p['u'];coeff=2*self.theta.tanh()[p['gid']]*p['s']
                if clc._bf16_sha(W.to(t.bfloat16),t)!=clc.EDITED_BF16[l]:raise ValueError('Merge source no longer matches fixed CLC')
                pre=old-t.outer(u,coeff);bf=pre.to(t.bfloat16)
                after=W.to(t.bfloat16);after[:,idx]=bf
                ed[str(l)]=dict(cols=idx.tolist(),rank_proxy_order=[int(idx[j]) for j in group_ids(p['s64'],idx.tolist())],groups=p['gid'].tolist(),
                    pre_bf16_changes=int((pre!=old).sum()),bf16_numeric_changes=int((bf.float()!=old).sum()),
                    bf16_bit_changes=int((bf.view(t.int16)!=old.to(t.bfloat16).view(t.int16)).sum()),
                    start_sha256=clc.EDITED_BF16[l],merged_sha256=clc._bf16_sha(after,t),payload_sha256=clc._bf16_sha(bf,t))
                bits[str(l)]=bf.view(t.int16).numpy().copy()
                if apply:W.index_copy_(1,idx,bf.float())
        return ed,bits


def measure(e,fn):
    import resource
    ps=e.e.psutil;p=e.e.process;vm=ps.virtual_memory();sw=ps.swap_memory();cpu=p.cpu_times(); start=time.perf_counter()
    with e.e.common.MemoryMonitor() as mon: result=fn()
    dt=time.perf_counter()-start;c=p.cpu_times(); end=ps.virtual_memory()
    return result,dict(seconds=dt,peak_rss_bytes=mon.as_dict()['sampled_peak_rss_bytes'],lifetime_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        available_start_bytes=vm.available,available_end_bytes=end.available,swap_before=sw.used,swap_after=ps.swap_memory().used,cpu_core_equivalents=(c.user+c.system-cpu.user-cpu.system)/dt)


def grad_audit(e,opt):
    g=e.theta.grad
    if g is None or not g.isfinite().all() or not g.abs().max()>0:raise ValueError('Missing finite nonzero strength gradient')
    if any(v.grad is not None for k,v in e.e.model.named_parameters() if k!='lswe_theta'):raise ValueError('Frozen model acquired gradients')
    before=e.theta.detach().clone();opt.step()
    if e.t.equal(before,e.theta):raise ValueError('Optimizer did not update strengths')
    return g.detach().tolist(),float(g.norm())


def smoke(which,bundle):
    e=Editable();t=e.t; opt=t.optim.AdamW([e.theta],lr=LR,weight_decay=0.)
    if which<4224:row=max(bundle['train'],key=lambda x:len(x['positive']))
    elif which==4224:row=min(bundle['train'],key=lambda x:len(x['positive']))
    else:
        # Length coverage: choose a complete, naturally long chosen + cap-rejected pair near 4200.
        eligible=[x for x in bundle['train']+bundle['val'] if len(e.prompt(x))+len(x['negative'])<=4200]
        row=max(eligible,key=lambda x:(len(e.prompt(x))+len(x['negative']),len(x['positive'])))
    p=e.prompt(row);x={**row,'positive':row['positive'][:which-len(p)]} if which<4224 else row
    if which==512:
        token=t.tensor([p+x['positive'][:8]],dtype=t.long)
        def logits():
            e.e.model.eval()
            with t.no_grad():return e.e.model(input_ids=token,logits_to_keep=4,use_cache=False).logits.detach()
        e.enabled=False; base=logits();loss0=e.logp(p,x['positive'])[0];s0,_=e.e.generate([x['sample']],'on','clc',8)
        e.enabled=True; hook=logits();loss1=e.logp(p,x['positive'])[0];s1,_=e.e.generate([x['sample']],'on','clc',8)
        if not t.equal(base,hook) or loss0!=loss1 or not v3.same_outputs(s0,s1):raise ValueError('Init does not match published CLC')
    opt.zero_grad(set_to_none=True)
    def trial():
        if which>=4224:
            ref=tuple(e.logp(p,x[k])[0] for k in ('positive','negative'));m=e.loss('dpo',x,ref)
            if abs(m['margin'])>1e-8:raise ValueError('DPO initial margin is not zero')
        else:m=e.loss('sft',x)
        g,n=grad_audit(e,opt);return dict(metrics=m,grad=g,grad_norm=n,alpha=alpha(e.theta.detach()).tolist())
    m,perf=measure(e,trial)
    if which==512:
        e.enabled=True;before=logits();audit,bits=e.serialize_merged(apply=False)
        with t.no_grad():
            for z in e.parts:
                c=2*e.theta.tanh()[z['gid']]*z['s']; z['weight'].index_copy_(1,z['idx'],z['weight'][:,z['idx']]-t.outer(z['u'],c))
        e.enabled=False; pre=logits()
        with t.no_grad():
            for z in e.parts:z['weight'].index_copy_(1,z['idx'],t.from_numpy(bits[str(z['layer'])]).view(t.bfloat16).float())
        post=logits(); pre_diff=float((before-pre).abs().max());post_diff=float((pre-post).abs().max())
        if pre_diff>.025 or not t.isfinite(post).all():raise ValueError('Merge consistency smoke failed')
        m.update(init_exact=True,fp32_merge_max_abs_logits=pre_diff,bf16_merge_max_abs_logits=post_diff,bf16_audit=audit)
    total=max(len(p)+len(x['positive']),len(p)+len(x['negative']) if which>=4224 else 0)
    result=dict(status='passed',total_tokens=total,prompt_tokens=len(p),sample_id=x['sample']['sample_id'],**m,**perf)
    io.publish(ROOT/'smoke'/f'{which}.json',result); print('SMOKE',which,perf,m['grad_norm'],flush=True)


def checkpoint(path,e,opt,rows,cfg):
    import numpy as np
    t=e.t; f=bytesio.BytesIO();t.save(dict(theta=e.theta.detach(),optimizer=opt.state_dict(),rng=t.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),history=rows,run_id=io.digest(cfg)),f);npz_bytes(path,f.getvalue())


def training(method,cfg,bundle,execute):
    import numpy as np
    check_time(900)
    e=Editable();t=e.t;opt=t.optim.AdamW([e.theta],lr=LR,weight_decay=0.)
    subsets={k:[bundle[k][i] for i in execute[k]] for k in ('train','val')}
    refs={}
    if method=='dpo':
        for k,rows in subsets.items():
            for r in rows:
                check_time(execute['estimate']['reference']);sid=r['sample']['sample_id'];f=ROOT/'reference'/f'{sid}.json'
                if not f.exists():
                    p=e.prompt(r);io.publish(f,dict(run_id=io.digest(cfg),sample_id=sid,pair_hash=io.digest(r),logp=[e.logp(p,r[z])[0] for z in ('positive','negative')]))
                q=io.read_json(f)
                if q['run_id']!=io.digest(cfg) or q['pair_hash']!=io.digest(r):raise ValueError('Reference cache identity mismatch')
                refs[sid]=q['logp']
    target=ROOT/'training'/method; fs=sorted(target.glob('step-*.pt')); history=[]
    if fs:
        # Trusted experiment-local files only; optimizer and RNG are restored verbatim.
        q=t.load(fs[-1],map_location='cpu',weights_only=False)
        if q['run_id']!=io.digest(cfg):raise ValueError('Checkpoint mismatch')
        with t.no_grad():e.theta.copy_(q['theta'])
        opt.load_state_dict(q['optimizer']);t.set_rng_state(q['rng']);random.setstate(q['python_rng']);np.random.set_state(q['numpy_rng']);history=q['history']
        if len(history)!=len(fs):raise ValueError('Broken step sequence')
    def valid(tag):
        output=target/f'{tag}.json'
        if output.exists():return
        rs=[]
        for r in subsets['val']:
            check_time(execute['estimate']['reference'])
            rs.append(dict(sample_id=r['sample']['sample_id'],**e.loss(method,r,refs.get(r['sample']['sample_id']),grad=False)))
        io.publish(output,dict(run_id=io.digest(cfg),alpha=alpha(e.theta.detach()).tolist(),rows=rs))
    if not history:valid('before')
    for i,r in enumerate(subsets['train'][len(history):],len(history)+1):
        check_time(execute['estimate'][method]);opt.zero_grad(set_to_none=True);sid=r['sample']['sample_id']
        def step():
            z=e.loss(method,r,refs.get(sid));g,n=grad_audit(e,opt);return dict(sample_id=sid,alpha=alpha(e.theta.detach()).tolist(),theta=e.theta.detach().tolist(),grad=g,grad_norm=n,**z)
        z,perf=measure(e,step);history.append({**z,**perf});checkpoint(target/f'step-{i:03}.pt',e,opt,history,cfg)
        print('TRAIN',method,i,'/',len(subsets['train']),round(perf['seconds'],1),flush=True)
    valid('after')
    audit,payload=e.serialize_merged();pack=bytesio.BytesIO();np.savez(pack,**payload); f=target/'merged_columns.npz'
    if f.exists():
        with np.load(f,allow_pickle=False) as q:
            if set(q.files)!=set(payload) or any(not np.array_equal(q[k],v) for k,v in payload.items()):raise ValueError('Merged bits mismatch')
    else:npz_bytes(f,pack.getvalue())
    # Test the learned, not only the initialized, merge on a fixed short prompt.
    row=subsets['val'][0];short=t.tensor([e.prompt(row)+row['positive'][:8]],dtype=t.long);e.e.model.eval()
    with t.no_grad():
        before=e.e.model(input_ids=short,use_cache=False,logits_to_keep=4).logits
        for p in e.parts:
            c=2*e.theta.tanh()[p['gid']]*p['s'];p['weight'].index_copy_(1,p['idx'],p['weight'][:,p['idx']]-t.outer(p['u'],c))
        e.enabled=False
        merged=e.e.model(input_ids=short,use_cache=False,logits_to_keep=4).logits
        for p in e.parts:
            p['weight'].index_copy_(1,p['idx'],t.from_numpy(payload[str(p['layer'])]).view(t.bfloat16).float())
            if clc._bf16_sha(p['weight'].to(t.bfloat16),t)!=audit[str(p['layer'])]['merged_sha256']:raise ValueError('Final live BF16 merge readback mismatch')
        rounded=e.e.model(input_ids=short,use_cache=False,logits_to_keep=4).logits
    fp_err=float((before-merged).abs().max());bf_err=float((before-rounded).abs().max())
    if fp_err>.025 or not math.isfinite(bf_err):raise ValueError('Final merge numeric audit failed')
    io.immutable_json(target/'weights.json',dict(run_id=io.digest(cfg),asset_sha256=aa.sha(f),theta=e.theta.detach().tolist(),alpha=alpha(e.theta.detach()).tolist(),
       audit=audit,merge_probe=dict(sample_id=row['sample']['sample_id'],fp32_logits_max_abs=fp_err,bf16_logits_max_abs=bf_err),
       history=history,optimizer='AdamW wd=0',lr=LR,beta=BETA if method=='dpo' else None))


def apply(e,method,cfg):
    import numpy as np
    t=e.torch; p=ROOT/'training'/method; f=p/'merged_columns.npz';receipt=io.read_json(p/'weights.json')
    if receipt['run_id']!=io.digest(cfg) or receipt['asset_sha256']!=aa.sha(f):raise ValueError('Unsealed learned edit')
    with t.no_grad(),np.load(f,allow_pickle=False) as z:
        for l in clc.LAYERS:
            _,w=clc._parameter(e.model,l);a=receipt['audit'][str(l)];idx=t.tensor(a['cols']);b=t.from_numpy(z[str(l)].copy()).view(t.bfloat16)
            if clc._bf16_sha(w.to(t.bfloat16),t)!=a['start_sha256'] or clc._bf16_sha(b,t)!=a['payload_sha256']:raise ValueError('Wrong CLC Base or payload')
            w.index_copy_(1,idx,b.float())
            if clc._bf16_sha(w.to(t.bfloat16),t)!=a['merged_sha256']:raise ValueError('Merged readback differs')


def eval_batch(mode,arm,j,cfg,bundle):
    prior,samples=aa.source();plan=io.read_json(aa.ROOT/'plan.json')
    if mode=='dev':
        if j not in plan['dev_starts'] or arm not in ('sft','dpo'):raise ValueError('Not a fresh dev arm')
        xs=samples[j:j+4]
    elif mode=='holdout' and 0<=j<24 and j%4==0:xs=bundle['holdout'][j:j+4]
    else:raise ValueError('Invalid batch')
    identity=dict(run_id=io.digest(cfg),mode=mode,arm=arm,start=j,sample_hash=io.digest(xs));path=ROOT/'generation'/mode/f'{j:03}-{arm}.json'
    if path.exists():
        q=io.read_json(path)
        if q['identity']!=identity or q['digest']!=io.digest(q['result']):raise ValueError('Generation batch identity difference')
        return
    e=v3.Engine('clc',THREADS)
    if arm!='clc':apply(e,arm,cfg)
    rows,perf=e.generate(xs,'on',arm,CAP)
    for i,r in enumerate(rows,j):
        r.update(index=i,arm=arm,cap=CAP,mode='on')
        if mode=='dev' and r['prompt_ids_sha256']!=aa.archived(prior,samples,i,'clc')['prompt_ids_sha256']:raise ValueError('Dev prompt identity mismatch')
    result=dict(rows=rows,performance=perf);io.publish(path,dict(identity=identity,result=result,digest=io.digest(result)))
    print('GENERATED',mode,arm,j,flush=True)


def aggregate(mode,arms,cfg,bundle):
    pc,samples=aa.source();plan=io.read_json(aa.ROOT/'plan.json'); ss=plan['dev_starts'] if mode=='dev' else range(0,24,4)
    pairs={}; perf={a:[] for a in arms}
    for j in ss:
        for a in arms:
            if mode=='dev' and a=='clc':
                hist=io.read_json(v3.batch_path(v3.ROOT,'on','clc',j));r=hist['data']; rows=[aa.archived(pc,samples,i,a) for i in range(j,j+4)]
                if hist['digest']!=io.digest(r) or hist['identity']['threads']!=THREADS or hist['identity']['batch']!=4 or hist['identity']['cap']!=CAP or r['rows']!=rows:
                    raise ValueError('Reused batch mismatch')
            else:
                q=io.read_json(ROOT/'generation'/mode/f'{j:03}-{a}.json');r=q['result'];rows=r['rows']
                xs=(samples if mode=='dev' else bundle['holdout'])[j:j+4]
                if (q['digest']!=io.digest(r) or q['identity']!=dict(run_id=io.digest(cfg),mode=mode,arm=a,start=j,sample_hash=io.digest(xs)) or
                    [z['sample'] for z in rows]!=xs):raise ValueError('Generation digest mismatch')
            perf[a].append(r['performance'])
            for x in rows:pairs.setdefault(str(x['index']),{})[a]={**score_report.metrics(x,a,CAP),'sample_id':x['sample']['sample_id']}
    key=('primary','valid_close','explicit_wrong_with_eos','limit_hit'); out={}
    for a in arms:
        m=[p[a] for p in pairs.values()]; lengths=[z['generated_tokens'] for z in m if not z['failed']]
        out[a]=dict(n=len(m),failed=sum(z['failed'] for z in m),counts={k:sum(z.get(k) is True for z in m) for k in key},
                    lengths=rep.stats(lengths),performance=v3.performance(perf[a]))
    diff={a:rep.paired([{z:{k:bool(p[q].get(k)) for k in key} for z,q in [('base','clc'),('clc',a)]} for p in pairs.values()],key) for a in arms if a!='clc'}
    return dict(arms=out,pairs=pairs,contrasts_vs_clc=diff)


def monitored(args,fd,seconds):
    """External watchdog also covers an allocation inside forward/backward."""
    import psutil
    env=v3.assets.worker_env(io);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(THREADS),MKL_NUM_THREADS=str(THREADS))
    cmd=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v1','worker',*map(str,args)]
    vm=psutil.virtual_memory(); sw=psutil.swap_memory().used
    if vm.available<5*2**30 or sw>64*2**20:raise RuntimeError('Unsafe host memory/swap before worker')
    until=min(time.time()+seconds,DEADLINE); peak=0;available=vm.available;swap=sw;error=None
    p=subprocess.Popen(cmd,cwd=io.ROOT,env=env,pass_fds=(fd,),start_new_session=True)
    process=psutil.Process(p.pid)
    try:
        while p.poll() is None:
            try:rss=process.memory_info().rss
            except psutil.NoSuchProcess:break
            vm=psutil.virtual_memory();peak=max(peak,rss);available=min(available,vm.available);swap=max(swap,psutil.swap_memory().used)
            if time.time()>=until:error='worker_wall_or_deadline';break
            if rss>int(7.5*2**30) or vm.available<int(1.75*2**30) or swap-sw>48*2**20:
                error='worker_rss_available_or_swap_limit';break
            time.sleep(.2)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        rc=p.wait()
    evidence=dict(argv=list(args),exit_code=rc,error=error,watchdog_peak_rss_bytes=peak,minimum_available_bytes=available,swap_growth_bytes=swap-sw)
    io.publish(ROOT/'watchdog'/f'{time.time_ns()}.json',evidence)
    if rc!=0 or error:raise RuntimeError(str(evidence))


def probe(fd):
    for n in WINDOWS:
        check_time(900)
        path=ROOT/'smoke'/f'{n}.json'
        if path.exists():continue
        try:monitored(('smoke',n),fd,1500 if n>=4224 else 800)
        except RuntimeError as exc:
            if not path.exists():io.publish(path,dict(status='failed',reason=str(exc)))
            print('SMOKE FAILED',n,str(exc),flush=True)
            if n!=4224:break
    s=io.read_json(ROOT/'smoke/512.json')
    if s['status']!='passed':raise RuntimeError('No initial identity or usable gradient evidence')


def execution_plan(bundle,cfg):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(io.SNAPSHOT),local_files_only=True,trust_remote_code=False)
    common=io.runtime_common()
    def length(row,key):
        p=tok(tok.apply_chat_template([dict(role='user',content=common.math_prompt(row['sample']['question']))],tokenize=False,
          add_generation_prompt=True,enable_thinking=True),add_special_tokens=False)['input_ids']
        if io.digest(p)!=row['prompt_hash']:raise ValueError('Archived prompt identity mismatch before selection')
        return len(p)+len(row[key])
    ss={n:io.read_json(p) for n in WINDOWS if (p:=ROOT/'smoke'/f'{n}.json').exists()}
    long=max((s for n,s in ss.items() if n>=4224 and s['status']=='passed'),key=lambda s:s['total_tokens'],default={})
    use_dpo=bool(long)
    sftcaps=[n for n in WINDOWS if n<4224 and ss.get(n,{}).get('status')=='passed']
    if not sftcaps:raise ValueError('No safe SFT length')
    def eligible(cap,need_rejected):
        return {k:[i for i,row in enumerate(bundle[k]) if length(row,'positive')<=cap and (not need_rejected or length(row,'negative')<=cap)] for k in ('train','val')}
    cap=long['total_tokens'] if use_dpo else max(sftcaps);rooms=eligible(cap,use_dpo)
    if use_dpo and (len(rooms['train'])<4 or not rooms['val']):
        use_dpo=False;cap=max(sftcaps);rooms=eligible(cap,False)
    est_sft=1.6*max(ss[m]['seconds']/m for m in sftcaps)*cap+20
    est_dpo=(1.65*long['seconds']+20) if use_dpo else None
    est_ref=(.50*est_dpo) if use_dpo else .50*est_sft
    # Reserve ~2 h for history dev and do not allocate all remaining time to P1.
    training_budget=max(0,min(.65*left(),left()-7200))
    valves=rooms['val'][:4]
    step=est_sft+(est_dpo+est_ref if use_dpo else 0)
    n=max(0,min(24,len(rooms['train']),int((training_budget-4*len(valves)*est_ref)/step)))
    if n<4 or not valves:raise RuntimeError('Cannot plan >=4 verified pairs and independent validation within safe envelope')
    order=rooms['train'][:n];random.Random(SEED).shuffle(order)
    def counts(k,items):return dict(n=len(items),ids=[bundle[k][i]['sample']['sample_id'] for i in items],
           chosen_total=[length(bundle[k][i],'positive') for i in items],rejected_total=[length(bundle[k][i],'negative') for i in items])
    return dict(run_id=io.digest(cfg),train=order,val=valves,selected_data={'train':counts('train',order),'val':counts('val',valves)},
           methods=['sft','dpo'] if use_dpo else ['sft'],dpo_omission=None if use_dpo else f'No independently validated complete-pair subset within safe DPO envelope; longest passed {long.get("total_tokens",0)} tokens',
           max_total_tokens=cap,estimate=dict(sft=est_sft,dpo=est_dpo,reference=est_ref),training_budget_seconds=training_budget)


def gate(dev):
    b=dev['arms']['clc'];bc=b['counts']; hits=[]; reasons={}
    for a,x in dev['arms'].items():
        if a=='clc':continue
        k=x['counts']; reason=[]
        if x['failed'] or b['failed']:reason.append('incomplete_execution')
        if k['primary']<bc['primary']:reason.append('fewer_strict_successes')
        if k['explicit_wrong_with_eos']>bc['explicit_wrong_with_eos']:reason.append('more_wrong_eos')
        if k['primary']==bc['primary'] and x['lengths'].get('mean',math.inf)>.9*b['lengths']['mean']:reason.append('tie_without_10pct_shorter')
        reasons[a]=reason
        if not reason:hits.append((a,k['primary'],k['explicit_wrong_with_eos'],x['lengths']['mean']))
    return dict(selected=min(hits,key=lambda x:(-x[1],x[2],x[3],x[0]!='sft'))[0] if hits else None,reasons=reasons)


def training_summary(ex,methods):
    text='# LSWE V1 · 训练\n\n'
    text+=f"实际选择：{len(ex['train'])} 个训练、{len(ex['val'])} 个独立验证；安全总长 {ex['max_total_tokens']}。标准 CE / DPO β=0.1；相同 chosen。\n\n"
    for a in methods:
        f=ROOT/'training'/a/'weights.json'; q=io.read_json(f);hist=q['history']
        strengths=q['alpha']; biggest=max(abs(x-6) for x in strengths); near=sum(min(x-4,8-x)<.1 for x in strengths)
        touched=sum(x['bf16_numeric_changes'] for x in q['audit'].values())
        text+=f'- {a}: α `'+str([round(x,5) for x in strengths])+f'`；{len(hist)} 步，梯度范数 {min(x["grad_norm"] for x in hist):.5g}–{max(x["grad_norm"] for x in hist):.5g}，最大 |Δα| {biggest:.5g}，距边界 0.1 内 {near}/8，合并后 BF16 实际数值变化 {touched}。\n'
        for k in ('before','after'):
            rs=io.read_json(f.parent/f'{k}.json')['rows'];text+=f'  - {k} validation loss: {sum(r["loss"] for r in rs)/len(rs):.6g}'
            if a=='dpo':
                text+=f'; preference {sum(r["preference_correct"] for r in rs)}/{len(rs)}, chosen logp 较参考下降 {sum(r["chosen_logp_dropped"] for r in rs)}/{len(rs)}'
                text+=f'，偏好正确但 chosen logp 下降 {sum(r["preference_correct"] and r["chosen_logp_dropped"] for r in rs)}/{len(rs)}'
            text+='。\n'
    if ex['dpo_omission']:text+='\nDPO 未运行：'+ex['dpo_omission']+'。\n'
    for a in ex['methods']:
        f=ROOT/'training'/a/'failed.json'
        if f.exists():text+=f'\n{a} 未完成（不参加开发筛选）：'+io.read_json(f)['reason']+'。\n'
    return text


def markdown(dev,hold,decision,reason):
    text='# LSWE V1 · 历史开发与条件式新留出\n\n'
    for name,res in (('历史开发（已暴露）',dev),('24 题新留出',hold)):
        if res is None:continue
        text+='## '+name+'\n\n| 模型 | 严格成功 | 自主 close | 错误EOS | 触顶 | 均值/中位 tokens | 有效 tok/s |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for a,x in res['arms'].items():
            z=x['lengths']; k=x['counts']; line=[a,f'{k["primary"]}/{x["n"]}',k['valid_close'],k['explicit_wrong_with_eos'],k['limit_hit'],
                f'{z["mean"]:.1f}/{z["median"]:.1f}' if z['n'] else '—',f'{x["performance"]["effective_tokens_per_second"]:.2f}'];text+='| '+' | '.join(map(str,line))+' |\n'
        text+='\n配对差与 95% 点态 bootstrap 区间见对应 JSON，不能据小样本作泛化判断。\n\n'
    return text+f'筛选：{decision["selected"] or "无候选"}。{reason}\n'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('smoke','start','resume','worker'));p.add_argument('args',nargs='*');a=p.parse_args()
    bundle=io.read_json(ROOT/'frozen.json');f=ROOT/'configuration.json'
    if a.action=='worker':
        if a.args[0]=='smoke':smoke(int(a.args[1]),bundle);return
        cfg=io.read_json(f);ex=io.read_json(ROOT/'execution_plan.json')
        if a.args[0]=='train':training(a.args[1],cfg,bundle,ex)
        elif a.args[0]=='eval':eval_batch(a.args[1],a.args[2],int(a.args[3]),cfg,bundle)
        else:p.error('Invalid worker')
        return
    fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);cfg,seal=config()
        if a.action=='smoke':probe(fd);return
        if (ROOT/'complete.json').exists() or f.exists()!=(a.action=='resume'):raise ValueError('Invalid start/resume phase')
        io.immutable_json(f,cfg)
        x=ROOT/'execution_plan.json'
        if x.exists():ex=io.read_json(x)
        else:ex=execution_plan(bundle,cfg);io.publish(x,ex)
        if ex['run_id']!=io.digest(cfg):raise ValueError('Execution plan identity mismatch')
        print('RUN',io.digest(cfg),'methods',ex['methods'],'n',len(ex['train']),len(ex['val']),flush=True)
        trained=[]
        def worker(*cmd,limit):seal();monitored(cmd,fd,limit);seal()
        for method in ex['methods']:
            done=ROOT/'training'/method/'weights.json';fail=done.with_name('failed.json')
            if not done.exists() and not fail.exists():
                try:worker('train',method,limit=max(1600,ex['training_budget_seconds']))
                except RuntimeError as err:
                    # Resource/technical failure terminates this branch; never change sequence loss or shorten data.
                    io.immutable_json(fail,dict(run_id=io.digest(cfg),reason=str(err)))
            if done.exists():trained.append(method)
        rep.publish_idempotent(ROOT,[('TRAINING_SUMMARY.md',training_summary(ex,trained))])
        if not trained:raise RuntimeError('No branch completed; see durable failure records')
        plan=io.read_json(aa.ROOT/'plan.json');_,samples=aa.source()
        prior_durations=[io.read_json(v3.batch_path(v3.ROOT,'on','clc',j))['data']['performance']['end_to_end_seconds'] for j in plan['dev_starts']]
        estimate=max(720,1.35*max(prior_durations)+50)
        for j in plan['dev_starts']:
            for method in trained:
                if not (ROOT/'generation/dev'/f'{j:03}-{method}.json').exists():
                    check_time(estimate);worker('eval','dev',method,j,limit=1920)
        dev=aggregate('dev',['clc',*trained],cfg,bundle); counts=dev['arms']['clc']['counts']
        if (counts['primary'],counts['valid_close'],counts['explicit_wrong_with_eos'])!=(7,8,1):raise ValueError('Historical control checksum did not match expected dev result')
        io.immutable_json(ROOT/'development.json',dev);decision=gate(dev);io.immutable_json(ROOT/'selection.json',decision)
        selected=decision['selected'];hold=None;why='未达到门槛，不启动新留出。'
        if selected:
            arms=['clc',selected];remaining=sum(not (ROOT/'generation/holdout'/f'{j:03}-{m}.json').exists() for j in range(0,24,4) for m in arms)
            if remaining and left()<remaining*estimate+300:
                why='候选合格，但按剩余时间保护不启动或继续新留出。'
            else:
                for j in range(0,24,4):
                    for m in arms:
                        if not (ROOT/'generation/holdout'/f'{j:03}-{m}.json').exists():check_time(estimate);worker('eval','holdout',m,j,limit=1920)
                hold=aggregate('holdout',arms,cfg,bundle);io.immutable_json(ROOT/'holdout.json',hold);why='完成新留出配对。'
        rep.publish_idempotent(ROOT,[('SUMMARY.md',markdown(dev,hold,decision,why))])
        io.immutable_json(ROOT/'complete.json',dict(run_id=io.digest(cfg),selected=selected,holdout_committed=hold is not None,disposition=why))
    finally:os.close(fd)


if __name__=='__main__':main()