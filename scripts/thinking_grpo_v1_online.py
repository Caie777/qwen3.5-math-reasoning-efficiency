"""Single-model, per-group transactional online GRPO training."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import random
import resource
import time

from scripts import thinking_grpo_v1_core as c

m,io=c.m,c.io
INTERVAL=32


def archive_path(root,cursor):return root/'checkpoints'/f'group-{cursor:03}.pt'


def journal_path(root,cursor):return root/'journal'/f'slot-{cursor%2}.pt'


def load_state(t,root,run):
    slots=[p for p in (journal_path(root,0),journal_path(root,1)) if p.exists()]
    milestones=sorted((root/'checkpoints').glob('group-*.pt'))
    choices=slots+milestones[-1:]
    if not choices:return None
    states=[]
    for path in choices:
        s=t.load(path,map_location='cpu',weights_only=True)
        n=s['cursor']; group=s['receipt']
        if (s['run_id']!=run or not 0<=s['policy_version']<=n<=512 or
            (n==0)!=(group is None) or (group is not None and
             (group['index']!=n-1 or group['run_id']!=run or group['policy_next']!=s['policy_version'] or
              group['adapter_next_hash']!=s['adapter_hash'])) or
            c.tensor_hash(s['adapter'].items(),t)!=s['adapter_hash']):
            raise ValueError(f'Invalid checkpoint {path}')
        states.append((path,s))
    source,state=max(states,key=lambda q:q[1]['cursor'])
    for _, candidate in states:
        if candidate['cursor']==state['cursor'] and (candidate['adapter_hash']!=state['adapter_hash'] or candidate['receipt']!=state['receipt']):
            raise ValueError('Multiple conflicting commits for the same cursor')
    return source,state


def export_commit(root,source,state):
    n=state['cursor']
    if n:
        io.immutable_json(root/'groups'/f'{n-1:03}.json',state['receipt'])
    if n%INTERVAL==0:
        dst=archive_path(root,n); dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():
            if not os.path.samefile(source,dst) and m.hash_file(source)!=m.hash_file(dst):raise ValueError('Archived checkpoint conflict')
        else:
            # Future journal slots are replaced, never modified in place; the archive keeps its inode.
            os.link(source,dst); fd=os.open(dst.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(fd)
            finally:os.close(fd)


def verify_history(root,state):
    n=state['cursor']; previous=None;version=0
    got={p.name for p in (root/'groups').glob('*.json')}
    if got!={f'{i:03}.json' for i in range(n)}:raise ValueError('Group receipts do not agree with committed cursor')
    for i in range(n):
        g=io.read_json(root/'groups'/f'{i:03}.json')
        if (g['index']!=i or g['run_id']!=state['run_id'] or g['policy']!=version or
            (previous is not None and previous!=g['adapter_hash']) or
            g['policy_next']!=version+int(g['updated'])):raise ValueError(f'Broken online lineage at group {i}')
        version=g['policy_next'];previous=g['adapter_next_hash']
    if n and (previous!=state['adapter_hash'] or version!=state['policy_version']):raise ValueError('Last receipt and committed policy differ')


def commit(root,t,s):
    path=journal_path(root,s['cursor']);m.save(t,path,s);export_commit(root,path,s)


@contextmanager
def decode(e):
    """One model only. Materialize exact FP32 for autoregressive decoding; restore packed backing before the graph."""
    t=e.t; restored=[]; release=m.low.v.release
    e.e.model.eval()
    try:
        with t.no_grad():
            for lin in e.body.layers.modules():
                if type(lin) is t.nn.Linear and lin.weight.dtype==t.bfloat16:
                    frozen=lin.weight.data
                    restored.append((lin.weight,frozen));lin.weight.data=frozen.float()
        # Trainer's layer trim hooks are useful for long backward, not for every generated token.
        m.low.v.release=lambda *_a,**_kw:None
        yield
    finally:
        m.low.v.release=release
        with t.no_grad():
            for weight,frozen in restored:weight.data=frozen
        release(True)


def seq_gradient(e,row,adv,old,ref):
    t=e.t; targets=t.tensor(row['reply'],dtype=t.long); h=e.hidden(row,True); n=len(targets)
    old=t.tensor(old);ref=t.tensor(ref); grad=t.empty_like(h); out=[]; lp=[]
    tile=e.profile['tile']
    for start in range(0,n,tile):
        sl=slice(start,start+tile);x=h[sl].detach().requires_grad_(True)
        q=-t.nn.functional.cross_entropy(e.head(x).float()/c.TEMP,targets[sl],reduction='none')
        term,r,k=c.objective(q,old[sl],ref[sl],adv)
        loss=term.sum()/(c.GROUP*n); grad[sl]=t.autograd.grad(loss,x)[0]
        with t.no_grad():
            if not t.isfinite(term).all() or not t.isfinite(grad[sl]).all():raise ValueError('Non-finite GRPO term or gradient')
            lp.extend(q.tolist())
            lo=1-c.CLIP;hi=1+c.CLIP
            out.append(dict(policy=float((term-c.BETA*k).sum()),kl=float(k.sum()),ratio=float(r.sum()),
                low=float(r.min()),high=float(r.max()),clip=int(((r<lo)|(r>hi)).sum()),
                effective=int((((r>hi)&(adv>0))|((r<lo)&(adv<0))).sum())))
    consistency=c.drift(lp,old.tolist());h.backward(grad)
    mean=lambda key:math.fsum(x[key] for x in out)/n
    return dict(policy_loss=mean('policy'),kl=mean('kl'),ratio_mean=mean('ratio'),ratio_min=min(x['low'] for x in out),
                ratio_max=max(x['high'] for x in out),clip_fraction=mean('clip'),effective_clip_fraction=mean('effective'),
                consistency=consistency)


def update(e,reference,policy,opt,sample,trajectories,av):
    t=e.t; initial_hash=c.tensor_hash(reference.items(),t)
    started=time.perf_counter();m.restore(t,e.params,reference)
    rows=[dict(prompt=sample['prompt'],reply=r['reply']) for r in trajectories]
    lp=[]
    for row in rows:lp.append(c.readout(e,row)[0]);m.low.v.release(True)
    ref_seconds=time.perf_counter()-started
    m.restore(t,e.params,policy);opt.zero_grad(set_to_none=True)
    started=time.perf_counter(); stats=[]
    for a,row,r,ref in zip(av,rows,trajectories,lp):
        stats.append(seq_gradient(e,row,a,r['old_logps'],ref));m.low.v.release(True)
    grad,_,_=e.grad()
    if any(x.grad is not None for x in e.e.model.parameters() if not x.requires_grad):raise ValueError('Frozen gradient')
    opt.step(); adapter=e.adapter();opt.zero_grad(set_to_none=True)
    change=max(float((v-policy[k]).abs().max()) for k,v in adapter.items())
    if not 0<change<1 or any(not x.isfinite().all() for x in adapter.values()):raise ValueError('Non-finite or unchanged GRPO adapter')
    if c.tensor_hash(reference.items(),t)!=initial_hash:raise ValueError('Reference mutated')
    metrics={key:math.fsum(x[key] for x in stats)/c.GROUP for key in ('policy_loss','kl','ratio_mean','clip_fraction','effective_clip_fraction')}
    return adapter,dict(**metrics,loss=metrics['policy_loss']+c.BETA*metrics['kl'],ratio_min=min(x['ratio_min'] for x in stats),
        ratio_max=max(x['ratio_max'] for x in stats),gradient_norm=grad,max_parameter_change=change,reference_seconds=ref_seconds,
        update_seconds=time.perf_counter()-started,by_completion=stats)


def take_telemetry(path,begin,end):
    import json
    rows=[]
    if path.exists():
        with path.open('rb') as handle:
            handle.seek(begin)
            for line in handle:
                if not line.endswith(b'\n'):break
                try:q=json.loads(line)
                except ValueError:continue
                if q['unix']<=end:rows.append(q)
    return dict(windows_commit_min_bytes=min((r['windows_commit'] for r in rows),default=None),
                wsl_available_min_bytes=min((r['wsl_available'] for r in rows),default=None),
                sampled_peak_rss_bytes=max((r['rss'] for r in rows),default=None),samples=len(rows))


def rollout_group(out,cfg,sample,index,policy_version,policy_hash,e):
    run=io.digest(cfg); result=[]; records=[]
    for j in range(c.GROUP):
        f=out/'rollouts'/f'{index:03}'/f'{j}.json';seed=cfg['seed']+index*c.GROUP+j
        identity=dict(run_id=run,index=index,slot=j,sample_id=sample['sample_id'],policy_version=policy_version,
                      adapter_hash=policy_hash,prompt_hash=io.digest(sample['prompt']),seed=seed)
        if f.exists():q=io.read_json(f)
        else:
            r=c.generate(e.e,sample,seed);q=dict(identity=identity,digest=io.digest(r),trajectory=r);io.publish(f,q)
        r=q['trajectory'];n=r['tokens']; eos=e.e.tok.eos_token_id
        if (q['identity']!=identity or q['digest']!=io.digest(r) or r['seed']!=seed or
            not 0<n==len(r['reply'])==len(r['old_logps'])<=c.CAP or eos in r['reply'][:-1] or
            r['eos']!=(r['reply'][-1]==eos) or r['cap']!=(n==c.CAP) or not (r['eos'] or r['cap']) or
            type(r['reward']) is not int or r['reward'] not in (0,1)):
            raise ValueError(f'Invalid or wrong-policy partial rollout {f}')
        result.append(r); records.append(dict(slot=j,path=str(f.relative_to(out)),digest=q['digest'],reward=r['reward'],
                                               tokens=n,prediction=r['explicit_prediction'],autonomous_close=r['autonomous_close'],
                                               wrong_eos=r['wrong_eos'],cap=r['cap'],seconds=r['seconds']))
    return result,records


def block_summary(out,end,run):
    if not end or end%INTERVAL:raise ValueError('Not a milestone')
    rows=[io.read_json(out/'groups'/f'{i:03}.json') for i in range(end-INTERVAL,end)];up=[q for q in rows if q['updated']]
    if not all(q['run_id']==run for q in rows):raise ValueError('Wrong training run')
    vals=[q['resources']['windows_commit_min_bytes'] for q in rows if q['resources']['windows_commit_min_bytes'] is not None]
    q=dict(run_id=run,start=end-INTERVAL,stop=end,updates=len(up),policy_next=rows[-1]['policy_next'],
        trajectories=INTERVAL*c.GROUP,pass_at_4=sum(r['pass_at_4'] for r in rows)/INTERVAL,
        reward_mean=math.fsum(r['reward_mean'] for r in rows)/INTERVAL,
        zero_reward_variance=INTERVAL-len(up),tokens=sum(x['tokens'] for r in rows for x in r['rollouts']),
        generation_seconds=math.fsum(r['generation_seconds'] for r in rows),
        update_seconds=math.fsum(r['optimization']['update_seconds'] for r in up),
        reference_seconds=math.fsum(r['optimization']['reference_seconds'] for r in up),
        peak_rss_bytes=max(r['rss_hwm_bytes'] for r in rows),min_windows_commit_bytes=min(vals,default=None),
        updated_mean={k:math.fsum(r['optimization'][k] for r in up)/len(up) if up else None
                      for k in ('policy_loss','kl','ratio_mean','clip_fraction','effective_clip_fraction','gradient_norm','max_parameter_change')})
    io.immutable_json(out/'blocks'/f'{end:03}.json',q);return q


def train(out,cfg,bundle,initial_file,telemetry):
    e=m.Trainer(cfg['profile']);t=e.t;run=io.digest(cfg);root=out
    ref=t.load(initial_file,map_location='cpu',weights_only=True); ref_hash=c.tensor_hash(ref.items(),t)
    frozen=[(k,v) for k,v in e.e.model.named_parameters() if not v.requires_grad]
    frozen_hash=c.tensor_hash(frozen,t)
    if ref_hash!=cfg['pilot_reference_hash'] or frozen_hash!=cfg['pilot_frozen_hash'] or sum(v.numel() for v in e.params.values())!=847872:
        raise ValueError('Shared frozen model or reference differs from the successful pilot')
    opt=t.optim.AdamW(e.params.values(),lr=c.LR,weight_decay=0.)
    def state(cursor,version,adapter,q,adapter_hash):
        return dict(run_id=run,cursor=cursor,policy_version=version,adapter=adapter,adapter_hash=adapter_hash,
            optimizer=opt.state_dict(),torch_rng=t.get_rng_state(),python_rng=random.getstate(),receipt=q,
            reference_hash=ref_hash,frozen_hash=frozen_hash)
    recovered=load_state(t,root,run)
    if recovered:
        source,s=recovered
        if (s['reference_hash'],s['frozen_hash'])!=(ref_hash,frozen_hash):raise ValueError('Checkpoint base/ref identity')
        m.restore(t,e.params,s['adapter']);opt.load_state_dict(s['optimizer']);t.set_rng_state(s['torch_rng']);random.setstate(s['python_rng'])
        export_commit(root,source,s);verify_history(root,s)
    else:
        if (root/'groups').exists() or (root/'rollouts').exists():raise ValueError('Missing commit journal for existing work')
        random.seed(cfg['seed']);t.manual_seed(cfg['seed'])
        m.restore(t,e.params,ref);s=state(0,0,e.adapter(),None,ref_hash);commit(root,t,s)
    start=s['cursor'];version=s['policy_version'];adapter_hash=s['adapter_hash'];del s,recovered
    for end in range(INTERVAL,start+1,INTERVAL):
        if not (out/'blocks'/f'{end:03}.json').exists():block_summary(out,end,run)
    print('ONLINE_WORKER_READY',start,version,run,flush=True)
    telemetry=Path(telemetry)
    for i in range(start,len(bundle['rows'])):
        row=bundle['rows'][i]; begun=time.perf_counter(); offset=telemetry.stat().st_size if telemetry.exists() else 0
        policy=e.adapter()
        if c.tensor_hash(policy.items(),t)!=adapter_hash:raise ValueError('Live policy does not match committed state')
        with decode(e):trajectories,records=rollout_group(out,cfg,row,i,version,adapter_hash,e)
        rr=[x['reward'] for x in trajectories];mean=sum(rr)/c.GROUP; av=c.advantages(rr)
        next_adapter=policy; metrics=None
        if av is not None:next_adapter,metrics=update(e,ref,policy,opt,row,trajectories,av)
        nh=c.tensor_hash(next_adapter.items(),t); newversion=version+int(av is not None)
        if (i+1)%INTERVAL==0 and (c.tensor_hash(frozen,t)!=frozen_hash or m.hash_file(initial_file)!=cfg['sft_adapter_sha256']):
            raise ValueError('Frozen weights changed before milestone')
        q=dict(run_id=run,index=i,sample_id=row['sample_id'],policy=version,policy_next=newversion,adapter_hash=adapter_hash,
            adapter_next_hash=nh,rollouts=records,reward_mean=mean,pass_at_4=bool(sum(rr)),reward_variance=math.fsum((r-mean)**2 for r in rr)/c.GROUP,
            advantages=av,updated=av is not None,optimization=metrics,generation_seconds=math.fsum(x['seconds'] for x in trajectories),
            attempt_wall_seconds=time.perf_counter()-begun,rss_hwm_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            resources=take_telemetry(telemetry,offset,time.time()))
        commit(root,t,state(i+1,newversion,next_adapter,q,nh));version=newversion;adapter_hash=nh
        if (i+1)%INTERVAL==0:block_summary(out,i+1,run)
        print('GROUP_COMMITTED',i+1,version,'reward',mean,'updated',av is not None,flush=True)
    final=root/'final_adapter.pt'; artifact=e.adapter()
    if final.exists():
        saved=t.load(final,map_location='cpu',weights_only=True)
        if c.tensor_hash(saved.items(),t)!=adapter_hash:raise ValueError('Final adapter mismatch')
    else:m.save(t,final,artifact)
    io.immutable_json(root/'training_complete.json',dict(run_id=run,cursor=len(bundle['rows']),policy_version=version,
        final_adapter_sha256=m.hash_file(final),final_adapter_tensor_hash=adapter_hash,reference_hash=ref_hash,epoch=1))
