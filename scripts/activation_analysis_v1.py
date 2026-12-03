"""Activation Analysis V1: pinned V3 replay, local sparse edits, and a grouped development comparison."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import tempfile
import time

from scripts import run_weight_edit_v3 as v3
from scripts import report_weight_edit_v2 as reporting
from scripts import report_weight_edit_v1 as score_report
from scripts import weight_edit_clc as clc

store = v3.io
ROOT = v3.ROOT.with_name('activation_analysis_v1')
SOURCE = v3.ROOT
SEED, L, THREADS, BATCH, CAP = 3407, 64, 12, 4, 4096
CLOSE, EOS = 248069, v3.EOS
LAYERS, K, ALPHA = (15,19), 64, 6.
ARMS = ('base','clc','self','correct')
STATES = ('F','R','C','C+','C-')


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def first_repeat(ids, length=L):
    seen = {}
    for i in range(len(ids)-length+1):
        key=tuple(ids[i:i+length]); j=seen.setdefault(key,i)
        if i-j>=length: return j,i
    return None


def windows(base, edited):
    jobs, reasons = [], {}
    if base['error'] or base['result']['parse_error']:
        reasons['FR']='base_failed_or_layout_invalid'
    else:
        hit=first_repeat(base['result']['thinking_ids'])
        if hit is None: reasons['FR']='no_nonoverlapping_64_repeat'
        else: jobs.append(dict(source='base',windows=[['F',hit[0],hit[0]+L],['R',hit[1],hit[1]+L]]))
    for arm,row in (('base',base),('clc',edited)):
        if row['error'] or not row['result']['valid_close'] or row['result']['parse_error']:
            reasons[f'C_{arm}']='invalid_or_no_close'; continue
        r,m=row['result'],row['metrics']; ids=r['raw_generated_ids']
        close=m['close_positions'][0]-1
        if close<L: reasons[f'C_{arm}']='fewer_than_64_generated_thinking_tokens'; continue
        if ids[close]!=CLOSE or close!=len(r['thinking_ids']) or m['forced_close']:
            raise ValueError('Unexpected generated close coordinate')
        ws=[['C',close-L,close]]
        if m['natural_eos']:
            if m['primary']: ws.append(['C+',close-L,close])
            elif m['explicit_prediction'] is not None and not m['explicit_correct']:ws.append(['C-',close-L,close])
        jobs.append(dict(source=arm,windows=ws))
        break
    return jobs,reasons


def archived(cfg, samples, index, arm):
    row=v3.v2.existing(SOURCE,cfg,'on',index,arm,samples[index]); receipt=store.read_json(v3.v2.record_path(SOURCE,'on',index,'pair'))
    if row is None or receipt['arms'][arm]!=store.digest(row) or receipt['run_id']!=store.digest(cfg):
        raise ValueError('V3 paired record seal failed')
    return row


def source():
    cfg=store.read_json(SOURCE/'configuration.json'); run=store.digest(cfg)
    sel=store.read_json(SOURCE/'selection.json'); complete=store.read_json(SOURCE/'complete.json'); rt=store.read_json(SOURCE/'on/runtime.json')
    if (any(x['run_id']!=run for x in (sel,complete,rt)) or sel['selected']!=[BATCH,THREADS] or complete['selected']!=sel['selected']
        or complete['status']!='complete' or rt['paired_questions']!=96 or rt['cap']!=CAP or cfg['caps']['on']!=CAP
        or cfg['protocol']!='static left-padded cache batches; strict V2 scoring; shared selected config; no V2 pooling'):
        raise ValueError('V3 controls require complete matching batch/threads/protocol')
    path=SOURCE/'frozen.json'; samples=store.read_json(path)['on']
    if len(samples)!=96 or len({s['sample_id'] for s in samples})!=96 or sha(path)!=cfg['frozen_sha256']:raise ValueError('V3 frozen identity mismatch')
    return cfg,samples


def make_plan():
    cfg,samples=source()
    starts=sorted(random.Random(SEED).sample(list(range(0,96,BATCH)),4)); dev=[i for j in starts for i in range(j,j+BATCH)]
    cal=[i for i in range(96) if i not in dev]
    for j in starts:
        for arm in ('base','clc'):
            receipt=store.read_json(v3.batch_path(SOURCE,'on',arm,j)); ids=receipt['identity']; data=receipt['data']
            if (receipt['digest']!=store.digest(data) or ids!=dict(run_id=store.digest(cfg),label='on',mode='on',arm=arm,start=j,
                stop=j+BATCH,cap=CAP,batch=BATCH,threads=THREADS,sample_digest=store.digest(samples[j:j+BATCH])) or
                [store.digest(r) for r in data['rows']]!=[store.digest(archived(cfg,samples,i,arm)) for i in range(j,j+BATCH)]):
                raise ValueError('Controls require the exact V3 batch cohort and order')
    per={}; counts=Counter(); origin=Counter(); rejected=Counter(); positions=defaultdict(list)
    for i in cal:
        base,edited=(archived(cfg,samples,i,a) for a in ('base','clc'))
        jobs,reasons=windows(base,edited)
        for j in jobs:
            row=base if j['source']=='base' else edited
            j['row_digest']=store.digest(row)
            for label,lo,hi in j['windows']:
                counts[label]+=1; origin[f'{label}:{j["source"]}']+=1; positions[label].append([lo,hi])
        rejected.update(reasons.values())
        per[str(i)]=dict(sample_id=samples[i]['sample_id'],jobs=jobs,exclusions=reasons)
    if any(counts[g]==0 for g in ('F','R','C','C+')):raise ValueError('Missing required window family')
    return dict(source_run_id=store.digest(cfg),source_frozen_sha256=cfg['frozen_sha256'],seed=SEED,window=L,cal=cal,dev=dev,dev_starts=starts,
                calibration_ids=[samples[i]['sample_id'] for i in cal],dev_ids=[samples[i]['sample_id'] for i in dev],
                calibration=per,counts=dict(counts),coverage_questions=dict(counts),origin=dict(origin),exclusions=dict(rejected),positions=dict(positions))


def config(root,plan):
    previous,_=source()
    assets=dict(runner=Path(__file__),v3=Path(v3.__file__),v2=Path(v3.v2.__file__),model=store.SNAPSHOT,parser=store.PARSER,
        legacy_common=store.COMMON,legacy_extractor=store.EXTRACTOR,evaluator=Path(store.__file__),score=Path(v3.scoring.__file__),
        reporter=Path(reporting.__file__),reporter_v1=Path(score_report.__file__),base_formula=Path(clc.__file__),
        author_patch=v3.PATCH,protocol=root/'PROTOCOL.md',plan=root/'plan.json',review_sources=root/'source')
    hashes,seal=store.inventory(assets)
    for k in ('model','parser','legacy_common','legacy_extractor','evaluator','score','v2'):
        if hashes[k]!=previous['hashes'][k]:raise ValueError(f'Different V3 {k}')
    if (hashes['v3']!=previous['hashes']['runner'] or hashes['base_formula']!=previous['hashes']['edit']
        or hashes['author_patch']!=previous['hashes']['patch']):
        raise ValueError('Different V3 generation/edit source or author patch')
    versions={p:importlib.metadata.version(p) for p in previous['versions']}
    if versions!=previous['versions'] or len(os.sched_getaffinity(0))<THREADS:raise ValueError('Runtime/CPU differs from V3')
    return dict(plan_digest=store.digest(plan),hashes=hashes,software=versions,threads=THREADS,batch=BATCH,cap=CAP,source_run_id=plan['source_run_id']),seal


def atomic_npz(path, **arrays):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        df=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(df)
        finally: os.close(df)
    finally: os.unlink(tmp)


class Replay:
    def __init__(self):
        self.engine=v3.Engine('base',THREADS)
        m=self.engine.model
        target=next((x for x in (m.model,getattr(m.model,'language_model',None)) if x is not None and hasattr(x,'layers')),None)
        if target is None or len(target.layers)!=24:raise ValueError('Unexpected Qwen text layout')
        self.text=target

    def replay(self,sample,row,windows,check=False):
        import numpy as np
        e=self.engine;t=e.torch; tok=e.tok
        chat=tok.apply_chat_template([dict(role='user',content=e.common.math_prompt(sample['question']))],tokenize=False,
                                   add_generation_prompt=True,enable_thinking=True)
        p=tok(chat,add_special_tokens=False)['input_ids']
        if store.digest(p)!=row['prompt_ids_sha256']:raise ValueError('Reconstructed prompt not identical to archive')
        end=max(hi for label,lo,hi in windows); raw=row['result']['raw_generated_ids']; o=len(p)
        if end>len(raw) or any(hi-lo!=L or lo<0 for _,lo,hi in windows):raise ValueError('Invalid replay window')
        ids=t.tensor([p+raw[:end]],dtype=t.long); idx=t.tensor(sorted({o+hi-1 for _,_,hi in windows}),dtype=t.long)
        stamped=time.perf_counter(); outputs={k:{} for k in ('h','a','y')}
        def guard():
            available,_,_=e.resource()
            if available<1536*1024**2 or time.perf_counter()-stamped>900:raise MemoryError('Replay memory/time guard')
        def record(kind,layer,x):
            if layer in outputs[kind]:raise ValueError('Hook fired twice')
            outputs[kind][layer]=np.stack([x[0,o+lo:o+hi].float().mean(0).numpy() for _,lo,hi in windows])
        hooks=[]
        def block(layer):
            def collect(_m,_i,result):
                guard()
                if layer<23:record('h',layer,result[0] if isinstance(result,tuple) else result)
            return collect
        def proj(layer):
            def collect(_m,inp,out):
                record('a',layer,inp[0]);record('y',layer,out)
            return collect
        def last(_m,_i,out):record('h',23,out)
        try:
            for i,l in enumerate(self.text.layers):
                hooks.extend((l.register_forward_hook(block(i)),l.mlp.down_proj.register_forward_hook(proj(i))))
            hooks.append(self.text.norm.register_forward_hook(last))
            guard()
            with e.common.MemoryMonitor() as mm, t.inference_mode():
                out=e.model(input_ids=ids,use_cache=False,logits_to_keep=idx,output_hidden_states=check,return_dict=True)
                if out.logits.shape[:2]!=(1,len(idx)):raise ValueError('Unexpected logits materialization')
                logit=out.logits[0].float(); denom=t.logsumexp(logit,dim=-1)
                chosen=logit[:,[CLOSE,EOS]]; probs=(chosen-denom[:,None]).exp()
                lookup={int(pos):i for i,pos in enumerate(idx)}
                endpoints=[lookup[o+hi-1] for _,_,hi in windows]
                zz=chosen[endpoints].numpy(); pp=probs[endpoints].numpy()
                if check:
                    if len(out.hidden_states)!=25:raise ValueError('Unexpected hidden state tuple')
                    for layer in range(24):
                        h=np.stack([out.hidden_states[layer+1][0,o+lo:o+hi].float().mean(0).numpy() for _,lo,hi in windows])
                        np.testing.assert_allclose(h,outputs['h'][layer],rtol=1e-6,atol=1e-6)
            guard()
        finally:
            for handle in hooks:handle.remove()
        arrays={k:np.stack([by_layer[l] for l in range(24)],axis=1) for k,by_layer in outputs.items()}
        arrays.update(logits=zz,probabilities=pp)
        if arrays['a'].shape!=(len(windows),24,3584) or any(arrays[k].shape!=(len(windows),24,1024) for k in ('h','y')) or not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError('Nonfinite or misaligned activation')
        return arrays,dict(seconds=time.perf_counter()-stamped,prefix_tokens=len(ids[0]), peak_rss_bytes=mm.as_dict()['sampled_peak_rss_bytes'],
                           lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def collect(root,cfg,plan,smoke=False):
    import numpy as np
    prior,samples=source(); run=store.digest(cfg); replay=None
    if smoke:
        inventory=[(i,j) for i in plan['cal'] for j in plan['calibration'][str(i)]['jobs']]
        # Short verification against output_hidden_states plus full-prefix near-worst memory check.
        def distance(item):return max(w[-1] for w in item[1]['windows'])
        shorts=min(inventory,key=distance); longest=max(inventory,key=distance)
        cases=[(shorts,True),(longest,False)]
        e=Replay(); receipts=[]
        for (i,j),check in cases:
            r=archived(prior,samples,i,j['source']); arrays,perf=e.replay(samples[i],r,j['windows'],check)
            receipts.append(dict(index=i,source=j['source'],hidden_alignment_checked=check,windows=j['windows'],**perf))
        receipt=root/'smoke.json'
        if receipt.exists():
            old_run=store.read_json(receipt)['run_id']
            if old_run!=run:os.link(receipt,root/f'smoke-{old_run[:12]}.json');receipt.unlink()
            else:raise ValueError('This sealed implementation has already passed smoke')
        store.immutable_json(receipt,dict(run_id=run,checks=receipts))
        print('SMOKE',json.dumps(receipts),flush=True);return
    for i in plan['cal']:
        dest=root/'activation'/f'{i:03}.npz'; item=plan['calibration'][str(i)]
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:
                if json.loads(str(z['metadata']))['identity']!=dict(run_id=run,index=i,item=item):raise ValueError('Activation identity mismatch')
                for k in ('h','a','y','logits','probabilities'):
                    if k in z.files and not np.isfinite(z[k]).all():raise ValueError('Corrupt checkpoint')
            continue
        rows=[]; perf=[]; labels=[]; origins=[]
        if item['jobs'] and replay is None:replay=Replay()
        for j in item['jobs']:
            r=archived(prior,samples,i,j['source'])
            if store.digest(r)!=j['row_digest']:raise ValueError('V3 source changed since freeze')
            arrays,measured=replay.replay(samples[i],r,j['windows']);rows.append(arrays);perf.append(measured)
            labels.extend(w[0] for w in j['windows']);origins.extend([j['source']]*len(j['windows']))
        attrs=dict(identity=dict(run_id=run,index=i,item=item),labels=labels,origins=origins,performance=perf)
        atomic_npz(dest,metadata=np.array(store.dump(attrs)),**({k:np.concatenate([d[k] for d in rows]) for k in rows[0]} if rows else {}))
        print('COLLECT',i,'windows',labels,'seconds',round(sum(x['seconds'] for x in perf),2),flush=True)


def stats(x):
    import numpy as np
    x=np.asarray(x)
    if not len(x):return {'n':0}
    q=np.quantile(x,[0,.25,.5,.75,1],axis=0)
    return dict(n=len(x),mean=x.mean(axis=0).tolist(),std=x.std(axis=0).tolist(),quantiles=q.tolist())


def direction(x):
    import numpy as np
    lens=np.linalg.norm(x,axis=-1)
    if np.any(~np.isfinite(lens)) or np.any(lens<=1e-12):raise ValueError('Degenerate direction')
    return x/lens[...,None],lens


def update_columns(W,u,columns):
    import numpy as np
    if len(columns)!=K or len(set(map(int,columns)))!=K or not np.isclose(np.linalg.norm(u),1.,atol=1e-8):raise ValueError('Invalid sparse edit spec')
    s=u@W[:,columns]
    return (W[:,columns]-ALPHA*np.outer(u,s)).astype(np.float32)


def hash_tensor(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def construct(root,cfg,plan):
    import numpy as np
    import torch
    from safetensors import safe_open
    run=store.digest(cfg); ar=root/'directions.npz'; receipt=root/'edit_audit.json'
    if receipt.exists():
        a=store.read_json(receipt)
        if a['run_id']!=run or a['asset_sha256']!=sha(ar):raise ValueError('Edit checkpoint invalid')
        return
    states=defaultdict(lambda:defaultdict(list)); origins=defaultdict(lambda:defaultdict(list)); index={}
    with torch.no_grad():
        for i in plan['cal']:
            p=root/'activation'/f'{i:03}.npz';index[str(i)]=sha(p)
            with np.load(p,allow_pickle=False) as f:
                meta=json.loads(str(f['metadata']))
                if meta['identity']!=dict(run_id=run,index=i,item=plan['calibration'][str(i)]):raise ValueError('Corrupt activation checkpoint')
                expected=[(w[0],j['source']) for j in plan['calibration'][str(i)]['jobs'] for w in j['windows']]
                if list(zip(meta['labels'],meta['origins']))!=expected:raise ValueError('Window assignment mismatch')
                arrays={kind:f[kind] for kind in ('h','a','y','logits','probabilities')} if expected else {}
                for kind,x in arrays.items():
                    if x.shape[0]!=len(expected) or not np.isfinite(x).all():raise ValueError('Invalid archived window values')
                for k,(label,origin) in enumerate(expected):
                    for kind,x in arrays.items():
                        states[label][kind].append(x[k]);origins[f'{label}:{origin}'][kind].append(x[k])
    if any(len(states[k]['h'])!=plan['counts'].get(k,0) for k in STATES):raise ValueError('Window total mismatch')
    mean={s:{k:np.mean(a,axis=0,dtype=np.float64) for k,a in vals.items() if a} for s,vals in states.items()}
    assets={}; methods={}; h=mean['R']['h']; da=mean['R']['a']-mean['F']['a']; audits={}
    shard=store.SNAPSHOT/clc.SHARD_NAME
    with safe_open(shard,framework='pt',device='cpu') as f:
        for method,contrast in (('crd','F'),('self','C'),('correct','C+')):
            u,norm=direction(h-mean[contrast]['h']);assets[f'{method}_u']=u
            score=[]; masks=[]; audits[method]={}
            for l in range(24):
                key=clc._checkpoint_key(l); bf=f.get_tensor(key); W=bf.float().numpy().astype(np.float64)
                if W.shape!=(1024,3584):raise ValueError('Unexpected down_proj shape')
                scores=da[l]*(W.T@u[l]); cols=np.lexsort((np.arange(len(scores)),-scores))[:K]
                if not np.isfinite(scores).all():raise ValueError('Nonfinite neuron score')
                score.append(scores); masks.append(cols)
                if method!='crd' and l in LAYERS:
                    b=bf[:,cols].contiguous(); new=torch.from_numpy(update_columns(W,u[l],cols)).to(torch.bfloat16)
                    target=bf.clone();target[:,cols]=new
                    changed=int((b!=new).sum());bit_changed=int((b.view(torch.int16)!=new.view(torch.int16)).sum())
                    if changed<=0 or not torch.isfinite(new).all():raise ValueError('Edit audit failed')
                    audits[method][str(l)]=dict(tensor=key,selected_columns=cols.tolist(),theoretical_update_rank=1,alpha=ALPHA,
                        selected_entries=int(b.numel()),pre_bf16_numeric_changes=int(np.count_nonzero(update_columns(W,u[l],cols)!=W[:,cols])),
                        post_bf16_numeric_changes=changed,post_bf16_bit_changes=bit_changed,
                        source_bf16_sha256=clc._bf16_sha(bf,torch),edited_bf16_sha256=clc._bf16_sha(target,torch),
                        payload_bf16_sha256=clc._bf16_sha(new,torch))
                    assets[f'{method}_layer_{l}_bits']=new.contiguous().view(torch.int16).numpy().copy()
            assets[f'{method}_score']=np.stack(score);assets[f'{method}_cols']=np.stack(masks)
            methods[method]=dict(contrast_norm=norm.tolist(),projections={s:{k:stats(np.einsum('nld,ld->nl',np.asarray(a),u)) for k,a in g.items() if k in ('h','y') and a}
                for s,g in {**states,**origins}.items()})
    # Open author's edit only after construction. Comparison only, never used as an input above.
    author=clc._load_spec(v3.PATCH); author_comparison={}
    for l in LAYERS:
        spec=author[clc._checkpoint_key(l)]; au,_=direction(np.asarray(spec['u'],dtype=np.float64))
        author_comparison[str(l)]={m:dict(cosine=float(assets[f'{m}_u'][l]@au),overlap=len(set(assets[f'{m}_cols'][l])&set(spec['cols']))) for m in methods}
    mutual={f'{a}:{b}':dict(cosine=(assets[f'{a}_u']*assets[f'{b}_u']).sum(axis=-1).tolist(),
        mask_overlap=[len(set(x)&set(y)) for x,y in zip(assets[f'{a}_cols'],assets[f'{b}_cols'])])
        for a,b in (('crd','self'),('crd','correct'),('self','correct'))}
    for s,vals in mean.items():
        for k,a in vals.items():assets[f'mean_{s}_{k}']=a
    if ar.exists():
        with np.load(ar,allow_pickle=False) as z:
            if set(z.files)!=set(assets) or any(not np.array_equal(z[k],v) for k,v in assets.items()):raise ValueError('Existing directions differ')
    else:atomic_npz(ar,**assets)
    store.immutable_json(receipt,dict(run_id=run,activation_checkpoint_sha256=index,asset_sha256=sha(ar),edits=audits,
        direction_statistics=methods,mutual=mutual,author_comparison=author_comparison,
        endpoint_statistics={s:{k:stats(g.get(k,[])) for k in ('logits','probabilities')} for s,g in {**states,**origins}.items()},
        cplus_minus_cminus_by_layer={k:np.linalg.norm(mean['C+'][k]-mean['C-'][k],axis=-1).tolist() for k in ('h','a','y')} if mean.get('C-') else None))
    print('CONSTRUCTED',plan['counts'],flush=True)


def apply_local(engine,root,cfg,arm):
    import numpy as np
    torch=engine.torch; edits=store.read_json(root/'edit_audit.json'); ar=root/'directions.npz'
    if edits['run_id']!=store.digest(cfg) or edits['asset_sha256']!=sha(ar):raise ValueError('Unsealed local edit')
    pending=[]
    with torch.no_grad(),np.load(ar,allow_pickle=False) as z:
        for l in LAYERS:
            _,p=clc._parameter(engine.model,l); rec=edits['edits'][arm][str(l)]; b=p.to(torch.bfloat16)
            cols=torch.tensor(rec['selected_columns'],dtype=torch.long)
            new=torch.from_numpy(z[f'{arm}_layer_{l}_bits'].copy()).view(torch.bfloat16)
            if not torch.equal(b.float(),p) or clc._bf16_sha(b,torch)!=rec['source_bf16_sha256'] or clc._bf16_sha(new,torch)!=rec['payload_bf16_sha256']:
                raise ValueError('Live Base or edit payload is not identical')
            b.index_copy_(1,cols,new)
            if clc._bf16_sha(b,torch)!=rec['edited_bf16_sha256']:raise ValueError('Full tensor edit hash mismatch')
            pending.append((p,cols,new,rec))
        for p,cols,new,rec in pending:
            p.index_copy_(1,cols,new.float())
            if clc._bf16_sha(p.to(torch.bfloat16),torch)!=rec['edited_bf16_sha256']:raise ValueError('Live readback differs')


def expected_batch(path,cfg,arm,j,samples):
    obj=store.read_json(path); want=dict(run_id=store.digest(cfg),arm=arm,indices=list(range(j,j+BATCH)),sample_digest=store.digest(samples[j:j+BATCH]))
    if obj['identity']!=want or obj['digest']!=store.digest(obj['data']):raise ValueError('Validation batch seal mismatch')
    return obj['data']


def validate_arm(root,cfg,plan,arm,j):
    _,samples=source(); p=root/'validation'/f'{j:03}-{arm}.json'; run=store.digest(cfg)
    if j not in plan['dev_starts'] or arm not in ('self','correct'):raise ValueError('Not a frozen generated dev batch')
    if p.exists(): expected_batch(p,cfg,arm,j,samples); return
    s=time.perf_counter();engine=v3.Engine('base',THREADS);apply_local(engine,root,cfg,arm)
    load=time.perf_counter()-s
    rows,perf=engine.generate(samples[j:j+BATCH],'on',arm,CAP)
    for i,row in enumerate(rows,j): row.update(index=i,cap=CAP,mode='on',arm=arm,run_id=run)
    data=dict(rows=rows,performance=perf,load_seconds=load)
    store.publish(p,dict(identity=dict(run_id=run,arm=arm,indices=list(range(j,j+BATCH)),sample_digest=store.digest(samples[j:j+BATCH])),
                         data=data,digest=store.digest(data)))
    print('VALIDATION',arm,j,flush=True)


def summarize(root,cfg,plan):
    prior,samples=source(); pairs={i:{} for i in plan['dev']}; timing={a:[] for a in ARMS}; origin={}
    for j in plan['dev_starts']:
        for a in ARMS:
            if a in ('base','clc'):
                p=v3.batch_path(SOURCE,'on',a,j);data=store.read_json(p)['data']; rows=[archived(prior,samples,i,a) for i in range(j,j+BATCH)]
            else:
                p=root/'validation'/f'{j:03}-{a}.json';data=expected_batch(p,cfg,a,j,samples); rows=data['rows']
            origin[f'{j:03}-{a}']=dict(path=str(p),sha256=sha(p),reused=a in ('base','clc'))
            timing[a].append(data['performance'])
            for row in rows:
                i=row['index']; q=score_report.metrics(row,f'{a}/{i}',CAP)
                if a not in ('base','clc') and (row['sample']!=samples[i] or row['prompt_ids_sha256']!=archived(prior,samples,i,'base')['prompt_ids_sha256']):raise ValueError('Validation prompt differs')
                pairs[i][a]={**q,'sample_id':samples[i]['sample_id']}
    metrics=('primary','valid_close','explicit_wrong_with_eos','limit_hit')
    totals={a:dict(n=len(pairs),failed=sum(p[a]['failed'] for p in pairs.values()),
        counts={k:sum(p[a].get(k) is True for p in pairs.values()) for k in metrics},
        generated=stats([p[a]['generated_tokens'] for p in pairs.values() if not p[a]['failed']]),performance=v3.performance(timing[a])) for a in ARMS}
    contrasts={}
    for a,b in (('self','base'),('correct','base'),('self','clc'),('correct','clc'),('correct','self')):
        oriented=[{t:{k:bool(p[x].get(k)) for k in metrics} for t,x in (('clc',a),('base',b))} for p in pairs.values()]
        contrasts[f'{a}-{b}']=reporting.paired(oriented,metrics)
    obj=dict(run_id=store.digest(cfg),controls_reused=True,plan_digest=store.digest(plan),window_counts=plan['counts'],
             window_origin=plan['origin'],arms=totals,paired_bootstrap=contrasts,pairs={str(i):p for i,p in pairs.items()},archives=origin)
    store.immutable_json(root/'metrics.json',obj)
    text='# Activation Analysis V1 · 探索性开发对照\n\n历史暴露题，不是独立测试。Base/作者 CLC-sel 按原批组成复用；Self/Correct 源自本地校准。CLC 回放激活不是 Base 自主关闭。\n\n'
    text+='窗口：'+', '.join(f'{k}={plan["counts"].get(k,0)}' for k in STATES)+'。位置、覆盖和排除见 plan.json；余弦、分数、掩码及权重审计见 edit_audit.json 与 directions.npz。\n\n'
    text+='| 臂 | 严格成功/16 | 自主关闭 | 显式错答且EOS | 触顶 | 失败 | 生成token中位 | 交付秒中位 | 有效tok/s |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    def median(d):return f'{float(d["quantiles"][2]):.2f}' if d['n'] else '—'
    for a,x in totals.items():
        p=x['performance'];text+='| '+ ' | '.join(map(str,[a,*x['counts'].values(),x['failed'],median(x['generated']),round(p['single_question_delivery_seconds']['median'],2),round(p['effective_tokens_per_second'],2)]))+' |\n'
    reporting.publish_idempotent(root,[('SUMMARY.md',text)])
    store.immutable_json(root/'complete.json',dict(run_id=store.digest(cfg),status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','smoke','start','resume','worker'));p.add_argument('args',nargs='*');a=p.parse_args();root=ROOT
    fd=None
    try:
        if a.action!='worker':
            fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=root/'plan.json'
        if a.action=='prepare':
            plan=make_plan();store.immutable_json(path,plan);print({k:plan[k] for k in ('counts','origin','exclusions','dev_starts')});return
        plan=store.read_json(path)
        if a.action=='worker':
            cfg=store.read_json(root/'configuration.json')
            if a.args==['collect']:collect(root,cfg,plan)
            elif a.args==['construct']:construct(root,cfg,plan)
            elif len(a.args)==2:validate_arm(root,cfg,plan,a.args[0],int(a.args[1]))
            else:p.error('Invalid internal worker')
            return
        cfg,seal=config(root,plan);cpath=root/'configuration.json'
        if a.action=='smoke':collect(root,cfg,plan,True);return
        if (root/'complete.json').exists() or cpath.exists()!=(a.action=='resume'):raise ValueError('Invalid start/resume state')
        smoke=store.read_json(root/'smoke.json')
        if smoke['run_id']!=store.digest(cfg):raise ValueError('Smoke does not cover sealed final sources')
        store.immutable_json(cpath,cfg)
        def child(*args,timeout=None):
            seal();env=v3.assets.worker_env(store);env.update(OMP_NUM_THREADS=str(THREADS),MKL_NUM_THREADS=str(THREADS),OPENBLAS_NUM_THREADS='1')
            subprocess.run([sys.executable,'-s','-B','-u','-m','scripts.activation_analysis_v1','worker',*args],cwd=store.ROOT,
                           env=env,check=True,pass_fds=(fd,),timeout=timeout);seal()
        print('RUN',store.digest(cfg),flush=True)
        child('collect');child('construct',timeout=1200)
        for j in plan['dev_starts']:
            for arm in ('self','correct'):child(arm,str(j),timeout=CAP+300)
        summarize(root,cfg,plan)
    finally:
        if fd is not None:os.close(fd)


if __name__=='__main__':main()
