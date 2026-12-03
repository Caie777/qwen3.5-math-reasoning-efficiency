"""LSWE-DPO V2: exact full-sequence DPO under a capped CPU allocator budget."""
from __future__ import annotations
import argparse
import ctypes
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from scripts import lswe_v1 as old

io=old.io
V1=old.ROOT
BASE_ROOT=V1.with_name('learnable_weight_editing_v2')
RSS_TIER=os.environ.get('LSWE_V2_RSS_TIER','7.5')
if RSS_TIER not in ('7.5','8.0','8.5'):raise ValueError('Unknown RSS tier')
ROOT=BASE_ROOT if RSS_TIER=='7.5' else BASE_ROOT/f'attempt-rss{RSS_TIER}'
BUDGET=12*3600
TILE=8
RSS=int(float(RSS_TIER)*2**30)


def historical_evidence(cfg):
    previous=io.read_json(BASE_ROOT/'preflight_configuration.json')
    archived=BASE_ROOT/'attempt-rss8.0/prior_runner.py'
    if old.aa.sha(archived)!=previous['hashes']['runner']['lswe_v2.py']:
        raise ValueError('Original sealed implementation changed')
    for k,value in previous.items():
        if k not in ('hashes','rss_limit_bytes') and cfg[k]!=value:raise ValueError(f'Preflight protocol drift: {k}')
    for k,value in previous['hashes'].items():
        if k!='runner' and cfg['hashes'][k]!=value:raise ValueError(f'Historical asset drift: {k}')
    path=BASE_ROOT/'smoke/equivalence.json';eq=io.read_json(path)
    if eq['status']!='passed' or eq['run_id']!=io.digest(previous):raise ValueError('Historical numeric gate invalid')
    return dict(source_run_id=eq['run_id'],source_sha256=old.aa.sha(path),source_path=str(path.relative_to(BASE_ROOT)),reused=True)
MIN_AVAILABLE=int(1.75*2**30)
SWAP_GROWTH=48*2**20
TRIM=ctypes.CDLL('libc.so.6').malloc_trim
TRIM.argtypes=[ctypes.c_size_t];TRIM.restype=ctypes.c_int


def release(collect=False):
    if collect:gc.collect()
    TRIM(0)


class Editable(old.Editable):
    def __init__(self):
        super().__init__()
        if len(self.body.layers)!=24:raise ValueError('Unexpected text backbone')
        # All weights are frozen here; until layer 15 there is no path to theta.
        for l in self.body.layers[:15]:l.gradient_checkpointing=False
        # Return genuinely unused allocator pages before a new layer's temporary workspace.
        # PyTorch tensors still live through the same backward/recompute graph.
        self.body.layers[15].register_forward_pre_hook(lambda *_:release())
        for l in self.body.layers[16:]:l.register_forward_pre_hook(lambda *_:release())

    def logp(self,p,reply,*,grad=False):
        # Reuse the actual V1 head loss, token indexing and checkpointing; change only tile width.
        # Single-worker process, never concurrent with another derive call.
        if old.TILE!=TILE:raise ValueError('Wrong sealed head tile width')
        release(True)
        value,state=super().logp(p,reply,grad=grad)
        release()
        return value,state

    def loss(self,method,row,ref=None,grad=True):
        if method!='dpo':raise ValueError('V2 does not run SFT')
        p=self.prompt(row);a,b=row['positive'],row['negative'];t=self.t
        c,_=self.logp(p,a);r,_=self.logp(p,b);rc,rr=ref
        val,scale,margin=old.dpo_logps(c,r,rc,rr); arm_norms=None
        if grad:
            snapshot=self.theta.detach().clone();arm_norms={}
            for name,reply,expected,factor in (('chosen',a,c,scale),('rejected',b,r,-scale)):
                previous=t.zeros_like(self.theta) if self.theta.grad is None else self.theta.grad.detach().clone()
                actual,state=self.logp(p,reply,grad=True)
                if abs(actual-expected)>max(.02,abs(expected)*1e-6):raise ValueError('Training recompute logp mismatch')
                state[0].backward(state[1]*factor); del state
                arm_norms[name]=float((self.theta.grad-previous).norm())
                release(True)
                if not t.equal(self.theta,snapshot):raise ValueError('Policy changed between DPO branches')
        return dict(loss=val,chosen_logp=c,rejected_logp=r,chosen_tokens=len(a),rejected_tokens=len(b),reference_chosen=rc,reference_rejected=rr,
                    chosen_reward=old.BETA*(c-rc),rejected_reward=old.BETA*(r-rr),chosen_logp_dropped=c<rc,preference_correct=margin>0,
                    margin=margin,arm_gradient_norms=arm_norms)


def sealed_data():
    prior=io.read_json(V1/'configuration.json'); src=V1/'frozen.json'
    if old.aa.sha(src)!=prior['hashes']['data']['frozen.json']:raise ValueError('V1 frozen data outside its sealed identity')
    flags=io.read_json(V1/'complete.json'); dev=io.read_json(V1/'development.json'); b=io.read_json(src)
    if flags['holdout_committed'] or (V1/'generation/holdout').exists() or flags['selected'] is not None:raise ValueError('Prior holdout may already be exposed')
    if [len(b[k]) for k in ('train','val','dev_ids','holdout')]!=[37,8,16,24] or any(x['negative_type']!='cap' for k in ('train','val') for x in b[k]):
        raise ValueError('Frozen pair-family mismatch')
    if b['dev_plan_sha256']!=old.aa.sha(old.aa.ROOT/'plan.json') or dev['arms']['sft']['counts']['primary']!=5:
        raise ValueError('Nonmatching historical dev evidence')
    return b


def configuration():
    import importlib.metadata as md
    pc,_=old.aa.source(); prev=io.read_json(V1/'configuration.json')
    if old.aggregate('dev',['clc','sft'],prev,sealed_data())!=io.read_json(V1/'development.json'):
        raise ValueError('Historical CLC/SFT report does not reproduce from sealed batches')
    files=dict(model=io.SNAPSHOT,legacy_common=io.COMMON,legacy_extractor=io.EXTRACTOR,parser=io.PARSER,evaluator=Path(io.__file__),
       v1=Path(old.__file__),runner=Path(__file__),v3=Path(old.v3.__file__),v2=Path(old.v3.v2.__file__),score=Path(old.v3.scoring.__file__),
       edit=Path(old.clc.__file__),patch=old.v3.PATCH,protocol=BASE_ROOT/'PROTOCOL.md',audit=BASE_ROOT/'DATA_AUDIT.md',memory=BASE_ROOT/'MEMORY_OPTIMIZATION.md',
       frozen=V1/'frozen.json',original_cfg=V1/'configuration.json',original_dev=V1/'development.json',dev=old.aa.ROOT/'plan.json')
    h,seal=io.inventory(files)
    for k in ('model','legacy_common','legacy_extractor','parser','evaluator','v3','v2','score','edit','patch'):
        if h[k]!=prev['hashes'][k]:raise ValueError(f'V1/V3 dependency changed: {k}')
    if h['v1']!=prev['hashes']['runner']:raise ValueError('V1 implementation changed')
    version={p:md.version(p) for p in pc['versions']}
    if version!=pc['versions'] or len(os.sched_getaffinity(0))<old.THREADS:raise ValueError('Runtime/CPU mismatch')
    cfg=dict(hashes=h,versions=version,seed=old.SEED,lr=old.LR,beta=old.BETA,epoch=1,batch=1,tile=TILE,
        rss_limit_bytes=RSS,budget_seconds=BUDGET,allocator={'MALLOC_ARENA_MAX':'2','MALLOC_TRIM_THRESHOLD_':'131072',
        'MALLOC_MMAP_THRESHOLD_':'131072'},source_v1=io.digest(prev))
    if RSS_TIER!='7.5':
        cfg['reused_equivalence']=historical_evidence(cfg)
        if RSS_TIER=='8.5':
            proof=ROOT/'host_safety.json'
            if not proof.is_file():raise ValueError('8.5 GiB requires Windows/WSL safety evidence')
            cfg['host_safety_sha256']=old.aa.sha(proof)
    return cfg,seal


def lengths(bundle):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(io.SNAPSHOT),local_files_only=True,trust_remote_code=False);common=io.runtime_common()
    out={}
    for key in ('train','val'):
        rows=[]
        for i,row in enumerate(bundle[key]):
            prompt=tok(tok.apply_chat_template([dict(role='user',content=common.math_prompt(row['sample']['question']))],tokenize=False,
                       add_generation_prompt=True,enable_thinking=True),add_special_tokens=False)['input_ids']
            if io.digest(prompt)!=row['prompt_hash']:raise ValueError('Archived prompt mismatch')
            rows.append(dict(index=i,sample_id=row['sample']['sample_id'],chosen=len(prompt)+len(row['positive']),
                        rejected=len(prompt)+len(row['negative']),prompt=len(prompt)))
        out[key]=rows
    return out


def setup_worker(deadline):
    # Redirect only this private process. V1 helpers then serialize into V2, never into the historical run.
    old.ROOT=ROOT;old.TILE=TILE;old.DEADLINE=deadline


def equivalence(e,row):
    t=e.t; p=e.prompt(row)
    # Only this gradient test uses toy-sized prefixes cut from real IDs; never train on them.
    x={**row,'positive':row['positive'][:13],'negative':row['negative'][:17]}
    initial=t.linspace(-.035,.035,8)
    with t.no_grad():
        e.theta.zero_()
        e.enabled=False
        tokens=t.tensor([p+x['positive'][:3]],dtype=t.long);m=e.e.model
        baseline=m(input_ids=tokens,logits_to_keep=3,use_cache=False).logits
        e.enabled=True
        init=m(input_ids=tokens,logits_to_keep=3,use_cache=False).logits
        if not t.equal(init,baseline):raise ValueError('Initialization mismatch')
    refs=[e.logp(p,x[k])[0] for k in ('positive','negative')];grads=[];updated=[];values=[]
    for impl in ('dense_standard','sequential_tiled'):
        with t.no_grad():e.theta.copy_(initial)
        opt=t.optim.AdamW([e.theta],lr=old.LR,weight_decay=0.);opt.zero_grad(set_to_none=True)
        if impl=='dense_standard':
            # Ordinary differentiable DPO, both complete short graphs resident; dense vocabulary only in this test.
            m.eval()
            def dense(r):
                ids=t.tensor([p+r[:-1]],dtype=t.long)
                hidden=e.body(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,len(p)-1:]
                return -t.nn.functional.cross_entropy(e.head(hidden),t.tensor(r),reduction='sum')
            c,r=(dense(x[k]) for k in ('positive','negative'))
            loss=-t.nn.functional.logsigmoid(old.BETA*((c-r)-(refs[0]-refs[1])));loss.backward();values.append(float(loss.detach()))
            del c,r,loss
        else:values.append(e.loss('dpo',x,refs)['loss'])
        grads.append(e.theta.grad.detach().clone());opt.step();updated.append(e.theta.detach().clone())
        release(True)
    t.testing.assert_close(grads[0],grads[1],rtol=5e-4,atol=1e-6)
    # Adam's near-zero denominators amplify small FP32 differences of the reduction order.
    # Use an absolute theta threshold (0.05% of LR), in addition to the unchanged gradient gate.
    t.testing.assert_close(updated[0],updated[1],rtol=0,atol=1e-5)
    if abs(values[0]-values[1])>2e-5:raise ValueError('DPO loss differs from dense')
    return dict(initial_logits_exact=True,max_gradient_difference=float((grads[0]-grads[1]).abs().max()),
                max_update_difference=float((updated[0]-updated[1]).abs().max()),loss_difference=abs(values[0]-values[1]),
                chosen_test_tokens=13,rejected_test_tokens=17)


def smoke(name,bundle,cfg):
    setup_worker(time.time()+1800);data=io.read_json(ROOT/'lengths.json'); spec=data['probes'][name]
    r=bundle[spec['split']][spec['index']];e=Editable();t=e.t; start=time.perf_counter()
    if name=='equivalence':
        ans,perf=old.measure(e,lambda:equivalence(e,r))
    else:
        p=e.prompt(r); opt=t.optim.AdamW([e.theta],lr=old.LR,weight_decay=0.)
        def trial():
            # Freeze reference before either policy backward; update once after both branches.
            refstart=time.perf_counter();ref=[e.logp(p,r[k])[0] for k in ('positive','negative')];refseconds=time.perf_counter()-refstart
            opt.zero_grad(set_to_none=True);start=time.perf_counter()
            m=e.loss('dpo',r,ref);g,n=old.grad_audit(e,opt);stepseconds=time.perf_counter()-start
            if abs(m['margin'])>1e-8:raise ValueError('Initial margin not zero')
            return dict(metrics=m,gradient=g,gradient_norm=n,alpha=old.alpha(e.theta.detach()).tolist(),reference_seconds=refseconds,step_seconds=stepseconds)
        ans,perf=old.measure(e,trial)
    result=dict(status='passed',run_id=io.digest(cfg),sample=spec,**ans,**perf)
    if perf['lifetime_rss_bytes']>RSS:
        result.update(status='failed',reason='lifetime_peak_exceeds_rss_limit')
    io.publish(ROOT/'smoke'/f'{name}.json',result)
    print('PROBE',name,round(time.perf_counter()-start,2),round(perf['lifetime_rss_bytes']/2**30,3),flush=True)


def watched(args,fd,deadline,limit,cfg):
    import psutil
    env=old.v3.assets.worker_env(io);env.update(cfg['allocator']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(old.THREADS),MKL_NUM_THREADS=str(old.THREADS))
    vm=psutil.virtual_memory(); start_swap=psutil.swap_memory().used
    if vm.available<5*2**30 or start_swap>64*2**20:raise RuntimeError('host_memory_or_swap_before_worker')
    command=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v2','worker',*map(str,args)]
    p=subprocess.Popen(command,cwd=io.ROOT,env=env,start_new_session=True,pass_fds=(fd,)); wall=time.time()
    proc=psutil.Process(p.pid);peak=0; avail=vm.available; swap=start_swap; stop=None
    try:
        while p.poll() is None:
            try:rss=proc.memory_info().rss
            except psutil.NoSuchProcess:break
            vm=psutil.virtual_memory(); peak=max(peak,rss);avail=min(avail,vm.available);swap=max(swap,psutil.swap_memory().used)
            if time.time()>=min(deadline,wall+limit):stop='deadline';break
            if rss>RSS or vm.available<MIN_AVAILABLE or swap-start_swap>SWAP_GROWTH:stop='memory_guard';break
            time.sleep(.12)
    finally:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        code=p.wait()
        io.publish(ROOT/'watchdog'/f'{time.time_ns()}.json',dict(worker=list(args),exit_code=code,stop=stop,seconds=time.time()-wall,
            peak_rss_bytes=peak,minimum_available_bytes=avail,swap_growth_bytes=swap-start_swap))
    if code or stop:raise RuntimeError(f'{args}: rc={code}, guard={stop}, peak={peak}, available={avail}, swap_growth={swap-start_swap}')


def probes(b,cfg,fd):
    path=ROOT/'preflight_configuration.json';io.immutable_json(path,cfg)
    if cfg.get('reused_equivalence'):
        data=io.read_json(BASE_ROOT/'lengths.json')
        io.immutable_json(ROOT/'lengths.json',data)
        io.immutable_json(ROOT/'smoke/equivalence.json',dict(status='passed',run_id=io.digest(cfg),**cfg['reused_equivalence']))
    else:
        data=lengths(b)
    candidates=[{**row,'split':key} for key in ('train','val') for row in data[key]]
    longest=max(candidates,key=lambda x:(max(x['chosen'],x['rejected']),x['chosen']))
    close=max((r for r in candidates if r['rejected']<=4200),key=lambda r:(r['rejected'],r['chosen']))
    data['probes']={'equivalence':{**data['train'][0],'split':'train'},'near4200':close,'longest':longest}
    data['near4500']='No frozen sample at ~4500; do not pad or synthesize a formal sample.'
    io.immutable_json(ROOT/'lengths.json',data)
    for name in data['probes']:
        file=ROOT/'smoke'/f'{name}.json'
        if file.exists():continue
        try:watched(('smoke',name),fd,time.time()+1800,1500,cfg)
        except RuntimeError as err:
            if not file.exists():io.publish(file,dict(status='failed',reason=str(err),run_id=io.digest(cfg),sample=data['probes'][name]))
            print('PROBE FAILED',name,str(err),flush=True)
            if name=='equivalence':break


def make_plan(cfg):
    data=io.read_json(ROOT/'lengths.json'); eq=io.read_json(ROOT/'smoke/equivalence.json')
    if eq['status']!='passed':return dict(status='blocked',reason='Exact short gradient/update gate failed')
    trials=[io.read_json(ROOT/'smoke'/f'{name}.json') for name in ('near4200','longest')]
    if any(r['run_id']!=io.digest(cfg) for r in [eq,*trials]):raise ValueError('Preflight evidence identity')
    successful=[r for r in trials if r['status']=='passed']
    if cfg.get('reused_equivalence') and len(successful)!=len(trials):
        return dict(status='blocked',reason='Both complete pairs must finish under the authorized RSS guard',
                    probes=dict(zip(('near4200','longest'),[r['status'] for r in trials])))
    cap=max((r['sample']['rejected'] for r in successful),default=0)
    eligible={k:[x for x in data[k] if max(x['chosen'],x['rejected'])<=cap] for k in ('train','val')}
    # Extra reserve for repeated-step allocator/thermal variation and 4 actual dev batches.
    step=1.35*max((r['step_seconds'] for r in successful),default=0)+25
    ref=1.35*max((r['reference_seconds'] for r in successful),default=0)+15
    est_dev=6000
    chosen=next((n for n in (24,16) if len(eligible['train'])>=n and len(eligible['val'])>=4 and
        n*(step+ref)+12*ref+est_dev+900<BUDGET),0)
    if not chosen:return dict(status='blocked',reason='Cannot fit >=16 full pairs plus >=4 independent validation pairs within tested length and 12 h budget',cap=cap,
                                eligible={k:len(v) for k,v in eligible.items()},step_estimate=step,reference_estimate=ref)
    rng=random.Random(old.SEED);train=rng.sample(eligible['train'],chosen);val=rng.sample(eligible['val'],4)
    return dict(status='ready',run_id=io.digest(cfg),max_total_tokens=cap,train=[r['index'] for r in train],val=[r['index'] for r in val],
                selected_data=dict(train=train,val=val),methods=['dpo'],dpo_omission=None,estimate=dict(dpo=step,reference=ref),dev_reserve_seconds=est_dev)


def prior_comparison(dev):
    x=io.read_json(V1/'development.json')
    if set(dev['pairs'])!=set(x['pairs']):raise ValueError('SFT historical dev IDs differ')
    key=('primary','valid_close','explicit_wrong_with_eos','limit_hit')
    pairs=[]
    for i,p in dev['pairs'].items():
        s=x['pairs'][i]['sft']
        if s['sample_id']!=p['dpo']['sample_id'] or x['pairs'][i]['clc']!=p['clc']:raise ValueError('V1 comparison differs')
        p['sft']=s
        pairs.append(dict(base={k:bool(s.get(k)) for k in key},clc={k:bool(p['dpo'].get(k)) for k in key}))
    dev['arms']['sft']=x['arms']['sft']
    dev['descriptive_dpo_minus_sft']=old.rep.paired(pairs,key)
    return dev


def runner(a,b):
    fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,seal=configuration()
        if a=='smoke':probes(b,cfg,fd);return
        ff=ROOT/'configuration.json'
        if (ROOT/'complete.json').exists() or ff.exists()!=(a=='resume'):raise ValueError('Invalid start/resume state')
        frozen=io.read_json(ROOT/'preflight_configuration.json')
        if frozen!=cfg:raise ValueError('Preflight inputs or implementation differ')
        plan=make_plan(cfg);io.immutable_json(ROOT/'execution_plan.json',plan)
        if plan['status']!='ready':
            old.rep.publish_idempotent(ROOT,[('SUMMARY.md','# LSWE-DPO V2：预检停止\n\n'+plan['reason']+'。未启动正式训练或评测。\n')])
            print(plan,flush=True);return
        io.immutable_json(ff,cfg);t=ROOT/'budget.json'
        if not t.exists():io.publish(t,dict(run_id=io.digest(cfg),deadline=time.time()+BUDGET))
        budget=io.read_json(t);deadline=budget['deadline']
        if budget['run_id']!=io.digest(cfg):raise ValueError('Budget identity mismatch')
        setup_worker(deadline)
        def enough(n):return time.time()+n+300<deadline
        def child(*cmd,limit):seal();watched(cmd,fd,deadline,limit,cfg);seal()
        print('RUN',io.digest(cfg),len(plan['train']),len(plan['val']),flush=True)
        if not (ROOT/'training/dpo/weights.json').exists():
            if not enough(plan['estimate']['dpo']+120):raise TimeoutError('Not enough remaining time for a train step')
            child('train',limit=max(900,deadline-time.time()-plan['dev_reserve_seconds']))
        summary=old.training_summary(plan,['dpo'])
        q=io.read_json(ROOT/'training/dpo/weights.json'); hist=q['history']; pairs=[z['arm_gradient_norms'] for z in hist]
        ratios=sorted(z['rejected']/z['chosen'] for z in pairs if z['chosen']>0)
        if ratios:summary+=f'\n已带标准 DPO 系数的拒答/偏好梯度范数比中位数：{ratios[len(ratios)//2]:.3g}。此比率仅描述，不识别长度因果。\n'
        old.rep.publish_idempotent(ROOT,[('TRAINING_SUMMARY.md',summary)])
        if not any(r['bf16_numeric_changes'] for r in q['audit'].values()):
            reason='学习到的增量经 BF16 舍入后全部消失；不重复生成原 CLC 结果。'
            old.rep.publish_idempotent(ROOT,[('SUMMARY.md','# LSWE-DPO V2\n\n'+reason+'\n')])
            io.immutable_json(ROOT/'complete.json',dict(run_id=io.digest(cfg),selected=None,holdout_committed=False,disposition=reason))
            return
        devplan=io.read_json(old.aa.ROOT/'plan.json');done=ROOT/'development.json'
        for j in devplan['dev_starts']:
            if (ROOT/'generation/dev'/f'{j:03}-dpo.json').exists():continue
            if not enough(1100):raise TimeoutError('Not enough time to start next dev batch')
            child('eval','dev','dpo',j,limit=1900)
        d=old.aggregate('dev',['clc','dpo'],cfg,b);gate=old.gate(d);io.immutable_json(ROOT/'selection.json',gate)
        d=prior_comparison(d);io.immutable_json(done,d)
        hold=None; why='未过开发门槛；未启动新留出。'
        if gate['selected']:
            pending=[(j,m) for j in range(0,24,4) for m in ('clc','dpo') if not (ROOT/'generation/holdout'/f'{j:03}-{m}.json').exists()]
            if pending and not enough(1000*len(pending)):why='通过门槛，但时间不足，不启动剩余新留出配对。'
            else:
                for j,m in pending:
                    if not enough(1000):raise TimeoutError('No budget for next holdout batch')
                    child('eval','holdout',m,j,limit=1900)
                hold=old.aggregate('holdout',['clc','dpo'],cfg,b);io.immutable_json(ROOT/'holdout.json',hold);why='新留出配对完成。'
        text=old.markdown(d,hold,gate,why).replace('LSWE V1','LSWE-DPO V2',1)
        text+='\nV1 SFT 只用 5 条 chosen，V2 DPO 使用独立规模，差异不是损失函数的单因果效应。\n'
        old.rep.publish_idempotent(ROOT,[('SUMMARY.md',text)])
        io.immutable_json(ROOT/'complete.json',dict(run_id=io.digest(cfg),selected=gate['selected'],holdout_committed=hold is not None,disposition=why))
    finally:os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('smoke','plan','start','resume','worker'));p.add_argument('args',nargs='*');a=p.parse_args()
    b=sealed_data()
    if a.action=='worker':
        if a.args[0]=='smoke':smoke(a.args[1],b,io.read_json(ROOT/'preflight_configuration.json'));return
        cfg=io.read_json(ROOT/'configuration.json');deadline=io.read_json(ROOT/'budget.json')['deadline'];setup_worker(deadline)
        if a.args[0]=='train':
            # V1 orchestrates reference caching and resumable optimizer/merge; swap in only the exact V2 derived model.
            old.Editable=Editable
            old.random.seed(old.SEED)
            import numpy as np
            np.random.seed(old.SEED)
            old.training('dpo',cfg,b,io.read_json(ROOT/'execution_plan.json'))
        elif a.args[0]=='eval':old.eval_batch(a.args[1],a.args[2],int(a.args[3]),cfg,b)
        else:p.error('Unknown worker action')
    elif a.action=='plan':
        cfg,_=configuration();print(json.dumps(make_plan(cfg),ensure_ascii=False))
    else:runner(a.action,b)


if __name__=='__main__':main()
