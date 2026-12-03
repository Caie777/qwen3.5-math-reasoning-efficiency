"""Guarded, single-model pipeline: static audit → exact probes → one epoch → paired eval."""
import argparse
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from scripts import efficiency_audit_v1 as audit
from scripts import lswe_v2 as prior
from scripts import lswe_v2_prefix_eval_resume as guard_lib
from scripts import thinking_lora_sft_v1_data as data
from scripts import thinking_lora_sft_v1_eval as evaluation
from scripts import thinking_lora_sft_v1_model as m
from scripts import thinking_lora_sft_v1_perf as perf

io=m.io; v3=m.v3; trial=guard_lib.trial
OUT=io.ROOT/'outputs/thinking_lora_sft_v1'
AUDIT=io.ROOT/'outputs/efficiency_audit_v1'
GIB=2**30; MIB=2**20
GUARD=dict(wsl_rss_limit_bytes=int(7.5*GIB),wsl_available_floor_bytes=int(1.75*GIB),
           max_swap_growth_bytes=48*MIB,initial_wsl_available_bytes=5*GIB, windows=guard_lib.POLICY)
EVAL=dict(batch=4,threads=12,cap=4096,thinking=True,greedy=True,cross_batch=1,cross_cap=128,
          generation_wall_seconds=v3.WALL['on'],answer_judge='v3 Engine / V2 unique explicit marker + native valid termination')


def asset_config():
    train_path,test_path=data.official_paths()
    files=dict(model=io.SNAPSHOT,clc=v3.PATCH,common=io.COMMON,extractor=io.EXTRACTOR,parser=io.PARSER,
               train_parquet=train_path,test_parquet=test_path,
               archival_probe=prior.V1/'frozen.json',archival_probe_seal=prior.V1/'configuration.json',protocol=OUT/'PROTOCOL.md')
    modules=(audit,prior,guard_lib,trial,data,data.p,evaluation,evaluation.rep,m,m.low,perf,v3,v3.clc,v3.scoring,v3.v2,io)
    files.update({'source_'+Path(x.__file__).stem:Path(x.__file__) for x in modules});files['runner']=Path(__file__)
    hashes,seal=io.inventory(files)
    runtime={k:version(k) for k in ('torch','transformers','numpy','pyarrow','psutil','safetensors')}
    return dict(hashes=hashes,runtime=runtime,model='Qwen3.5-0.8B author CLC-sel alpha=6',seed=m.SEED,
        rank=m.RANK,lora_alpha=m.LORA_ALPHA,dropout=0,first_layer=m.FIRST,last_layer=23,
        modules=['gate_proj','up_proj','down_proj'],excluded=['15.down_proj','19.down_proj'],
        lr=m.LR,adamw_weight_decay=0,epoch=1,batch=1,objective='assistant-only standard causal CE; per-step assistant token mean',
        guard=GUARD,eval=EVAL,sizes=data.SIZES,initialization='Kaiming A, zeros B'),seal


def archive(tok):
    b=prior.sealed_data(); result=[]
    for split,index,n in [('train',0,1208),('val',5,3346)]:
        r=b[split][index];_,p=data.p.prompt(tok,r['sample']['question'],True)
        if io.digest(p)!=r['prompt_hash'] or len(p)+len(r['positive'])!=n:raise ValueError('Archived full trajectory identity')
        result.append(dict(sample_id=r['sample']['sample_id'],prompt=p,reply=r['positive']))
    return result


def supervise(args,locks,limit,label,threads):
    import psutil
    env=v3.assets.worker_env(io); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),
          MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072',MALLOC_MMAP_THRESHOLD_='131072')
    dest=OUT/'watchdog'/f'{time.time_ns()}-{label}'; dest.mkdir(parents=True)
    req=dest/'request.json';io.publish(req,args)
    begin=time.time(); before=trial.vm_events(); swap0=psutil.swap_memory().used
    stop=None;rc=None;p=None;peak=0;lowest={};swap_peak=swap0
    win=guard_lib.WindowsGuard()
    try:
        with trial.Host() as host, (dest/'samples.jsonl').open('x') as log:
            if psutil.virtual_memory().available<GUARD['initial_wsl_available_bytes'] or swap0>64*MIB:
                raise MemoryError('Initial WSL available or swap pressure')
            if not host.poll(12):raise RuntimeError('Initial Windows telemetry unavailable')
            if host.latest['commit_remaining']<=0:raise MemoryError('Windows commit exhausted')
            cmd=[sys.executable,'-s','-B','-u','-m','scripts.thinking_lora_sft_v1','worker',str(req)]
            p=subprocess.Popen(cmd,cwd=io.ROOT,env=env,start_new_session=True,pass_fds=locks)
            print('MODEL_WORKER_STARTED',label,p.pid,dest.name,flush=True); proc=psutil.Process(p.pid)
            while p.poll() is None:
                try:host.poll(); rss=proc.memory_info().rss; status=trial.linux_process(p.pid)
                except (psutil.NoSuchProcess,FileNotFoundError):break
                vm=psutil.virtual_memory(); swap=psutil.swap_memory().used; swap_peak=max(swap_peak,swap)
                pv=trial.vm_events(); pressures=trial.pressure(); now=time.monotonic(); peak=max(peak,rss,status.get('VmHWM',0))
                current=dict(wsl_available=vm.available,windows_physical=host.latest['available_physical'],windows_commit=host.latest['commit_remaining'])
                for k,num in current.items():lowest[k]=min(lowest.get(k,num),num)
                warnings, reason=win.sample(now,now-host.stamp,current['windows_physical'],current['windows_commit'],pressures.get('full',{}).get('avg10',0))
                log.write(io.dump(dict(unix=time.time(), rss=rss, peak_rss=peak, swap_used=swap,vmstat=pv, psi=pressures, warnings=warnings,**current))+'\n');log.flush()
                if pv.get('oom_kill',0)>before.get('oom_kill',0):stop='wsl_oom_observed'
                elif time.time()-begin>=limit:stop='phase_wall_limit'
                elif rss>GUARD['wsl_rss_limit_bytes'] or vm.available<GUARD['wsl_available_floor_bytes'] or swap-swap0>GUARD['max_swap_growth_bytes']:
                    stop='wsl_resource_guard'
                else:stop=reason
                if stop:break
                time.sleep(.5)
    except (OSError,RuntimeError,ValueError,MemoryError) as exc:
        stop=f'monitor_or_admission:{exc}'
    finally:
        if p is not None:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            rc=p.wait()
    after=trial.vm_events(); delta={k:after[k]-n for k,n in before.items() if k in after}
    if delta.get('oom_kill',0):stop=stop or 'wsl_oom_observed'
    receipt=dict(status='passed' if rc==0 and not stop else 'stopped',request=args,exit_code=rc,stop=stop,
        wall_seconds=time.time()-begin,peak_rss_bytes=peak,minima=lowest,swap_baseline_bytes=swap0,
        swap_peak_bytes=swap_peak,vmstat_delta=delta,telemetry=dest.name)
    io.publish(dest/'receipt.json',receipt)
    if rc!=0 or stop:
        trial.diagnostics(dest/'failure.json',p.pid if p else None,before,after,rc,stop)
        raise RuntimeError(f'{label}: exit={rc}, stop={stop}, diagnostics={dest}')
    return dest,receipt


def worker(path):
    req=io.read_json(path); mode=req['mode']; b=io.read_json(OUT/'splits.json'); boot=io.read_json(OUT/'inputs.json')
    if io.digest(boot)!=req['boot_id'] or io.digest(b)!=req['splits_sha256']:raise ValueError('Worker dataset or input identity')
    if mode=='probe':
        profile=req['profile']; specs=req['specs']; short=any(x[0]=='official_short' for x in specs)
        e=m.Trainer(profile,zero_probe=b['train'][specs[0][2]]['prompt'] if short else None)
        initial=e.adapter(); archives=archive(e.e.tok) if any(x[1]=='archive' for x in specs) else []
        rows={}
        for name,split,i in specs:
            r=archives[i] if split=='archive' else b[split][i]
            result=[]; repeats=2 if req['tag']=='baseline' or (req['tag'] not in ('sft-preflight','archive3346-baseline','archive3346-selected')) else 1
            for _ in range(repeats):
                m.restore(e.t,e.params,initial);e.e.model.zero_grad(set_to_none=True)
                result.append(m.probe(e,r,dense_check=name=='official_short',burn=int(profile['prefix_cache'])))
            q=result[-1]; q=dict(q,seconds=sum(a['seconds'] for a in result)/len(result),repeats_seconds=[a['seconds'] for a in result],
                peak_rss_bytes=max(a['peak_rss_bytes'] for a in result),opt_input_sample_id=r['sample_id']); rows[name]=q
            print('PROBE',req['tag'],name,q['tokens'],round(q['seconds'],3),round(q['peak_rss_bytes']/GIB,3),flush=True)
        io.publish(path.with_name('probe.json'),rows)
    else:
        cfg=io.read_json(OUT/'configuration.json')
        if io.digest(cfg)!=req['run_id'] or cfg['splits_sha256']!=io.digest(b) or cfg['boot_id']!=io.digest(boot):raise ValueError('Formal run ID mismatch')
        if mode=='train':m.train(OUT,b,cfg)
        elif mode=='eval' and req['arm'] in ('clc','sft'):evaluation.run_arm(OUT,b,cfg,req['arm'])
        else:raise ValueError('Unknown worker mode')


def pipeline(action):
    fds=[]
    try:
        for root in (OUT,guard_lib.ROOT):
            fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY);fds.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():raise ValueError('Experiment already complete')
        if action=='start' and (OUT/'inputs.json').exists():raise ValueError('Use resume for existing artifacts')
        print('PIPELINE_STARTED',os.getpid(),'serial audit → SFT preflight → train → paired generation',flush=True)
        boot,seal=asset_config(); io.immutable_json(OUT/'inputs.json',boot); boot_id=io.digest(boot)
        print('STATIC_AUDIT_STARTED',boot_id,flush=True)
        audit.audit(AUDIT); print('STATIC_AUDIT_DONE',flush=True)
        seal(); src=data.p.load_tokenizer(io.SNAPSHOT); bundle=data.freeze(OUT,src,io.legacy_parser()[1]); del src
        if {k:len(bundle[k]) for k in data.SIZES}!=data.SIZES or len(bundle['cross'])!=8:raise ValueError('Frozen split counts changed')
        shared=dict(boot_id=boot_id,splits_sha256=io.digest(bundle))
        io.immutable_json(OUT/'split-seal.json',shared)
        def invoke(tag,profile,specs):
            spec=dict(mode='probe',tag=tag,profile=profile,specs=[list(x) for x in specs],**shared);f=AUDIT/'comparisons'/f'{tag}.json'
            if f.exists():
                r=io.read_json(f)
                if r['receipt']['status']!='passed' or r['receipt']['request']!=spec:raise ValueError(f'Stale performance probe {tag}')
                return r['result']
            seal();dest,rc=supervise(spec,tuple(fds),3*3600,tag,profile['threads']);seal()
            result=io.read_json(dest/'probe.json');io.immutable_json(f,dict(receipt=rc,result=result));return result
        rec=perf.run(AUDIT,bundle,invoke)
        if rec['status']!='passed' or rec['training_rows']!=len(bundle['train']) or rec['profile']['prefix_cache']:
            raise ValueError('Formal resources not admitted')
        cfg=dict(**boot,**shared,profile=rec['profile'],audit_sha256=io.digest(rec));run=io.digest(cfg)
        io.immutable_json(OUT/'configuration.json',cfg); print('FORMAL_READY',run,rec['profile'],flush=True)
        def model_phase(mode,tag,threads,**extra):
            seal();supervise(dict(mode=mode,run_id=run,**shared,**extra),tuple(fds),7*86400,tag,threads);seal()
        completed=OUT/'training/complete.json'
        if not completed.exists():model_phase('train','train',cfg['profile']['threads'])
        done=io.read_json(completed)
        if done['run_id']!=run or done['steps']!=len(bundle['train']) or done['epoch']!=1:raise ValueError('Formal training result identity')
        for arm in ('clc','sft'):
            if any(not row[1].exists() for row in evaluation.batch_iter(OUT,bundle,cfg,arm)):
                model_phase('eval',f'eval-{arm}',cfg['eval']['threads'],arm=arm)
        evaluation.report(OUT,bundle,cfg)
        io.immutable_json(OUT/'complete.json',dict(run_id=run,training_steps=done['steps'],evaluation='evaluation.json',reinforcement_learning=False))
    except Exception as exc:
        io.publish(OUT/'failures'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise
    finally:
        for fd in reversed(fds):os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('start','resume','worker'));p.add_argument('request',nargs='?');a=p.parse_args()
    if a.action=='worker':worker(Path(a.request))
    else:pipeline(a.action)


if __name__=='__main__':main()
