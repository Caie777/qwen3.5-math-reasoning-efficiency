"""Admit the existing LSWE V2 protocol only after all four prefix probes pass."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts import lswe_v2_prefix as prefix

v,old,io,low,trial=prefix.v,prefix.old,prefix.io,prefix.low,prefix.trial
ROOT=prefix.ROOT/'formal'
GIB=2**30
STAGES=('short','chosen3346','pair4198','pair4235')


class TrainingEditable(low.Editable):
    def __init__(self):
        super().__init__()
        prefix.fence(self.e.model,self.body,self.e.model.get_input_embeddings(),self.t)
        storage=prefix.bound_workspaces(self)
        print('TRAIN_WORKER_READY',storage,flush=True)


def configuration():
    cfg,seal=prefix.ORIGINAL_CONFIG()
    preflight=prefix.config()
    hashes={str(p):old.aa.sha(p) for p in (Path(__file__),Path(prefix.__file__),Path(trial.__file__),Path(low.__file__))}
    cfg.update(prefix_preflight=io.digest(preflight),frozen_prefix=preflight['frozen_prefix'],
               group_tokens=low.GROUP_TOKENS,formal_source=hashes,memory_guard=preflight['guard'])
    def check():
        seal()
        if any(old.aa.sha(Path(p))!=h for p,h in hashes.items()):raise ValueError('Formal code changed')
    return cfg,check


def admit(cfg):
    preflight=io.read_json(prefix.ROOT/'configuration.json');run_id=io.digest(preflight)
    outcome=io.read_json(prefix.ROOT/'outcome.json')
    if run_id!=cfg['prefix_preflight'] or outcome['run_id']!=run_id or outcome['stages']!={s:'passed' for s in STAGES}:
        raise ValueError('Incomplete or stale prefix preflight')
    proofs={}
    for stage in STAGES:
        data=prefix.ROOT/'probes'/f'{stage}.json'; receipt=prefix.ROOT/'telemetry'/stage/'receipt.json'
        detail=io.read_json(data);guard=io.read_json(receipt)
        if detail['run_id']!=run_id or guard['status']!='passed' or guard['exit_code']!=0 or guard['last_stage'].get('name')!=stage:
            raise ValueError(f'Unverified {stage}')
        if guard['vmstat_delta'].get('oom_kill',0)!=0:raise ValueError(f'OOM observed during {stage}')
        if stage.startswith('pair') and (not detail['optimizer_completed'] or max(detail['full_lengths'])!=int(stage[4:])):
            raise ValueError(f'Incomplete pair step {stage}')
        if detail['lifetime_rss_bytes']>v.RSS:raise ValueError(f'{stage} exceeds the formal RSS limit')
        proofs[stage]=(detail,old.aa.sha(data),old.aa.sha(receipt))
    io.immutable_json(ROOT/'preflight_configuration.json',cfg)
    io.immutable_json(ROOT/'lengths.json',io.read_json(v.BASE_ROOT/'lengths.json'))
    for stage,name in (('short','equivalence'),('pair4198','near4200'),('pair4235','longest')):
        detail,probe_hash,receipt_hash=proofs[stage]
        evidence={k:detail[k] for k in ('sample','reference_seconds','step_seconds') if k in detail}
        io.immutable_json(ROOT/'smoke'/f'{name}.json',dict(status='passed',run_id=io.digest(cfg),
             probe_sha256=probe_hash,watchdog_sha256=receipt_hash,**evidence))


def watched(args,fd,deadline,limit,cfg):
    import psutil
    env=old.v3.assets.worker_env(io);env.update(cfg['allocator']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='12',MKL_NUM_THREADS='12')
    dest=ROOT/'watchdog'/f'{time.time_ns()}-{args[0]}';dest.mkdir(parents=True)
    peak=0;minima={};cause=None;t0=time.monotonic();stop_at=min(deadline,time.time()+limit)
    vm0=trial.vm_events();sw0=psutil.swap_memory().used;windows_since=None
    with trial.Host() as host:
        if not host.poll(12) or min(host.latest['available_physical'],host.latest['commit_remaining'])<GIB:
            raise RuntimeError('Initial Windows memory headroom below 1 GiB or unavailable')
        if psutil.virtual_memory().available<5*GIB:raise RuntimeError('Initial WSL memory below 5 GiB')
        cmd=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v2_prefix_formal','worker',*map(str,args)]
        p=subprocess.Popen(cmd,cwd=io.ROOT,env=env,start_new_session=True,pass_fds=(fd,));proc=psutil.Process(p.pid)
        try:
            with (dest/'samples.jsonl').open('x') as log:
                while p.poll() is None:
                    try:host.poll();rss=proc.memory_info().rss;proc_status=trial.linux_process(p.pid)
                    except (psutil.NoSuchProcess,FileNotFoundError):break
                    peak=max(peak,rss,proc_status.get('VmHWM',0));now=time.monotonic()
                    windows=host.latest;vm=psutil.virtual_memory();swap=psutil.swap_memory().used
                    current=dict(wsl_available=vm.available,windows_physical=windows['available_physical'],windows_commit=windows['commit_remaining'])
                    for k,n in current.items():minima[k]=min(minima.get(k,n),n)
                    log.write(io.dump(dict(timestamp=time.time(),rss=rss,peak_rss=peak,swap_used=swap,**current))+'\n');log.flush()
                    bad=min(current['windows_physical'],current['windows_commit'])<GIB
                    windows_since=(windows_since if windows_since is not None else now) if bad else None
                    if time.time()>=stop_at:cause='deadline'
                    elif rss>v.RSS or vm.available<int(1.75*GIB) or swap-sw0>48*2**20:cause='wsl_resource_guard'
                    elif (windows_since is not None and now-windows_since>=8) or now-host.stamp>8:cause='windows_resource_guard'
                    if cause:break
                    time.sleep(.3)
        except (OSError,RuntimeError,ValueError) as exc:cause=f'monitor_failure:{exc}'
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=6)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
            rc=p.wait()
    vm1=trial.vm_events()
    io.publish(dest/'receipt.json',dict(worker=list(args),exit_code=rc,guard=cause,seconds=time.monotonic()-t0,
        observed_peak_rss=peak,minima=minima,vmstat_delta={k:vm1[k]-n for k,n in vm0.items() if k in vm1}))
    if rc or cause:raise RuntimeError(f'{args}: exit={rc}, guard={cause}, telemetry={dest.name}')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('plan','start','resume','worker'));p.add_argument('args',nargs='*');a=p.parse_args()
    v.ROOT=ROOT;v.configuration=configuration;v.watched=watched
    b=v.sealed_data()
    if a.action=='worker':
        cfg=io.read_json(ROOT/'configuration.json');v.setup_worker(io.read_json(ROOT/'budget.json')['deadline'])
        if a.args==['train']:
            import random
            import numpy as np
            random.seed(old.SEED);np.random.seed(old.SEED);trial.instrument_engine();old.Editable=TrainingEditable
            old.training('dpo',cfg,b,io.read_json(ROOT/'execution_plan.json'))
        elif len(a.args)==4 and a.args[0]=='eval':old.eval_batch(a.args[1],a.args[2],int(a.args[3]),cfg,b)
        else:p.error('Unknown worker')
    else:
        cfg,_=configuration();admit(cfg)
        if a.action=='plan':print(v.make_plan(cfg),flush=True)
        else:v.runner(a.action,b)


if __name__=='__main__':main()
