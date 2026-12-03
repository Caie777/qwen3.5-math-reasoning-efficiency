"""Resource measurement continuation of LSWE V2; numerical implementation is inherited."""
import argparse
import ast
from contextlib import contextmanager
from functools import partial
import inspect
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import textwrap
import time

from scripts import lswe_v2_lowmem as low

v,old,io=low.v,low.old,low.io
ROOT=v.BASE_ROOT/'attempt-resource-trial'
GIB=2**30
BUDGET=7*24*3600  # planning horizon, not a throughput gate
POINTS=(7.5,8.0,8.5)
ORIGINAL_ENGINE=old.v3.Engine
ORIGINAL_CONFIG=v.configuration
marker_file=None
last_mark=0.
phase='load'


def event(label, force=False, **meta):
    global last_mark
    t=time.time()
    if marker_file is not None and (force or t-last_mark>.45):
        with marker_file.open('a',encoding='utf-8') as f:
            f.write(io.dump(dict(unix=t,phase=phase,event=label,**meta))+'\n');f.flush()
            if force:os.fsync(f.fileno())
        last_mark=t


def instrument_engine():
    """Reuse sealed init (minus exactly two admission checks) and all generation code."""
    tree=ast.parse(textwrap.dedent(inspect.getsource(ORIGINAL_ENGINE.__init__)))
    fn=tree.body[0]; remove={'Existing swap pressure; resume after clearing competing workload',
                             'Insufficient available RAM before model load'}
    kept=[]; found=set()
    for node in fn.body:
        if isinstance(node,ast.If) and len(node.body)==1 and isinstance(node.body[0],ast.Raise):
            exc=node.body[0].exc
            if isinstance(exc,ast.Call) and isinstance(exc.func,ast.Name) and exc.func.id=='MemoryError' and len(exc.args)==1 and isinstance(exc.args[0],ast.Constant) and exc.args[0].value in remove:
                found.add(exc.args[0].value);continue
        kept.append(node)
    if found!=remove:raise ValueError('Pinned Engine admission checks differ')
    fn.body=kept; namespace={};exec(compile(tree,str(Path(old.v3.__file__))+'[resource-only]','exec'),vars(old.v3),namespace)
    class Engine(ORIGINAL_ENGINE):
        def __init__(self,arm,threads):
            event('engine_load_begin',True,arm=arm);namespace['__init__'](self,arm,threads);event('engine_load_end',True,arm=arm)
        def resource(self):
            return self.psutil.virtual_memory().available,self.psutil.swap_memory().used,self.process.memory_info().rss
    old.v3.Engine=Engine


class MeasuredEditable(low.Editable):
    def __init__(self):
        super().__init__();self.names={};self.phase_hooks=[]
        for i,layer in enumerate(self.body.layers):
            layer.register_forward_pre_hook(lambda _m,_a,l=i:event('layer',layer=l))
        for module,original in self.unwrapped:
            layer=next(i for i,l in enumerate(self.body.layers) if getattr(l,'linear_attn',None) is module)
            def wrap(q,k,z,g,beta,_original=original,_layer=layer,**kwargs):
                base=q.storage_offset(); stride=q.stride(1)
                def observed(qq,*args,**kw):
                    # Reentrant backward inputs may use detached views with the same offsets.
                    pos=(qq.storage_offset()-base)//stride if stride and qq.storage_offset()>=base else None
                    event('deltanet_group',layer=_layer,offset=pos,group_tokens=qq.shape[1],grad_enabled=self.t.is_grad_enabled())
                    return _original(qq,*args,**kw)
                return low.grouped_rule(observed,q,k,z,g,beta,**kwargs)
            module.chunk_gated_delta_rule=wrap
        self.observed=[(m,m.chunk_gated_delta_rule) for m,_ in self.unwrapped]
    def subgraph_enabled(self,flag):
        super().subgraph_enabled(flag)
        if flag:
            for m,f in self.observed:m.chunk_gated_delta_rule=f
    def prompt(self,row):
        ids=super().prompt(row);self.names={id(row['positive']):'chosen',id(row['negative']):'rejected'};return ids
    def logp(self,p,reply,*,grad=False):
        global phase
        phase=f'{self.names.get(id(reply),"short_or_reference")}:{"with_grad" if grad else "no_grad"}'
        event('sequence_forward_begin',True,prompt_tokens=len(p),reply_tokens=len(reply))
        out=super().logp(p,reply,grad=grad)
        if grad:
            def backward(g):
                global phase
                phase=phase.replace('with_grad','backward');event('backward_begin',True);return g
            out[1][0].register_hook(backward)
        event('sequence_forward_end',True)
        return out


# Publish immediately before and after the reused optimizer audit/step.
def step_wrapper(original):
    def checked(e,opt):
        global phase
        phase='optimizer';event('optimizer_begin',True);out=original(e,opt);event('optimizer_completed',True);return out
    return checked


class Host(low.Host):
    # Keep the original inexpensive native sampler, adding raw commit numerator and denominator.
    def __enter__(self):
        self.original=low.HOST_PS
        low.HOST_PS=low.HOST_PS.replace('(s*(p.CommitLimit.ToUInt64()-p.CommitTotal.ToUInt64()))','(s*p.CommitTotal.ToUInt64())+" "+(s*p.CommitLimit.ToUInt64())')
        try:return super().__enter__()
        finally:low.HOST_PS=self.original
    def poll(self,wait=0):
        if select.select([self.fd],[],[],wait)[0]:
            packet=os.read(self.fd,8192)
            if not packet:raise RuntimeError('Windows sampler exited')
            self.buffer+=packet
            while b'\n' in self.buffer:
                line,self.buffer=self.buffer.split(b'\n',1)
                if line.strip():
                    a,c,l=map(int,line.split());self.latest=dict(available_physical=a,committed=c,commit_limit=l,commit_remaining=l-c);self.stamp=time.monotonic()
        return self.latest


def vm_events():
    fields={'pgfault','pgmajfault','pswpin','pswpout','oom_kill'}
    return {k:int(n) for k,n in (line.split() for line in Path('/proc/vmstat').read_text().splitlines()) if k in fields}


def pressure():
    f=Path('/proc/pressure/memory')
    if not f.exists():return {}
    return {kind:{k:float(x) for k,x in (w.split('=') for w in items)} for kind,*items in map(str.split,f.read_text().splitlines())}


def linux_process(pid):
    x=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    raw=Path(f'/proc/{pid}/status').read_text().splitlines()
    return dict(state=x[0],minor_faults=int(x[7]),major_faults=int(x[9]),**{s.split(':')[0]:int(s.split()[1])*1024 for s in raw if s.startswith(('VmHWM:', 'VmPeak:', 'VmSwap:'))})


def latest_event(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-8192)); lines=f.read().splitlines()
        for line in reversed(lines):
            try:return json.loads(line)
            except ValueError:continue
    except FileNotFoundError:pass
    return None


def diagnostics(path,pid,before,after,rc,cause):
    def obtain(command):
        try:
            r=subprocess.run(command,text=True,capture_output=True,timeout=14)
            return dict(exit_code=r.returncode,output=r.stdout[-7000:],error=r.stderr[-1000:])
        except (OSError,subprocess.TimeoutExpired) as e:return {'error':str(e)}
    # Match the experiment time window; unrelated event does not establish worker OOM.
    ps="$t=(Get-Date).AddMinutes(-20); Get-WinEvent -FilterHashtable @{LogName='System';StartTime=$t;ID=2004,41,1001,6008} -MaxEvents 12 -ErrorAction SilentlyContinue | Select-Object TimeCreated,Id,ProviderName,Message | ConvertTo-Json -Compress"
    k=obtain(['sh','-c','dmesg --color=never 2>&1 | awk \'tolower($0) ~ /oom|out of memory|killed process|not permitted/ {print}\' | tail -25']);w=obtain(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps])
    count=after.get('oom_kill',0)-before.get('oom_kill',0)
    io.publish(path,dict(pid=pid,rc=rc,emergency=cause,wsl_oom_kill_delta=count,
        kernel=k,windows=w,interpretation='Emergency intervention' if cause else ('SIGKILL with concurrent Linux OOM counter increase; verify PID in logs' if rc==-9 and count>0 else 'Not established as worker OOM; inspect exit and logs')))


def watched(args,fd,deadline,limit,cfg):
    import psutil
    label='-'.join(map(str,args)); dest=ROOT/'telemetry'/f'{time.time_ns()}-{label}';dest.mkdir(parents=True)
    events=dest/'events.jsonl'; env=old.v3.assets.worker_env(io);env.update(cfg['allocator']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='12',MKL_NUM_THREADS='12',LSWE_TRIAL_EVENTS=str(events))
    cmd=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v2_resource_trial','worker',*map(str,args)]
    t0=time.monotonic(); before=vm_events();peak=peak_vms=0;min_avail=min_win=min_commit=None; high_since=None; stall_since=None; cause=None; previous=None
    host=Host();active=None;host_error=None;p=None;last_sample=None
    try:
        try:active=host.__enter__()
        except OSError as e:host_error=str(e)
        p=subprocess.Popen(cmd,cwd=io.ROOT,env=env,start_new_session=True,pass_fds=(fd,)); proc=psutil.Process(p.pid)
        io.publish(dest/'identity.json',dict(worker=list(args),pid=p.pid,unix_start=time.time(),rss_observation_gib=POINTS,vmstat_initial=before,run_id=io.digest(cfg)))
        with (dest/'samples.jsonl').open('x',encoding='utf-8') as f:
            while p.poll() is None:
                now=time.monotonic()
                if active:
                    try:active.poll()
                    except (OSError,ValueError,RuntimeError) as e:host_error=str(e);host.__exit__();active=None
                win=active.latest if active and now-active.stamp<3 else None
                try:
                    m=proc.memory_info();cpu=proc.cpu_times();vm=psutil.virtual_memory();sw=psutil.swap_memory();linux=linux_process(p.pid);pv=vm_events();psi=pressure()
                except (psutil.NoSuchProcess,ProcessLookupError,FileNotFoundError):break
                cores=None if previous is None else (cpu.user+cpu.system-previous[1])/max(.001,now-previous[0]);previous=(now,cpu.user+cpu.system)
                peak=max(peak,m.rss,linux.get('VmHWM',0));peak_vms=max(peak_vms,m.vms);min_avail=vm.available if min_avail is None else min(vm.available,min_avail)
                if win:
                    a,c=win['available_physical'],win['commit_remaining'];min_win=a if min_win is None else min(a,min_win);min_commit=c if min_commit is None else min(c,min_commit)
                stage=latest_event(events)
                row=dict(unix=time.time(),elapsed=now-t0,rss=m.rss,peak_rss=peak,vms=m.vms,peak_vms=max(peak_vms,linux.get('VmPeak',0)),
                    rss_above_gib=[q for q in POINTS if m.rss>=q*GIB],wsl_available=vm.available,swap_used=sw.used,swap_total=sw.total,
                    vmstat=pv,pressure=psi,windows=win,windows_sampler_error=host_error,cpu_core_equivalents=cores,process=linux,stage=stage)
                f.write(io.dump(row)+'\n');f.flush();os.fsync(f.fileno());last_sample=row
                # Only sustained imminent commit exhaustion or sustained swap/pressure stall are emergency stops.
                high_since=(now if high_since is None else high_since) if win and win['commit_remaining']<128*2**20 else None
                stalled=(psi.get('full',{}).get('avg10',0)>70 and cores is not None and cores<.20 and linux['state']=='D' and
                         (sw.total-sw.used<128*2**20 or (win and win['commit_remaining']<256*2**20)))
                stall_since=(now if stall_since is None else stall_since) if stalled else None
                if high_since is not None and now-high_since>=6:cause='sustained_windows_commit_exhaustion';break
                if stall_since is not None and now-stall_since>=90:cause='sustained_system_paging_stall';break
                time.sleep(1)
    finally:
        if p is not None and p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=8)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
        if active:host.__exit__()
    code=p.wait();after=vm_events()
    receipt=dict(worker=list(args),exit_code=code,emergency=cause,seconds=time.monotonic()-t0,observed_worker_peak_rss_bytes=peak,
         observed_worker_peak_vms_bytes=None if last_sample is None else last_sample['peak_vms'],minimum_wsl_available_bytes=min_avail,
         minimum_windows_physical_bytes=min_win,minimum_windows_commit_remaining_bytes=min_commit,vmstat_delta={k:after[k]-n for k,n in before.items() if k in after},
         last_stage=latest_event(events),samples=str((dest/'samples.jsonl').relative_to(ROOT)),activation_disk_offload_bytes=0)
    io.publish(dest/'receipt.json',receipt)
    if code or cause:
        diagnostics(dest/'exit_diagnostics.json',p.pid,before,after,code,cause)
        raise RuntimeError(f'{label}: exit={code}, emergency={cause}, telemetry={dest.name}')
    return receipt


def configuration():
    cfg,seal=ORIGINAL_CONFIG(); fs=[Path(__file__),Path(low.__file__),ROOT/'PROTOCOL.md',v.BASE_ROOT/'lengths.json']
    hashes={str(p):old.aa.sha(p) for p in fs}
    cfg.update(rss_limit_bytes=None,observation_points_gib=list(POINTS),system_guard='sustained commit exhaustion or paging stall',
               budget_seconds=BUDGET,group_tokens=low.GROUP_TOKENS,trial_hashes=hashes)
    def checked():
        seal()
        if any(old.aa.sha(Path(p))!=h for p,h in hashes.items()):raise ValueError('Trial source changed')
    return cfg,checked


def probes(b,cfg,fd):
    io.immutable_json(ROOT/'preflight_configuration.json',cfg)
    ls=io.read_json(v.BASE_ROOT/'lengths.json');io.immutable_json(ROOT/'lengths.json',ls)
    for name in ('equivalence','near4200','longest'):
        dest=ROOT/'smoke'/f'{name}-safety.json'
        if dest.exists():
            if io.read_json(dest)['status']!='passed':break
            continue
        try:
            r=watched(('smoke',name),fd,None,None,cfg)
            q=io.read_json(ROOT/'smoke'/f'{name}.json')
            if q['status']!='passed' or r['last_stage'] is None or (name!='equivalence' and r['last_stage']['event']!='optimizer_completed'):
                raise RuntimeError('Complete step could not be attested')
            io.publish(dest,dict(status='passed',**r))
        except (RuntimeError,FileNotFoundError) as e:
            io.publish(dest,dict(status='failed',reason=str(e)));print('STOP',name,e,flush=True);break


def plan(cfg):
    gate=low.make_plan(cfg)
    if gate.get('status')!='ready':return gate
    return gate


def configure():
    v.ROOT=ROOT;low.ROOT=ROOT;v.RSS_TIER='7.5';v.RSS=sys.maxsize;low.ABS_RSS=sys.maxsize;v.BUDGET=BUDGET
    v.configuration=configuration;v.make_plan=plan;v.probes=probes;v.watched=watched


def main():
    global marker_file
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('auto','resume','status','worker'));p.add_argument('args',nargs='*');a=p.parse_args()
    b=v.sealed_data();configure()
    if a.action=='worker':
        marker_file=Path(os.environ['LSWE_TRIAL_EVENTS']);event('worker_start',True);instrument_engine();low.Editable=MeasuredEditable
        old.grad_audit=step_wrapper(old.grad_audit)
        if a.args[0]=='smoke':low.smoke(a.args[1],b,io.read_json(ROOT/'preflight_configuration.json'));return
        cfg=io.read_json(ROOT/'configuration.json');deadline=io.read_json(ROOT/'budget.json')['deadline'];v.setup_worker(deadline)
        if a.args[0]=='train':
            import random
            import numpy as np
            random.seed(old.SEED);np.random.seed(old.SEED);old.Editable=MeasuredEditable
            old.training('dpo',cfg,b,io.read_json(ROOT/'execution_plan.json'))
        elif a.args[0]=='eval':old.eval_batch(a.args[1],a.args[2],int(a.args[3]),cfg,b)
        else:p.error('Invalid worker action')
    elif a.action=='resume':v.runner('resume',b)
    elif a.action=='auto':
        if (ROOT/'configuration.json').exists():raise ValueError('Use resume for an interrupted formal run')
        v.runner('smoke',b);v.runner('start',b)
    else:
        print({name:io.read_json(f)['status'] if (f:=ROOT/'smoke'/f'{name}-safety.json').exists() else 'pending' for name in ('equivalence','near4200','longest')})
        print('checkpoints',len(list((ROOT/'training/dpo').glob('step-*.pt'))),'complete',(ROOT/'complete.json').exists())


if __name__=='__main__':main()
