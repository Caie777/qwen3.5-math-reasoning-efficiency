"""External watchdog recovery layer: leave the sealed GRPO worker and run identity intact."""
import base64
from contextlib import ExitStack
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

from scripts import thinking_grpo_v1_formal as formal

io,trial,sft,OUT=formal.io,formal.trial,formal.sft,formal.OUT
GIB=2**30; MIB=2**20
POLICY=dict(id='windows-collector-reconnect-v1',fresh_seconds=2,collector_stall_seconds=5,collector_start_seconds=8,
    initial_timeout_seconds=25,collector_lease_seconds=1800,backoff_max_seconds=8,healthy_grace_seconds=120,
    default_grace_seconds=15,safe_last_commit_gib=8,safe_wsl_gib=2,full_psi_limit=20)


def blind_limit(last_commit,wsl,oom,full_psi):
    good=(last_commit is not None and last_commit>POLICY['safe_last_commit_gib']*GIB and
          wsl>POLICY['safe_wsl_gib']*GIB and not oom and full_psi is not None and full_psi<POLICY['full_psi_limit'])
    return POLICY['healthy_grace_seconds'] if good else POLICY['default_grace_seconds']


def collector_command():
    raw=trial.low.HOST_PS
    a='(s*(p.CommitLimit.ToUInt64()-p.CommitTotal.ToUInt64()))';b='for (;;) {'
    if raw.count(a)!=1 or raw.count(b)!=1:raise ValueError('Pinned native sampler ABI changed')
    raw=raw.replace(a,'(s*p.CommitTotal.ToUInt64())+" "+(s*p.CommitLimit.ToUInt64())')
    raw=raw.replace(b,'[Console]::WriteLine("PID $PID"); [Console]::Out.Flush(); '
        '$lease=[Diagnostics.Stopwatch]::StartNew(); for (; $lease.Elapsed.TotalSeconds -lt '+str(POLICY['collector_lease_seconds'])+';) {')
    payload=base64.b64encode(raw.encode('utf-16-le')).decode('ascii')
    return ['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',payload]


class Collector:
    def __init__(self,dest,command=None):
        self.dest=dest;self.command=collector_command() if command is None else command
        self.proc=None;self.latest=None;self.stamp=None;self.active=False;self.launches=0;self.failures=0;self.reaped=0
        self.backoff=1.;self.retry_at=0.;self.outage=None;self.outage_count=0;self.recoveries=0;self.max_outage=0.
        self.err=None;self.err_path=None;self.winpid=None;self.last_failure=None
        self.log=(dest/'windows_events.jsonl').open('x',encoding='utf-8')

    def event(self,label,**fields):
        self.log.write(io.dump(dict(unix=time.time(),event=label,launch=self.launches,**fields))+'\n');self.log.flush()

    def _spawn(self,now):
        self.launches+=1;self.started=now;self.this_stamp=None;self.winpid=None;self.buf=b''
        self.err_path=self.dest/f'windows_collector_{self.launches:04}.stderr.log'
        try:
            self.err=self.err_path.open('xb')
            self.proc=subprocess.Popen(self.command,stdout=subprocess.PIPE,stderr=self.err,stdin=subprocess.DEVNULL)
            os.set_blocking(self.proc.stdout.fileno(),False)
            self.event('collector_spawned',pid=self.proc.pid)
        except OSError as exc:self._failure(f'spawn: {exc}')

    def _close(self,reason):
        p=self.proc;self.active=False
        if p is not None:
            if p.poll() is None:
                try:p.terminate()
                except ProcessLookupError:pass
            try:rc=p.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:p.kill()
                except ProcessLookupError:pass
                rc=p.wait(timeout=2)
            self.proc=None;self.reaped+=1;p.stdout.close()
            self.event('collector_reaped',pid=p.pid,windows_pid=self.winpid,exit_code=rc,reason=reason)
        if self.err is not None:self.err.close();self.err=None
        return None if p is None else rc

    def _failure(self,reason):
        now=time.monotonic();self.failures+=1;self.last_failure=str(reason)
        rc=self._close(reason);tail=''
        if self.err_path is not None and self.err_path.exists():
            with self.err_path.open('rb') as f:
                f.seek(max(0,self.err_path.stat().st_size-1024));tail=f.read().decode('utf-8',errors='replace')
        self.retry_at=time.monotonic()+self.backoff
        self.event('collector_error',reason=reason,exit_code=rc,stderr_tail=tail,retry_after_seconds=self.backoff)
        self.backoff=min(POLICY['backoff_max_seconds'],self.backoff*2)
        if self.stamp is not None and self.outage is None:self._lost(now)

    def _lost(self,now):
        self.outage=self.stamp;self.outage_launch=self.launches;self.outage_count+=1
        self.event('telemetry_outage_started',sample_age_seconds=now-self.stamp,last_valid_commit_bytes=self.latest['windows_commit'])

    def _sample(self,line):
        if line.startswith(b'PID '):
            self.winpid=int(line.split()[1]);self.event('windows_pid',pid=self.winpid);return
        a,used,limit=map(int,line.split())
        if a<0 or used<0 or limit<=0:raise ValueError('invalid native performance counters')
        now=time.monotonic()
        if self.stamp is not None and now-self.stamp>POLICY['fresh_seconds'] and self.outage is None:self._lost(now)
        if self.outage is not None:
            age=now-self.outage;self.max_outage=max(self.max_outage,age);self.recoveries+=1
            self.event('telemetry_recovered',outage_seconds=age,retry_count=max(0,self.launches-1),restarts_during_outage=self.launches-self.outage_launch);self.outage=None
        self.latest=dict(windows_physical=a,windows_commit=limit-used);self.stamp=now;self.this_stamp=now;self.active=True;self.backoff=1.

    def tick(self,wait=0.):
        now=time.monotonic()
        if self.proc is None and now>=self.retry_at:self._spawn(now)
        if self.proc is not None:
            try:
                fd=self.proc.stdout.fileno()
                if select.select([fd],[],[],wait)[0]:
                    packet=os.read(fd,8192)
                    if not packet:raise EOFError('collector stdout EOF')
                    self.buf+=packet
                    if len(self.buf)>65536:raise ValueError('collector line too long')
                    while b'\n' in self.buf:
                        line,self.buf=self.buf.split(b'\n',1)
                        if line.strip():self._sample(line.strip())
                now=time.monotonic()
                if self.this_stamp is None and now-self.started>=POLICY['collector_start_seconds']:
                    self._failure('no initial sample from collector')
                elif self.this_stamp is not None and now-self.this_stamp>=POLICY['collector_stall_seconds']:
                    self._failure('collector stopped delivering samples')
            except BlockingIOError:pass
            except (EOFError,ValueError,OSError) as exc:self._failure(f'{type(exc).__name__}: {exc}')
        now=time.monotonic()
        if self.stamp is None:return None,None
        age=now-self.stamp
        if self.active and age<=POLICY['fresh_seconds']:return self.latest,age
        if self.outage is None:self._lost(now)
        return None,age

    def summary(self):
        return dict(launches=self.launches,retries=max(0,self.launches-1),failures=self.failures,reaped=self.reaped,
            outages=self.outage_count,recoveries=self.recoveries,max_outage_seconds=self.max_outage,last_error=self.last_failure)

    def close(self):
        try:
            if self.outage is not None:
                age=time.monotonic()-self.outage;self.max_outage=max(self.max_outage,age)
                self.event('outage_unresolved_at_exit',outage_seconds=age)
            self._close('phase_exit');self.event('collector_summary',**self.summary())
        finally:self.log.close()


def supervise(mode,fds,cfg):
    # Same resource policy and worker as the sealed supervisor; only observation/reconnect differs.
    import psutil
    env=formal.v3.assets.worker_env(io);nt=str(cfg['profile']['threads'] if mode=='train' else cfg['eval']['threads'])
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=nt,MKL_NUM_THREADS=nt,MALLOC_ARENA_MAX='2',
               MALLOC_TRIM_THRESHOLD_='131072',MALLOC_MMAP_THRESHOLD_='131072')
    d=OUT/'watchdog'/f'{time.time_ns()}-{mode}';d.mkdir(parents=True)
    run=io.digest(cfg); policy=dict(**POLICY,run_id=run,source_sha256=formal.m.hash_file(Path(__file__)),scope='external telemetry only')
    io.publish(d/'telemetry_policy.json',policy)
    samples=d/'samples.jsonl';before=trial.vm_events();start=time.monotonic();swap0=swap_peak=psutil.swap_memory().used
    peak=0;mins={};stop=None;rc=None;proc=None;collector=None;guard=sft.guard_lib.WindowsGuard();limits=cfg['guard']
    try:
        with ExitStack() as stack:
            # The sealed worker expects numeric Windows columns in its per-group telemetry input.
            # Gap rows are kept separately, never imputed or passed to that input.
            log=stack.enter_context(samples.open('x',encoding='utf-8'))
            gap_log=stack.enter_context((d/'windows_gap_samples.jsonl').open('x',encoding='utf-8'))
            collector=Collector(d);stack.callback(collector.close)
            if psutil.virtual_memory().available<limits['initial_wsl_available_bytes'] or swap0>64*MIB:raise MemoryError('Initial WSL memory/swap guard')
            initial_time=time.monotonic()
            while True:
                ws,_=collector.tick(.25)
                if ws is not None:break
                if time.monotonic()-initial_time>=POLICY['initial_timeout_seconds']:raise RuntimeError('No initial Windows sample after bounded retry')
                time.sleep(.1)
            if ws['windows_commit']<=0:raise MemoryError('Windows commit exhausted')
            print('TELEMETRY_READY',d.name,'windows_commit_bytes',ws['windows_commit'],'collector_start_count',collector.launches,flush=True)
            proc=subprocess.Popen([sys.executable,'-s','-B','-u','-m','scripts.thinking_grpo_v1_formal','worker',mode,str(samples)],
                                  cwd=io.ROOT,env=env,start_new_session=True,pass_fds=tuple(fds))
            print('MODEL_WORKER_STARTED',mode,proc.pid,d.name,flush=True);p=psutil.Process(proc.pid)
            while proc.poll() is None:
                try:ws,age=collector.tick();rss=p.memory_info().rss;info=trial.linux_process(proc.pid)
                except (psutil.NoSuchProcess,FileNotFoundError):break
                now=time.monotonic();av=psutil.virtual_memory().available;sw=psutil.swap_memory().used;swap_peak=max(swap_peak,sw)
                vm=trial.vm_events();psi=trial.pressure();full=psi.get('full',{}).get('avg10');peak=max(peak,rss,info.get('VmHWM',0))
                woom=vm.get('oom_kill',0)>before.get('oom_kill',0); last=collector.latest['windows_commit'] if collector.latest else None
                if ws is not None:
                    warnings,wstop=guard.sample(now,0,ws['windows_physical'],ws['windows_commit'],full if full is not None else 0.);grace=None
                else:
                    guard.since.clear();grace=blind_limit(last,av,woom,full)
                    warnings=['windows_telemetry_unavailable'];wstop='windows_telemetry_lost' if age is None or age>=grace else None
                res=dict(wsl_available=av,windows_physical=None,windows_commit=None)
                if ws is not None:res.update(ws)
                for k,n in res.items():
                    if n is not None:mins[k]=min(mins.get(k,n),n)
                sink=log if ws is not None else gap_log
                sink.write(io.dump(dict(unix=time.time(),rss=rss,peak_rss_bytes=peak,swap=sw,vmstat=vm,psi=psi,warnings=warnings,
                    windows_fresh=ws is not None,windows_sample_age_seconds=age,windows_last_valid_commit_bytes=last,
                    windows_outage_grace_seconds=grace,windows_retry_count=max(0,collector.launches-1),**res))+'\n');sink.flush()
                if woom:stop='wsl_oom_observed'
                elif rss>limits['wsl_rss_limit_bytes'] or av<limits['wsl_available_floor_bytes'] or sw-swap0>limits['max_swap_growth_bytes']:stop='wsl_resource_guard'
                elif now-start>7*86400:stop='phase_wall_limit'
                else:stop=wstop
                if stop:break
                time.sleep(.45)
    except (OSError,MemoryError,ValueError,RuntimeError,subprocess.SubprocessError,psutil.Error) as e:stop=f'watchdog:{e}'
    finally:
        if proc is not None:
            if proc.poll() is None:
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            rc=proc.wait()
    after=trial.vm_events();vm={k:after[k]-n for k,n in before.items() if k in after}
    if vm.get('oom_kill',0):stop=stop or 'wsl_oom_observed'
    io.publish(d/'receipt.json',dict(run_id=run,phase=mode,telemetry=d.name,exit_code=rc,stop=stop,
        wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,minima=mins,swap_baseline_bytes=swap0,swap_peak_bytes=swap_peak,
        vmstat_delta=vm,windows_telemetry=collector.summary() if collector else {},telemetry_policy=POLICY['id']))
    if rc!=0 or stop:
        formal.diagnostics.diagnostics(d/'failure.json',proc.pid if proc else None,before,after,rc,stop)
        raise RuntimeError(f'{mode} stopped: exit={rc}, reason={stop}, telemetry={d.name}')


if __name__=='__main__':
    if sys.argv[1:]!=['resume']:raise SystemExit('Usage: python -m scripts.thinking_grpo_v1_formal_recover resume')
    formal.supervise=supervise;formal.pipeline('resume')
