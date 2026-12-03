"""One-shot Linux pause at a GRPO durable commit or a fixed deadline, without changing the experiment."""
import argparse
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import select
import signal
import subprocess
import time

from scripts import thinking_grpo_v1_formal as f

OUT,io=f.OUT,f.io
SOCKET='thinking-grpo-v1-formal'


def read_args(pid):return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[:-1]


def ppid(pid):
    return next(int(x.split()[1]) for x in Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('PPid:'))


def exited(fd,seconds=0):
    p=select.poll();p.register(fd,select.POLLIN)
    return bool(p.poll(math.ceil(seconds*1000)))


def syncdir(path):
    if not path.is_dir():return
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def check_commit(cfg):
    import random
    import torch
    run=io.digest(cfg); _,state=f.online.load_state(torch,OUT,run); cursor=state['cursor']; version=state['policy_version']
    if (state['reference_hash'],state['frozen_hash'])!=(cfg['pilot_reference_hash'],cfg['pilot_frozen_hash']):raise ValueError('Checkpoint reference identity')
    torch.Generator().set_state(state['torch_rng']);random.Random().setstate(state['python_rng'])
    opt=state['optimizer']; params=[torch.nn.Parameter(t.clone()) for t in state['adapter'].values()]
    opt_live=torch.optim.AdamW(params,lr=cfg['lr']);opt_live.load_state_dict(opt)
    if {int(x['step']) for x in opt['state'].values()}!=({version} if version else set()):raise ValueError('Optimizer steps do not match policy version')
    if version and len(opt_live.state)!=len(params):raise ValueError('Incomplete checkpoint optimizer')
    files={p.name for p in (OUT/'groups').glob('*.json')}; needed={f'{i:03}.json' for i in range(cursor)}
    pending=bool(cursor and files==needed-{f'{cursor-1:03}.json'})
    if not pending:f.online.verify_history(OUT,state)
    # A signal between journal commit and receipt export is valid: the unchanged resume runner repairs it.
    return dict(committed=cursor,updates=version,adapter_hash=state['adapter_hash'],receipt_export_repaired_on_resume=pending)


def collector_status(d):
    flags={};win=None
    log=d/'windows_events.jsonl'
    if log.exists():
        for line in log.read_text().splitlines():
            try:r=json.loads(line)
            except ValueError:continue
            if r['event']=='collector_spawned':flags[r['launch']]=r['pid']
            elif r['event']=='collector_reaped':
                flags.pop(r['launch'],None);win=r['windows_pid'] or win
    if log.exists() and not flags and win is not None:
        try:
            q=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',
                f'if (Get-Process -Id {win} -ErrorAction SilentlyContinue) {{ "alive" }} else {{ "gone" }}'],
                capture_output=True,timeout=8)
            native=q.stdout.strip().decode('ascii',errors='replace') if q.returncode==0 else 'unverified'
        except (OSError,subprocess.SubprocessError):native='unverified'
    else:native='unverified'
    return dict(collector_unreaped=flags,native_sampler_pid=win,native_sampler_status=native)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--worker',type=int,required=True);p.add_argument('--supervisor',type=int,required=True)
    p.add_argument('--pane',type=int,required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--deadline',required=True);p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    deadline=datetime.fromisoformat(a.deadline)
    if deadline.tzinfo is None or not 1<=a.target<512:raise ValueError('Invalid pause target/deadline')
    cfg=io.read_json(OUT/'configuration.json');run=io.digest(cfg);fds=[]
    libc=ctypes.CDLL(None,use_errno=True)
    try:
        w,s,b=[os.pidfd_open(pid) for pid in (a.worker,a.supervisor,a.pane)];fds.extend((w,s,b))
        args=read_args(a.worker);supervisor=read_args(a.supervisor)
        if args[-4:-1]!=[b'scripts.thinking_grpo_v1_formal',b'worker',b'train'] or not any(x in supervisor for x in
            (b'scripts.thinking_grpo_v1_formal_recover',b'scripts.thinking_grpo_v1_formal')) or ppid(a.worker)!=a.supervisor or ppid(a.supervisor)!=a.pane:
            raise ValueError('Refusing to signal an unrelated process')
        sampler=Path(os.fsdecode(args[-1])).resolve();d=sampler.parent
        if d.parent!=OUT/'watchdog' or sampler.name!='samples.jsonl':raise ValueError('Unrelated watchdog')
        watch=libc.inotify_init1(os.O_CLOEXEC)
        if watch<0:raise OSError(ctypes.get_errno(),'inotify_init1')
        fds.append(watch); group=OUT/'groups'/f'{a.target-1:03}.json'
        if libc.inotify_add_watch(watch,os.fsencode(group.parent),0x100|0x80)<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
        events=select.poll();events.register(watch,select.POLLIN);events.register(w,select.POLLIN)
        print('PAUSE_ARMED',a.target,deadline.isoformat(),a.worker,run,flush=True)
        sent=None
        while True:
            if exited(w):reason='worker_already_exited';break
            if group.is_file():
                q=io.read_json(group)
                if (q['run_id'],q['index'])!=(run,a.target-1):raise ValueError('Foreign target commit')
                syncdir(group.parent);reason='durable_target_reached';break
            left=deadline.timestamp()-time.time()
            if left<=0:reason='deadline_transaction_stop';break
            ready=dict(events.poll(math.ceil(left*1000)))
            if watch in ready:os.read(watch,65536)
        if reason!='worker_already_exited':
            try:signal.pidfd_send_signal(w,signal.SIGTERM);sent='SIGTERM'
            except ProcessLookupError:pass
        if not exited(w,15):
            try:signal.pidfd_send_signal(w,signal.SIGKILL);sent='SIGKILL_after_grace'
            except ProcessLookupError:pass
        worker_gone=exited(w,8); supervisor_gone=exited(s,70); pane_gone=exited(b,8)
        tmux_gone=subprocess.run(['tmux','-L',SOCKET,'has-session','-t','='+SOCKET],capture_output=True).returncode!=0
        mon=collector_status(d) if supervisor_gone else dict(collector_unreaped={'supervisor':a.supervisor},native_sampler_status='unverified')
        # Ensure the winning atomic journal rename is durable even if a deadline signal fell before directory fsync.
        for path in (OUT/'journal',OUT/'groups',OUT/'checkpoints'):syncdir(path)
        try: commit=check_commit(cfg) if worker_gone else {'error':'Worker still active'}
        except Exception as exc:commit={'error':str(exc)}
        confirmed=worker_gone and supervisor_gone and pane_gone and tmux_gone and not mon['collector_unreaped'] and mon['native_sampler_status']=='gone' and 'error' not in commit
        receipt=dict(status='paused' if confirmed else 'exit_unconfirmed',reason=reason,signal=sent,run_id=run,target=a.target,deadline=deadline.isoformat(),
            worker_exited=worker_gone,supervisor_exited=supervisor_gone,training_pane_exited=pane_gone,training_tmux_exited=tmux_gone,
            watchdog=d.name,verified_state=commit,resources=mon)
        io.immutable_json(a.receipt,receipt)
        print('PAUSE_FINISHED',receipt['status'],commit,a.receipt,flush=True)
        return 0 if confirmed else 1
    finally:
        for fd in fds:os.close(fd)


if __name__=='__main__':raise SystemExit(main())
