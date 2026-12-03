"""One-shot boundary pause for the already-running, non-cooperative V1 eval worker."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import sys
import time

from scripts.thinking_lora_sft_v1_eval_resume import OUT, io


def cmdline(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')


def pause(pid, parent, start):
    libc=ctypes.CDLL(None,use_errno=True)
    watch=libc.inotify_init1(os.O_CLOEXEC)
    if watch<0:raise OSError(ctypes.get_errno(),'inotify_init1')
    worker=os.pidfd_open(pid); supervisor=os.pidfd_open(parent); dest=None
    try:
        argv=cmdline(pid); par=cmdline(parent)
        if b'scripts.thinking_lora_sft_v1' not in argv or b'worker' not in argv or b'scripts.thinking_lora_sft_v1_eval_resume' not in par:
            raise ValueError('Not the selected evaluation worker and supervisor')
        actual_parent=next(int(l.split()[1]) for l in Path(f'/proc/{pid}/status').read_text().splitlines() if l.startswith('PPid:'))
        if actual_parent!=parent:raise ValueError('Worker/supervisor ancestry mismatch')
        request=Path(os.fsdecode(argv[-2]));req=io.read_json(request);cfg=io.read_json(OUT/'configuration.json')
        if request.parent.parent!=OUT/'watchdog' or req['mode']!='eval' or req['arm']!='clc' or req['run_id']!=io.digest(cfg):
            raise ValueError('Refusing to signal a foreign process or run')
        bundle=io.read_json(OUT/'splits.json'); batch=cfg['eval']['batch']; path=OUT/'generation/dev'/f'{start:03}-clc.json'
        if start not in range(0,len(bundle['dev'])-batch,batch):raise ValueError('Legacy one-shot must target a non-final CLC dev batch')
        identity=dict(run_id=req['run_id'],split='dev',start=start,arm='clc',samples_sha256=io.digest(bundle['dev'][start:start+batch]))
        dest=OUT/'pause'/f'{request.parent.name}-{start:03}.json'
        if path.exists():raise ValueError('Requested batch already published before watcher could arm; no signal sent')
        if libc.inotify_add_watch(watch,os.fsencode(path.parent),0x100|0x80)<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
        print('PAUSE_ARMED',start,pid,parent,path,flush=True)
        events=select.poll();events.register(watch,select.POLLIN);events.register(worker,select.POLLIN)
        sent=False
        while True:
            if path.is_file():
                # Worker fsyncs the complete temporary contents before linking. Make the linked entry durable ourselves.
                fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
                try:signal.pidfd_send_signal(worker,signal.SIGTERM);sent=True
                except ProcessLookupError:pass
                break
            ready=dict(events.poll())
            if watch in ready:os.read(watch,8192)
            if worker in ready and not path.is_file():break
        exited=select.poll();exited.register(worker,select.POLLIN);exited.register(supervisor,select.POLLIN)
        live={worker,supervisor}
        while live:
            for fd,_ in exited.poll():
                if fd in live:live.remove(fd);exited.unregister(fd)
        ok=False
        if path.is_file():
            q=io.read_json(path);ok=q['identity']==identity and q['digest']==io.digest(q['result'])
        receipt=request.parent/'receipt.json'; end=io.read_json(receipt) if receipt.exists() else None
        later=[p.name for p in path.parent.glob('*-clc.json') if int(p.name.split('-')[0])>start]
        status='paused' if ok and sent and end and end['exit_code']==-signal.SIGTERM and not end['stop'] and not later else 'exited_unconfirmed'
        io.publish(dest,dict(status=status,run_id=req['run_id'],worker_pid=pid,supervisor_pid=parent,
            boundary_batch=start,batch_verified=ok,worker_exited=True,supervisor_exited=True,signal_sent=sent,later_batches=later,
            worker_receipt=end,time=time.time(),mode='legacy atomic-boundary notification; subsequent batch entry race accepted'))
        print('PAUSE_FINISHED',status,dest,flush=True)
        return 0 if status=='paused' else 1
    finally:
        for fd in (watch,worker,supervisor):os.close(fd)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('worker',type=int);p.add_argument('supervisor',type=int);p.add_argument('start',type=int)
    a=p.parse_args();sys.exit(pause(a.worker,a.supervisor,a.start))

if __name__=='__main__':main()
