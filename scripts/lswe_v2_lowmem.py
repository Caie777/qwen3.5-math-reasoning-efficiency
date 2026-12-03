"""LSWE-DPO V2 continuation: exact grouped DeltaNet recomputation with a Windows headroom guard."""
import argparse
import base64
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

from scripts import lswe_v2 as v
from scripts import lswe_v1 as old

io = v.io
ROOT = v.BASE_ROOT / 'attempt-lowmem'
GIB = 2**30
HOST_MIN = 2*GIB
ABS_RSS = int(7.5*GIB)
GROUP_TOKENS = 128
BUDGET = 36*3600

# GetPerformanceInfo exposes physical Available and system-wide commit, not process-local pagefile quota.
HOST_PS = r'''
$ErrorActionPreference = 'Stop'
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class MEM {
 [StructLayout(LayoutKind.Sequential)] public struct PI {
  public uint cb; public UIntPtr CommitTotal, CommitLimit, CommitPeak, PhysicalTotal, PhysicalAvailable,
   SystemCache, KernelTotal, KernelPaged, KernelNonpaged, PageSize;
  public uint HandleCount, ProcessCount, ThreadCount;
 }
 [DllImport("psapi.dll",SetLastError=true)] public static extern bool GetPerformanceInfo(out PI a, uint size);
 public static string Sample() {
  PI p; if (!GetPerformanceInfo(out p,(uint)Marshal.SizeOf(typeof(PI)))) throw new System.ComponentModel.Win32Exception();
  ulong s=p.PageSize.ToUInt64(); return (s*p.PhysicalAvailable.ToUInt64())+" "+(s*(p.CommitLimit.ToUInt64()-p.CommitTotal.ToUInt64()));
 }
}
"@
for (;;) { [Console]::WriteLine([MEM]::Sample()); [Console]::Out.Flush(); Start-Sleep -Milliseconds 320 }
'''


def grouped_rule(original, query, key, value, g, beta, chunk_size=64, initial_state=None,
                 output_final_state=False, use_qk_l2norm_in_kernel=False):
    import torch
    from torch.utils.checkpoint import checkpoint
    if chunk_size!=64:raise ValueError('Unexpected pinned DeltaNet kernel tile')
    n=query.shape[1]
    if n<=GROUP_TOKENS:
        return original(query,key,value,g,beta,chunk_size=chunk_size,initial_state=initial_state,
                        output_final_state=output_final_state,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
    state=initial_state
    def group(q,k,z,g,b,carry):
        return original(q,k,z,g,b,chunk_size=chunk_size,initial_state=carry,
                        output_final_state=True,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
    out=[]
    for i in range(0,n,GROUP_TOKENS):
        a=slice(i,i+GROUP_TOKENS)
        args=(query[:,a],key[:,a],value[:,a],g[:,a],beta[:,a],state)
        if torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in args):
            # Reentrant only for this pure subgraph; body uses backward(), never autograd.grad on these graphs.
            z,state=checkpoint(group,*args,use_reentrant=True,preserve_rng_state=False)
        else:z,state=group(*args)
        out.append(z)
    return torch.cat(out,dim=1),state if output_final_state else None


class Editable(v.Editable):
    def __init__(self):
        from functools import partial
        super().__init__()
        self.unwrapped=[];self.stage='load'; self.samples={}
        for i,layer in enumerate(self.body.layers):
            if i<15:continue
            linear=getattr(layer,'linear_attn',None)
            if linear is not None:
                conf=linear.chunk_gated_delta_rule
                if conf.__name__!='torch_chunk_gated_delta_rule':raise ValueError('Expected pinned Torch DeltaNet kernel')
                self.unwrapped.append((linear,conf));linear.chunk_gated_delta_rule=partial(grouped_rule,conf)
                linear.register_forward_pre_hook(lambda _m,_args,l=i:self.memory(f'{self.stage}:linear_before_L{l}'))
                linear.register_forward_hook(lambda _m,_args,_out,l=i:self.memory(f'{self.stage}:linear_after_L{l}'))
        if not self.unwrapped:raise ValueError('No DeltaNet modules optimized')
        self.memory('resident_after_load')

    def memory(self,key):
        rss=self.e.process.memory_info().rss
        self.samples[key]=max(self.samples.get(key,0),rss)

    def logp(self,p,reply,*,grad=False):
        self.stage=f'{"grad" if grad else "nograd"}:{len(p)+len(reply)}';self.memory(self.stage+':begin')
        out=super().logp(p,reply,grad=grad);self.memory(self.stage+':head_end');return out

    def subgraph_enabled(self,flag):
        from functools import partial
        for m,f in self.unwrapped:m.chunk_gated_delta_rule=partial(grouped_rule,f) if flag else f


class Host:
    def __enter__(self):
        data=base64.b64encode(HOST_PS.encode('utf-16-le')).decode()
        self.proc=subprocess.Popen(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',data],stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL)
        self.fd=self.proc.stdout.fileno();os.set_blocking(self.fd,False);self.buffer=b'';self.latest=None;self.stamp=0.
        return self

    def poll(self,wait=0):
        if select.select([self.fd],[],[],wait)[0]:
            data=os.read(self.fd,8192)
            if not data:raise RuntimeError('Windows memory sampler stopped')
            self.buffer+=data
            while b'\n' in self.buffer:
                item,self.buffer=self.buffer.split(b'\n',1)
                if item.strip():
                    a,c=map(int,item.strip().split());self.latest=(a,c);self.stamp=time.monotonic()
        return self.latest

    def __exit__(self,*exc):
        self.proc.terminate()
        try:self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
        self.proc.stdout.close()


def watched(args,fd,deadline,limit,cfg):
    import psutil
    env=old.v3.assets.worker_env(io);env.update(cfg['allocator']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=str(old.THREADS),MKL_NUM_THREADS=str(old.THREADS))
    vm=psutil.virtual_memory();sw0=psutil.swap_memory().used
    if vm.available<5*GIB or sw0>64*2**20:raise RuntimeError('Initial WSL memory/swap guard')
    cmd=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v2_lowmem','worker',*map(str,args)]
    peak=0;avail=vm.available;sw=sw0;physical=2**64;commit=2**64;t0=time.time();stop=None;rc=None
    with Host() as host:
        if host.poll(8) is None or min(host.latest)<HOST_MIN:raise RuntimeError(f'Windows initial host memory unverified/low: {host.latest}')
        p=subprocess.Popen(cmd,cwd=io.ROOT,env=env,start_new_session=True,pass_fds=(fd,)); proc=psutil.Process(p.pid)
        try:
            while p.poll() is None:
                try:
                    host.poll();a,c=host.latest;physical=min(physical,a);commit=min(commit,c)
                    rss=proc.memory_info().rss
                except psutil.NoSuchProcess:break
                except (RuntimeError,OSError,ValueError):stop='windows_sampler_unavailable';break
                vm=psutil.virtual_memory();peak=max(peak,rss);avail=min(avail,vm.available);sw=max(sw,psutil.swap_memory().used)
                if time.time()>=min(deadline,t0+limit):stop='deadline';break
                if min(a,c)<HOST_MIN:stop='windows_headroom_below_2gib';break
                if time.monotonic()-host.stamp>2:stop='windows_sample_stale';break
                if rss>ABS_RSS or vm.available<int(1.75*GIB) or sw-sw0>48*2**20:stop='wsl_resource_guard';break
                time.sleep(.12)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=3)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
            rc=p.wait()
    receipt=dict(worker=list(args),exit_code=rc,stop=stop,seconds=time.time()-t0,peak_rss_bytes=peak,minimum_available_bytes=avail,
         minimum_windows_physical_bytes=physical,minimum_windows_commit_headroom_bytes=commit,swap_growth_bytes=sw-sw0,activation_disk_offload_bytes=0)
    path=ROOT/'watchdog'/f'{time.time_ns()}.json';io.publish(path,receipt)
    if rc or stop:raise RuntimeError(f'{args}: {stop}, rc={rc}, receipt={path.name}')
    return receipt


def short(e,row):
    """Dense unmodified DeltaNet vs grouped backward, crossing a real 64-token boundary."""
    import torch as t
    import torch.nn.functional as f
    p=e.prompt(row); n=max(18,GROUP_TOKENS-len(p)+18)
    replies=[row['positive'][:n],row['negative'][:n+3]]
    initial=t.linspace(-.035,.035,8);values=[];grads=[];updated=[]
    def dense(reply):
        ids=t.tensor([p+reply[:-1]],dtype=t.long)
        h=e.body(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,len(p)-1:]
        return -sum(f.cross_entropy(e.head(h[i:i+8]),t.tensor(reply[i:i+8]),reduction='sum') for i in range(0,len(reply),8))
    e.subgraph_enabled(False)
    refs=[e.logp(p,r)[0] for r in replies]
    for optimized in (False,True):
        with t.no_grad():e.theta.copy_(initial)
        opt=t.optim.AdamW([e.theta],lr=old.LR,weight_decay=0.);e.subgraph_enabled(optimized)
        if optimized:values.append(e.loss('dpo',{**row,'positive':replies[0],'negative':replies[1]},refs)['loss'])
        else:
            e.e.model.eval();c=dense(replies[0]);r=dense(replies[1]);z=-f.logsigmoid(old.BETA*((c-r)-(refs[0]-refs[1])))
            z.backward();values.append(float(z.detach()));del c,r,z
        grads.append(e.theta.grad.detach().clone());opt.step();updated.append(e.theta.detach().clone());opt.zero_grad(set_to_none=True);v.release(True)
    t.testing.assert_close(grads[0],grads[1],rtol=2e-3,atol=1e-5)
    t.testing.assert_close(updated[0],updated[1],rtol=0,atol=1e-5)
    if abs(values[0]-values[1])>2e-4:raise ValueError('Short DPO loss not equivalent')
    return dict(loss_delta=abs(values[0]-values[1]),gradient_max_delta=float((grads[0]-grads[1]).abs().max()),
                update_max_delta=float((updated[0]-updated[1]).abs().max()),full_lengths=[len(p)+len(r) for r in replies])


def smoke(name,b,cfg):
    v.setup_worker(time.time()+3600);schema=io.read_json(ROOT/'lengths.json');spec=schema['probes'][name]
    r=b[spec['split']][spec['index']];e=Editable();t=e.t
    def step():
        if name=='equivalence':return short(e,r)
        p=e.prompt(r);opt=t.optim.AdamW([e.theta],lr=old.LR,weight_decay=0.)
        s=time.perf_counter();refs=[e.logp(p,r[k])[0] for k in ('positive','negative')];ref_seconds=time.perf_counter()-s
        opt.zero_grad(set_to_none=True);s=time.perf_counter();m=e.loss('dpo',r,refs);g,n=old.grad_audit(e,opt)
        if abs(m['margin'])>1e-8:raise ValueError('Wrong initial margin')
        return dict(metrics=m,alpha=old.alpha(e.theta.detach()).tolist(),grad=g,grad_norm=n,reference_seconds=ref_seconds,step_seconds=time.perf_counter()-s)
    result,perf=old.measure(e,step)
    ok=perf['lifetime_rss_bytes']<=ABS_RSS
    rc=dict(status='passed' if ok else 'failed',run_id=io.digest(cfg),sample=spec,activation_disk_offload_bytes=0,stage_rss=e.samples,**result,**perf)
    io.publish(ROOT/'smoke'/f'{name}.json',rc)
    print('COMPLETE PROBE',name,rc['status'],round(perf['seconds'],2),round(perf['lifetime_rss_bytes']/GIB,3),flush=True)


original_config=v.configuration
original_plan=v.make_plan


def configuration():
    cfg,check=original_config()
    protocol=ROOT/'PROTOCOL.md'; source=Path(__file__)
    fingerprint={str(f):old.aa.sha(f) for f in (protocol,source,v.BASE_ROOT/'lengths.json')}
    cfg.update(group_tokens=GROUP_TOKENS,windows_min_bytes=HOST_MIN,exact_gdn=True,lowmem_fingerprints=fingerprint)
    def seal():
        check()
        if any(old.aa.sha(Path(f))!=h for f,h in fingerprint.items()):raise ValueError('Low-memory implementation or inputs changed')
    return cfg,seal


def probes(b,cfg,fd):
    io.immutable_json(ROOT/'preflight_configuration.json',cfg)
    lengths=io.read_json(v.BASE_ROOT/'lengths.json');io.immutable_json(ROOT/'lengths.json',lengths)
    for name in ('equivalence','near4200','longest'):
        dst=ROOT/'smoke'/f'{name}.json'; aud=ROOT/'smoke'/f'{name}-safety.json'
        if aud.exists() and dst.exists():
            if io.read_json(aud)['status']=='failed' and name=='equivalence':break
            continue
        if dst.exists():raise RuntimeError('Interrupted before probe safety receipt; preserve and use a fresh attempt')
        try:
            stats=watched(('smoke',name),fd,time.time()+2400,2300,cfg)
            if io.read_json(dst)['status']!='passed':raise RuntimeError('Exceeded lifetime RSS limit')
            io.publish(aud,dict(status='passed',**stats))
        except RuntimeError as err:
            if not dst.exists():io.publish(dst,dict(status='failed',run_id=io.digest(cfg),sample=lengths['probes'][name],reason=str(err)))
            io.publish(aud,dict(status='failed',reason=str(err)))
            print('PROBE STOP',name,str(err),flush=True)
            if name=='equivalence':break


def make_plan(cfg):
    for name in ('equivalence','near4200','longest'):
        path=ROOT/'smoke'/f'{name}-safety.json'
        if not path.exists() or io.read_json(path)['status']!='passed':return dict(status='blocked',reason=f'Low-memory and Windows safety gate not passed: {name}')
    return original_plan(cfg)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('smoke','plan','start','resume','worker'));p.add_argument('args',nargs='*');args=p.parse_args()
    b=v.sealed_data(); v.ROOT=ROOT;v.RSS=ABS_RSS;v.RSS_TIER='7.5';v.BUDGET=BUDGET
    v.configuration=configuration;v.make_plan=make_plan;v.probes=probes;v.watched=watched
    if args.action=='worker':
        if args.args[0]=='smoke':smoke(args.args[1],b,io.read_json(ROOT/'preflight_configuration.json'));return
        cfg=io.read_json(ROOT/'configuration.json');deadline=io.read_json(ROOT/'budget.json')['deadline'];v.setup_worker(deadline)
        if args.args[0]=='train':
            import random
            import numpy as np
            random.seed(old.SEED);np.random.seed(old.SEED);old.Editable=Editable
            old.training('dpo',cfg,b,io.read_json(ROOT/'execution_plan.json'))
        elif args.args[0]=='eval':old.eval_batch(args.args[1],args.args[2],int(args.args[3]),cfg,b)
        else:p.error('Unknown worker')
    elif args.action=='plan':
        cfg,_=configuration();print(json.dumps(make_plan(cfg),ensure_ascii=False))
    else:v.runner(args.action,b)


if __name__=='__main__':main()
