"""Verify and fence the frozen prefix without altering the DPO objective."""
import argparse
import fcntl
import functools
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts import lswe_v2_resource_trial as trial

low,v,old,io=trial.low,trial.v,trial.old,trial.io
ROOT=v.BASE_ROOT/'attempt-prefix-bounded'
GIB=2**30
ORIGINAL_CONFIG=v.configuration


def metadata(x):
    if isinstance(x,(list,tuple)):x=x[0]
    if not hasattr(x,'requires_grad'):return {}
    return dict(requires_grad=x.requires_grad,grad_fn=type(x.grad_fn).__name__ if x.grad_fn is not None else None,
                tensor_bytes=x.numel()*x.element_size(),shape=list(x.shape))


def fence(model,body,embedding,torch,observe=None):
    layers=body.layers
    model.disable_input_require_grads()
    def wrap(mod,label):
        forward=mod.forward
        @functools.wraps(forward)
        def frozen(*a,**k):
            with torch.no_grad():
                out=forward(*a,**k)
                if not isinstance(out,torch.Tensor):raise TypeError('Unexpected frozen-layer output')
                if torch.is_grad_enabled() or out.requires_grad or out.grad_fn is not None:
                    raise ValueError(f'Frozen forward retained autograd at {label}')
                if observe is not None:observe(label,torch.is_grad_enabled())
            return out.detach()
        mod.forward=frozen
    wrap(embedding,'embedding')
    for i,layer in enumerate(layers[:15]):
        layer.gradient_checkpointing=False;wrap(layer,i)
    def edge(_m,args,kwargs):
        if args:
            x=args[0];args=(x.detach(),*args[1:])
        elif 'hidden_states' in kwargs:
            x=kwargs['hidden_states'];kwargs={**kwargs,'hidden_states':x.detach()}
        else:raise ValueError('Layer 15 hidden-state ABI mismatch')
        if x.requires_grad or x.grad_fn is not None:raise ValueError('Frozen prefix leaked an autograd graph')
        return args,kwargs
    layers[15].register_forward_pre_hook(edge,with_kwargs=True)
    if not all(layer.gradient_checkpointing for layer in layers[15:]):raise ValueError('Suffix checkpointing disabled')


def bound_workspaces(edit):
    """Retain the exact checkpoint values; use FP32 math, but only materialize the current linear."""
    t=edit.t;model=edit.e.model
    from functools import partial
    for layer in edit.body.layers[:15]:
        linear=getattr(layer,'linear_attn',None)
        if linear is not None:
            kernel=linear.chunk_gated_delta_rule
            if kernel.__name__!='torch_chunk_gated_delta_rule':raise ValueError('Unexpected prefix DeltaNet kernel')
            linear.chunk_gated_delta_rule=partial(low.grouped_rule,kernel)
        layer.register_forward_pre_hook(lambda *_:v.release())
    edited={id(part['weight']) for part in edit.parts}
    shared={id(model.get_input_embeddings().weight),id(edit.head.weight)}
    saved=0;count=0
    def packed_forward(module,x):
        return t.nn.functional.linear(x,module.weight.float(),module.bias)
    with t.no_grad():
        for m in edit.body.layers.modules():
            if type(m) is not t.nn.Linear or m.weight.requires_grad or m.weight.numel()<256*1024:continue
            if id(m.weight) in edited|shared or m.weight.dtype!=t.float32:continue
            backing=m.weight.to(t.bfloat16)
            if not t.equal(backing.float(),m.weight):continue
            saved+=m.weight.numel()*2;count+=1
            m.weight.data=backing
            m.forward=partial(packed_forward,m)
    v.release(True)
    return dict(packed_linear_count=count,packed_storage_savings_bytes=saved,linear_compute_dtype='float32')


class Editable(trial.MeasuredEditable):
    def __init__(self,baseline_row=None):
        super().__init__()
        e=self.e;t=self.t;m=e.model;embedding=m.get_input_embeddings();self.traces=[];self.prefix_fixed=False
        self.prefix_modes={}
        self.audit=dict(original_input_grad_hooks=len(getattr(m,'_require_grads_hooks',[])),
            original_legacy_hook=hasattr(m,'_require_grads_hook'),embedding_weight_trainable=embedding.weight.requires_grad,
            original_checkpoints=[bool(l.gradient_checkpointing) for l in self.body.layers],
            trainable=[(k,p.numel()) for k,p in m.named_parameters() if p.requires_grad])
        if self.audit['trainable']!=[('lswe_theta',8)] or self.audit['embedding_weight_trainable']:
            raise ValueError('Weights no longer frozen as expected')
        def hook(label):
            def record(mod,args,out):
                row=dict(layer=label,grad_enabled_at_hook=t.is_grad_enabled(),training=mod.training,
                         grad_enabled_in_frozen_forward=self.prefix_modes.get(label),checkpoint=bool(getattr(mod,'gradient_checkpointing',False)),rss=e.process.memory_info().rss,**metadata(out))
                self.traces.append(row)
                trial.event('tensor_metadata',True,**row)
                if self.prefix_fixed and label in ('embedding',*range(15)) and (row['requires_grad'] or row['grad_fn'] or row['grad_enabled_in_frozen_forward'] is not False):
                    raise ValueError(f'Unexpected frozen graph at {label}')
            return record
        embedding.register_forward_hook(hook('embedding'))
        for i,l in enumerate(self.body.layers):l.register_forward_hook(hook(i))
        if baseline_row is not None:
            p=self.prompt(baseline_row);n=max(18,low.GROUP_TOKENS-len(p)+18)
            row={**baseline_row,'positive':baseline_row['positive'][:n],'negative':baseline_row['negative'][:n+3]}
            self.short_inputs=(row,p,[self.logp(p,row[k])[0] for k in ('positive','negative')])
            trial.phase='unfenced-standard-dpo'
            self.baseline=self.dpo_probe(*self.short_inputs,baseline=True)
            self.audit['old_short_layers']=list(self.traces);self.traces.clear();v.release(True)
        fence(m,self.body,embedding,t,self.prefix_modes.__setitem__);self.prefix_fixed=True
        self.audit.update(bound_workspaces(self))
        self.audit.update(fixed_input_grad_hooks=len(getattr(m,'_require_grads_hooks',[])),
            output_hidden_states_disabled=not bool(getattr(self.body.config,'output_hidden_states',False)),
            fixed_checkpoints=[bool(l.gradient_checkpointing) for l in self.body.layers])
        if self.audit['fixed_input_grad_hooks'] or not self.audit['output_hidden_states_disabled']:
            raise ValueError('Embedding hooks or hidden state collection remain enabled')


    def dpo_probe(self,row,p,refs,*,baseline):
        t=self.t;f=t.nn.functional
        with t.no_grad():self.theta.copy_(t.linspace(-.035,.035,8))
        opt=t.optim.AdamW([self.theta],lr=old.LR,weight_decay=0.)
        self.e.model.train(True)
        replies=[row[k] for k in ('positive','negative')];hidden=[];logps=[]
        for reply in replies:
            h=self.body(input_ids=t.tensor([p+reply[:-1]]),use_cache=False,
                        output_hidden_states=False,return_dict=True).last_hidden_state
            hidden.append(h.detach())
            if baseline:
                h=h[0,len(p)-1:]
                logps.append(-sum(f.cross_entropy(self.head(h[i:i+8]).float(),t.tensor(reply[i:i+8]),reduction='sum') for i in range(0,len(reply),8)))
            del h
        if baseline:
            c,r=logps;loss=-f.logsigmoid(old.BETA*((c-r)-(refs[0]-refs[1])));loss.backward()
            values=[float(x.detach()) for x in (c,r,loss)]
        else:
            out=self.loss('dpo',row,refs)
            values=[out[k] for k in ('chosen_logp','rejected_logp','loss')]
        g,_=old.grad_audit(self,opt);updated=self.theta.detach().clone();opt.zero_grad(set_to_none=True)
        return hidden,values,t.tensor(g),updated

    def verify_short(self):
        t=self.t;before=self.baseline;after=self.dpo_probe(*self.short_inputs,baseline=False)
        for a,b in zip(before[0],after[0]):t.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
        t.testing.assert_close(t.tensor(before[1][:2]),t.tensor(after[1][:2]),rtol=0,atol=3e-4)
        t.testing.assert_close(t.tensor(before[1][2]),t.tensor(after[1][2]),rtol=0,atol=2e-4)
        t.testing.assert_close(before[2],after[2],rtol=2e-3,atol=1e-5)
        t.testing.assert_close(before[3],after[3],rtol=0,atol=1e-5)
        row,p,_=self.short_inputs
        return dict(full_lengths=[len(p)+len(row[k]) for k in ('positive','negative')],hidden_max_delta=max(float((a-b).abs().max()) for a,b in zip(before[0],after[0])),
                    logp_max_delta=max(abs(a-b) for a,b in zip(before[1][:2],after[1][:2])),
                    loss_delta=abs(before[1][2]-after[1][2]),baseline_gradient=before[2].tolist(),fixed_gradient=after[2].tolist(),
                    gradient_max_delta=float((before[2]-after[2]).abs().max()),update_max_delta=float((before[3]-after[3]).abs().max()))


def config():
    cfg,_=ORIGINAL_CONFIG(); assets=(Path(__file__),Path(trial.__file__),Path(low.__file__),ROOT/'PROTOCOL.md',v.BASE_ROOT/'lengths.json')
    cfg.update(frozen_prefix='disable enable_input_require_grads hook; no_grad embedding and layers 0–14; detach L15 input',
               group_tokens=low.GROUP_TOKENS,prefix_fingerprints={p.name:old.aa.sha(p) for p in assets},
               guard='sustained conservative guard with hard OOM stops',exact_linear_storage='BF16 only when FP32 roundtrip exact; FP32 compute; edited matrices untouched',grouped_frozen_prefix=True)
    return cfg


def worker(name):
    b=v.sealed_data();cfg=io.read_json(ROOT/'configuration.json');lengths=io.read_json(v.BASE_ROOT/'lengths.json')
    spec=lengths['probes'][{'short':'equivalence','chosen3346':'near4200','pair4198':'near4200','pair4235':'longest'}[name]];row=b[spec['split']][spec['index']]
    trial.marker_file=Path(os.environ['LSWE_TRIAL_EVENTS']);trial.event('worker_start',True)
    trial.instrument_engine();v.setup_worker(time.time()+7200);old.grad_audit=trial.step_wrapper(old.grad_audit)
    e=Editable(row if name=='short' else None);p=e.prompt(row);t=e.t
    def run():
        if name=='short':return e.verify_short()
        actual=[len(p)+len(row[k]) for k in ('positive','negative')]
        if actual!=[spec['chosen'],spec['rejected']]:raise ValueError('Frozen probe length drift')
        if name=='chosen3346':
            if len(p)+len(row['positive'])!=3346:raise ValueError('Chosen length drift')
            lp,state=e.logp(p,row['positive'],grad=True)
            if not state[0].requires_grad or not math.isfinite(lp):raise ValueError('Suffix graph missing or nonfinite likelihood')
            return dict(chosen_logp=lp,chosen_total_tokens=3346,suffix=metadata(state[0]))
        opt=t.optim.AdamW([e.theta],lr=old.LR,weight_decay=0.);opt.zero_grad(set_to_none=True)
        start=time.perf_counter();ref=[e.logp(p,row[k])[0] for k in ('positive','negative')];reference_seconds=time.perf_counter()-start
        start=time.perf_counter();out=e.loss('dpo',row,ref);g,n=old.grad_audit(e,opt);step_seconds=time.perf_counter()-start
        if abs(out['margin'])>1e-8:raise ValueError('Reference initialization differs')
        return dict(metrics=out,gradient=g,gradient_norm=n,alpha=old.alpha(e.theta.detach()).tolist(),optimizer_completed=True,reference_seconds=reference_seconds,step_seconds=step_seconds,full_lengths=actual)
    result,perf=old.measure(e,run)
    grad_rows=[r for r in e.traces if r['training'] and r['grad_enabled_at_hook']]
    if not {'embedding',*range(15)}<={r['layer'] for r in grad_rows}:raise ValueError('Incomplete prefix trace on gradient path')
    if not any(r['layer']==15 and r['requires_grad'] for r in grad_rows):raise ValueError('Layer-15 edit lost graph')
    io.publish(ROOT/'probes'/f'{name}.json',dict(sample=spec,audit=e.audit,fixed_layers=e.traces,run_id=io.digest(cfg),**result,**perf))
    trial.event('probe_completed',True,name=name)
    print('PASSED',name,round(perf['seconds'],2),round(perf['lifetime_rss_bytes']/GIB,3),flush=True)


def watched(name,fd,cfg):
    import psutil
    dest=ROOT/'telemetry'/name;dest.mkdir(parents=True,exist_ok=False);events=dest/'events.jsonl'
    env=old.v3.assets.worker_env(io);env.update(cfg['allocator']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='12',MKL_NUM_THREADS='12',LSWE_TRIAL_EVENTS=str(events))
    t0=time.monotonic();before=trial.vm_events();cause=None;peak=0;minima={};violations={};start_swap=psutil.swap_memory().used
    with trial.Host() as host:
        host.poll(12)
        if not host.latest:raise RuntimeError('Could not establish Windows telemetry')
        cmd=[sys.executable,'-s','-B','-u','-m','scripts.lswe_v2_prefix','worker',name]
        p=subprocess.Popen(cmd,cwd=io.ROOT,start_new_session=True,env=env,pass_fds=(fd,));proc=psutil.Process(p.pid)
        try:
            with (dest/'samples.jsonl').open('x',encoding='utf-8') as log:
                while p.poll() is None:
                    try:
                        host.poll();mi=proc.memory_info();info=trial.linux_process(p.pid)
                    except (psutil.NoSuchProcess,FileNotFoundError):break
                    now=time.monotonic(); peak=max(peak,mi.rss,info.get('VmHWM',0));win=host.latest
                    vm=psutil.virtual_memory();sw=psutil.swap_memory();m=dict(wsl_available=vm.available,windows_physical=win['available_physical'],windows_commit=win['commit_remaining'])
                    for k,val in m.items():minima[k]=min(minima.get(k,val),val)
                    snap=dict(unix=time.time(),elapsed=now-t0,rss=mi.rss,peak_rss=peak,vms=mi.vms,process=info,
                              swap_used=sw.used,windows=win,vmstat=trial.vm_events(),pressure=trial.pressure(),event=trial.latest_event(events),**m)
                    log.write(io.dump(snap)+'\n');log.flush();os.fsync(log.fileno())
                    # Grace periods prevent an ordinary one-off pressure sample from aborting a probe.
                    for k,bad,grace in [('rss_hard_stop',mi.rss>int(8.5*GIB),0),('wsl_hard_stop',vm.available<768*2**20,0),('rss',mi.rss>int(7.5*GIB),4),('windows',min(m['windows_physical'],m['windows_commit'])<GIB,8),
                         ('wsl',vm.available<int(1.5*GIB),6),('swap',sw.used>max(int(.65*sw.total),start_swap+128*2**20) and sw.total>0,6),
                         ('host_sample_stale',now-host.stamp>4,4)]:
                        if not bad:violations.pop(k,None)
                        elif now-violations.setdefault(k,now)>=grace:cause='sustained_'+k;break
                    if cause or now-t0>3600:
                        cause=cause or 'probe_wall_limit';break
                    time.sleep(.45)
        except (OSError,ValueError,RuntimeError) as exc:
            cause=f'monitor_failure:{exc}'
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=6)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)
            rc=p.wait()
    last=trial.latest_event(events);after=trial.vm_events()
    ok=rc==0 and cause is None and last is not None and last['event']=='probe_completed'
    io.publish(dest/'receipt.json',dict(status='passed' if ok else 'stopped',exit_code=rc,guard=cause,seconds=time.monotonic()-t0,
         observed_peak_rss=peak,minima=minima,last_stage=last,vmstat_delta={k:after[k]-n for k,n in before.items() if k in after}))
    if not ok:trial.diagnostics(dest/'exit_diagnostics.json',p.pid,before,after,rc,cause)
    return ok


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('preflight','status','worker'));p.add_argument('name',nargs='?');a=p.parse_args()
    if a.action=='worker':worker(a.name);return
    modes=('short','chosen3346','pair4198','pair4235')
    if a.action=='status':
        for n in modes:
            f=ROOT/'telemetry'/n/'receipt.json';print(n,io.read_json(f)['status'] if f.exists() else 'pending')
        return
    fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);v.sealed_data();cfg=config();io.immutable_json(ROOT/'configuration.json',cfg)
        state={}
        for name in modes:
            f=ROOT/'telemetry'/name/'receipt.json'
            if f.exists():ok=io.read_json(f)['status']=='passed'
            else:ok=watched(name,fd,cfg)
            state[name]='passed' if ok else 'stopped'
            if not ok:break
        io.immutable_json(ROOT/'outcome.json',dict(stages=state,formal_training=False,run_id=io.digest(cfg)))
        if not all(state.get(name)=='passed' for name in modes):raise SystemExit(1)
    finally:os.close(fd)


if __name__=='__main__':main()
