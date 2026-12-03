"""CPU FP32 batch screening and immutable V3 paired generation (Linux/WSL)."""
import argparse
import fcntl
import importlib.metadata as metadata
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts import evaluate_thinking_sft as io
from scripts import freeze_weight_edit_v3 as freeze
from scripts import intervene_thinking_v2 as scoring
from scripts import report_weight_edit_v2 as report
from scripts import run_weight_edit_v2 as v2
from scripts import weight_edit_assets as assets
from scripts import weight_edit_clc as clc

ROOT = freeze.ROOT
V2 = ROOT.with_name('weight_editing_reproduction_v2')
PATCH = ROOT.with_name('weight_editing_reproduction_v1')/'clc/clc_sel.json'
CANDIDATES = ((1,4),(1,8),(1,12),(2,4),(2,8),(4,8),(4,12),(8,12))
FALLBACK = (1,4)
ARMS = ('base','clc')
EOS = 248046
CAPS = {'on':4096,'off':256}
WALL = {'on':1800,'off':300}
BLOCK = 8
MIN_FREE = 1024**3
SWAP_GROWTH = 64*1024**2


def suffix(row, prompt, cap, eos, pad, stopped=False):
    if row[:len(prompt)] != prompt or not 0 < len(row)-len(prompt) <= cap:
        raise ValueError('Prompt or length identity lost')
    tail = row[len(prompt):]
    if eos in tail:
        pos = tail.index(eos)+1
        if any(x!=pad for x in tail[pos:]): raise ValueError('Non-padding after natural EOS')
        return tail[:pos], None
    if len(tail)==cap: return tail, None
    if stopped: return tail, 'wall_timeout'
    raise ValueError('Row stopped without EOS/cap')


def score_signature(row):
    metrics, result = row['metrics'], row['result']
    return [metrics[k] for k in ('primary','explicit_prediction','natural_eos')] + [result[k] for k in ('valid_close','limit_hit','parse_error')]


def same_outputs(current, baseline, prefix=False):
    if len(current)!=len(baseline): return False
    for x,y in zip(current, baseline):
        if (x['error'] or y['error'] or x['sample']!=y['sample'] or x['prompt_ids_sha256']!=y['prompt_ids_sha256']): return False
        a,b=(z['result']['raw_generated_ids'] for z in (x,y))
        if a != (b[:len(a)] if prefix else b): return False
        if not prefix and score_signature(x)!=score_signature(y): return False
    return True


def comparison(current, reference):
    comparisons=[]
    for x,y in zip(current,reference):
        if x['error'] or y['error']: continue
        a,b=(z['result']['raw_generated_ids'] for z in (x,y))
        shared=next((i for i,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))
        comparisons.append(dict(sample_id=x['sample']['sample_id'],ids_equal=a==b,common_prefix_tokens=shared,
            candidate_tokens=len(a),reference_tokens=len(b),score_equal=score_signature(x)==score_signature(y)))
    return comparisons


def config(root):
    from scripts import run_weight_edit_v2, report_weight_edit_v1, intervene_thinking_v1
    originals=io.read_json(V2/'configuration.json')
    bundle=io.read_json(root/'frozen.json')
    for mode,n in freeze.COUNTS.items():
        if len(bundle[mode])!=n or len(bundle['performance'][mode])!=8:
            raise ValueError('Frozen sizes differ from protocol')
    ids=[x['sample_id'] for m in CAPS for x in bundle[m]]
    if len(set(ids))!=len(ids) or set(ids)&{x['sample_id'] for m in CAPS for x in bundle['performance'][m]}:
        raise ValueError('Frozen holdout overlaps')
    paths=dict(model=io.SNAPSHOT, parser=io.PARSER, legacy_common=io.COMMON, legacy_extractor=io.EXTRACTOR,
               frozen=root/'frozen.json', runner=Path(__file__), protocol=root/'PROTOCOL.md', patch=PATCH,
               edit=Path(clc.__file__), evaluator=Path(io.__file__), score=Path(scoring.__file__),
               scorer_v1=Path(intervene_thinking_v1.__file__), reporter=Path(report.__file__),
               reporter_v1=Path(report_weight_edit_v1.__file__), v2=Path(run_weight_edit_v2.__file__),
               reporter_shared=Path(report_weight_edit_v1.shared.__file__))
    hashes, seal=io.inventory(paths)
    for k in ('model','parser','legacy_common','legacy_extractor'):
        if hashes[k]!=originals['hashes'][k]: raise ValueError(f'V2 asset hash mismatch: {k}')
    assets.validate_patch(PATCH,'clc/clc_sel.json')
    versions={x:metadata.version(x) for x in assets.VERSIONS}
    if versions!=originals['runtime_versions']: raise ValueError('V2 software versions changed')
    return dict(version='v3',hashes=hashes,frozen_sha256=hashes['frozen']['frozen.json'],versions=versions,
                prefix_equivalence='trajectory_only', block=BLOCK, caps=CAPS, wall_seconds=WALL,
                threads_available=len(os.sched_getaffinity(0)), candidates=[list(x) for x in CANDIDATES],
                protocol='static left-padded cache batches; strict V2 scoring; shared selected config; no V2 pooling'),seal


class Engine:
    def __init__(self, arm, threads):
        import torch
        import psutil
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch, self.psutil, self.process = torch, psutil, psutil.Process()
        self.common=io.runtime_common()
        self.parser,self.extractor=io.legacy_parser()
        if self.common.math_prompt('')!=io.PROMPT_SUFFIX or self.common.BASE_MODEL_REVISION!=io.REVISION:
            raise ValueError('Historical prompt/revision mismatch')
        self.common.configure_runtime(threads,3407)
        self.threads=threads
        self.swap0=psutil.swap_memory().used
        if self.swap0>SWAP_GROWTH: raise MemoryError('Existing swap pressure; resume after clearing competing workload')
        if psutil.virtual_memory().available<5*1024**3: raise MemoryError('Insufficient available RAM before model load')
        self.tok=AutoTokenizer.from_pretrained(str(io.SNAPSHOT),trust_remote_code=False,local_files_only=True)
        self.pad=self.tok.pad_token_id
        if self.pad is None or self.tok.eos_token_id!=EOS or self.parser.boundary_ids(self.tok)!={'open':248068,'close':248069}:
            raise ValueError('Tokenizer identity mismatch')
        self.model=AutoModelForCausalLM.from_pretrained(str(io.SNAPSHOT),dtype=torch.float32,attn_implementation='sdpa',
                    local_files_only=True,trust_remote_code=False).to('cpu').eval()
        if any(p.dtype!=torch.float32 or p.device.type!='cpu' for p in self.model.parameters()): raise ValueError('Expected CPU FP32')
        self.edit=clc.apply(self.model,spec_path=PATCH) if arm=='clc' else None
        for g in (self.model.config,self.model.generation_config):g.eos_token_id,g.pad_token_id=EOS,self.pad
        g=self.model.generation_config
        if any(getattr(g,k,None) is not None for k in ('forced_eos_token_id','forced_bos_token_id','max_time','stop_strings')):
            raise ValueError('Unexpected intervention')
        self.resource()

    def resource(self):
        vm=self.psutil.virtual_memory(); swap=self.psutil.swap_memory(); rss=self.process.memory_info().rss
        if vm.available<MIN_FREE or rss>0.83*vm.total or swap.used-self.swap0>SWAP_GROWTH:
            raise MemoryError('Resource guard: available RAM/RSS/swap')
        return vm.available, swap.used, rss

    def generate(self, samples, mode, arm, cap, *, warmup=False):
        from transformers import StoppingCriteria, StoppingCriteriaList
        engine=self; torch=self.torch; tok=self.tok; start=time.perf_counter()
        available,swap,rss=self.resource()
        cpu0=self.process.cpu_times(); resources=[available,swap,rss]; eos_seen={}
        prompts=[]
        for sample in samples:
            if self.extractor.extract_ground_truth(sample['answer'])!=sample['gt']: raise ValueError('Gold mismatch')
            chat=tok.apply_chat_template([{'role':'user','content':self.common.math_prompt(sample['question'])}],
                               tokenize=False, add_generation_prompt=True, enable_thinking=(mode=='on'))
            if not chat.endswith('<|im_start|>assistant\n'+('<think>\n' if mode=='on' else '<think>\n\n</think>\n\n')):
                raise ValueError('Template mismatch')
            prompts.append(tok(chat,add_special_tokens=False)['input_ids'])
        width=max(map(len,prompts)); n=len(prompts)
        # Explicit left padding (only at input); zero mask for pad, one for real context.
        rows=[[self.pad]*(width-len(x))+x for x in prompts]
        masks=[[0]*(width-len(x))+[1]*len(x) for x in prompts]
        tensor=torch.tensor(rows,dtype=torch.long); mask=torch.tensor(masks,dtype=torch.long)
        gen=time.perf_counter()
        class Guard(StoppingCriteria):
            last=-1.; timeout=False
            def __call__(self,input_ids,scores,**kw):
                now=time.perf_counter()-gen
                for i,t in enumerate(input_ids[:,-1].tolist()):
                    if t==EOS and i not in eos_seen: eos_seen[i]=now
                if now-self.last>=.5:
                    self.last=now; a,s,r=engine.resource()
                    resources[:]=[min(resources[0],a),max(resources[1],s),max(resources[2],r)]
                self.timeout=now>=WALL[mode]
                return torch.full((n,),self.timeout,dtype=torch.bool)
        guard=Guard()
        with self.common.MemoryMonitor() as memory, torch.inference_mode():
            seq=self.model.generate(input_ids=tensor,attention_mask=mask,max_new_tokens=cap,do_sample=False,
                num_beams=1,use_cache=True,eos_token_id=EOS,pad_token_id=self.pad,
                stopping_criteria=StoppingCriteriaList([guard])).tolist()
        dt=time.perf_counter()-gen
        a,s,r=self.resource(); resources[:]=[min(resources[0],a),max(resources[1],s),max(resources[2],r)]
        if len(seq)!=n or len(set(map(len,seq)))!=1: raise ValueError('Malformed generated batch')
        io.CAP[mode]=cap
        output=[]; useful=0
        for i,(sample,row,inp,unpad) in enumerate(zip(samples,seq,rows,prompts)):
            ids,error=suffix(row,inp,cap,EOS,self.pad,guard.timeout); useful+=len(ids)
            if (ids[-1]==EOS)!=(i in eos_seen): raise ValueError('EOS identity mismatch')
            result=metrics=None
            if error: error=dict(kind=error,raw_generated_ids=ids)
            elif not warmup:
                result=io.score(tok,ids,mode,sample['gt'],EOS,None,self.parser,self.extractor)
                metrics=scoring.score_record(result,sample['gt'],self.extractor,False)
                metrics.update(v2.numeric_evidence(tok,result,metrics,sample['gt'],self.extractor))
            output.append(dict(sample=sample,result=result,metrics=metrics,error=error,prompt_ids_sha256=io.digest(unpad),
                               eos_observed_seconds=eos_seen.get(i),seconds=dt,tokens_per_second=len(ids)/dt,memory=memory.as_dict()))
        cpu=self.process.cpu_times(); elapsed=time.perf_counter()-start
        for row in output:row['end_to_end_seconds']=elapsed
        slots=n*(len(seq[0])-width)
        return output, dict(n=n,threads=self.threads,effective_tokens=useful,decode_slots=slots,post_eos_padding_slots=slots-useful,
             prompt_lengths=list(map(len,prompts)), prompt_padding_slots=n*width-sum(map(len,prompts)),generation_seconds=dt,end_to_end_seconds=elapsed,
             effective_tokens_per_second=useful/dt,questions_per_hour=3600*n/elapsed,sampled_peak_rss_bytes=max(resources[2],memory.as_dict()['sampled_peak_rss_bytes']),
             minimum_available_bytes=resources[0],swap_growth_bytes=max(0,resources[1]-swap),
             cpu_core_equivalents=(cpu.user+cpu.system-cpu0.user-cpu0.system)/elapsed)


def batch_path(root, label, arm, start):
    return root/'batches'/label/f'{start:03d}-{arm}.json'


def batches(root, cfg, mode, label, arm, batch, threads, cap, lo, hi, cohort):
    """Load once. A complete batch is the commit unit and retains all raw rows."""
    engine=None; run=io.digest(cfg)
    for start in range(lo,hi,batch):
        stop=min(start+batch,hi); samples=cohort[start:stop]; p=batch_path(root,label,arm,start)
        identity=dict(run_id=run,label=label,mode=mode,arm=arm,start=start,stop=stop,cap=cap,batch=batch,threads=threads,
                      sample_digest=io.digest(samples))
        if p.exists():
            stored=io.read_json(p)
            if stored['identity']!=identity or stored['digest']!=io.digest(stored['data']):raise ValueError(f'Batch seal mismatch: {p}')
            continue
        if engine is None:
            load=time.perf_counter(); engine=Engine(arm,threads)
            loaded=time.perf_counter()-load
            io.publish(root/'loads'/f'{time.time_ns()}-{arm}.json',dict(run_id=run,label=label,arm=arm,seconds=loaded,edit=engine.edit))
            if label not in CAPS:
                _,warm=engine.generate(samples,mode,arm,8,warmup=True)
                print('WARMUP',label,arm,warm['n'],flush=True)
            if batch==8:
                # Reserve for attention KV cache, recurrent/cache transients and allocator overhead.
                available,_,_=engine.resource()
                if available<(5 if cap>512 else 4)*1024**3: raise MemoryError('Insufficient Batch=8 cache headroom')
        rows,perf=engine.generate(samples,mode,arm,cap)
        for i,row in enumerate(rows,start):
            row.update(index=i,cap=cap,mode=mode,arm=arm,run_id=run)
            row['arm_sha256']=io.digest(row)
        data=dict(rows=rows,performance=perf)
        io.publish(p,dict(identity=identity,data=data,digest=io.digest(data)))
        print('BATCH',label,arm,f'{start+1}-{stop}',f'{perf["effective_tokens_per_second"]:.2f} tok/s',flush=True)


def read_batches(root,label,arm):
    chunks=[]
    for p in sorted((root/'batches'/label).glob(f'*-{arm}.json')):
        x=io.read_json(p)
        if io.digest(x['data'])!=x['digest']:raise ValueError(f'Corrupt batch: {p}')
        chunks.append(x['data'])
    return [r for x in chunks for r in x['rows']], [x['performance'] for x in chunks]


def performance(chunks):
    tokens=sum(x['effective_tokens'] for x in chunks); seconds=sum(x['generation_seconds'] for x in chunks)
    ending=sum(x['end_to_end_seconds'] for x in chunks); n=sum(x['n'] for x in chunks)
    return dict(questions=n,effective_tokens=tokens,decode_slots=sum(x['decode_slots'] for x in chunks),
        post_eos_padding_slots=sum(x['post_eos_padding_slots'] for x in chunks),prompt_padding_slots=sum(x['prompt_padding_slots'] for x in chunks),
        generation_seconds=seconds,end_to_end_batch_seconds=ending,effective_tokens_per_second=tokens/seconds,questions_per_hour=n*3600/ending,
        peak_rss_bytes=max(x['sampled_peak_rss_bytes'] for x in chunks), minimum_available_bytes=min(x['minimum_available_bytes'] for x in chunks),
        max_swap_growth_bytes=max(x['swap_growth_bytes'] for x in chunks),
        single_question_delivery_seconds=report.stats(x['end_to_end_seconds'] for x in chunks for _ in range(x['n'])),
        threads=chunks[0]['threads'], cpu_core_equivalents=sum(x['cpu_core_equivalents']*x['end_to_end_seconds'] for x in chunks)/ending)


def select(root,cfg,child):
    dest=root/'selection.json'; run=io.digest(cfg)
    if dest.exists():
        saved=io.read_json(dest)
        if saved['run_id']!=run or tuple(saved['selected']) not in CANDIDATES: raise ValueError('Selection identity mismatch')
        return saved
    sv=root/'profiles'; short={}; long={}; baseline=None
    def profile(label,mode,arm,b,t,cap,n):
        if t>cfg['threads_available']: return [], {'status':'insufficient_cpu_affinity'}
        p=sv/f'{label}-{arm}.json'
        if not p.exists():
            try:
                child(mode,label,arm,b,t,cap,0,n,True)
                rows,perf=read_batches(root,label,arm)
                if len(rows)!=n or any(x['error'] for x in rows): raise ValueError('Incomplete or timed out probe')
                perf=performance(perf)
                if perf['max_swap_growth_bytes']>SWAP_GROWTH: raise MemoryError('Swap growth')
                io.publish(p,dict(status='ok',**perf))
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired,ValueError,MemoryError) as exc:
                io.publish(p,dict(status='failed',reason=str(exc)))
        result=io.read_json(p)
        rows,_=read_batches(root,label,arm) if result['status']=='ok' else ([],[])
        return rows,result
    # All 512-token scores use the same 8 already-archived rows.
    for b,t in CANDIDATES:
        label=f'short-b{b}-t{t}'; rows, metric=profile(label,'on','base',b,t,512,8)
        if (b,t)==FALLBACK:
            if not rows: raise RuntimeError('Validated V2-size fallback failed the V3 short smoke')
            baseline=rows
        short[label]={**metric,'match_single_ids_and_scoring':bool(rows) and same_outputs(rows,baseline),
                      'comparisons':comparison(rows,baseline)}
    # Test the two highest-throughput viable alternatives and the fallback on the same long cohort.
    others=[(b,t) for b,t in CANDIDATES[1:] if short[f'short-b{b}-t{t}']['match_single_ids_and_scoring']]
    others.sort(key=lambda a:short[f'short-b{a[0]}-t{a[1]}']['effective_tokens_per_second'],reverse=True)
    cohort=8 if any(b==8 for b,t in others[:2]) else 4
    eligible=[]
    for b,t in (FALLBACK,*others[:2]):
        label=f'long-b{b}-t{t}'; rows,met=profile(label,'on','base',b,t,4096,cohort)
        if (b,t)==FALLBACK:
            if not rows: raise RuntimeError('Fallback failed at 4096; investigate before resuming')
            longbase=rows
        exact=bool(rows) and same_outputs(rows,longbase)
        long[label]={**met,'match_single_ids_and_scoring':exact,'comparisons':comparison(rows,longbase)}
        if exact:eligible.append((met['effective_tokens_per_second'],b,t))
    # Confirm the chosen protocol on CLC with already archived long and Off single-row traces.
    guards={}
    old_cfg=io.read_json(V2/'configuration.json')
    archived_samples=io.read_json(V2/'frozen.json')
    if assets.validate_frozen(2,V2/'frozen.json')!=old_cfg['frozen_sha256']:
        raise ValueError('Archived V2 probes have a different frozen identity')
    def archived(mode,arm,n):
        return [v2.existing(V2,old_cfg,mode,i,arm,archived_samples[mode][i]) for i in range(n)]
    chosen=FALLBACK
    for _,b,t in sorted(eligible,reverse=True):
        if (b,t)==FALLBACK: break
        n=max(b,2); checks={}
        for mode,arm in (('on','clc'),('off','base'),('off','clc')):
            label=f'check-{mode}-b{b}-t{t}'
            rows,met=profile(label,mode,arm,b,t,CAPS[mode],n)
            checks[f'{mode}-{arm}']={**met,'match_v2_single_ids_and_scoring':bool(rows) and same_outputs(rows,archived(mode,arm,n))}
        guards[f'b{b}-t{t}']=checks
        if all(x['match_v2_single_ids_and_scoring'] for x in checks.values()):
            chosen=(b,t); break
    saved=dict(run_id=run,selected=list(chosen),short=short,long=long,coverage=guards,
               rule='Exact historical probe IDs+grading and resource guards, then highest long effective tokens/s; fallback B1/T4. Finite probes do not prove global equivalence.',
               new_protocol=True)
    io.publish(dest,saved)
    print('SELECTED',chosen,saved['rule'],flush=True)
    return saved


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--worker',nargs=9)
    a=p.parse_args();root=a.root.resolve()
    if a.smoke:
        # No official V3 samples and no persistent formal records.
        engine=Engine('clc',4)
        samples=[dict(sample_id='s1',question='How much is 1 plus 2?',answer='#### 3',gt='3'),
                 dict(sample_id='s2',question='A bag contains seven pencils. Someone removes four pencils. How many pencils remain in the bag?',answer='#### 3',gt='3')]
        for mode in CAPS:
            batched,perf=engine.generate(samples,mode,'clc',12)
            single=[engine.generate([x],mode,'clc',12)[0][0] for x in samples]
            if len(set(perf['prompt_lengths']))!=2 or any(x['error'] for x in batched+single):raise RuntimeError('Invalid smoke')
            print('SMOKE',mode,'prompt lengths',perf['prompt_lengths'],'exact',same_outputs(batched,single),flush=True)
        return
    bundle=io.read_json(root/'frozen.json')
    if a.worker:
        mode,label,arm,b,t,cap,lo,hi,profile=a.worker
        cfg=io.read_json(root/'configuration.json')
        batches(root,cfg,mode,label,arm,*map(int,(b,t,cap,lo,hi)),bundle['performance'][mode] if profile=='1' else bundle[mode]); return
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpath=root/'configuration.json'
        if (root/'complete.json').exists():raise ValueError('Already complete')
        if cpath.exists()!=a.resume:raise ValueError('Use --resume only with an existing configuration')
        cfg,seal=config(root);io.immutable_json(cpath,cfg);started=time.time()
        run=io.digest(cfg)
        started_path=root/'started.json'
        if not started_path.exists():io.publish(started_path,dict(run_id=run,unix_seconds=started))
        first_started=io.read_json(started_path)
        if first_started['run_id']!=run:raise ValueError('Start identity mismatch')
        def child(mode,label,arm,b,t,cap,lo,hi,profile=False):
            seal()
            cmd=[sys.executable,'-s','-B','-u','-m','scripts.run_weight_edit_v3','--root',str(root),'--worker',
                 mode,label,arm,*map(str,(b,t,cap,lo,hi,int(profile)))]
            env=assets.worker_env(io);env.update(OMP_NUM_THREADS=str(t),MKL_NUM_THREADS=str(t),OPENBLAS_NUM_THREADS='1')
            subprocess.run(cmd,check=True,env=env,pass_fds=(fd,),cwd=io.ROOT,
                           timeout=120+((hi-lo+b-1)//b)*WALL[mode])
            seal()
        print('RUN',run,'screening or resume',flush=True)
        selection=select(root,cfg,child); b,t=selection['selected']
        by_mode={}
        for mode,cap in CAPS.items():
            samples=bundle[mode]
            for lo in range(0,len(samples),BLOCK):
                hi=min(len(samples),lo+BLOCK)
                for arm in ARMS:
                    child(mode,mode,arm,b,t,cap,lo,hi)
                    rows,_=read_batches(root,mode,arm)
                    for row in rows[lo:hi]:
                        i=row['index']; f=v2.record_path(root,mode,i,arm)
                        prior=v2.existing(root,cfg,mode,i,arm,samples[i]);io.immutable_json(f,row)
                        if prior is None:v2.seal(root,cfg,mode,i,samples[i])
                for i in range(lo,hi):
                    if not v2.seal(root,cfg,mode,i,samples[i]):raise ValueError('Incomplete formal pair')
                print('PAIRED',mode,hi,'/',len(samples),flush=True)
            io.immutable_json(root/mode/'runtime.json',dict(status='complete',mode=mode,cap=cap,run_id=run,paired_questions=len(samples)))
            by_mode[mode]={arm:performance(read_batches(root,mode,arm)[1]) for arm in ARMS}
        import json
        summary=report.collect(root)
        summary.update(v3_selection=selection,v3_batch_performance=by_mode)
        text=report.markdown(summary).replace('# CLC V2','# CLC V3',1)
        text+='\n## V3 批量性能（不与 V2 合并）\n\n'
        text+=f'选定 Batch={b} / threads={t}；试探依据见 selection.json。每题端到端延迟是该题的整批交付时间。\n\n'
        text+='| 模式/臂 | 有效 tok/s | 题/小时（不含加载） | 交付中位秒 | RSS GiB | 最低可用 GiB | swap 增量 MiB | CPU 核等效 | EOS 后浪费槽位 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
        for mode, group in by_mode.items():
            for arm,x in group.items():
                text+=f'| {mode}/{arm} | {x["effective_tokens_per_second"]:.2f} | {x["questions_per_hour"]:.2f} | {x["single_question_delivery_seconds"]["median"]:.2f} | {x["peak_rss_bytes"]/2**30:.2f} | {x["minimum_available_bytes"]/2**30:.2f} | {x["max_swap_growth_bytes"]/2**20:.2f} | {x["cpu_core_equivalents"]:.2f} | {x["post_eos_padding_slots"]} |\n'
        report.publish_idempotent(root,[('paired_results.json',json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n'),('SUMMARY.md',text)])
        io.publish(root/'complete.json',dict(status='complete',run_id=run,selected=[b,t],last_invocation_wall_seconds=time.time()-started,
                   elapsed_since_first_start_seconds=time.time()-first_started['unix_seconds'],
                   formal_seconds=sum(x['end_to_end_batch_seconds'] for group in by_mode.values() for x in group.values())))
    finally:os.close(fd)


if __name__=='__main__': main()
