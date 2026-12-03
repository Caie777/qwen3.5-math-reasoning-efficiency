"""Bounded Thinking GRPO V1 pilot: 32 groups then one isolated update, no dev or formal training."""
import argparse
import fcntl
from importlib.metadata import version
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time
import traceback

from scripts import resource_diagnostics_safe as diagnostics
from scripts import thinking_grpo_v1_core as c
from scripts import thinking_lora_sft_v1 as sft
from scripts import thinking_lora_sft_v1_data as data

io=c.io; p=data.p; m=c.m; v3=m.v3; trial=sft.trial
OUT=io.ROOT/'outputs/thinking_grpo_v1'; SFT=sft.OUT; ADAPTER=SFT/'training/adapter.pt'
N=32; SEED=73107; GIB=2**30; MIB=2**20


def freeze(tok,extractor):
    from pyarrow.parquet import ParquetFile
    train_path,test_path=data.official_paths(); rows=p.source_rows(train_path)
    if m.hash_file(test_path)!=data.TEST_SHA:raise ValueError('GSM8K test split hash mismatch')
    test=ParquetFile(test_path).read(columns=['question']).to_pylist()
    if len(test)!=1319:raise ValueError('GSM8K test row count mismatch')
    # Reproduce the historical V3 exposure union via its verified inputs, without reading outputs/trajectories.
    old=v3.freeze.prior
    historic,sources0,_=old.base.exclusions(rows,p.OLD)
    author,_=old.audited.audit(v3.ROOT/'author_cache',rows)
    candidate,_=old.v5.source_json(old.base.OUTPUT,old.audited.ORIGINAL)
    declared=set().union(*(set(ids) for ids in v3.assets.ORDERED_IDS[1].values()))
    declared.update(int(x['sample_id']) for x in candidate['samples'])
    union=historic|author|declared
    prev=io.read_json(old.OUTPUT)
    if old.v5.union_hash(union)!=prev['provenance']['union_excluded_ids_sha256']:
        raise ValueError('V3 historical exposure union differs from its seal')
    excluded,sources=p.exclusions(io.ROOT,p.OLD,rows); excluded.update(union)
    forbidden={p.normalized_question(r['question']) for r in test}; manifest=[]
    for name,keys in data.HISTORICAL.items():
        f=io.OUTPUTS/name; record=io.read_json(f); count=0
        for k in keys:
            for r in record[k]:
                i=int(r['sample_id'])
                if rows[i]['question']!=r['question']:raise ValueError(f'Historical question ID mismatch: {name}')
                excluded.add(i);forbidden.add(p.normalized_question(r['question']));count+=1
        if name=='learnable_weight_editing_v1/frozen.json':
            for r in [*record['train'],*record['val']]:
                i=int(r['sample']['sample_id'])
                if rows[i]['question']!=r['sample']['question']:raise ValueError('LSWE candidate ID mismatch')
                excluded.add(i);count+=1
        manifest.append(dict(path=name,sha256=m.hash_file(f),rows=count))
    former=io.read_json(SFT/'splits.json'); formal=io.read_json(SFT/'configuration.json')
    if io.digest(former)!=formal['splits_sha256']:raise ValueError('SFT split identity mismatch')
    for k in ('train','val','dev'):
        for r in former[k]:
            i=int(r['sample_id']); original=rows[i]
            if (k=='dev' and r['question']!=original['question']) or (k!='dev' and r['source_sha256']!=io.digest(original)):
                raise ValueError('SFT row identity mismatch')
            excluded.add(i);forbidden.add(p.normalized_question(original['question']))
    forbidden.update(p.normalized_question(r['question']) for r in former['cross'])
    forbidden.update(p.normalized_question(rows[i]['question']) for i in excluded)
    candidates=list(range(len(rows)));random.Random(SEED).shuffle(candidates); selected=[]
    for i in candidates:
        row=rows[i];q=row['question']; key=p.normalized_question(q)
        if i in excluded or key in forbidden:continue
        try:
            p.split_answer(row['answer']); _,ids=p.prompt(tok,q,True)
            gt=extractor.extract_ground_truth(row['answer'])
            if gt is None:continue
        except p.Rejected:continue
        selected.append(dict(sample_id=str(i),question=q,gt=gt,prompt=ids,source_sha256=io.digest(row)));forbidden.add(key)
        if len(selected)==N:break
    if len(selected)!=N:raise ValueError('Not enough auditable novel prompts')
    return dict(rows=selected,seed=SEED,source='openai/gsm8k main: official train',dataset_revision=p.DATA_REVISION,
        train_sha256=p.TRAIN_SHA,excluded_test_sha256=data.TEST_SHA,excluded_ids_count=len(excluded),
        excluded_ids_sha256=io.digest(sorted(excluded)),historical_exposure_sources=dict(v3_chain=sources0,other_sources=sources+manifest),
        sft_split_sha256=io.digest(former),cross_exclusion='normalized question; authored sentinels have no GSM8K ID',
        v3_audited_union_count=len(union),v3_audited_union_sha256=old.v5.union_hash(union),
        limit='Auditable historical selections: exact row IDs and normalized text; unknown or paraphrased exposure is not identifiable.')


def configuration(bundle):
    cfg=io.read_json(SFT/'configuration.json'); done=io.read_json(SFT/'training/complete.json'); completed=io.read_json(SFT/'complete.json')
    run=io.digest(cfg)
    if done['run_id']!=run or completed['run_id']!=run or done['steps']!=512 or done['parameters']!=847872 or m.hash_file(ADAPTER)!=done['adapter_sha256']:
        raise ValueError('SFT initialization unsealed')
    sources=[Path(x.__file__) for x in (c,m,sft,trial,data,p,io,diagnostics,v3,v3.clc,v3.scoring,sft.guard_lib)]
    train,test=data.official_paths()
    assets=dict(model=io.SNAPSHOT,clc=v3.PATCH,legacy_common=io.COMMON,legacy_parser=io.PARSER,legacy_extractor=io.EXTRACTOR,
                sft_adapter=ADAPTER,sft_config=SFT/'configuration.json',sft_splits=SFT/'splits.json',sft_completion=SFT/'complete.json',
                sft_train_receipt=SFT/'training/complete.json',official_train=train,official_test=test,protocol=OUT/'PROTOCOL.md',runner=Path(__file__))
    assets.update({f'source_{x.stem}':x for x in sources}); hashes,seal=io.inventory(assets)
    if hashes['model']!=cfg['hashes']['model'] or hashes['clc']!=cfg['hashes']['clc']:
        raise ValueError('GRPO CLC/base assets are not the SFT frozen assets')
    return dict(hashes=hashes,runtime={x:version(x) for x in ('torch','transformers','numpy','psutil','pyarrow')},
        sft_run_id=run,sft_adapter_sha256=done['adapter_sha256'],dataset_sha256=io.digest(bundle),seed=SEED,
        group_size=c.GROUP,prompts=N,temperature=c.TEMP,top_p=1.,top_k=0,max_new_tokens=c.CAP,
        lr=c.LR,beta=c.BETA,epsilon=c.CLIP,profile=cfg['profile'],guard=sft.GUARD,
        advantage='population-standardized within each group; skip all-equal groups including KL/no optimizer step',
        aggregation='mean valid tokens within completion, equal mean over four completions; k3 KL on same token mask',
        reward='SFT strict explicit-answer success with autonomous valid close and natural EOS',
        rollout_logp_check=dict(max_abs=c.DRIFT_MAX,mean_abs=c.DRIFT_MEAN),maximum_optimizer_steps=1),seal


def trajectory_path(i,j):return OUT/'rollouts'/f'{i:03}'/f'{j}.json'


def read_trajectory(path,i,j,bundle,cfg):
    q=io.read_json(path); r=q['trajectory']; eos=p.EOS; row=bundle['rows'][i]
    identity=dict(run_id=io.digest(cfg),index=i,slot=j,sample_id=row['sample_id'],prompt_sha256=io.digest(row['prompt']))
    if (q['identity']!=identity or q['digest']!=io.digest(r) or r['seed']!=cfg['seed']+i*c.GROUP+j or
        not 1<=r['tokens']==len(r['reply'])==len(r['old_logps'])<=c.CAP or r['eos']!=(r['reply'][-1]==eos) or
        r['cap']!=(len(r['reply'])==c.CAP) or eos in r['reply'][:-1] or not(r['eos'] or r['cap']) or
        type(r['reward']) is not int or r['reward'] not in (0,1)):
        raise ValueError(f'Invalid trajectory {path}')
    return r


def sampler_preflight(e,row,r,cfg):
    from types import SimpleNamespace
    path=OUT/'sampler_preflight.json'
    identity=dict(run_id=io.digest(cfg),trajectory_sha256=io.digest(r))
    if path.exists():
        q=io.read_json(path)
        if q['identity']!=identity:raise ValueError('Sampler preflight identity changed')
        return
    t=e.torch
    def hidden(item,training):
        if training:raise ValueError('Sampler preflight is no_grad only')
        ids=t.tensor([item['prompt']+item['reply'][:-1]])
        with t.no_grad():
            return e.model.model(input_ids=ids,use_cache=False,output_hidden_states=False,return_dict=True).last_hidden_state[0,len(item['prompt'])-1:]
    model=SimpleNamespace(t=t, profile=cfg['profile'], head=e.model.get_output_embeddings(),hidden=hidden)
    q,_=c.readout(model,dict(prompt=row['prompt'],reply=r['reply']))
    io.immutable_json(path,dict(identity=identity,consistency=c.drift(q,r['old_logps']),tokens=r['tokens']))
    print('REAL_SAMPLER_PREFLIGHT_PASSED',r['tokens'],flush=True)


def rollout(bundle,cfg):
    e=v3.Engine('clc',cfg['profile']['threads']);t=e.torch
    reference=t.load(ADAPTER,map_location='cpu',weights_only=True); params=m.install(e); m.restore(t,params,reference); e.model.eval()
    initial=c.tensor_hash(params.items(),t)
    if initial!=c.tensor_hash(reference.items(),t) or sum(x.numel() for x in params.values())!=847872:raise ValueError('Rollout loaded wrong SFT policy')
    for i,row in enumerate(bundle['rows']):
        for j in range(c.GROUP):
            path=trajectory_path(i,j)
            if path.exists():r=read_trajectory(path,i,j,bundle,cfg)
            else:
                r=c.generate(e,row,cfg['seed']+i*c.GROUP+j)
                identity=dict(run_id=io.digest(cfg),index=i,slot=j,sample_id=row['sample_id'],prompt_sha256=io.digest(row['prompt']))
                io.publish(path,dict(identity=identity,digest=io.digest(r),trajectory=r))
                print('ROLLOUT',i,j,r['reward'],r['tokens'],round(r['seconds'],2),flush=True)
            if i==j==0:sampler_preflight(e,row,r,cfg)
        if c.tensor_hash(params.items(),t)!=initial:raise ValueError('Pilot rollout policy mutated')
    if m.hash_file(ADAPTER)!=cfg['sft_adapter_sha256']:raise ValueError('SFT adapter file changed')


def groups(bundle,cfg):
    return [dict(index=i,rows=[read_trajectory(trajectory_path(i,j),i,j,bundle,cfg) for j in range(c.GROUP)]) for i in range(N)]


def choose(all_groups):
    good=[g for g in all_groups if c.advantages([r['reward'] for r in g['rows']]) is not None]
    return min(good or all_groups,key=lambda g:(sum(r['tokens'] for r in g['rows']),g['index']))


def monitor(mode,locks,cfg):
    import psutil
    env=v3.assets.worker_env(io); threads=str(cfg['profile']['threads']);env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,
        MALLOC_ARENA_MAX='2',MALLOC_TRIM_THRESHOLD_='131072',MALLOC_MMAP_THRESHOLD_='131072')
    dest=OUT/'watchdog'/f'{time.time_ns()}-{mode}';dest.mkdir(parents=True)
    before=trial.vm_events();start=time.monotonic(); peak=0;minimum={}; swap0=swap_peak=psutil.swap_memory().used;proc=None;rc=None;stop=None
    g=sft.guard_lib.WindowsGuard(); limits=cfg['guard']
    try:
        with trial.Host() as host,(dest/'samples.jsonl').open('x') as log:
            if psutil.virtual_memory().available<limits['initial_wsl_available_bytes'] or swap0>64*MIB:raise MemoryError('Initial WSL memory/swap guard')
            if not host.poll(12):raise RuntimeError('Initial Windows telemetry unavailable')
            if host.latest['commit_remaining']<=0:raise MemoryError('Windows commit exhausted')
            command=[sys.executable,'-s','-B','-u','-m','scripts.thinking_grpo_v1','worker',mode]
            proc=subprocess.Popen(command,cwd=io.ROOT,start_new_session=True,env=env,pass_fds=locks)
            print('MODEL_WORKER_STARTED',mode,proc.pid,dest.name,flush=True)
            process=psutil.Process(proc.pid)
            while proc.poll() is None:
                try:host.poll();rss=process.memory_info().rss;linux=trial.linux_process(proc.pid)
                except (psutil.NoSuchProcess,FileNotFoundError):break
                now=time.monotonic();sw=psutil.swap_memory().used;swap_peak=max(sw,swap_peak);peak=max(peak,rss,linux.get('VmHWM',0))
                av=psutil.virtual_memory().available; phy=host.latest['available_physical']; commit=host.latest['commit_remaining']
                pressure=trial.pressure(); vm=trial.vm_events(); warnings,host_stop=g.sample(now,now-host.stamp,phy,commit,pressure.get('full',{}).get('avg10',0.))
                values=dict(wsl_available=av,windows_physical=phy,windows_commit=commit)
                for k,v in values.items():minimum[k]=min(minimum.get(k,v),v)
                log.write(io.dump(dict(unix=time.time(),rss=rss,peak_rss=peak,swap=sw,vmstat=vm,psi=pressure,warnings=warnings,**values))+'\n');log.flush()
                if vm.get('oom_kill',0)>before.get('oom_kill',0):stop='wsl_oom_observed'
                elif rss>limits['wsl_rss_limit_bytes'] or av<limits['wsl_available_floor_bytes'] or sw-swap0>limits['max_swap_growth_bytes']:stop='wsl_resource_guard'
                elif now-start>7*86400:stop='phase_wall_limit'
                else:stop=host_stop
                if stop:break
                time.sleep(.45)
    except (OSError,MemoryError,ValueError,RuntimeError,psutil.Error) as exc:stop=f'watchdog:{exc}'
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
    after=trial.vm_events(); delta={k:after[k]-n for k,n in before.items() if k in after}
    if delta.get('oom_kill',0):stop=stop or 'wsl_oom_observed'
    summary=dict(run_id=io.digest(cfg),mode=mode,exit_code=rc,stop=stop,seconds=time.monotonic()-start,peak_rss_bytes=peak,
             minima=minimum,swap_baseline_bytes=swap0,swap_peak_bytes=swap_peak,vmstat_delta=delta,telemetry=dest.name)
    io.publish(dest/'receipt.json',summary)
    if rc!=0 or stop:
        diagnostics.diagnostics(dest/'failure.json',proc.pid if proc else None,before,after,rc,stop)
        raise RuntimeError(f'{mode} stopped: rc={rc}, reason={stop}, telemetry={dest.name}')
    return summary


def report(bundle,cfg):
    group_list=groups(bundle,cfg); runs=[r for g in group_list for r in g['rows']]; sums=[sum(r['reward'] for r in g['rows']) for g in group_list]
    mixed=sum(0<x<c.GROUP for x in sums); n=len(runs);wall=sum(r['seconds'] for r in runs); tokens=sum(r['tokens'] for r in runs)
    def lengths(rr):
        x=sorted(r['tokens'] for r in rr)
        return dict(count=len(x),mean=statistics.mean(x),p50=statistics.median(x),p10=x[round(.1*(len(x)-1))],
                    p90=x[round(.9*(len(x)-1))],p95=x[round(.95*(len(x)-1))],min=x[0],max=x[-1]) if x else dict(count=0)
    update=io.read_json(OUT/'update.json')
    if update['peak_rss_bytes']>cfg['guard']['wsl_rss_limit_bytes']:raise MemoryError('Update exceeded the sealed RSS limit')
    attempts=[io.read_json(z) for z in sorted((OUT/'watchdog').glob('*/receipt.json'))]
    if any(a['run_id']!=io.digest(cfg) for a in attempts):raise ValueError('Foreign watchdog receipt')
    total_walls={m:sum(a['seconds'] for a in attempts if a['mode']==m) for m in ('rollout','update')}
    mean_mixed_tokens=(sum(r['tokens'] for g,k in zip(group_list,sums) if 0<k<c.GROUP for r in g['rows'])/mixed) if mixed else None
    step_estimate=(update['step_seconds']/update['update_completion_tokens']*mean_mixed_tokens) if update['step_seconds'] is not None else None
    out=dict(run_id=io.digest(cfg),rollouts=n,groups=N,reward_rate=sum(sums)/n,pass_at_4=sum(x>0 for x in sums)/N,
        all_correct_groups=sums.count(c.GROUP),all_wrong_groups=sums.count(0),mixed_groups=mixed,eligible_fraction=mixed/N,
        correct_lengths=lengths([r for r in runs if r['reward']]),wrong_lengths=lengths([r for r in runs if not r['reward']]),
        rates={k:sum(r[k] for r in runs)/n for k in ('autonomous_close','observed_close','wrong_eos','cap','eos')},
        rollout_seconds=wall,rollout_worker_wall_seconds=total_walls['rollout'],tokens=tokens,tokens_per_second=tokens/wall,
        confirmed_update={k:v for k,v in update.items() if k not in ('reference_logps','current_logps')},watchdogs=attempts,
        costs={k:dict(projected_rollout_seconds=k*wall/N,
                     projected_mixed_groups=k*mixed/N,
                     projected_rollout_tokens=round(k*tokens/N),
                     projected_update_seconds=None if step_estimate is None else k*mixed/N*step_estimate) for k in (128,256,512)})
    txt=['# Thinking GRPO V1：32×4 采样与单步临时预检','',f"- 成功率 {out['reward_rate']:.2%}；Pass@4 {out['pass_at_4']:.2%}。",
        f"- 全对 {out['all_correct_groups']}、全错 {out['all_wrong_groups']}、混合 {mixed}；有效组比例 {out['eligible_fraction']:.2%}。",
        f"- 正确长度 {out['correct_lengths']}；错误长度 {out['wrong_lengths']}。",
        f"- 停止指标 {out['rates']}。",
        f"- 采样 {tokens} tokens；实际生成 {wall:.1f}s，worker 总墙钟 {total_walls['rollout']:.1f}s，{out['tokens_per_second']:.2f} tok/s。",
        f"- 临时更新：{update['status']}；loss={update['group_loss']}，梯度范数={update['gradient_norm']}，反传/优化 {update['step_seconds']}s；进程峰值 RSS {update['peak_rss_bytes']/GIB:.2f} GiB。",
        '', '| 题量 | 生成 (h) | 预期混合组 | 单轮估算更新 (h) |','|---:|---:|---:|---:|']
    for k,v in out['costs'].items():
        sec=v['projected_update_seconds']; label='未测' if sec is None else f'{sec/3600:.2f}'
        txt.append(f"| {k} | {v['projected_rollout_seconds']/3600:.2f} | {v['projected_mixed_groups']:.1f} | {label} |")
    txt+=['','估算按试点生成均值，并用偏短混合组的实测速率乘以试点平均混合组 token 数；不含 logp 验算、重载或正式评测，且长序列成本不一定线性。串行单模型峰值不会随题量相乘。没有开展正式 GRPO 或 dev 评测。','']
    io.immutable_json(OUT/'report.json',out);(OUT/'SUMMARY.md').write_text('\n'.join(txt),encoding='utf-8')


def pipeline(action):
    fds=[]
    try:
        for path in (OUT,SFT,sft.guard_lib.ROOT):
            fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY);fds.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():raise ValueError('Pilot already complete')
        cfgf=OUT/'configuration.json'
        if action=='start' and cfgf.exists():raise ValueError('Use resume for an existing pilot')
        source=OUT/'training_prompts.json'
        if source.exists():bundle=io.read_json(source)
        else:
            tok=p.load_tokenizer(io.SNAPSHOT);bundle=freeze(tok,io.legacy_parser()[1]);del tok
            io.immutable_json(source,bundle)
        if len(bundle['rows'])!=N or len({x['sample_id'] for x in bundle['rows']})!=N:raise ValueError('Prompt inventory changed')
        cfg,seal=configuration(bundle);io.immutable_json(cfgf,cfg);run=io.digest(cfg)
        print('PILOT_READY',run,N*c.GROUP,flush=True)
        if any(not trajectory_path(i,j).exists() for i in range(N) for j in range(c.GROUP)):
            seal();monitor('rollout',tuple(fds),cfg);seal()
        g=choose(groups(bundle,cfg));io.immutable_json(OUT/'update_group.json',dict(run_id=run,index=g['index'],digest=io.digest(g)))
        if not (OUT/'update.json').exists():seal();monitor('update',tuple(fds),cfg);seal()
        report(bundle,cfg)
        io.immutable_json(OUT/'complete.json',dict(run_id=run,pilot_groups=N,formal_training=False,dev_evaluated=False))
    except Exception as exc:
        io.publish(OUT/'failures'/f'{time.time_ns()}.json',dict(message=str(exc),traceback=traceback.format_exc()));raise
    finally:
        for fd in reversed(fds):os.close(fd)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('start','resume','worker'));parser.add_argument('phase',nargs='?',choices=('rollout','update'));a=parser.parse_args()
    if a.action!='worker':pipeline(a.action);return
    b=io.read_json(OUT/'training_prompts.json');cfg=io.read_json(OUT/'configuration.json')
    if cfg['dataset_sha256']!=io.digest(b) or cfg['sft_adapter_sha256']!=m.hash_file(ADAPTER):raise ValueError('Worker identity changed')
    if a.phase=='rollout':rollout(b,cfg)
    elif a.phase=='update':
        g=choose(groups(b,cfg));target=io.read_json(OUT/'update_group.json')
        if target!=dict(run_id=io.digest(cfg),index=g['index'],digest=io.digest(g)):raise ValueError('Group choice changed on resume')
        io.immutable_json(OUT/'update.json',c.update(OUT,cfg,b,g,ADAPTER))
    else:parser.error('worker requires phase')


if __name__=='__main__':main()
