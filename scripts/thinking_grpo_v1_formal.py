"""Sealed 512-question online GRPO, followed by archived-control dev/cross evaluation."""
import argparse
import fcntl
from importlib.metadata import version
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

from scripts import resource_diagnostics_safe as diagnostics
from scripts import thinking_grpo_v1 as pilot
from scripts import thinking_grpo_v1_online as online
from scripts import thinking_grpo_v1_formal_eval as evaluation

c,m,io,sft,trial,v3=pilot.c,pilot.m,pilot.io,pilot.sft,pilot.trial,pilot.v3
OUT=io.ROOT/'outputs/thinking_grpo_v1_formal'; SFT=pilot.SFT; INITIAL=pilot.ADAPTER
N=512; SEED=73108; GIB=2**30; MIB=2**20


def verify_pilot():
    cfg=io.read_json(pilot.OUT/'configuration.json');run=io.digest(cfg)
    done=io.read_json(pilot.OUT/'complete.json');s=io.read_json(pilot.OUT/'sampler_preflight.json')
    u=io.read_json(pilot.OUT/'update.json');r=io.read_json(pilot.OUT/'report.json')
    if (run!=done['run_id'] or run!=s['identity']['run_id'] or run!=r['run_id'] or done['formal_training'] or done['dev_evaluated'] or
        r['rollouts']!=128 or r['groups']!=32 or r['mixed_groups']<=0 or u['status']!='updated' or
        not math.isfinite(u['gradient_norm']) or u['gradient_norm']<=0 or not 0<u['max_parameter_change']<1 or
        not 0<u['peak_rss_bytes']<sft.GUARD['wsl_rss_limit_bytes'] or
        u['reference_hash']==u['adapter_hash'] or not all(isinstance(u[k],str) and len(u[k])==64 for k in ('frozen_sha256','reference_hash','adapter_hash')) or
        len(u['initial_policy_ref_consistency'])!=4 or len(u['old_consistency'])!=4 or
        any(x['max']!=0 for x in u['initial_policy_ref_consistency']) or
        any(not 0<=x['max']<=c.DRIFT_MAX or not 0<=x['mean']<=c.DRIFT_MEAN for x in [s['consistency'],*u['old_consistency']])):
        raise ValueError('Pilot proof does not attest real logp equivalence, a safe update and independent reference')
    checked=['status','reference_hash','adapter_hash','frozen_sha256','max_parameter_change','gradient_norm']
    if any(r['confirmed_update'][k]!=u[k] for k in checked):raise ValueError('Pilot report and real update evidence disagree')
    train=io.read_json(pilot.OUT/'training_prompts.json')
    if cfg['dataset_sha256']!=io.digest(train) or len(train['rows'])!=32:raise ValueError('Pilot dataset identity mismatch')
    if cfg['hashes']['source_thinking_grpo_v1_core'][Path(c.__file__).name]!=m.hash_file(Path(c.__file__)):
        raise ValueError('Pilot GRPO math source changed')
    first=pilot.read_trajectory(pilot.trajectory_path(0,0),0,0,train,cfg)
    if s['identity']['trajectory_sha256']!=io.digest(first):raise ValueError('Pilot sampler receipt is not linked to its rollout')
    return cfg,u,train


def freeze(pilot_dataset):
    tokenizer=pilot.p.load_tokenizer(io.SNAPSHOT); extractor=io.legacy_parser()[1]
    ids={x['sample_id'] for x in pilot_dataset['rows']}; normalized={pilot.p.normalized_question(x['question']) for x in pilot_dataset['rows']}
    # Reuse the exact audited isolation chain; draw a bounded buffer before dropping the at-most-32 pilot overlaps.
    with patch.object(pilot,'N',N+len(ids)),patch.object(pilot,'SEED',SEED):shared=pilot.freeze(tokenizer,extractor)
    shared['rows']=[x for x in shared['rows'] if x['sample_id'] not in ids and pilot.p.normalized_question(x['question']) not in normalized][:N]
    if len(shared['rows'])!=N:raise ValueError('Insufficient fresh formal prompts')
    shared.update(excluded_pilot_ids=sorted(ids,key=int),excluded_pilot_sha256=io.digest(pilot_dataset),
                  draw='fixed uniform seeded order from eligible official train rows; never sampled by model outcome')
    return shared


def configuration(data,pcfg,u,old,oldcfg,baseline_hash):
    oldrun=io.digest(oldcfg); done=io.read_json(SFT/'training/complete.json')
    if (oldrun!=pcfg['sft_run_id'] or oldrun!=done['run_id'] or oldcfg['splits_sha256']!=io.digest(old) or
        done['adapter_sha256']!=pcfg['sft_adapter_sha256'] or m.hash_file(INITIAL)!=done['adapter_sha256'] or
        done['steps']!=512 or done['parameters']!=847872):raise ValueError('Original SFT initialization is not sealed')
    tr,te=pilot.data.official_paths(); source=(pilot,c,m,sft,trial,v3,v3.clc,v3.scoring,pilot.data,io,diagnostics,online,evaluation,evaluation.e,sft.guard_lib)
    assets={f'source_{Path(x.__file__).stem}':Path(x.__file__) for x in source}
    assets.update(model=io.SNAPSHOT,clc=v3.PATCH,legacy_common=io.COMMON,legacy_extractor=io.EXTRACTOR,legacy_parser=io.PARSER,
        preflight=pilot.OUT/'sampler_preflight.json',pilot_update=pilot.OUT/'update.json',pilot_report=pilot.OUT/'report.json',
        pilot_prompts=pilot.OUT/'training_prompts.json',pilot_configuration=pilot.OUT/'configuration.json',
        initial_adapter=INITIAL,sft_configuration=SFT/'configuration.json',sft_splits=SFT/'splits.json',
        official_train=tr,official_test=te,runner=Path(__file__),protocol=OUT/'PROTOCOL.md')
    hashes,seal=io.inventory(assets)
    if hashes['model']!=pcfg['hashes']['model'] or hashes['clc']!=pcfg['hashes']['clc']:raise ValueError('Base assets differ from pilot')
    return dict(hashes=hashes,run_kind='formal online GRPO',runtime={x:version(x) for x in ('torch','transformers','numpy','psutil','pyarrow')},
        data_sha256=io.digest(data),sft_run_id=oldrun,sft_adapter_sha256=done['adapter_sha256'],baseline_batches_sha256=baseline_hash,
        pilot_run_id=io.digest(pcfg),pilot_reference_hash=u['reference_hash'],pilot_frozen_hash=u['frozen_sha256'],
        profile=pcfg['profile'],guard=pcfg['guard'],eval=oldcfg['eval'],seed=SEED,prompts=N,epoch=1,group_size=c.GROUP,
        temperature=c.TEMP,top_p=1.,top_k=0,max_new_tokens=c.CAP,lr=c.LR,beta=c.BETA,epsilon=c.CLIP,weight_decay=0.,
        steps_per_mixed_group=1,checkpoint_every=online.INTERVAL,reward=pcfg['reward'],advantage=pcfg['advantage'],aggregation=pcfg['aggregation']),seal


def supervise(mode,fds,cfg):
    import psutil
    env=v3.assets.worker_env(io);nt=str(cfg['profile']['threads'] if mode=='train' else cfg['eval']['threads'])
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS=nt,MKL_NUM_THREADS=nt,MALLOC_ARENA_MAX='2',
               MALLOC_TRIM_THRESHOLD_='131072',MALLOC_MMAP_THRESHOLD_='131072')
    d=OUT/'watchdog'/f'{time.time_ns()}-{mode}';d.mkdir(parents=True)
    samples=d/'samples.jsonl';before=trial.vm_events();start=time.monotonic();swap0=swap_peak=psutil.swap_memory().used
    peak=0;mins={};stop=None;rc=None;proc=None;guard=sft.guard_lib.WindowsGuard();limits=cfg['guard']
    try:
        with trial.Host() as host,samples.open('x',encoding='utf-8') as log:
            if psutil.virtual_memory().available<limits['initial_wsl_available_bytes'] or swap0>64*MIB:raise MemoryError('Initial WSL memory/swap guard')
            if not host.poll(12):raise RuntimeError('Missing Windows telemetry')
            if host.latest['commit_remaining']<=0:raise MemoryError('Windows commit exhausted')
            proc=subprocess.Popen([sys.executable,'-s','-B','-u','-m','scripts.thinking_grpo_v1_formal','worker',mode,str(samples)],
                                  cwd=io.ROOT,env=env,start_new_session=True,pass_fds=tuple(fds))
            print('MODEL_WORKER_STARTED',mode,proc.pid,d.name,flush=True);p=psutil.Process(proc.pid)
            while proc.poll() is None:
                try:host.poll();rss=p.memory_info().rss;info=trial.linux_process(p.pid)
                except (psutil.NoSuchProcess,FileNotFoundError):break
                now=time.monotonic();av=psutil.virtual_memory().available;sw=psutil.swap_memory().used;swap_peak=max(swap_peak,sw)
                ws=host.latest;vm=trial.vm_events();psi=trial.pressure();peak=max(peak,rss,info.get('VmHWM',0))
                res=dict(wsl_available=av,windows_physical=ws['available_physical'],windows_commit=ws['commit_remaining'])
                for k,n in res.items():mins[k]=min(mins.get(k,n),n)
                warnings,wstop=guard.sample(now,now-host.stamp,res['windows_physical'],res['windows_commit'],psi.get('full',{}).get('avg10',0.))
                log.write(io.dump(dict(unix=time.time(),rss=rss,peak_rss_bytes=peak,swap=sw,vmstat=vm,psi=psi,warnings=warnings,**res))+'\n');log.flush()
                if vm.get('oom_kill',0)>before.get('oom_kill',0):stop='wsl_oom_observed'
                elif rss>limits['wsl_rss_limit_bytes'] or av<limits['wsl_available_floor_bytes'] or sw-swap0>limits['max_swap_growth_bytes']:stop='wsl_resource_guard'
                elif now-start>7*86400:stop='phase_wall_limit'
                else:stop=wstop
                if stop:break
                time.sleep(.45)
    except (OSError,MemoryError,ValueError,RuntimeError,psutil.Error) as e:stop=f'watchdog:{e}'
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
    io.publish(d/'receipt.json',dict(run_id=io.digest(cfg),phase=mode,telemetry=d.name,exit_code=rc,stop=stop,
        wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,minima=mins,swap_baseline_bytes=swap0,swap_peak_bytes=swap_peak,vmstat_delta=vm))
    if rc!=0 or stop:
        diagnostics.diagnostics(d/'failure.json',proc.pid if proc else None,before,after,rc,stop)
        raise RuntimeError(f'{mode} stopped: exit={rc}, reason={stop}, telemetry={d.name}')


def training_report(cfg):
    run=io.digest(cfg);q=io.read_json(OUT/'training_complete.json')
    if (q['run_id']!=run or q['cursor']!=N or q['epoch']!=1 or q['reference_hash']!=cfg['pilot_reference_hash'] or
        m.hash_file(OUT/'final_adapter.pt')!=q['final_adapter_sha256']):raise ValueError('Training completion identity differs')
    blocks=[io.read_json(OUT/'blocks'/f'{n:03}.json') for n in range(online.INTERVAL,N+1,online.INTERVAL)]
    if any(b['run_id']!=run for b in blocks) or sum(b['updates'] for b in blocks)!=q['policy_version']:raise ValueError('Training blocks differ')
    curve=[io.read_json(OUT/'groups'/f'{i:03}.json') for i in range(N)]
    io.immutable_json(OUT/'training_summary.json',dict(**q,groups=N,rollouts=N*c.GROUP,blocks=blocks,curve=curve,
          clarification='Reward is online training diagnostics, not held-out generalization. One step per group; clipping is measured before that step.'))
    lines=['# Thinking GRPO V1 正式训练摘要','',f"- {N} 组 / {N*c.GROUP} 条轨迹；{q['policy_version']} 次真实更新，固定 1 epoch。",
          '- 每组按实际当前 policy rollout；每个混合组仅一步。ratio/clip 均在优化前测量，ratio 接近 1 时不应把保持稳定归功于 clipping。',
          '- 训练奖励是过程诊断，不是泛化正确率。','',
          '| 组段 | 更新数 | 单轨迹成功率 | Pass@4 | 均值 clip / 生效 clip | 生成 h | 更新 min | RSS GiB |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in blocks:
        clip=b['updated_mean']['clip_fraction'];eff=b['updated_mean']['effective_clip_fraction']
        v='—' if clip is None else f'{clip:.2%} / {eff:.2%}'
        lines.append(f"| {b['start']+1}–{b['stop']} | {b['updates']} | {b['reward_mean']:.2%} | {b['pass_at_4']:.2%} | {v} | {b['generation_seconds']/3600:.2f} | {b['update_seconds']/60:.2f} | {b['peak_rss_bytes']/GIB:.2f} |")
    (OUT/'TRAINING_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def pipeline(action):
    fds=[]
    try:
        for d in (OUT,pilot.OUT,SFT,sft.guard_lib.ROOT):
            fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY);fds.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():raise ValueError('Already complete')
        cfgpath=OUT/'configuration.json'
        if action=='start' and cfgpath.exists():raise ValueError('Use resume for existing run')
        pcfg,u,pdata=verify_pilot()
        print('PILOT_ACCEPTED',io.digest(pcfg),u['gradient_norm'],u['max_parameter_change'],flush=True)
        p=OUT/'training_prompts.json'; data=io.read_json(p) if p.exists() else freeze(pdata);io.immutable_json(p,data)
        if (len(data['rows'])!=N or len({r['sample_id'] for r in data['rows']})!=N or data['excluded_pilot_sha256']!=io.digest(pdata) or
            {r['sample_id'] for r in data['rows']}&{r['sample_id'] for r in pdata['rows']}):raise ValueError('Formal train split identity')
        old=io.read_json(SFT/'splits.json');oldcfg=io.read_json(SFT/'configuration.json');_,_,bind=evaluation.controls(SFT,old,oldcfg)
        cfg,seal=configuration(data,pcfg,u,old,oldcfg,bind);io.immutable_json(cfgpath,cfg)
        print('FORMAL_SEALED',io.digest(cfg),N,flush=True)
        if not (OUT/'training_complete.json').exists():seal();supervise('train',fds,cfg);seal()
        training_report(cfg)
        if any(not q[1].exists() for q in evaluation.e.batch_iter(OUT,old,cfg,'grpo')):seal();supervise('eval',fds,cfg);seal()
        evaluation.report(OUT,SFT,old,oldcfg,cfg)
        receipts=[io.read_json(r) for r in sorted((OUT/'watchdog').glob('*/receipt.json'))]
        io.immutable_json(OUT/'resources.json',dict(run_id=io.digest(cfg),attempts=receipts))
        io.immutable_json(OUT/'complete.json',dict(run_id=io.digest(cfg),groups=N,rollouts=N*c.GROUP,dev=128,cross=8,final_test=False))
    except Exception as e:
        io.publish(OUT/'failures'/f'{time.time_ns()}.json',dict(message=str(e),traceback=traceback.format_exc()));raise
    finally:
        for fd in reversed(fds):os.close(fd)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('start','resume','worker'));parser.add_argument('phase',nargs='?',choices=('train','eval'));parser.add_argument('samples',nargs='?');a=parser.parse_args()
    if a.action!='worker':pipeline(a.action);return
    cfg=io.read_json(OUT/'configuration.json')
    if m.hash_file(INITIAL)!=cfg['sft_adapter_sha256']:raise ValueError('SFT adapter changed')
    if a.phase=='train':
        data=io.read_json(OUT/'training_prompts.json')
        if io.digest(data)!=cfg['data_sha256']:raise ValueError('Training split changed')
        online.train(OUT,cfg,data,INITIAL,a.samples)
    elif a.phase=='eval':
        old=io.read_json(SFT/'splits.json');oldcfg=io.read_json(SFT/'configuration.json')
        if io.digest(oldcfg)!=cfg['sft_run_id'] or io.digest(old)!=oldcfg['splits_sha256']:raise ValueError('Evaluation split changed')
        evaluation.run(OUT,old,cfg)
    else:parser.error('worker requires phase')


if __name__=='__main__':main()
