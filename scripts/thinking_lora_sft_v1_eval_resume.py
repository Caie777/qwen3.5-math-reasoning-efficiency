"""Resume only missing generation batches from the already-sealed SFT run."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import statistics
import time
import traceback

from scripts import resource_diagnostics_safe as safe
from scripts import thinking_lora_sft_v1 as exp

OUT,AUDIT,io=exp.OUT,exp.AUDIT,exp.io
GIB=2**30; MIB=2**20
ORIGINAL='1795876535990525703-eval-clc'


def verify():
    import torch
    boot,seal=exp.asset_config(); on_disk=io.read_json(OUT/'inputs.json')
    if boot!=on_disk:raise ValueError('Sealed inputs have changed')
    bundle=io.read_json(OUT/'splits.json'); split_seal=dict(boot_id=io.digest(boot),splits_sha256=io.digest(bundle))
    if split_seal!=io.read_json(OUT/'split-seal.json'):raise ValueError('Sealed data have changed')
    rec=io.read_json(AUDIT/'recommendation.json'); cfg=io.read_json(OUT/'configuration.json')
    if rec['status']!='passed' or cfg!=dict(**boot,**split_seal,profile=rec['profile'],audit_sha256=io.digest(rec)):
        raise ValueError('Sealed formal configuration does not match')
    run=io.digest(cfg); root=OUT/'training'; done=io.read_json(root/'complete.json'); history=done['history']; step=len(bundle['train'])
    if (done['run_id']!=run or done['epoch']!=cfg['epoch'] or done['steps']!=step or step!=512 or
        done['train_assistant_tokens']!=sum(len(row['reply']) for row in bundle['train']) or
        done['train_total_tokens']!=sum(len(row['reply'])+len(row['prompt']) for row in bundle['train']) or
        [(x['step'],x['sample_id']) for x in history]!=[(i,x['sample_id']) for i,x in enumerate(bundle['train'],1)]):
        raise ValueError('Incomplete or foreign training receipt')
    for when in ('before','after'):
        val=io.read_json(root/f'validation-{when}.json')
        if (val['run_id']!=run or val['assistant_token_mean_ce']!=done[f'validation_{when}'] or
            [(x['sample_id'],x['tokens']) for x in val['rows']]!=[(x['sample_id'],len(x['reply'])) for x in bundle['val']]):
            raise ValueError('Validation receipt mismatch')
    adapter=root/'adapter.pt'
    if exp.m.hash_file(adapter)!=done['adapter_sha256']:raise ValueError('Adapter SHA-256 mismatch')
    final=torch.load(adapter,map_location='cpu',weights_only=True)
    checkpoint=torch.load(root/f'step-slot-{step%2}.pt',map_location='cpu',weights_only=True)
    names={f'L{i}.{p}.{k}': shape for i in range(16,24) for p in ('gate_proj','up_proj','down_proj') if (i,p)!=(19,'down_proj')
           for k,shape in (('A',(8,3584 if p=='down_proj' else 1024)),('B',(1024 if p=='down_proj' else 3584,8)))}
    if (checkpoint['run_id']!=run or checkpoint['step']!=step or checkpoint['history']!=history or set(final)!=set(names) or
        set(checkpoint['adapter'])!=set(names) or sum(x.numel() for x in final.values())!=done['parameters'] or
        any(x.dtype!=torch.float32 or tuple(x.shape)!=names[k] or not x.isfinite().all() or not torch.equal(x,checkpoint['adapter'][k])
            for k,x in final.items())):
        raise ValueError('Adapter is not the exact final checkpoint')
    progress={}
    for arm in ('clc','sft'):
        present={'dev':[],'cross':[]}; missing={'dev':[],'cross':[]}
        for split,path,xs,identity in exp.evaluation.batch_iter(OUT,bundle,cfg,arm):
            start=identity['start']
            if not path.exists():missing[split].append(start);continue
            result=exp.evaluation.read_batch(path,identity)
            if ([r['sample_id'] for r in result['rows']]!=[x['sample_id'] for x in xs] or
                any(r['tokens']!=len(r['ids']) or not isinstance(r['prompt_hash'],str) for r in result['rows'])):
                raise ValueError(f'Batch item identity: {path}')
            present[split].append(start)
        progress[arm]=dict(verified=present,missing=missing)
    seal()
    return cfg,bundle,done,progress,seal


def publish_text(path,text):
    # Like the evaluator's existing idempotent artifacts, but atomic for reports.
    if path.exists():
        if path.read_text(encoding='utf-8')!=text:raise ValueError(f'Report differs: {path}')
        return
    import tempfile
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',prefix='.pending-',dir=path.parent,delete=False) as handle:
        temp=Path(handle.name)
        try:
            handle.write(text);handle.flush();os.fsync(handle.fileno());os.link(temp,path)
        finally:temp.unlink(missing_ok=True)


def training_summary(cfg,done):
    hist=done['history']; losses=[r['loss'] for r in hist]; grads=[r['grad_norm'] for r in hist]; phase=[]
    for path in sorted((OUT/'watchdog').glob('*-train/receipt.json')):
        t=io.read_json(path)
        if t['request']['run_id']!=done['run_id']:raise ValueError('Foreign train resource receipt')
        phase.append(t)
    result={k:v for k,v in done.items() if k!='history'}
    result.update(train_row_mean_ce=statistics.mean(losses),
        train_target_token_weighted_ce=math.fsum(r['loss']*r['target_tokens'] for r in hist)/done['train_assistant_tokens'],
        train_first32_ce_mean=statistics.mean(losses[:32]),train_last32_ce_mean=statistics.mean(losses[-32:]),
        grad_norm_min=min(grads),grad_norm_median=statistics.median(grads),grad_norm_max=max(grads),
        learning_rates=sorted({r['lr'] for r in hist}),profile=cfg['profile'],resource_attempts=phase)
    line=['# Thinking LoRA-SFT V1：完整训练摘要','',f"- Run ID: `{done['run_id']}`；{done['steps']} 步，{done['epoch']} epoch；{done['parameters']:,} 个 LoRA 可训练参数。",
          f"- Token：assistant {done['train_assistant_tokens']:,} / 总计 {done['train_total_tokens']:,}；AdamW 学习率 {result['learning_rates']}。",
          f"- 训练 CE：按样本平均 {result['train_row_mean_ce']:.6f}；按监督 token 加权统计 {result['train_target_token_weighted_ce']:.6f}；前/后 32 步 {result['train_first32_ce_mean']:.6f} / {result['train_last32_ce_mean']:.6f}。",
          f"- 独立验证 assistant-token CE：{done['validation_before']:.6f} → {done['validation_after']:.6f}。",
          f"- 梯度范数最小/中位/最大：{min(grads):.5f} / {statistics.median(grads):.5f} / {max(grads):.5f}。",
          f"- 训练步计算合计 {done['compute_seconds']:.1f}s；最近训练进程内部墙钟 {done['last_invocation_wall_seconds']:.1f}s；{done['assistant_tokens_per_second']:.2f} assistant tok/s；训练步峰值 RSS {done['peak_rss_bytes']/GIB:.2f} GiB。",
          f"- 完整 adapter 已与最终 checkpoint 逐张量验证。SHA-256: `{done['adapter_sha256']}`。",
          '- 逐步 loss、LR、梯度、tokens、RSS、吞吐和墙钟保留在 `training/complete.json` 的 history。']
    io.immutable_json(OUT/'training_summary.json',result);publish_text(OUT/'TRAINING_SUMMARY.md','\n'.join(line)+'\n')
    return result


def resources(cfg):
    run=io.digest(cfg); attempts=[]; groups={}
    for path in sorted((OUT/'watchdog').glob('*/receipt.json')):
        r=io.read_json(path); mode=r['request']['mode']
        if mode not in ('train','eval'):continue
        if r['request']['run_id']!=run:raise ValueError('Foreign resource receipt')
        attempts.append(r)
        label=mode if mode=='train' else f"eval-{r['request']['arm']}"
        g=groups.setdefault(label,dict(attempt_wall_seconds=0.,peak_rss_bytes=0,minima={},peak_swap_bytes=0,
            swap_growth_max_bytes=0,vmstat_totals={'oom_kill':0,'pswpin':0,'pswpout':0},attempts=0,stops=[]))
        g['attempts']+=1;g['attempt_wall_seconds']+=r['wall_seconds'];g['peak_rss_bytes']=max(g['peak_rss_bytes'],r['peak_rss_bytes'])
        g['peak_swap_bytes']=max(g['peak_swap_bytes'],r['swap_peak_bytes'])
        g['swap_growth_max_bytes']=max(g['swap_growth_max_bytes'],r['swap_peak_bytes']-r['swap_baseline_bytes'])
        for k,n in r['minima'].items():g['minima'][k]=min(g['minima'].get(k,n),n)
        for k in g['vmstat_totals']:g['vmstat_totals'][k]+=r['vmstat_delta'].get(k,0)
        if r['stop']:g['stops'].append(dict(telemetry=r['telemetry'],stop=r['stop'],exit_code=r['exit_code']))
    io.immutable_json(OUT/'resources.json',dict(run_id=run,attempts=attempts,groups=groups))
    text=['# Thinking LoRA-SFT V1：资源统计','',
          '墙钟按 worker 尝试（含中断）合计，RSS 为观察到的峰值；宿主和 WSL 余量为观察到的最低值。','']
    for label,g in groups.items():
        mins=g['minima'];fmt=lambda k:f'{mins[k]/GIB:.3f}' if k in mins else '未采到'
        text.append(f"- {label}：{g['attempts']} 次，{g['attempt_wall_seconds']/3600:.3f}h，RSS {g['peak_rss_bytes']/GIB:.2f} GiB，最低 WSL/Windows 物理/Windows 提交余量 {fmt('wsl_available')}/{fmt('windows_physical')}/{fmt('windows_commit')} GiB，swap 峰值/最大增量 {g['peak_swap_bytes']/MIB:.1f}/{g['swap_growth_max_bytes']/MIB:.1f} MiB，OOM与换页计数 {g['vmstat_totals']}。")
        text.extend(f"  - {s['telemetry']}: {s['stop']}（退出码 {s['exit_code']}）。" for s in g['stops'])
    publish_text(OUT/'RESOURCE_REPORT.md','\n'.join(text)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('check','resume'));args=parser.parse_args()
    fds=[]
    try:
        for root in (OUT,exp.guard_lib.ROOT):
            fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY);fds.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,bundle,done,progress,seal=verify(); run=io.digest(cfg)
        training_summary(cfg,done)
        cause=io.read_json(OUT/'watchdog'/ORIGINAL/'receipt.json')
        io.immutable_json(OUT/'evaluation_resume_diagnostics.json',dict(run_id=run,worker_stop=cause['stop'],worker_exit=cause['exit_code'],
            prior_telemetry=ORIGINAL,windows_commit_minimum_bytes=cause['minima']['windows_commit'],
            diagnosis_failure='UnicodeDecodeError in legacy PowerShell collector; worker stop retained in resource receipt',
            protection='Original verified eval-windows-emergency-v1 policy unchanged; this was a commit emergency, not a physical-memory-only event',
            diagnostics_transport='bounded byte capture with UTF-8 replacement and base64 on invalid bytes; errors cannot mask primary stop'))
        print('EVAL_RESUME_VERIFIED',run,progress,flush=True)
        if args.action=='check':return
        if (OUT/'complete.json').exists():raise ValueError('Experiment already complete')
        # Substitute only the failure callback in this parent. Model/eval worker sources stay byte-identical.
        exp.trial.diagnostics=safe.diagnostics
        for arm in ('clc','sft'):
            if any(progress[arm]['missing'].values()):
                seal();exp.supervise(dict(mode='eval',arm=arm,run_id=run,boot_id=cfg['boot_id'],splits_sha256=cfg['splits_sha256']),
                                      tuple(fds),7*86400,f'eval-{arm}',cfg['eval']['threads']);seal()
        exp.evaluation.report(OUT,bundle,cfg);resources(cfg)
        io.immutable_json(OUT/'complete.json',dict(run_id=run,training_steps=done['steps'],evaluation='evaluation.json',reinforcement_learning=False))
    except Exception as exc:
        if args.action=='resume':
            try:io.publish(OUT/'failures'/f'{time.time_ns()}.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
            except Exception:pass
        raise
    finally:
        for fd in reversed(fds):os.close(fd)


if __name__=='__main__':main()
