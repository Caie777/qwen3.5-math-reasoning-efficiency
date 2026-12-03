"""One pass over local paths, then hash only same-size large duplicate candidates."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import stat

from scripts import evaluate_thinking_sft as io

GIB=2**30
MIB=2**20


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def storage(root):
    logical=Counter();allocated=Counter();categories=Counter();files=[];by_size=defaultdict(list);inodes=set();skipped=[]
    for parent, dirs, names in os.walk(root,followlinks=False):
        for name in names:
            path=Path(parent)/name;rel=path.relative_to(root);parts=rel.parts
            if parts[0] in ('outputs',) and len(parts)>1 and parts[1] in ('efficiency_audit_v1','thinking_lora_sft_v1'):continue
            try:s=path.lstat()
            except FileNotFoundError:skipped.append(str(rel));continue
            if not stat.S_ISREG(s.st_mode):continue
            key='/'.join(parts[:2] if parts[0]=='outputs' else parts[:1]);fid=(s.st_dev,s.st_ino)
            logical[key]+=s.st_size
            if fid not in inodes:allocated[key]+=s.st_blocks*512;inodes.add(fid)
            ext=path.suffix.lower();category=('temporary' if name.startswith(('.pending-','tmp_')) or ext in ('.tmp','.part','.lock') else
                'checkpoint' if name.startswith(('step-','checkpoint-','optimizer')) or any(a.startswith('checkpoint-') for a in parts) else
                'weight_or_array' if ext in ('.gguf','.safetensors','.pt','.pth','.bin','.npz','.npy') else
                'cache' if any(a in ('.cache','__pycache__','.pytest_cache') for a in parts) else
                'trajectory_or_log' if ext in ('.jsonl','.log') else 'other')
            if parts[0]=='outputs':categories[category]+=s.st_size
            if s.st_size>=32*MIB:files.append((s.st_size,str(rel),category))
            if s.st_size>=8*MIB:by_size[s.st_size].append((str(rel),fid))
    duplicates=[]
    for size, group in by_size.items():
        if len(group)<2:continue
        by_hash=defaultdict(list);memo={}
        for name,fid in group:
            try:
                if fid not in memo:memo[fid]=sha(root/name)
            except FileNotFoundError:skipped.append(name);continue
            by_hash[memo[fid]].append((name,fid))
        for h, rows in by_hash.items():
            if len(rows)>1:duplicates.append(dict(sha256=h,size=size,paths=[r[0] for r in rows],distinct_inodes=len({r[1] for r in rows})))
    return dict(project_logical_bytes=sum(logical.values()),project_unique_inode_allocated_bytes=sum(allocated.values()),
        outputs_logical_bytes=sum(v for k,v in logical.items() if k=='outputs' or k.startswith('outputs/')),
        logical_by_area=dict(logical),allocated_by_area=dict(allocated),outputs_by_category=dict(categories),
        large_files=sorted(files,reverse=True),exact_duplicates=sorted(duplicates,key=lambda x:-x['size']),
        case='Regular files only; symlinks not followed, hard-linked inodes counted once for allocation; candidate SHA-256 groups >=8 MiB; no sparse/reflink savings claimed.',skipped=skipped)


def historical():
    root=io.ROOT/'outputs/learnable_weight_editing_v2/attempt-prefix-bounded/formal'
    weights=io.read_json(root/'training/dpo/weights.json'); hist=weights['history']; b=io.read_json(root/'budget.json')
    if b['run_id']!=weights['run_id'] or len(hist)!=24:raise ValueError('LSWE baseline identity or step count changed')
    epochs=[]
    for p in sorted((root/'watchdog').glob('*/receipt.json')):
        r=io.read_json(p); rows=p.with_name('samples.jsonl'); starts=None;ends=None;peak_swap=0
        if rows.is_file():
            with rows.open() as handle:
                for line in handle:
                    if not line.endswith('\n'):continue
                    s=json.loads(line); x=s.get('swap_used'); ts=s.get('timestamp')
                    if starts is None:starts=(ts,x)
                    ends=(ts,x);peak_swap=max(peak_swap,x or 0)
        epochs.append(dict(telemetry=p.parent.name,swap_start_bytes=None if starts is None else starts[1],
                           swap_peak_bytes=peak_swap,last_sample_at=None if ends is None else ends[0],**r))
    generated=[]
    for split in ('dev','holdout'):
        for p in sorted((root/'generation'/split).glob('*.json')):
            r=io.read_json(p)
            if r['identity']['run_id']!=b['run_id'] or r['digest']!=io.digest(r['result']):raise ValueError('Generation integrity differs')
            generated.append(dict(mode=split,batch=p.stem,performance=r['result']['performance']))
    return dict(run_id=b['run_id'],training_steps=len(hist),step_seconds=sum(x['seconds'] for x in hist),
         median_step_seconds=sorted(x['seconds'] for x in hist)[len(hist)//2],peak_step_rss_bytes=max(x['lifetime_rss_bytes'] for x in hist),
         ss=[{k:x[k] for k in ('seconds','peak_rss_bytes','lifetime_rss_bytes','available_start_bytes','available_end_bytes','swap_before','swap_after')} for x in hist],
         worker_attempts=epochs,completed_generation_batches=generated,formal_disposition=io.read_json(root/'complete.json'))


def audit(out):
    path=out/'static.json'
    if path.exists():return io.read_json(path)
    result=dict(storage=storage(io.ROOT),lswe_v2=historical())
    s=result['storage']; h=result['lswe_v2']; lines=['# 工程效率审计 V1（静态与历史基线）','',
        f"项目常规文件逻辑量 {s['project_logical_bytes']/GIB:.2f} GiB；按唯一 inode 计分配 {s['project_unique_inode_allocated_bytes']/GIB:.2f} GiB；outputs {s['outputs_logical_bytes']/GIB:.2f} GiB。",'',
        s['case'],'','## 存储前 15 项','']
    lines += [f'- `{k}`：{n/GIB:.3f} GiB' for k,n in sorted(s['logical_by_area'].items(),key=lambda x:-x[1])[:15]]
    lines += ['','## outputs 类型占用','']+[f'- {k}: {n/GIB:.3f} GiB' for k,n in sorted(s['outputs_by_category'].items(),key=lambda x:-x[1])]
    lines += ['','## 内容完全相同的大文件','']+[f"- {x['size']/MIB:.1f} MiB × {x['distinct_inodes']} 个独立 inode: "+', '.join(f'`{p}`' for p in x['paths']) for x in s['exact_duplicates']]
    if not s['exact_duplicates']:lines+=['- 未发现达到候选阈值的字节相同组。']
    lines += ['', '建议：封存资产先校验引用、run ID 和哈希，不就地清理；未被引用的临时件、重复导出权重和可重建缓存优先评估。新实验只保留两槽原子断点与最终 adapter。不同随机阶段的 checkpoint 不视为可去重。','',
             '## LSWE-DPO V2 实测（复用正式回执）', '',
             f"训练 {h['training_steps']} 步，已落盘训练步合计 {h['step_seconds']/3600:.2f} h，单步中位约 {h['median_step_seconds']:.1f} s，步内进程生命周期峰值 {h['peak_step_rss_bytes']/GIB:.2f} GiB。",'']
    for q in h['worker_attempts']:
        mins=q.get('minima',{});w=q['worker'];d=q['vmstat_delta']; fmt=lambda key:f'{mins[key]/GIB:.2f}' if mins.get(key) is not None else 'NA'
        lines.append(f"- `{q['telemetry']}` {w}：{q['seconds']:.1f}s，RSS {q['observed_peak_rss']/GIB:.2f} GiB；WSL/宿主物理/宿主提交最小 {fmt('wsl_available')}/{fmt('windows_physical')}/{fmt('windows_commit')} GiB；swap 峰值 {q['swap_peak_bytes']/MIB:.1f} MiB，swap in/out {d.get('pswpin')}/{d.get('pswpout')} 页，OOM {d.get('oom_kill')}；停止原因 {q['guard']}。")
    lines += ['', '## 代码成本与后续在线 RLVR', '',
              '- 冻结前缀保持无图；LoRA CE 只计算 assistant 标签，LM Head 分块只保留 dCE/dhidden，不保留词表图；检查点只给可训练后缀。历史 LSWE 顺序重放为 exact DPO 所需，本次标准 CE 不重新跑 chosen/rejected。',
              '- 无损 BF16 backing 按需转 FP32，不把舍入当作优化；逐组评估转换与驻留内存。生成每个评测臂一次加载，通过批次原子回执续跑。',
              '- 生成 engine 的现配置是 greedy；在线 RLVR 仍需显式采样接口、逐 rollout seed、采样策略 logp/KL 对齐、缓存隔离、失败/超时指标及策略版本。可复用已封存 Thinking parser、严格完成和数值验证、assistant token 对齐及 head 分块 CE/logp（在线 logp 需要新增逐 token 账本）。',
              '- 未来奖励：正确且正常完成=1，否则=0；group=4。记录每组成功数 k∈[0,4]、全零/全一比例、0<k<4 比例以及生成时间/token/RSS。当前不采样、不跑 RL、不设混合奖励。']
    tmp=out/'STATIC_REPORT.md';tmp.parent.mkdir(parents=True,exist_ok=True)
    payload='\n'.join(lines)+'\n'
    if tmp.exists() and tmp.read_text()!=payload:raise ValueError('Static report differs')
    tmp.write_text(payload,encoding='utf-8');io.immutable_json(path,result);return result
