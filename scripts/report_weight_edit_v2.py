#!/usr/bin/env python3
"""Offline paired report for CLC V2. On cutoffs are archived trajectory slices."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

if __package__:
    from . import report_weight_edit_v1 as old
else:
    import report_weight_edit_v1 as old

ROOT = Path(__file__).resolve().parents[1]/'outputs/weight_editing_reproduction_v2'
ARMS = ('base','clc')
CAPS = {'on':4096,'off':256}
CUTS = (1024,2048,3072,4096)
DRAWS, SEED = old.DRAWS, old.SEED
read, digest, require, stats = old.read, old.digest, old.require, old.stats
OPEN, CLOSE, EOS = old.OPEN, old.CLOSE, old.EOS
POSITIONS = ('first_correct_numeric_token','explicit_numeric_token','correct_to_submission_tokens')


def numeric_evidence(m, n, label):
    status = m.get('numeric_alignment_status','unmeasured')
    require(status in ('measured','unaligned','unmeasured'),f'{label}: invalid numeric alignment status')
    if status != 'unmeasured' or 'first_correct_numeric_is_proxy' in m:
        require(m.get('first_correct_numeric_is_proxy') is True,f'{label}: numeric proxy flag missing')
    first, explicit, delta=(m.get(k) for k in POSITIONS)
    require(all(x is None or type(x) is int and 1<=x<=n for x in (first,explicit)),f'{label}: invalid numeric token position')
    require(status=='measured' or all(x is None for x in (first,explicit,delta)),f'{label}: numeric positions without alignment')
    require(explicit is None or m['explicit_prediction'] is not None,f'{label}: numeric position without explicit answer')
    if delta is not None:
        require(type(delta) is int and delta>=0 and m['explicit_correct'] is True and first is not None and explicit is not None
                and delta==explicit-first,f'{label}: invalid numeric-to-submission distance')
    return {'numeric_alignment_status':status,'first_correct_numeric_is_proxy':True,**dict(zip(POSITIONS,(first,explicit,delta)))}


def score_off(row, label):
    """V2 explicit scoring is shared; Off has no thinking-close requirement."""
    r, m = row['result'],row['metrics']
    if row['error'] is not None:
        return {**old.metrics(row,label,CAPS['off']),'valid_close':None}
    require(isinstance(r,dict) and isinstance(m,dict),f'{label}: missing scores')
    ids=r['raw_generated_ids']; cap=CAPS['off']
    require(isinstance(ids,list) and 0<len(ids)<=cap and all(type(x) is int and x>=0 for x in ids)
            and r['generated_tokens']==len(ids) and r['limit_hit'] is (len(ids)==cap)
            and r.get('max_new_tokens',cap)==cap,f'{label}: wrong Off budget')
    eos=ids[-1]==EOS
    require(EOS not in ids[:-1] and r['eos_terminated'] is eos and r['stop_reason']==('eos' if eos else 'max_new_tokens')
            and (eos or len(ids)==cap),f'{label}: inconsistent Off stopping evidence')
    closes=[i for i,x in enumerate(ids,1) if x==CLOSE]
    require(r['observed_close_boundary'] is bool(closes) and m['close_positions']==closes and m['forced_close'] is False
            and m['autonomous_close_position']==(closes[0] if closes else None),f'{label}: Off boundary evidence mismatch')
    require(r['thinking_tokens']==0 and not r['thinking_ended'] and not r.get('entered_thinking',False)
            and (not {OPEN,CLOSE}.intersection(ids) or r['parse_error']),f'{label}: unexpected Off thinking span')
    pred=m['explicit_prediction']
    require(pred is None or isinstance(pred,str) and pred and r['final_answer_produced'] and not r['parse_error'],f'{label}: Off prediction outside valid final')
    correct=pred is not None and pred==row['sample']['gt']; wrong=pred is not None and not correct
    flags=dict(primary=correct and eos,explicit_correct=correct,correct_without_eos=correct and not eos,
               natural_eos=eos,early_wrong=bool(closes and closes[0]<=768 and not correct))
    require(all(m[k] is v for k,v in flags.items()),f'{label}: V2 Off score mismatch')
    bucket=('correct_and_eos' if correct and eos else 'explicit_correct_without_eos' if correct else
            ('explicit_wrong_with_eos' if eos else 'explicit_wrong_without_eos') if wrong else
            'invalid_boundaries' if r['parse_error'] else 'final_without_unique_numeric_answer' if r['final_answer_produced'] else 'no_final')
    mem=row.get('memory') or {}
    out=dict(error=None,failed=False,**flags,explicit_wrong=wrong,explicit_wrong_with_eos=wrong and eos,explicit_prediction=pred,
             valid_close=None,observed_close=bool(closes),close_positions=closes,limit_hit=r['limit_hit'],
             parse_error=r['parse_error'],stop_reason=r['stop_reason'],final_answer_produced=r['final_answer_produced'],
             generated_tokens=len(ids),thinking_tokens=0,final_tokens=r['final_tokens'],outcome_bucket=bucket,
             observed_thinking_repetition=None,thinking_repeated_8gram_ratio=None,thinking_periodic_repeat_witness=None,
             **{k:old.shared.optional_number(row.get(k),label) for k in ('seconds','end_to_end_seconds','tokens_per_second')},
             **{k:old.shared.optional_number(mem.get(k),label) for k in ('sampled_peak_rss_bytes','process_lifetime_peak_rss_bytes')})
    require(out['seconds'] is not None and out['end_to_end_seconds'] is not None and out['end_to_end_seconds']+1e-6>=out['seconds'],f'{label}: bad Off timings')
    require(type(out['final_tokens']) is int and 0<=out['final_tokens']<=len(ids),f'{label}: invalid final token count')
    return out


def summarize(rows, mode):
    good=[r for r in rows if not r['failed']]
    keys=('primary','explicit_correct','explicit_wrong','explicit_wrong_with_eos','natural_eos','correct_without_eos','limit_hit','parse_error','observed_close')
    if mode=='on': keys+=('valid_close','observed_thinking_repetition')
    counts={k:sum(r[k] is True for r in good) for k in keys}
    aligned=[r for r in good if r['numeric_alignment_status']=='measured']
    return dict(n=len(rows),scored=len(good),failed=len(rows)-len(good),counts=counts,
                rates_all={k:v/len(rows) for k,v in counts.items()},close_applicable=mode=='on',
                outcome_buckets=dict(Counter(r['outcome_bucket'] for r in rows)),
                distributions={k:stats(r[k] for r in good) for k in ('generated_tokens','thinking_tokens','final_tokens','seconds',
                    'end_to_end_seconds','tokens_per_second','sampled_peak_rss_bytes','process_lifetime_peak_rss_bytes','thinking_repeated_8gram_ratio')},
                numeric=dict(alignment_counts=dict(Counter(r['numeric_alignment_status'] for r in good)),
                    measured_without_gold_mention=sum(r['first_correct_numeric_token'] is None for r in aligned),
                    aligned_gold_mention=sum(r['first_correct_numeric_token'] is not None for r in aligned),
                    distributions={k:stats(r[k] for r in aligned) for k in POSITIONS}))


def paired(pairs, keys, *, draws=DRAWS):
    """One set of whole-pair resamples for all requested paired contrasts."""
    n=len(pairs); distribution=[[] for _ in keys]
    require(draws>0,'Bootstrap needs positive resample count')
    if n:
        rng=random.Random(SEED)
        vectors=[tuple(int(p['clc'][k])-int(p['base'][k]) for k in keys) for p in pairs]
        for _ in range(draws):
            for out,vals in zip(distribution,zip(*(vectors[j] for j in rng.choices(range(n),k=n)))):
                out.append(sum(vals))
    result={}
    for key,ds in zip(keys,distribution):
        c=Counter((p['base'][key],p['clc'][key]) for p in pairs); up,down=c[False,True],c[True,False]
        interval=None
        if ds:
            ds.sort();interval=[]
            for q in (.025,.975):
                at=(len(ds)-1)*q; lo,hi=math.floor(at),math.ceil(at)
                interval.append((ds[lo]+(ds[hi]-ds[lo])*(at-lo))*100/n)
        result[key]=dict(n=n,base_only=down,clc_only=up,both=c[True,True],neither=c[False,False],
                         clc_minus_base_percentage_points=100*(up-down)/n if n else None,ci95_percentage_points=interval)
    return result


def trajectory(pairs):
    """Retrospective bound: no prefix re-scoring and no counterfactual decoding."""
    limit={}
    for cut in CUTS:
        counts={}
        for arm in ARMS:
            good=[p[arm] for p in pairs if not p[arm]['failed']]
            stopped=lambda r: r['natural_eos'] and r['generated_tokens']<=cut
            counts[arm]=dict(n=len(pairs),scored_trajectory=len(good),unavailable=len(pairs)-len(good),
                strict_success_eos_by_cut=sum(r['primary'] and stopped(r) for r in good),
                explicit_wrong_eos_by_cut=sum(r['explicit_wrong_with_eos'] and stopped(r) for r in good),
                eos_by_cut=sum(stopped(r) for r in good),
                valid_close_in_full_layout_by_cut=sum(r['valid_close'] and r['close_positions'][0]<=cut for r in good),
                observed_close_by_cut=sum(bool(r['close_positions'] and r['close_positions'][0]<=cut) for r in good),
                no_eos_reaching_cut=sum(r['generated_tokens']>=cut and not stopped(r) for r in good),
                aligned_gold_mention_by_cut=sum(r['first_correct_numeric_token'] is not None and r['first_correct_numeric_token']<=cut for r in good),
                aligned_numeric_scans=sum(r['numeric_alignment_status']=='measured' for r in good))
        limit[str(cut)]=counts
    return limit


def report_mode(root, mode, samples, run_id):
    directory=root/mode; cap=CAPS[mode]; n=len(samples); rt=read(directory/'runtime.json')
    require(rt['status']=='complete' and rt['mode']==mode and rt['cap']==cap and rt['run_id']==run_id and rt['paired_questions']==n,
            f'{mode}: incomplete or inconsistent runtime')
    rec=directory/'records'
    require({p.name for p in rec.glob('*.json')}=={f'{i:03d}-{a}.json' for i in range(n) for a in (*ARMS,'pair')},f'{mode}: missing or unexpected records')
    pairs=[]
    for i,s in enumerate(samples):
        receipt=read(rec/f'{i:03d}-pair.json'); sid=s['sample_id']
        require(all(receipt[k]==v for k,v in dict(index=i,mode=mode,cap=cap,sample_id=sid,run_id=run_id).items())
                and set(receipt['arms'])==set(ARMS),f'{mode}/{i}: bad pair receipt')
        pair=dict(index=i,sample_id=sid,gold=s['gt'],arm_digests=receipt['arms']); prompts=set()
        for arm in ARMS:
            path=rec/f'{i:03d}-{arm}.json'; row=read(path); label=f'{mode}/{i}/{arm}'
            require(all(row[k]==v for k,v in dict(index=i,arm=arm,mode=mode,cap=cap,run_id=run_id,sample=s).items())
                    and receipt['arms'][arm]==digest(row) and row['arm_sha256']==digest({k:v for k,v in row.items() if k!='arm_sha256'}),f'{label}: mixed sample/arm or digest mismatch')
            ph=row['prompt_ids_sha256'];require((row['error'] is not None and ph is None) or isinstance(ph,str) and ph,f'{label}: bad prompt identity')
            if ph is not None: prompts.add(ph)
            data=old.metrics(row,label,cap) if mode=='on' else score_off(row,label)
            if not data['failed']:
                data.update(numeric_evidence(row['metrics'],data['generated_tokens'],label))
            pair[arm]={**data,'record':str(path.relative_to(root))}
        require(len(prompts)<=1,f'{mode}/{i}: mismatched paired prompt IDs')
        pairs.append(pair)
    for p in pairs:
        for a in ARMS:
            if p[a]['failed']:
                p[a].update(primary=False,explicit_wrong_with_eos=False,valid_close=False if mode=='on' else None)
    keys=('primary','explicit_wrong_with_eos')+ (('valid_close',) if mode=='on' else ())
    both=[p for p in pairs if not any(p[a]['failed'] for a in ARMS)]
    return dict(n=n,cap=cap,runtime=rt,arms={a:summarize([p[a] for p in pairs],mode) for a in ARMS},
                paired_all=paired(pairs,keys),paired_both_scored=paired(both,keys),trajectory=trajectory(pairs) if mode=='on' else None,pairs=pairs)


def collect(root, mode='both'):
    require(mode in (*CAPS,'both'),'Unknown mode')
    root=Path(root)
    cfg=read(root/'configuration.json'); fb=(root/'frozen.json').read_bytes(); frozen=json.loads(fb)
    require(cfg['prefix_equivalence']=='trajectory_only' and hashlib.sha256(fb).hexdigest()==cfg['frozen_sha256'],
            'Frozen hash or trajectory-only protocol mismatch')
    run_id=digest(cfg); modes={}
    for m in CAPS if mode=='both' else (mode,):
        samples=frozen[m]
        require(isinstance(samples,list) and samples and len({str(s['sample_id']) for s in samples})==len(samples),f'{m}: invalid frozen samples')
        modes[m]=report_mode(root,m,samples,run_id)
    return dict(schema_version=1,run_id=run_id,configuration=cfg,source=str(root.resolve()),modes=modes,
                primary='V2 unique explicit correct numeric Final + natural EOS',
                policy='On cutoffs are prefixes of one 4096-token trajectory; no fresh decoding or proof of independent-budget equivalence. Off has no close criterion.',
                bootstrap=dict(unit='whole paired question',seed=SEED,resamples=DRAWS,ci='pointwise 95% percentile, linear interpolation, unadjusted'),
                numeric_note='A matching target value anywhere in raw generated text is a retrospective proxy, not verified reasoning. Positions are 1-based generated IDs, excluding prompt; unavailable is not a miss. No estimate from characters. Gaps are reported only for measured explicit correct endpoints.')


def markdown(r):
    lines=['# CLC V2 配对报告','','主指标：唯一显式正确末答且自然 EOS。On 和 Off 独立统计，不合并；失败臂不算成功也不算显式错答。','',
           '数字首现仅为文本代理，可能是题干数字或猜测，不证明正确推导。位置按原生成 token（不含 prompt），未测或无法对齐不视为未命中。','',
           f'配对区间：固定种子 {SEED}，{DRAWS:,} 次整题配对重抽，95% 百分位区间，未调整多重比较。','']
    def med(d): return '—' if d['n']==0 else f"{d['median']:.3f} (n={d['n']})"
    for mode,x in r['modes'].items():
        a=x['arms']; lines += [f"## Thinking {mode} · {x['cap']} token · {x['n']} 对",'','| 指标 | base | clc |','|---|---:|---:|']
        labels=dict(primary='严格成功',valid_close='有效关闭',correct_without_eos='显式正确但未自然结束',explicit_wrong_with_eos='显式错答且 EOS',natural_eos='自然 EOS',limit_hit='触顶')
        for k,title in labels.items():
            if k not in a['base']['counts']: continue
            lines.append(f'| {title} | '+' | '.join(f"{a[b]['counts'][k]}/{x['n']}" for b in ARMS)+' |')
        lines.append('| 执行失败 | '+' | '.join(str(a[b]['failed']) for b in ARMS)+' |')
        for k,title in [('generated_tokens','生成 token'),('thinking_tokens','Thinking token'),('final_tokens','Final token'),('seconds','生成调用秒'),('end_to_end_seconds','端到端秒'),('tokens_per_second','生成 token/s'),('sampled_peak_rss_bytes','采样峰值 RSS（字节）'),('process_lifetime_peak_rss_bytes','进程峰值 RSS（字节）')]:
            lines.append(f'| {title}中位数 | '+' | '.join(med(a[b]['distributions'][k]) for b in ARMS)+' |')
        for k,title in zip(POSITIONS,('正确数值首现 token','显式数值末端 token','正确数值首现到提交的 token 距离')):
            lines.append(f'| {title}中位数 | '+' | '.join(med(a[b]['numeric']['distributions'][k]) for b in ARMS)+' |')
        for status,text in [('measured','成功对齐'),('unaligned','无法对齐'),('unmeasured','未测')]:
            lines.append(f'| 数值扫描：{text} | '+' | '.join(str(a[b]['numeric']['alignment_counts'].get(status,0)) for b in ARMS)+' |')
        lines += ['','| 配对范围 / 指标 | n | 仅 clc | 仅 base | 差值（百分点） | 95% 区间 |','|---|---:|---:|---:|---:|---:|']
        for scope in ('paired_all','paired_both_scored'):
            for k,p in x[scope].items():
                val=lambda z:'—' if z is None else f'{z:+.2f}'
                ci=' 至 '.join(map(val,p['ci95_percentage_points'])) if p['ci95_percentage_points'] else '—'
                lines.append(f"| {'全部' if scope=='paired_all' else '双臂可评分'} / {labels[k]} | {p['n']} | {p['clc_only']} | {p['base_only']} | {val(p['clc_minus_base_percentage_points'])} | {ci} |")
        lines.append('')
        if mode=='on':
            lines += ['### On 轨迹截面（同一条归档轨迹；不是独立预算实验）','',
                      '| 切点 | 严格成功+EOS（base / clc） | 有效关闭（base / clc） | 到切点仍无 EOS（base / clc） |','|---:|---:|---:|---:|']
            for cut,item in x['trajectory'].items():
                cells=[' / '.join(str(item[b][k]) for b in ARMS) for k in ('strict_success_eos_by_cut','valid_close_in_full_layout_by_cut','no_eos_reaching_cut')]
                lines.append(f'| {cut} | '+' | '.join(cells)+' |')
            lines += ['', '有效关闭依据完整归档结构回顾判定；不在切点重新解析、生成或估计独立预算耗时。','']
    lines += ['原始记录引用、逐题配对、其他分布见 [paired_results.json](<paired_results.json>)。','']
    return '\n'.join(lines)


def publish_idempotent(dest, outputs):
    missing=[]
    for name,text in outputs:
        path=dest/name
        if path.exists():
            require(path.read_bytes()==text.encode('utf-8'),f'Refusing to overwrite mismatched report: {path}')
        else:
            missing.append((name,text))
    if missing: old.shared.publish_many(dest,missing)
    return len(missing)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=ROOT)
    cli.add_argument('--mode',choices=(*CAPS,'both'),default='both')
    cli.add_argument('--stdout',choices=('json','markdown'),help='read only; never publishes')
    args=cli.parse_args(); root=args.root.resolve()
    try:
        report=collect(root,args.mode); js=json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n'; md=markdown(report)
        if args.stdout: print(js if args.stdout=='json' else md,end='')
        else:
            dest=root if args.mode=='both' else root/args.mode
            n=publish_idempotent(dest,[('paired_results.json',js),('SUMMARY.md',md)])
            print(f'{dest}: {n} newly published report file(s)')
    except (OSError,ValueError,TypeError,KeyError) as exc:
        cli.exit(1,f'{cli.prog}: {exc}\n')


if __name__=='__main__':
    main()
