#!/usr/bin/env python3
"""Verify completed weight-editing records and report paired results; stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

if __package__:
    from . import report_thinking_v3 as shared
else:
    import report_thinking_v3 as shared

ROOT = Path(__file__).resolve().parents[1] / 'outputs/weight_editing_reproduction_v1'
CAPS = {'1024': 'samples', '4096': 'samples_4096'}
ARMS = ('base', 'astra', 'clc')
COMPARISONS = (('astra','base'), ('clc','base'), ('clc','astra'))
OUTCOMES = ('primary', 'valid_close', 'explicit_wrong_with_eos')
DRAWS, SEED = 10_000, 3407
OPEN, CLOSE, EOS = shared.OPEN, shared.CLOSE, shared.EOS
read, digest, require, stats = shared.read, shared.digest, shared.require, shared.stats


def metrics(row, label, cap):
    """Validate the archived V2 score flags, never score plain numeric fallbacks."""
    m, r, error = row['metrics'], row['result'], row['error']
    mem = row.get('memory') or {}
    data = dict(error=error, failed=error is not None,
                **{k:shared.optional_number(row.get(k), f'{label}/{k}') for k in ('seconds','end_to_end_seconds','tokens_per_second')},
                **{k:shared.optional_number(mem.get(k), f'{label}/{k}') for k in ('sampled_peak_rss_bytes','process_lifetime_peak_rss_bytes')})
    if error is not None:
        require(isinstance(error,dict) and r is None and m is None, f'{label}: inconsistent failed record')
        return {**data, **dict.fromkeys(OUTCOMES,False), 'outcome_bucket':'execution_failure'}
    require(isinstance(r,dict) and isinstance(m,dict) and data['seconds'] is not None and data['end_to_end_seconds'] is not None,
            f'{label}: missing measured timings or result')
    require(data['end_to_end_seconds'] + 1e-6 >= data['seconds'], f'{label}: end-to-end time shorter than generation')
    ids = r['raw_generated_ids']
    require(isinstance(ids,list) and 0 < len(ids) <= cap and all(type(t) is int and t>=0 for t in ids), f'{label}: invalid generated IDs')
    require(r['generated_tokens']==len(ids) and r['limit_hit'] is (len(ids)==cap)
            and r.get('max_new_tokens',cap)==cap, f'{label}: cap or token accounting mismatch')
    close = [i for i,t in enumerate(ids,1) if t==CLOSE]
    require(r['observed_close_boundary'] is bool(close) and m['close_positions']==close and m['forced_close'] is False
            and m['autonomous_close_position']==(close[0] if close else None), f'{label}: close evidence mismatch')
    eos = ids[-1]==EOS
    require(EOS not in ids[:-1] and r['eos_terminated'] is eos and r['stop_reason']==('eos' if eos else 'max_new_tokens')
            and (eos or len(ids)==cap), f'{label}: inconsistent stopping evidence')
    valid = r['thinking_ended']
    require(type(valid) is bool and (not valid or len(close)==1 and OPEN not in ids and not r['parse_error']), f'{label}: invalid valid-close flag')
    pred = m['explicit_prediction']
    require(pred is None or isinstance(pred,str) and bool(pred) and valid and r['final_answer_produced'],
            f'{label}: explicit prediction outside valid final span')
    correct = pred is not None and pred==row['sample']['gt']
    wrong = pred is not None and not correct
    flags = dict(explicit_correct=correct, primary=correct and eos, correct_without_eos=correct and not eos,
                 natural_eos=eos, early_wrong=bool(close and close[0]<=768 and not correct))
    require(all(m[k] is v for k,v in flags.items()), f'{label}: inconsistent V2 score flags')
    rep = r['repetition']
    require(isinstance(rep,dict) and type(rep['suspected_repetition']) is bool, f'{label}: missing token repetition evidence')
    ratio = rep.get('repeated_8gram_ratio')
    require(ratio is None or shared.number(ratio) and ratio<=1, f'{label}: invalid 8-gram ratio')
    data.update(**flags,explicit_prediction=pred,explicit_wrong=wrong,explicit_wrong_with_eos=wrong and eos,
                valid_close=valid,observed_close=bool(close),close_positions=close,parse_error=r['parse_error'],
                limit_hit=r['limit_hit'],stop_reason=r['stop_reason'],final_answer_produced=r['final_answer_produced'],
                generated_tokens=len(ids),thinking_tokens=r['thinking_tokens'],final_tokens=r['final_tokens'],
                observed_thinking_repetition=rep['suspected_repetition'],thinking_repeated_8gram_ratio=ratio,
                thinking_periodic_repeat_witness=rep.get('consecutive_block_witness'))
    for k in ('thinking_tokens','final_tokens'):
        require(type(data[k]) is int and 0<=data[k]<=len(ids),f'{label}: invalid content token count')
    require(data['thinking_tokens']+data['final_tokens']<=len(ids),f'{label}: content token accounting mismatch')
    data['outcome_bucket']=shared.outcome_bucket(data)
    return data


def paired_statistics(pairs, *, all_three_scored=False, draws=DRAWS):
    """Percentile intervals on paired score differences; preserve within-row dependence."""
    require(type(draws) is int and draws > 0, 'Bootstrap draws must be positive')
    rows=[p for p in pairs if not all_three_scored or not any(p[a]['failed'] for a in ARMS)]
    n=len(rows)
    tests=[(metric,t,b) for metric in OUTCOMES for t,b in COMPARISONS]
    vectors=[tuple(int(p[t][k])-int(p[b][k]) for k,t,b in tests) for p in rows]
    sampled=[[] for _ in tests]
    if n:
        rng=random.Random(SEED)
        for _ in range(draws):
            idx=rng.choices(range(n),k=n)
            # Transpose the resampled rows once for all nine contrasts.
            for bucket, values in zip(sampled,zip(*(vectors[i] for i in idx))):
                bucket.append(sum(values))
    out={k:{} for k in OUTCOMES}
    for (metric,t,b),samples in zip(tests,sampled):
        cnt=Counter((p[t][metric],p[b][metric]) for p in rows)
        up, down=cnt[True,False],cnt[False,True]
        interval=None
        if samples:
            values=sorted(samples)
            interval=[]
            for p in (.025,.975):
                at=(len(values)-1)*p; low=math.floor(at); high=math.ceil(at)
                interval.append(100*(values[low]+(values[high]-values[low])*(at-low))/n)
        out[metric][f'{t}_minus_{b}']=dict(n=n,treatment=t,baseline=b,both=cnt[True,True],
             treatment_only=up,baseline_only=down,neither=cnt[False,False],
             treatment_total=up+cnt[True,True],baseline_total=down+cnt[True,True],
             delta_percentage_points=100*(up-down)/n if n else None,ci95_percentage_points=interval)
    return out


def arm_summary(rows):
    good=[x for x in rows if not x['failed']]
    flags=('primary','valid_close','observed_close','explicit_correct','explicit_wrong','explicit_wrong_with_eos',
           'correct_without_eos','natural_eos','observed_thinking_repetition','limit_hit','parse_error')
    cnt={k:sum(x[k] is True for x in good) for k in flags}
    return dict(n=len(rows),scored=len(good),failed=len(rows)-len(good),counts=cnt,
                rates_all={k:v/len(rows) for k,v in cnt.items()},
                outcome_buckets=dict(Counter(x['outcome_bucket'] for x in rows)),
                stop_reasons=dict(Counter(x['stop_reason'] for x in good)),
                periodic_repeat_witnesses=sum(x['thinking_periodic_repeat_witness'] is not None for x in good),
                distributions={k:stats(x[k] for x in good) for k in ('generated_tokens','thinking_tokens','final_tokens',
                   'seconds','end_to_end_seconds','tokens_per_second','sampled_peak_rss_bytes','process_lifetime_peak_rss_bytes',
                   'thinking_repeated_8gram_ratio')})


def annotations(path, caps):
    if path is None:
        return {}
    data=read(path)
    require(isinstance(data,dict) and isinstance(data.get('records'),list),'Expected manual-review records list')
    entries={}
    for row in data['records']:
        cap,i,arm=row['cap'],row['index'],row['arm']
        require(type(cap) is int and str(cap) in caps and type(i) is int and i>=0 and arm in ARMS
                and (cap,i,arm) not in entries,'Invalid or duplicate manual review identity')
        require(isinstance(row.get('assessment'),str) and row['assessment'].strip()
                and isinstance(row.get('evidence'),list) and row['evidence'],'Manual review needs assessment and evidence')
        entries[cap,i,arm]=row
    return entries


def check_annotation(note, row, label):
    require(row['result'] is not None,f'{label}: manual review lacks archived text')
    for item in note['evidence']:
        section,line,excerpt=item.get('section','final'),item['line_1based'],item['excerpt']
        require(section in ('thinking','final') and type(line) is int and isinstance(excerpt,str) and excerpt.strip(),
                f'{label}: invalid manual evidence')
        lines=row['result'][section+'_text'].splitlines()
        require(0<line<=len(lines) and excerpt==lines[line-1].strip(),f'{label}: manual evidence does not match original line')
    return note


def stage_report(root, cap, frozen_samples, run_id, notes):
    directory=root/cap; cfg_cap=int(cap); rt=read(directory/'runtime.json')
    n=len(frozen_samples)
    require(n and rt['status']=='complete' and rt['run_id']==run_id and rt['cap']==cfg_cap and rt['paired_questions']==n,
            f'{cap}: stage not complete or inconsistent runtime identity')
    records=directory/'records'
    expected={f'{i:03d}-{a}.json' for i in range(n) for a in (*ARMS,'pair')}
    files={p.name for p in records.glob('*.json')}
    require(files==expected,f'{cap}: missing/unexpected artifacts (missing {sorted(expected-files)[:4]}, extra {sorted(files-expected)[:4]})')
    pairs=[]
    for i,sample in enumerate(frozen_samples):
        pair_file=records/f'{i:03d}-pair.json'; receipt=read(pair_file)
        sid=sample['sample_id']
        require(receipt['index']==i and receipt['sample_id']==sid and receipt['cap']==cfg_cap and receipt['run_id']==run_id
                and set(receipt['arms'])==set(ARMS),f'{cap}/{i}: invalid receipt identity')
        pair=dict(index=i,sample_id=sid,gold=sample['gt'],arm_digests=receipt['arms'],receipt=str(pair_file.relative_to(root)))
        prompt=None
        for arm in ARMS:
            path=records/f'{i:03d}-{arm}.json'; row=read(path); label=f'{cap}/{i}/{arm}'
            require(row['index']==i and row['arm']==arm and row['cap']==cfg_cap and row['run_id']==run_id and row['sample']==sample
                    and receipt['arms'][arm]==digest(row) and row['arm_sha256']==digest({k:v for k,v in row.items() if k!='arm_sha256'}),
                    f'{label}: sample, cap or hash mismatch')
            ph=row['prompt_ids_sha256']
            require((ph is None and row['error'] is not None) or (isinstance(ph,str) and bool(ph)),f'{label}: invalid prompt identity')
            if ph is not None:
                require(prompt is None or prompt==ph,f'{label}: unpaired prompt token IDs')
                prompt=ph
            pair[arm]={**metrics(row,label,cfg_cap),'record':str(path.relative_to(root))}
            if (cfg_cap,i,arm) in notes:
                pair[arm]['human_review']=check_annotation(notes[cfg_cap,i,arm],row,label)
        pairs.append(pair)
    return dict(cap=cfg_cap,n=n,runtime=rt,arms={a:arm_summary([p[a] for p in pairs]) for a in ARMS},
                paired_all=paired_statistics(pairs),paired_all_three_scored=paired_statistics(pairs,all_three_scored=True),pairs=pairs)


def collect(root, which='both', annotations_path=None):
    require(which in (*CAPS,'both'),'Unknown cap')
    cfg_file=root/'configuration.json'; cfg=read(cfg_file)
    frozen_name=cfg.get('frozen_file','frozen.json')
    require(frozen_name in ('frozen_audited.json','frozen.json'),'Unexpected frozen file name')
    frozen_file=root/frozen_name
    frozen_blob=frozen_file.read_bytes(); frozen=json.loads(frozen_blob)
    require(hashlib.sha256(frozen_blob).hexdigest()==cfg['frozen_sha256'],'Frozen file digest mismatch')
    run_id=digest(cfg); smoke=read(root/'smoke.json')
    for cap, key in CAPS.items():
        samples=frozen[key]
        require(isinstance(samples,list) and bool(samples) and len(samples)==cfg['budgets'][cap]['questions']
                and len(samples)==len({str(s['sample_id']) for s in samples}),f'{cap}: frozen count or uniqueness mismatch')
    source={s['sample_id']:s for s in frozen['samples']}
    require(all(source.get(s['sample_id'])==s for s in frozen['samples_4096']), '4096 samples are not the exact frozen diagnostic subset')
    require(smoke['passed'] is True and smoke['run_id']==run_id
            and smoke['sample_id']==frozen['samples'][0]['sample_id'],'Smoke run/sample identity mismatch')
    selected=tuple(CAPS) if which=='both' else (which,)
    notes=annotations(annotations_path,selected)
    require(all(i<len(frozen[CAPS[str(cap)]]) for cap,i,_ in notes),'Manual review outside frozen sample range')
    stages={cap:stage_report(root,cap,frozen[CAPS[cap]],run_id,notes) for cap in selected}
    return dict(schema_version=1,source=str(root),run_id=run_id,configuration=cfg,smoke=smoke,
                configuration_sha256=hashlib.sha256(cfg_file.read_bytes()).hexdigest(),frozen_file=frozen_name,frozen_sha256=cfg['frozen_sha256'],
                human_review=dict(source=str(annotations_path) if annotations_path else None,n=len(notes)),
                primary_metric='V2: unique explicit correct numeric Final + natural EOS; thinking/internal fallback never counts',
                gates_note='Report only. Caps remain separate; 4096 may use a different subset and is not pooled with 1024.',
                interval=dict(seed=SEED,resamples=DRAWS,method='whole paired-question percentile bootstrap (linear 2.5/97.5 percentiles)',
                              scope='pointwise, unadjusted; degenerate empirical intervals can occur with no discordance'),
                denominator_note='All frozen committed triplets per cap; failed arms are non-events for paired rates, not explicit wrong answers. Also report all-three-scored sensitivity.',
                repetition_note='Archived exact token heuristic on thinking only, not a claim of semantic looping.',
                timing_note='Seconds is archived generation call; end_to_end_seconds is runner-observed wall time. RSS is per process, not necessarily device/system total.',stages=stages)


def markdown(report):
    title={'primary':'严格成功（显式正确且自然 EOS）','valid_close':'有效关闭','explicit_wrong_with_eos':'显式错答且自然 EOS'}
    lines=['# 权重编辑复现 V1：配对评测','',
           '主指标只认 V2 评分中的唯一显式正确末答及自然 EOS；thinking 或宽松数字提取不计。有效关闭、观察到关闭及明确错答分开记录。',
           f'配对差区间使用种子 {SEED}、{DRAWS:,} 次整题配对重抽的 95% 百分位区间。未作多重比较校正，零不一致时区间可能退化。','']
    def dist(s,scale=1):
        return f"{s['median']/scale:.3f}（n={s['n']}）" if s['n'] else '—'
    def pp(x):return '—' if x is None else f'{x:+.2f}'
    for cap,stage in report['stages'].items():
        lines += [f"## {cap} token：{stage['n']} 个配对", '', '| 指标 | base | astra | clc |','|---|---:|---:|---:|']
        a=stage['arms']
        for k,text in [('primary',title['primary']),('valid_close','有效关闭（主关闭率）'),('observed_close','观察到关闭'),
                       ('explicit_wrong_with_eos',title['explicit_wrong_with_eos']),('correct_without_eos','显式正确但无自然 EOS'),
                       ('observed_thinking_repetition','thinking 触发精确 token 重复启发式'),('limit_hit','触顶'),('parse_error','解析错误')]:
            lines.append(f'| {text} | '+' | '.join(f"{a[x]['counts'][k]}/{a[x]['n']} ({100*a[x]['rates_all'][k]:.1f}%)" for x in ARMS)+' |')
        lines.append('| 执行失败 | '+' | '.join(str(a[x]['failed']) for x in ARMS)+' |')
        for k,text,s in [('generated_tokens','输出 token 中位数',1),('thinking_tokens','thinking token 中位数',1),('final_tokens','final token 中位数',1),
                         ('seconds','生成调用秒中位数',1),('end_to_end_seconds','端到端秒中位数（runner 实测）',1),
                         ('tokens_per_second','生成 token/s 中位数',1),('sampled_peak_rss_bytes','采样峰值 RSS（MiB）中位数',2**20),
                         ('process_lifetime_peak_rss_bytes','进程生命周期峰值 RSS（MiB）中位数',2**20)]:
            lines.append(f'| {text} | '+' | '.join(dist(a[x]['distributions'][k],s) for x in ARMS)+' |')
        for heading,key in [('全部配对','paired_all'),('三臂均有评分（敏感性分析）','paired_all_three_scored')]:
            lines += ['',f'### {heading}','','| 指标 | 对比 | n | 仅前者 | 仅后者 | 差值（百分点） | 95% 区间 |','|---|---|---:|---:|---:|---:|---:|']
            for k,table in stage[key].items():
                for c in table.values():
                    interval='—' if c['ci95_percentage_points'] is None else ' 至 '.join(map(pp,c['ci95_percentage_points']))
                    lines.append(f"| {title[k]} | {c['treatment']}−{c['baseline']} | {c['n']} | {c['treatment_only']} | {c['baseline_only']} | {pp(c['delta_percentage_points'])} | {interval} |")
        lines.append('')
    lines += [f"人工复核：{report['human_review']['n']} 条，不覆盖机器评分。",
              '两个预算分别报告，不合并。重复率是已有的精确 token 启发式，不等于语义盘旋；执行失败不计作显式错答。',
              '逐题记录摘要、配对证据和完整分布见 [paired_results.json](<paired_results.json>)。','']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--cap',choices=(*CAPS,'both'),default='both')
    parser.add_argument('--stdout',choices=('json','markdown'),help='read-only; does not publish files')
    parser.add_argument('--annotations',type=Path,help='manual JSON records: cap, index, arm, assessment, evidence [{line_1based, excerpt, section (optional)}]')
    args=parser.parse_args()
    root=args.root.resolve()
    try:
        report=collect(root,args.cap,args.annotations)
        js=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'; md=markdown(report)
        if args.stdout:
            print(js if args.stdout=='json' else md,end='')
        else:
            dest=root if args.cap=='both' else root/args.cap
            shared.publish_many(dest,[('paired_results.json',js),('SUMMARY.md',md)])
            print(f'Published weight-editing report in {dest}')
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.exit(1,f'{parser.prog}: {exc}\n')


if __name__=='__main__':
    main()
