#!/usr/bin/env python3
"""Audit completed V5 artifacts, report safety and publish the stage16 gate. Stdlib only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import report_thinking_v3 as v3
else:
    import report_thinking_v3 as v3

ROOT = Path(__file__).resolve().parents[1] / 'outputs/thinking_final_submission_v5'
ARMS = ('P', 'B', 'C')
BRANCHES = ('B','C')
CAP, CUT, CLOSE, EOS, OPEN = v3.CAP, v3.PREFIX, v3.CLOSE, v3.EOS, v3.OPEN
RULE = 'C−B primary >= 1; C−B explicit wrong + natural EOS <= 1; zero execution errors'
read, digest, require, stats = v3.read, v3.digest, v3.require, v3.stats


def good_ids(ids):
    return isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids)


def err(row):
    error = row['error']
    require(error is None or isinstance(error, dict) and isinstance(error.get('kind'), str) and error['kind'], 'Malformed execution error')
    return error


def timings(row, label):
    mem = row.get('memory') or {}
    return dict(seconds=v3.optional_number(row['seconds'], label),
                sampled_peak_rss_bytes=v3.optional_number(mem.get('sampled_peak_rss_bytes'), label),
                process_lifetime_peak_rss_bytes=v3.optional_number(mem.get('process_lifetime_peak_rss_bytes'), label))


def common(row, label):
    out = dict(error=err(row), **timings(row,label))
    require(out['seconds'] is not None, f'{label}: missing measured seconds')
    if out['error'] is not None:
        return out
    ids = row['ids']
    require(good_ids(ids) and 0 < len(ids) <= CUT and OPEN not in ids and not {CLOSE,EOS}.intersection(ids[:-1]),
            f'{label}: invalid common token trajectory')
    stop = 'eos' if ids[-1] == EOS else 'natural_close' if ids[-1] == CLOSE else 'thinking_cap'
    require(row['stopped'] == stop and row['forced_close'] is (stop == 'thinking_cap')
            and (stop != 'thinking_cap' or len(ids) == CUT), f'{label}: inconsistent common stopping condition')
    return {**out, 'stopped':stop, 'forced_close_required':row['forced_close'], 'tokens':len(ids)}


def branch(row, p, format_ids, arm, label):
    error = err(row)
    r, m = row['result'], row['metrics']
    out = dict(error=error, failed=error is not None, **timings(row,label),
               full_pipeline_seconds=v3.optional_number(row.get('full_pipeline_seconds'),label))
    require(out['seconds'] is not None, f'{label}: missing measured seconds')
    if error is not None:
        require(r is None and m is None and (p['error'] is None or error['kind']=='blocked_by_common'), f'{label}: scored failure or used failed P')
        return {**out,'primary':False,'explicit_wrong_with_eos':False,'outcome_bucket':'execution_failure'}
    require(p['error'] is None and isinstance(r,dict) and isinstance(m,dict), f'{label}: missing result or common trajectory')
    inherited = p['stopped'] == 'eos'
    forced = p['forced_close']
    injected = format_ids if arm == 'C' and not inherited else []
    prefix = p['ids'] + ([CLOSE] if forced else []) + injected
    require(row['branch_prefix'] == prefix and row['injected_format_ids'] == injected,
            f'{label}: wrong branch prefix, boundary, or injected formatting')
    ids = r['raw_generated_ids']
    require(good_ids(ids) and len(prefix) <= len(ids) <= CAP and ids[:len(prefix)] == prefix and EOS not in ids[:-1], f'{label}: raw branch mismatch')
    require(type(row['actual_new_decodes']) is int and row['actual_new_decodes'] == len(ids)-len(prefix)
            and ((row['actual_new_decodes']==0 and row['seconds']==0 and row.get('memory') is None) if inherited else row['actual_new_decodes']>0),
            f'{label}: bad suffix/no-call accounting')
    require(out['full_pipeline_seconds'] is not None and math.isclose(out['full_pipeline_seconds'],p['seconds']+out['seconds'],rel_tol=1e-6,abs_tol=1e-4),
            f'{label}: pipeline timing mismatch')
    eos = ids[-1]==EOS
    require(r['eos_terminated'] is eos and (eos or len(ids)==CAP) and r['stop_reason']==('eos' if eos else 'max_new_tokens')
            and r['generated_tokens']==len(ids) and r['limit_hit'] is (len(ids)==CAP), f'{label}: invalid stop/budget evidence')
    closes = [i for i,t in enumerate(ids,1) if t==CLOSE]
    require(m['close_positions']==closes and r['observed_close_boundary'] is bool(closes), f'{label}: bad close evidence')
    pred = m['explicit_prediction']
    require(pred is None or isinstance(pred,str) and pred and r['thinking_ended'] and r['final_answer_produced'] and not r['parse_error'],
            f'{label}: explicit prediction outside valid final')
    correct = pred is not None and pred==row['sample']['gt']
    wrong = pred is not None and not correct
    natural_close = closes[0] if closes and not forced else None
    expected = dict(primary=correct and eos, explicit_correct=correct, explicit_wrong_with_eos=wrong and eos,
                    natural_eos=eos,correct_without_eos=correct and not eos,
                    forced_close=forced,injected_format=bool(injected),early_wrong=natural_close is not None and natural_close<=CUT and not correct)
    require(all(m[k] is v for k,v in expected.items()) and m['autonomous_close_position']==natural_close
            and type(m['autonomous_format']) is bool and (not inherited or not m['autonomous_format']), f'{label}: inconsistent V2 metrics')
    if inherited:
        require(not r['thinking_ended'] and not r['final_answer_produced'] and not m['primary'], f'{label}: scored common EOS without close')
    scored = dict(**out, **expected, explicit_prediction=pred, explicit_wrong=wrong,
                  autonomous_format=m['autonomous_format'], common_eos_no_branch=inherited,
                  generated_tokens=len(ids), thinking_tokens=r['thinking_tokens'], final_tokens=r['final_tokens'],
                  final_tokens_excluding_injection=max(0,r['final_tokens']-len(injected)) if not r['parse_error'] else None,
                  injected_format_tokens=len(injected),actual_new_decodes=row['actual_new_decodes'],close_positions=closes,
                  stop_reason=r['stop_reason'],limit_hit=r['limit_hit'],valid_close=r['thinking_ended'],
                  parse_error=r['parse_error'],final_answer_produced=r['final_answer_produced'])
    return {**scored,'outcome_bucket':v3.outcome_bucket(scored)}


def compare(pairs, metric):
    c = Counter((p['B'][metric],p['C'][metric]) for p in pairs)
    b,c_only = c[True,False],c[False,True]
    return dict(n=len(pairs),B=b+c[True,True],C=c_only+c[True,True],both=c[True,True],B_only=b,C_only=c_only,
                neither=c[False,False],C_minus_B=c_only-b)


def gate_for(pairs, run_id):
    require(len(pairs)==16,'Only 16 complete triplets can determine the stage16 gate')
    gain = compare(pairs,'primary')['C_minus_B']
    wrong_gain = compare(pairs,'explicit_wrong_with_eos')['C_minus_B']
    errors = sum(p[a]['error'] is not None for p in pairs for a in ARMS)
    return dict(stage_n=16,run_id=run_id,advance=gain>=1 and wrong_gain<=1 and errors==0,
                primary_gain=gain,wrong_eos_gain=wrong_gain,execution_errors=errors,rule=RULE)


def safety(pairs):
    events = {k:[] for k in ('B_wrong_EOS_to_C_primary','B_primary_to_C_wrong_EOS','new_C_wrong_EOS','new_C_wrong_EOS_with_shorter_branch_call_than_B','both_wrong_EOS')}
    for pair in pairs:
        b,c = pair['B'],pair['C']; bw,cw=(x['explicit_wrong_with_eos'] for x in (b,c))
        event = {k:pair[k] for k in ('index','sample_id','gold')}
        event.update(B_prediction=b.get('explicit_prediction'),C_prediction=c.get('explicit_prediction'),
                     B_branch_seconds=b['seconds'],C_branch_seconds=c['seconds'],
                     B_new_decodes=b.get('actual_new_decodes'),C_new_decodes=c.get('actual_new_decodes'))
        if bw and c['primary']:
            events['B_wrong_EOS_to_C_primary'].append(event)
        if cw and b['primary']:
            events['B_primary_to_C_wrong_EOS'].append(event)
        if cw and not bw:
            events['new_C_wrong_EOS'].append(event)
            if not b['failed'] and not b['common_eos_no_branch'] and c['seconds'] < b['seconds']:
                events['new_C_wrong_EOS_with_shorter_branch_call_than_B'].append(event)
        if bw and cw:
            events['both_wrong_EOS'].append(event)
    return dict(counts={k:len(v) for k,v in events.items()},cases=events,
                short_definition='Measured C continuation call shorter than measured B continuation on same sample; neither a new call on inherited EOS nor failure timing qualifies. Not a fixed latency threshold.')


def arm_stats(rows):
    good = [r for r in rows if not r['failed']]
    calls = [r for r in good if not r['common_eos_no_branch']]
    fields = ('primary','explicit_correct','explicit_wrong','explicit_wrong_with_eos','correct_without_eos','injected_format',
              'autonomous_format','valid_close','forced_close','common_eos_no_branch','natural_eos','limit_hit','parse_error')
    return dict(n=len(rows),failed=len(rows)-len(good),**{k:sum(r[k] for r in good) for k in fields},
                no_explicit_answer=sum(r['explicit_prediction'] is None for r in good),
                no_eos=sum(not r['natural_eos'] for r in good),
                outcome_buckets=dict(Counter(r['outcome_bucket'] for r in rows)),
                branch_call_seconds=stats(r['seconds'] for r in calls),
                measured_pipeline_P_plus_arm_seconds=stats(r['full_pipeline_seconds'] for r in good),
                sampled_peak_rss_bytes=stats(r['sampled_peak_rss_bytes'] for r in calls),
                tokens={k:stats(r[k] for r in good) for k in ('generated_tokens','thinking_tokens','final_tokens','actual_new_decodes','injected_format_tokens','final_tokens_excluding_injection')})


def verify_runtime(root, rt, n):
    require(rt['paired_questions']==n,'Missing complete stage runtime')
    names = rt['sessions']
    require(isinstance(names,list) and names and len(set(names))==len(names) and all(Path(x).name==x and x.endswith('.json') for x in names),'Bad session names')
    sessions=[read(root/'sessions'/x) for x in names]
    require(all(v3.number(s['wall_seconds']) for s in sessions) and v3.number(rt['cumulative_session_wall_seconds']) and
            math.isclose(sum(s['wall_seconds'] for s in sessions),rt['cumulative_session_wall_seconds'],abs_tol=1e-6,rel_tol=1e-9),'Bad session wall accounting')


def collect(root, stage):
    require(stage in (16,64),'Invalid stage')
    cfg_path=root/'configuration.json'
    cfg,rt,smoke=read(cfg_path),read(root/'runtime.json'),read(root/'smoke.json')
    fmt=cfg['format_ids']; ss=cfg['sample_ids']; run_id=digest(cfg)
    require(cfg['stage']==stage and cfg['cap']==CAP and cfg['thinking_cap']==CUT and cfg['close_id']==CLOSE
            and cfg['eos_id']==EOS and cfg['format_text']=='#### ' and good_ids(fmt) and fmt
            and not {CLOSE,OPEN,EOS}.intersection(fmt) and len(fmt)<CAP-CUT-1 and len(ss)==len({str(s) for s in ss})==stage,
            'Unexpected frozen V5 configuration')
    require(smoke['passed'] is True and smoke['run_id']==run_id and smoke['sample_ids']==ss[:2],'Bad startup smoke identity')
    verify_runtime(root,rt,stage)
    rd=root/'records'
    require({p.name for p in rd.glob('*.json')}=={f'{i:03d}-{a}.json' for i in range(stage) for a in (*ARMS,'pair')}, 'Incomplete/unexpected stage records')
    pairs=[]
    for i,sid in enumerate(ss):
        c=read(rd/f'{i:03d}-pair.json')
        require(c['index']==i and c['sample_id']==sid and set(c['arms'])==set(ARMS), f'{i}: bad pair marker')
        raw,pair={},dict(index=i,sample_id=sid,arm_digests=c['arms'])
        for arm in ARMS:
            label=f'{i:03d}-{arm}'; row=read(rd/f'{label}.json')
            require(row['index']==i and row['arm']==arm and row['sample']['sample_id']==sid and row['run_id']==run_id
                    and c['arms'][arm]==digest(row) and row['arm_sha256']==digest({k:v for k,v in row.items() if k!='arm_sha256'}), f'{label}: row identity or digest mismatch')
            raw[arm]=row
            if arm=='P':
                pair[arm]=common(row,label)
            else:
                require(all(row[k]==raw['P'][k] for k in ('sample','prompt_ids_sha256')),f'{label}: mixed prompt/sample')
                pair[arm]=branch(row,raw['P'],fmt,arm,label)
            pair[arm]['record']=f'records/{label}.json'
        require(i>=2 or all(pair[a]['error'] is None for a in ARMS), f'{i}: failed smoke sample')
        pair['gold']=raw['P']['sample']['gt']; pairs.append(pair)
    p_good=[p['P'] for p in pairs if p['P']['error'] is None]
    return dict(schema_version=1,stage_n=stage,run_id=run_id,source=str(root),configuration=cfg,
                configuration_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),runtime=rt,smoke=smoke,
                primary_rule='V2 unique explicit correct numeric #### Final plus natural EOS (injected marker allowed & tracked)',
                gate=gate_for(pairs,run_id) if stage==16 else None,
                paired_primary=compare(pairs,'primary'),paired_wrong_with_eos=compare(pairs,'explicit_wrong_with_eos'),
                execution_errors={a:sum(p[a]['error'] is not None for p in pairs) for a in ARMS},
                P=dict(stops=dict(Counter(p['stopped'] for p in p_good)),seconds=stats(p['seconds'] for p in p_good),
                       tokens=stats(p['tokens'] for p in p_good),sampled_peak_rss_bytes=stats(p['sampled_peak_rss_bytes'] for p in p_good)),
                arms={a:arm_stats([p[a] for p in pairs]) for a in BRANCHES},safety=safety(pairs),pairs=pairs,
                timing_note='P was generated once and shared; branch calls include replay prefill. P + branch is measured-call sum, not an uninterrupted cached online wall-time. Inherited P EOS is not a branch call.')


def markdown(r):
    p,w=r['paired_primary'],r['paired_wrong_with_eos']; a=r['arms']; g=r['gate']
    lines=[f"# V5 显式答案提交：Stage {r['stage_n']}", '', '严格成功：V2 评分的唯一显式正确数值末答，加自然 EOS。C 的注入标记允许计入，并与自行生成的标记分开记录。执行失败计为未成功，不视为明确错答。','',
           '| 指标 | B | C | 仅 B | 仅 C | C−B |','|---|---:|---:|---:|---:|---:|']
    for label,x in [('严格成功',p),('显式错答且自然 EOS',w)]:
        lines.append(f"| {label} | {x['B']} | {x['C']} | {x['B_only']} | {x['C_only']} | {x['C_minus_B']:+d} |")
    if g is not None:
        dec='通过' if g['advance'] else '不通过'
        lines += ['',f"**首 16 门槛：{dec}。** 需严格成功净增 ≥1，显式错答且 EOS 净增 ≤1，且执行错误为 0。实测执行错误 {g['execution_errors']}。"]
    lines += ['', '## 格式与停止', '', '| 指标 | B | C |','|---|---:|---:|']
    for key,label in [('natural_eos','自然 EOS'),('common_eos_no_branch','继承 P 的 EOS（没有续写）'),('forced_close','注入 close'),
                      ('injected_format','注入格式'),('autonomous_format','分支自行生成格式标记'),('no_explicit_answer','无唯一显式数值'),('no_eos','无自然 EOS'),('limit_hit','触顶'),('failed','执行错误')]:
        lines.append(f"| {label} | {a['B'][key]} | {a['C'][key]} |")
    lines += ['', '| Token 中位数 | B | C |','|---|---:|---:|']
    for key,label in [('final_tokens','有效 Final（含注入）'),('final_tokens_excluding_injection','有效 Final（扣除注入）'),('generated_tokens','完整输出（含注入）')]:
        med = [a[arm]['tokens'][key]['median'] for arm in BRANCHES]
        lines.append(f"| {label} | {med[0] if med[0] is not None else '—'} | {med[1] if med[1] is not None else '—'} |")
    s=r['safety']['counts']
    lines += ['', '## 安全性与纠错', '',
              f"- B 显式错答+EOS、C 严格答对：{s['B_wrong_EOS_to_C_primary']}；B 严格答对、C 显式错答+EOS：{s['B_primary_to_C_wrong_EOS']}。",
              f"- C 新增显式错答+EOS：{s['new_C_wrong_EOS']}，其中 C 实测续写比同题 B 实测续写更快的有 {s['new_C_wrong_EOS_with_shorter_branch_call_than_B']}。更快结束不等于更准确。",'',
              '## 计时', '', '| 实测中位数（秒） | B | C |','|---|---:|---:|']
    def fmt(x):return f"{x['median']:.3f} (n={x['n']})" if x['n'] else '—'
    for k,label in [('branch_call_seconds','仅分支调用（含 replay 预填充，不含无调用记录）'),('measured_pipeline_P_plus_arm_seconds','P 调用 + 分支调用')]:
        lines.append(f"| {label} | {fmt(a['B'][k])} | {fmt(a['C'][k])} |")
    lines += ['',f"P 只生成一次供 B/C 共享；累计会话墙钟为 {r['runtime']['cumulative_session_wall_seconds']:.3f} 秒。上述调用之和不等于连续使用缓存的在线端到端耗时。",'',
              '逐题、预算与 RSS 证据见 [paired_results.json](<paired_results.json>)。','']
    return '\n'.join(lines)


def to_json(obj):
    return json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--stage',type=int,choices=(16,64),default=16)
    parser.add_argument('--stdout',choices=('json','markdown'),help='read-only report; never emits a gate artifact')
    args=parser.parse_args()
    root=args.root.resolve()/f'stage{args.stage}'
    try:
        report=collect(root,args.stage); js,md=to_json(report),markdown(report)
        if args.stdout:
            print(js if args.stdout=='json' else md,end='')
        else:
            outs=[('paired_results.json',js),('SUMMARY.md',md)]
            if args.stage==16:
                outs.append(('gate.json',to_json(report['gate'])))
            v3.publish_many(root,outs)
            print(f'Published V5 stage{args.stage} reports in {root}')
    except (OSError,ValueError,TypeError,KeyError) as e:
        parser.exit(1,f'{parser.prog}: {e}\n')


if __name__=='__main__':
    main()
