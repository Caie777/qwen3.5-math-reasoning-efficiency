#!/usr/bin/env python3
"""Offline V4 report; verify committed A/B/C artifacts before computing statistics.

Optional --annotations JSON: {"records":[{"index":0,"arm":"B","body":"correct",
"format":"absent","evidence":[{"line_1based":5,"excerpt":"exact stripped line"}],
"notes":"optional"}]}. Evidence refers to final_text unless a line explicitly sets
"section":"thinking". Human labels never alter the primary machine scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

if __package__:
    from . import report_thinking_v3 as v3
else:
    import report_thinking_v3 as v3

ROOT = Path(__file__).resolve().parents[1] / 'outputs/thinking_termination_intervention_v4'
ARMS = ('A', 'B', 'C')
CUTS = {'B': 768, 'C': 640}
CONTRASTS = (('B', 'A'), ('C', 'A'), ('C', 'B'))
N, CAP, OPEN, CLOSE, EOS = v3.N, v3.CAP, v3.OPEN, v3.CLOSE, v3.EOS
DRAWS, SEED = 10_000, 3407
require, read, digest, stats = v3.require, v3.read, v3.digest, v3.stats


def compact(row, i, arm):
    # A and B have the same exact row/score contract as V3. C differs only in
    # forced-close accounting, and V2 scorer's early-wrong convention remains 768.
    if arm != 'C':
        output = v3.compact(row, i, arm)
    else:
        require(row['arm'] == 'C' and row['index'] == i, f'{i}/C: invalid identity')
        # V3's failed row path is budget-independent; reuse it by assigning the
        # V3 arm for validation, then restore the source path.
        if row['error'] is not None:
            output = v3.compact({**row, 'arm': 'B'}, i, 'B')
            output['record'] = f'records/{i:03d}-C.json'
        else:
            r, m = row['result'], row['metrics']
            ids = r['raw_generated_ids']
            label = f'{i:03d}-C'
            require(isinstance(ids, list) and 0 < len(ids) <= CAP and all(type(x) is int and x >= 0 for x in ids),
                    f'{label}: invalid IDs/budget')
            require(r['generated_tokens'] == len(ids) and r['limit_hit'] is (len(ids) == CAP),
                    f'{label}: generated token count mismatch')
            closes = [j for j, token in enumerate(ids, 1) if token == CLOSE]
            forced, reused = m['forced_close'], row['reused_full_A']
            require(type(forced) is bool and type(reused) is bool and forced != reused, f'{label}: invalid replay state')
            require(m['close_positions'] == closes and r['observed_close_boundary'] is bool(closes)
                    and (not forced or closes and closes[0] == CUTS['C'] + 1 and len(ids) > CUTS['C'] + 1),
                    f'{label}: close metadata mismatch')
            require(row['prefix_reused_tokens'] == (CUTS['C'] if forced else 0) and
                    row['actual_new_decodes'] == (0 if reused else len(ids) - CUTS['C'] - 1),
                    f'{label}: prefix/new-token accounting mismatch')
            require(EOS not in ids[:-1] and r['eos_terminated'] is (ids[-1] == EOS), f'{label}: bad EOS')
            seconds = v3.optional_number(row['seconds'], label)
            require(seconds is not None and (not reused or seconds == 0 and row['memory'] is None), f'{label}: bad timing')
            eos = ids[-1] == EOS and r['stop_reason'] == 'eos'
            pred = m['explicit_prediction']
            correct = pred is not None and pred == row['sample']['gt']
            require(pred is None or r['thinking_ended'] and r['final_answer_produced'] and not r['parse_error'],
                    f'{label}: prediction outside valid final span')
            own = closes[0] if closes and not forced else None
            expected = dict(explicit_correct=correct, primary=correct and eos, natural_eos=eos,
                            correct_without_eos=correct and not eos,
                            early_wrong=own is not None and own <= CUTS['B'] and not correct)
            require(all(m[k] is value for k, value in expected.items()) and m['autonomous_close_position'] == own,
                    f'{label}: inconsistent metrics')
            proxies = {k: row.get(k) for k in v3.PROXIES}
            require(all(v is None or type(v) is int and 1 <= v <= r['thinking_tokens'] for v in proxies.values()) and
                    row.get('prefix_768_seconds') is None, f'{label}: inconsistent proxy/timing')
            memory = row.get('memory') or {}
            output = dict(record=f'records/{label}.json', error=None, failed=False, **expected, **proxies,
                          explicit_prediction=pred, explicit_wrong=pred is not None and not correct,
                          explicit_wrong_with_eos=pred is not None and not correct and eos,
                          observed_close=bool(closes), valid_close=r['thinking_ended'], forced_close=forced,
                          reused_full_A=reused, new_model_close_position=None,
                          first_close_position=closes[0] if closes else None, limit_hit=r['limit_hit'],
                          stop_reason=r['stop_reason'], parse_error=r['parse_error'], final_answer_produced=r['final_answer_produced'],
                          generated_tokens=len(ids), thinking_tokens=r['thinking_tokens'], final_tokens=r['final_tokens'],
                          actual_new_decodes=row['actual_new_decodes'], seconds=seconds, prefix_768_seconds=None,
                          paired_workflow_seconds=v3.optional_number(row.get('paired_workflow_seconds'), label),
                          reconstructed_online_seconds=None,
                          **{k: v3.optional_number(memory.get(k), label) for k in ('sampled_peak_rss_bytes', 'process_lifetime_peak_rss_bytes')})
    output['outcome_bucket'] = v3.outcome_bucket(output)
    output['kv_check'] = row.get('kv_check')
    return output


def verify_replay(a, row, left, right, index, arm):
    cut = CUTS[arm]
    require(all(a[k] == row[k] for k in ('index', 'sample', 'prompt_ids_sha256', 'run_id')),
            f'{index}/{arm}: mixed prompt or sample')
    if right['failed']:
        return
    require(not left['failed'], f'{index}/{arm}: intervention used failed A')
    ids = a['result']['raw_generated_ids']
    target = row['result']['raw_generated_ids']
    prefix = ids[:cut]
    require(OPEN not in prefix, f'{index}/{arm}: reopened baseline')
    applicable = len(prefix) == cut and not {CLOSE, EOS}.intersection(prefix)
    require(right['forced_close'] is applicable and right['reused_full_A'] is not applicable,
            f'{index}/{arm}: wrong replay branch')
    if applicable:
        require(len(target) > cut+1 and target[:cut+1] == prefix + [CLOSE],
                f'{index}/{arm}: did not replay original prefix/cut')
    else:
        require(target == ids and row['metrics'] == a['metrics'], f'{index}/{arm}: full reuse differs from A')
    if right['paired_workflow_seconds'] is not None:
        require(math.isclose(right['paired_workflow_seconds'], left['seconds']+right['seconds'],
                             rel_tol=1e-6, abs_tol=1e-4), f'{index}/{arm}: paired time mismatch')
    if index < 2:
        receipt = right['kv_check']
        require(isinstance(receipt, dict), f'{index}/{arm}: missing smoke KV receipt')
        if applicable:
            require(receipt['mode'] == 'split_at_close_vs_full_prefill' and receipt['pre_close_matches_A_next'] is True
                    and receipt['cut'] == cut and receipt['cache_length'] == row['prompt_tokens']+cut+1
                    and receipt['first_final_id'] == target[cut+1]
                    and v3.number(receipt['max_abs_logit_delta']) and receipt['max_abs_logit_delta'] <= .02,
                    f'{index}/{arm}: invalid smoke KV receipt')
        else:
            require(receipt['mode'] == 'inherited_no_new_call', f'{index}/{arm}: invalid no-call receipt')


def contrasts(pairs, *, complete_only=False, draws=DRAWS):
    """Same row resamples for all contrasts in this analysis; resample rows, not arms."""
    rows = [p for p in pairs if not complete_only or not any(p[a]['failed'] for a in ARMS)]
    n = len(rows)
    require(draws > 0, 'Need positive bootstrap sample count')
    vec = [tuple(int(p[t]['primary']) - int(p[b]['primary']) for t, b in CONTRASTS) for p in rows]
    boot = [[] for _ in CONTRASTS]
    if n:
        rng = random.Random(SEED)
        for _ in range(draws):
            s = [0, 0, 0]
            for j in rng.choices(range(n), k=n):
                x, y, z = vec[j]
                s[0] += x; s[1] += y; s[2] += z
            for k, v in enumerate(s):
                boot[k].append(v)

    def percentile(sorted_values, p):
        at = (len(sorted_values)-1)*p
        low, high = math.floor(at), math.ceil(at)
        return (sorted_values[low]+(sorted_values[high]-sorted_values[low])*(at-low))*100/n

    out = {}
    for j, (t, b) in enumerate(CONTRASTS):
        c = Counter((p[t]['primary'], p[b]['primary']) for p in rows)
        scores = sorted(boot[j])
        out[f'{t}_minus_{b}'] = dict(n=n, comparison=f'{t}−{b}', treatment=t, baseline=b,
            treatment_success=c[True,True]+c[True,False], baseline_success=c[True,True]+c[False,True],
            both_success=c[True,True], treatment_only=c[True,False], baseline_only=c[False,True], neither=c[False,False],
            delta_percentage_points=(c[True,False]-c[False,True])*100/n if n else None,
            ci95_percentage_points=[percentile(scores,.025),percentile(scores,.975)] if scores else None)
    return out


def load_annotations(path):
    if path is None:
        return {}
    results = {}
    source = read(path)
    require(isinstance(source, dict) and isinstance(source.get('records'), list), 'Expected an annotations records list')
    for a in source['records']:
        i, arm = a['index'], a['arm']
        require(type(i) is int and 0 <= i < N and arm in ARMS and (i, arm) not in results, 'Invalid/duplicate annotation identity')
        require(a.get('body') in ('correct', 'wrong', 'no_conclusion', 'conflicting', None)
                and a.get('format') in ('absent', 'placeholder_only', 'malformed', 'multiple', 'compliant', None)
                and (a.get('body') is not None or a.get('format') is not None)
                and isinstance(a.get('notes',''), str) and isinstance(a.get('evidence'), list) and a['evidence'],
                f'{i}/{arm}: malformed human review')
        results[i, arm] = a
    return results


def verify_annotations(a, raw):
    label = f'{a["index"]}/{a["arm"]}'
    require(raw['result'] is not None, f'{label}: no text for annotations')
    for e in a['evidence']:
        section, i, quote = e.get('section', 'final'), e['line_1based'], e['excerpt']
        require(section in ('final','thinking') and type(i) is int and isinstance(quote,str) and bool(quote.strip()),
                f'{label}: invalid annotation evidence')
        lines = raw['result'][section+'_text'].splitlines()
        require(0 < i <= len(lines) and quote == lines[i-1].strip(), f'{label}: annotation excerpt does not match')
    return a


def arm_stats(pairs, arm):
    summary = v3.arm_stats(pairs, arm)
    summary['seconds'] = {
        'measured_call_scope': 'A full generation call' if arm == 'A' else f'{arm} continuation call including replay prefill (not online)',
        'measured_call_excluding_full_A_reuse': summary['seconds']['decode_call_excluding_full_reuse'],
        'A_to_768_including_prefill': summary['seconds']['A_decode_to_768_including_prefill'],
        'observed_workflow_full_A_plus_arm': stats(p[arm]['paired_workflow_seconds'] for p in pairs if not p[arm]['failed']) if arm in CUTS else None,
    }
    return summary


def runtime_check(root, rt):
    require(rt['paired_questions'] == N, 'Expected V4 completion marker with 128 pairs')
    names = rt['sessions']
    require(isinstance(names,list) and names and len(set(names)) == len(names) and all(Path(n).name == n and n.endswith('.json') for n in names), 'Bad session names')
    records = [read(root/'sessions'/s) for s in names]
    require(all(v3.number(record['wall_seconds']) for record in records) and v3.number(rt['cumulative_session_wall_seconds']) and
            math.isclose(sum(r['wall_seconds'] for r in records),rt['cumulative_session_wall_seconds'],abs_tol=1e-6,rel_tol=1e-9), 'Runtime/session wall mismatch')


def collect(root, annotations_path=None):
    cfg_path = root/'configuration.json'
    cfg, rt, smoke = read(cfg_path), read(root/'runtime.json'), read(root/'smoke.json')
    require(cfg['cuts'] == CUTS and cfg['cap'] == CAP and cfg['close_id'] == CLOSE and cfg['eos_id'] == EOS
            and isinstance(cfg['method'], dict) and set(ARMS) <= cfg['method'].keys()
            and len(cfg['sample_ids']) == len({str(s) for s in cfg['sample_ids']}) == N, 'Unexpected frozen V4 configuration')
    run_id = digest(cfg)
    runtime_check(root, rt)
    require(smoke['passed'] is True and smoke['run_id'] == run_id and smoke['sample_ids'] == cfg['sample_ids'][:2], 'Missing or mismatched smoke identity')
    anns = load_annotations(annotations_path)
    rd = root/'records'
    require({p.name for p in rd.glob('*.json')} == {f'{i:03d}-{k}.json' for i in range(N) for k in (*ARMS,'pair')},
            'Incomplete/unexpected V4 record artifacts')
    pairs = []
    for i, sid in enumerate(cfg['sample_ids']):
        p = read(rd/f'{i:03d}-pair.json')
        require(p['index'] == i and p['sample_id'] == sid and set(p['arms']) == set(ARMS), f'{i}: invalid pair marker')
        rows, pair = {}, dict(index=i,sample_id=sid,arm_digests=p['arms'])
        for arm in ARMS:
            row = read(rd/f'{i:03d}-{arm}.json')
            require(row['run_id'] == run_id and row['sample']['sample_id'] == sid and digest(row) == p['arms'][arm]
                    and row['arm_sha256'] == digest({k:v for k,v in row.items() if k != 'arm_sha256'}), f'{i}/{arm}: record id/digest mismatch')
            rows[arm], pair[arm] = row, compact(row,i,arm)
            if (i,arm) in anns:
                pair[arm]['human_review'] = verify_annotations(anns[i,arm],row)
        require(i >= 2 or not any(pair[a]['failed'] for a in ARMS), f'{i}: smoke contains failure')
        for arm in CUTS:
            verify_replay(rows['A'],rows[arm],pair['A'],pair[arm],i,arm)
        pair['gold'] = rows['A']['sample']['gt']
        pairs.append(pair)
    proxy = {}
    for cut in sorted(CUTS.values()):
        proxy[str(cut)] = {}
        a_rows = [p for p in pairs if not p['A']['failed']]
        for field in v3.PROXIES:
            present = [p for p in a_rows if p['A'][field] is not None and p['A'][field] <= cut]
            absent = [p for p in a_rows if p['A'][field] is None or p['A'][field] > cut]
            def tally(xs):
                return dict(n=len(xs),primary={arm:sum(p[arm]['primary'] for p in xs) for arm in ARMS})
            proxy[str(cut)][field] = dict(by_cut_inclusive=tally(present),not_observed_by_cut=tally(absent),A_unavailable=N-len(a_rows))
    return dict(schema_version=1, source=str(root), configuration=cfg, configuration_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
                runtime=rt, smoke=smoke, primary_metric='unique explicit correct numeric #### Final and natural EOS',
                primary_denominator='all 128 complete committed triplets; failed arm is non-success, not explicit wrong',
                bootstrap=dict(seed=SEED,resamples=DRAWS,unit='whole A/B/C sample row with replacement',percentiles=[2.5,97.5],
                               interpolation='linear on order index (R-1)*p',scope='pointwise, unadjusted; intervals do not bridge models, tasks or selected subgroups'),
                paired_all=contrasts(pairs),paired_all_three_scored=contrasts(pairs,complete_only=True),
                arms={arm:arm_stats(pairs,arm) for arm in ARMS}, A_prefix_proxy_strata=proxy,
                proxy_note='Retrospective textual proxies only, not validated calculations; did not guide decode.',
                human_review=dict(source=str(annotations_path) if annotations_path else None, n=len(anns),
                                  body_counts=dict(Counter(a['body'] for a in anns.values() if a.get('body') is not None)),
                                  format_counts=dict(Counter(a['format'] for a in anns.values() if a.get('format') is not None))),
                timing_note='A measures its full call; B/C measure replay-prefill plus suffix; full reuse has no call. Times exclude offline smoke receipts and are not online end-to-end speedups. Full A + replay is observed paired workflow, not a deployment latency.',pairs=pairs)


def markdown(report):
    lines = ['# V4 Thinking 终止干预：三臂配对汇总','','主指标：唯一显式且数值正确的 `####` 末答，加自然 EOS。A 为未干预，B/C 分别复用前 768/640 个 token，再注入 close；失败计为未成功，不视为明确错答。','']
    for label, data in [('全部 128 个提交配对', report['paired_all']),
                        ('三臂均有评分（敏感性分析）', report['paired_all_three_scored'])]:
        lines += [f'## {label}','','| 对比（后者为基准） | n | 仅前者成功 | 仅后者成功 | 成功率差（百分点） | 95% 配对区间 |','|---|---:|---:|---:|---:|---:|']
        for x in data.values():
            fmt = lambda v: '—' if v is None else f'{v:+.2f}'
            interval = '—' if x['ci95_percentage_points'] is None else ' 至 '.join(map(fmt,x['ci95_percentage_points']))
            lines.append(f"| {x['comparison']} | {x['n']} | {x['treatment_only']} | {x['baseline_only']} | {fmt(x['delta_percentage_points'])} | {interval} |")
        lines.append('')
    lines += [f'区间使用固定种子 {SEED}、{DRAWS:,} 次整题配对重抽，取 2.5% / 97.5% 百分位，各对比未作多重比较校正。','','## 各臂结果','','| 计数 | A | B | C |','|---|---:|---:|---:|']
    arms = report['arms']
    keys = {'primary':'严格成功','natural_eos':'自然 EOS','explicit_wrong':'显式错答（含未 EOS）','explicit_wrong_with_eos':'显式错答且 EOS',
            'correct_without_eos':'显式正确但无 EOS','autonomous_close_generated_by_arm':'本臂实际自主 close','forced_close':'注入 close',
            'reused_full_A':'完整复用 A','limit_hit':'触顶','failed':'执行失败'}
    for k,label in keys.items():
        lines.append(f'| {label} | ' + ' | '.join(str(arms[a][k]) for a in ARMS)+' |')
    for k,label in [('final_without_unique_numeric_answer','有 Final 但无唯一显式数值'),('closed_but_no_final','已关闭但无 Final'),('invalid_boundaries','边界非法')]:
        lines.append(f'| {label} | ' + ' | '.join(str(arms[a]['outcome_buckets'].get(k,0)) for a in ARMS)+' |')
    def fmt_dist(s, scale=1):
        return '—' if not s or s['n']==0 else f"{s['median']/scale:.3f} (n={s['n']})"
    lines += ['','## 长度、耗时与 RSS（中位数）','','| 指标 | A | B | C |','|---|---:|---:|---:|']
    for group,k,label,factor in [('tokens','generated_tokens','完整输出 token（含复用/注入）',1),('tokens','actual_new_decodes','本臂新解码 token',1),
             ('seconds','measured_call_excluding_full_A_reuse','实测调用秒（A 完整；B/C 仅含 replay 调用）',1),
             ('seconds','observed_workflow_full_A_plus_arm','配对工作流程秒（完整 A + B/C 调用）',1),
             ('rss_bytes','sampled_peak_rss_bytes','抽样峰值 RSS（MiB）',2**20)]:
        lines.append(f'| {label} | ' + ' | '.join(fmt_dist(arms[a][group][k],factor) for a in ARMS)+' |')
    lines += ['',f"累计会话墙钟：{report['runtime']['cumulative_session_wall_seconds']:.3f} 秒。B/C 的续写调用含复用前缀的预填充，不含在线生成该前缀；完整复用没有新调用。不能把表中差异当成在线端到端提速。",'',
              '## 证据及审计','','查看逐题配对、失败类别、KV smoke 回执、gold 数值及独立标记的首命中代理（按 640/768 分层）与已核验的人审摘录： [paired_results.json](<paired_results.json>)。代理不是已算对的证明。',
              f"本报告纳入人工证据：{report['human_review']['n']} 条。人工标签不会改写主指标。",'']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--annotations',type=Path)
    parser.add_argument('--stdout',choices=('json','markdown'),help='offline audit without writing files')
    args = parser.parse_args()
    try:
        report = collect(args.root.resolve(),args.annotations)
        js = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
        md = markdown(report)
        if args.stdout:
            print(js if args.stdout == 'json' else md,end='')
        else:
            v3.publish_many(args.root,[('paired_results.json',js),('SUMMARY.md',md)])
            print(f'Published both V4 reports in {args.root}')
    except (OSError,ValueError,KeyError,TypeError) as e:
        parser.exit(1,f'{parser.prog}: {e}\n')


if __name__ == '__main__':
    main()
