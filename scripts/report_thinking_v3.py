#!/usr/bin/env python3
"""Offline report for the 128 committed V3 A/B pairs; no model dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
import tempfile

ROOT = Path(__file__).resolve().parents[1] / 'outputs/thinking_termination_intervention_v3'
N, PREFIX, CAP = 128, 768, 1024
OPEN, CLOSE, EOS = 248068, 248069, 248046
ARMS = ('A', 'B')
PROXIES = ('thinking_gold_numeric_position', 'thinking_gold_marker_position')


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def optional_number(value, context):
    require(value is None or number(value), f'{context}: invalid measurement')
    return value


def stats(xs):
    values = [x for x in xs if x is not None]
    return dict(n=len(values), mean=fmean(values) if values else None, median=median(values) if values else None,
                min=min(values) if values else None, max=max(values) if values else None,
                sum=sum(values) if values else None)


def compact(row, index, arm):
    require(row['index'] == index and row['arm'] == arm, f'{index}/{arm}: incorrect row identity')
    label = f'{index:03d}-{arm}'
    error, r, m = row['error'], row['result'], row['metrics']
    failed = error is not None
    timing = {k: optional_number(row.get(k), f'{label}/{k}') for k in ('seconds', 'prefix_768_seconds',
                          'paired_workflow_seconds', 'reconstructed_online_seconds')}
    proxies = {k: row.get(k) for k in PROXIES}
    out = {'record': f'records/{label}.json', 'error': error, 'failed': failed, **timing, **proxies,
           'sampled_peak_rss_bytes': optional_number((row.get('memory') or {}).get('sampled_peak_rss_bytes'), label),
           'process_lifetime_peak_rss_bytes': optional_number((row.get('memory') or {}).get('process_lifetime_peak_rss_bytes'), label)}
    if failed:
        require(isinstance(error, dict) and r is None and m is None and all(v is None for v in proxies.values()),
                f'{label}: failure metadata conflicts with scored output')
        return {**out, 'primary': False}
    require(isinstance(r, dict) and isinstance(m, dict) and timing['seconds'] is not None, f'{label}: missing result or timings')
    ids = r['raw_generated_ids']
    require(isinstance(ids, list) and 0 < len(ids) <= CAP and all(type(x) is int and x >= 0 for x in ids), f'{label}: invalid IDs/budget')
    require(r['generated_tokens'] == len(ids) and r['limit_hit'] is (len(ids) == CAP), f'{label}: invalid token count')
    closes = [i for i, token in enumerate(ids, 1) if token == CLOSE]
    require(m['close_positions'] == closes and r['observed_close_boundary'] is bool(closes), f'{label}: close metadata mismatch')
    forced, reused = m['forced_close'], row['reused_full_A']
    require(type(forced) is bool and type(reused) is bool and (forced != reused if arm == 'B' else not (forced or reused)),
            f'{label}: invalid replay state')
    require(not forced or closes and closes[0] == PREFIX + 1, f'{label}: wrong forced boundary')
    require(not reused or timing['seconds'] == 0 and row.get('memory') is None, f'{label}: full A reuse was timed as a call')
    require(row['prefix_reused_tokens'] == (PREFIX if forced else 0) and
            row['actual_new_decodes'] == (0 if reused else len(ids) - (PREFIX + 1 if forced else 0)),
            f'{label}: invalid replay/new-token accounting')
    require(EOS not in ids[:-1] and r['eos_terminated'] is (ids[-1] == EOS), f'{label}: invalid EOS')
    eos = ids[-1] == EOS and r['stop_reason'] == 'eos'
    explicit = m['explicit_prediction']
    correct = explicit is not None and explicit == row['sample']['gt']
    require(not correct or r['thinking_ended'] and r['final_answer_produced'] and not r['parse_error'],
            f'{label}: correct answer without valid final span')
    own_close = closes[0] if closes and not forced else None
    expected = {'explicit_correct': correct, 'primary': correct and eos, 'natural_eos': eos,
                'correct_without_eos': correct and not eos,
                'early_wrong': own_close is not None and own_close <= PREFIX and not correct}
    require(all(m[k] is value for k, value in expected.items()) and m['autonomous_close_position'] == own_close,
            f'{label}: stored metrics inconsistent with result')
    thinking = r['thinking_tokens']
    require(all(v is None or type(v) is int and 1 <= v <= thinking for v in proxies.values()),
            f'{label}: out-of-range thinking proxy position')
    require(timing['prefix_768_seconds'] is None or arm == 'A' and len(ids) >= PREFIX and
            timing['prefix_768_seconds'] <= timing['seconds'] + 1e-6, f'{label}: invalid A-to-768 timing')
    return {**out, **expected, 'explicit_prediction': explicit, 'explicit_wrong': explicit is not None and not correct,
            'explicit_wrong_with_eos': explicit is not None and not correct and eos,
            'observed_close': bool(closes), 'valid_close': r['thinking_ended'], 'forced_close': forced,
            'reused_full_A': reused, 'new_model_close_position': own_close if not reused else None,
            'first_close_position': closes[0] if closes else None, 'limit_hit': r['limit_hit'],
            'stop_reason': r['stop_reason'], 'parse_error': r['parse_error'], 'final_answer_produced': r['final_answer_produced'],
            'generated_tokens': len(ids), 'thinking_tokens': thinking, 'final_tokens': r['final_tokens'],
            'actual_new_decodes': row['actual_new_decodes']}


def match(A, B, a, b, index):
    require(A['sample'] == B['sample'], f'{index}: mixed paired sample')
    prompt_a, prompt_b = A['prompt_ids_sha256'], B['prompt_ids_sha256']
    require(prompt_a == prompt_b or (a['failed'] or b['failed']) and (prompt_a is None or prompt_b is None),
            f'{index}: mixed paired prompt')
    if a['failed'] or b['failed']:
        require(not a['failed'] or b['failed'], f'{index}: B success without A source')
        return
    left, right = (row['result']['raw_generated_ids'] for row in (A, B))
    prefix = left[:PREFIX]
    eligible = len(prefix) == PREFIX and not {OPEN, CLOSE, EOS}.intersection(prefix)
    require(b['forced_close'] is eligible and (right[:PREFIX + 1] == prefix + [CLOSE] if eligible else right == left),
            f'{index}: B does not reproduce its committed A conditioning')
    if not eligible:
        require(a['primary'] == b['primary'] and a['explicit_prediction'] == b['explicit_prediction'],
                f'{index}: full reuse scoring differs from A')
    for label, expected in (('paired_workflow_seconds', a['seconds'] + b['seconds']),
                            ('reconstructed_online_seconds', None if a['prefix_768_seconds'] is None else
                             a['prefix_768_seconds'] + b['seconds'])):
        actual = b[label]
        if actual is not None:
            require(expected is not None and math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-4),
                    f'{index}: inconsistent {label}')


def paired_counts(pairs):
    c = Counter((x['A']['primary'], x['B']['primary']) for x in pairs)
    n = len(pairs)
    up, down = c[False, True], c[True, False]
    discordant = up + down
    p = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(up, down) + 1)) / 2**discordant) if discordant else 1.0
    return {'n': n, 'both_success': c[True, True], 'A_only_regressions': down, 'B_only_improvements': up,
            'neither_success': c[False, False], 'A_primary': c[True, True] + down, 'B_primary': c[True, True] + up,
            'net_improvement': up - down, 'B_minus_A_percentage_points': 100 * (up-down)/n if n else None,
            'mcnemar_exact_two_sided_p': p if n else None}


def outcome_bucket(row):
    """Exclusive observed outcomes, not inferred causes of model behaviour."""
    if row['failed']:
        return 'execution_failure'
    if row['primary']:
        return 'correct_and_eos'
    if row['explicit_correct']:
        return 'explicit_correct_without_eos'
    if row['explicit_wrong']:
        return 'explicit_wrong_with_eos' if row['natural_eos'] else 'explicit_wrong_without_eos'
    if row['parse_error']:
        return 'invalid_boundaries'
    if not row['valid_close']:
        return 'unclosed_at_cap' if row['limit_hit'] else 'unclosed_before_stop'
    if row['final_answer_produced']:
        return 'final_without_unique_numeric_answer'
    return 'closed_but_no_final'


def arm_stats(pairs, arm):
    rows = [p[arm] for p in pairs]
    good = [r for r in rows if not r['failed']]
    calls = [r for r in good if not r['reused_full_A']]
    counts = ('primary', 'explicit_correct', 'explicit_wrong', 'explicit_wrong_with_eos', 'correct_without_eos',
              'natural_eos', 'observed_close', 'valid_close', 'forced_close', 'reused_full_A', 'early_wrong',
              'limit_hit', 'parse_error', 'final_answer_produced')
    return {'n': len(rows), 'scored': len(good), 'failed': len(rows)-len(good),
            'outcome_buckets': dict(Counter(outcome_bucket(r) for r in rows)),
            **{k: sum(r[k] is True for r in good) for k in counts},
            'primary_rate_all': sum(r['primary'] for r in good)/len(rows),
            'autonomous_close_generated_by_arm': sum(r['new_model_close_position'] is not None for r in good),
            'stop_reasons': dict(Counter(r['stop_reason'] for r in good)),
            'tokens': {k: stats(r[k] for r in good) for k in ('generated_tokens', 'thinking_tokens', 'final_tokens', 'actual_new_decodes')},
            'seconds': {'decode_call_excluding_full_reuse': stats(r['seconds'] for r in calls),
                        'A_decode_to_768_including_prefill': stats(r['prefix_768_seconds'] for r in good) if arm == 'A' else None,
                        'paired_workflow_full_A_plus_B': stats(r['paired_workflow_seconds'] for r in good) if arm == 'B' else None,
                        'reconstruction_extra_replay_prefill_not_online': stats(r['reconstructed_online_seconds'] for r in good) if arm == 'B' else None},
            'rss_bytes': {k: stats(r[k] for r in calls) for k in ('sampled_peak_rss_bytes', 'process_lifetime_peak_rss_bytes')}}


def collect(root):
    cfg_path, runtime_path = root / 'configuration.json', root / 'runtime.json'
    cfg, runtime = read(cfg_path), read(runtime_path)
    require(runtime['paired_questions'] == N and isinstance(cfg, dict), 'Expected final runtime marker for all 128 pairs')
    require(cfg['cap'] == CAP and cfg['close_id'] == CLOSE and cfg['eos_id'] == EOS
            and len(cfg['sample_ids']) == N, 'Unexpected frozen V3 protocol')
    run_id = digest(cfg)
    sessions = runtime['sessions']
    require(isinstance(sessions, list) and bool(sessions) and len(set(sessions)) == len(sessions)
            and all(Path(x).name == x and x.endswith('.json') for x in sessions), 'Invalid runtime session names')
    session_records = [read(root / 'sessions' / name) for name in sessions]
    require(all(number(r['wall_seconds']) for r in session_records) and
            number(runtime['cumulative_session_wall_seconds']) and
            math.isclose(sum(r['wall_seconds'] for r in session_records), runtime['cumulative_session_wall_seconds'],
                         rel_tol=1e-9, abs_tol=1e-6), 'Runtime/session timings disagree')
    rd = root / 'records'
    expected = {f'{i:03d}-{k}.json' for i in range(N) for k in (*ARMS, 'pair')}
    actual = {p.name for p in rd.glob('*.json')}
    require(actual == expected, f'Incomplete/unexpected records (missing={sorted(expected-actual)[:6]}, extra={sorted(actual-expected)[:6]})')
    pairs, seen = [], set()
    for i in range(N):
        commit = read(rd / f'{i:03d}-pair.json')
        sid = commit['sample_id']
        require(commit['index'] == i and set(commit['arms']) == set(ARMS) and str(sid) not in seen,
                f'{i}: invalid pair index/sample/arms')
        seen.add(str(sid))
        raw, pair = {}, {'index': i, 'sample_id': sid, 'arm_digests': commit['arms']}
        for arm in ARMS:
            row = read(rd / f'{i:03d}-{arm}.json')
            require(digest(row) == commit['arms'][arm] and row['sample']['sample_id'] == sid and row['run_id'] == run_id,
                    f'{i}/{arm}: canonical digest, run, or sample mismatch')
            require(row['arm_sha256'] == digest({k: v for k, v in row.items() if k != 'arm_sha256'}),
                    f'{i}/{arm}: arm self-digest mismatch')
            pair[arm] = compact(row, i, arm)
            raw[arm] = row
        if 'sample_ids' in cfg:
            require(len(cfg['sample_ids']) == N and cfg['sample_ids'][i] == sid, f'{i}: configuration sample mismatch')
        match(raw['A'], raw['B'], pair['A'], pair['B'], i)
        pair['gold'] = raw['A']['sample']['gt']
        pairs.append(pair)
    valid_both = [p for p in pairs if not (p['A']['failed'] or p['B']['failed'])]
    strata = {}
    for field in PROXIES:
        available = [p for p in pairs if not p['A']['failed']]
        on_time = [p for p in available if p['A'][field] is not None and p['A'][field] <= PREFIX]
        not_on_time = [p for p in available if p['A'][field] is None or p['A'][field] > PREFIX]
        strata[field] = {'by_768_inclusive': paired_counts(on_time), 'not_observed_by_768': paired_counts(not_on_time),
                         'A_record_unavailable': N-len(available)}
    return {'schema_version': 1, 'source': str(root), 'configuration': cfg,
            'configuration_sha256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(), 'runtime': runtime,
            'primary_metric': 'unique explicit correct #### numeric Final and natural EOS',
            'denominator': 'all 128 committed pairs; failed arm is a non-success, not an asserted wrong answer',
            'paired_all': paired_counts(pairs), 'paired_both_scored': paired_counts(valid_both),
            'arms': {arm: arm_stats(pairs, arm) for arm in ARMS}, 'A_prefix_proxy_strata': strata,
            'proxy_note': 'A prefix <=768 inclusive; numeric mention can be a prompt fact or guess; exact #### marker still does not verify the arithmetic. Gold is retrospective only and never a decode criterion.',
            'timing_note': 'A full decode and B continuation are different scopes. B replays the prefix as input and excludes generating it; full reuse has no B call. Reconstructed time is not observed online and includes a second prefill. Session wall/RSS are observational, not an isolated online speedup.',
            'pairs': pairs}


def report_md(report):
    def format_stats(s, scale=1):
        return f"{s['median']/scale:.3f} (n={s['n']})" if s and s['n'] else '—'
    lines = ['# V3 Thinking 终止干预：128 题配对汇总', '',
             '主指标：唯一显式、数值正确的 `####` 末答 + 自然 EOS。所有 128 个提交配对均计入；失败臂为未成功，不视为显式错答。', '',
             '| 范围 | n | A 成功 | B 成功 | 两者成功 | 仅 B 成功 | 仅 A 成功 | 两者未成功 | B−A 百分点 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, p in [('全部', report['paired_all']), ('两臂均有评分', report['paired_both_scored'])]:
        keys = ('n', 'A_primary', 'B_primary', 'both_success', 'B_only_improvements', 'A_only_regressions', 'neither_success')
        delta = p['B_minus_A_percentage_points']; text = f'{delta:+.2f}' if delta is not None else '—'
        lines.append(f'| {label} | ' + ' | '.join(str(p[k]) for k in keys) + f' | {text} |')
    lines += ['', '## 各臂生成与结果', '', '| 指标 | A | B |', '|---|---:|---:|']
    labels = {'scored':'有评分', 'failed':'执行失败', 'natural_eos':'到达自然 EOS', 'explicit_correct':'显式正确（不要求 EOS）',
              'explicit_wrong_with_eos':'显式错误且自然 EOS', 'correct_without_eos':'显式正确但无 EOS',
              'observed_close':'出现 close（含注入/继承）', 'autonomous_close_generated_by_arm':'本臂自行生成 close',
              'forced_close':'注入 close', 'reused_full_A':'完整继承 A', 'limit_hit':'触顶', 'parse_error':'解析错误'}
    arms = report['arms']
    for k, label in labels.items():
        lines.append(f'| {label} | {arms["A"][k]} | {arms["B"][k]} |')
    for k, label in [('generated_tokens','完整文本 token（B 含复用）'), ('thinking_tokens','thinking token'),
                     ('final_tokens','final token'), ('actual_new_decodes','实际新解码 token')]:
        vals = [format_stats(arms[a]['tokens'][k]) for a in ARMS]
        lines.append(f'| {label}，中位数 | {vals[0]} | {vals[1]} |')
    lines += ['', '## 未成功的观察类型（互斥，不等同于原因）', '', '| 类型 | A | B |', '|---|---:|---:|']
    failure_labels = {
        'execution_failure': '执行失败', 'unclosed_at_cap': '未闭合且触顶',
        'unclosed_before_stop': '未闭合即停止', 'invalid_boundaries': '边界结构无效',
        'closed_but_no_final': '已闭合但无有效正文',
        'final_without_unique_numeric_answer': '有 Final 但无唯一显式数值答案',
        'explicit_wrong_with_eos': '显式错答且自然 EOS',
        'explicit_wrong_without_eos': '显式错答且未自然 EOS',
        'explicit_correct_without_eos': '显式正确但未自然 EOS',
    }
    for k, label in failure_labels.items():
        lines.append(f'| {label} | {arms["A"]["outcome_buckets"].get(k, 0)} | {arms["B"]["outcome_buckets"].get(k, 0)} |')
    lines.extend(['', '## 耗时与 RSS', '', '| 中位数 | A | B |', '|---|---:|---:|'])
    for k, label in [('decode_call_excluding_full_reuse','生成调用秒：A 完整、B 仅续写（不含完整复用）'),
                     ('A_decode_to_768_including_prefill','A 到第 768 个 token 的秒数（含预填充）'),
                     ('paired_workflow_full_A_plus_B','已观测配对流程秒（完整 A + B）'),
                     ('reconstruction_extra_replay_prefill_not_online','重建秒数（含重复预填充，不是实测在线）')]:
        vals = [format_stats(arms[a]['seconds'][k]) for a in ARMS]
        lines.append(f'| {label} | {vals[0]} | {vals[1]} |')
    vals = [format_stats(arms[a]['rss_bytes']['sampled_peak_rss_bytes'], 2**20) for a in ARMS]
    lines += [f'| 生成期间采样峰值 RSS（MiB） | {vals[0]} | {vals[1]} |', '']
    wall = report['runtime'].get('cumulative_session_wall_seconds')
    if number(wall):
        lines += [f'各会话墙钟时间合计：**{wall:.3f} 秒**。', '']
    lines += ['B 的调用耗时不含生成其复用 A 前缀的时间；完整继承 A 没有新的 B 调用。重建值含重复预填充，不能当作端到端在线实测。', '',
              '## A 中第 768 token 或之前的答案迹象', '',
              '数值命中可能只是题目给定数字或猜测；显式 `####` 命中也不验证计算依据。二者均为事后代理，不参与解码。', '',
              '| 代理 | 截至 768 | n | A 成功 | B 成功 | 仅 B 成功 | 仅 A 成功 |', '|---|---|---:|---:|---:|---:|---:|']
    for field, label in zip(PROXIES, ('目标数值出现', '单行显式标记匹配')):
        s = report['A_prefix_proxy_strata'][field]
        for k, name in [('by_768_inclusive','有'), ('not_observed_by_768','未观察到')]:
            p = s[k]
            lines.append(f'| {label} | {name} | {p["n"]} | {p["A_primary"]} | {p["B_primary"]} | {p["B_only_improvements"]} | {p["A_only_regressions"]} |')
        if s['A_record_unavailable']:
            lines.append(f'| {label} | A 失败，不可判 | {s["A_record_unavailable"]} | — | — | — | — |')
    p = report['paired_all']
    delta_text = '提高' if p['net_improvement'] > 0 else '下降' if p['net_improvement'] < 0 else '不变'
    lines += ['', '## 结论与下一步', '',
              f"固定硬闭合下主指标{delta_text}：{p['A_primary']}/{p['n']} → {p['B_primary']}/{p['n']}，"
              f"仅 B 成功 {p['B_only_improvements']}，仅 A 成功 {p['A_only_regressions']}。"
              '这只适用于这批官方 Train 留出题及固定预算，未使用 Test。', '',
              '不能仅凭目标数值/标记分层断言改善集中在已完成正确推导的题目；需人工核查算式、单位、以及数字是否仅来自题干。'
              '同样，显式答对但无 EOS、无合规答案行和数学错误是不同结果，不能合成一个“模型不会解题”的结论。', '',
              ('若要继续，优先在另行冻结样本上验证动态停止，并用仅 A 成功的退步题设守门，不能只看闭合率。'
               if p['net_improvement'] > 0 else
               '本次若没有净收益，不建议扩大发布固定闭合；应先审查未闭合、错答和无 EOS 的不同轨迹，再决定是否验证动态策略。')
              + '没有证据定位应编辑的权重或证明编辑能保持数学能力，不建议据此直接做 Weight Editing。', '',
              '逐题审计（原始记录引用、提交摘要、失败详情与代理位置）见 [paired_results.json](<paired_results.json>)。', '']
    return '\n'.join(lines)


def publish_many(root, outputs):
    paths = [root / filename for filename, _ in outputs]
    require(not any(p.exists() for p in paths), 'Refusing to overwrite either report artifact')
    staged, linked = [], []
    try:
        for path, (_, text) in zip(paths, outputs):
            fd, temp = tempfile.mkstemp(prefix='.v3-report-', dir=root)
            staged.append((temp, path))
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
        for temp, path in staged:
            os.link(temp, path)
            linked.append(path)
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError:
        for p in linked:
            p.unlink()
        raise
    finally:
        for temp, _ in staged:
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--stdout', choices=('json', 'markdown'), help='audit without writing files')
    args = parser.parse_args()
    try:
        report = collect(args.root.resolve())
        raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
        markdown = report_md(report)
        if args.stdout:
            print(raw if args.stdout == 'json' else markdown, end='')
        else:
            publish_many(args.root, [('paired_results.json', raw), ('SUMMARY.md', markdown)])
            print(f'Published both V3 reports in {args.root}')
    except (OSError, TypeError, KeyError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
