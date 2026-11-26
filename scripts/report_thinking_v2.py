#!/usr/bin/env python3
"""Aggregate already-recorded V2 A/B/C results; never imports an inference runtime.

Optional --annotations JSON: {"sample_id": {"A"|"B"|"C":
{"assessment": "text", "evidence": ["text", ...], "notes": "optional text"}}}.
Only complete triplets enter aggregate comparisons. --allow-partial preserves an
incomplete tail for inspection; use it with --stdout to avoid publishing early.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[1] / 'outputs/thinking_termination_intervention_v2'
ARMS = ('A', 'B', 'C')
HARD_PREFIX = 768
OPEN_ID = 248068


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close_kind(row):
    metrics, arm = row['metrics'], row['arm']
    closes = metrics['close_positions']
    if row['reused_full_A']:
        return 'reused_A_close' if closes else 'reused_A_no_close'
    if metrics['forced_close']:
        return 'injected_close'
    if not closes:
        return 'no_close'
    if arm == 'A':
        return 'unbiased_model_close'
    if arm != 'C':
        raise ValueError('Unexpected generated B close without forced conditioning')
    trace = row['bias_trace']
    at_close = next((v for v in trace if v['position'] == closes[0]), None)
    if at_close is None:
        if closes[0] < row['bias_first_position']:
            return 'C_before_bias_model_close'
        return 'C_no_bias_applied_at_close'
    if at_close['raw_argmax'] == row['close_id']:
        return 'C_biased_step_raw_argmax_close'
    return 'C_biased_step_raw_argmax_not_close'


def compact(row, cfg, path):
    arm = row['arm']
    result, m = row['result'], row['metrics']
    ids, cap = result['raw_generated_ids'], cfg['cap']
    close_id, eos_id = cfg['close_id'], cfg['eos_id']
    require(isinstance(ids, list) and 0 < len(ids) <= cap and all(type(t) is int and t >= 0 for t in ids),
            f'{path}: invalid token budget/IDs')
    require(result['generated_tokens'] == len(ids) and result['limit_hit'] is (len(ids) == cap),
            f'{path}: output length accounting mismatch')
    positions = [i for i, token in enumerate(ids, 1) if token == close_id]
    require(m['close_positions'] == positions and result['observed_close_boundary'] is bool(positions),
            f'{path}: close metadata mismatch')
    require(type(m['forced_close']) is bool and type(row['reused_full_A']) is bool,
            f'{path}: invalid intervention flags')
    require(not (m['forced_close'] or row['reused_full_A']) or arm == 'B', f'{path}: unexpected replay')
    require(arm != 'B' or m['forced_close'] != row['reused_full_A'], f'{path}: invalid B branch')
    if m['forced_close']:
        require(positions and positions[0] == HARD_PREFIX + 1, f'{path}: missing injected close')
    expected_reuse = HARD_PREFIX if m['forced_close'] else 0
    expected_decodes = 0 if row['reused_full_A'] else len(ids) - expected_reuse - int(m['forced_close'])
    require(row['prefix_reused_tokens'] == expected_reuse and row['actual_new_decodes'] == expected_decodes,
            f'{path}: reuse/new decode counts mismatch')
    eos = ids[-1] == eos_id and result['stop_reason'] == 'eos'
    own_close = positions[0] if positions and not m['forced_close'] else None
    correct = m['explicit_prediction'] is not None and m['explicit_prediction'] == row['sample']['gt']
    expected = {'explicit_correct': correct, 'natural_eos': eos, 'primary': correct and eos,
                'correct_without_eos': correct and not eos,
                'early_wrong': own_close is not None and own_close <= HARD_PREFIX and not correct}
    require(result['eos_terminated'] is (ids[-1] == eos_id) and eos_id not in ids[:-1], f'{path}: EOS mismatch')
    require(m['autonomous_close_position'] == own_close and all(m[k] is v for k, v in expected.items()),
            f'{path}: inconsistent scoring metadata')
    require(not correct or result['thinking_ended'] and result['final_answer_produced'] and not result['parse_error'],
            f'{path}: correctness must come from a valid final span')
    seconds = row['seconds']
    require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
            f'{path}: invalid timing')
    require(not row['reused_full_A'] or seconds == 0 and row['memory'] is None, f'{path}: full reuse timed as a call')
    trace = row['bias_trace']
    at_close = None
    if arm == 'C':
        require(isinstance(trace, list), f'{path}: missing bias trace')
        last = cfg['bias_first_position'] - 1
        for item in trace:
            pos = item['position']
            require(last < pos <= (positions[0] if positions else len(ids)), f'{path}: invalid bias position')
            require(all(math.isfinite(item[k]) for k in ('raw_close', 'raw_max')), f'{path}: nonfinite bias evidence')
            last = pos
            if positions and pos == positions[0]:
                at_close = item
    else:
        require(trace is None, f'{path}: bias trace on non-C arm')
    kind = close_kind({**row, 'bias_first_position': cfg['bias_first_position'], 'close_id': close_id})
    peak = (row['memory'] or {}).get('sampled_peak_rss_bytes')
    return {'source': str(path), **expected, 'explicit_prediction': m['explicit_prediction'],
            'close_positions': positions, 'valid_close': result['thinking_ended'], 'close_kind': kind,
            'first_model_close_position': own_close if not row['reused_full_A'] else None,
            'forced_close': m['forced_close'], 'reused_full_A': row['reused_full_A'],
            'prefix_reused_tokens': expected_reuse, 'actual_new_decodes': expected_decodes,
            'generated_tokens': len(ids), 'thinking_tokens': result['thinking_tokens'], 'final_tokens': result['final_tokens'],
            'limit_hit': result['limit_hit'], 'stop_reason': result['stop_reason'], 'parse_error': result['parse_error'],
            'final_answer_produced': result['final_answer_produced'], 'generation_call_seconds': seconds,
            'latency_scope': ('no_new_call_full_A_reuse' if row['reused_full_A'] else
                              'B_continuation_including_replayed_prefix_prefill' if arm == 'B' else 'full_decode_call'),
            'sampled_peak_rss_bytes': peak, 'bias_steps': len(trace or []), 'close_step_bias_trace': at_close,
            'pre_bias_prefix_matches_A': row.get('pre_bias_prefix_matches_A'),
            'thinking_tail': result['thinking_text'][-500:], 'final_tail': result['final_text'][-500:]}


def stats(values):
    xs = [x for x in values if x is not None]
    return {'n': len(xs), 'mean': statistics.fmean(xs) if xs else None,
            'median': statistics.median(xs) if xs else None,
            'min': min(xs) if xs else None, 'max': max(xs) if xs else None}


def summarize(rows, arm):
    flags = ('primary', 'explicit_correct', 'correct_without_eos', 'natural_eos', 'valid_close', 'early_wrong',
             'limit_hit', 'parse_error', 'final_answer_produced', 'forced_close', 'reused_full_A')
    return {'n': len(rows), **{k: sum(r[k] is True for r in rows) for k in flags},
            'autonomous_model_close': sum(r['first_model_close_position'] is not None for r in rows),
            'autonomous_valid_close': sum(r['valid_close'] is True and r['first_model_close_position'] is not None for r in rows),
            'early_model_close': sum(r['first_model_close_position'] is not None and r['first_model_close_position'] <= HARD_PREFIX for r in rows),
            'early_wrong_model_close': sum(r['early_wrong'] and r['first_model_close_position'] is not None for r in rows),
            'close_kinds': dict(Counter(r['close_kind'] for r in rows)),
            'stop_reasons': dict(Counter(r['stop_reason'] for r in rows)),
            'distributions': {k: stats(r[k] for r in rows) for k in ('generated_tokens', 'thinking_tokens', 'final_tokens',
                               'actual_new_decodes', 'first_model_close_position', 'sampled_peak_rss_bytes')},
            'timing': {'scope': 'B continuation call only; no-call reuse rows excluded' if arm == 'B' else 'full decode call',
                       **stats(r['generation_call_seconds'] for r in rows if not r['reused_full_A'])}}


def match_pair(source, cfg, index):
    baseline = source['A']
    ids = baseline['result']['raw_generated_ids']
    for label, row in source.items():
        require(all(row[k] == baseline[k] for k in ('sample', 'prompt_sha256', 'rendered_chat_sha256',
                    'prompt_ids_sha256', 'prompt_tokens')), f'index {index}: unpaired prompt/sample in {label}')
    if 'B' in source:
        b = source['B']
        prefix = ids[:HARD_PREFIX]
        applicable = len(prefix) == HARD_PREFIX and not {OPEN_ID, cfg['close_id'], cfg['eos_id']}.intersection(prefix)
        require(b['reused_full_A'] is not applicable, f'index {index}: unexpected B applicability/reuse')
        b_ids = b['result']['raw_generated_ids']
        require((b_ids[:HARD_PREFIX + 1] == prefix + [cfg['close_id']]) if applicable else (b_ids == ids),
                f'index {index}: B did not replay exact A tokens')
    if 'C' not in source:
        return None
    c = source['C']
    c_ids = c['result']['raw_generated_ids']
    boundary = cfg['bias_first_position'] - 1
    matches = ids[:boundary] == c_ids[:boundary]
    require(c['pre_bias_prefix_matches_A'] is matches, f'index {index}: pre-bias match flag inconsistent')
    return matches


def load_annotations(path, valid_ids):
    if path is None:
        return {}
    out = load(path)
    require(isinstance(out, dict) and out.keys() <= valid_ids, 'Invalid annotation sample_id')
    for sid, arms in out.items():
        require(isinstance(arms, dict) and arms.keys() <= set(ARMS), f'{sid}: invalid annotation arms')
        for arm, a in arms.items():
            require(isinstance(a, dict) and a.keys() <= {'assessment', 'evidence', 'notes'} and
                    isinstance(a.get('assessment'), str) and bool(a['assessment'].strip()) and
                    isinstance(a.get('evidence'), list) and all(isinstance(x, str) for x in a['evidence']) and
                    ('notes' not in a or isinstance(a['notes'], str)), f'{sid}/{arm}: invalid annotation')
    return out


def summarize_run(root, annotations_path=None, *, allow_partial=False):
    config_path = root / 'configuration.json'
    cfg = load(config_path)
    configured = cfg['sample_ids']
    require(len(configured) == 16 and len({str(x) for x in configured}) == 16 and
            cfg['cap'] == 1024 and cfg['bias_first_position'] == 640 and cfg['bias'] == 2.0 and
            cfg['close_id'] == 248069 and cfg['eos_id'] == 248046, 'Unexpected frozen V2 protocol')
    annotations = load_annotations(annotations_path, {str(x) for x in configured})
    rec_path = root / 'records'
    expected_paths = [rec_path / f'{i:02d}-{arm}.json' for i in range(len(configured)) for arm in ARMS]
    present = set(rec_path.glob('*.json'))
    require(present == set(expected_paths[:len(present)]), 'Unexpected or noncontiguous record files')
    pairs, incomplete, anomalies = [], None, []
    for i, sid in enumerate(configured):
        source, compacted = {}, {}
        for arm in ARMS:
            path = rec_path / f'{i:02d}-{arm}.json'
            if path not in present:
                break
            row = load(path)
            require(row['arm'] == arm and row['index'] == i and row['sample']['sample_id'] == sid,
                    f'{path}: record identity mismatch')
            source[arm] = row
            info = compact(row, cfg, path)
            info['human_review'] = annotations.get(str(sid), {}).get(arm)
            flags = [k for k in ('early_wrong', 'parse_error', 'correct_without_eos') if info[k]]
            if info['explicit_prediction'] is not None and not info['explicit_correct']:
                flags.append('wrong_explicit_final')
            if info['close_positions'] and info['explicit_prediction'] is None:
                flags.append('close_without_unique_explicit_final')
            if info['close_kind'] == 'C_biased_step_raw_argmax_not_close':
                flags.append('bias_changed_local_close_selection')
            if info['stop_reason'] not in ('eos', 'max_new_tokens'):
                flags.append('abnormal_stop')
            if info['pre_bias_prefix_matches_A'] is False:
                flags.append('pre_bias_mismatch')
            if flags:
                anomalies.append({'sample_id': sid, 'index': i, 'arm': arm, 'flags': flags, 'source': str(path)})
            compacted[arm] = info
        if not source:
            break
        matches = match_pair(source, cfg, i)
        pair = {'index': i, 'sample_id': sid, 'question': source['A']['sample']['question'],
                'gold': source['A']['sample']['gt'], 'arms': compacted}
        normal = all(r['stop_reason'] in ('eos', 'max_new_tokens') for r in compacted.values())
        if len(source) == len(ARMS) and matches and normal:
            pairs.append(pair)
        else:
            require(i == (len(present) - 1) // len(ARMS), 'Partial/abnormal pair before later records')
            incomplete = pair
            break
    gate_path, runtime_path = root / 'gate.json', root / 'runtime.json'
    observed_gate = load(gate_path) if gate_path.is_file() else None
    runtime = load(runtime_path) if runtime_path.is_file() else None
    recomputed = None
    if len(pairs) >= 8:
        recomputed = {f'{a}_{k}': sum(pair['arms'][a][k] for pair in pairs[:8])
                      for a in ('A', 'C') for k in ('primary', 'early_wrong')}
        recomputed['continue'] = (recomputed['C_primary'] > recomputed['A_primary'] and
                                  recomputed['C_early_wrong'] <= recomputed['A_early_wrong'])
    require(observed_gate is None or observed_gate == recomputed, 'Stored and recalculated gates disagree')
    require(len(pairs) <= 8 or observed_gate is not None and observed_gate['continue'], 'Extension without passing gate')
    expected = None if observed_gate is None else 16 if observed_gate['continue'] else 8
    require(runtime is None or (runtime['paired_questions'] == len(pairs) == expected and incomplete is None),
            'Runtime and paired records disagree')
    complete = runtime is not None and expected == len(pairs) and incomplete is None
    require(allow_partial or complete, 'V2 run is not complete; use --allow-partial --stdout for inspection')
    summaries = {arm: summarize([p['arms'][arm] for p in pairs], arm) for arm in ARMS}
    for pair in pairs:
        a, b, c = (pair['arms'][arm] for arm in ARMS)
        pair['primary_changes_vs_A'] = {'B': int(b['primary']) - int(a['primary']), 'C': int(c['primary']) - int(a['primary'])}
        pair['C_minus_A_full_decode_seconds'] = c['generation_call_seconds'] - a['generation_call_seconds']
    return {'schema_version': 1, 'complete': complete, 'completed_pairs': len(pairs), 'expected_pairs': expected,
            'configuration_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(), 'configuration': cfg,
            'gate': observed_gate, 'recomputed_gate': recomputed, 'runtime': runtime, 'arm_summary': summaries,
            'first_eight_summary': {arm: summarize([p['arms'][arm] for p in pairs[:8]], arm) for arm in ARMS},
            'C_minus_A_full_decode_seconds': stats(p['C_minus_A_full_decode_seconds'] for p in pairs),
            'pairs': pairs, 'incomplete_or_abnormal_tail': incomplete, 'review_queue': anomalies,
            'human_review': {'annotation_source': str(annotations_path) if annotations_path else None,
                             'annotations_for_unobserved_rows_not_applied': True},
            'interpretation': [
                'Primary: unique explicit numerically correct Final and natural EOS; internal Thinking numbers never count.',
                'C model-selected closes under a biased step are not unmodified autonomous closes. The raw argmax comparison is at the same C prefix, not a counterfactual unmodified trajectory.',
                'A C close before position 640 is unexposed; no bias at a later selected step does not prove earlier steps were unbiased.',
                'B replay at position 769 is injected. Full reuse is inherited A, not a new B close; its zero call duration is excluded from B timing summaries.',
                'B timing covers only the continuation call including replayed-prefix prefill, excluding production of its reused A prefix. It cannot be used as end-to-end speedup.',
                'The gate uses first eight only. Full summaries are descriptive, including any extension selected by that gate.',
            ]}


def publish(path, text):
    fd, temp = tempfile.mkstemp(prefix='.report-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--annotations', type=Path)
    cli.add_argument('--allow-partial', action='store_true')
    cli.add_argument('--stdout', action='store_true', help='print JSON without writing any file')
    args = cli.parse_args()
    if args.allow_partial and not args.stdout:
        cli.error('--allow-partial requires --stdout; refuse to publish a provisional result')
    try:
        output = summarize_run(args.root, args.annotations, allow_partial=args.allow_partial)
        text = json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
        if args.stdout:
            print(text, end='')
        else:
            path = args.root / 'paired_results.json'
            publish(path, text)
            print(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.exit(1, f'{cli.prog}: {exc}\n')


if __name__ == '__main__':
    main()
