"""Offline diagnosis of the archived Nov 17 Thinking pilots; stdlib only."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

SAMPLING = "thinking_sampling_pilot_20261117_v1"
GREEDY = "thinking_pilot_20261117_v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def diagnose(project, annotations):
    summary = project / "outputs" / SAMPLING / "results.json"
    meta = json.loads(summary.read_bytes())
    sources = {s["path"]: s["sha256"] for s in meta["sources"]}
    expected_models = ("Base", "E", "I")
    paths = [f"outputs/{GREEDY}/precheck/{m}.jsonl" for m in expected_models]
    paths += [f"outputs/{SAMPLING}/stage1/{m}.jsonl" for m in expected_models]
    paths += [f"outputs/{SAMPLING}/stage2/Base_1091.jsonl"]
    rows = {}
    for path in paths:
        raw = (project / path).read_bytes()
        if sha(raw) != sources[path]:
            raise ValueError(f"Archived source hash mismatch: {path}")
        for number, line in enumerate(raw.splitlines(), 1):
            r = json.loads(line)
            key = f"{r['phase']}/{r['model']}/{r['sample_id']}"
            ann = annotations[key]
            ids = r['raw_generated_ids']
            counts = r['token_counts']
            counts_total = sum(v for k, v in counts.items() if k != 'total')
            close = r['boundary_token_ids']['close']
            close_indices = [i for i, token in enumerate(ids) if token == close]
            eos_ids = r['termination_evidence']['accepted_eos_token_ids']
            eos_indices = [i for i, token in enumerate(ids) if token in eos_ids]
            if (key in rows or len(ids) != counts_total or len(ids) != counts['total']
                    or len(ids) != r['total_generated_tokens'] or not r['accounting_passed']
                    or bool(close_indices) != r['observed_close_boundary']
                    or bool(ids and ids[-1] in eos_ids) != r['eos_terminated']
                    or (eos_indices[0] if eos_indices else None) != r['termination_evidence']['first_eos_generated_index']
                    or (not r['final_answer_produced'] and (r['pred'] is not None or r['correct'] is not None))):
                raise ValueError(f"Inconsistent raw record: {path}:{number}")
            labels = []
            if r['obvious_repetition']:
                labels.append('exact_token_repetition')
            if ann['semantic_circling']:
                labels.append('semantic_circling')
            if ann['verbose_without_loop']:
                labels.append('verbose_without_loop')
            if not r['thinking_ended']:
                labels.append('thinking_not_closed')
            if not r['final_answer_produced']:
                labels.append('final_answer_missing')
            if r['stop_reason'] == 'max_new_tokens':
                labels.append('generation_budget_truncated')
            if r['parse_error'] or r['stop_reason'] not in ('eos', 'max_new_tokens'):
                labels.append('other_execution_anomaly')
            if ann['other_observations']:
                labels.append('other_semantic_observation')
            observed = ['phase', 'model', 'sample_id', 'question_sha256', 'prompt_sha256', 'rendered_chat_sha256',
                        'enable_thinking', 'prompt_thinking_open', 'do_sample', 'max_new_tokens', 'stop_reason',
                        'limit_hit', 'eos_terminated', 'thinking_ended', 'normal_termination', 'normal_completion',
                        'final_answer_produced', 'final_parseable', 'pred', 'correct', 'gt', 'parse_error', 'errors',
                        'boundary_token_ids', 'boundary_events', 'token_counts', 'repetition', 'wall_seconds',
                        'generate_call_seconds', 'sampled_peak_rss_bytes', 'process_peak_rss_bytes']
            rows[key] = {**{k: r[k] for k in observed}, 'source': {'path': path, 'line': number,
                         'file_sha256': sources[path], 'line_sha256': sha(line)}, 'labels': labels,
                         'manual_review': ann, 'close_token_indices': close_indices, 'eos_token_indices': eos_indices,
                         'sampling_seed': r.get('sampling_seed'), 'generation_kwargs': r.get('generation_kwargs'),
                         'raw_generated_ids': ids, 'raw_generated_text': r['raw_generated_text'],
                         'thinking_text': r['thinking_text'], 'final_text': r['final_text']}
    if rows.keys() != annotations.keys() or len(rows) != 13:
        raise ValueError('Expected all 13 actual generation rows and one annotation per row')
    pairs = []
    for model in expected_models:
        for sample in (6465, 1091):
            a, b = rows[f'precheck/{model}/{sample}'], rows[f'stage1/{model}/{sample}']
            equal = all(a[k] == b[k] for k in ('question_sha256', 'prompt_sha256', 'rendered_chat_sha256', 'max_new_tokens'))
            if not equal:
                raise ValueError(f'Not a matched 1024 pair: {model}/{sample}')
            pairs.append({'model': model, 'sample_id': sample,
                          'matched_question_and_rendered_prompt': equal,
                          'tokens_delta_sampling_minus_greedy': b['token_counts']['total'] - a['token_counts']['total'],
                          'seconds_delta_sampling_minus_greedy': b['wall_seconds'] - a['wall_seconds'],
                          'normal_completion_greedy': a['normal_completion'], 'normal_completion_sampling': b['normal_completion'],
                          'repetition_8gram_ratio_greedy': a['repetition']['repeated_8gram_ratio'],
                          'repetition_8gram_ratio_sampling': b['repetition']['repeated_8gram_ratio']})
    b, c = rows['stage1/Base/1091'], rows['stage2/Base/1091']
    prefix_match = c['raw_generated_ids'][:1024] == b['raw_generated_ids']
    if (not prefix_match or c['sampling_seed'] != b['sampling_seed']
            or c['rendered_chat_sha256'] != b['rendered_chat_sha256']):
        raise ValueError('Inconsistent stage2 continuation evidence')
    metrics = {}
    for phase in ('precheck', 'stage1', 'stage2'):
        group = [r for r in rows.values() if r['phase'] == phase]
        metrics[phase] = dict(n=len(group), normal_completed=sum(r['normal_completion'] for r in group),
                              eos=sum(r['eos_terminated'] for r in group), closed=sum(r['thinking_ended'] for r in group),
                              valid_answers=sum(r['final_parseable'] for r in group),
                              correct=sum(r['correct'] is True for r in group),
                              cap_hits=sum(r['limit_hit'] for r in group),
                              exact_repeat_flags=sum('exact_token_repetition' in r['labels'] for r in group),
                              semantic_circling_flags=sum(r['manual_review']['semantic_circling'] for r in group),
                              median_repeated_8gram_ratio=median(r['repetition']['repeated_8gram_ratio'] for r in group),
                              generated_tokens=sum(r['token_counts']['total'] for r in group),
                              wall_seconds=sum(r['wall_seconds'] for r in group))
    return {'schema_version': 1, 'scope': 'offline historical TRAIN-dev diagnostics, not a benchmark',
            'source_project': str(project), 'source_summary_sha256': sha(summary.read_bytes()),
            'metrics': metrics, 'pairs_1024': pairs,
            'selected_2048_case': {'model': 'Base', 'sample_id': 1091, 'same_seed': c['sampling_seed'],
                                   'raw_1024_prefix_matches': prefix_match}, 'rows': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_project', type=Path)
    p.add_argument('annotations', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    data = diagnose(args.source_project, json.loads(args.annotations.read_text(encoding='utf-8')))
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(data['metrics'], indent=2))


if __name__ == '__main__':
    main()
