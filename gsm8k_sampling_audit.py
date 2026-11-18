#!/usr/bin/env python3
"""Offline, data-only GSM8K audit. Reuses experiment_sampling; never loads a model.

Writes a new audit directory only. Test data is read solely for leakage checks,
never for sampling, distribution tuning, training or generation.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from efficient_llm.training.sampling import sample_train_dev, subset_identity

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / 'outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1'
# Numeric literals, not spelled-out English numbers. Commas, decimals and simple
# fractions count as one occurrence; signs/currency/percent signs aren't numbers.
NUMBER_RE = re.compile(r'(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?')
STEP_RE = re.compile(r'<<[^<>]*>>')
METRICS = ('question_chars', 'answer_chars', 'question_words', 'answer_words',
           'calculation_steps', 'question_numbers', 'numbers_per_100_question_words')
QUANTILES = (.10, .25, .50, .75, .90)
BAND_LABELS = ('<=P10', '(P10,P25]', '(P25,P50]', '(P50,P75]', '(P75,P90]', '>P90')
IDENTITY_KEYS = ('dataset', 'dataset_config', 'split', 'dataset_size', 'dataset_fingerprint',
                 'dataset_content_sha256', 'dataset_ordered_id_sha256', 'sampling_seed',
                 'permutation_sha256', 'dev_pool_size', 'train_samples', 'dev_samples',
                 'calibration_samples', 'train_sample_ids', 'dev_sample_ids', 'calibration_ids',
                 'train_content_sha256', 'dev_content_sha256', 'calibration_content_sha256')


def measurements(row):
    q, a = row['question'], row['answer']
    words = len(q.split())
    numbers = len(NUMBER_RE.findall(q))
    return dict(zip(METRICS, (len(q), len(a), words, len(a.split()),
                              len(STEP_RE.findall(a)), numbers,
                              100 * numbers / words if words else 0.0)))


def ks_distance(reference, sample):
    """Exact sup ECDF distance, including ties. Descriptive only: subset is nested."""
    grid = np.union1d(reference, sample)
    return float(np.max(np.abs(
        np.searchsorted(np.sort(reference), grid, side='right') / len(reference)
        - np.searchsorted(np.sort(sample), grid, side='right') / len(sample))))


def summarize(values, reference):
    x, ref = np.asarray(values), np.asarray(reference)
    edges = np.quantile(ref, QUANTILES, method='linear')
    # side=left puts ties at an edge in its lower (right-closed) band. Repeated
    # edges can produce empty bands; never pretend discrete bins each hold 25%.
    counts = np.bincount(np.searchsorted(edges, x, side='left'), minlength=6)
    ref_counts = np.bincount(np.searchsorted(edges, ref, side='left'), minlength=6)
    shares, ref_shares = counts / len(x), ref_counts / len(ref)
    q = np.quantile(x, (.10, .50, .90), method='linear')
    delta = float((x.mean() - ref.mean()) / ref.mean()) if ref.mean() else 0.0
    max_band_delta = float(np.max(np.abs(shares - ref_shares)))
    d = ks_distance(ref, x)
    # Predeclared coarse screening flags, not significance tests or difficulty.
    flags = [name for name, hit in (
        ('KS_D>0.10', d > .10), ('abs_mean_relative_delta>15%', abs(delta) > .15),
        ('max_quantile_band_delta>10pp', max_band_delta > .10)) if hit]
    return {'n': len(x), 'mean': float(x.mean()), 'median': float(q[1]),
            'p10': float(q[0]), 'p90': float(q[2]), 'min': float(x.min()),
            'max': float(x.max()), 'ks_D_vs_full_train': d,
            'mean_relative_delta_vs_full_train': delta,
            'reference_quantile_edges': edges.tolist(), 'band_labels': BAND_LABELS,
            'band_counts': counts.tolist(), 'band_shares': shares.tolist(),
            'max_band_absolute_delta_vs_full_train': max_band_delta, 'screening_flags': flags}


def normalize_question(text):
    return ' '.join(text.casefold().split())


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def audit(output):
    output = Path(output).resolve()
    if not output.is_relative_to((ROOT / 'outputs/peft_experiments').resolve()):
        raise ValueError('Audit output must be below outputs/peft_experiments')
    if output.exists():
        raise FileExistsError('Refusing to overwrite any existing audit/history directory')
    os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
    os.environ['HF_DATASETS_CACHE'] = str(ROOT / '.cache/huggingface/datasets')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    from datasets import load_dataset
    from efficient_llm.training.runtime import load_train_dataset  # noqa: E402

    train = load_train_dataset()  # Identical source/ID assignment as experiment._sample.
    test = load_dataset('openai/gsm8k', 'main', split='test')
    if len(train) != 7473 or len(test) != 1319:
        raise ValueError('Unexpected GSM8K main split sizes; review source before proceeding')
    selected = sample_train_dev(train, seed=3407, train_samples=512, dev_samples=256,
                                calibration_samples=32, dev_pool_size=1024,
                                dataset_fingerprint=train._fingerprint)
    manifest = selected['manifest']
    old = sample_train_dev(train, seed=3407, train_samples=256, dev_samples=128,
                          calibration_samples=32, dev_pool_size=1024,
                          dataset_fingerprint=train._fingerprint)['manifest']
    train_ids, dev_ids = manifest['train_sample_ids'], manifest['dev_sample_ids']
    history = []
    for path in sorted((ROOT / 'outputs/peft_experiments').glob('*/sampling.json')):
        if path.parent.name.startswith('_'):
            continue
        historical = json.loads(path.read_text())
        nt, nd = historical['train_samples'], historical['dev_samples']
        history.append({'path': str(path.relative_to(ROOT)), 'file_sha256': sha256_file(path),
                        'train_samples': nt, 'dev_samples': nd,
                        'same_source': historical['dataset_content_sha256'] == manifest['dataset_content_sha256'],
                        'same_permutation': historical['permutation_sha256'] == manifest['permutation_sha256'],
                        'train_is_ordered_prefix': historical['train_sample_ids'] == train_ids[:nt],
                        'dev_is_ordered_prefix': historical['dev_sample_ids'] == dev_ids[:nd]})
    test_q = {r['question'] for r in test}
    test_norm = {normalize_question(r['question']) for r in test}
    test_pairs = {(r['question'], r['answer']) for r in test}
    leakage = {}
    for name in ('train', 'dev'):
        rows = selected[name + '_rows']
        leakage[name] = {
            'exact_question_overlap_with_test': [r['sample_id'] for r in rows if r['question'] in test_q],
            'normalized_question_overlap_with_test': [r['sample_id'] for r in rows if normalize_question(r['question']) in test_norm],
            'exact_question_answer_overlap_with_test': [r['sample_id'] for r in rows if (r['question'], r['answer']) in test_pairs]}
    tq = {normalize_question(r['question']) for r in selected['train_rows']}
    dq = {normalize_question(r['question']) for r in selected['dev_rows']}
    checks = {
        'source_is_full_train_7473': len(train) == 7473 and str(train.split) == 'train',
        'exact_sizes_and_unique_ids': len(set(train_ids)) == 512 and len(set(dev_ids)) == 256,
        'all_ids_in_original_train': all(0 <= i < 7473 for i in train_ids + dev_ids),
        'train_dev_id_disjoint': not bool(set(train_ids) & set(dev_ids)),
        'train_dev_normalized_question_disjoint': not bool(tq & dq),
        'old_train_256_is_ordered_prefix': train_ids[:256] == old['train_sample_ids'],
        'old_dev_128_is_ordered_prefix': dev_ids[:128] == old['dev_sample_ids'],
        'historical_256_128_manifests_found': any(h['train_samples'] == 256 and h['dev_samples'] == 128 for h in history),
        'all_historical_manifests_compatible': bool(history) and all(
            all(h[k] for k in ('same_source', 'same_permutation', 'train_is_ordered_prefix', 'dev_is_ordered_prefix')) for h in history),
        'no_selected_test_content_overlap': not any(ids for group in leakage.values() for ids in group.values())}
    groups = {'full_train': list(train), 'train_512': selected['train_rows'], 'dev_256': selected['dev_rows']}
    measured = {name: [measurements(row) for row in rows] for name, rows in groups.items()}
    statistics = {metric: {name: summarize([r[metric] for r in measured[name]],
                                          [r[metric] for r in measured['full_train']])
                           for name in groups} for metric in METRICS}
    flags = [{'metric': metric, 'group': name, 'flags': entry['screening_flags']}
             for metric, results in statistics.items() for name, entry in results.items()
             if name != 'full_train' and entry['screening_flags']]
    approved = all(checks.values()) and not flags
    report = {
        'schema_version': 1, 'checks': checks, 'all_integrity_checks_passed': all(checks.values()),
        'historical_manifests': history, 'test_leakage': leakage,
        'test_identity': {**subset_identity([{'sample_id': i, **r} for i, r in enumerate(test)]),
                          'hf_fingerprint': test._fingerprint, 'n': len(test)},
        'metric_definitions': {
            'chars': 'Python len of original string, including spaces/newlines; no prompt, tokenizer or truncation',
            'words': 'len(original_text.split()), whitespace-delimited; not model tokens',
            'calculation_steps': STEP_RE.pattern,
            'question_numbers': NUMBER_RE.pattern,
            'numbers_per_100_question_words': '100 * question_numbers / question_words; literal numeric density, not spelled-out numbers'},
        'quantile_method': 'numpy.quantile(method=linear); shared full-train P10/P25/P50/P75/P90 edges, right-closed bands; ties not split',
        'ks_note': 'Descriptive ECDF sup distance only; subsets overlap reference and metrics have ties, so no independent-sample KS p-values',
        'screening_rules': 'Flag if KS D>0.10 OR absolute mean relative shift>15% OR any shared quantile-band shift>10 percentage points. Heuristics, not significance or mathematical-difficulty thresholds.',
        'statistics': statistics, 'distribution_flags': flags,
        'decision': 'adopt_existing_seed_3407_512_train_256_dev' if approved else 'review_only_do_not_change_formal_split',
        'limitations': [
            'Length, calculation markers and numeric density are proxies, not real mathematical difficulty.',
            'Exact/whitespace-casefold content checks cannot prove absence of semantic paraphrases.',
            'Numeric sample IDs are split-local: train ID 0 and test ID 0 are not the same example.',
            'This audit does not assess tokenizer lengths, truncation, model performance or calibration.',
            '512 rows are the fixed training candidate set; optimizer steps/batch size determine actual exposure.'],
        'model_training_generation_calibration_started': False,
        'reproduce_cli': '.venv-tara/bin/python gsm8k_sampling_audit.py --output outputs/peft_experiments/NEW_AUDIT_DIRECTORY'}
    output.mkdir(parents=True, exist_ok=False)
    json_write(output / 'sampling.json', manifest)
    json_write(output / 'sample_ids.json', {'id_definition': 'zero-based row position in original GSM8K main train split',
               'train_sample_ids': train_ids, 'dev_sample_ids': dev_ids,
               'train_identity': manifest['train_identity'], 'dev_identity': manifest['dev_identity']})
    if approved:
        config = {key: manifest[key] for key in ('sampling_seed', 'train_samples', 'dev_samples', 'dev_pool_size', 'calibration_samples')}
        config['sampling_identity'] = {key: manifest[key] for key in IDENTITY_KEYS}
        json_write(output / 'training_config.json', config)
    with (output / 'distribution_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['metric', 'group', 'n', 'mean', 'median', 'p10', 'p90', 'ks_D', *BAND_LABELS])
        for metric, results in statistics.items():
            for name, entry in results.items():
                writer.writerow([metric, name, entry['n'], entry['mean'], entry['median'], entry['p10'],
                                 entry['p90'], entry['ks_D_vs_full_train'], *entry['band_shares']])
    # History is read-only: certify the exact manifests inspected stayed unchanged.
    report['historical_manifests_unchanged'] = all(sha256_file(ROOT / h['path']) == h['file_sha256'] for h in history)
    if not report['historical_manifests_unchanged']:
        raise RuntimeError('Historical manifest changed concurrently; review before adopting')
    report['audit_source_sha256'] = {name: sha256_file(ROOT / name) for name in
                                     ('gsm8k_sampling_audit.py', 'experiment_sampling.py', 'experiment.py')}
    json_write(output / 'audit_report.json', report)
    lines = ['# GSM8K 512 train + 256 dev 抽样与分布审计', '',
             f"- 决策：`{report['decision']}`；完整性检查：`{all(checks.values())}`。",
             '- 仅复用 `experiment_sampling.sample_train_dev`，seed=3407；固定 dev 池 1024，train 池 6449。',
             f'- 已核对 {len(history)} 份真实历史 manifest；旧 train256/dev128 均为新集合的完整有序前缀。',
             '- test 1319 条仅用于内容泄漏检查，未用于抽样或调分布；未启动模型、训练、生成评测、校准。',
             '- 无明显分布异常则直接沿用现有 seed，不搜索更匹配的 seed。', '',
             '## 完整性检查', '', *[f'- {k}: `{v}`' for k, v in checks.items()], '',
             '## 分布比较', '', '长度为原始字符数及空白分词数，不是模型 token；步骤为 `<<...>>` 对数。',
             '数字仅统计阿拉伯数字字面量（逗号、十进制、小分数视为一次），不统计英文数词。', '',
             '|指标|集合|N|均值|中位数|P10|P90|KS D vs full|', '|---|---|---:|---:|---:|---:|---:|---:|']
    for metric, results in statistics.items():
        for name, entry in results.items():
            lines.append(f"|{metric}|{name}|{entry['n']}|{entry['mean']:.3f}|{entry['median']:.3f}|{entry['p10']:.3f}|{entry['p90']:.3f}|{entry['ks_D_vs_full_train']:.4f}|")
    lines += ['', '## 共享分位区间占比', '',
              '边界取完整 train 的 P10/P25/P50/P75/P90；右闭区间，ties 不拆分。因此离散指标的占比不必等于10/15/25/25/15/10%。', '',
              '|指标|集合|≤P10|(P10,P25]|(P25,P50]|(P50,P75]|(P75,P90]|>P90|', '|---|---|---:|---:|---:|---:|---:|---:|']
    for metric, results in statistics.items():
        for name, entry in results.items():
            lines.append(f'|{metric}|{name}|' + '|'.join(f'{100*v:.2f}%' for v in entry['band_shares']) + '|')
    lines += ['', '## 判读与限制', '', report['screening_rules'], '', report['ks_note'], '',
              *['- ' + note for note in report['limitations']], '',
              '## 固定划分的训练接入', '',
              '批准后使用本目录 `training_config.json`，它不仅保存 IDs，还经现有 `--config` 入口实际读取。',
              '`experiment._sample` 仍用原抽样器重放，并在加载模型前逐项校验冻结的有序 IDs、完整数据/子集内容哈希、seed 与池设置；漂移直接报错。',
              '`train_adapter` 使用这批 `train_rows`，dev 入口使用这批 `dev_rows`，没有另一套抽样。',
              '训练超参数不由数据审计选优；此配置只锁定数据，method/rank/steps/训练 seed 可依下一阶段计划显式指定。',
              '默认25步×batch1×accumulation4仅约100次样本曝光，不应声称已完整遍历512条；若需一遍，当前批设置至少128步。', '',
              '```bash', '.venv-tara/bin/python experiment.py run \\',
              f'  --config {output.relative_to(ROOT)}/training_config.json \\',
              '  --method vanilla --placement historical --rank 8 --alpha 8 \\',
              '  --train-samples 512 --dev-samples 256 --sampling-seed 3407 --dev-pool-size 1024 --seed 3407',
              '```', '',
              '以上为可执行的 Vanilla r8 数据接入示例，其余训练超参沿用现有默认；本次没有执行该命令。',
              '复现审计请指定一个新的输出目录（禁止覆盖历史产物）：', '', '```bash', report['reproduce_cli'], '```', '']
    (output / 'audit_report.md').write_text('\n'.join(lines))
    print(json.dumps({'output': str(output.relative_to(ROOT)), 'checks': checks,
                      'distribution_flags': flags, 'decision': report['decision']}, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    audit(parser.parse_args().output)
