"""Produce the paired tables for the completed minimal Thinking SFT trial (offline)."""
import argparse
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def flag(value):
    return '✓' if value is True else '否' if value is False else '—'


def outcome(row):
    if row['strict_correct']:
        return '正确且正常完成'
    if row['correct'] is True:
        return 'Final 正确但未正常终止'
    if row['strict'] and row['correct'] is False:
        return '正常结束但答错'
    if row['thinking_internal_marker_matches_gt']:
        return '仅 Thinking 内显式标记正确，不计分'
    if not row['final_answer_produced']:
        return '无有效 final 文本'
    return '不满足严格正确条件'


def fmt(row):
    return ' / '.join([flag(row['valid_close']), flag(row['final_answer_produced']),
                       flag(row['eos_terminated']), flag(row['correct']),
                       str(len(row['raw_generated_ids'])), flag(row['limit_hit']),
                       flag(row['repetition']['suspected_repetition']),
                       f"{row['generate_call_seconds']:.1f}s", row['stop_reason']])


def render(root):
    evaluation = root / 'evaluation_v1'
    summary = read(evaluation / 'summary.json')
    train = read(root / 'train_metrics.json')
    labels = {'on': 'Thinking On', 'off': 'Thinking Off'}
    rows = ['# 首轮 Thinking LoRA：配对结果', '',
            f"训练完成 {train['completed_steps']} 次更新、{train['completed_epochs']} epoch，"
            f"{train['trainable_parameters']:,} 个可训练参数。训练循环 {train['train_seconds']:.2f} s，"
            f"进程采样峰值 RSS {train['peak_rss_bytes']/2**30:.3f} GiB。"
            f"首/末步 loss {train['start_loss']:.4f}/{train['final_loss']:.4f}（不同 minibatch，不是验证成绩）。", '',
            f"首 8 题扩展决策：{'扩至 16' if summary['gate']['expand_on'] else '不扩展'}。"
            f"首 8 题正确且正常完成差 {summary['gate']['strict_correct_delta']:+d}，"
            f"Final 正确数差 {summary['gate']['correct_delta']:+d}（adapter−Base）。", '',
            '## 逐题配对', '', '列顺序：闭合 / 有 final / EOS / Final 正确 / 生成 tokens / 触顶 / 精确重复告警 / 生成秒 / stop。— 表示不适用或未判。', '']
    for mode in ('on', 'off'):
        data = {m: [] for m in ('Base', 'adapter')}
        rows.extend([f'### {labels[mode]}', '', '| ID | Base | Adapter | Base→Adapter 判别 |', '|---|---|---|---|'])
        for i in range(summary[mode]['Base']['n']):
            sources = [read(evaluation / 'records' / mode / m / f'{i:02d}.json') for m in data]
            assert sources[0]['header']['entry'] == sources[1]['header']['entry']
            pair = [s['result'] for s in sources]
            for model, r in zip(data, pair):
                data[model].append(r)
            sample = sources[0]['header']['entry']['sample_id']
            rows.append(f'| {sample} | {fmt(pair[0])} | {fmt(pair[1])} | {outcome(pair[0])} → {outcome(pair[1])} |')
        rows.extend(['', '|模型|有效 Final 正确|正常且正确|正常完成|触顶|精确重复|总生成 token|中位 tokens|累计生成秒|最高进程 RSS GiB|',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for model, records in data.items():
            s = summary[mode][model]
            ts = [len(r['raw_generated_ids']) for r in records]
            peak = max(r['generation_memory']['process_lifetime_peak_rss_bytes'] for r in records)
            rows.append(f"| {model} | {s['correct']}/{s['n']} | {s['strict_correct']}/{s['n']} | {s['strict']}/{s['n']} | "
                        f"{s['limit_hit']}/{s['n']} | {s['thinking_exact_repetition']}/{s['n']} | {sum(ts)} | {median(ts):g} | "
                        f"{sum(r['generate_call_seconds'] for r in records):.1f} | {peak/2**30:.2f} |")
        rows.append('')
    rows.extend(['样本小，仅用于停止/继续决策。没有 final 的内部答案不计入正确率；内部 `####` 数值是保守旁证，不把一般思考数字当预测。', ''])
    return '\n'.join(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    text = render(a.root)
    with a.output.open('x', encoding='utf-8') as f:
        f.write(text)


if __name__ == '__main__':
    main()
