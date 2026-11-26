"""Verify V4 semantic audit shards and emit a deterministic machine-checkable merge."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts import queue_thinking_v4_audit as queue
from scripts import report_thinking_v4 as report


def merge(root, shards, *, require_complete=False):
    inventory = queue.collect(root)
    targets = {(e['index'], e['arm']): e for e in inventory['entries']}
    records = {}
    for path in shards:
        for key, annotation in report.load_annotations(path).items():
            report.require(key in targets and key not in records, f'Unexpected or duplicate annotation {key}')
            source = report.read(root / targets[key]['record'])
            report.require(report.digest(source) == targets[key]['record_sha256'], f'{key}: source changed after inventory')
            records[key] = report.verify_annotations(annotation, source)
    missing = sorted(targets.keys() - records.keys())
    if require_complete:
        report.require(inventory['committed'] == report.N and not missing, 'Final audit requires all 128 triplets and every audit target')
    stats = {}
    for category in sorted({c for e in targets.values() for c in e['categories']}):
        stats[category] = {}
        for arm in report.ARMS:
            scoped = [k for k in targets if k[1] == arm and category in targets[k]['categories']]
            covered = [records[k] for k in scoped if k in records]
            stats[category][arm] = dict(targets=len(scoped), reviewed=len(covered),
                                      body_counts=dict(Counter(a.get('body') or 'unclassified' for a in covered)))
    return dict(run_id=inventory['run_id'], committed=inventory['committed'], target_count=len(targets),
                reviewed_count=len(records), missing=[dict(index=i, arm=a) for i, a in missing],
                categories_may_overlap=True, coverage=stats, records=[records[k] for k in sorted(records)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=report.ROOT)
    p.add_argument('--require-complete', action='store_true')
    p.add_argument('shards', type=Path, nargs='+')
    args = p.parse_args()
    print(json.dumps(merge(args.root, args.shards, require_complete=args.require_complete), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
