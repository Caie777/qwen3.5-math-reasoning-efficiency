"""Print a read-only audit queue from committed V4 triplets, even during a run."""
import argparse
import json
from pathlib import Path

from scripts import report_thinking_v4 as r


def collect(root):
    cfg = r.read(root / 'configuration.json')
    run_id = r.digest(cfg)
    rd = root / 'records'
    markers = sorted(rd.glob('*-pair.json'))
    result = []
    for i, path in enumerate(markers):
        sid = cfg['sample_ids'][i]
        mark = r.read(path)
        r.require((mark['index'], mark['sample_id'], set(mark['arms'])) == (i, sid, set(r.ARMS)),
                  f'{path}: noncontiguous or unpaired commit')
        rows = {arm: r.read(rd / f'{i:03d}-{arm}.json') for arm in r.ARMS}
        scored = {}
        for arm, row in rows.items():
            r.require(row['run_id'] == run_id and row['sample']['sample_id'] == sid
                      and r.digest(row) == mark['arms'][arm], f'{i}/{arm}: digest or identity mismatch')
            scored[arm] = r.compact(row, i, arm)
        for arm in r.CUTS:
            r.verify_replay(rows['A'], rows[arm], scored['A'], scored[arm], i, arm)
        discordant = scored['B']['primary'] != scored['C']['primary']
        for arm, entry in scored.items():
            categories = []
            if arm in r.CUTS and discordant:
                categories.append('BC_discordant')
            if (not entry['failed'] and not entry['parse_error'] and entry['final_answer_produced']
                    and entry['explicit_prediction'] is None):
                categories.append('readable_final_no_unique_numeric_answer')
            if not entry['failed'] and entry['limit_hit'] and entry['explicit_wrong']:
                categories.append('explicit_wrong_at_cap_check_for_partial_marker')
            if categories:
                result.append(dict(index=i, arm=arm, sample_id=sid, categories=categories,
                                   record=entry['record'], record_sha256=mark['arms'][arm]))
    return dict(run_id=run_id, committed=len(markers), entries=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=r.ROOT)
    a = p.parse_args()
    print(json.dumps(collect(a.root), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
