"""Freeze 128 independent V4 GSM8K Train rows; no tokenizer or model required."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import freeze_thinking_v3 as v3
else:
    import freeze_thinking_v3 as v3

v2, v1 = v3.v2, v3.v1
OUTPUT = v1.OUTPUTS / 'thinking_termination_intervention_v4/frozen.json'
V3_SHA = '028770e39488dfa242a00a5d6345854f15c1d3331987e73dcd118afa97cab500'
DOMAIN = 'thinking_termination_intervention_v4/independent/3407/'
COUNT = 128


def freeze(old):
    parquet, _ = v1.default_assets(old)
    rows = v1.source_rows(parquet)
    historical, provenance = v3.isolation(rows, old)
    blob = v3.OUTPUT.read_bytes()
    if v1.sha(blob) != V3_SHA:
        raise ValueError('V3 frozen artifact SHA-256 mismatch')
    prior = json.loads(blob)
    previous_ids = [e['sample_id'] for e in prior['samples']]
    previous = {int(i) for i in previous_ids}
    if (prior['dataset']['parquet_sha256'] != v1.TRAIN_SHA
            or previous_ids != prior['selection']['ordered_ids']
            or len(previous_ids) != v3.COUNT or len(previous) != v3.COUNT
            or historical & previous
            or prior['provenance']['union_excluded_ids_sha256'] != provenance['union_excluded_ids_sha256']):
        raise ValueError('V3 planned IDs or inherited historical exclusions mismatch')
    for e in prior['samples']:
        if ({key: e[key] for key in ('question', 'answer')} != rows[int(e['sample_id'])]
                or e['gt'] != v2.gt(e['answer'])):
            raise ValueError(f"V3 official source row mismatch: {e['sample_id']}")
    excluded = historical | previous
    provenance.update(v3_frozen={'path': v1.output_provenance(v3.OUTPUT), 'sha256': V3_SHA,
                                'ordered_ids': previous_ids},
                      v3_freeze_script_sha256=v1.sha(Path(v3.__file__).read_bytes()),
                      union_excluded_ids=len(excluded),
                      union_excluded_ids_sha256=v1.sha(v1.encode_json(sorted(excluded))))

    index = v3.CorpusIndex([v2.features(row['question']) for row in rows])
    ordering = sorted(range(len(rows)), key=lambda i: v1.sha(f'{DOMAIN}{i}'.encode()))
    samples, accepted, rejected, counts = [], {}, {}, Counter()
    for i in ordering:
        if i in excluded:
            counts['known_historical_v1_v2_or_v3_id'] += 1
            continue
        row = rows[i]
        try:
            gold = v2.gt(row['answer'])
            v1.user_message(row['question'])
        except v1.Rejected as exc:
            counts[f'data: {exc}'] += 1
            continue
        sid = str(i)
        scan = index.scan(i)
        if scan['flagged_neighbors']:
            counts['exact_or_near_duplicate'] += 1
            rejected[sid] = scan
            continue
        samples.append({'sample_id': sid, **row, 'gt': gold})
        accepted[sid] = scan
        if len(samples) == COUNT:
            break
    if len(samples) != COUNT:
        raise ValueError('insufficient independent V4 candidates')
    audit_rules = {key: prior['duplicate_audit'][key] for key in ('exact', 'near', 'limits')}
    return {
        'schema_version': 1,
        'dataset': prior['dataset'],
        'scope': 'Independent V4 termination intervention holdout from official Train, not official Test.',
        'provenance': provenance,
        'selection': {'count': COUNT, 'ordering': 'first 128 eligible by ascending SHA-256(UTF-8 domain + row ID)',
                      'domain': DOMAIN, 'ordered_ids': [e['sample_id'] for e in samples],
                      'ordered_samples_sha256': v1.sha(v1.encode_json(samples)),
                      'gt': prior['selection']['gt'],
                      'candidate_rejections_before_selected_last': dict(counts)},
        'duplicate_audit': {
            **audit_rules,
            'comparison_scope': 'Each scored candidate versus all other official Train rows, including V3 and earlier exclusions; no whole-corpus all-pairs pass.',
            'accepted_by_id': accepted, 'rejected_by_id': rejected,
        },
        'samples': samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-project', type=Path, default=v1.OLD)
    parser.add_argument('--check', action='store_true', help='recompute and compare immutable artifact')
    args = parser.parse_args(argv)
    frozen = freeze(args.old_project)
    payload = v1.encode_json(frozen)
    if args.check:
        if OUTPUT.read_bytes() != payload:
            raise ValueError('V4 freeze does not reproduce byte-for-byte')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as handle:
            handle.write(payload)
    print(json.dumps({'count': len(frozen['samples']), 'sha256': v1.sha(payload),
                      'ordered_samples_sha256': frozen['selection']['ordered_samples_sha256'],
                      'rejections': frozen['selection']['candidate_rejections_before_selected_last']}))


if __name__ == '__main__':
    main()
