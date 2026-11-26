"""Freeze V5 exploration; stage64 is available only through the approved stage16 gate."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import freeze_thinking_v4 as v4
else:
    import freeze_thinking_v4 as v4

v3, v2, v1 = v4.v3, v4.v2, v4.v1
OUTPUT = v1.OUTPUTS / 'thinking_final_submission_v5'
GATE = OUTPUT / 'stage16/gate.json'
V4_SHA = 'd5f5a20fc41c9174bdacaa02f6fc54d8af2da8590e3ae4648b871bd473166ff6'
STAGE16_SHA = '6752c51ba9631d6d2c70277d902cf403892f2ee5d789582a7e013c88c2440c1d'


def source_json(path, expected_sha=None):
    blob = path.read_bytes()
    digest = v1.sha(blob)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f'artifact SHA-256 mismatch: {path}')
    return json.loads(blob), {'path': v1.output_provenance(path), 'sha256': digest}


def require_advance(path):
    try:
        gate, source = source_json(path)
    except (OSError, ValueError) as exc:
        raise ValueError('stage64 blocked: unreadable stage16 gate.json') from exc
    if not isinstance(gate, dict) or gate.get('advance') is not True:
        raise ValueError('stage64 blocked: stage16 gate requires boolean advance=true')
    return source


def verify_plan(data, rows, count, excluded):
    samples = data['samples']
    ids = [sample['sample_id'] for sample in samples]
    index = {int(i) for i in ids}
    if (len(ids) != count or len(index) != count or ids != data['selection']['ordered_ids']
            or data['selection']['ordered_samples_sha256'] != v1.sha(v1.encode_json(samples))
            or data['dataset']['parquet_sha256'] != v1.TRAIN_SHA or index & excluded
            or not all(0 <= i < len(rows) for i in index)):
        raise ValueError('prior frozen plan has invalid rows, overlap, or identity')
    for sample in samples:
        row = rows[int(sample['sample_id'])]
        if ({key: sample[key] for key in ('question', 'answer')} != row
                or sample['gt'] != v2.gt(row['answer'])):
            raise ValueError(f"prior frozen sample is not an official row: {sample['sample_id']}")
    return index, ids


def union_hash(ids):
    return v1.sha(v1.encode_json(sorted(ids)))


def freeze(old, stage):
    if stage not in (16, 64):
        raise ValueError('unknown V5 stage')
    # Fail before reading the dataset or attempting to select a stage64 row.
    gate = require_advance(GATE) if stage == 64 else None
    parquet, _ = v1.default_assets(old)
    rows = v1.source_rows(parquet)
    excluded, provenance = v3.isolation(rows, old)
    previous = None
    for name, path, digest, count in (('v3', v3.OUTPUT, v4.V3_SHA, v3.COUNT),
                                      ('v4', v4.OUTPUT, V4_SHA, v4.COUNT)):
        data, source = source_json(path, digest)
        if data['provenance']['union_excluded_ids_sha256'] != union_hash(excluded):
            raise ValueError(f'{name} inherited exclusions mismatch')
        ids, order = verify_plan(data, rows, count, excluded)
        excluded |= ids
        provenance[f'{name}_frozen'] = {**source, 'ordered_ids': order}
        previous = data
    if stage == 64:
        exploration, source = source_json(OUTPUT / 'stage16/frozen.json', STAGE16_SHA)
        if (exploration['selection']['domain'] != draw_domain(16)
                or exploration['provenance']['union_excluded_ids_sha256'] != union_hash(excluded)):
            raise ValueError('stage16 frozen isolation or domain mismatch')
        ids, order = verify_plan(exploration, rows, 16, excluded)
        excluded |= ids
        provenance['stage16_frozen'] = {**source, 'ordered_ids': order}
        provenance['stage16_gate'] = {**gate, 'advance': True}
    provenance.update(union_excluded_ids=len(excluded), union_excluded_ids_sha256=union_hash(excluded),
                      v3_freeze_script_sha256=v1.sha(Path(v3.__file__).read_bytes()),
                      v4_freeze_script_sha256=v1.sha(Path(v4.__file__).read_bytes()))

    index = v3.CorpusIndex([v2.features(row['question']) for row in rows])
    domain = draw_domain(stage)
    ordering = sorted(range(len(rows)), key=lambda i: v1.sha(f'{domain}{i}'.encode()))
    samples, accepted, rejected, counts = [], {}, {}, Counter()
    for i in ordering:
        if i in excluded:
            counts['known_historical_prior_version_or_stage_id'] += 1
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
        if len(samples) == stage:
            break
    if len(samples) != stage:
        raise ValueError(f'insufficient independent V5 stage{stage} candidates')
    audit_rules = {key: previous['duplicate_audit'][key] for key in ('exact', 'near', 'limits')}
    return {
        'schema_version': 1,
        'dataset': previous['dataset'],
        'scope': f'Independent V5 stage{stage} holdout from official Train, not official Test.',
        'provenance': provenance,
        'selection': {'count': stage, 'ordering': f'first {stage} eligible by ascending SHA-256(UTF-8 domain + row ID)',
                      'domain': domain, 'ordered_ids': [e['sample_id'] for e in samples],
                      'ordered_samples_sha256': v1.sha(v1.encode_json(samples)),
                      'gt': previous['selection']['gt'],
                      'candidate_rejections_before_selected_last': dict(counts)},
        'duplicate_audit': {
            **audit_rules,
            'comparison_scope': 'Each scored candidate versus all other official Train rows, including all excluded stages and versions.',
            'accepted_by_id': accepted, 'rejected_by_id': rejected,
        },
        'samples': samples,
    }


def draw_domain(stage):
    return f'thinking_final_submission_v5/stage{stage}/independent/3407/'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, choices=(16, 64), default=16)
    parser.add_argument('--old-project', type=Path, default=v1.OLD)
    parser.add_argument('--check', action='store_true', help='recompute and compare immutable artifact')
    args = parser.parse_args(argv)
    try:
        frozen = freeze(args.old_project, args.stage)
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')
    path = OUTPUT / f'stage{args.stage}/frozen.json'
    payload = v1.encode_json(frozen)
    if args.check:
        if path.read_bytes() != payload:
            raise ValueError(f'stage{args.stage} freeze does not reproduce byte-for-byte')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(payload)
    print(json.dumps({'count': len(frozen['samples']), 'sha256': v1.sha(payload),
                      'ordered_samples_sha256': frozen['selection']['ordered_samples_sha256'],
                      'rejections': frozen['selection']['candidate_rejections_before_selected_last']}))


if __name__ == '__main__':
    main()
