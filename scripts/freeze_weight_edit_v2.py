"""Freeze fresh disjoint On/Off V2 weight-editing samples; no tokenizer or model."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

if __package__:
    from . import freeze_weight_edit_audited as audited
else:
    import freeze_weight_edit_audited as audited

base = audited.base
v1, v2, v3, v5 = base.v1, base.v2, base.v3, base.v5
OUTPUT = v1.ROOT / 'outputs/weight_editing_reproduction_v2/frozen.json'
AUDITED_SHA = '5552fb406f9cf94e298ac183bcc6ef05f2f87065eeaf347306dfb84f57c5b844'
CACHE = v1.ROOT / 'outputs/weight_author_audit_sources'
SIZES = {'on': 32, 'off': 16}
DOMAINS = {split: f'weight_editing_reproduction_v2/{split}/3407/' for split in SIZES}


def freeze(old, cache):
    rows = v1.source_rows(v1.default_assets(old)[0])
    historical, provenance, prior = base.exclusions(rows, old)
    author, audit = audited.audit(cache, rows)
    authored_excluded = historical | author
    prior_plans = set()
    for label, path, expected, source_exclusions in (
        ('v1_candidate', base.OUTPUT, audited.ORIGINAL, historical),
        ('v1_audited', audited.OUTPUT, AUDITED_SHA, authored_excluded),
    ):
        plan, source = v5.source_json(path, expected)
        if plan['provenance']['union_excluded_ids_sha256'] != v5.union_hash(source_exclusions):
            raise ValueError(f'{label}: exclusion provenance mismatch')
        planned_ids, order = v5.verify_plan(plan, rows, base.COUNT, source_exclusions)
        subset = plan['samples_4096']
        lookup = {e['sample_id']: e for e in plan['samples']}
        ordered_subset = [e['sample_id'] for e in subset]
        if (len(ordered_subset) != base.COUNT_4096 or len(set(ordered_subset)) != base.COUNT_4096
                or any(lookup.get(e['sample_id']) != e for e in subset)
                or plan['selection']['ordered_ids_4096'] != ordered_subset
                or plan['selection']['ordered_samples_4096_sha256'] != v1.sha(v1.encode_json(subset))):
            raise ValueError(f'{label}: invalid prior 4096 subset')
        prior_plans |= planned_ids
        provenance[label] = {**source, 'ordered_ids': order, 'ordered_ids_4096': ordered_subset}
    excluded = authored_excluded | prior_plans
    provenance.update(author_overlap_audit=audit, v1_plan_union_ids=len(prior_plans),
                      union_excluded_ids=len(excluded), union_excluded_ids_sha256=v5.union_hash(excluded),
                      weight_edit_audit_script_sha256=v1.sha(Path(audited.__file__).read_bytes()))

    index = v3.CorpusIndex([v2.features(row['question']) for row in rows])
    selected = set()
    accepted, rejected, groups, counters = {}, {}, {}, {}
    for split, count in SIZES.items():
        samples, rejections = [], Counter()
        for i in base.rank(range(len(rows)), DOMAINS[split]):
            if i in excluded:
                rejections['known_historical_author_or_v1_plan_id'] += 1
                continue
            if i in selected:
                rejections['already_selected_other_arm'] += 1
                continue
            row = rows[i]
            try:
                gold = v2.gt(row['answer'])
                v1.user_message(row['question'])
            except v1.Rejected as exc:
                rejections[f'data: {exc}'] += 1
                continue
            sid = str(i)
            scan = index.scan(i)
            if scan['flagged_neighbors']:
                rejections['exact_or_near_duplicate'] += 1
                rejected[sid] = scan
                continue
            samples.append({'sample_id': sid, **row, 'gt': gold})
            accepted[sid] = {'split': split, **scan}
            selected.add(i)
            if len(samples) == count:
                break
        if len(samples) != count:
            raise ValueError(f'insufficient eligible independent {split} rows')
        groups[split], counters[split] = samples, dict(rejections)
    return {
        'schema_version': 1,
        'dataset': prior['dataset'],
        'scope': 'Weight-editing reproduction V2; fresh official Train holdouts, not official Test.',
        'provenance': provenance,
        'selection': {'counts': SIZES, 'draw_order': list(SIZES), 'domains': DOMAINS,
                      'ordering': 'Ascending SHA-256(UTF-8 domain + row ID); first eligible rows per arm. On selected first.',
                      'ordered_ids': {split: [e['sample_id'] for e in items] for split, items in groups.items()},
                      'ordered_samples_sha256': {split: v1.sha(v1.encode_json(items)) for split, items in groups.items()},
                      'candidate_rejections_before_selected_last': counters, 'gt': prior['selection']['gt']},
        'duplicate_audit': {**{key: prior['duplicate_audit'][key] for key in ('exact', 'near', 'limits')},
                            'comparison_scope': 'Each scored candidate versus all other official Train rows, including earlier plans and both current groups.',
                            'accepted_by_id': accepted, 'rejected_by_id': rejected},
        **groups,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-project', type=Path, default=v1.OLD)
    parser.add_argument('--source-cache', type=Path, default=os.environ.get('WEIGHT_EDIT_AUTHOR_CACHE') or CACHE,
                        help='Pinned V1 audit files under astra/ and clc/ (or WEIGHT_EDIT_AUTHOR_CACHE).')
    parser.add_argument('--check', action='store_true', help='recompute and compare immutable artifact')
    args = parser.parse_args(argv)
    frozen = freeze(args.old_project, args.source_cache)
    payload = v1.encode_json(frozen)
    if args.check:
        if OUTPUT.read_bytes() != payload:
            raise ValueError('V2 freeze does not reproduce byte-for-byte')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as handle:
            handle.write(payload)
    print(json.dumps({'counts': frozen['selection']['counts'], 'sha256': v1.sha(payload),
                      'ordered_samples_sha256': frozen['selection']['ordered_samples_sha256'],
                      'union_excluded_ids': frozen['provenance']['union_excluded_ids']}))


if __name__ == '__main__':
    main()
