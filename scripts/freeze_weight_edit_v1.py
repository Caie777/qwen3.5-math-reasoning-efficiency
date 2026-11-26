"""Freeze the independent weight-editing GSM8K Train holdout; never load a model."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import freeze_thinking_v5 as v5
else:
    import freeze_thinking_v5 as v5

v4, v3, v2, v1 = v5.v4, v5.v3, v5.v2, v5.v1
OUTPUT = v1.ROOT / 'outputs/weight_editing_reproduction_v1/frozen.json'
DOMAIN = 'weight_editing_reproduction_v1/holdout32/3407/'
DOMAIN_4096 = 'weight_editing_reproduction_v1/subset4096/3407/'
V5_STAGE64_SHA = 'bea24dc2e4dfefbe7dd1ea4fb102436a42672cc1b2804f94f63bd2b1c46d58b5'
COUNT, COUNT_4096 = 32, 16


def rank(ids, domain):
    return sorted(ids, key=lambda i: v1.sha(f'{domain}{i}'.encode()))


def exclusions(rows, old):
    excluded, provenance = v3.isolation(rows, old)
    prior = None
    sources = [
        ('v3_frozen', v3.OUTPUT, v4.V3_SHA, v3.COUNT),
        ('v4_frozen', v4.OUTPUT, v5.V4_SHA, v4.COUNT),
        ('v5_stage16_frozen', v5.OUTPUT / 'stage16/frozen.json', v5.STAGE16_SHA, 16),
        ('v5_stage64_frozen', v5.OUTPUT / 'stage64/frozen.json', V5_STAGE64_SHA, 64),
    ]
    for label, path, expected, count in sources:
        prior, src = v5.source_json(path, expected)
        if prior['provenance']['union_excluded_ids_sha256'] != v5.union_hash(excluded):
            raise ValueError(f'{label}: historical exclusion chain mismatch')
        ids, ordered = v5.verify_plan(prior, rows, count, excluded)
        provenance[label] = {**src, 'ordered_ids': ordered}
        if label.startswith('v5_'):
            config, cfg_src = v5.source_json(path.parent / 'configuration.json')
            report, report_src = v5.source_json(path.parent / 'paired_results.json')
            smoke, smoke_src = v5.source_json(path.parent / 'smoke.json')
            actual = [row['sample_id'] for row in report['pairs']]
            if (config['sample_ids'] != ordered or config['hashes']['frozen']['frozen.json'] != expected
                    or report['configuration_sha256'] != cfg_src['sha256'] or report['configuration'] != config
                    or report['stage_n'] != count or actual != ordered
                    or smoke['sample_ids'] != ordered[:2] or smoke['run_id'] != report['run_id']):
                raise ValueError(f'{label}: V5 configured, smoke, or executed IDs mismatch')
            provenance[label]['execution_binding'] = {
                'configuration': cfg_src, 'paired_results': report_src, 'smoke': smoke_src,
                'observed_ordered_ids': actual,
            }
        excluded |= ids
    provenance.update(union_excluded_ids=len(excluded), union_excluded_ids_sha256=v5.union_hash(excluded),
                      exclusion_and_audit_scripts_sha256={
                          Path(m.__file__).name: v1.sha(Path(m.__file__).read_bytes())
                          for m in (v1, v2, v3, v4, v5)})
    return excluded, provenance, prior


def freeze(old, *, author_audit=None):
    parquet, _ = v1.default_assets(old)
    rows = v1.source_rows(parquet)
    excluded, provenance, prior = exclusions(rows, old)
    if author_audit is not None:
        author_ids, audit = author_audit(rows)
        excluded |= author_ids
        provenance.update(author_overlap_audit=audit, union_excluded_ids=len(excluded),
                          union_excluded_ids_sha256=v5.union_hash(excluded))
    index = v3.CorpusIndex([v2.features(row['question']) for row in rows])
    samples, accepted, rejected, counters = [], {}, {}, Counter()
    for i in rank(range(len(rows)), DOMAIN):
        if i in excluded:
            counters['known_historical_or_prior_plan_id'] += 1
            continue
        row = rows[i]
        try:
            gold = v2.gt(row['answer'])
            v1.user_message(row['question'])
        except v1.Rejected as exc:
            counters[f'data: {exc}'] += 1
            continue
        sid = str(i)
        scan = index.scan(i)
        if scan['flagged_neighbors']:
            counters['exact_or_near_duplicate'] += 1
            rejected[sid] = scan
            continue
        samples.append({'sample_id': sid, **row, 'gt': gold})
        accepted[sid] = scan
        if len(samples) == COUNT:
            break
    if len(samples) != COUNT:
        raise ValueError('insufficient independent weight-editing holdout rows')
    id_to_sample = {e['sample_id']: e for e in samples}
    ids_4096 = rank(id_to_sample, DOMAIN_4096)[:COUNT_4096]
    subset = [id_to_sample[sid] for sid in ids_4096]
    return {
        'schema_version': 1,
        'dataset': prior['dataset'],
        'scope': 'Independent official GSM8K Train holdout for the weight-editing reproduction, not official Test.',
        'provenance': provenance,
        'selection': {'count': COUNT, 'count_4096': COUNT_4096, 'domain': DOMAIN,
                      'domain_4096': DOMAIN_4096,
                      'ordering': 'Ascending SHA-256(UTF-8 domain + row ID); first 32 eligible Train rows.',
                      'ordering_4096': 'Ascending SHA-256(UTF-8 domain_4096 + row ID) over those 32; first 16, independent of outcomes.',
                      'ordered_ids': list(id_to_sample), 'ordered_ids_4096': ids_4096,
                      'ordered_samples_sha256': v1.sha(v1.encode_json(samples)),
                      'ordered_samples_4096_sha256': v1.sha(v1.encode_json(subset)),
                      'candidate_rejections_before_selected_last': dict(counters),
                      'gt': prior['selection']['gt']},
        'duplicate_audit': {**{key: prior['duplicate_audit'][key] for key in ('exact', 'near', 'limits')},
                            'comparison_scope': 'Scored candidates versus all other official Train rows, including all prior plans and the current 32.',
                            'accepted_by_id': accepted, 'rejected_by_id': rejected},
        'samples': samples,
        'samples_4096': subset,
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
            raise ValueError('weight-editing freeze does not reproduce byte-for-byte')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as handle:
            handle.write(payload)
    selection = frozen['selection']
    print(json.dumps({'count': selection['count'], 'count_4096': selection['count_4096'],
                      'sha256': v1.sha(payload), 'ordered_samples_sha256': selection['ordered_samples_sha256'],
                      'ordered_samples_4096_sha256': selection['ordered_samples_4096_sha256'],
                      'rejections': selection['candidate_rejections_before_selected_last']}))


if __name__ == '__main__':
    main()
