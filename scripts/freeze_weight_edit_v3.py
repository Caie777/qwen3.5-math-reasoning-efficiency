"""V3: enlarge the audited GSM8K Train holdout without reading generation archives."""
from collections import Counter
from pathlib import Path

from scripts import freeze_weight_edit_v2 as prior
from scripts import weight_edit_assets as assets
from scripts import evaluate_thinking_sft as storage

ROOT = prior.OUTPUT.parent.parent / 'weight_editing_reproduction_v3'
COUNTS = {'on': 96, 'off': 48}


def freeze(root):
    v1, v2, v3, v5 = prior.v1, prior.v2, prior.v3, prior.v5
    rows = v1.source_rows(v1.default_assets(v1.OLD)[0])
    historic, _, _ = prior.base.exclusions(rows, v1.OLD)
    author, _ = prior.audited.audit(root/'author_cache', rows)
    old_ids = set().union(*(set(ids) for ids in assets.ORDERED_IDS[1].values()))
    candidate, _ = v5.source_json(prior.base.OUTPUT, prior.audited.ORIGINAL)
    old_ids.update(int(r['sample_id']) for r in candidate['samples'])
    assets.validate_frozen(1, prior.audited.OUTPUT)
    assets.validate_frozen(2, prior.OUTPUT)
    former = storage.read_json(prior.OUTPUT)
    union = historic | author | old_ids
    if v5.union_hash(union) != former['provenance']['union_excluded_ids_sha256']:
        raise ValueError('historical union must reproduce V2 audit')
    previous = {int(s['sample_id']) for mode in COUNTS for s in former[mode]}
    if len(previous)!=48 or union & previous:
        raise ValueError('V2 holdout identity mismatch')
    excluded = union | previous
    index = v3.CorpusIndex([v2.features(row['question']) for row in rows])
    groups, checks, selected = {}, {}, set()
    for mode, n in COUNTS.items():
        group, counts = [], Counter()
        for i in prior.base.rank(range(len(rows)), f'weight_editing_reproduction_v3/{mode}/3407/'):
            if i in excluded or i in selected:
                counts['excluded_id'] += 1
                continue
            row = rows[i]
            try:
                gold = v2.gt(row['answer']); v1.user_message(row['question'])
            except v1.Rejected:
                counts['invalid_row'] += 1
                continue
            if index.scan(i)['flagged_neighbors']:
                counts['exact_or_near_duplicate'] += 1
                continue
            group.append({'sample_id': str(i), **row, 'gt': gold})
            selected.add(i)
            if len(group)==n: break
        if len(group)!=n: raise ValueError('Insufficient fresh samples')
        groups[mode], checks[mode] = group, dict(counts)
    # Fixed, already executed V2 prompt rows: first four and eight On, first four Off.
    # Performance selection never reads any V3 questions.
    return dict(schema_version=1, dataset=former['dataset'], previous_v2_sha=assets.ORIGINAL_FROZEN[2],
                excluded_count=len(excluded), excluded_sha256=v5.union_hash(excluded), checks=checks,
                performance={m:former[m][:8] for m in COUNTS},
                limit='All auditable history through V2; unknown or paraphrased exposures not guaranteed absent.', **groups)


if __name__=='__main__':
    bundle=freeze(ROOT)
    storage.immutable_json(ROOT/'frozen.json',bundle)
    print({m:len(bundle[m]) for m in COUNTS},bundle['excluded_count'],storage.digest(bundle),flush=True)
