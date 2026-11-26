"""Freeze the author-audited variant from pinned public source files (offline, no model)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

if __package__:
    from . import freeze_weight_edit_v1 as base
else:
    import freeze_weight_edit_v1 as base

v1 = base.v1
OUTPUT = base.OUTPUT.with_name('frozen_audited.json')
ORIGINAL = '68bd18e0f8bb0061719bfe7559dbb247bdd797775157ff370118240369a0290d'
ROOTS = {
    'astra': 'https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/',
    'clc': 'https://raw.githubusercontent.com/zichuanxu/closing-the-loop/f0c8d2b9d542bb02a170f2794d2bb2a93c79e7d1/study/data/',
}
SHA256 = {
    'gsm8k_train.jsonl': '06d0dd560a908c2c2883bfb7d27ab55a87b213ff0d625f5cd734836aeac9a3e5',
    'splits.json': 'b88db2a521c2497ebce42559c264be7311d184693a2055559931f57255190ac1',
    'fresh_splits.json': 'b08197c17a5001caffa10957dddf253921f7b2bae312114dfa312828c5517274',
    'final_confirmation.csv': 'f3f4a1933ff7bcc3a9cc1e0ccf3dc7ce4e9c70ec4ef87052e6e20bc2cd96030f',
    'experiment_history.md': 'dfaec381b3832f3694bc2e203ad9cd08030dcd59f3b50a47e863780a0d029a0b',
    'fwd_4.json.claimed': '79ca5d87116d364b2ae915191d7edee7d95ca5e5758ec01b7dab4aa95fd87874',
    'transfer_probe_request.json': 'd940f18c3f2c2e530bb1f3b0b0e1a7391e675c802a68ddd1943b8d8c57847413',
    'extract.jsonl': '93edadd4a1022b0431e0d181d54759415b6925cfb5e2dcd12de8a1d242c1b54b',
    'dev.jsonl': '3731ef791edf1a692d374d54d07aaaff42fbb954936577ce5d456300564c56fb',
    'reserve.jsonl': '59e9d55244e68a2b7a2c7a23dfb28d0af12a5235938b334275ece3cbbb315e10',
    'screen.jsonl': 'c5b7547addefd6f98f400dca964a247ca72433db8efc376b8eab84d36ddf7d0e',
    'gsm8k_test.jsonl': '5a5295417264fd21faff9df34c6cb04afdfb40f407c9618b10c2224c3190fe41',
}
TRAIN_ID = re.compile(r'\bgsm8k_train_(\d+)\b')
CHAT_USER = re.compile(r'<\|im_start\|>user\s*(.*?)<\|im_end\|>', re.S)


def audit(cache, rows):
    original = base.OUTPUT.read_bytes()
    if v1.sha(original) != ORIGINAL:
        raise ValueError('original frozen candidate identity mismatch')
    candidate = {int(r['sample_id']) for r in json.loads(original)['samples']}
    norm = v1.normalized_question
    stem_to_ids = defaultdict(set)
    for i, row in enumerate(rows):
        stem_to_ids[norm(row['question'])].add(i)
    excluded, sources = set(), []

    def read(label, rel):
        path = Path(rel).name
        data = (cache / label / path).read_bytes()
        if v1.sha(data) != SHA256[path]:
            raise ValueError(f'pinned public source hash mismatch: {label}/{path}')
        return data

    def record(label, rel, ids, role, *, exclude=True, **extra):
        if not ids <= set(range(len(rows))):
            raise ValueError(f'out-of-range official Train IDs in {rel}')
        if exclude:
            excluded.update(ids)
        sources.append({'method': label, 'url': ROOTS[label] + rel, 'sha256': SHA256[Path(rel).name],
                        'role': role, 'excluded': exclude, 'mapped_train_ids': len(ids),
                        'original_candidate_overlap_ids': sorted(ids & candidate), **extra})

    def stems(items):
        return set().union(*(stem_to_ids.get(norm(item), set()) for item in items))

    def verify_train_rows(items):
        ids = set()
        for item in items:
            match = TRAIN_ID.fullmatch(item['id'])
            if match:
                i = int(match.group(1))
                if not (0 <= i < len(rows)) or norm(item['problem']) != norm(rows[i]['question']):
                    raise ValueError(f'public Train ID/stem mismatch: {item["id"]}')
                ids.add(i)
        return ids

    pool_path = 'practice/gsm8k_train.jsonl'
    pool_rows = [json.loads(line) for line in read('astra', pool_path).splitlines()]
    pool_ids = verify_train_rows(pool_rows)
    if len(pool_ids) != 7469:
        raise ValueError('Astra availability pool count mismatch')
    record('astra', pool_path, pool_ids, 'Availability pool only: do not exclude wholesale.', exclude=False)
    notes = 'runs/p50c/work_notes/'
    for name, role in (
        ('splits.json', 'Designated diagnostic, validation and dose-response splits; conservatively all listed.'),
        ('fresh_splits.json', 'Designated fresh validation and final split IDs.'),
        ('final_confirmation.csv', 'Realized original/edited confirmation rows.'),
        ('experiment_history.md', 'Explicit Train IDs in published experiment history (includes requests).'),
    ):
        rel = notes + name
        text = read('astra', rel).decode()
        if name.endswith('.csv'):
            values = [row['id'] for row in csv.DictReader(io.StringIO(text))]
            ids = {int(m.group(1)) for item in values if (m := TRAIN_ID.fullmatch(item))}
        else:
            ids = {int(i) for i in TRAIN_ID.findall(text)}
        if not ids <= pool_ids:
            raise ValueError(f'Astra source IDs not in validated practice map: {name}')
        record('astra', rel, ids, role)
    for rel, role in (
        ('runs/p50c/requests/fwd_4.json.claimed', 'Four matched productive/repetitive contexts used for direction/column selection; published prompt text.'),
        (notes + 'transfer_probe_request.json', 'Published transfer probe text; conservatively exclude exact Train stems.'),
    ):
        contexts = json.loads(read('astra', rel))['texts']
        questions = {norm(q) for c in contexts for q in CHAT_USER.findall(c)}
        record('astra', rel, stems(questions), role, published_unique_user_stems=len(questions),
               public_stems_without_exact_train_match=sum(q not in stem_to_ids for q in questions))

    for name, role in (
        ('extract.jsonl', 'Direction/activation extraction practice.'),
        ('dev.jsonl', 'Designated development/selection split; excluded conservatively.'),
        ('reserve.jsonl', 'Designated reserve split; excluded conservatively, row-level realization not inferred.'),
        ('screen.jsonl', 'Published screen split.'),
        ('gsm8k_test.jsonl', 'Published GSM8K Test check for exact cross-split Train text; not used as holdout source.'),
    ):
        items = [json.loads(line) for line in read('clc', name).splitlines()]
        ids = verify_train_rows(items) | stems([row['problem'] for row in items])
        record('clc', name, ids, role, checked_rows=len(items))
    return excluded, {
        'original_candidate_sha256': ORIGINAL, 'sources': sources,
        'unique_excluded_author_train_ids': len(excluded),
        'original_candidate_overlap_ids_excluding_availability_only': sorted(excluded & candidate),
        'exclusion_rule': 'Exact official Train ID verified against pinned public mapping, or exact question stem after NFKC/casefold/whitespace normalization. Includes designated splits conservatively; no wholesale availability exclusion.',
        'limits': ['Not proof of author-practice independence: Astra had the full availability pool; unpublished usage and paraphrased prompt origins are not established.',
                   'Not a complete reconstruction of all raw author requests or all possible third-party corpora.',
                   'Exclusion of a designated split does not establish that all its rows were actually decoded.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-cache', type=Path, required=True, help='Group pinned files by astra/ and clc/, filenames as in source URLs.')
    parser.add_argument('--old-project', type=Path, default=v1.OLD)
    parser.add_argument('--check', action='store_true')
    ns = parser.parse_args()
    result = base.freeze(ns.old_project, author_audit=lambda rows: audit(ns.source_cache, rows))
    result['scope'] = 'Weight-editing holdout screened against known public author-used or designated sets; not official Test.'
    blob = v1.encode_json(result)
    if ns.check:
        if OUTPUT.read_bytes() != blob:
            raise ValueError('audited freeze byte mismatch')
    else:
        with OUTPUT.open('xb') as handle:
            handle.write(blob)
    print(json.dumps({'sha256': v1.sha(blob), 'selection': result['selection'],
                      'author_audit': result['provenance']['author_overlap_audit']}))


if __name__ == '__main__':
    main()
