"""Freeze the independent V2 termination pilot: read-only sources, no model or tokenizer."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from decimal import Decimal
from difflib import SequenceMatcher
from pathlib import Path

if __package__:
    from . import prepare_thinking_sft as v1
else:
    import prepare_thinking_sft as v1

OUTPUT = v1.OUTPUTS / 'thinking_termination_intervention_v2/frozen.json'
V1_SHA = '94edcdacf90d35c7f057c7b66221fd757650094f9353302967c5df69970f9a99'
DOMAIN = 'thinking_termination_intervention_v2/independent/3407/'
COUNT = 16
LEX = .80
GRAM = .65
SEQ = .90
SEQ_GATE = .45
DIGITS = re.compile(r'[0-9]+(?:[.,][0-9]+)*')
WORDS = re.compile(r'[^\W_]+', re.UNICODE)
METRICS = ('token_set_jaccard', 'trigram_set_jaccard', 'sequence_ratio')


def gt(answer):
    _, text = v1.split_answer(answer)
    value = Decimal(text)
    if value == 0:
        return '0'
    result = format(value, 'f')
    return result.rstrip('0').rstrip('.') if '.' in result else result


def features(question):
    normalized = v1.normalized_question(question)
    # Dropping punctuation and masking numbers additionally catches simple re-instantiations.
    masked = DIGITS.sub(' zznumtoken ', normalized)
    words = tuple(WORDS.findall(masked))
    return normalized, words, set(words), set(zip(words, words[1:], words[2:]))


def jaccard(a, b):
    intersect = len(a & b)
    return intersect / (len(a) + len(b) - intersect) if intersect else 0.0


def near_scan(i, corpus):
    """Score one candidate against every other row, not just withheld sets."""
    stem, words, tokens, trigrams = corpus[i]
    maxima = {key: {'score': 0.0, 'other_id': None} for key in METRICS}
    witness, count = None, 0
    matcher = SequenceMatcher(autojunk=False)
    matcher.set_seq2(words)
    for j, (other, other_words, other_tokens, other_trigrams) in enumerate(corpus):
        if i == j:
            continue
        lex, gram = jaccard(tokens, other_tokens), jaccard(trigrams, other_trigrams)
        sequence = 0.0
        if lex >= SEQ_GATE:
            matcher.set_seq1(other_words)
            sequence = matcher.ratio()
        scores = dict(zip(METRICS, (lex, gram, sequence), strict=True))
        for key, score in scores.items():
            if score > maxima[key]['score']:
                maxima[key] = {'score': score, 'other_id': str(j)}
        rules = []
        if stem == other:
            rules.append('normalized_exact')
        if words == other_words:
            rules.append('number_masked_token_exact')
        rules.extend(key for key, threshold in zip(METRICS, (LEX, GRAM, SEQ), strict=True)
                     if scores[key] >= threshold)
        if rules:
            count += 1
            if witness is None:
                witness = {'other_id': str(j), 'rules': rules, 'scores': scores}
    return {'comparisons': len(corpus) - 1, 'flagged_neighbors': count,
            'first_flagged_neighbor': witness, 'maxima': maxima}


def isolation(rows, old):
    historical, sources = v1.exclusions(v1.ROOT, old, rows)

    def load(relative):
        blob = (v1.OUTPUTS / Path(relative).relative_to('outputs')).read_bytes()
        record = {'path': relative, 'sha256': v1.sha(blob)}
        return json.loads(blob), record

    dataset, sft = load('outputs/thinking_sft_minimal_v1/data.json')
    if sft['sha256'] != V1_SHA or {k: len(v) for k, v in dataset.items()} != v1.SIZES:
        raise ValueError('V1 SFT data identity mismatch')
    sft_ids = {}
    for split, entries in dataset.items():
        sft_ids[split] = [str(row['sample_id']) for row in entries]
        for row, sample_id in zip(entries, sft_ids[split], strict=True):
            if {k: row[k] for k in ('question', 'answer')} != rows[int(sample_id)]:
                raise ValueError(f'V1 SFT official row mismatch: {sample_id}')
    all_sft = {int(i) for values in sft_ids.values() for i in values}
    if len(all_sft) != sum(v1.SIZES.values()):
        raise ValueError('V1 SFT IDs are not disjoint')
    sft['ids_by_split'] = sft_ids

    directory = 'outputs/thinking_termination_intervention_v1'
    config, config_src = load(f'{directory}/configuration.json')
    review, review_src = load(f'{directory}/prefix_review.json')
    result, result_src = load(f'{directory}/paired_results.json')
    ids = [str(i) for i in config['sample_ids']]
    if (len(set(ids)) != 8 or ids != [str(e['sample_id']) for e in review['records']]
            or ids != [str(e['sample_id']) for e in result['rows']]
            or not {int(i) for i in ids} <= all_sft
            or config['historical_file_hashes']['data']['data.json'] != V1_SHA):
        raise ValueError('V1 intervention source/sample identity mismatch')
    for record in (config_src, review_src, result_src):
        record['ordered_ids'] = ids
    pool = historical | all_sft | {int(i) for i in ids}
    return pool, {'historical_excluded_ids': len(historical), 'historical_sources': sources,
                  'v1_sft': sft, 'v1_intervention': [config_src, review_src, result_src],
                  'union_excluded_ids': len(pool), 'union_excluded_ids_sha256': v1.sha(v1.encode_json(sorted(pool)))}


def freeze(old):
    parquet, _ = v1.default_assets(old)
    rows = v1.source_rows(parquet)
    excluded, provenance = isolation(rows, old)
    corpus = [features(row['question']) for row in rows]
    ordering = sorted(range(len(rows)), key=lambda i: v1.sha(f'{DOMAIN}{i}'.encode()))
    rejected, rejection_counts, samples, audit = {}, Counter(), [], {}
    for i in ordering:
        sid = str(i)
        if i in excluded:
            rejection_counts['known_historical_or_v1_id'] += 1
            continue
        try:
            answer = gt(rows[i]['answer'])
            v1.user_message(rows[i]['question'])  # Validate nonempty/reserved delimiters only.
        except v1.Rejected as exc:
            rejection_counts[f'data: {exc}'] += 1
            continue
        scan = near_scan(i, corpus)
        if scan['flagged_neighbors']:
            rejection_counts['exact_or_near_duplicate'] += 1
            rejected[sid] = scan
            continue
        samples.append({'sample_id': sid, **rows[i], 'gt': answer})
        audit[sid] = scan
        if len(samples) == COUNT:
            break
    if len(samples) != COUNT:
        raise ValueError('insufficient independent samples')
    return {
        'schema_version': 1,
        'dataset': {'repo': 'openai/gsm8k', 'config': 'main', 'split': 'train',
                    'revision': v1.DATA_REVISION, 'parquet_sha256': v1.TRAIN_SHA, 'row_count': len(rows),
                    'sample_id': 'zero-based upstream natural Train row index serialized as a string'},
        'scope': 'Independent V2 termination pilot holdout from official Train, not the official Test benchmark.',
        'provenance': {**provenance, 'historical_isolation_script_sha256': v1.sha(Path(v1.__file__).read_bytes())},
        'selection': {'count': COUNT, 'ordering': 'first 16 eligible by ascending SHA-256(UTF-8 domain + row ID)',
                      'domain': DOMAIN, 'ordered_ids': [x['sample_id'] for x in samples],
                      'ordered_samples_sha256': v1.sha(v1.encode_json(samples)),
                      'gt': 'Unique final #### scalar; Decimal fixed-point, no grouping commas or redundant trailing zeros, signed zeros become 0.',
                      'candidate_rejections_before_selected_last': dict(rejection_counts)},
        'duplicate_audit': {
            'comparison_scope': 'Every scored candidate versus all other official Train rows, including V1, historical exclusions and other V2 selections.',
            'exact': 'NFKC, casefold and collapse whitespace; also exact normalized token sequence after number masking.',
            'near': {'tokenize': 'Replace digit sequences (with comma or decimal separators) by a constant; keep Unicode word tokens only.',
                     'rules_any_gte': dict(zip(METRICS, (LEX, GRAM, SEQ), strict=True)),
                     'sequence_method': 'difflib.SequenceMatcher on ordered normalized tokens, autojunk=False; applied when token-set Jaccard >= gate.',
                     'sequence_jaccard_gate': SEQ_GATE},
            'accepted_by_id': audit, 'rejected_by_id': rejected,
            'limits': ['Lexical heuristics can miss paraphrases, renaming with high replacement, or semantic equivalents; false positives are possible.',
                       'Train-only: official Test, pretraining exposure, undocumented historical samples, and aliases outside local records are not audited.',
                       'Selection is not conditioned on generation outcomes or training annotation quality.'],
        },
        'samples': samples,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-project', type=Path, default=v1.OLD)
    parser.add_argument('--check', action='store_true', help='only verify byte-for-byte equality with existing freeze')
    args = parser.parse_args(argv)
    frozen = freeze(args.old_project)
    payload = v1.encode_json(frozen)
    if args.check:
        if OUTPUT.read_bytes() != payload:
            raise ValueError('V2 freeze does not reproduce byte-for-byte')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as handle:
            handle.write(payload)
    print(json.dumps({'sha256': v1.sha(payload), 'samples': frozen['selection']['ordered_ids'],
                      'rejections': frozen['selection']['candidate_rejections_before_selected_last']}))


if __name__ == '__main__':
    main()
