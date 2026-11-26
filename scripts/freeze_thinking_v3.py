"""Freeze the V3 independent GSM8K Train holdout without loading a model or tokenizer."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from . import freeze_thinking_v2 as v2
else:
    import freeze_thinking_v2 as v2

v1 = v2.v1
OUTPUT = v1.OUTPUTS / 'thinking_termination_intervention_v3/frozen.json'
V2_SHA = '5576055addde9287309b01595e666871071e963a94d50753721e0360eb265956'
DOMAIN = 'thinking_termination_intervention_v3/independent/3407/'
COUNT = 128


class CorpusIndex:
    """Keep V2 scoring/thresholds; prune only pairs that cannot register a score."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.words = defaultdict(set)
        self.exact_stems = defaultdict(set)
        self.exact_sequences = defaultdict(set)
        for i, (stem, sequence, tokens, _) in enumerate(corpus):
            self.exact_stems[stem].add(i)
            self.exact_sequences[sequence].add(i)
            for token in tokens:
                self.words[token].add(i)

    def scan(self, i):
        stem, sequence, tokens, _ = self.corpus[i]
        ids = set().union(self.exact_stems[stem], self.exact_sequences[sequence],
                          *(self.words[token] for token in tokens))
        # Original order maintains the V2 tie-breaker for witness/max IDs.
        ordered = sorted(ids)
        scan = v2.near_scan(ordered.index(i), [self.corpus[j] for j in ordered])
        for item in [scan['first_flagged_neighbor'], *scan['maxima'].values()]:
            if item is not None and item['other_id'] is not None:
                item['other_id'] = str(ordered[int(item['other_id'])])
        scan['scored_comparisons'] = scan['comparisons']
        scan['comparisons'] = len(self.corpus) - 1
        scan['zero_intersection_pairs_pruned'] = scan['comparisons'] - scan['scored_comparisons']
        return scan


def isolation(rows, old):
    pool, provenance = v2.isolation(rows, old)

    def load(path):
        blob = path.read_bytes()
        return json.loads(blob), {'path': v1.output_provenance(path), 'sha256': v1.sha(blob)}

    frozen, frozen_source = load(v2.OUTPUT)
    if frozen_source['sha256'] != V2_SHA or frozen['dataset']['parquet_sha256'] != v1.TRAIN_SHA:
        raise ValueError('V2 frozen artifact identity mismatch')
    ids = [e['sample_id'] for e in frozen['samples']]
    excluded = {int(sid) for sid in ids}
    if len(excluded) != v2.COUNT or ids != frozen['selection']['ordered_ids'] or (pool & excluded):
        raise ValueError('V2 frozen ID plan mismatch')
    for e in frozen['samples']:
        if ({key: e[key] for key in ('question', 'answer')} != rows[int(e['sample_id'])]
                or e['gt'] != v2.gt(e['answer'])):
            raise ValueError('V2 frozen sample payload mismatch')
    cfg, cfg_source = load(v2.OUTPUT.parent / 'configuration.json')
    report, report_source = load(v2.OUTPUT.parent / 'paired_results.json')
    observed = [e['sample_id'] for e in report['pairs']]
    if (cfg['sample_ids'] != ids or report['configuration'] != cfg
            or report['configuration_sha256'] != cfg_source['sha256']
            or observed != ids[:len(observed)]):
        raise ValueError('V2 configured/reported IDs do not match frozen plan')
    frozen_source['ordered_ids'] = ids
    cfg_source['ordered_ids'] = ids
    report_source['observed_ordered_ids'] = observed
    union = pool | excluded
    provenance.update(v2_frozen=frozen_source, v2_configured=cfg_source, v2_observed=report_source,
                      union_excluded_ids=len(union), union_excluded_ids_sha256=v1.sha(v1.encode_json(sorted(union))),
                      historical_isolation_script_sha256=v1.sha(Path(v1.__file__).read_bytes()),
                      v2_freeze_script_sha256=v1.sha(Path(v2.__file__).read_bytes()))
    return union, provenance


def freeze(old):
    parquet, _ = v1.default_assets(old)
    rows = v1.source_rows(parquet)
    excluded, provenance = isolation(rows, old)
    index = CorpusIndex([v2.features(row['question']) for row in rows])
    ordering = sorted(range(len(rows)), key=lambda i: v1.sha(f'{DOMAIN}{i}'.encode()))
    rejections, accepted, rejected, samples = Counter(), {}, {}, []
    for i in ordering:
        if i in excluded:
            rejections['known_historical_v1_or_v2_id'] += 1
            continue
        row = rows[i]
        try:
            gold = v2.gt(row['answer'])
            v1.user_message(row['question'])  # Text guard only; no tokenizer or model.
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
        accepted[sid] = scan
        if len(samples) == COUNT:
            break
    if len(samples) != COUNT:
        raise ValueError('insufficient independent V3 candidates')
    return {
        'schema_version': 1,
        'dataset': {'repo': 'openai/gsm8k', 'config': 'main', 'split': 'train',
                    'revision': v1.DATA_REVISION, 'parquet_sha256': v1.TRAIN_SHA, 'row_count': len(rows),
                    'sample_id': 'zero-based upstream natural Train row index serialized as a string'},
        'scope': 'Independent V3 termination intervention holdout from official Train, not the official Test benchmark.',
        'provenance': provenance,
        'selection': {'count': COUNT, 'ordering': 'first 128 eligible by ascending SHA-256(UTF-8 domain + row ID)',
                      'domain': DOMAIN, 'ordered_ids': [x['sample_id'] for x in samples],
                      'ordered_samples_sha256': v1.sha(v1.encode_json(samples)),
                      'gt': 'Unique final #### scalar; Decimal fixed-point, no grouping commas or redundant trailing zeros, signed zeros become 0.',
                      'candidate_rejections_before_selected_last': dict(rejections)},
        'duplicate_audit': {
            'comparison_scope': 'Every scored candidate versus all other official Train rows, including historical exclusions and V3 selections; no whole-corpus all-pairs pass.',
            'exact': 'NFKC, casefold and collapse whitespace; also exact normalized token sequence after number masking.',
            'near': {'tokenize': 'V2 digit masking and Unicode word tokens.',
                     'rules_any_gte': dict(zip(v2.METRICS, (v2.LEX, v2.GRAM, v2.SEQ), strict=True)),
                     'sequence_method': 'V2 difflib.SequenceMatcher on ordered normalized tokens, autojunk=False; applied when token-set Jaccard >= gate.',
                     'sequence_jaccard_gate': v2.SEQ_GATE,
                     'index_pruning': 'Exact stems and numbered-mask sequences retained; zero shared words imply zero Jaccards and fail the sequence gate, so unscored pairs cannot be flagged.'},
            'accepted_by_id': accepted, 'rejected_by_id': rejected,
            'limits': ['Heuristic lexical isolation cannot rule out paraphrases or semantic equivalents.',
                       'Official Test, pretraining exposure and undocumented history are not audited.',
                       'Selection does not depend on generation outcomes.'],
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
            raise ValueError('V3 freeze does not reproduce byte-for-byte')
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open('xb') as handle:
            handle.write(payload)
    print(json.dumps({'count': len(frozen['samples']), 'sha256': v1.sha(payload),
                      'ordered_samples_sha256': frozen['selection']['ordered_samples_sha256'],
                      'rejections': frozen['selection']['candidate_rejections_before_selected_last']}))


if __name__ == '__main__':
    main()
