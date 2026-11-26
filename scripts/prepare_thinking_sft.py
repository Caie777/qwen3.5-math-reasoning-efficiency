"""Freeze official GSM8K Train examples with the official local Qwen tokenizer only."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import os
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

if __package__:
    from . import evaluate_thinking_sft as paths
else:
    import evaluate_thinking_sft as paths

ROOT, OLD, OUTPUTS = paths.ROOT, paths.OLD, paths.OUTPUTS
OUTPUT = OUTPUTS / 'thinking_sft_minimal_v1'


def output_provenance(path):
    return str(Path('outputs') / path.relative_to(OUTPUTS))
MODEL_REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
DATA_REVISION = '740312add88f781978c0658806c59bc2815b9866'
TRAIN_SHA = 'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d'
TOKENIZER_HASHES = {
    'chat_template.jinja': '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80',
    'tokenizer.json': '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
    'tokenizer_config.json': '49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c',
}
CAP = 512
OPEN, CLOSE, EOS, PAD = 248068, 248069, 248046, 248044
IGNORE = -100
SIZES = {'train': 64, 'dev_on': 16, 'dev_off': 8}
PROMPT_SUFFIX = '\nPlease solve step by step and end with "#### <number>".'
DRAW_DOMAIN = 'thinking_sft_minimal_v1/3407/'
# Do not silently repair the official text: omit flagged training candidates instead.
TRAIN_PROSE_EXCLUSIONS = {
    270: 'Assumes a month is exactly four weeks without the question specifying it.',
    2463: 'Places departure on Saturday morning instead of Sunday morning.',
    2568: 'After removing calculator markup, the prose equation is missing the multiplier operand.',
    5887: 'Final explanation attributes the total to Ruby instead of Nina.',
    6352: 'Uses sticks per table as the unit in the calculation for stools.',
}
NUM = r'[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)'
FINAL = re.compile(r'####[ \t]+(' + NUM + r')[ \t]*')
CALC = re.compile(r'<<([^<>\n]+)>>')
FOLLOWING = re.compile(r'\s*\$?(' + NUM + r')(?![0-9,]|\.[0-9])')
RESERVED = re.compile(r'<\|[^>]*\|>|</?think>|</?tool_(?:call|response)>')
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class Rejected(ValueError):
    """This source row does not qualify for the frozen slice."""


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def encode_json(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True) + '\n').encode()


def normalized_question(question):
    return ' '.join(unicodedata.normalize('NFKC', question).casefold().split())


def number(text):
    if not re.fullmatch(NUM, text):
        raise Rejected('numeric syntax')
    return Fraction(text.replace(',', ''))


def arithmetic(source):
    """Parse a bounded whitelist; decimals use their lexical values, never floats."""
    source = source.strip()
    if len(source) > 128 or not re.fullmatch(r'[0-9.() +*/\-]+', source):
        raise Rejected('arithmetic syntax')
    try:
        tree = ast.parse(source, mode='eval')

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return number(ast.get_source_segment(source, node))
            if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                value = visit(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp) and type(node.op) in OPS:
                return OPS[type(node.op)](visit(node.left), visit(node.right))
            raise Rejected('arithmetic operator')

        return visit(tree.body)
    except (SyntaxError, ZeroDivisionError) as exc:
        raise Rejected('invalid arithmetic') from exc


def split_answer(answer):
    body, nl, final_line = answer.strip().rpartition('\n')
    match = FINAL.fullmatch(final_line)
    if not nl or not body.strip() or not match or answer.count('####') != 1:
        raise Rejected('final marker')
    return body.strip(), match.group(1).replace(',', '')


def verified_answer(answer):
    body, gold = split_answer(answer)
    matches = list(CALC.finditer(body))
    if not matches or any(mark in CALC.sub('', body) for mark in ('<<', '>>')):
        raise Rejected('missing or malformed arithmetic annotation')
    results = []
    for match in matches:
        calc, eq, result = match.group(1).partition('=')
        if not eq:
            raise Rejected('missing annotation result')
        result = number(result.strip())
        if arithmetic(calc) != result:
            raise Rejected('arithmetic mismatch')
        printed = FOLLOWING.match(body, match.end())
        if not printed or number(printed.group(1)) != result:
            raise Rejected('printed result mismatch')
        results.append(result)
    if results[-1] != number(gold):
        raise Rejected('last calculation disagrees with final')
    return CALC.sub('', body).strip(), gold, len(matches)


def default_assets(old):
    train = Path(f'datasets--openai--gsm8k/snapshots/{DATA_REVISION}/main/train-00000-of-00001.parquet')
    public_parquet = paths.hub_cache() / train
    old_parquet = old / '.cache/huggingface/hub' / train
    default_parquet = old_parquet if not public_parquet.is_file() and old_parquet.is_file() else public_parquet
    return paths.env_path('THINKING_TRAIN_PARQUET', default_parquet), paths.SNAPSHOT


def source_rows(path):
    if not path.is_file():
        raise FileNotFoundError(f'Frozen GSM8K Train parquet missing: {path}; set THINKING_TRAIN_PARQUET')
    from pyarrow.parquet import ParquetFile

    if sha(path.read_bytes()) != TRAIN_SHA:
        raise ValueError('official Train parquet SHA-256 mismatch')
    rows = ParquetFile(path).read(columns=['question', 'answer']).to_pylist()
    if len(rows) != 7473:
        raise ValueError('official Train parquet row count mismatch')
    return rows


def exclusions(root, old, rows):
    excluded, sources = set(), []

    def load(path):
        blob = path.read_bytes()
        return json.loads(blob), sha(blob)

    def add(path, digest, field, ids, *, logical_path=None):
        indices = {int(i) for i in ids}
        if not indices or not indices <= set(range(len(rows))):
            raise ValueError(f'invalid historical Train ID domain: {path}: {field}')
        excluded.update(indices)
        sources.append({'path': logical_path or os.path.relpath(path, root), 'field': field,
                        'unique_ids': len(indices), 'sha256': digest})

    diagnosis_name = 'thinking_failure_diagnosis_v1/diagnosis.json'
    path = paths.env_path('THINKING_OUTPUTS', root / 'outputs') / diagnosis_name
    diagnosis, digest = load(path)
    for row in diagnosis['rows'].values():
        if sha(rows[int(row['sample_id'])]['question'].encode()) != row['question_sha256']:
            raise ValueError('diagnosis source question hash mismatch')
    add(path, digest, 'rows.sample_id', (row['sample_id'] for row in diagnosis['rows'].values()),
        logical_path=f'outputs/{diagnosis_name}')

    for protocol in ('v1', 'v1_1'):
        for split in ('train', 'dev'):
            path = root / f'data/manifests/benchmark_protocol_{protocol}/gsm8k/{split}.json'
            manifest, digest = load(path)
            identity = manifest['dataset_identity']
            # V1 identifies the exact same artifact by hash but predates the revision field.
            revision_ok = (identity.get('revision', DATA_REVISION if protocol == 'v1' else None)
                           == DATA_REVISION)
            if not revision_ok or identity['file_sha256']['train'] != TRAIN_SHA:
                raise ValueError(f'manifest source mismatch: {path}')
            add(path, digest, 'samples.row_index', (s['row_index'] for s in manifest['samples']))

    peft = old / 'outputs/peft_experiments'
    path = peft / '_sampling_audit_512_256_seed3407_v1/sample_ids.json'
    audit, digest = load(path)
    for split, size in [('train', 512), ('dev', 256)]:
        field = f'{split}_sample_ids'
        if len(set(audit[field])) != size:
            raise ValueError(f'invalid historical audit count: {field}')
        add(path, digest, field, audit[field])

    sampling = sorted(peft.rglob('sampling.json'))
    manifests = sorted(p for group in ('tara', 'release_validation_20261031')
                       for p in (old / 'outputs' / group).rglob('train_manifest_*.json'))
    if not sampling or not manifests:
        raise ValueError('historical sampling/manifest artifacts not found')
    for path in sampling:
        record, digest = load(path)
        if (record['dataset'], record['dataset_config'], record['split'], record['dataset_size']) != (
            'openai/gsm8k', 'main', 'train', 7473
        ):
            raise ValueError(f'foreign sampling manifest: {path}')
        fields = ('train_sample_ids', 'dev_sample_ids', 'calibration_ids')
        # Exclude actual selected IDs, not nominal unconsumed pools covering all 7473 rows.
        add(path, digest, ' | '.join(fields), (i for field in fields for i in record[field]))
    for path in manifests:
        manifest, digest = load(path)
        for row in manifest:
            if any(rows[int(row['sample_id'])][key] != row[key] for key in ('question', 'answer')):
                raise ValueError(f'historical Train manifest source mismatch: {path}')
        add(path, digest, 'sample_id', (row['sample_id'] for row in manifest))
    return excluded, sources


def load_tokenizer(snapshot):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    for filename, expected in TOKENIZER_HASHES.items():
        if sha((snapshot / filename).read_bytes()) != expected:
            raise ValueError(f'frozen tokenizer asset mismatch: {filename}')
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if not tok.is_fast or tok.chat_template != (snapshot / 'chat_template.jinja').read_text():
        raise ValueError('frozen fast tokenizer/template required')
    if (tok.convert_tokens_to_ids('<think>'), tok.convert_tokens_to_ids('</think>'),
        tok.eos_token_id, tok.pad_token_id) != (OPEN, CLOSE, EOS, PAD):
        raise ValueError('unexpected frozen boundary IDs')
    return tok


def user_message(question):
    if not question.strip() or RESERVED.search(question):
        raise Rejected('invalid question text')
    return {'role': 'user', 'content': question + PROMPT_SUFFIX}


def render(tok, messages, generation, thinking):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                   enable_thinking=thinking)


def token_ids(tok, text):
    return tok(text, add_special_tokens=False, truncation=False, padding=False)['input_ids']


def prompt(tok, question, thinking):
    text = render(tok, [user_message(question)], True, thinking)
    ids = token_ids(tok, text)
    tail = '<|im_start|>assistant\n<think>\n' if thinking else '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    if not text.endswith(tail) or ids.count(OPEN) != 1 or ids.count(CLOSE) != int(not thinking) or PAD in ids:
        raise ValueError('unexpected generated prompt contract')
    return text, ids


def training_fields(tok, question, rationale, final):
    if not rationale.strip() or RESERVED.search(rationale) or '####' in rationale:
        raise Rejected('invalid reasoning text')
    if not re.fullmatch(NUM, final):
        raise Rejected('invalid final numeric field')
    prefix, prefix_ids = prompt(tok, question, True)
    assistant = {'role': 'assistant', 'reasoning_content': rationale, 'content': f'#### {final}'}
    full = render(tok, [user_message(question), assistant], False, True)
    completion = f'{rationale}\n</think>\n\n#### {final}<|im_end|>'
    if full != prefix + completion + '\n':
        raise ValueError('unexpected rendered completion')
    ids = token_ids(tok, full)
    if len(ids) > CAP:
        raise Rejected('length cap')
    start = len(prefix_ids)
    if ids[:start] != prefix_ids:
        raise Rejected('token prefix mismatch')
    if ids.count(OPEN) != 1 or ids.count(CLOSE) != 1 or ids.count(EOS) != 2 or PAD in ids:
        raise ValueError('unexpected token boundaries')
    close, eos = ids.index(CLOSE), ids.index(EOS, start)
    if not start < close < eos or tok.decode(ids[start:eos + 1], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False) != completion:
        raise ValueError('completion token round-trip mismatch')
    labels = [IGNORE] * start + ids[start:eos + 1] + [IGNORE] * (len(ids) - eos - 1)
    return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}, {
        'tokens': len(ids), 'prompt_tokens': start, 'close_index': close, 'eos_index': eos,
        'final_and_separator_tokens': eos - close - 1, 'supervised_tokens': eos + 1 - start,
        'post_eos_tokens': len(ids) - eos - 1,
    }


def padded_batch(rows):
    """Reference right padding for acceptance only; stored training rows are unpadded."""
    width = max(len(row['input_ids']) for row in rows)
    return [dict(input_ids=row['input_ids'] + [PAD] * (width - len(row['input_ids'])),
                 attention_mask=row['attention_mask'] + [0] * (width - len(row['input_ids'])),
                 labels=row['labels'] + [IGNORE] * (width - len(row['input_ids']))) for row in rows]


def choose(tok, rows, excluded):
    normalized = [normalized_question(r['question']) for r in rows]
    blocked = {normalized[i] for i in excluded}
    counts = Counter(normalized)
    candidates = [i for i, key in enumerate(normalized) if key not in blocked and counts[key] == 1]
    candidates.sort(key=lambda i: sha(f'{DRAW_DOMAIN}{i}'.encode()))
    data = {split: [] for split in SIZES}
    details, rejected, used = {}, Counter(), set()
    # Draw dev first without filtering on rationale/annotation success; train uses remaining rows.
    for split in ('dev_on', 'dev_off', 'train'):
        for i in candidates:
            if len(data[split]) == SIZES[split]:
                break
            if i in used:
                continue
            row = dict(sample_id=str(i), **rows[i])
            question, answer = row['question'], row['answer']
            try:
                if split == 'train':
                    if i in TRAIN_PROSE_EXCLUSIONS:
                        raise Rejected('manual reasoning quality exclusion')
                    rationale, final, annotations = verified_answer(answer)
                    fields, detail = training_fields(tok, question, rationale, final)
                    row.update(rationale=rationale, final=final, **fields)
                else:
                    split_answer(answer)
                    _, ids = prompt(tok, question, split == 'dev_on')
                    if len(ids) > CAP:
                        raise Rejected('prompt length cap')
                    detail = {'prompt_tokens': len(ids)}
                    annotations = 0
            except Rejected as exc:
                rejected[f'{split}: {exc}'] += 1
                continue
            data[split].append(row)
            details[str(i)] = {'split': split, 'verified_annotations': annotations, **detail}
            used.add(i)
        if len(data[split]) != SIZES[split]:
            raise ValueError(f'insufficient eligible examples for {split}')
    return data, details, rejected, len(candidates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-project', type=Path, default=OLD)
    parser.add_argument('--check', action='store_true', help='rebuild in memory and compare frozen artifacts')
    args = parser.parse_args(argv)
    parquet, snapshot = default_assets(args.old_project)
    rows = source_rows(parquet)
    excluded, sources = exclusions(ROOT, args.old_project, rows)
    tok = load_tokenizer(snapshot)
    data, details, rejected, candidate_count = choose(tok, rows, excluded)
    encoded = encode_json(data)
    lengths = [len(row['input_ids']) for row in data['train']]
    padded = padded_batch(data['train'])
    pad_count = 0
    for row in padded:
        for token, attention, label in zip(row['input_ids'], row['attention_mask'], row['labels'], strict=True):
            if token == PAD:
                if (attention, label) != (0, IGNORE):
                    raise ValueError('padding is not masked')
                pad_count += 1
            elif attention != 1:
                raise ValueError('non-padding token has masked attention')
    report = {
        'schema_version': 1,
        'data_sha256': sha(encoded),
        'dataset': {'repo': 'openai/gsm8k', 'config': 'main', 'split': 'train',
                    'revision': DATA_REVISION, 'train_parquet_sha256': TRAIN_SHA, 'rows': len(rows)},
        'tokenizer': {'repo': 'Qwen/Qwen3.5-0.8B', 'revision': MODEL_REVISION, 'sha256': TOKENIZER_HASHES,
                      'transformers': version('transformers'), 'tokenizers': version('tokenizers'),
                      'open': OPEN, 'close': CLOSE, 'chat_eos': EOS, 'pad': PAD},
        'counts': {split: len(items) for split, items in data.items()},
        'ordered_ids': {split: [row['sample_id'] for row in items] for split, items in data.items()},
        'isolation': {'historical_unique_ids_excluded': len(excluded), 'eligible_unique_questions': candidate_count,
                      'dedup': 'NFKC, casefold, collapse whitespace; remove all global duplicate stems',
                      'limits': 'Only evidenced historical selections are excluded, not nominal candidate pools or undocumented exposure. Official Test was not read.',
                      'historical_sources': sources},
        'selection': {'algorithm': 'lexicographic SHA-256(domain + zero-based Train row ID)', 'domain': DRAW_DOMAIN,
                      'draw_order': ['dev_on', 'dev_off', 'train'], 'rejections': dict(rejected),
                      'train_annotation_total': sum(d['verified_annotations'] for d in details.values()),
                      'manual_train_prose_exclusions': {str(i): reason for i, reason in TRAIN_PROSE_EXCLUSIONS.items()},
                      'rationale': 'Official rationale minus verified calculator annotations; no teacher text or executed source code. Exact rational checks do not prove prose semantics.'},
        'format': {'prompt_suffix': PROMPT_SUFFIX, 'max_seq_len': CAP, 'min_train_tokens': min(lengths),
                   'max_train_tokens': max(lengths), 'truncated': 0, 'reference_pad_tokens_checked': pad_count,
                   'loss': 'Prompt and post-EOS template newline masked; rationale, thinking close, final and chat EOS supervised.'},
        'rows': details,
    }
    artifacts = {'data.json': encoded, 'data_validation.json': encode_json(report)}
    if args.check:
        for filename, expected in artifacts.items():
            if (OUTPUT / filename).read_bytes() != expected:
                raise ValueError(f'frozen artifact mismatch: {filename}')
    else:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for filename, blob in artifacts.items():
            (OUTPUT / filename).write_bytes(blob)
    print(json.dumps({'data_sha256': report['data_sha256'], 'counts': report['counts'],
                      'max_train_tokens': max(lengths), 'history_ids': len(excluded)}))


if __name__ == '__main__':
    main()
