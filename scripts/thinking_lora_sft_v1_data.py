"""Official human solutions, deterministic disjoint splits, and exact assistant spans."""
import hashlib
import random
from collections import Counter

from scripts import prepare_thinking_sft as p
from scripts import lswe_v2 as prior

io = prior.io
SEED = 3407
SIZES = dict(train=512, val=32, dev=128)
TEST_SHA = 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
HISTORICAL = {
    'thinking_sft_minimal_v1/data.json': ('dev_on', 'dev_off'),
    'thinking_termination_intervention_v2/frozen.json': ('samples',),
    'thinking_termination_intervention_v3/frozen.json': ('samples',),
    'thinking_termination_intervention_v4/frozen.json': ('samples',),
    'thinking_final_submission_v5/stage16/frozen.json': ('samples',),
    'thinking_final_submission_v5/stage64/frozen.json': ('samples',),
    'weight_editing_reproduction_v1/frozen_audited.json': ('samples', 'samples_4096'),
    'weight_editing_reproduction_v2/frozen.json': ('on', 'off'),
    'weight_editing_reproduction_v3/frozen.json': ('on', 'off'),
    'learnable_weight_editing_v1/frozen.json': ('holdout',),
}
# Authored, fixed MCQ sentinels, not benchmark test examples or a selection gate.
CROSS = (
    ('science', 'Which gas do plants primarily absorb from air during photosynthesis? A) Nitrogen B) Oxygen C) Carbon dioxide D) Helium', 'C'),
    ('science', 'Which vessel carries blood from the heart to the lungs? A) Pulmonary artery B) Pulmonary vein C) Aorta D) Vena cava', 'A'),
    ('science', 'Which is a physical change? A) Rusting iron B) Melting ice C) Burning paper D) Baking bread', 'B'),
    ('language', 'Pick the antonym of scarce: A) Rare B) Limited C) Plentiful D) Fragile', 'C'),
    ('language', 'Which sentence is in the passive voice? A) Sam closed the gate. B) The gate was closed by Sam. C) Sam will close the gate. D) Please close the gate.', 'B'),
    ('language', 'Which word is closest in meaning to cautious? A) Reckless B) Careful C) Hasty D) Loud', 'B'),
    ('knowledge', 'Which instrument measures atmospheric pressure? A) Thermometer B) Compass C) Barometer D) Odometer', 'C'),
    ('knowledge', 'Which continent contains the Andes mountain range? A) Europe B) South America C) Asia D) Africa', 'B'),
)


def assistant_span(tok, question, rationale, final):
    prefix, ids = p.prompt(tok, question, True)
    answer = f'Final Answer:\n#### {final}'
    if p.RESERVED.search(rationale) or not rationale.strip():
        raise p.Rejected('reserved reasoning')
    completion = f'{rationale}\n</think>\n\n{answer}<|im_end|>'
    full = p.render(tok, [p.user_message(question), {'role':'assistant','reasoning_content':rationale,'content':answer}], False, True)
    if full != prefix+completion+'\n': raise ValueError('Qwen chat template serialization changed')
    full_ids = p.token_ids(tok, full)
    if full_ids[:len(ids)] != ids: raise p.Rejected('tokenized prefix mismatch')
    reply = full_ids[len(ids):]; reply = reply[:reply.index(p.EOS)+1]
    close = reply.index(p.CLOSE)
    if (close <= 0 or reply.count(p.CLOSE)!=1 or p.OPEN in reply or p.PAD in reply or
            tok.decode(reply, skip_special_tokens=False, clean_up_tokenization_spaces=False)!=completion):
        raise ValueError('Malformed close/final/EOS span')
    return ids, reply


def official_paths():
    train, _ = p.default_assets(p.OLD)
    rel=f'datasets--openai--gsm8k/snapshots/{p.DATA_REVISION}/main/test-00000-of-00001.parquet'
    old=p.OLD/'.cache/huggingface/hub'/rel
    default=old if old.is_file() else p.paths.hub_cache()/rel
    # env_path resolves HF snapshot links into blobs; the sibling of a resolved blob is not the other split.
    return train, p.paths.env_path('THINKING_TEST_PARQUET',default)


def freeze(out, tok, extractor):
    path = out/'splits.json'
    if path.is_file(): return io.read_json(path)
    train_path, test_path = official_paths()
    from pyarrow.parquet import ParquetFile
    if hashlib.sha256(test_path.read_bytes()).hexdigest() != TEST_SHA: raise ValueError('Official test parquet identity changed')
    train = p.source_rows(train_path)
    test = ParquetFile(test_path).read(columns=['question']).to_pylist()
    if len(test)!=1319: raise ValueError('Official test row count changed')
    forbidden = {p.normalized_question(r['question']) for r in test}
    excluded, sources = p.exclusions(p.ROOT, p.OLD, train)
    for name, keys in HISTORICAL.items():
        f = p.OUTPUTS/name; blob=f.read_bytes(); import json
        record=json.loads(blob); count=0
        for key in keys:
            for r in record[key]:
                idx=int(r['sample_id']); q=r['question']
                if train[idx]['question']!=q: raise ValueError(f'Historical row mismatch: {name} / {idx}')
                excluded.add(idx); forbidden.add(p.normalized_question(q)); count+=1
        sources.append(dict(path=name, sha256=hashlib.sha256(blob).hexdigest(), rows=count))
    excluded.update(p.TRAIN_PROSE_EXCLUSIONS)
    order=list(range(len(train)));random.Random(SEED).shuffle(order)
    result={k:[] for k in SIZES}; reasons=Counter()
    for split in ('dev','val','train'):
        while len(result[split])<SIZES[split]:
            if not order: raise ValueError('Insufficient uncontaminated, complete official samples')
            i=order.pop(); row=train[i]; q=row['question']; key=p.normalized_question(q)
            if i in excluded or key in forbidden:
                reasons['excluded_or_duplicate']+=1; continue
            try:
                p.user_message(q)
                if split=='dev':
                    p.split_answer(row['answer']); gt=extractor.extract_ground_truth(row['answer'])
                    if gt is None: raise p.Rejected('gold normalization')
                    value=dict(sample_id=str(i), **row, gt=gt)
                else:
                    text, final, _ = p.verified_answer(row['answer'])
                    prompt, reply=assistant_span(tok,q,text,final)
                    value=dict(sample_id=str(i),prompt=prompt,reply=reply,source_sha256=io.digest(row))
            except p.Rejected as exc:
                reasons[str(exc)]+=1; continue
            result[split].append(value);forbidden.add(key)
    result['cross']=[dict(sample_id=f'cross-{i:02}',task=task,question=q,answer=a)
                     for i,(task,q,a) in enumerate(CROSS)]
    result['source']=dict(dataset='openai/gsm8k/main', split='train', revision=p.DATA_REVISION, train_sha256=p.TRAIN_SHA,
        excluded_test_sha256=TEST_SHA,seed=SEED, historical_exclusions=sources,excluded_ids=len(excluded),rejections=dict(reasons),
        trajectories='Official human-annotated solutions; verified calculator markup removed; Qwen chat template serialization. Not model-generated Thinking.',
        train_order='frozen ordered draw; batch size 1; no truncation; supervised through assistant EOS only',
        cross='fixed authored non-Thinking MCQ compatibility sentinels; descriptive only')
    io.immutable_json(path,result)
    return result
