"""Durable serial A/768/640 replay of the frozen V4 Thinking holdout (local CPU only)."""
import argparse
import fcntl
import importlib.metadata
import os
import time
from pathlib import Path

from scripts import evaluate_thinking_sft as prior
from scripts import intervene_thinking_v1 as v1
from scripts import intervene_thinking_v2 as v2

ROOT = prior.OUTPUTS / 'thinking_termination_intervention_v4'
N = 128
FROZEN_SHA = 'd5f5a20fc41c9174bdacaa02f6fc54d8af2da8590e3ae4648b871bd473166ff6'
CUTS = {"B": 768, "C": 640}


class ProtocolError(RuntimeError):
    pass


from scripts.intervene_thinking_v3 import numeric_positions


def hard_prefix(ids, cut):
    prefix = ids[:cut]
    if v1.OPEN in prefix:
        raise ValueError('model reopened thinking before the intervention')
    if len(prefix) < cut or {v1.CLOSE,v1.EOS}.intersection(prefix):
        return None
    return prefix + [v1.CLOSE]


def score_record(parsed, gold, extractor, prefix):
    m = v2.score_record(parsed, gold, extractor, False)
    if prefix:
        if not m['close_positions'] or m['close_positions'][0] != len(prefix):
            raise ProtocolError('Forced close identity lost')
        m.update(forced_close=True, autonomous_close_position=None, early_wrong=False)
        for k in ('strict', 'strict_correct', 'normal_termination'):
            parsed.pop(k)
    return m


def validate_pair(a, b, cut):
    for k in ('index', 'sample', 'prompt_ids_sha256', 'run_id'):
        if a[k] != b[k]:
            raise ProtocolError(f'Unpaired {k}')
    if b['error']:
        return
    if a['error']:
        raise ProtocolError('Intervention used a failed A')
    ids = a['result']['raw_generated_ids']
    target = b['result']['raw_generated_ids']
    prefix = hard_prefix(ids, cut)
    if prefix is None:
        if target != ids or not b['reused_full_A'] or b['actual_new_decodes'] != 0 or a['metrics'] != b['metrics']:
            raise ProtocolError('Full A reuse identity mismatch')
    elif (b['reused_full_A'] or not b['metrics']['forced_close'] or b['metrics']['autonomous_close_position'] is not None
          or target[:cut+1] != prefix or not cut+1 < len(target) <= 1024
          or b['actual_new_decodes'] != len(target)-cut-1):
        raise ProtocolError('Intervention original-ID prefix/budget mismatch')


def run_pairs(root, samples, run_id, context, execute):
    streak = 0
    for i, sample in enumerate(samples):
        p, identity = context(sample)
        arms = {}
        for arm in ('A', 'B', 'C'):
            path = root / 'records' / f'{i:03d}-{arm}.json'
            env = dict(index=i, arm=arm, sample=sample, run_id=run_id, **identity)
            if path.exists():
                record = prior.read_json(path)
                if (any(record.get(k) != v for k, v in env.items())
                        or record.get('arm_sha256') != prior.digest({k:v for k,v in record.items() if k != 'arm_sha256'})):
                    raise ProtocolError(f'Invalid persisted arm identity: {path}')
            else:
                record = {**env, **execute(arm, sample, p, arms.get('A'), i < 2)}
                record['arm_sha256'] = prior.digest(record)
                prior.publish(path, record)
                print(f"{i:03d} {arm} ID={sample['sample_id']} error={record['error']} "
                      f"primary={(record['metrics'] or {}).get('primary')} seconds={record['seconds']}", flush=True)
            arms[arm] = record
        for arm, cut in CUTS.items():
            validate_pair(arms['A'], arms[arm], cut)
            if i < 2 and not arms[arm]['error'] and not arms[arm].get('kv_check'):
                raise ProtocolError('Missing smoke KV receipt')
        marker = dict(index=i, sample_id=sample['sample_id'], arms={k: prior.digest(v) for k, v in arms.items()})
        prior.immutable_json(root / 'records' / f'{i:03d}-pair.json', marker)
        failed = any(a['error'] is not None for a in arms.values())
        streak = streak + 1 if failed else 0
        if i < 2 and failed:
            raise ProtocolError('Startup smoke failed; no expansion')
        if streak >= 3:
            raise ProtocolError('Three consecutive failed pairs; stopping for infrastructure review')
        if i == 1:
            prior.immutable_json(root / 'smoke.json', {'passed': True, 'run_id': run_id,
                                 'sample_ids': [s['sample_id'] for s in samples[:2]],
                                 'checks': 'six valid arm records, B/C prefixes, budget, scorer, KV replay logits, and durable markers'})
            print('SMOKE PASSED; starting/continuing frozen 128', flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--resume', action='store_true')
    resume = args.parse_args().resume
    os.environ.update(prior.offline_env())
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    parser, extractor = prior.legacy_parser()
    common = prior.runtime_common()

    begin = time.perf_counter()
    lock = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = ROOT / 'frozen.json'
    samples = prior.read_json(frozen)['samples']
    old = prior.read_json(prior.OUTPUTS / 'thinking_termination_intervention_v3/configuration.json')
    bundles = dict(snapshot=prior.SNAPSHOT, parser=prior.PARSER, legacy_common=Path(common.__file__),
                   legacy_extractor=Path(extractor.__file__), frozen=frozen, runner=Path(__file__),
                   design=ROOT/'PROTOCOL.md', old_runner=Path(numeric_positions.__code__.co_filename),
                   scorer=Path(v2.__file__), historical_eval=Path(prior.__file__))
    hashes, check_inputs = prior.inventory(bundles)
    for k in ('snapshot', 'parser', 'legacy_common', 'legacy_extractor'):
        if hashes[k] != old['hashes'][k]:
            raise ProtocolError(f'V3/V4 asset mismatch: {k}')
    versions = {k: importlib.metadata.version(k) for k in old['runtime_versions']}
    if (hashes['frozen'].get('frozen.json') != FROZEN_SHA
            or len(samples) != N or len({s['sample_id'] for s in samples}) != N
            or any(s['gt'] != extractor.extract_ground_truth(s['answer']) for s in samples)
            or versions != old['runtime_versions'] or common.math_prompt('') != prior.PROMPT_SUFFIX):
        raise ProtocolError('Data, runtime or prompt mismatch')
    tok = AutoTokenizer.from_pretrained(str(prior.SNAPSHOT), local_files_only=True, trust_remote_code=False)
    if (parser.boundary_ids(tok) != {'open': v1.OPEN, 'close': v1.CLOSE}
            or tok.eos_token_id != v1.EOS or tok.encode('<|im_end|>', add_special_tokens=False) != [v1.EOS]
            or tok.pad_token_id is None):
        raise ProtocolError('Tokenizer marker mismatch')
    cfg = dict(revision=prior.REVISION, model='Qwen/Qwen3.5-0.8B Base', adapter=None, hashes=hashes,
               runtime_versions=versions, sample_ids=[s['sample_id'] for s in samples], cap=1024,
               close_id=v1.CLOSE, eos_id=v1.EOS, thinking=True, decoding=old['decoding'],
               cuts=CUTS, method={'A':'unmodified greedy', 'B':'raw A[:768], close at 769', 'C':'raw A[:640], close at 641',
                       'reuse':'inherit complete A when natural close or EOS at/before the arm cut'},
               primary='unique explicit correct #### numeric Final and natural EOS',
               errors='per-arm error durable; failed A blocks B; two startup pairs must pass; three consecutive failed pairs stop; resource/integrity fault stops without marking an unfinished arm; no automatic retries',
               timing='A full call; B/C timed continuation incl replay prefill; each paired workflow is A plus that arm; not end-to-end online B/C')
    dest = ROOT / 'configuration.json'
    if dest.exists() != resume:
        raise ProtocolError('Pass --resume only for the existing V3 run')
    prior.immutable_json(dest, cfg)
    if (ROOT / 'runtime.json').exists():
        raise ProtocolError('V4 already completed; use the reporting script')
    run_id = prior.digest(cfg)
    common.configure_runtime(4, 3407)
    process = psutil.Process()

    def low_memory():
        return (process.memory_info().rss >= .90 * psutil.virtual_memory().total
                or psutil.virtual_memory().available < 512 * 2**20)

    if low_memory():
        raise MemoryError('Insufficient memory')
    start_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(prior.SNAPSHOT), local_files_only=True,
                trust_remote_code=False, dtype=torch.float32, attn_implementation='sdpa').to('cpu').eval()
    load = time.perf_counter() - start_load
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
        raise ProtocolError('Unexpected model device/precision')
    for conf in (model.config, model.generation_config):
        conf.eos_token_id, conf.pad_token_id = v1.EOS, tok.pad_token_id

    def context(sample):
        check_inputs()
        prompt = common.math_prompt(sample['question'])
        chat = tok.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        if not chat.endswith('<|im_start|>assistant\n<think>\n'):
            raise ProtocolError('Bad thinking prefill')
        p = tok(chat, add_special_tokens=False)['input_ids']
        return p, dict(prompt_sha256=prior.digest(prompt), rendered_chat_sha256=prior.digest(chat),
                       prompt_ids_sha256=prior.digest(p), prompt_tokens=len(p))

    @torch.inference_mode()
    def check_kv(p, prefix, archived, first_generated):
        if low_memory():
            raise MemoryError('Resource gate before KV smoke')
        cut = len(prefix)-1
        x = torch.tensor([p+prefix], dtype=torch.long)
        n = x.shape[1]
        pre = model(input_ids=x[:, :-1], attention_mask=torch.ones_like(x[:, :-1]),
                    use_cache=True, logits_to_keep=1)
        cache = pre.past_key_values
        pre_choice = pre.logits[0, -1].argmax().item()
        if cache.get_seq_length() != n-1 or pre_choice != archived[cut]:
            raise ProtocolError(f'Cached A versus replay pre-close mismatch at {cut}: {archived[cut]} vs {pre_choice}')
        del pre
        incremental = model(input_ids=x[:, -1:], attention_mask=torch.ones_like(x),
                            past_key_values=cache, cache_position=torch.tensor([n-1]),
                            use_cache=True, logits_to_keep=1)
        split = incremental.logits[0, -1].clone()
        if incremental.past_key_values.get_seq_length() != n:
            raise ProtocolError('Cache did not advance by one forced token')
        del incremental, cache
        full = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True, logits_to_keep=1)
        logits = full.logits[0, -1]
        diff = (split-logits).abs().max().item()
        choice = logits.argmax().item()
        if (full.past_key_values.get_seq_length() != n or choice != first_generated
                or choice != split.argmax().item() or not diff <= .02):
            raise ProtocolError(f'Split/full KV smoke mismatch at {cut}: diff={diff}')
        return dict(mode='split_at_close_vs_full_prefill', pre_close_matches_A_next=True,
                    cut=cut, cache_length=n, first_final_id=choice, max_abs_logit_delta=diff)

    def execute(arm, sample, p, a, smoke):
        check_inputs()
        start = time.perf_counter()
        state = dict(metrics=None, result=None, error=None, seconds=0., memory=None,
                     reused_full_A=False, prefix_reused_tokens=0, actual_new_decodes=0,
                     prefix_768_seconds=None, paired_workflow_seconds=None,
                     thinking_gold_numeric_position=None, thinking_gold_marker_position=None)
        if arm in CUTS and a['error']:
            return {**state, 'error': {'kind':'blocked_by_A', 'message':'A has a recorded error'}}
        try:
            cut = CUTS.get(arm)
            prefix = hard_prefix(a['result']['raw_generated_ids'], cut) if cut else None
            if arm in CUTS and prefix is None:
                return {**state, 'metrics':a['metrics'], 'result':a['result'], 'reused_full_A':True,
                        'paired_workflow_seconds':a['seconds'], 'kv_check':{'mode':'inherited_no_new_call'} if smoke else None,
                        'thinking_gold_numeric_position':a['thinking_gold_numeric_position'],
                        'thinking_gold_marker_position':a['thinking_gold_marker_position']}
            x = torch.tensor([p + (prefix or [])], dtype=torch.long)
            cap = 1024 - len(prefix or [])

            class Budget(StoppingCriteria):
                reason = None
                at_768 = None
                def __call__(self, input_ids, scores, **kwargs):
                    elapsed = time.perf_counter() - start
                    if not prefix and input_ids.shape[1] - len(p) == 768:
                        self.at_768 = elapsed
                    if elapsed >= prior.WALL:
                        self.reason = 'wall_timeout'
                    if low_memory():
                        self.reason = 'resource_stop'
                    return torch.full((input_ids.shape[0],), self.reason is not None, dtype=torch.bool)

            if low_memory():
                raise MemoryError('Resource gate before call')
            budget = Budget()
            with common.MemoryMonitor() as memory, torch.inference_mode():
                output = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cap,
                    do_sample=False, num_beams=1, use_cache=True, eos_token_id=v1.EOS, pad_token_id=tok.pad_token_id,
                    return_dict_in_generate=True, output_scores=False, stopping_criteria=StoppingCriteriaList([budget]))
            elapsed = time.perf_counter() - start
            seq = output.sequences[0].tolist()
            conditioning = p + (prefix or [])
            suffix = seq[len(conditioning):]
            if seq[:len(conditioning)] != conditioning or not 0 < len(suffix) <= cap or v1.EOS in suffix[:-1]:
                raise ProtocolError('Output prefix/token budget mismatch')
            if budget.reason == 'resource_stop':
                raise MemoryError('Resource gate stopped call')
            ids = (prefix or []) + suffix
            if budget.reason or (len(suffix) < cap and ids[-1] != v1.EOS):
                return {**state, 'seconds':elapsed, 'memory':memory.as_dict(), 'actual_new_decodes':len(suffix),
                        'aborted_generated_ids':ids, 'error':{'kind':budget.reason or 'unexpected_stop',
                                                             'message':'generation did not reach EOS or token cap'}}
            parsed = prior.score(tok, ids, 'on', sample['gt'], v1.EOS, None, parser, extractor)
            metrics = score_record(parsed, sample['gt'], extractor, prefix)
            kv = check_kv(p, prefix, a['result']['raw_generated_ids'], suffix[0]) if smoke and prefix else None
            numeric, marker = numeric_positions(tok, parsed['thinking_ids'], extractor, sample['gt'])
            check_inputs()
            return {**state, 'metrics':metrics, 'result':parsed, 'seconds':elapsed, 'memory':memory.as_dict(),
                    'prefix_reused_tokens':cut if prefix else 0, 'actual_new_decodes':len(suffix), 'kv_check':kv,
                    'prefix_768_seconds':budget.at_768, 'paired_workflow_seconds':a['seconds'] + elapsed if arm in CUTS else None,
                    'thinking_gold_numeric_position':numeric, 'thinking_gold_marker_position':marker}
        except (MemoryError, ProtocolError):
            raise
        except RuntimeError as exc:
            if any(x in str(exc).lower() for x in ('out of memory', 'alloc', 'evaluation input changed')):
                raise
            return {**state, 'seconds':time.perf_counter()-start,
                    'error':{'kind':'generation_exception','message':str(exc)[:800]}}
        except ValueError as exc:
            if str(exc) != 'model reopened thinking before the intervention':
                raise
            return {**state, 'error':{'kind':'malformed_baseline','message':str(exc)}}

    session = ROOT / 'sessions' / f'{time.time_ns()}.json'
    try:
        run_pairs(ROOT, samples, run_id, context, execute)
    finally:
        prior.publish(session, dict(load_seconds=load, wall_seconds=time.perf_counter()-begin,
                                   paired_questions=len(list((ROOT / 'records').glob('*-pair.json')))))
    sessions = sorted((ROOT / 'sessions').glob('*.json'))
    prior.publish(ROOT / 'runtime.json', dict(paired_questions=N, sessions=[p.name for p in sessions],
                   cumulative_session_wall_seconds=sum(prior.read_json(p)['wall_seconds'] for p in sessions)))
    os.close(lock)


if __name__ == '__main__':
    main()
