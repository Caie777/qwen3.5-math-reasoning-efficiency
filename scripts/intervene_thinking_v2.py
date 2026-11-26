"""Run the pre-registered, local-only A/B/C Thinking intervention."""
import argparse
import importlib.metadata
import os
import re
import time
from pathlib import Path

from scripts import evaluate_thinking_sft as prior
from scripts import intervene_thinking_v1 as v1

START, BIAS = 640, 2.0
ROOT = prior.OUTPUTS / 'thinking_termination_intervention_v2'
ARMS = ('A', 'B', 'C')


class CloseBias:
    """A prompt-open, single sequence, non-beam greedy logits processor."""
    def __init__(self, prompt_length):
        self.prompt_length = prompt_length
        self.applied = []
        self.closed = False

    def __call__(self, input_ids, scores):
        seen = input_ids.shape[1] - self.prompt_length
        if input_ids.shape[0] != 1 or scores.shape[0] != 1 or seen < 0:
            raise ValueError('Requires single-sequence greedy decoding')
        if not self.closed:
            self.closed = bool((input_ids[0, self.prompt_length:] == v1.CLOSE).any().item())
        if not self.closed and seen + 1 >= START:
            import torch
            raw_close = scores[0, v1.CLOSE].item()
            if not torch.isfinite(scores[0, v1.CLOSE]).item():
                return scores
            self.applied.append({'position': seen + 1, 'raw_close': raw_close,
                                 'raw_argmax': scores[0].argmax().item(), 'raw_max': scores[0].max().item()})
            scores = scores.clone()
            scores[0, v1.CLOSE] += BIAS
        return scores


def hard_condition(ids):
    """None means A terminated before intervention or had already closed."""
    prefix = ids[:v1.PREFIX]
    if len(prefix) != v1.PREFIX or {v1.OPEN, v1.CLOSE, v1.EOS}.intersection(prefix):
        return None
    return prefix + [v1.CLOSE]


NUMERIC_LINE = re.compile(r'(?m)^\s*####[ \t]*([$]?[ \t]*[+−-]?(?:[0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)(?:[ \t]*/[ \t]*[0-9]+)?)[ \t]*\.?[ \t]*$')


def score_record(result, gold, extractor, forced):
    ids = result['raw_generated_ids']
    closes = [i + 1 for i, x in enumerate(ids) if x == v1.CLOSE]
    if forced and (not closes or closes[0] != 769):
        raise ValueError('Forced boundary identity lost')
    # A unique explicit answer line is required; digit/box fallback does not count.
    lines = [m.group(1) for m in NUMERIC_LINE.finditer(result['final_text'])]
    markers = [line for line in result['final_text'].splitlines() if line.lstrip().startswith('####')]
    explicit = extractor.normalize_number(lines[0]) if len(lines) == len(markers) == 1 else None
    correct = explicit is not None and explicit == gold
    eos = result['stop_reason'] == 'eos' and result['eos_terminated'] is True
    own_close = closes[0] if closes and not forced else None
    return dict(close_positions=closes, autonomous_close_position=own_close,
                forced_close=forced, explicit_prediction=explicit, explicit_correct=correct,
                primary=correct and eos, correct_without_eos=correct and not eos,
                natural_eos=eos, early_wrong=own_close is not None and own_close <= 768 and not correct)


def gate(pairs):
    a, c = (sum(row[arm]['metrics']['primary'] for row in pairs) for arm in ('A','C'))
    ea, ec = (sum(row[arm]['metrics']['early_wrong'] for row in pairs) for arm in ('A','C'))
    return {'continue': c > a and ec <= ea, 'A_primary': a, 'C_primary': c,
            'A_early_wrong': ea, 'C_early_wrong': ec}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ.update(prior.offline_env())
    import torch
    import psutil
    from transformers import (AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList,
                              StoppingCriteria, StoppingCriteriaList)
    parser, extractor = prior.legacy_parser()
    common = prior.runtime_common()
    frozen = ROOT / 'frozen.json'
    samples = prior.read_json(frozen)['samples']
    if (len(samples) != 16 or len({s['sample_id'] for s in samples}) != 16
            or any(s['gt'] != extractor.extract_ground_truth(s['answer']) for s in samples)):
        raise ValueError('Expected sixteen distinct frozen inputs and normalized answers')
    old = prior.read_json(v1.OUTPUT / 'configuration.json')
    bundles = dict(snapshot=prior.SNAPSHOT, parser=prior.PARSER, legacy_common=Path(common.__file__),
                   legacy_extractor=Path(extractor.__file__), frozen=frozen)
    hashes, check_inputs = prior.inventory(bundles)
    for k in bundles.keys() - {'frozen'}:
        if hashes[k] != old['historical_file_hashes'][k]:
            raise ValueError(f'V1/V2 asset mismatch: {k}')
    if common.math_prompt('') != prior.PROMPT_SUFFIX:
        raise ValueError('Prompt mismatch')
    versions = {k: importlib.metadata.version(k) for k in old['runtime_versions']}
    if versions != old['runtime_versions']:
        raise ValueError('V1/V2 Python package version mismatch')
    tok = AutoTokenizer.from_pretrained(str(prior.SNAPSHOT), local_files_only=True, trust_remote_code=False)
    if (parser.boundary_ids(tok) != {'open': v1.OPEN, 'close': v1.CLOSE} or tok.eos_token_id != v1.EOS
            or tok.encode('<|im_end|>', add_special_tokens=False) != [v1.EOS] or tok.pad_token_id is None):
        raise ValueError('Wrong EOS/close tokenizer contract')
    cfg = dict(revision=prior.REVISION, model='Qwen/Qwen3.5-0.8B Base', adapter=None, hashes=hashes,
               runtime_versions=versions, method={'A':'unmodified greedy', 'B':'reuse A first 768 tokens then one close (position 769), unless A naturally closed <=768 or stopped',
                                                  'C':'online greedy +2.0 to </think> only, from 1-based token 640 until a close'},
               close_id=v1.CLOSE, eos_id=v1.EOS, thinking=True, cap=v1.TOTAL, bias=BIAS, bias_first_position=START,
               decoding=dict(do_sample=False, num_beams=1, use_cache=True, threads=4, seed=3407, dtype='float32', attention='sdpa', wall_limit=prior.WALL),
               main_metric='unique explicit correct #### numeric Final and natural EOS',
               early_wrong='model-selected close at or before 768 without subsequently getting an explicit correct Final',
               extension='first eight: C primary > A primary and C early_wrong <= A early_wrong (then run eight remaining); no bias tuning',
               sample_ids=[s['sample_id'] for s in samples])
    with os.fdopen(os.open(ROOT / 'execution.claim', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'w') as claim:
        claim.write(prior.digest(cfg) + '\n')
    prior.publish(ROOT / 'configuration.json', cfg)
    common.configure_runtime(4, 3407)
    process = psutil.Process()

    def memory_stop():
        vm = psutil.virtual_memory()
        return process.memory_info().rss >= .90 * vm.total or vm.available < prior.MIN_AVAILABLE

    if memory_stop():
        raise MemoryError('Insufficient memory to load V2 Base')
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(str(prior.SNAPSHOT), local_files_only=True,
                 trust_remote_code=False, dtype=torch.float32, attn_implementation='sdpa').to('cpu').eval()
    for model_config in (model.config, model.generation_config):
        model_config.eos_token_id, model_config.pad_token_id = v1.EOS, tok.pad_token_id
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Unexpected parameter device or precision')
    load_seconds = time.perf_counter() - started

    def generate(prompt, prefix, processor):
        if memory_stop():
            raise MemoryError('Insufficient memory before generation')
        conditioning = prompt + prefix
        x = torch.tensor([conditioning], dtype=torch.long)
        start = time.perf_counter()

        class Budget(StoppingCriteria):
            reason = None
            def __call__(self, input_ids, scores, **kwargs):
                if time.perf_counter() - start >= prior.WALL:
                    self.reason = 'wall_timeout'
                if memory_stop():
                    self.reason = 'resource_stop'
                return torch.full((input_ids.shape[0],), self.reason is not None, dtype=torch.bool)

        budget = Budget()
        cap = v1.TOTAL - len(prefix)
        kwargs = {} if processor is None else {'logits_processor': LogitsProcessorList([processor])}
        with common.MemoryMonitor() as memory, torch.inference_mode():
            out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=cap,
                       do_sample=False, num_beams=1, use_cache=True, eos_token_id=v1.EOS,
                       pad_token_id=tok.pad_token_id, return_dict_in_generate=True, output_scores=False,
                       stopping_criteria=StoppingCriteriaList([budget]), **kwargs)
        elapsed = time.perf_counter() - start
        seq = out.sequences[0].tolist()
        suffix = seq[len(conditioning):]
        if seq[:len(conditioning)] != conditioning or not 0 < len(suffix) <= cap or v1.EOS in suffix[:-1]:
            raise ValueError('Generation prefix or budget mismatch')
        return prefix + suffix, elapsed, memory.as_dict(), budget.reason

    pairs = []
    for i, sample in enumerate(samples):
        prompt = common.math_prompt(sample['question'])
        chat = tok.apply_chat_template([{'role':'user','content':prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        if not chat.endswith('<|im_start|>assistant\n<think>\n'):
            raise ValueError('Thinking prefill mismatch')
        p = tok(chat, add_special_tokens=False)['input_ids']
        pair = {}
        for arm in ARMS:
            check_inputs()
            processor = CloseBias(len(p)) if arm == 'C' else None
            prefix = hard_condition(pair['A']['result']['raw_generated_ids']) if arm == 'B' else None
            reused_full = arm == 'B' and prefix is None
            if reused_full:
                baseline = pair['A']
                ids, seconds, memory, stop = (baseline['result']['raw_generated_ids'], 0., None, None)
            else:
                ids, seconds, memory, stop = generate(p, prefix or [], processor)
            parsed = prior.score(tok, ids, 'on', sample['gt'], v1.EOS, stop, parser, extractor)
            metrics = score_record(parsed, sample['gt'], extractor, prefix is not None)
            if prefix is not None:
                for key in ('strict', 'strict_correct', 'normal_termination'):
                    parsed.pop(key)
            record = dict(arm=arm, index=i, sample=sample, prompt_sha256=prior.digest(prompt),
                          rendered_chat_sha256=prior.digest(chat), prompt_ids_sha256=prior.digest(p),
                          prompt_tokens=len(p), metrics=metrics, result=parsed, seconds=seconds, memory=memory,
                          reused_full_A=reused_full, prefix_reused_tokens=768 if prefix is not None else 0,
                          actual_new_decodes=0 if reused_full else len(ids) - len(prefix or []),
                          bias_trace=processor.applied if processor else None)
            if arm == 'C':
                if ids[:639] != pair['A']['result']['raw_generated_ids'][:639]:
                    record['pre_bias_prefix_matches_A'] = False
                else:
                    record['pre_bias_prefix_matches_A'] = True
            prior.publish(ROOT / 'records' / f'{i:02d}-{arm}.json', record)
            pair[arm] = record
            print(f"{i} {arm} ID={sample['sample_id']} close={metrics['close_positions']} "
                  f"pred={metrics['explicit_prediction']} primary={metrics['primary']} tokens={len(ids)} "
                  f"seconds={seconds:.1f}", flush=True)
            if parsed['stop_reason'] not in ('eos','max_new_tokens') or record.get('pre_bias_prefix_matches_A') is False:
                raise RuntimeError('Abnormal or unpaired result; not continuing')
        pairs.append(pair)
        if i == 7:
            decision = gate(pairs)
            prior.publish(ROOT / 'gate.json', decision)
            print(f'first-eight gate: {decision}', flush=True)
            if not decision['continue']:
                break
    prior.publish(ROOT / 'runtime.json', dict(load_seconds=load_seconds, post_preflight_wall=time.perf_counter()-started,
                                            paired_questions=len(pairs)))


if __name__ == '__main__':
    main()
