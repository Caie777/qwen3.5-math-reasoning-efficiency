"""Replay eight sealed Base prefixes and append one Thinking close, offline."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
import time

from scripts import evaluate_thinking_sft as prior

PREFIX, TOTAL = 768, 1024
OPEN, CLOSE, EOS = 248068, 248069, 248046
SUFFIX = TOTAL - PREFIX - 1
SOURCE = prior.OUTPUTS / 'thinking_sft_minimal_v1/evaluation_v1'
OUTPUT = prior.OUTPUTS / 'thinking_termination_intervention_v1'
HISTORICAL_EVAL = prior.env_path('THINKING_HISTORICAL_EVAL', prior.SCRIPT)


def prepare_prefix(ids):
    if len(ids) != TOTAL or any(type(x) is not int or x < 0 for x in ids):
        raise ValueError('Expected complete archived 1024-token baseline')
    if {OPEN, CLOSE, EOS}.intersection(ids):
        raise ValueError('Archived trajectory has a boundary or EOS; refuse forced replay')
    return ids[:PREFIX] + [CLOSE]


def continuation(sequence, conditioning):
    if sequence[:len(conditioning)] != conditioning:
        raise ValueError('Returned sequence changed the conditioning IDs')
    suffix = sequence[len(conditioning):]
    if not 0 < len(suffix) <= SUFFIX or EOS in suffix[:-1]:
        raise ValueError('Invalid continuation token accounting')
    return suffix


def verify_rows(source, manifest, dev, tokenizer, prompt_function):
    if manifest['run_id'] != prior.digest(manifest['identity']):
        raise ValueError('Historical manifest hash mismatch')
    directory = source / 'records/on/Base'
    if sorted(x.name for x in directory.glob('*.json')) != [f'{i:02d}.json' for i in range(8)]:
        raise ValueError('Historical Base records are not exactly the first eight')
    rows = []
    vocab_size = len(tokenizer)
    for i, entry in enumerate(dev[:8]):
        path = directory / f'{i:02d}.json'
        row = prior.read_json(path)
        r = row['result']
        ids = r['raw_generated_ids']
        header = dict(run_id=manifest['run_id'], record_key=f'on/Base/{i}', mode='on', index=i,
                      model='Base', entry=entry)
        if (row['header'] != header or row['record_sha256'] != prior.digest(r)
                or ids != r['thinking_ids'] or not r['limit_hit'] or r['stop_reason'] != 'max_new_tokens'
                or r['valid_close'] or r['eos_terminated'] or r['final_answer_produced'] or r['parse_error']
                or not r['prompt_thinking_open'] or type(r['do_sample']) is not bool or r['do_sample']
                or r['threads'] != 4 or r['seed'] != 3407 or r['max_new_tokens'] != TOTAL
                or r['raw_generated_text'] != tokenizer.decode(ids, skip_special_tokens=False,
                                                                clean_up_tokenization_spaces=False)):
            raise ValueError(f'Historical row identity mismatch: {path}')
        prompt = prompt_function(entry['question'])
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=True)
        prompt_ids = tokenizer(rendered, add_special_tokens=False)['input_ids']
        if (not rendered.endswith('<|im_start|>assistant\n<think>\n')
                or any(r[name + '_sha256'] != prior.digest(value) for name, value in
                       [('prompt', prompt), ('rendered_chat', rendered), ('input_ids', prompt_ids)])
                or r['prompt_tokens'] != len(prompt_ids) or any(x >= vocab_size for x in ids)):
            raise ValueError(f'Rendered prompt/token identity mismatch: {path}')
        conditioned = prepare_prefix(ids)
        rows.append((entry, prompt_ids, conditioned, r, row['record_sha256']))
    return rows


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.environ.update(prior.offline_env())
    from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
    import torch
    import psutil
    parser, extractor = prior.legacy_parser()
    common = prior.runtime_common()

    source_manifest = SOURCE / 'manifest.json'
    manifest = prior.read_json(source_manifest)
    historical = manifest['identity']
    expected_protocol = dict(attention='sdpa', do_sample=False, dtype='float32', eos_token_id=EOS,
                             memory_fraction=prior.MEMORY_FRACTION, min_available_bytes=prior.MIN_AVAILABLE,
                             mode_caps={'on': TOTAL, 'off': 256}, process_timeout_seconds=prior.CHILD_TIMEOUT,
                             seed=3407, threads=4, wall_limit_seconds=prior.WALL)
    versions = {pkg: importlib.metadata.version(pkg) for pkg in historical['runtime_versions']}
    if (historical['base_revision'] != prior.REVISION or historical['protocol'] != expected_protocol
            or versions != historical['runtime_versions'] or historical['python'] != sys.version):
        raise ValueError('Historical runtime/decoding identity mismatch')
    bundles = {k: Path(historical['paths'][k]) for k in ('snapshot', 'data', 'legacy_common', 'legacy_extractor', 'parser', 'script')}
    if (bundles['snapshot'] != prior.SNAPSHOT or bundles['parser'] != prior.PARSER
            or bundles['legacy_common'].resolve() != Path(common.__file__).resolve()
            or bundles['legacy_extractor'].resolve() != Path(extractor.__file__).resolve()
            or bundles['script'].resolve() != HISTORICAL_EVAL):
        raise ValueError('Unexpected historical source paths; the sealed manifest requires the original paths and source bytes (see THINKING_HISTORICAL_EVAL)')
    history_hashes, check_history = prior.inventory(bundles)
    for name, value in history_hashes.items():
        if value != historical['sha256'][name]:
            raise ValueError(f'Historical file fingerprints differ for {name}')
    raw_hashes, check_rows = prior.inventory({'base_records': SOURCE / 'records/on/Base', 'manifest': source_manifest})
    tok = AutoTokenizer.from_pretrained(str(prior.SNAPSHOT), local_files_only=True, trust_remote_code=False)
    if (parser.boundary_ids(tok) != {'open': OPEN, 'close': CLOSE} or CLOSE == EOS
            or tok.eos_token_id != EOS or tok.encode('<|im_end|>', add_special_tokens=False) != [EOS]):
        raise ValueError('Tokenizer boundary/EOS validation failed')
    dev = prior.load_dev(prior.read_json(bundles['data']), extractor)['on']
    rows = verify_rows(SOURCE, manifest, dev, tok, common.math_prompt)
    check_history()
    check_rows()
    if (OUTPUT / 'configuration.json').exists():
        raise FileExistsError('This V1 run is single-execution; refusing to repeat/overwrite')
    prior.publish(OUTPUT / 'configuration.json', dict(
        experiment='force_thinking_close_v1', model='Qwen/Qwen3.5-0.8B', revision=prior.REVISION,
        adapter=None, sample_ids=[x[0]['sample_id'] for x in rows], sample_split='GSM8K official Train holdout',
        historical_run_id=manifest['run_id'], historical_file_hashes=history_hashes,
        historical_record_file_hashes=raw_hashes, protocol=expected_protocol, runtime_versions=versions,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        thinking_on=True, thinking_prefix_tokens=PREFIX, injected_close_token=CLOSE,
        close_position_one_based=PREFIX+1, eos_token=EOS, total_budget=TOTAL,
        continuation_budget=SUFFIX, extra_prompt_tokens=0,
        replay='reuse verified raw IDs; forward prefill of prompt+prefix+close; no replay decoding'))
    common.configure_runtime(4, 3407)
    process = psutil.Process()

    def memory_stop():
        vm = psutil.virtual_memory()
        return process.memory_info().rss >= .90 * vm.total or vm.available < prior.MIN_AVAILABLE

    if memory_stop():
        raise MemoryError('Insufficient memory before loading')
    started = time.perf_counter()
    with common.MemoryMonitor() as load_memory:
        model = AutoModelForCausalLM.from_pretrained(str(prior.SNAPSHOT), local_files_only=True,
                     trust_remote_code=False, dtype=torch.float32, attn_implementation='sdpa').to('cpu').eval()
        for conf in (model.config, model.generation_config):
            conf.eos_token_id, conf.pad_token_id = EOS, tok.pad_token_id
        if not all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in model.parameters()):
            raise ValueError('Model/runtime is not CPU FP32')
    load_seconds = time.perf_counter() - started
    for index, (entry, prompt, prefix, baseline, baseline_hash) in enumerate(rows):
        check_history()
        check_rows()
        if memory_stop():
            raise MemoryError('Insufficient memory before continuation')
        conditioning = prompt + prefix
        input_ids = torch.tensor([conditioning], dtype=torch.long)

        class Budget(StoppingCriteria):
            reason = None

            def __call__(self, input_ids, scores, **kwargs):
                if time.perf_counter() - start >= prior.WALL:
                    self.reason = 'wall_timeout'
                if memory_stop():
                    self.reason = 'resource_stop'
                return torch.full((input_ids.shape[0],), self.reason is not None, dtype=torch.bool)

        budget = Budget()
        start = time.perf_counter()
        with common.MemoryMonitor() as monitor, torch.inference_mode():
            result = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                max_new_tokens=SUFFIX, do_sample=False, num_beams=1, use_cache=True,
                eos_token_id=EOS, pad_token_id=tok.pad_token_id, return_dict_in_generate=True,
                output_scores=False, stopping_criteria=StoppingCriteriaList([budget]))
        elapsed = time.perf_counter() - start
        suffix = continuation(result.sequences[0].tolist(), conditioning)
        generated = prefix + suffix
        parse = prior.score(tok, generated, 'on', entry['gt'], EOS, budget.reason, parser, extractor)
        # The legacy strict metric assumes the model generated the close. That
        # assumption is false here. Keep natural EOS independent of closure.
        parse.pop('strict')
        parse.pop('strict_correct')
        parse.pop('normal_termination')
        eos = suffix[-1] == EOS
        record = dict(sample=entry, index=index, baseline_record_sha256=baseline_hash,
                      baseline={k: baseline[k] for k in ('correct', 'valid_close', 'eos_terminated', 'stop_reason',
                                                         'final_text', 'max_new_tokens')},
                      original_thinking_prefix_ids=prefix[:-1],
                      original_thinking_prefix_text=tok.decode(prefix[:-1], skip_special_tokens=False,
                                                                clean_up_tokenization_spaces=False),
                      model_continuation_ids=suffix, injected_close_token=CLOSE,
                      injected_close_position_one_based=PREFIX+1, natural_thinking_close=False,
                      synthetic_thinking_close=True, natural_eos=eos,
                      correct_final_and_natural_eos=eos and parse['correct'] is True and budget.reason is None,
                      total_trajectory_tokens=len(generated), new_model_tokens_this_run=len(suffix),
                      conditioning_ids_sha256=prior.digest(conditioning),
                      seconds_with_prefix_prefill=elapsed, memory=monitor.as_dict(), result=parse)
        prior.publish(OUTPUT / 'records' / f'{index:02d}.json', record)
        print(f"{entry['sample_id']}: {parse['stop_reason']} final={parse['pred']!r} "
              f"correct={parse['correct']} tokens={len(suffix)}", flush=True)
        if parse['stop_reason'] not in ('eos', 'max_new_tokens'):
            raise RuntimeError('Abnormal stop recorded; refusing further continuations')
    prior.publish(OUTPUT / 'runtime.json', dict(load_seconds=load_seconds, load_memory=load_memory.as_dict(),
                  wall_seconds=time.perf_counter() - started))


if __name__ == '__main__':
    main()
