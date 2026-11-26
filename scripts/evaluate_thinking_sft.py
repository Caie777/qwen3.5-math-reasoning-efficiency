#!/usr/bin/env python3
"""Local-only paired Qwen CPU evaluation. Parent never imports a model runtime.

Each sample/model gets a fresh, serial subprocess; only the parent publishes
records. An interrupted unpublished sample may be rerun with explicit --resume.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import fcntl
from functools import partial
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
_PUBLIC_PARSER = SCRIPT.with_name('thinking_token_parser.py')
_PUBLIC_EXTRACTOR = ROOT / 'efficient_llm/evaluation/legacy_gsm8k.py'
_PUBLIC_COMMON = ROOT / 'efficient_llm/core/common.py'


def env_path(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def hub_cache():
    """Resolve an explicit or conventional local Hub cache without importing HF."""
    if os.environ.get('HF_HUB_CACHE'):
        return env_path('HF_HUB_CACHE', ROOT)
    if os.environ.get('HUGGINGFACE_HUB_CACHE'):
        return env_path('HUGGINGFACE_HUB_CACHE', ROOT)
    if os.environ.get('HF_HOME'):
        return env_path('HF_HOME', ROOT) / 'hub'
    local = ROOT / '.cache/huggingface/hub'
    return local if local.is_dir() else env_path('XDG_CACHE_HOME', Path.home() / '.cache') / 'huggingface/hub'


OLD = env_path('THINKING_OLD_PROJECT', ROOT.with_name('qwen3.5-0.8b-lora-cpu-inference'))
OUTPUTS = env_path('THINKING_OUTPUTS', ROOT / 'outputs')
PARSER = env_path('THINKING_PARSER', _PUBLIC_PARSER)
EXTRACTOR = env_path('THINKING_EXTRACTOR', _PUBLIC_EXTRACTOR)
COMMON = env_path('THINKING_COMMON', _PUBLIC_COMMON)
SNAPSHOT = env_path('THINKING_SNAPSHOT', hub_cache() / 'models--Qwen--Qwen3.5-0.8B/snapshots' / REVISION)
THREADS, SEED, WALL, CHILD_TIMEOUT = 4, 3407, 600, 900
CAP = {'on': 1024, 'off': 256}
MODELS = ('Base', 'adapter')
MEMORY_FRACTION, MIN_AVAILABLE = .90, 256 * 1024 * 1024
PROMPT_SUFFIX = '\nPlease solve step by step and end with "#### <number>".'


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(dump(value).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def publish(path, obj):
    """Fsync a complete value and link it into place without replacing anything."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(dump(obj) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(temp)


def immutable_json(path, obj):
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f'Existing artifact differs: {path}')
    else:
        publish(path, obj)


def _load_source(name, path, env_name):
    if not path.is_file():
        raise FileNotFoundError(f'{env_name} Python source missing: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'{env_name} must identify a Python source file: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_common():
    if COMMON == _PUBLIC_COMMON:
        from efficient_llm.core import common
        return common
    return _load_source('_thinking_common', COMMON, 'THINKING_COMMON')


def legacy_parser():
    """Load the public token parser or explicit trusted historical Python sources."""
    if EXTRACTOR == _PUBLIC_EXTRACTOR:
        from efficient_llm.evaluation import legacy_gsm8k as extractor
    else:
        extractor = _load_source('_thinking_extractor', EXTRACTOR, 'THINKING_EXTRACTOR')
    if PARSER == _PUBLIC_PARSER:
        parser = _load_source('_thinking_token_parser', PARSER, 'THINKING_PARSER')
        parser.parse_output = partial(parser.parse_output, extractor=extractor)
    else:
        # The historical parser imports a top-level eval_gsm8k. Bind it to
        # the selected source only during import, without polluting the caller.
        previous = sys.modules.get('eval_gsm8k')
        previous_path = sys.path[:]
        sys.modules['eval_gsm8k'] = extractor
        try:
            parser = _load_source('_thinking_legacy_parser', PARSER, 'THINKING_PARSER')
        finally:
            sys.path[:] = previous_path
            if previous is None:
                sys.modules.pop('eval_gsm8k', None)
            else:
                sys.modules['eval_gsm8k'] = previous
    return parser, extractor


def load_dev(data, extractor):
    seen_ids, seen_questions = set(), set()
    splits = {}
    for mode, required in [('on', 16), ('off', 8)]:
        src = data.get('dev_' + mode)
        if not isinstance(src, list) or len(src) != required:
            raise ValueError(f'dev_{mode} must contain {required} rows')
        splits[mode] = []
        for row in src:
            sid, question, answer = (row.get(k) for k in ('sample_id', 'question', 'answer'))
            if type(sid) not in (int, str) or not str(sid).strip():
                raise ValueError('Invalid sample_id')
            if not isinstance(question, str) or not question.strip() or not isinstance(answer, str):
                raise ValueError(f'Invalid question/answer in sample {sid}')
            gt = extractor.extract_ground_truth(answer) if '####' in answer else extractor.normalize_number(answer)
            if gt is None:
                raise ValueError(f'Question {sid}: answer must contain a final marker or be a standalone number')
            qkey = ' '.join(question.casefold().split())
            if str(sid) in seen_ids or qkey in seen_questions:
                raise ValueError(f'Duplicate dev sample or question: {sid}')
            seen_ids.add(str(sid))
            seen_questions.add(qkey)
            splits[mode].append({'sample_id': sid, 'question': question, 'answer': answer, 'gt': gt})
    return splits


def files_under(path):
    return sorted(x for x in path.rglob('*') if x.is_file())


def inventory(bundles):
    """Content hashes once per invocation; stat seal checked around each worker."""
    def stamp(p):
        st = p.stat()
        return (str(p.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    def paths():
        return {name: ([p] if p.is_file() else files_under(p)) for name, p in bundles.items()}

    def stamps(groups):
        return {name: [(str(p), stamp(p)) for p in files] for name, files in groups.items()}

    initial = paths()
    if any(not files for files in initial.values()):
        raise FileNotFoundError('Missing files in evaluation identity: ' + str(bundles))
    seal = stamps(initial)
    hashes = {}
    for name, files in initial.items():
        parent = bundles[name] if bundles[name].is_dir() else bundles[name].parent
        hashes[name] = {}
        for path in files:
            with path.open('rb') as f:
                hashes[name][str(path.relative_to(parent))] = hashlib.file_digest(f, 'sha256').hexdigest()

    def check():
        if stamps(paths()) != seal:
            raise RuntimeError('An evaluation input changed during the invocation; refusing to mix records')

    # Some WSL mounts coalesce stat timestamps. Rehash small mutable inputs
    # at each boundary; large frozen snapshot files get full hashes on entry
    # and resume, plus the inexpensive inode/stat seal around each worker.
    small = [(path, hashes[name][path.name if bundles[name].is_file() else str(path.relative_to(bundles[name]))])
             for name, files in initial.items() if name != 'snapshot'
             for path in files if path.stat().st_size <= 64 * 1024 * 1024]

    def check_small_and_stats():
        check()
        for path, expected in small:
            with path.open('rb') as f:
                actual = hashlib.file_digest(f, 'sha256').hexdigest()
            if actual != expected:
                raise RuntimeError(f'An evaluation input changed during the invocation: {path}')

    check_small_and_stats()
    return hashes, check_small_and_stats


def parse_off(tok, ids, parser, extractor, eos, cap):
    """Off prompt closes an empty thinking span in the prompt, not generation."""
    markers = parser.boundary_ids(tok)
    special = set(tok.all_special_ids) | {eos, tok.pad_token_id}
    first_eos, errors, final, boundaries, extras, unparsed = None, [], [], [], [], []
    for i, token in enumerate(ids):
        if token in markers.values():
            boundaries.append(token)
            errors.append('generated_thinking_boundary_in_off_mode')
        elif token in special:
            extras.append(token)
            if token == eos:
                if first_eos is None:
                    first_eos = i
                else:
                    errors.append('extra_eos')
            elif first_eos is None or token != tok.pad_token_id:
                errors.append('unexpected_special_token')
        elif first_eos is None:
            final.append(token)
        else:
            unparsed.append(token)
            errors.append('ordinary_text_after_eos')
    text = tok.decode(final, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    valid = not errors
    produced = valid and bool(text.strip())
    pred = extractor.extract_prediction(text) if produced else None
    return dict(status='parse_error' if errors else ('completed' if produced else 'unfinished'),
                parse_error=not valid, errors=sorted(set(errors)), entered_thinking=False,
                thinking_ended=False, observed_close_boundary=markers['close'] in boundaries,
                final_answer_produced=produced, final_parseable=pred is not None, pred=pred,
                normal_termination=valid and first_eos is not None,
                termination_evidence={'first_eos_generated_index': first_eos, 'accepted_eos_token_ids': [eos]},
                limit_hit=len(ids) >= cap, max_new_tokens=cap, generated_tokens=len(ids),
                thinking_text='', thinking_tokens=0, thinking_ids=[],
                final_text=text if valid else '', final_ids=final, final_tokens=len(final),
                raw_final_candidate_for_audit_only=text, boundary_tokens=len(boundaries),
                special_tokens=len(extras), unparsed_tokens=len(unparsed),
                repetition=parser.repetition_heuristic([]))


def score(tok, ids, mode, gt, eos, stop_override, parser, extractor):
    cap = CAP[mode]
    if mode == 'on':
        parsed = parser.parse_output(tok, ids, prompt_thinking_open=True, max_new_tokens=cap, eos_token_ids=[eos])
    else:
        parsed = parse_off(tok, ids, parser, extractor, eos, cap)
    eos_terminated = bool(ids and ids[-1] == eos)
    stop_reason = stop_override or ('eos' if eos_terminated else ('max_new_tokens' if len(ids) >= cap else 'other_stop'))
    strict = (parsed['normal_termination'] and eos_terminated and parsed['final_answer_produced']
              and parsed['final_parseable'] and stop_reason == 'eos'
              and (mode == 'off' or parsed['thinking_ended']))
    # A valid, parseable final may already be correct when generation hits its cap
    # before EOS. It does not count as a strict (normally completed) answer.
    correct = parsed['pred'] == gt if parsed['final_answer_produced'] and parsed['final_parseable'] else None
    internal = extractor.extract_ground_truth(parsed['thinking_text']) if mode == 'on' else None
    parts = ('thinking_tokens', 'final_tokens', 'boundary_tokens', 'special_tokens', 'unparsed_tokens')
    if sum(parsed[k] for k in parts) != len(ids):
        raise RuntimeError('Token accounting mismatch')
    return {**parsed, 'valid_close': parsed['thinking_ended'] if mode == 'on' else None,
            'eos_terminated': eos_terminated, 'stop_reason': stop_reason,
            'strict': bool(strict), 'correct': correct, 'strict_correct': bool(strict) and correct is True,
            'thinking_internal_marker_pred': internal,
            'thinking_internal_marker_matches_gt': (internal == gt) if internal is not None else None,
            'final_exact_repetition': parser.repetition_heuristic(parsed['final_ids']),
            'raw_generated_ids': ids,
            'raw_generated_text': tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)}


def offline_env():
    return {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'HF_DATASETS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': str(THREADS), 'MKL_NUM_THREADS': str(THREADS),
            'TOKENIZERS_PARALLELISM': 'false', 'CUDA_VISIBLE_DEVICES': ''}


def evaluate_one(req):
    # Both paths are local and passed with local_files_only even in offline subprocesses.
    os.environ.update(offline_env())
    parser, extractor = legacy_parser()
    common = runtime_common()
    import psutil
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    if common.BASE_MODEL_REVISION != REVISION or common.math_prompt('') != PROMPT_SUFFIX:
        raise RuntimeError('Legacy model/prompt contract mismatch')
    if not SNAPSHOT.is_dir():
        raise FileNotFoundError(SNAPSHOT)
    process = psutil.Process()

    def at_memory_stop():
        vm = psutil.virtual_memory()
        return process.memory_info().rss >= vm.total * MEMORY_FRACTION or vm.available < MIN_AVAILABLE

    if at_memory_stop():
        raise MemoryError('Insufficient memory before model load')
    common.configure_runtime(THREADS, SEED)
    started = time.perf_counter()
    with common.MemoryMonitor() as load_mem:
        tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True, trust_remote_code=False)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = 'right'
        model = AutoModelForCausalLM.from_pretrained(str(SNAPSHOT), dtype=torch.float32,
                    attn_implementation='sdpa', local_files_only=True, trust_remote_code=False).to('cpu')
        eos = tok.eos_token_id
        if eos != 248046 or parser.boundary_ids(tok) != {'open': 248068, 'close': 248069}:
            raise RuntimeError('Frozen Qwen boundary or stop token mismatch')
        for conf in (model.config, model.generation_config):
            conf.eos_token_id = eos
            conf.pad_token_id = tok.pad_token_id
        if req['model'] == 'adapter':
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, req['adapter_path'], is_trainable=False, local_files_only=True)
        model.eval()
        if not all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in model.parameters()):
            raise RuntimeError('Expected all CPU float32 model/adapter parameters')
    load_seconds = time.perf_counter() - started
    if at_memory_stop():
        raise MemoryError('Memory stop threshold reached after model load')
    mode = req['mode']
    prompt = common.math_prompt(req['entry']['question'])
    rendered = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=(mode == 'on'))
    prefill = '<think>\n' if mode == 'on' else '<think>\n\n</think>\n\n'
    if not rendered.endswith('<|im_start|>assistant\n' + prefill):
        raise RuntimeError('Frozen Qwen template did not render the expected prefill')
    prep_started = time.perf_counter()
    inputs = tok(rendered, return_tensors='pt', add_special_tokens=False)
    prompt_ids = inputs['input_ids'][0].tolist()
    tokenize_seconds = time.perf_counter() - prep_started

    class Budget(StoppingCriteria):
        reason = None
        last_check = 0.

        def __call__(self, input_ids, scores, **kwargs):
            elapsed = time.perf_counter() - generation_started
            if elapsed >= WALL:
                self.reason = 'wall_timeout'
            if elapsed - self.last_check >= .5:
                self.last_check = elapsed
                if at_memory_stop():
                    self.reason = 'resource_stop'
            return torch.full((input_ids.shape[0],), self.reason is not None, dtype=torch.bool)

    budget = Budget()
    generation_started = time.perf_counter()
    with common.MemoryMonitor() as gen_mem, torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=CAP[mode], do_sample=False, num_beams=1,
                    use_cache=True, eos_token_id=eos, pad_token_id=tok.pad_token_id,
                    return_dict_in_generate=True, output_scores=False,
                    stopping_criteria=StoppingCriteriaList([budget]))
    elapsed = time.perf_counter() - generation_started
    sequence = generated.sequences[0].tolist()
    if sequence[:len(prompt_ids)] != prompt_ids:
        raise RuntimeError('Model returned a sequence with unexpected prompt prefix')
    ids = sequence[len(prompt_ids):]
    if len(ids) > CAP[mode]:
        raise RuntimeError('Model exceeded recorded token budget')
    return {**score(tok, ids, mode, req['entry']['gt'], eos, budget.reason, parser, extractor),
            'prompt_sha256': digest(prompt), 'rendered_chat_sha256': digest(rendered),
            'input_ids_sha256': digest(prompt_ids), 'prompt_tokens': len(prompt_ids),
            'prompt_thinking_open': mode == 'on', 'generate_call_seconds': elapsed,
            'tokenization_seconds': tokenize_seconds, 'load_seconds': load_seconds,
            'tokens_per_second': len(ids) / elapsed if elapsed else None,
            'load_memory': load_mem.as_dict(), 'generation_memory': gen_mem.as_dict(),
            'wall_limit_seconds': WALL, 'threads': THREADS, 'do_sample': False, 'seed': SEED}


def subprocess_worker(req):
    completed = subprocess.run([sys.executable, '-B', str(SCRIPT), '--worker'], input=dump(req),
                text=True, encoding='utf-8', stdout=subprocess.PIPE, check=True,
                timeout=CHILD_TIMEOUT, env=offline_env())
    return json.loads(completed.stdout)


def counts(rows):
    keys = ('valid_close', 'final_answer_produced', 'final_parseable', 'eos_terminated',
            'strict', 'correct', 'strict_correct', 'limit_hit', 'parse_error', 'thinking_internal_marker_matches_gt')
    return {**{k: sum(row.get(k) is True for row in rows) for k in keys},
            'n': len(rows), 'thinking_exact_repetition':
            sum(row.get('repetition', {}).get('suspected_repetition') is True for row in rows)}


def make_gate(first):
    base, adapter = (counts(first[m]) for m in MODELS)
    if base['n'] != 8 or adapter['n'] != 8:
        raise ValueError('Gate requires exactly eight paired On rows')
    strict_delta = adapter['strict'] - base['strict']
    strict_correct_delta = adapter['strict_correct'] - base['strict_correct']
    correct_delta = adapter['correct'] - base['correct']
    return {'expand_on': strict_correct_delta > 0 and correct_delta >= 0,
            'strict_delta': strict_delta, 'strict_correct_delta': strict_correct_delta, 'correct_delta': correct_delta,
            'rule': 'strict_correct_delta > 0 and correct_delta >= 0', 'counts': {'Base': base, 'adapter': adapter}}


def run_trial(out, identity, dev, adapter_path, *, resume=False, worker=subprocess_worker, check=lambda: None):
    if resume:
        if not out.is_dir():
            raise FileNotFoundError(f'No run to resume: {out}')
    else:
        out.mkdir(exist_ok=False)
    directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {'run_id': digest(identity), 'identity': identity}
        mp = out / 'manifest.json'
        if resume and not mp.is_file():
            raise ValueError(f'Missing manifest: {mp}')
        immutable_json(mp, manifest)
        check()
        cursor = set()

        def pair(mode, begin, end, records):
            for i in range(begin, end):
                current = []
                entry = dev[mode][i]
                for label in MODELS:
                    key = f'{mode}/{label}/{i}'
                    path = out / 'records' / mode / label / f'{i:02d}.json'
                    cursor.add(path)
                    header = {'run_id': manifest['run_id'], 'record_key': key, 'mode': mode,
                              'index': i, 'model': label, 'entry': entry}
                    if path.exists():
                        row = read_json(path)
                        if row.get('header') != header or row.get('record_sha256') != digest(row.get('result')):
                            raise ValueError(f'Resume record identity/digest mismatch: {path}')
                        result = row['result']
                    else:
                        check()
                        result = worker({**header, 'adapter_path': str(adapter_path)})
                        check()
                        publish(path, {'header': header, 'result': result, 'record_sha256': digest(result)})
                        print(f'{key}: {result["stop_reason"]} strict={result["strict"]} correct={result["correct"]}', flush=True)
                    if result['stop_reason'] in ('wall_timeout', 'resource_stop', 'other_stop'):
                        raise RuntimeError(f'{key}: abnormal stop recorded, no further evaluation')
                    current.append(result)
                    records[label].append(result)
                for k in ('input_ids_sha256', 'rendered_chat_sha256', 'prompt_sha256', 'max_new_tokens'):
                    if current[0][k] != current[1][k]:
                        raise RuntimeError(f'Unpaired {k} at {mode} index {i}')

        on = {m: [] for m in MODELS}
        off = {m: [] for m in MODELS}
        pair('on', 0, 8, on)
        gate = make_gate(on)
        immutable_json(out / 'gate.json', {**gate, 'run_id': manifest['run_id']})
        pair('off', 0, 8, off)
        if gate['expand_on']:
            pair('on', 8, 16, on)
        if set((out / 'records').rglob('*.json')) != cursor:
            raise ValueError('Unexpected records outside the evaluated sequence')
        summary = {'run_id': manifest['run_id'], 'gate': gate,
                   'on': {m: counts(on[m]) for m in MODELS}, 'off': {m: counts(off[m]) for m in MODELS}}
        immutable_json(out / 'summary.json', summary)
        return summary
    finally:
        os.close(directory)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=OUTPUTS / 'thinking_sft_minimal_v1')
    cli.add_argument('--resume', action='store_true', help='use only records matching the same immutable identity')
    cli.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        req = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            result = evaluate_one(req)
        print(dump(result))
        return
    sys.dont_write_bytecode = True
    root = args.root.resolve()
    adapter = root / 'adapter'
    data = root / 'data.json'
    if not (adapter / 'adapter_config.json').is_file() or not (adapter / 'adapter_model.safetensors').is_file():
        raise FileNotFoundError(f'Expected a saved PEFT safetensors adapter at {adapter}')
    if not SNAPSHOT.is_dir():
        raise FileNotFoundError(f'Frozen local base snapshot missing: {SNAPSHOT}; set THINKING_SNAPSHOT')
    out = root / 'evaluation_v1'
    if out.exists() != args.resume:
        raise ValueError('Output exists: use --resume; for a new run the output must not exist' if out.exists()
                         else '--resume requires a pre-existing output')
    paths = {'data': data, 'adapter': adapter, 'snapshot': SNAPSHOT, 'script': SCRIPT,
             'parser': PARSER, 'legacy_extractor': EXTRACTOR, 'legacy_common': COMMON}
    hashes, check = inventory(paths)
    _, extractor = legacy_parser()
    dev = load_dev(read_json(data), extractor)
    check()
    identity = {'schema_version': 1, 'paths': {k: str(v) for k, v in paths.items()}, 'sha256': hashes,
                'base_revision': REVISION, 'runtime_versions': {p: importlib.metadata.version(p)
                    for p in ('torch', 'transformers', 'peft', 'psutil', 'numpy', 'tokenizers')},
                'python': sys.version, 'python_executable': sys.executable,
                'protocol': {'threads': THREADS, 'seed': SEED, 'dtype': 'float32', 'attention': 'sdpa',
                             'mode_caps': CAP, 'do_sample': False, 'eos_token_id': 248046,
                             'wall_limit_seconds': WALL, 'process_timeout_seconds': CHILD_TIMEOUT,
                             'memory_fraction': MEMORY_FRACTION, 'min_available_bytes': MIN_AVAILABLE}}
    print(dump(run_trial(out, identity, dev, adapter, resume=args.resume, check=check)), flush=True)


if __name__ == '__main__':
    main()
