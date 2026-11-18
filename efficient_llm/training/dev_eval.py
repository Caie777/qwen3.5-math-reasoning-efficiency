"""Independent, checkpoint-bound TRAIN-dev evaluation; never trains or resamples.

CLI integration: ``dev(args)`` needs only ``args.experiment_dir``. Outputs use
the legacy run() paths/evaluator, or an explicit separate attempt subdirectory.
There is no protocol override, resume, repair, scoring change, or overwrite.
"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path

import efficient_llm.training.runner as experiment  # noqa: E402
from efficient_llm.training.evaluation_runner import check_evaluation_rows, evaluate_samples  # noqa: E402
from efficient_llm.training.sampling import validate_sampling_identity  # noqa: E402


@contextmanager
def _writer_lock(root):
    # Keep the inode: deleting a lock file could let two writers hold two locks.
    fd = os.open(root / '.dev_evaluation.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('TRAIN-dev writer is already active') from exc
        yield
    finally:
        os.close(fd)


def _validate_protocol(spec, provenance):
    if spec.get('phase') != 'screening':
        raise ValueError('dev requires a TRAIN/dev screening checkpoint')
    for key in ('seed', 'sampling_seed'):
        value = spec.get(key)
        if type(value) is not int or value < 0 or provenance.get(key) != value:
            raise ValueError(f'dev recorded {key} identity mismatch')
    if spec.get('max_new_tokens') != 256:
        raise ValueError('dev requires the recorded greedy max_new_tokens=256 protocol')
    decoding = provenance.get('decoding', {})
    if decoding.get('enable_thinking') is not False:
        raise ValueError('dev requires recorded enable_thinking=False')
    explicit = decoding.get('explicit_generation_kwargs', {})
    required = {'max_new_tokens': 256, 'do_sample': False, 'temperature': 0., 'top_p': 1., 'top_k': 0}
    if any(explicit.get(key) != value for key, value in required.items()):
        raise ValueError('dev recorded generation protocol is not greedy256')
    _validate_generation_config(decoding.get('model_generation_config', {}))
    if not isinstance(spec.get('sampling_identity'), dict) or not spec['sampling_identity']:
        raise ValueError('dev requires a frozen sampling_identity, not a fresh selection')


def _validate_generation_config(config):
    for key in ('num_beams', 'num_beam_groups', 'num_return_sequences'):
        if config.get(key, 1) not in (None, 1):
            raise ValueError('dev requires greedy single-sequence generation')
    if config.get('penalty_alpha') is not None:
        raise ValueError('dev does not allow contrastive-search generation')


def _completed_result(raw_path, summary_path, samples, context):
    present = [path.exists() or path.is_symlink() for path in (raw_path, summary_path)]
    if not any(present):
        return None
    if not all(present):
        raise ValueError('incomplete existing TRAIN-dev outputs; refusing overwrite or resume')
    if any(path.is_symlink() or not path.is_file() for path in (raw_path, summary_path)):
        raise ValueError('TRAIN-dev outputs must be regular nonsymlink files')
    raw = raw_path.read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('existing TRAIN-dev raw has an incomplete trailing line')
    rows = [json.loads(line) for line in raw.splitlines()]
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    integrity = check_evaluation_rows(rows, summary)
    if summary.get('integrity') != integrity:
        raise ValueError('existing TRAIN-dev integrity receipt mismatch')
    config = summary.get('config', {})
    if any(config.get(key) != value for key, value in {
        'phase': 'screening', 'dataset': 'openai/gsm8k', 'split': 'train',
        'max_new_tokens': 256, 'sample_ids': context['dev_ids'],
    }.items()):
        raise ValueError('existing TRAIN-dev selection/protocol mismatch')
    old_context = summary.get('context', {})
    # Legacy run() has no experiment_identity key; its complete provenance still
    # binds config/base/tokenizer/adapter/residual identity and decoding protocol.
    for key, expected in context.items():
        if key == 'experiment_identity' and key not in old_context:
            continue
        if old_context.get(key) != expected:
            raise ValueError(f'existing TRAIN-dev context/identity mismatch: {key}')
    if len(rows) != len(samples):
        raise ValueError('existing TRAIN-dev row count differs from frozen selection')
    from efficient_llm.evaluation.legacy_gsm8k import extract_ground_truth  # noqa: E402
    for row, source in zip(rows, samples):
        if (row.get('sample_id') != source['sample_id'] or row.get('question') != source['question']
                or row.get('gt') != extract_ground_truth(source['answer'])):
            raise ValueError('existing TRAIN-dev source content differs from frozen selection')
    return {**summary, 'status': 'completed', 'completed': True, 'already_completed': True,
            'zero_generation': True, 'rows_generated_this_invocation': 0}


def dev(args):
    """Evaluate one saved adapter on its original frozen TRAIN-dev selection.

    Production configs use the fixed dev256; smaller, already-bound historical
    or smoke configs keep their own counts. No count/seed override is accepted.
    Completed legacy or new results are validated and returned without loading
    a model. Partial/mismatched outputs are retained byte-for-byte and rejected.
    """
    root = Path(args.experiment_dir).resolve()
    spec, provenance, identity, adapter = experiment._evaluation_checkpoint(root)
    _validate_protocol(spec, provenance)
    samples = experiment._sample(spec)
    validate_sampling_identity(samples, provenance.get('sampling') or {})
    sampling_path = root / 'sampling.json'
    validate_sampling_identity(samples, json.loads(sampling_path.read_text(encoding='utf-8')))
    manifest = samples['manifest']
    if (manifest.get('split') != 'train' or manifest.get('sampling_seed') != spec['sampling_seed']
            or len(samples['dev_rows']) != spec['dev_samples']):
        raise ValueError('dev sampling split/seed/count differs from recorded configuration')
    context = {'phase': 'screening', 'dataset_split': 'train',
               'train_ids': manifest['train_sample_ids'], 'dev_ids': manifest['dev_sample_ids'],
               'data_hash': manifest['dev_content_sha256'], 'provenance': provenance,
               'experiment_identity': identity}
    requested_output = getattr(args, 'output_dir', None)
    if requested_output:
        output = Path(requested_output).resolve()
        if (not output.is_relative_to(root) or output == root
                or any(output.is_relative_to(root / child) for child in ('adapter', 'init', 'full_verification'))):
            raise ValueError('dev output-dir must be a separate subdirectory of this checkpoint, not weights/full test')
        output.mkdir(parents=True, exist_ok=True)
        raw_path, summary_path = output / 'eval.jsonl', output / 'summary.json'
    else:
        raw_path, summary_path = root / 'dev_eval.jsonl', root / 'dev_summary.json'
    with _writer_lock(root):
        result = _completed_result(raw_path, summary_path, samples['dev_rows'], context)
        if result is None:
            experiment.configure_runtime(spec['threads'], spec['seed'])
            model, tokenizer = experiment.load_model(spec['model_name_or_path'], adapter_path=str(adapter))
            actual = experiment.runtime_identity(spec['model_name_or_path'], tokenizer)
            if any(actual.get(key) != provenance.get(key) for key in ('base_identity', 'tokenizer_identity')):
                raise ValueError('loaded dev base/tokenizer identity differs from checkpoint')
            _validate_generation_config(model.generation_config.to_dict())
            if tokenizer.pad_token_id != provenance['decoding']['explicit_generation_kwargs'].get('pad_token_id'):
                raise ValueError('loaded dev tokenizer pad identity differs from checkpoint')
            model.eval()
            model.config.use_cache = True
            result = evaluate_samples(model, tokenizer, samples['dev_rows'], raw_path, summary_path,
                split='train', max_new_tokens=256, context=context)
        experiment.safe_sync_evaluation(raw_path, summary_path, context=context, event='evaluation_completed')
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return result
