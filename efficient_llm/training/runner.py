#!/usr/bin/env python3
"""Config-driven CPU PEFT screening. No batch scheduler, sweep or auto full test.

run: one new train/dev experiment; prepare-guided/import-guided: explicit artifact
operations; verify: independent opt-in existing frozen full protocol. Methods are
Vanilla LoRA, guided TaRA/hybrid, and native PEFT DoRA (unguided, no continuation
or epoch snapshots). Historical entrypoints and outputs are never edited or used
as writable experiment paths.
"""
import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.core.common import ROOT, configure_runtime, load_model, write_json  # noqa: E402
from efficient_llm.training.config import ExperimentSpec, OUTPUT_ROOT, create_run_directory, experiment_id, resolve_spec, spec_hash  # noqa: E402
from efficient_llm.training.sampling import sample_train_dev, validate_sampling_identity  # noqa: E402
from efficient_llm.training.placement import resolve_placement  # noqa: E402
from efficient_llm.training.runtime import file_record, inventory_model, load_train_dataset, runtime_identity, save_residuals, train_adapter  # noqa: E402

from efficient_llm.training.tracking.hooks import safe_sync_experiment, safe_sync_evaluation  # noqa: E402

OUTPUT = OUTPUT_ROOT


FROZEN_DATA_CONFIG = ROOT / 'outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json'
PUBLIC_FROZEN_DATA_CONFIG = ROOT / 'configs/research/frozen_train512_dev256_seed3407.json'
PUBLIC_HISTORICAL_TARGETS = ROOT / 'configs/research/historical_targets.json'


def _spec_from_args(args):
    explicit = {}
    if getattr(args, 'config', None):
        path = Path(args.config).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('Configuration must be inside this project')
        explicit = json.loads(path.read_text())
        if 'spec' in explicit:
            explicit = explicit['spec']
        explicit = {k: v for k, v in explicit.items() if k not in {'config_hash', 'experiment_id'}}
    for field in fields(ExperimentSpec):
        value = getattr(args, field.name, None)
        if value is not None:
            explicit[field.name] = value
    raw = {}
    if args.command in ('run', 'plan'):
        # Data defaults are the audited set, not a second random selection.
        data_config = FROZEN_DATA_CONFIG if FROZEN_DATA_CONFIG.is_file() else PUBLIC_FROZEN_DATA_CONFIG
        raw = json.loads(data_config.read_text())
        data_keys = ('train_samples', 'dev_samples', 'sampling_seed', 'dev_pool_size', 'calibration_samples')
        # An intentional custom-data request without its own binding is allowed.
        # An EXPLICIT frozen config's binding is never discarded or rebound.
        if 'sampling_identity' not in explicit and any(
                k in explicit and explicit[k] != raw[k] for k in data_keys):
            raw.pop('sampling_identity', None)
        if explicit.get('steps') is None and explicit.get('epochs') is None:
            raw.update(steps=None, epochs=1.0)
        elif explicit.get('epochs') is not None and explicit.get('steps') is None:
            raw['steps'] = None
    if 'method' not in explicit and args.command in ('import-guided', 'prepare-guided'):
        raw['method'] = 'tara'
    if explicit.get('method', raw.get('method')) == 'dora':
        if args.command not in ('run', 'plan'):
            raise ValueError('DoRA does not support guided calibration/import')
        if explicit.get('parent_experiment', raw.get('parent_experiment')) is not None:
            raise ValueError('DoRA does not support parent adapters/continuation')
    if explicit.get('parent_experiment'):
        if args.command not in ('run', 'plan'):
            raise ValueError('--parent-experiment is for run/plan, not guided calibration/import')
        from efficient_llm.training.continuation import inspect_parent, defaults_from_parent  # noqa: E402
        parent = inspect_parent(explicit['parent_experiment'])
        raw.update(defaults_from_parent(parent))
        if explicit.get('parent_identity') not in (None, parent['identity']):
            raise ValueError('Parent adapter identity differs from the frozen configuration')
        explicit.update(parent_experiment=parent['experiment_path'] or parent['adapter_path'],
                        parent_identity=parent['identity'])
    raw.update(explicit)
    if isinstance(raw.get('target_modules'), str):
        raw['target_modules'] = [s.strip() for s in raw['target_modules'].split(',') if s.strip()]
    return resolve_spec(raw)


def _guard_model_source(model_name):
    # Reject local traversal/absolute paths outside this project BEFORE HF loading.
    candidate = Path(model_name)
    lexical = Path(os.path.abspath(candidate))
    if not lexical.is_relative_to(ROOT):
        raise ValueError('Local model path must remain inside this project')
    if candidate.is_absolute() or model_name.startswith('.') or candidate.exists():
        if not candidate.resolve().is_relative_to(ROOT):
            raise ValueError('Local model symlink points outside this project')


def _sample(spec):
    dataset = load_train_dataset()
    samples = sample_train_dev(dataset, seed=spec['sampling_seed'], train_samples=spec['train_samples'],
        dev_samples=spec['dev_samples'], calibration_samples=spec['calibration_samples'],
        dev_pool_size=spec['dev_pool_size'], split='train', dataset_fingerprint=dataset._fingerprint)
    validate_sampling_identity(samples, spec.get('sampling_identity'))
    return samples


def _calibration_identity(spec, samples):
    return {**samples['manifest']['calibration_identity'],
            'sampling_seed': spec['sampling_seed'], 'seed': spec['sampling_seed'],
            'calibration_max_seq_length': spec['calibration_max_seq_len'],
            'forbidden_dev_ids': samples['manifest']['dev_pool_sample_ids'],
            'train_pool_sample_ids': samples['manifest'].get('train_pool_sample_ids',
                                                          samples['manifest']['train_sample_ids']),
            'dataset_fingerprint': samples['manifest']['dataset_fingerprint']}


def _inventory(model):
    result = inventory_model(model)
    formal_path = ROOT / 'outputs/tara/formal_v1/vanilla/adapter/adapter_config.json'
    if not formal_path.is_file():
        formal_path = PUBLIC_HISTORICAL_TARGETS
    if formal_path.is_file():
        result['formal_adapter_config'] = json.loads(formal_path.read_text())
    return result


def _artifact(spec, samples, identity, targets):
    if not spec['guided_rank']:
        return None
    if not spec['guided_artifact']:
        raise ValueError('Guided methods require --guided-artifact; run NEVER starts calibration. Use prepare-guided explicitly.')
    from efficient_llm.training.initialization import validate_guided_artifact  # noqa: E402
    return validate_guided_artifact(spec['guided_artifact'], target_modules=targets,
        guided_rank=spec['guided_rank'], expected_calibration_identity=_calibration_identity(spec, samples),
        expected_base_identity=identity['base_identity'])


def _bound(spec, model, samples, identity):
    placement = resolve_placement(_inventory(model), spec['placement'], spec['target_modules'] or None)
    if spec.get('parent_experiment'):
        from efficient_llm.training.continuation import inspect_parent, validate_parent  # noqa: E402
        parent = inspect_parent(spec['parent_experiment'])
        if parent['identity'] != spec.get('parent_identity'):
            raise ValueError('Parent adapter changed between configuration and loading')
        validate_parent(parent, spec, placement, identity['base_identity'])
        artifact = None  # Existing adapters never run guided/random initialization.
    else:
        artifact = _artifact(spec, samples, identity, placement['target_modules'])
    manifest = samples['manifest']
    sampling_identity = {k: manifest[k] for k in ('dataset_fingerprint', 'dataset_content_sha256',
        'permutation_sha256', 'train_content_sha256', 'dev_content_sha256', 'calibration_content_sha256', 'dev_pool_size')}
    bound = resolve_spec(spec, artifact_identity=artifact['identity'] if artifact else None,
        resolved_targets=placement['target_modules'], sampling_identity=sampling_identity,
        base_identity=identity['base_identity'])
    return bound, placement, artifact


def plan(args):
    """Actual-tree config inspection only; never attaches/initializes/trains adapters."""
    spec = _spec_from_args(args)
    _guard_model_source(spec['model_name_or_path'])
    samples = _sample(spec)  # Validate frozen IDs/content before loading any model.
    configure_runtime(spec['threads'], spec['seed'])
    model, tokenizer = load_model(spec['model_name_or_path'])
    identity = runtime_identity(spec['model_name_or_path'], tokenizer)
    bound, placement, _ = _bound(spec, model, samples, identity)
    print(json.dumps({'spec': bound, 'config_hash': spec_hash(bound),
        'experiment_id': experiment_id(bound), 'placement': placement,
        'sampling': samples['manifest'], 'execution_started': False}, indent=2, ensure_ascii=False))


def _retry_json(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _complete_adapter(root):
    adapter = Path(root) / 'adapter'
    if _retry_json(adapter / 'adapter_config.json') is None:
        return False
    weights = adapter / 'adapter_model.safetensors'
    if weights.exists():
        from safetensors import safe_open
        try:
            with safe_open(str(weights), framework='pt', device='cpu') as stream:
                return bool(list(stream.keys()))
        except Exception:
            return False  # Partial serialization is retained in the failed-attempt archive.
    binary = adapter / 'adapter_model.bin'
    return binary.is_file() and binary.stat().st_size > 0


def _claim_run_directory(bound, output_root=None, *, retry_failed=False):
    """Retry starts fresh; atomically ARCHIVE, never delete, an eligible failed run."""
    import fcntl
    import psutil
    parent = Path(output_root).resolve() if output_root is not None else OUTPUT.resolve()
    if not parent.is_relative_to(OUTPUT.resolve()):
        raise ValueError('Experiment outputs must stay below outputs/peft_experiments')
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / experiment_id(bound)
    expected_hash = spec_hash(bound)
    # Serialize claim/retry. The live owner marker also protects the interval
    # after this lock is released and before status/config are fully written.
    with (parent / ('.' + target.name + '.claim.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.is_symlink():
            raise ValueError('Refusing a symlink experiment directory')
        archived = None
        try:
            root = create_run_directory(bound, parent)
        except FileExistsError:
            if not retry_failed:
                raise
            status = _retry_json(target / 'status.json') or {}
            if status.get('status') == 'completed' or (target / 'dev_summary.json').exists() or _complete_adapter(target):
                raise ValueError('Retry forbidden: completed status, adapter or dev summary already exists')
            owner = _retry_json(target / '.attempt_owner.json') or {}
            if owner.get('config_hash') not in (None, expected_hash):
                raise ValueError('Retry experiment identity mismatch')
            if status.get('status') != 'failed' and owner.get('pid'):
                try:
                    alive = psutil.Process(owner['pid']).create_time() == owner.get('process_start_time')
                except psutil.NoSuchProcess:
                    alive = False
                except psutil.AccessDenied:
                    alive = True  # Unknown ownership is not permission to retry a live run.
                if alive:
                    raise ValueError('Retry forbidden while the original screening process is alive')
            old = _retry_json(target / 'config.json')
            if old is not None:
                recorded = old.get('config_hash')
                old_spec = {k: v for k, v in old.items() if k not in {'config_hash', 'experiment_id'}}
                if recorded != expected_hash or spec_hash(old_spec) != expected_hash:
                    raise ValueError('Retry configuration/hash differs from the failed experiment')
            index = 1
            while (parent / f'{target.name}.failed-attempt-{index:04d}').exists():
                index += 1
            archived = parent / f'{target.name}.failed-attempt-{index:04d}'
            os.rename(target, archived)
            root = create_run_directory(bound, parent)
        owner = {'pid': os.getpid(), 'process_start_time': psutil.Process().create_time(),
                 'config_hash': expected_hash, 'archived_failed_attempt': str(archived) if archived else None}
        with (root / '.attempt_owner.json').open('x') as stream:
            stream.write(json.dumps(owner, indent=2) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return root


def _assert_adapter_targets(model, spec, placement):
    """Fail closed if PEFT suffix matching installed extra/missing LoRA modules."""
    from peft.tuners.lora import LoraLayer
    expected = placement['target_modules']
    manifest = spec['resolved_target_modules']
    if (not expected or len(set(expected)) != len(expected)
            or len(set(manifest)) != len(manifest) or set(expected) != set(manifest)):
        raise RuntimeError('Adapter target manifest differs from placement')
    targets = {}
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            # get_peft_model adds exactly this wrapper prefix to original paths.
            canonical = name.removeprefix('base_model.model.')
            if canonical in targets:
                raise RuntimeError('Duplicate canonical PEFT adapter target')
            targets[canonical] = (name, module)
    if set(targets) != set(expected):
        raise RuntimeError('Actual PEFT adapter targets differ from manifest/placement')
    return targets


def _dora_initialization_report(model, spec, placement, *, adapter_name='default'):
    """Validate native PEFT DoRA without rewriting any initialized parameter.

    Keep the ordinary initialization-report schema, but do not call the guided
    initializer: its ordinary-LoRA-only target guards intentionally reject DoRA.
    Budget = rank * sum(in_features + out_features) + sum(out_features).
    """
    import math
    import torch
    from torch import nn
    if spec['method'] != 'dora' or spec['guided_rank'] != 0:
        raise RuntimeError('Native DoRA requires method=dora and guided_rank=0')
    targets = _assert_adapter_targets(model, spec, placement)
    selected = placement['selected_modules']
    shapes = {entry['name']: tuple(entry['weight_shape']) for entry in selected}
    if len(shapes) != len(selected) or set(shapes) != set(targets):
        raise RuntimeError('DoRA selected Linear shapes differ from placement targets')
    if set(model.peft_config) != {adapter_name} or not model.peft_config[adapter_name].use_dora:
        raise RuntimeError('DoRA requires one native PEFT DoRA adapter')
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('DoRA initialization requires no existing gradients')
    reports, allowed = {}, {}
    per_rank, magnitudes = 0, 0
    for canonical, (name, module) in sorted(targets.items()):
        if (not isinstance(module.base_layer, nn.Linear) or module.merged
                or module.fan_in_fan_out or module.disable_adapters
                or set(module.lora_A) != {adapter_name} or set(module.lora_B) != {adapter_name}
                or set(module.lora_magnitude_vector) != {adapter_name}
                or list(module.active_adapters) != [adapter_name]
                or module.use_dora != {adapter_name: True}):
            raise RuntimeError(f'DoRA requires enabled unmerged single-adapter Linear: {canonical}')
        la, lb = module.lora_A[adapter_name], module.lora_B[adapter_name]
        if not isinstance(la, nn.Linear) or not isinstance(lb, nn.Linear) or la.bias is not None or lb.bias is not None:
            raise RuntimeError(f'DoRA requires bias-free Linear factors: {canonical}')
        a, b, w = la.weight, lb.weight, module.base_layer.weight
        magnitude = module.lora_magnitude_vector[adapter_name].weight
        out_features, in_features = shapes[canonical]
        if (tuple(w.shape) != shapes[canonical] or tuple(a.shape) != (spec['rank'], in_features)
                or tuple(b.shape) != (out_features, spec['rank'])
                or tuple(magnitude.shape) != (out_features,)):
            raise RuntimeError(f'DoRA factor/magnitude dimensions differ from selected Linear: {canonical}')
        if not all(t.device.type == 'cpu' and t.dtype == torch.float32 and torch.isfinite(t).all()
                   for t in (a, b, w, magnitude)):
            raise RuntimeError(f'DoRA requires finite CPU float32 parameters: {canonical}')
        if w.requires_grad or torch.count_nonzero(b).item():
            raise RuntimeError(f'DoRA requires frozen base and pristine zero B: {canonical}')
        scaling = float(module.scaling[adapter_name])
        if not math.isfinite(scaling) or scaling <= 0 or scaling != spec['peft_scaling']:
            raise RuntimeError(f'DoRA PEFT scaling differs from spec: {canonical}')
        for suffix, parameter in (('lora_A', a), ('lora_B', b), ('lora_magnitude_vector', magnitude)):
            allowed[f'{name}.{suffix}.{adapter_name}.weight'] = parameter
        per_rank += in_features + out_features
        magnitudes += out_features
        reports[name] = {'weight_shape': list(w.shape), 'A_shape': list(a.shape), 'B_shape': list(b.shape),
                         'magnitude_shape': list(magnitude.shape), 'total_rank': spec['rank'],
                         'guided_rank': 0, 'random_rank': spec['rank'], 'scaling': scaling,
                         'base_parameter_identity_preserved': True}
    if per_rank != placement['trainable_parameters_per_rank']:
        raise RuntimeError('DoRA LoRA per-rank budget differs from selected Linear shapes')
    trainable = {n: p for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad}
    if (set(trainable) != set(allowed) or len({id(p) for p in allowed.values()}) != len(allowed)
            or any(trainable[n] is not p for n, p in allowed.items())):
        raise RuntimeError('Unexpected DoRA trainable parameters; only selected lora_A/B/lora_magnitude_vector allowed')
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_count = per_rank * spec['rank']
    if count != lora_count + magnitudes:
        raise RuntimeError('DoRA parameter count differs from LoRA plus magnitude budget')
    return {'method': 'peft_dora_single_adapter', 'no_op': True, 'guided_rank': 0,
            'total_rank': spec['rank'], 'random_rank': spec['rank'], 'modules': reports,
            'trainable_parameters_before': count, 'trainable_parameters_after': count,
            'lora_parameters': lora_count, 'magnitude_parameters': magnitudes,
            'expected_trainable_parameters': lora_count + magnitudes}


def run(args):
    spec = _spec_from_args(args)
    _guard_model_source(spec['model_name_or_path'])
    if spec['phase'] != 'screening':
        raise ValueError('run is TRAIN/dev screening only; use verify explicitly for frozen full test')
    if args.resume:
        raise ValueError('V1 refuses resume: no optimizer/RNG-state resume contract. Existing runs are immutable; choose a new config.')
    samples = _sample(spec)  # Fail closed before model/runtime/run-directory side effects.
    configure_runtime(spec['threads'], spec['seed'])
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from efficient_llm.training.initialization import initialize_guided_random_lora  # noqa: E402
    from efficient_llm.training.evaluation_runner import evaluate_samples  # noqa: E402
    from efficient_llm.training.peft.prepare import make_batches, errors  # noqa: E402
    started = time.perf_counter()
    model, tokenizer = load_model(spec['model_name_or_path'])
    identity = runtime_identity(spec['model_name_or_path'], tokenizer)
    bound, placement, artifact = _bound(spec, model, samples, identity)
    # A stage is a new model version, even when branching twice with identical settings.
    if not getattr(args, 'retry_failed', False):
        bound = resolve_spec(bound, stage_id=uuid.uuid4().hex)
    # Explicit failed-attempt retry retains its recorded ID, including legacy
    # no-stage_id configs; it still starts a fresh optimizer, never exact resume.
    if spec.get('parent_experiment') and args.output_root and Path(args.output_root).resolve().is_relative_to(
            Path(spec['parent_experiment']).resolve()):
        raise ValueError('New stage output-root must not be inside the read-only parent experiment/adapter')
    root = _claim_run_directory(bound, args.output_root,
                                retry_failed=getattr(args, 'retry_failed', False))
    config_hash = spec_hash(bound)
    config = {**bound, 'config_hash': config_hash, 'experiment_id': root.name}
    write_json(root / 'config.json', config)
    write_json(root / 'sampling.json', samples['manifest'])
    provenance = {**identity, 'sampling': samples['manifest'], 'config_hash': config_hash,
        'seed': spec['seed'], 'sampling_seed': spec['sampling_seed'],
        'retry': _retry_json(root / '.attempt_owner.json'),
        'initialization': {'method': spec['method'], 'guided_rank': spec['guided_rank'],
                           'random_rank': spec['random_rank'], 'tara_guided_balance': 'per_rank_l2' if spec['guided_rank'] else None},
        'calibration_repeated_in_run': False, 'screening_uses_test_split': False,
        'decoding': {'model_generation_config': model.generation_config.to_dict(),
                     'explicit_generation_kwargs': {'max_new_tokens': spec['max_new_tokens'],
                         'do_sample': False, 'temperature': 0., 'top_p': 1., 'top_k': 0,
                         'pad_token_id': tokenizer.pad_token_id}, 'enable_thinking': False},
        'instrumentation': 'finite loss/gradient guards; same SFT optimizer/data/loss defaults'}
    stage = {'schema_version': 1, 'stage_id': bound.get('stage_id', root.name),
             'parent_experiment': spec.get('parent_experiment'),
             'parent_adapter_identity': spec.get('parent_identity'),
             'training_start': 'parent_adapter' if spec.get('parent_experiment') else 'original_base',
             'optimizer_reinitialized': True, 'scheduler_reinitialized': True,
             'optimizer_state_resumed': False, 'scheduler_state_resumed': False,
             'exact_resume': False, 'sampling': samples['manifest'],
             'training_config': bound, 'new_checkpoint': str(root / 'adapter')}
    provenance['stage'] = stage
    write_json(root / 'stage.json', stage)
    write_json(root / 'provenance.json', provenance)
    write_json(root / 'status.json', {'status': 'running', 'stage': 'initialization'})
    safe_sync_experiment(root, event='training_started')
    try:
        initialization_started = time.perf_counter()
        model.config.use_cache = False
        if spec.get('parent_experiment'):
            from efficient_llm.training.continuation import inspect_parent, load_parent_adapter  # noqa: E402
            parent = inspect_parent(spec['parent_experiment'])
            if parent['identity'] != spec['parent_identity']:
                raise ValueError('Parent adapter changed before PEFT loading')
            model, init_report = load_parent_adapter(model, parent, bound)
            preservation = {'reference': 'parent adapter, not original base logits',
                            'parent_weights_equal': True, 'base_logit_preservation_applicable': False}
            provenance['initialization'] = {'method': 'load_parent_adapter',
                'adapter_reinitialized': False, 'second_adapter_created': False,
                'parent_adapter_identity': parent['identity']}
        else:
            probe = make_batches(tokenizer, [samples['train_rows'][0]], min(32, spec['max_seq_len']))[0]
            with torch.no_grad():
                original_logits = model(**probe).logits.detach().clone()
            # Do not add use_dora=False to historical constructor calls/mocks.
            dora_options = {'use_dora': True} if spec['method'] == 'dora' else {}
            model = get_peft_model(model, LoraConfig(r=spec['rank'], lora_alpha=spec['alpha'],
                lora_dropout=spec['lora_dropout'], bias='none', target_modules=placement['target_modules'],
                task_type=TaskType.CAUSAL_LM, **dora_options))
            if spec['method'] == 'dora':
                init_report = _dora_initialization_report(model, bound, placement)
            else:
                init_report = initialize_guided_random_lora(model, artifact, spec['guided_rank'],
                    expected_calibration_identity=_calibration_identity(spec, samples) if artifact else None,
                    expected_base_identity=identity['base_identity'] if artifact else None)
            model.eval()
            with torch.no_grad():
                preservation = errors(model(**probe).logits, original_logits)
            if preservation['relative_error'] > 2e-5 or preservation['max_abs_error'] > 2e-3:
                raise RuntimeError(f'Step-0 full-model preservation failed: {preservation}')
            del original_logits, probe
        _assert_adapter_targets(model, bound, placement)
        actual_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if spec['method'] == 'dora':
            expected_parameters = init_report['expected_trainable_parameters']
            if actual_parameters != expected_parameters:
                raise RuntimeError('DoRA parameter count differs from LoRA plus magnitude budget')
        else:
            expected_parameters = placement['trainable_parameters_per_rank'] * spec['rank']
            if actual_parameters != expected_parameters:
                raise RuntimeError('LoRA parameter count differs from same-rank Vanilla budget')
            if any(p.requires_grad and 'lora_A' not in n and 'lora_B' not in n for n, p in model.named_parameters()):
                raise RuntimeError('Unexpected non-LoRA trainable parameters')
        init_report.update(full_model_function_preservation=preservation,
                           trainable_parameters=actual_parameters, calibration_repeated=False,
                           optimizer_created=False, peft_scaling=spec['peft_scaling'])
        if os.environ.get('PEFT_RECORD_INIT_NORMS') == '1':
            from efficient_llm.training.runtime import initialization_norms  # noqa: E402
            init_report['weight_norms'] = initialization_norms(model)
        init_report['initialization_seconds'] = time.perf_counter() - initialization_started
        init_report['initialization_variant'] = ('native PEFT DoRA (use_dora=True)'
            if spec['method'] == 'dora' else 'canonical balanced TaRA-derived (per-rank L2), not unmodified paper factors'
            if spec['guided_rank'] else 'Vanilla LoRA')
        write_json(root / 'init/initialization.json', init_report)
        if artifact:
            source = Path(spec['guided_artifact']).resolve()
            shutil.copytree(source, root / 'init/guided_artifact')
        write_json(root / 'status.json', {'status': 'running', 'stage': 'training'})
        train_metrics = train_adapter(model, tokenizer, samples['train_rows'], bound, root)
        if spec.get('parent_experiment'):
            parent_unchanged = inspect_parent(spec['parent_experiment'])['identity'] == spec['parent_identity']
            if not parent_unchanged:
                raise RuntimeError('Parent adapter changed during this stage; refusing successful completion')
        else:
            parent_unchanged = True
        stage.update(completed_steps=train_metrics['completed_steps'],
                     training_budget=train_metrics.get('training_budget'),
                     parent_checkpoint_unchanged=parent_unchanged,
                     adapter_reinitialized=not bool(spec.get('parent_experiment')))
        residual = save_residuals(model, root / 'adapter', spec['model_name_or_path']) if spec['guided_rank'] else None
        provenance.update(adapter_sha256=file_record(root / 'adapter/adapter_model.safetensors')['sha256'],
                          adapter_config_sha256=file_record(root / 'adapter/adapter_config.json')['sha256'],
                          residual_sha256=residual['sha256'] if residual else None,
                          residual_metadata_sha256=(file_record(root / 'adapter/tara_residual.json')['sha256']
                                                    if residual else None),
                          trainable_parameters=actual_parameters)
        stage['new_adapter_identity'] = {'adapter_sha256': provenance['adapter_sha256'],
                                         'adapter_config_sha256': provenance['adapter_config_sha256']}
        stage['dev_evaluation_enabled'] = spec.get('dev_evaluation', True)
        if spec.get('save_each_epoch'):
            epoch_manifest = {'schema_version': 1, 'training_stage_id': bound['stage_id'],
                              'source_experiment': str(root),
                              'epoch_checkpoints': train_metrics['epoch_checkpoints'],
                              'continuity': train_metrics['continuity']}
            write_json(root / 'epoch_checkpoints.json', epoch_manifest)
            stage['epoch_checkpoints'] = epoch_manifest['epoch_checkpoints']
            stage['optimizer_reinitialized_between_epochs'] = False
            stage['scheduler_reinitialized_between_epochs'] = False
        write_json(root / 'stage.json', stage)
        write_json(root / 'provenance.json', provenance)
        safe_sync_experiment(root, event='training_checkpoint_saved')
        if spec.get('dev_evaluation', True):
            write_json(root / 'status.json', {'status': 'running', 'stage': 'TRAIN-dev generation'})
            model.eval()
            model.config.use_cache = True
            dev = evaluate_samples(model, tokenizer, samples['dev_rows'], root / 'dev_eval.jsonl',
                root / 'dev_summary.json', split='train', max_new_tokens=spec['max_new_tokens'],
                context={'phase': 'screening', 'dataset_split': 'train',
                         'train_ids': samples['manifest']['train_sample_ids'],
                         'dev_ids': samples['manifest']['dev_sample_ids'],
                         'data_hash': samples['manifest']['dev_content_sha256'], 'provenance': provenance})
        else:
            dev = {'skipped': True, 'reason': '--no-dev-evaluation', 'integrity': {'passed': True}}
            write_json(root / 'dev_skipped.json', dev)
        write_json(root / 'integrity.json', {'passed': True, 'config_hash': config_hash,
            'step_0_function_preservation': preservation, 'same_rank_parameter_budget': spec['method'] != 'dora',
            **({'dora_parameter_budget_matches': True, 'dora_extra_magnitude_parameters': init_report['magnitude_parameters']} if spec['method'] == 'dora' else {}),
            'train_dev_disjoint': True, 'calibration_dev_disjoint': True,
            'completed_steps': train_metrics['completed_steps'], 'dev': dev['integrity'],
            'adapter': file_record(root / 'adapter/adapter_model.safetensors'),
            'adapter_config': file_record(root / 'adapter/adapter_config.json'), 'residual': residual,
            'residual_metadata_sha256': provenance['residual_metadata_sha256'],
            'full_test_started': False})
        write_json(root / 'status.json', {'status': 'completed', 'wall_seconds': time.perf_counter() - started})
        safe_sync_experiment(root, event='training_completed')
        print(json.dumps({'experiment_dir': str(root), 'config_hash': config_hash,
                          'completed_steps': train_metrics['completed_steps'],
                          'dev_correct': dev.get('correct'), 'dev_total': dev.get('total'),
                          'dev_evaluation_skipped': dev.get('skipped', False),
                          'full_test_started': False}, indent=2), flush=True)
        return root
    except Exception as exc:
        write_json(root / 'status.json', {'status': 'failed', 'error': str(exc),
                   'exception_type': type(exc).__name__, 'wall_seconds': time.perf_counter() - started})
        write_json(root / 'integrity.json', {'passed': False, 'error': str(exc),
                                           'full_test_started': False})
        safe_sync_experiment(root, event='training_failed')
        raise


def guided_artifact(args):
    spec = _spec_from_args(args)
    _guard_model_source(spec['model_name_or_path'])
    if spec.get('smoke') and args.command == 'prepare-guided':
        raise ValueError('Smoke never performs calibration; import an existing verified artifact instead')
    from efficient_llm.training.initialization import import_guided_artifact, prepare_guided_artifact  # noqa: E402
    from efficient_llm.training.config import canonical_json  # noqa: E402
    import hashlib
    samples = _sample(spec)
    expected = _calibration_identity(spec, samples)
    if args.command == 'import-guided':
        from efficient_llm.core.common import load_tokenizer  # noqa: E402
        tokenizer = load_tokenizer(spec['model_name_or_path'])
        identity = runtime_identity(spec['model_name_or_path'], tokenizer)
        family = {'source': str(Path(args.init_checkpoint).resolve()), 'calibration': expected,
                  'base': identity['base_identity']}
        out = Path(args.artifact_out) if args.artifact_out else OUTPUT / '_artifacts' / (
            'import-' + hashlib.sha256(canonical_json(family).encode()).hexdigest()[:12])
        result = import_guided_artifact(args.init_checkpoint, out,
                 expected_calibration_identity=expected, base_identity=identity['base_identity'])
    else:
        configure_runtime(spec['threads'], spec['sampling_seed'])
        model, tokenizer = load_model(spec['model_name_or_path'])
        identity = runtime_identity(spec['model_name_or_path'], tokenizer)
        placement = resolve_placement(_inventory(model), spec['placement'], spec['target_modules'] or None)
        capacity = spec['rank'] if args.rank_capacity is None else args.rank_capacity
        family = {'base': identity['base_identity'], 'calibration': expected,
                  'targets': placement['target_modules'], 'capacity': capacity}
        out = Path(args.artifact_out) if args.artifact_out else OUTPUT / '_artifacts' / (
            'cal-' + hashlib.sha256(canonical_json(family).encode()).hexdigest()[:12])
        from efficient_llm.training.peft.prepare import make_batches  # noqa: E402
        class Batches:
            def __len__(self): return len(samples['calibration_rows'])
            def __iter__(self):
                for row in samples['calibration_rows']:
                    yield make_batches(tokenizer, [row], spec['calibration_max_seq_len'])[0]
        model.config.use_cache = False  # Match the established calibration path; no KV-cache overhead.
        result = prepare_guided_artifact(model, tokenizer, Batches(), capacity,
            placement['target_modules'], out, base_identity=identity['base_identity'],
            calibration_identity=expected, seed=spec['sampling_seed'],
            calibration_max_seq_length=spec['calibration_max_seq_len'],
            lora_dropout=spec['lora_dropout'],
            progress_callback=lambda event: print(json.dumps(event, allow_nan=False), flush=True))
    print(json.dumps({'artifact_dir': str(out.resolve()), 'identity': result['identity'],
                      'calibration_started': args.command == 'prepare-guided'}, indent=2), flush=True)
    return out


def _evaluation_checkpoint(root, *, frozen_model_identity=None):
    """Reuse physical checkpoint identity checks, not training/dev status gates."""
    from gsm8k_full_benchmark import cached_base_identity
    root = Path(root).resolve()
    if not root.is_relative_to(OUTPUT):
        raise ValueError('Experiment evaluation must stay under outputs/peft_experiments')
    spec = json.loads((root / 'config.json').read_text())
    provenance = json.loads((root / 'provenance.json').read_text())
    _guard_model_source(spec['model_name_or_path'])
    current_base, _ = cached_base_identity()
    if (spec['model_name_or_path'] != current_base['name_or_path'] or provenance['base_identity'] != current_base
            or (frozen_model_identity is not None and current_base != frozen_model_identity)):
        raise ValueError('Evaluation base differs from recorded/frozen model identity')
    adapter = root / 'adapter'
    for filename, key in (('adapter_model.safetensors', 'adapter_sha256'),
                          ('adapter_config.json', 'adapter_config_sha256')):
        if file_record(adapter / filename)['sha256'] != provenance[key]:
            raise ValueError('Trained adapter weights or configuration changed')
    residual_file, residual_meta = adapter / 'tara_residual.safetensors', adapter / 'tara_residual.json'
    if provenance.get('residual_sha256') is None:
        if residual_file.exists() or residual_meta.exists():
            raise ValueError('Vanilla/DoRA adapter has unexpected TaRA residual sidecars')
    elif (file_record(residual_file)['sha256'] != provenance['residual_sha256'] or
          file_record(residual_meta)['sha256'] != provenance['residual_metadata_sha256']):
        raise ValueError('Frozen residual or its metadata changed')
    import hashlib
    from efficient_llm.training.config import canonical_json  # noqa: E402
    recorded_spec = {k: v for k, v in spec.items() if k not in {'config_hash', 'experiment_id'}}
    if (spec.get('config_hash') != provenance.get('config_hash') or
            hashlib.sha256(canonical_json(recorded_spec).encode()).hexdigest() != provenance.get('config_hash')):
        raise ValueError('Recorded experiment configuration identity changed')
    identity = {key: provenance[key] for key in
        ('config_hash', 'base_identity', 'tokenizer_identity', 'adapter_sha256', 'adapter_config_sha256',
         'residual_sha256', 'residual_metadata_sha256')}
    identity['experiment_dir'] = str(root)
    return spec, provenance, identity, adapter


def verify(args):
    """Full frozen protocol: start, resume if possible, or return completed results."""
    from efficient_llm.training.evaluation_runner import verification_protocol, evaluate_samples, completed_verification_result  # noqa: E402
    from gsm8k_full_benchmark import full_dataset
    root = Path(args.experiment_dir).resolve()
    info = verification_protocol(args.manifest)
    frozen = info['manifest']
    spec, provenance, identity, adapter = _evaluation_checkpoint(root, frozen_model_identity=frozen['model_identity'])
    output = root / 'full_verification'
    context = {'phase': 'verification', 'explicit_verification': True,
               'manifest_path': str(Path(args.manifest).resolve()),
               'provenance': provenance, 'experiment_identity': identity}
    result = completed_verification_result(output / 'eval.jsonl', output / 'summary.json',
                                           frozen=info, context=context)
    if result is None:
        configure_runtime(frozen['threads'], frozen['seed'])
        model, tokenizer = load_model(spec['model_name_or_path'], adapter_path=str(adapter))
        dataset = full_dataset()
        context['dataset_fingerprint'] = dataset._fingerprint
        result = evaluate_samples(model, tokenizer, dataset, output / 'eval.jsonl',
            output / 'summary.json', split='test', max_new_tokens=frozen['max_new_tokens'],
            context=context, resume=getattr(args, 'resume', False))
    safe_sync_evaluation(output / 'eval.jsonl', output / 'summary.json',
                         context=context, event='evaluation_completed')
    print(json.dumps(result, indent=2), flush=True)
    return result


def screen(args):
    """Explicit test-subset evaluation, separate from TRAIN/dev and full verify."""
    from efficient_llm.core.common import load_tokenizer  # noqa: E402
    from datasets import load_dataset
    from efficient_llm.training.evaluation_runner import evaluate_samples  # noqa: E402
    from efficient_llm.training.screening import prepare_screen_manifest, save_screen_manifest, record_existing_eval  # noqa: E402
    root = Path(args.experiment_dir).resolve()
    if not root.is_relative_to(OUTPUT):
        raise ValueError('Screen output namespace must stay under outputs/peft_experiments')
    if args.existing_eval:
        # The target directory is only an output namespace in cached-result mode;
        # source provenance is retained, never mislabeled as this folder's model.
        config = _retry_json(root / 'config.json') or {}
        model_name = args.model_name_or_path or config.get('model_name_or_path', 'Qwen/Qwen3.5-0.8B')
        provenance = {'requested_experiment_dir': str(root), 'inference_skipped': True}
        identity = None
    else:
        config, provenance, identity, adapter = _evaluation_checkpoint(root)
        model_name = config['model_name_or_path']
        if args.model_name_or_path and args.model_name_or_path != model_name:
            raise ValueError('Requested screen model conflicts with trained experiment')
    _guard_model_source(model_name)
    tokenizer = load_tokenizer(model_name)
    dataset = load_dataset('openai/gsm8k', 'main', split='test')
    dataset = dataset.add_column('sample_id', list(range(len(dataset))))
    manifest, selected = prepare_screen_manifest(dataset, tokenizer, samples=args.samples,
        sampling_seed=args.sampling_seed, manifest_path=args.manifest)
    output = (Path(args.output_dir).resolve() if args.output_dir else root / 'screen' /
              f"n{manifest['expected_rows']}-s{manifest['sampling_seed']}-{manifest['content_sha256'][:12]}")
    if (not output.is_relative_to(OUTPUT) or output == root or
            any(output.is_relative_to(root / child) for child in ('adapter', 'init', 'full_verification'))):
        raise ValueError('Choose a separate screen output directory, not a checkpoint or full verification directory')
    save_screen_manifest(manifest, output / 'manifest.json')
    if args.existing_eval:
        result = record_existing_eval(args.existing_eval, manifest, selected,
            output / 'eval.jsonl', output / 'summary.json', dataset=dataset, provenance=provenance)
    else:
        context = {'phase': 'screen', 'dataset_split': 'test',
                   'sample_ids': manifest['ordered_sample_ids'], 'screen_manifest': manifest,
                   'data_hash': manifest['content_sha256'], 'provenance': provenance,
                   'experiment_identity': identity}
        # Ordinary screen evaluation is idempotent; no model is needed to validate
        # and return an already complete, matching subset.
        if (output / 'summary.json').exists():
            result = evaluate_samples(None, None, selected, output / 'eval.jsonl',
                output / 'summary.json', split='test', max_new_tokens=256, context=context)
        else:
            configure_runtime(config['threads'], config['seed'])
            model, actual_tokenizer = load_model(model_name, adapter_path=str(adapter))
            if (getattr(model.generation_config, 'num_beams', 1) not in (None, 1) or
                    getattr(model.generation_config, 'num_return_sequences', 1) not in (None, 1)):
                raise ValueError('Screen protocol requires greedy single-sequence generation')
            result = evaluate_samples(model, actual_tokenizer, selected,
                output / 'eval.jsonl', output / 'summary.json', split='test', max_new_tokens=256,
                context=context)
    safe_sync_evaluation(output / 'eval.jsonl', output / 'summary.json',
                         event='evaluation_completed')
    print(json.dumps({'output_dir': str(output), 'manifest': str(output / 'manifest.json'),
                      'summary': result}, indent=2), flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('run', 'plan', 'import-guided', 'prepare-guided'):
        q = sub.add_parser(command)
        q.add_argument('--config')
        for field in fields(ExperimentSpec):
            flag = '--' + field.name.replace('_', '-')
            if field.name == 'epochs':
                q.add_argument(flag, type=float, default=None,
                    help='new-stage epochs (default: 1); mutually exclusive with an explicit --steps/config steps')
            elif field.name == 'steps':
                q.add_argument(flag, type=int, default=None,
                    help='explicit optimizer-step budget instead of epochs; cannot be combined with epochs')
            elif field.name == 'parent_experiment':
                q.add_argument(flag, default=None,
                    help='read-only parent experiment/adapter directory; fresh optimizer/scheduler, no exact resume')
            elif field.name == 'smoke':
                q.add_argument(flag, action='store_true', default=None)
            elif field.name == 'save_each_epoch':
                q.add_argument(flag, action=argparse.BooleanOptionalAction, default=None,
                    help='save independently evaluable epoch snapshots during one continuous Vanilla Trainer run')
            elif field.name in ('gradient_checkpointing', 'dev_evaluation'):
                q.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
            elif field.name == 'method':
                q.add_argument(flag, choices=('vanilla', 'tara', 'hybrid', 'dora'), default=None,
                    help='dora uses native PEFT DoRA; no guided artifacts, parents or epoch snapshots')
            elif field.name in ('target_modules', 'placement', 'guided_artifact', 'model_name_or_path', 'phase', 'parent_experiment'):
                q.add_argument(flag, default=None)
            elif field.name in ('alpha', 'learning_rate', 'lora_dropout', 'epochs'):
                q.add_argument(flag, type=float, default=None)
            else:
                q.add_argument(flag, type=int, default=None)
        if command == 'run':
            q.add_argument('--output-root')
            q.add_argument('--resume', action='store_true', help='unsupported for screening; use --retry-failed to restart')
            q.add_argument('--retry-failed', action='store_true', help='archive eligible failed attempt and restart this config')
        if command in ('import-guided', 'prepare-guided'):
            q.add_argument('--artifact-out')
        if command == 'import-guided':
            q.add_argument('--init-checkpoint', required=True)
        if command == 'prepare-guided':
            q.add_argument('--rank-capacity', type=int)
    q = sub.add_parser('dev', help='fixed checkpoint-bound TRAIN-dev generation, no training or test access')
    q.add_argument('--experiment-dir', required=True)
    q.add_argument('--output-dir', help='separate subdirectory for a fresh attempt; never overwrite a partial result')
    q = sub.add_parser('verify')
    q.add_argument('--experiment-dir', required=True)
    q.add_argument('--resume', action='store_true', help='compatibility flag; verify always starts/resumes if possible')
    q.add_argument('--manifest', default=str(ROOT / 'outputs/gsm8k_full_v1/manifest.json'))
    q = sub.add_parser('screen', help='explicit TEST-subset evaluation, separate from TRAIN-dev/full verification')
    q.add_argument('--experiment-dir', required=True)
    q.add_argument('--samples', type=int, default=128)
    q.add_argument('--sampling-seed', type=int, default=3407)
    q.add_argument('--manifest', help='reuse exact subset IDs/order/N/seed from an existing screen manifest')
    q.add_argument('--existing-eval', help='extract matching records from a complete full-test JSONL, no model load')
    q.add_argument('--output-dir', help='optional separate new screen output directory')
    q.add_argument('--model-name-or-path', help='tokenizer source override for cached-result extraction')
    from efficient_llm.training.tracking.cli import add_parser as add_tracking_parser  # noqa: E402
    add_tracking_parser(sub)
    return p


def main(argv=None):
    os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
    os.environ['HF_DATASETS_CACHE'] = str(ROOT / '.cache/huggingface/datasets')
    os.environ['HF_HUB_OFFLINE'] = '1'
    args = parser().parse_args(argv)
    if args.command == 'track':
        from efficient_llm.training.tracking.cli import dispatch  # noqa: E402
        return dispatch(args)
    if args.command == 'run': return run(args)
    if args.command == 'plan': return plan(args)
    if args.command == 'dev':
        from efficient_llm.training.dev_eval import dev  # noqa: E402
        return dev(args)
    if args.command == 'verify': return verify(args)
    if args.command == 'screen': return screen(args)
    return guided_artifact(args)


if __name__ == '__main__':
    main()
