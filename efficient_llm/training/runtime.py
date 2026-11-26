"""Small adapters around the existing CPU SFT, loading and provenance helpers.

No historical training/evaluation entrypoint is changed by this module.
"""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from efficient_llm.core.common import ROOT, MemoryMonitor, chat_text, math_prompt, write_json  # noqa: E402


def file_record(path):
    p = Path(path)
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return {'sha256': h.hexdigest(), 'bytes': p.stat().st_size}


def inventory_model(model):
    import torch
    cfg = getattr(model.config, 'text_config', model.config)
    modules = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split('.')
        block = '.'.join(parts[:parts.index('layers') + 2]) if 'layers' in parts else None
        section = ('mlp' if '.mlp.' in name else
                   'attention' if '.self_attn.' in name or '.linear_attn.' in name else 'other')
        modules.append({'name': name, 'class': type(module).__name__,
                        'weight_shape': list(module.weight.shape),
                        'in_features': module.in_features, 'out_features': module.out_features,
                        'block': block, 'section': section})
    return {'model_class': type(model).__name__, 'hidden_size': getattr(cfg, 'hidden_size', None),
            'intermediate_size': getattr(cfg, 'intermediate_size', None),
            'num_hidden_layers': getattr(cfg, 'num_hidden_layers', None),
            'layer_types': getattr(cfg, 'layer_types', None), 'linear_modules': modules}


def runtime_identity(model_name, tokenizer):
    from importlib.metadata import version
    if model_name == 'Qwen/Qwen3.5-0.8B':
        from gsm8k_full_benchmark import cached_base_identity, tokenizer_identity, chat_template_sha256
        base, snapshot = cached_base_identity()
        tok = tokenizer_identity(tokenizer, snapshot)
        tok['chat_template_sha256'] = chat_template_sha256(tokenizer)
    else:
        from huggingface_hub import try_to_load_from_cache
        source = Path(model_name)
        if not source.exists():
            cached = try_to_load_from_cache(model_name, 'config.json')
            if not isinstance(cached, str):
                raise FileNotFoundError('Model must be cached locally before an experiment')
            source = Path(cached).parent
        if not source.resolve().is_relative_to(ROOT):
            raise ValueError('Model must remain inside this project')
        base = {'name_or_path': model_name, 'config': file_record(source / 'config.json'),
                'weight_files': {p.name: file_record(p) for p in sorted(source.glob('*.safetensors'))}}
        tok = {'name_or_path': tokenizer.name_or_path, 'class': type(tokenizer).__name__,
               'chat_template_sha256': hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
               'eos_token_id': tokenizer.eos_token_id, 'pad_token_id': tokenizer.pad_token_id}
    versions = {n: version(n) for n in ('torch', 'transformers', 'peft', 'trl', 'datasets', 'numpy')}
    worktree = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    sources = [p for p in ROOT.glob('*.py') if p.name.startswith('experiment') or p.name in
               {'common.py', 'train.py', 'tara.py', 'tara_factor_balance.py', 'tara_checkpoint.py',
                'eval_gsm8k.py', 'gsm8k_full_benchmark.py', 'compare_experiments.py'}]
    return {'base_identity': base, 'tokenizer_identity': tok, 'runtime_versions': versions,
            'git_commit': commit, 'git_dirty': bool(worktree.strip()),
            'git_worktree_status': worktree,
            'source_files': {p.name: file_record(p) for p in sources}}


def load_train_dataset():
    from datasets import load_dataset
    dataset = load_dataset('openai/gsm8k', 'main', split='train')
    return dataset.add_column('sample_id', list(range(len(dataset))))


def format_training_rows(tokenizer, rows, max_seq_len):
    """Exactly the historical full-sequence CE format; no answer-only mask."""
    from datasets import Dataset
    records, lengths = [], []
    for row in rows:
        text = chat_text(tokenizer, [{'role': 'user', 'content': math_prompt(row['question'])},
                                     {'role': 'assistant', 'content': row['answer']}])
        full_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        ids = full_ids[:max_seq_len]
        records.append({'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': ids.copy()})
        lengths.append({'sample_id': int(row['sample_id']), 'raw_length': len(full_ids),
                        'training_length': len(ids)})
    if not records or any(len(r['input_ids']) < 2 for r in records):
        raise ValueError('Training rows must provide at least two tokens')
    return Dataset.from_list(records), lengths


def sft_config(spec, output_dir):
    """Reuse the existing tested SFTConfig; explicit batch override only if requested."""
    from efficient_llm.training.sft import build_sft_config  # noqa: E402
    epoch_based = spec.get('epochs') is not None
    args = SimpleNamespace(output_dir=str(output_dir), formal_run_dir=None,
        gradient_accumulation_steps=spec['gradient_accumulation_steps'],
        learning_rate=spec['learning_rate'], max_steps=-1 if epoch_based else spec['steps'],
        max_seq_length=spec['max_seq_len'],
        no_gradient_checkpointing=not spec['gradient_checkpointing'],
        seed=spec['seed'])
    config = build_sft_config(args)
    config.per_device_train_batch_size = spec['batch_size']
    if epoch_based:
        config.num_train_epochs = spec['epochs']
    return config


def _training_callback(root, callback_class):
    class Curve(callback_class):
        def __init__(self):
            self.rows = []
            self.started = time.perf_counter()
            self.stream = (Path(root) / 'train_curve.jsonl').open('x')
        def on_step_begin(self, args, state, control, **kwargs):
            self.started = time.perf_counter()
        def on_log(self, args, state, control, logs=None, **kwargs):
            import math, psutil
            if not logs or 'loss' not in logs:
                return
            if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in logs.values()):
                raise FloatingPointError('Nonfinite training logs')
            record = {'step': state.global_step, 'loss': logs['loss'],
                      'grad_norm': logs.get('grad_norm'), 'learning_rate': logs.get('learning_rate'),
                      'runtime': time.perf_counter() - self.started,
                      'rss_bytes': psutil.Process().memory_info().rss}
            self.rows.append(record)
            self.stream.write(json.dumps(record, allow_nan=False) + '\n')
            self.stream.flush()
        def close(self):
            self.stream.close()
    return Curve()


def _training_budget(trainer, spec):
    """Inspect the actual prepared dataloader, not train_samples/batch estimates.

    Installed Transformers counts the partial final accumulation as an update:
    ceil(len(dataloader) / gradient_accumulation_steps). The post-train state is
    authoritative for completion, including fractional epoch rounding.
    """
    dataloader = trainer.get_train_dataloader()
    try:
        batches = len(dataloader)
    except TypeError:
        batches = None  # Trainer also permits unsized loaders with explicit steps.
    if batches == 0 or (batches is None and spec.get('epochs') is not None):
        raise ValueError('Epoch training requires a nonempty sized train dataloader')
    accumulation = spec['gradient_accumulation_steps']
    updates = max(1, math.ceil(batches / accumulation)) if batches is not None else None
    epochs = spec.get('epochs')
    return {'mode': 'epochs' if epochs is not None else 'steps',
            'requested_steps': spec['steps'], 'requested_epochs': epochs,
            'dataloader_batches': batches, 'gradient_accumulation_steps': accumulation,
            'optimizer_steps_per_epoch': updates,
            'estimated_max_steps': math.ceil(epochs * updates) if epochs is not None else spec['steps'],
            'optimizer_scheduler_reinitialized': True,
            'optimizer_state_resumed': False, 'scheduler_state_resumed': False,
            'resume_from_checkpoint': None}


def _validate_training_rows(train_rows, spec):
    """Check the actual ordered training content against an already bound spec."""
    expected = spec.get('sampling_identity') or {}
    keys = ('train_content_sha256', 'train_sample_ids', 'train_ordered_id_sha256', 'train_identity')
    if not any(key in expected for key in keys):
        return None
    from efficient_llm.training.sampling import subset_identity  # noqa: E402
    actual = subset_identity(train_rows)
    observed = {'train_content_sha256': actual['content_sha256'],
                'train_sample_ids': actual['sample_ids'],
                'train_ordered_id_sha256': actual['ordered_id_sha256'], 'train_identity': actual}
    mismatches = [key for key in keys if key in expected and expected[key] != observed[key]]
    if mismatches:
        raise ValueError('Actual training rows differ from sampling_identity: ' + ', '.join(mismatches))
    return actual


def train_adapter(model, tokenizer, train_rows, spec, root, *, prepared=None, extra_callbacks=()):
    from transformers import DataCollatorForSeq2Seq, TrainerCallback
    from trl import SFTTrainer
    from efficient_llm.training.peft.formal_runtime import make_guarded_trainer  # noqa: E402
    root = Path(root)
    actual_training_identity = _validate_training_rows(train_rows, spec)
    config = sft_config(spec, root / 'adapter')
    dataset, lengths = (prepared if prepared is not None else
                        format_training_rows(tokenizer, train_rows, spec['max_seq_len']))
    write_json(root / 'training_tokens.json', lengths)
    write_json(root / 'effective_sft_config.json', config.to_dict())
    model.config.use_cache = False
    if spec['gradient_checkpointing']:
        model.enable_input_require_grads()
    curve = _training_callback(root, TrainerCallback)
    try:
        # A new trainer with no supplied optimizer/scheduler and train() without
        # a checkpoint starts a fresh stage, never an optimizer/RNG-state resume.
        trainer = make_guarded_trainer(SFTTrainer)(model=model, args=config,
            train_dataset=dataset, processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True,
                                               label_pad_token_id=-100, return_tensors='pt'),
            callbacks=[curve, *extra_callbacks])
        budget = _training_budget(trainer, spec)
        budget['actual_training_identity'] = actual_training_identity
        write_json(root / 'training_budget.json', budget)
        epoch_checkpoints = None
        if spec.get('save_each_epoch', False):
            from efficient_llm.training.epoch_checkpoints import EpochCheckpointCallback  # noqa: E402
            epoch_checkpoints = EpochCheckpointCallback(trainer, tokenizer, spec, root, budget)
            trainer.add_callback(epoch_checkpoints)
        started = time.perf_counter()
        with MemoryMonitor() as memory:
            result = trainer.train()
        seconds = time.perf_counter() - started
        target_steps = trainer.state.max_steps if spec.get('epochs') is not None else spec['steps']
        budget.update(trainer_max_steps=getattr(trainer.state, 'max_steps', target_steps),
                      completed_steps=trainer.state.global_step,
                      completed_epochs=getattr(trainer.state, 'epoch', None))
        write_json(root / 'training_budget.json', budget)
        if type(target_steps) is not int or target_steps <= 0 or trainer.state.global_step != target_steps:
            raise RuntimeError('Trainer did not complete the requested steps/epochs budget')
        trainer.save_model(str(root / 'adapter'))
        tokenizer.save_pretrained(root / 'adapter')
        trainer.save_state()
        trainer.save_metrics('train', result.metrics)
        if epoch_checkpoints is not None:
            epoch_checkpoints.final_saved()
    finally:
        curve.close()
    metrics = {'completed_steps': trainer.state.global_step,
        'completed_epochs': budget['completed_epochs'], 'training_budget': budget,
        'optimizer_scheduler_reinitialized': True,
        'optimizer_state_resumed': False, 'scheduler_state_resumed': False,
        'start_loss': curve.rows[0]['loss'], 'final_loss': curve.rows[-1]['loss'],
        'min_loss': min(r['loss'] for r in curve.rows), 'train_loss': result.metrics.get('train_loss'),
        'train_seconds': seconds, 'training_runtime': seconds,
        'peak_rss_bytes': memory.peak, 'memory': memory.as_dict(),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'steps': curve.rows, 'trainer_metrics': result.metrics}
    if epoch_checkpoints is not None:
        metrics.update(epoch_checkpoints=epoch_checkpoints.epoch_checkpoints,
                       continuity=epoch_checkpoints.continuity)
    write_json(root / 'train_metrics.json', metrics)
    return metrics


def initialization_norms(model):
    """Read-only finite scale/norm telemetry; no gradients, RNG or model mutation."""
    import torch
    observations = {}
    with torch.no_grad():
        for name, module in model.named_modules():
            if not hasattr(module, 'lora_A') or not hasattr(module, 'base_layer'):
                continue
            a, b = module.lora_A['default'].weight, module.lora_B['default'].weight
            scale = float(module.scaling['default'])
            row = {'scaling': scale,
                   'A_frobenius': float(torch.linalg.vector_norm(a.detach(), dtype=torch.float64)),
                   'B_frobenius': float(torch.linalg.vector_norm(b.detach(), dtype=torch.float64)),
                   'base_or_residual_frobenius': float(torch.linalg.vector_norm(module.base_layer.weight.detach(), dtype=torch.float64))}
            if scale <= 0 or any(not math.isfinite(value) for value in row.values()):
                raise FloatingPointError('Nonfinite/invalid initialization scale or weight norm: ' + name)
            observations[name] = row
    return {'read_only': True, 'module_count': len(observations), 'modules': observations}


def save_residuals(model, adapter_dir, base_name):
    """Existing common.load_model can restore this same historical layout."""
    from safetensors.torch import save_file
    adapter_dir = Path(adapter_dir)
    residuals = {name.removeprefix('base_model.model.'): module.base_layer.weight.detach().cpu().contiguous()
                 for name, module in model.named_modules()
                 if hasattr(module, 'lora_A') and hasattr(module, 'base_layer')}
    save_file(residuals, str(adapter_dir / 'tara_residual.safetensors'))
    write_json(adapter_dir / 'tara_residual.json', {'format_version': 1,
        'weights': 'tara_residual.safetensors', 'base_model_name_or_path': base_name,
        'base_model_commit': getattr(model.config, '_commit_hash', None),
        'target_modules': sorted(residuals),
        'load_order': 'load original base; replace target weights; load trained PEFT adapter'})
    return file_record(adapter_dir / 'tara_residual.safetensors')
