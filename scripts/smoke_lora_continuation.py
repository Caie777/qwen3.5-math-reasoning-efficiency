#!/usr/bin/env python3
"""Bounded real-checkpoint smoke: exactly 1 step/parent, seq32, no generation.

Run from project root with .venv-tara/bin/python. This is not a formal epoch run.
All new artifacts live below _continuation_support_v1. Parents are read-only.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'outputs/peft_experiments/_continuation_support_v1'
PARENTS = {
    'B1': 'vanilla-historical-r4-g0-s3407-47bf130df345',
    'A3': 'vanilla-historical-r8-g0-s3407-8deaf2e89921',
    'B2': 'vanilla-historical-r16-g0-s3407-0a0e2b4ca13a',
}


def configure_environment():
    os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
    os.environ['HF_DATASETS_CACHE'] = str(ROOT / '.cache/huggingface/datasets')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def validate_child(child, parent_path):
    import torch
    from safetensors.torch import load_file
    from efficient_llm.core.common import configure_runtime, load_model, write_json
    from efficient_llm.training.config import resolve_spec
    from efficient_llm.training.continuation import (inspect_parent, defaults_from_parent,
                                                     load_parent_adapter)
    configure_runtime(4, 3407)
    parent, saved = inspect_parent(parent_path), inspect_parent(child)
    old = load_file(str(Path(parent['adapter_path']) / parent['weight_file']))
    new = load_file(str(Path(saved['adapter_path']) / saved['weight_file']))
    if set(old) != set(new):
        raise AssertionError('Saved child keys changed')
    changed = [key for key in old if not torch.equal(old[key], new[key])]
    if not changed:
        raise AssertionError('Training did not update any adapter tensor')
    config = json.loads((child / 'config.json').read_text())
    init = json.loads((child / 'init/initialization.json').read_text())
    stage = json.loads((child / 'stage.json').read_text())
    budget = json.loads((child / 'training_budget.json').read_text())
    samples = json.loads((child / 'sampling.json').read_text())
    frozen = json.loads((ROOT / 'outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json').read_text())
    for name in ('train_sample_ids', 'dev_sample_ids'):
        assert samples[name] == frozen['sampling_identity'][name]
    assert init['loaded_exactly'] and stage['parent_checkpoint_unchanged']
    assert budget['completed_steps'] == 1 and budget['optimizer_scheduler_reinitialized']
    assert budget['dataloader_batches'] == 512 and budget['optimizer_steps_per_epoch'] == 128
    assert not stage['dev_evaluation_enabled'] and (child / 'dev_skipped.json').is_file()
    assert not (child / 'dev_eval.jsonl').exists()
    base, tokenizer = load_model(config['model_name_or_path'])
    spec = resolve_spec({**defaults_from_parent(saved), 'parent_experiment': str(child),
                         'parent_identity': saved['identity'],
                         'base_identity': saved['identity']['base_identity'],
                         'resolved_target_modules': saved['module_names']})
    reloaded, reload_report = load_parent_adapter(base, saved, spec)
    assert reload_report['loaded_exactly']
    assert len(reloaded.peft_config) == 1
    result = {'parent': str(parent_path.relative_to(ROOT)), 'child': str(child.relative_to(ROOT)),
              'rank': config['rank'], 'loaded_parent_exactly_before_training': init['loaded_exactly'],
              'adapter_tensor_count': len(new), 'updated_tensor_count': len(changed),
              'updated_tensor_examples': changed[:5], 'saved_child_reloads_exactly': True,
              'parent_unchanged': parent['identity'] == config['parent_identity'],
              'frozen_512_train_256_dev_match': True, 'actual_dataloader_batches': budget['dataloader_batches'],
              'optimizer_steps_per_epoch': budget['optimizer_steps_per_epoch'],
              'smoke_completed_steps': budget['completed_steps'], 'max_seq_len': config['max_seq_len'],
              'optimizer_scheduler_reinitialized': True, 'optimizer_state_resumed': False,
              'generation_or_calibration_started': False, 'reload_report': reload_report}
    assert result['parent_unchanged']
    write_json(child / 'smoke_verification.json', result)
    del reloaded, base, tokenizer, old, new
    gc.collect()
    print(json.dumps({k: v for k, v in result.items() if k != 'reload_report'}, indent=2), flush=True)


def run_smokes():
    from efficient_llm.core.common import write_json
    from efficient_llm.training.continuation import inspect_parent
    output_root = OUT / 'real_smokes'
    output_root.mkdir(parents=True, exist_ok=False)
    results = []
    for label, dirname in PARENTS.items():
        parent_path = ROOT / 'outputs/peft_experiments' / dirname
        before = inspect_parent(parent_path)['identity']
        command = [sys.executable, 'experiment.py', 'run', '--parent-experiment', str(parent_path),
                   '--config', 'outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json',
                   '--steps', '1', '--max-seq-len', '32', '--no-dev-evaluation',
                   '--output-root', str(output_root / label)]
        print(f'{label}: starting bounded 1-step smoke', flush=True)
        with (OUT / f'{label}_smoke.log').open('x') as stream:
            subprocess.run(command, cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT)
        children = [p.parent for p in (output_root / label).glob('*/stage.json')]
        if len(children) != 1:
            raise AssertionError('Expected exactly one new stage')
        child = children[0]
        with (OUT / f'{label}_reload.log').open('x') as stream:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--validate-child', str(child),
                            '--parent', str(parent_path)], cwd=ROOT, check=True,
                           stdout=stream, stderr=subprocess.STDOUT)
        assert inspect_parent(parent_path)['identity'] == before
        result = json.loads((child / 'smoke_verification.json').read_text())
        result['label'] = label
        result['training_cli'] = command
        results.append(result)
        write_json(OUT / 'real_smoke_summary.json', results)
        print(f"{label}: passed, changed {result['updated_tensor_count']}/{result['adapter_tensor_count']} tensors; child reloaded exactly", flush=True)
    return results


if __name__ == '__main__':
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-child', type=Path)
    parser.add_argument('--parent', type=Path)
    args = parser.parse_args()
    if args.validate_child:
        if not args.parent:
            parser.error('--parent required with --validate-child')
        validate_child(args.validate_child.resolve(), args.parent.resolve())
    else:
        run_smokes()
