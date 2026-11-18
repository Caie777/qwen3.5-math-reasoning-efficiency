"""Opt-in epoch snapshots of one uninterrupted Vanilla training stage."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import random

from transformers import TrainerCallback

from efficient_llm.core.common import write_json  # noqa: E402
from efficient_llm.training.config import spec_hash  # noqa: E402
from efficient_llm.training.runtime import file_record  # noqa: E402


def checkpoint_snapshot_marker(spec, root, *, epoch, global_step):
    """Identity of a model snapshot, explicitly NOT another training stage."""
    stage_id = spec.get('stage_id', Path(root).name)
    return {'schema_version': 1, 'model_id': f'{stage_id}-epoch-{int(epoch)}',
            'training_stage_id': stage_id, 'source_experiment': str(Path(root).resolve()),
            'source_config_hash': spec_hash(spec),
            'epoch': int(epoch), 'global_step': int(global_step),
            'optimizer_reinitialized': False, 'scheduler_reinitialized': False,
            'independent_training_stage': False}


@contextmanager
def _preserve_training_state(model):
    """Serialization and best-effort tracking may not consume the training RNG."""
    import numpy as np
    import torch
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    modes = [(module, module.training) for module in model.modules()]
    try:
        yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        for module, training in modes:
            module.training = training


class EpochCheckpointCallback(TrainerCallback):
    def __init__(self, trainer, tokenizer, spec, root, budget):
        epochs = spec.get('epochs')
        if (spec.get('method') != 'vanilla' or type(epochs) not in (int, float)
                or epochs <= 0 or not float(epochs).is_integer()):
            raise ValueError('save_each_epoch requires Vanilla and a positive integer epochs budget')
        if trainer.args.dataloader_drop_last or trainer.args.world_size != 1 or not trainer.args.use_cpu:
            raise ValueError('save_each_epoch requires CPU world_size=1 and dataloader_drop_last=False')
        self.trainer, self.tokenizer, self.spec = trainer, tokenizer, spec
        self.root, self.budget, self.epochs = Path(root).resolve(), budget, int(epochs)
        self.epoch_checkpoints = []
        self.continuity = {'single_trainer_train_call': True, 'optimizer_reinitialized_between_epochs': False,
                           'scheduler_reinitialized_between_epochs': False, 'epochs': []}
        self.optimizer = self.scheduler = None

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if optimizer is None or lr_scheduler is None:
            raise RuntimeError('Epoch snapshots require an existing optimizer and scheduler')
        self.optimizer, self.scheduler = optimizer, lr_scheduler
        self.continuity.update(optimizer_object_id=id(optimizer), scheduler_object_id=id(lr_scheduler))

    def on_epoch_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        epoch = len(self.epoch_checkpoints) + 1
        if (optimizer is not self.optimizer or lr_scheduler is not self.scheduler
                or abs(state.epoch - epoch) > 1e-6
                or state.global_step != epoch * self.budget['optimizer_steps_per_epoch']):
            raise RuntimeError('Epoch boundary or optimizer/scheduler continuity changed')
        steps = [float(value['step']) for value in optimizer.state.values() if 'step' in value]
        proof = {'epoch': epoch, 'global_step': state.global_step,
                 'optimizer_object_id': id(optimizer), 'scheduler_object_id': id(lr_scheduler),
                 'adam_state_step_min': min(steps) if steps else None,
                 'adam_state_step_max': max(steps) if steps else None,
                 'scheduler_last_epoch': lr_scheduler.last_epoch}
        self.continuity['epochs'].append(proof)
        target = self.root if epoch == self.epochs else self.root / 'epochs' / f'epoch-{epoch}'
        entry = {**checkpoint_snapshot_marker(self.spec, self.root, epoch=epoch, global_step=state.global_step),
                 'experiment_path': str(target), 'adapter_path': str(target / 'adapter'),
                 'status': 'pending', 'completed': False}
        if epoch == self.epochs:
            entry['model_id'] = self.spec.get('stage_id', self.root.name)
        self.epoch_checkpoints.append(entry)
        if epoch < self.epochs:
            with _preserve_training_state(self.trainer.model):
                self._save_snapshot(target, entry)
        return control

    def _save_snapshot(self, target, entry):
        from efficient_llm.training.tracking.hooks import safe_sync_experiment  # noqa: E402
        target.mkdir(parents=True, exist_ok=False)
        marker = {key: value for key, value in entry.items()
                  if key not in ('experiment_path', 'adapter_path', 'status', 'completed')}
        # Publish the snapshot discriminator before config: concurrent collectors
        # must never mistake this model checkpoint for another TrainingRun.
        write_json(target / 'checkpoint_snapshot.json', marker)
        self.trainer.save_model(str(target / 'adapter'))
        self.tokenizer.save_pretrained(target / 'adapter')
        self.trainer.state.save_to_json(str(target / 'trainer_state.json'))
        bound = {**self.spec, 'stage_id': marker['model_id']}
        config_hash = spec_hash(bound)
        # Copy complete recorded identities, never synthesize base/tokenizer/parent metadata.
        provenance = json.loads((self.root / 'provenance.json').read_text())
        source_stage = json.loads((self.root / 'stage.json').read_text())
        sampling = json.loads((self.root / 'sampling.json').read_text())
        adapter = file_record(target / 'adapter/adapter_model.safetensors')
        adapter_config = file_record(target / 'adapter/adapter_config.json')
        stage = {**source_stage, 'stage_id': marker['model_id'], 'training_config': bound,
                 'training_stage_id': marker['training_stage_id'], 'checkpoint_snapshot': True,
                 'independent_training_stage': False, 'optimizer_reinitialized': False,
                 'scheduler_reinitialized': False, 'completed_steps': entry['global_step'],
                 'completed_epochs': entry['epoch'], 'new_checkpoint': str(target / 'adapter'),
                 'new_adapter_identity': {'adapter_sha256': adapter['sha256'],
                                          'adapter_config_sha256': adapter_config['sha256']}}
        provenance.update(config_hash=config_hash, stage=stage, checkpoint_snapshot=marker,
                          adapter_sha256=adapter['sha256'], adapter_config_sha256=adapter_config['sha256'],
                          residual_sha256=None, residual_metadata_sha256=None)
        budget = {**self.budget, 'completed_steps': entry['global_step'],
                  'completed_epochs': entry['epoch'], 'checkpoint_snapshot': True}
        metrics = {'completed_steps': entry['global_step'], 'completed_epochs': entry['epoch'],
                   'checkpoint_snapshot': True, 'independent_training_stage': False,
                   'optimizer_reinitialized': False, 'scheduler_reinitialized': False,
                   'training_budget': budget, 'continuity': copy.deepcopy(self.continuity)}
        for name, value in (('sampling', sampling), ('stage', stage), ('provenance', provenance),
                            ('training_budget', budget), ('train_metrics', metrics)):
            write_json(target / f'{name}.json', value)
        write_json(target / 'integrity.json', {'passed': True, 'config_hash': config_hash,
            'checkpoint_snapshot': True, 'completed_steps': entry['global_step'],
            'adapter': adapter, 'adapter_config': adapter_config, 'full_test_started': False})
        write_json(target / 'status.json', {'status': 'completed', 'checkpoint_snapshot': True,
                                           'independent_training_stage': False})
        write_json(target / 'config.json', {**bound, 'config_hash': config_hash,
                                           'experiment_id': target.name})
        entry.update(completed=True, status='completed')
        try:
            safe_sync_experiment(target, event='epoch_checkpoint_saved')
        except Exception:
            pass  # Tracking must never break uninterrupted training.

    def final_saved(self):
        """Called only after the original final save has succeeded (no extra copy)."""
        if len(self.epoch_checkpoints) != self.epochs:
            raise RuntimeError('Not all requested epochs completed')
        self.epoch_checkpoints[-1].update(completed=True, status='completed')
