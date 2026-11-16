#!/usr/bin/env python3
"""Conservative offline no-training test entrypoint; explicit reviewed allowlist.

No training smoke, real calibration smoke, model downloads, actual model weights,
optional real MLflow integration, or one-off night-shell tests are executed.
Synthetic tensors/forward/backward, mock Trainers and JSON fixtures are allowed.
"""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEST_MODULES = (
    'test_answer_extraction',
    'test_compare_experiments',
    'test_experiment_config',
    'test_experiment_continuation',
    'test_experiment_dev',
    'test_experiment_dora',
    'test_experiment_epoch_tracking',
    'test_experiment_evaluation',
    'test_experiment_initialization',
    'test_experiment_placement',
    'test_experiment_runner',
    'test_experiment_runtime',
    'test_experiment_sampling',
    'test_experiment_screening',
    'test_experiment_stage_budget',
    'test_experiment_stage_runner',
    'test_experiment_tracking_hooks',
    'test_experiment_tracking_management',
    'test_experiment_tracking_records',
    'test_gsm8k_full_benchmark',
    'test_gsm8k_sampling_audit',
    'test_mlflow_tracking_store',
    'test_tara',
    'test_tara_balance_integration',
    'test_tara_checkpoint',
    'test_tara_diagnostics',
    'test_tara_eval_integrity',
    'test_tara_eval_models',
    'test_tara_factor_balance',
    'test_tara_formal',
    'test_tara_formal_eval_driver',
    'test_tara_preparation',
    'test_tara_presets',
    'test_fulltest_comparison',
    'test_public_research_configs',
)


def main():
    os.chdir(ROOT)
    # Refuse accidental online resolution or opt-in integrations inherited from a shell.
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      PEFT_TRACKING_DISABLED='1', PYTHONDONTWRITEBYTECODE='1')
    for key in ('PEFT_RUN_TRAINING_SMOKE', 'MLFLOW_REAL_TESTS',
                'RUN_MLFLOW_MANAGEMENT_INTEGRATION'):
        os.environ.pop(key, None)
    for folder in ('outputs', 'outputs/tara', 'outputs/peft_experiments'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    # Also constrain synthetic tensor tests, so they remain small on large hosts.
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName('tests.' + name)
                               for name in TEST_MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
