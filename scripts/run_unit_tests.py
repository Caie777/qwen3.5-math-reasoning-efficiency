#!/usr/bin/env python3
"""Conservative offline no-training test entrypoint.

Runs every test module under ``tests/`` (including the migrated subpackages) with
network resolution and opt-in integrations disabled. No training smoke, real
calibration smoke, model downloads, actual model weights, optional real MLflow
integration, or one-off night-shell tests are executed. Synthetic
tensors/forward/backward, mock Trainers and JSON fixtures are allowed.

Requires the isolated CPU training environment (torch/transformers/peft); the
stdlib-only framework suites are also runnable on their own, e.g.::

    python3 -m unittest discover -s tests/evaluation -t .
    python3 -m unittest discover -s tests/quantization -t .
"""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TESTS = ROOT / 'tests'

# Kept as an explicit exclusion list so a stray opt-in or helper module can never
# be picked up by discovery. Discovery itself walks tests/**/test_*.py.
EXCLUDED = ()


def test_module_names():
    """Every ``tests/**.py`` matching ``test_*.py`` as an importable dotted name."""
    names = []
    for path in sorted(TESTS.rglob('test_*.py')):
        relative = path.relative_to(ROOT).with_suffix('')
        names.append('.'.join(relative.parts))
    return tuple(name for name in names if name not in EXCLUDED)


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
    names = test_module_names()
    if not names:
        raise SystemExit('no test modules discovered under tests/')
    print(f'{len(names)} test modules discovered', file=sys.stderr)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name)
                               for name in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
