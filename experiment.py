#!/usr/bin/env python3
"""Backward-compatible entrypoint for the config-driven PEFT screening runner.

The implementation now lives in :mod:`efficient_llm.training.runner`. This file
only re-exports it, so documented commands such as ``python experiment.py run``,
``python experiment.py track sync`` or ``python experiment.py track lineage ID``
keep working exactly as before. New code should import the package module.
"""
import sys

from efficient_llm.training.runner import (  # noqa: F401
    FROZEN_DATA_CONFIG, OUTPUT, PUBLIC_FROZEN_DATA_CONFIG, PUBLIC_HISTORICAL_TARGETS,
    _assert_adapter_targets, _bound, _calibration_identity, _claim_run_directory,
    _complete_adapter, _dora_initialization_report, _evaluation_checkpoint, _guard_model_source,
    _inventory, _retry_json, _sample, _spec_from_args, guided_artifact, main, parser, plan,
    run, screen, verify,
)

if __name__ == "__main__":
    sys.exit(main())
