#!/usr/bin/env bash
# Explicit opt-in reproduction of the recorded 50-step configuration.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${TRAIN_PYTHON:-python}" train.py \
  --run_name mvp --output_dir outputs/lora --results_dir outputs/experiments \
  --train_samples 256 --max_seq_length 384 --max_steps 50 \
  --gradient_accumulation_steps 4 --learning_rate 2e-4 --seed 3407 --threads 4 "$@"
