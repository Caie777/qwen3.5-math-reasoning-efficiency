#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=thinking-lora-sft-v1
out=outputs/thinking_lora_sft_v1
old=${THINKING_OLD_PROJECT:-"$PWD/../qwen3.5-0.8b-lora-cpu-inference"}
export THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-"$old/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
export THINKING_COMMON=${THINKING_COMMON:-"$old/common.py"}
export THINKING_EXTRACTOR=${THINKING_EXTRACTOR:-"$old/eval_gsm8k.py"}
export THINKING_PARSER=${THINKING_PARSER:-"$old/outputs/thinking_pilot_20261117_v1/thinking_parser.py"}
export THINKING_TRAIN_PARQUET=${THINKING_TRAIN_PARQUET:-"$old/.cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet"}
unset PYTHONHOME PYTHONPATH LSWE_V2_RSS_TIER
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
case "${1:-}" in
  status)
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'tmux: active'; else echo 'tmux: inactive'; fi
    python3 - "$out" <<'PY'
import sys
from pathlib import Path
out=Path(sys.argv[1]); audit=out.with_name('efficiency_audit_v1')
for label,f in [('static_audit',audit/'static.json'),('speed_and_correctness_gate',audit/'recommendation.json'),('training',out/'training/complete.json'),('evaluation',out/'complete.json')]:
    print(label, 'complete' if f.exists() else 'pending')
for arm in ('clc','sft'):
    print(arm, sum(1 for _ in (out/'generation/dev').glob(f'*-{arm}.json')), '/32 dev batches')
for sub,label in [('failures','failure'),('.','execution')]:
    files=sorted((out/sub).glob('*.json' if label=='failure' else 'execution.*.log'),key=lambda f:f.stat().st_mtime_ns)
    if files: print(label, files[-1])
PY
    ;;
  check-eval)
    exec .venv-train-local/bin/python -s -B -m scripts.thinking_lora_sft_v1_eval_resume check
    ;;
  start|resume|resume-eval)
    test ! -e "$out/complete.json"
    if [[ $1 == start && -e $out/inputs.json ]]; then echo 'Use resume for existing stage artifacts.' >&2; exit 2; fi
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'Already running' >&2; exit 2; fi
    if tmux -L lswe-v2-prefix has-session -t '=lswe-v2-prefix' 2>/dev/null; then echo 'Existing LSWE model session must finish first' >&2; exit 2; fi
    log=$(mktemp "$out/execution.XXXXXXXX.log")
    module=scripts.thinking_lora_sft_v1; action=$1
    if [[ $1 == resume-eval || ( $1 == resume && -e $out/training/complete.json ) ]]; then
      module=scripts.thinking_lora_sft_v1_eval_resume; action=resume
    fi
    printf -v cmd '%q ' env "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_COMMON=$THINKING_COMMON" \
      "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" "THINKING_TRAIN_PARQUET=$THINKING_TRAIN_PARQUET" \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
      .venv-train-local/bin/python -s -B -u -m "$module" "$action"
    printf -v command '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""; printf -v file '%q' "$log"
    tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $command >> $file 2>&1"
    printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log"
    ;;
  *) echo 'Usage: bash scripts/thinking_lora_sft_v1_session.sh start|resume|resume-eval|check-eval|status' >&2; exit 2;;
esac
