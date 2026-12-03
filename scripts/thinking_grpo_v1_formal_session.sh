#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=thinking-grpo-v1-formal
out=outputs/thinking_grpo_v1_formal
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
import json,sys
from pathlib import Path
r=Path(sys.argv[1]); groups=list((r/'groups').glob('*.json')); rollouts=list((r/'rollouts').glob('*/*.json'))
print('committed groups:',len(groups),'/512');print('durable rollouts:',len(rollouts),'/2048');print('evaluation:',sum(1 for _ in (r/'generation/dev').glob('*-grpo.json')),'/32 dev batches')
print('training complete:',(r/'training_complete.json').exists());print('complete:',(r/'complete.json').exists())
for pat in ('execution.*.log','failures/*.json'):
 rows=sorted(r.glob(pat),key=lambda f:f.stat().st_mtime_ns)
 if rows: print(rows[-1])
PY
  ;;
 start|resume)
  test ! -e "$out/complete.json"
  if [[ $1 == start && -e $out/configuration.json ]]; then echo 'Use resume for existing artifacts.' >&2;exit 2;fi
  for t in "$name" thinking-grpo-v1 thinking-lora-sft-v1 lswe-v2-prefix; do
   if tmux -L "$t" has-session -t "=$t" 2>/dev/null; then echo "Already active: $t" >&2;exit 2;fi
  done
  log=$(mktemp "$out/execution.XXXXXXXX.log")
  module=scripts.thinking_grpo_v1_formal
  if [[ $1 == resume ]]; then module=scripts.thinking_grpo_v1_formal_recover; fi
  printf -v cmd '%q ' env "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_COMMON=$THINKING_COMMON" \
    "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" "THINKING_TRAIN_PARQUET=$THINKING_TRAIN_PARQUET" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    .venv-train-local/bin/python -s -B -u -m "$module" "$1"
  printf -v command '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""; printf -v file '%q' "$log"
  tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $command >> $file 2>&1"
  printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log"
  ;;
 *) echo 'Usage: bash scripts/thinking_grpo_v1_formal_session.sh start|resume|status' >&2;exit 2;;
esac
