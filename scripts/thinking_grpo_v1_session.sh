#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=thinking-grpo-v1
out=outputs/thinking_grpo_v1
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
r=Path(sys.argv[1]); entries=list((r/'rollouts').glob('*/*.json'))
print('rollouts:',len(entries),'/128'); print('completed groups:',sum(len(list((r/'rollouts'/f'{i:03}').glob('*.json')))==4 for i in range(32)),'/32')
print('update:',json.loads((r/'update.json').read_text())['status'] if (r/'update.json').exists() else 'pending')
print('complete:',(r/'complete.json').exists())
for pat in ('execution.*.log','failures/*.json'):
 rows=sorted(r.glob(pat),key=lambda f:f.stat().st_mtime_ns)
 if rows: print(rows[-1])
PY
  ;;
 start|resume)
  test ! -e "$out/complete.json"
  if [[ $1 == start && -e $out/configuration.json ]]; then echo 'Use resume for existing artifacts.' >&2;exit 2;fi
  for t in "$name" thinking-lora-sft-v1 lswe-v2-prefix; do
   if tmux -L "$t" has-session -t "=$t" 2>/dev/null; then echo "Already active: $t" >&2;exit 2;fi
  done
  log=$(mktemp "$out/execution.XXXXXXXX.log")
  printf -v cmd '%q ' env "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_COMMON=$THINKING_COMMON" \
    "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" "THINKING_TRAIN_PARQUET=$THINKING_TRAIN_PARQUET" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    .venv-train-local/bin/python -s -B -u -m scripts.thinking_grpo_v1 "$1"
  printf -v command '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""; printf -v file '%q' "$log"
  tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $command >> $file 2>&1"
  printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log"
  ;;
 *) echo 'Usage: bash scripts/thinking_grpo_v1_session.sh start|resume|status' >&2;exit 2;;
esac
