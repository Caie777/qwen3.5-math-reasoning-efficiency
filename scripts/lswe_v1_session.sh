#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=outputs/learnable_weight_editing_v1
name=lswe-v1
old=${THINKING_OLD_PROJECT:-"$PWD/../qwen3.5-0.8b-lora-cpu-inference"}
export THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-"$old/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
export THINKING_COMMON=${THINKING_COMMON:-"$old/common.py"}
export THINKING_EXTRACTOR=${THINKING_EXTRACTOR:-"$old/eval_gsm8k.py"}
export THINKING_PARSER=${THINKING_PARSER:-"$old/outputs/thinking_pilot_20261117_v1/thinking_parser.py"}
unset PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
case "${1:-}" in
smoke) exec .venv-train-local/bin/python -s -B -u -m scripts.lswe_v1 smoke;;
status)
 if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'tmux: active'; else echo 'tmux: inactive'; fi
 python3 -B - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); f=p/'execution_plan.json'
if f.exists():
 z=json.loads(f.read_text()); print('training:',len(z['train']),len(z['val']),z['methods'])
for a in ('sft','dpo'):
 r=p/'training'/a;print(a,'steps',len(list(r.glob('step-*'))),'merged',(r/'weights.json').exists(),'failed',(r/'failed.json').exists())
for a in ('dev','holdout'):print(a,'batches',len(list((p/'generation'/a).glob('*.json'))))
print('complete:',(p/'complete.json').exists())
for log in sorted(p.glob('execution.*.log'),key=lambda z:z.stat().st_mtime_ns)[-1:]:print('log:',log)
PY
 ;;
start|resume)
 test -s "$out/frozen.json"; test -s "$out/smoke/512.json"; test ! -e "$out/complete.json"
 if [[ $1 == start && -e $out/configuration.json || $1 == resume && ! -e $out/configuration.json ]]; then
  echo 'Use start before configuration exists, resume afterwards' >&2; exit 2
 fi
 if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'Already running' >&2; exit 2; fi
 log=$(mktemp "$out/execution.XXXXXXXX.log")
 printf -v cmd '%q ' env -u PYTHONPATH -u PYTHONHOME OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
   "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_PARSER=$THINKING_PARSER" "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_COMMON=$THINKING_COMMON" \
   .venv-train-local/bin/python -s -B -u -m scripts.lswe_v1 "$1"
 printf -v code '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""
 printf -v logfile '%q' "$log"
 tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $code >> $logfile 2>&1"
 printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log"
 ;;
*) echo 'Usage: bash scripts/lswe_v1_session.sh smoke|start|resume|status' >&2; exit 2;;
esac
