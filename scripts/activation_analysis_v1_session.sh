#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=outputs/activation_analysis_v1
name=activation-analysis-v1
old=${THINKING_OLD_PROJECT:-"$PWD/../qwen3.5-0.8b-lora-cpu-inference"}
export THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-"$old/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
export THINKING_COMMON=${THINKING_COMMON:-"$old/common.py"}
export THINKING_EXTRACTOR=${THINKING_EXTRACTOR:-"$old/eval_gsm8k.py"}
export THINKING_PARSER=${THINKING_PARSER:-"$old/outputs/thinking_pilot_20261117_v1/thinking_parser.py"}
unset PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12 OMP_NUM_THREADS=12
case "${1:-}" in
  prepare|smoke) exec .venv-train-local/bin/python -s -B -u -m scripts.activation_analysis_v1 "$1" ;;
  status)
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'tmux: active'; else echo 'tmux: inactive'; fi
    python3 -B - "$root" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1]); print('replay',len(list((p/'activation').glob('*.npz'))),'/80', 'edit audit',(p/'edit_audit.json').exists())
print('new validation batches',len(list((p/'validation').glob('*.json'))),'/8','complete',(p/'complete.json').exists())
for f in sorted(p.glob('execution.*.log'),key=lambda f:f.stat().st_mtime_ns)[-1:]:print('log:',f)
PY
    ;;
  start|resume)
    test -s "$root/plan.json"; test -s "$root/smoke.json"; test ! -e "$root/complete.json"
    if [[ $1 == resume && ! -e $root/configuration.json || $1 == start && -e $root/configuration.json ]]; then
      echo 'Use start for fresh config; resume after config exists' >&2; exit 2
    fi
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'Already running' >&2; exit 2; fi
    log=$(mktemp "$root/execution.XXXXXXXX.log")
    printf -v cmd '%q ' env -u PYTHONHOME -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
      "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_COMMON=$THINKING_COMMON" "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" \
      .venv-train-local/bin/python -s -B -u -m scripts.activation_analysis_v1 "$1"
    printf -v code '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""
    printf -v logfile '%q' "$log"
    tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $code >> $logfile 2>&1"
    printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log" ;;
  *) echo 'Usage: bash scripts/activation_analysis_v1_session.sh prepare|smoke|start|resume|status' >&2; exit 2 ;;
esac
