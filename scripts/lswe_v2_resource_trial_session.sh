#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=outputs/learnable_weight_editing_v2/attempt-resource-trial
name=lswe-v2-resource
old=${THINKING_OLD_PROJECT:-"$PWD/../qwen3.5-0.8b-lora-cpu-inference"}
export THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-"$old/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
export THINKING_COMMON=${THINKING_COMMON:-"$old/common.py"}
export THINKING_EXTRACTOR=${THINKING_EXTRACTOR:-"$old/eval_gsm8k.py"}
export THINKING_PARSER=${THINKING_PARSER:-"$old/outputs/thinking_pilot_20261117_v1/thinking_parser.py"}
unset PYTHONPATH PYTHONHOME LSWE_V2_RSS_TIER
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12
case "${1:-}" in
status)
 if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'tmux: active'; else echo 'tmux: inactive'; fi
 .venv-train-local/bin/python -s -B -m scripts.lswe_v2_resource_trial status
 ;;
start|resume)
 test ! -e "$out/complete.json"
 if [[ $1 == resume && ! -e $out/configuration.json || $1 == start && -e $out/configuration.json ]]; then
  echo 'Use start for preflight, resume for an existing formal configuration' >&2; exit 2
 fi
 if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'Already running' >&2; exit 2; fi
 log=$(mktemp "$out/execution.XXXXXXXX.log"); action=auto
 if [[ $1 == resume ]]; then action=resume; fi
 printf -v cmd '%q ' env -u PYTHONPATH -u PYTHONHOME -u LSWE_V2_RSS_TIER OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 \
 "THINKING_SNAPSHOT=$THINKING_SNAPSHOT" "THINKING_COMMON=$THINKING_COMMON" "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" \
 .venv-train-local/bin/python -s -B -u -m scripts.lswe_v2_resource_trial "$action"
 printf -v code '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""; printf -v logfile '%q' "$log"
 tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $code >> $logfile 2>&1"
 printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log"
 ;;
*) echo 'Usage: bash scripts/lswe_v2_resource_trial_session.sh start|status|resume' >&2; exit 2;;
esac
