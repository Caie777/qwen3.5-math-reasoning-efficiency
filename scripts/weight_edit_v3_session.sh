#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=outputs/weight_editing_reproduction_v3
name=weight-edit-v3
old=${THINKING_OLD_PROJECT:-"$PWD/../qwen3.5-0.8b-lora-cpu-inference"}
export THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-"$old/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"}
export THINKING_COMMON=${THINKING_COMMON:-"$old/common.py"}
export THINKING_EXTRACTOR=${THINKING_EXTRACTOR:-"$old/eval_gsm8k.py"}
export THINKING_PARSER=${THINKING_PARSER:-"$old/outputs/thinking_pilot_20261117_v1/thinking_parser.py"}
unset PYTHONHOME PYTHONPATH
export OPENBLAS_NUM_THREADS=1
case "${1:-}" in
  status)
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'tmux: active'; else echo 'tmux: inactive'; fi
    python3 -B - "$out" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); s=p/'selection.json'
print('probe results:',len(list((p/'profiles').glob('*.json'))),'selected [batch, threads]:',json.loads(s.read_text())['selected'] if s.exists() else 'pending')
for mode,n in (('on',96),('off',48)):
 print(mode, 'sealed pairs',f'{len(list((p/mode/"records").glob("*-pair.json")))}/{n}',
       'durable batches',len(list((p/'batches'/mode).glob('*.json'))))
print('complete:',(p/'complete.json').exists())
for x in sorted(p.glob('execution.*.log'),key=lambda x:x.stat().st_mtime_ns)[-1:]: print('log:',x)
PY
    ;;
  smoke) exec .venv-train-local/bin/python -s -B -u -m scripts.run_weight_edit_v3 --smoke ;;
  start|resume)
    test -s "$out/frozen.json"
    if [[ -e $out/complete.json ]]; then echo 'Already complete' >&2; exit 2; fi
    if [[ $1 == resume && ! -e $out/configuration.json || $1 == start && -e $out/configuration.json ]]; then
      echo 'Use start before configuration exists, resume afterwards' >&2; exit 2
    fi
    if tmux -L "$name" has-session -t "=$name" 2>/dev/null; then echo 'Already running' >&2; exit 2; fi
    log=$(mktemp "$out/execution.XXXXXXXX.log"); args=()
    if [[ $1 == resume ]]; then args+=(--resume); fi
    printf -v cmd '%q ' env -u PYTHONHOME -u PYTHONPATH OPENBLAS_NUM_THREADS=1 \
      "THINKING_COMMON=$THINKING_COMMON" "THINKING_EXTRACTOR=$THINKING_EXTRACTOR" "THINKING_PARSER=$THINKING_PARSER" \
      "THINKING_SNAPSHOT=${THINKING_SNAPSHOT:-}" .venv-train-local/bin/python -s -B -u -m scripts.run_weight_edit_v3 "${args[@]}"
    printf -v shellcode '%q' "$cmd; rc=\$?; printf 'PROCESS_EXIT=%s\n' \"\$rc\"; exit \"\$rc\""
    printf -v logfile '%q' "$log"
    tmux -L "$name" new-session -d -s "$name" -c "$PWD" "exec bash -c $shellcode >> $logfile 2>&1"
    printf 'Session: %s\nLog: %s/%s\n' "$name" "$PWD" "$log" ;;
  *) echo 'Usage: bash scripts/weight_edit_v3_session.sh start|resume|status|smoke' >&2; exit 2 ;;
esac
