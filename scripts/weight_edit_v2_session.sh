#!/usr/bin/env bash
# Run from any directory; this file starts only when explicitly invoked.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=${WEIGHT_EDIT_ROOT:-outputs/weight_editing_reproduction_v2}
python=${WEIGHT_EDIT_PYTHON:-.venv-train-local/bin/python}
if [[ -z ${WEIGHT_EDIT_PYTHON:-} && ! -x $python ]]; then python=python3; fi
session=weight-edit-v2
socket=weight-edit-v2
args=(--root "$out")
if [[ ${WEIGHT_EDIT_PORTABLE:-0} == 1 ]]; then args+=(--portable); fi
case "${1:-}" in
  start) ;;
  resume) args+=(--resume) ;;
  status)
    if tmux -L "$socket" has-session -t "=$session" 2>/dev/null; then
      printf 'tmux: active\n'
    else
      printf 'tmux: no active session\n'
    fi
    "$python" -B - "$out" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
for mode,n in [('on',32),('off',16)]:
    r=p/mode/'records'
    print(mode, ' '.join(f'{a}={len(list(r.glob(f"*-{a}.json")))}/{n}' for a in ('base','clc','pair')),
          'complete='+(str((p/mode/'runtime.json').is_file())))
print('experiment complete:',(p/'complete.json').is_file())
for f in sorted(p.glob('execution.*.log'), key=lambda f:f.stat().st_mtime_ns)[-1:]:
    print('latest log:',f)
PY
    exit ;;
  *) printf 'Usage: %s start|resume|status\n' "$0" >&2; exit 2 ;;
esac
if [[ -e $out/complete.json ]]; then echo 'Experiment already complete' >&2; exit 2; fi
if [[ ${1} == start && -e $out/configuration.json || ${1} == resume && ! -e $out/configuration.json ]]; then
  echo 'Use start with no configuration.json, resume after configuration.json exists' >&2; exit 2
fi
if tmux -L "$socket" has-session -t "=$session" 2>/dev/null; then echo 'Experiment session already active' >&2; exit 2; fi
log=$(mktemp "$out/execution.XXXXXXXX.log")
# An explicit detached session executes the runner; callers never wait on inference.
opts=(env -u PYTHONPATH -u PYTHONHOME OPENBLAS_NUM_THREADS=1)
for key in WEIGHT_EDIT_ASSETS THINKING_SNAPSHOT THINKING_PARSER THINKING_COMMON THINKING_EXTRACTOR HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_HOME XDG_CACHE_HOME; do
  if [[ -v $key ]]; then opts+=("$key=${!key}"); fi
done
tmux -L "$socket" new-session -d -s "$session" -c "$PWD" bash -c '
  log=$1; shift
  exec >> "$log" 2>&1
  "$@"; rc=$?
  printf "PROCESS_EXIT=%s\n" "$rc"
  exit "$rc"
' _ "$log" "${opts[@]}" "$python" -s -B -u -m scripts.run_weight_edit_v2 "${args[@]}"
printf 'Session: %s\nLog: %s/%s\n' "$session" "$PWD" "$log"
