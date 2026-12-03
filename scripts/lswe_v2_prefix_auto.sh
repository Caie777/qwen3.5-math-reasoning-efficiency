#!/usr/bin/env bash
# Optional handoff: join the independent preflight, then let the formal runner validate all receipts.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
session=scripts/lswe_v2_prefix_session.sh
out=outputs/learnable_weight_editing_v2/attempt-prefix-bounded
if [[ ! -f $out/outcome.json ]] && ! tmux -L lswe-v2-prefix has-session -t '=lswe-v2-prefix' 2>/dev/null; then
    if [[ -e $out/configuration.json ]]; then
        echo 'Interrupted preflight: preserve existing diagnostics; no automatic retry.' >&2
        exit 1
    fi
    bash "$session" preflight
fi
python3 - "$out/outcome.json" <<'PY'
import json, os, select, subprocess, sys
from pathlib import Path
outcome = Path(sys.argv[1])
if not outcome.exists():
    error = None
    try:
        pane = subprocess.run(
            ['tmux', '-L', 'lswe-v2-prefix', 'list-panes', '-s', '-t', '=lswe-v2-prefix:', '-F', '#{pane_pid}'],
            capture_output=True, text=True, errors='replace',
        )
        fields = pane.stdout.split()
        if pane.returncode != 0:
            error = f'tmux pane lookup failed (exit {pane.returncode})'
            if pane.stderr.strip():
                error += f': {pane.stderr.strip()}'
        elif len(fields) != 1 or not fields[0].isascii() or not fields[0].isdecimal():
            error = 'tmux did not return one decimal pane PID'
        else:
            pid = int(fields[0])
            if pid <= 0:
                error = 'tmux returned a nonpositive pane PID'
            else:
                try:
                    with os.fdopen(os.pidfd_open(pid)) as handle:
                        event = select.poll(); event.register(handle.fileno(), select.POLLIN); event.poll()
                except ProcessLookupError:
                    pass  # The pane exited between lookup and pidfd_open; check the outcome below.
    except (OSError, ValueError, OverflowError) as exc:
        error = f'Unable to wait for the tmux pane: {exc}'
    if error and not outcome.exists():
        sys.exit(f'{error}. Formal training not started; rerun the handoff after preflight finishes.')
expected = dict.fromkeys(('short', 'chosen3346', 'pair4198', 'pair4235'), 'passed')
if not outcome.exists() or json.loads(outcome.read_text()).get('stages') != expected:
    sys.exit('Preflight not passed; formal training not started. See telemetry and preflight receipts.')
PY
exec bash "$session" start
