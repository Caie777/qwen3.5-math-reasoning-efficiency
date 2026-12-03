"""Encoding-safe, best-effort diagnostics for a sealed watchdog supervisor."""
import base64
import subprocess
import sys

from scripts import evaluate_thinking_sft as io

KERNEL = ['sh', '-c', "dmesg --color=never 2>&1 | awk 'tolower($0) ~ /oom|out of memory|killed process|not permitted/ {print}' | tail -25"]
WINDOWS = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
           '[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); '
           '$t=(Get-Date).AddMinutes(-20); Get-WinEvent -FilterHashtable '
           "@{LogName='System';StartTime=$t;ID=2004,41,1001,6008} -MaxEvents 12 -ErrorAction SilentlyContinue | "
           'Select-Object TimeCreated,Id,ProviderName,Message | ConvertTo-Json -Compress']


def safe_output(blob, limit, key):
    raw = (blob or b'')[-limit:]
    try:
        return {key: raw.decode('utf-8')}
    except UnicodeDecodeError:
        return {key: raw.decode('utf-8', errors='replace'), f'{key}_raw_tail_base64': base64.b64encode(raw).decode('ascii')}


def capture(command):
    try:
        r = subprocess.run(command, capture_output=True, timeout=14)
    except subprocess.TimeoutExpired as exc:
        return dict(timeout=True, command_error=str(exc), **safe_output(exc.output,7000,'output'), **safe_output(exc.stderr,1000,'error'))
    except OSError as exc:
        return dict(command_error=str(exc))
    return dict(exit_code=r.returncode, **safe_output(r.stdout,7000,'output'), **safe_output(r.stderr,1000,'error'))


def diagnostics(path, pid, before, after, rc, cause):
    # The caller has already published its resource receipt. Never replace its exception.
    try:
        count=after.get('oom_kill',0)-before.get('oom_kill',0)
        io.publish(path,dict(pid=pid,rc=rc,emergency=cause,wsl_oom_kill_delta=count,
            kernel=capture(KERNEL), windows=capture(WINDOWS),
            interpretation='Watchdog stop requested; reason in emergency' if cause else
            ('SIGKILL concurrent with WSL OOM; verify PID before attribution' if rc==-9 and count>0 else
             'Worker OOM not established; consult the watchdog receipt and worker log')))
    except Exception as exc:
        print(f'Best-effort diagnostics unavailable: {type(exc).__name__}: {exc}; original stop={cause!r}, exit={rc}',
              file=sys.stderr,flush=True)
