"""Evaluation-only resume with an external watchdog policy; sealed code stays unchanged."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

from scripts import lswe_v2_prefix_formal as formal

v, old, io, trial, ROOT = formal.v, formal.old, formal.io, formal.trial, formal.ROOT
MIB = 2**20
POLICY = dict(version='eval-windows-emergency-v1', warning_mib=1024,
              commit_critical_mib=256, commit_seconds=6,
              physical_critical_mib=128, combined_commit_mib=768,
              full_psi_avg10=20, physical_and_pressure_seconds=15,
              stale_warn_seconds=2, stale_stop_seconds=15)


class WindowsGuard:
    def __init__(self):
        self.since = {}

    def sample(self, now, age, physical, commit, full_psi):
        p = POLICY
        warnings = [f'windows_{metric}_low' for metric, value in
                    (('physical', physical), ('commit', commit)) if value < p['warning_mib']*MIB]
        if age > p['stale_warn_seconds']:
            self.since.clear()
            warnings.append('windows_sample_stale')
            return warnings, 'windows_telemetry_lost' if age >= p['stale_stop_seconds'] else None
        if commit <= 0:
            return warnings, 'windows_commit_exhausted'
        stop = None
        for reason, bad, seconds in (
            ('windows_commit_critical', commit < p['commit_critical_mib']*MIB, p['commit_seconds']),
            ('windows_severe_pressure', physical < p['physical_critical_mib']*MIB and
             (commit < p['combined_commit_mib']*MIB or full_psi >= p['full_psi_avg10']),
             p['physical_and_pressure_seconds']),
        ):
            if not bad:
                self.since.pop(reason, None)
            elif now-self.since.setdefault(reason, now) >= seconds:
                stop = stop or reason
        return warnings, stop


def checked_configuration():
    cfg, seal = formal.configuration()
    run_id = io.digest(cfg)
    if cfg != io.read_json(ROOT/'configuration.json'):
        raise ValueError('Sealed formal configuration changed')
    if io.read_json(ROOT/'budget.json')['run_id'] != run_id:
        raise ValueError('Budget identity changed')
    plan = io.read_json(ROOT/'execution_plan.json')
    train = ROOT/'training/dpo'
    weights = io.read_json(train/'weights.json')
    wanted = {f'step-{i:03}.pt' for i in range(1, len(plan['train'])+1)}
    if (plan['run_id'] != run_id or weights['run_id'] != run_id or
            len(weights['history']) != len(wanted) or not wanted or
            {f.name for f in train.glob('step-*.pt')} != wanted or
            weights['asset_sha256'] != old.aa.sha(train/'merged_columns.npz')):
        raise ValueError('Eval-only resume requires the completed, sealed DPO train and merge')
    return cfg, seal


def watched(args, fd, deadline, limit, cfg):
    if len(args) != 4 or args[0] != 'eval':
        raise ValueError('Eval-only resume refuses to start a training worker')
    import psutil
    env = old.v3.assets.worker_env(io)
    env.update(cfg['allocator'], OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='12', MKL_NUM_THREADS='12')
    policy = dict(**POLICY, run_id=io.digest(cfg), scope='eval supervisor only',
                  supervisor_sha256=old.aa.sha(Path(__file__)),
                  replaces='Windows physical or commit < 1 GiB for 8 s; initial headroom >= 1 GiB',
                  unchanged='WSL thresholds, deadline, per-batch limit, eval worker and sealed experiment identity')
    policy_id = io.digest(policy)
    io.immutable_json(ROOT/'watchdog/policies'/f'{policy_id}.json', policy)
    dest = ROOT/'watchdog'/f'{time.time_ns()}-eval'; dest.mkdir(parents=True)
    stop_at = min(deadline, time.time()+limit)
    vm0 = trial.vm_events(); sw0 = psutil.swap_memory().used; t0 = time.monotonic()
    guard = WindowsGuard(); p = None; rc = None; cause = None; peak = 0; minima = {}; warnings_seen = set()
    try:
        with trial.Host() as host, (dest/'samples.jsonl').open('x') as log:
            if not host.poll(12):
                raise RuntimeError('Initial Windows telemetry unavailable')
            if host.latest['commit_remaining'] <= 0:
                cause = 'windows_commit_exhausted'
            elif psutil.virtual_memory().available < 5*formal.GIB:
                cause = 'initial_wsl_resource_guard'
            else:
                cmd = [sys.executable, '-s', '-B', '-u', '-m', 'scripts.lswe_v2_prefix_formal', 'worker', *map(str, args)]
                p = subprocess.Popen(cmd, cwd=io.ROOT, env=env, start_new_session=True, pass_fds=(fd,))
                print('EVAL_WORKER_STARTED', *args[1:], f'pid={p.pid}', f'run_id={policy["run_id"]}',
                      f'policy={policy_id}', f'telemetry={dest.name}', flush=True)
                proc = psutil.Process(p.pid)
                while p.poll() is None:
                    try:
                        host.poll(); rss = proc.memory_info().rss; proc_status = trial.linux_process(p.pid)
                    except (psutil.NoSuchProcess, FileNotFoundError):
                        break
                    now = time.monotonic(); windows = host.latest
                    vm = psutil.virtual_memory(); swap = psutil.swap_memory().used
                    events = trial.vm_events(); full_psi = trial.pressure().get('full', {}).get('avg10', 0.)
                    peak = max(peak, rss, proc_status.get('VmHWM', 0))
                    current = dict(wsl_available=vm.available, windows_physical=windows['available_physical'],
                                   windows_commit=windows['commit_remaining'])
                    for k, n in current.items():
                        minima[k] = min(minima.get(k, n), n)
                    warnings, win_stop = guard.sample(now, now-host.stamp, current['windows_physical'],
                                                       current['windows_commit'], full_psi)
                    warnings_seen.update(warnings)
                    log.write(io.dump(dict(timestamp=time.time(), rss=rss, peak_rss=peak, swap_used=swap,
                                           full_psi_avg10=full_psi, warnings=warnings, **current))+'\n'); log.flush()
                    if events.get('oom_kill', 0) > vm0.get('oom_kill', 0): cause = 'wsl_oom_kill_observed'
                    elif time.time() >= stop_at: cause = 'deadline'
                    elif rss > v.RSS or vm.available < int(1.75*formal.GIB) or swap-sw0 > 48*MIB: cause = 'wsl_resource_guard'
                    else: cause = win_stop
                    if cause: break
                    time.sleep(.3)
    except (OSError, RuntimeError, ValueError) as exc:
        cause = f'monitor_failure:{exc}'
    finally:
        if p is not None:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try: p.wait(timeout=6)
                except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
            rc = p.wait()
    vm1 = trial.vm_events()
    delta = {k: vm1[k]-n for k, n in vm0.items() if k in vm1}
    if delta.get('oom_kill', 0) > 0: cause = cause or 'wsl_oom_kill_observed'
    io.publish(dest/'receipt.json', dict(worker=list(args), exit_code=rc, guard=cause, seconds=time.monotonic()-t0,
               observed_peak_rss=peak, minima=minima, vmstat_delta=delta, policy=policy_id,
               warnings=sorted(warnings_seen), run_id=policy['run_id']))
    if rc != 0 or cause:
        raise RuntimeError(f'{args}: exit={rc}, guard={cause}, telemetry={dest.name}')


def main():
    v.ROOT = ROOT; v.configuration = checked_configuration; v.watched = watched
    v.runner('resume', v.sealed_data())


if __name__ == '__main__':
    main()
