"""Fail-closed checkpoint inspection and explicit-ID deletion primitives.

No MLflow/model imports. Deletion requires verified expected identities, a reason,
no protection/activity/dependency blockers, and a project outputs path. Callers
must use synthetic fixtures for tests. Relocation never moves files.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC_SUBTREE = Path('outputs/peft_experiments/_mlflow_integration_v1')
_WEIGHT = re.compile(r'(?:adapter_model[^/]*\.(?:safetensors|bin)|tara_residual[^/]*\.(?:safetensors|bin|pt|pth))\Z')
_SHA256 = re.compile(r'[0-9a-fA-F]{64}\Z')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_path(path, root=ROOT, *, allow_external=False):
    """Reject symlinks; destructive operations additionally require project scope."""
    root = Path(root).absolute()
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = Path(os.path.abspath(path))
    if not allow_external and (not path.is_relative_to(root) or path == root):
        raise ValueError('checkpoint path must remain strictly inside project root')
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError(f'symlink checkpoint component forbidden: {part}')
    return path


def expected_paths(record, path=None, root=ROOT, *, allow_external=True):
    directory = safe_path(path or record.get('checkpoint_path') or '.', root, allow_external=allow_external)
    expected = record.get('expected_files')
    if not isinstance(expected, dict) or not expected:
        raise ValueError('checkpoint has no verified expected_files identity')
    result = []
    for name, identity in expected.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or not relative.parts:
            raise ValueError('expected file must be a safe checkpoint-relative path')
        candidate = safe_path(directory / relative, root, allow_external=allow_external)
        if not candidate.is_relative_to(directory):
            raise ValueError('expected file escapes checkpoint directory')
        if not isinstance(identity, dict) or not _SHA256.fullmatch(str(identity.get('sha256', ''))):
            raise ValueError(f'unverified expected file identity: {name}')
        size = identity.get('bytes')
        if size is not None and (type(size) is not int or size < 0):
            raise ValueError(f'invalid expected file size: {name}')
        result.append((name, candidate, identity))
    return directory, result


def inspect_checkpoint(record, path=None, root=ROOT):
    """Hash real files; never infer availability from a training status string."""
    result = {'checkpoint_status': 'missing', 'checkpoint_bytes': 0,
              'weight_bytes': 0, 'missing_files': [], 'corrupt_files': [], 'inspection_errors': []}
    try:
        directory, expected = expected_paths(record, path, root)
        result['checkpoint_path'] = str(directory)
        result['checkpoint_path_relative'] = (str(directory.relative_to(Path(root).absolute()))
                                              if directory.is_relative_to(Path(root).absolute()) else None)
        for name, candidate, identity in expected:
            if not candidate.is_file():
                result['missing_files'].append(name)
                continue
            size = candidate.stat().st_size
            if _WEIGHT.fullmatch(name):
                result['weight_bytes'] += size
            if ((identity.get('bytes') is not None and size != identity['bytes'])
                    or sha256_file(candidate) != identity['sha256'].lower()):
                result['corrupt_files'].append(name)
        if directory.is_dir():
            for current, directories, files in os.walk(directory, followlinks=False):
                directories[:] = [name for name in directories if not (Path(current) / name).is_symlink()]
                for name in files:
                    candidate = Path(current) / name
                    if not candidate.is_symlink() and candidate.is_file():
                        result['checkpoint_bytes'] += candidate.stat().st_size
        required = {'adapter_config.json'}
        if not any(_WEIGHT.fullmatch(name) and name.startswith('adapter_model') for name, _, _ in expected):
            required.add('adapter_model.safetensors')
        if (record.get('config') or {}).get('guided_rank', 0):
            required.update({'tara_residual.safetensors', 'tara_residual.json'})
        undocumented = required - {name for name, _, _ in expected}
        if result['corrupt_files']:
            result['checkpoint_status'] = 'corrupt'
        elif undocumented:
            result['checkpoint_status'] = 'incomplete'
            result['inspection_errors'].append('required identities absent: ' + ', '.join(sorted(undocumented)))
        elif not result['missing_files']:
            result['checkpoint_status'] = 'available'
        elif record.get('management', {}).get('pruned') and all(
                not candidate.exists() for name, candidate, _ in expected if _WEIGHT.fullmatch(name)):
            result['checkpoint_status'] = 'pruned'
        elif len(result['missing_files']) < len(expected):
            result['checkpoint_status'] = 'incomplete'
    except (ValueError, OSError) as exc:
        result['checkpoint_status'] = 'unverified'
        result['inspection_errors'].append(str(exc))
    return result


def verify_relocation(record, destination, root=ROOT):
    result = inspect_checkpoint(record, destination, root)
    if result['checkpoint_status'] != 'available':
        raise ValueError('relocation identity mismatch: ' + str(result))
    directory = Path(result['checkpoint_path'])
    actual_weights = {p.name for p in directory.iterdir() if _WEIGHT.fullmatch(p.name)}
    expected_weights = {name for name in record['expected_files'] if _WEIGHT.fullmatch(name)}
    if actual_weights != expected_weights:
        raise ValueError('relocation contains additional/unexpected adapter weights')
    return result


def pid_alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lock_blocks(path):
    if path.is_symlink():
        return True
    if not path.exists():
        return False
    # These producers use flock and leave their files behind after releasing it.
    if path.name == 'verification_state.lock' or path.name.endswith('.claim.lock'):
        import fcntl
        try:
            with path.open('rb') as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            return False
        except OSError:
            return True
    return True  # Unknown lock protocol is not permission to delete.


_CHECKPOINT_FLAGS = frozenset({
    '--parent-experiment', '--parent_experiment', '--experiment-dir', '--experiment_dir',
    '--adapter-path', '--adapter_path', '--adapter-dir', '--adapter_dir',
    '--checkpoint-path', '--checkpoint_path', '--init-checkpoint', '--init_checkpoint',
    '--lora-path', '--lora_path', '--resume-from-checkpoint', '--resume_from_checkpoint',
})


class _ProcProcess:
    """Read-only Linux fallback when the management interpreter has no psutil."""
    def __init__(self, pid):
        self.pid = pid
        self.path = Path('/proc') / str(pid)

    def cmdline(self):
        return [os.fsdecode(part) for part in (self.path / 'cmdline').read_bytes().split(b'\0') if part]

    def cwd(self):
        return os.readlink(self.path / 'cwd')

    def name(self):
        return (self.path / 'comm').read_text().strip()


def _management_command(argv):
    # Skip only the actual script/module entrypoint, never an arbitrary 'track'
    # word inside another program's arguments or a Python -c source string.
    if '-c' in argv[:3]:
        return False
    if '-m' in argv:
        index = argv.index('-m')
        return index + 1 < len(argv) and argv[index + 1] == 'experiment_tracking'
    scripts = [(i, Path(token).name) for i, token in enumerate(argv) if token.endswith('.py')]
    if not scripts:
        return False
    index, script = scripts[0]
    return script == 'experiment_tracking.py' or (
        script == 'experiment.py' and index + 1 < len(argv) and argv[index + 1] == 'track')


def active_process_reasons(record, records=(), root=ROOT):
    """Observe loading consumers before writer locks or tracking hooks exist.

    psutil is preferred; the /proc fallback keeps stdlib-only management usable.
    No process is signalled. Relative flag paths use that process's own cwd.
    """
    checkpoint = record.get('checkpoint_path')
    if not checkpoint:
        return []
    directory = Path(checkpoint)
    if not directory.is_absolute():
        directory = Path(root) / directory
    directory = directory.resolve()
    targets = {directory, directory.parent}
    known = {r.get('active_pid') for r in (record, *records) if _related(record, r)}
    try:
        import psutil
    except ImportError:
        try:
            processes = [_ProcProcess(int(entry.name)) for entry in os.scandir('/proc') if entry.name.isdigit()]
        except OSError as exc:
            return [f'cannot inspect active checkpoint consumers: {exc}']
        denied, gone = (PermissionError,), (FileNotFoundError, ProcessLookupError)
    else:
        processes = psutil.process_iter()
        denied, gone = (psutil.AccessDenied, PermissionError), (psutil.NoSuchProcess, ProcessLookupError, FileNotFoundError)
    reasons = []
    try:
        for process in processes:
            if process.pid == os.getpid():
                continue
            try:
                argv = process.cmdline()
            except gone:
                continue
            except denied:
                try:
                    name = process.name().lower()
                except gone:
                    continue
                except denied:
                    name = ''
                if process.pid in known or any(word in name for word in ('python', 'experiment', 'train', 'eval')):
                    reasons.append(f'cannot inspect potentially related process PID {process.pid}: AccessDenied')
                continue
            if _management_command(argv):
                continue
            values = []
            for index, token in enumerate(argv):
                flag, separator, inline = token.partition('=')
                if flag in _CHECKPOINT_FLAGS:
                    value = inline if separator else (argv[index + 1] if index + 1 < len(argv) else '')
                    if value:
                        values.append(value)
            for value in values:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    try:
                        path = Path(process.cwd()) / path
                    except gone:
                        break
                    except denied:
                        reasons.append(f'cannot resolve checkpoint argument of process PID {process.pid}: AccessDenied')
                        break
                try:
                    path = path.resolve()
                except (OSError, ValueError):
                    reasons.append(f'cannot resolve checkpoint argument of process PID {process.pid}')
                    break
                if path in targets or path.is_relative_to(directory):
                    reasons.append(f'active checkpoint consumer process PID {process.pid}')
                    break
    except (OSError, *denied) as exc:
        reasons.append(f'cannot complete active checkpoint consumer scan: {exc}')
    return reasons


def _related(record, other):
    model_id = record.get('id')
    return (other.get('id') == model_id or other.get('model_id') == model_id
            or other.get('parent_model_id') == model_id
            or (record.get('training_id') and other.get('id') == record['training_id'])
            or (record.get('checkpoint_path') and other.get('checkpoint_path') == record['checkpoint_path']))


def checkpoint_aliases(record, records=(), root=ROOT):
    def canonical(value):
        path = Path(value)
        return (path if path.is_absolute() else Path(root) / path).resolve()
    if not record.get('checkpoint_path'):
        return [record]
    target = canonical(record['checkpoint_path'])
    aliases = {record['id']: record}
    for other in records:
        if other.get('kind') == 'model' and other.get('checkpoint_path'):
            if canonical(other['checkpoint_path']) == target:
                aliases[other['id']] = other
    return list(aliases.values())


def plan_prune(record, records=(), root=ROOT):
    """Return a transparent preview; eligibility is not authorization to execute."""
    reasons = []
    if not isinstance(record.get('id'), str) or not record['id'].strip():
        reasons.append('explicit stable model ID is required')
    inspection = inspect_checkpoint(record, root=root)
    if (record.get('kind') != 'model' or record.get('is_base')
            or record.get('method') == 'base' or record.get('id') in {'base', 'model:base'}):
        reasons.append('base/non-adapter models cannot be pruned')
    aliases = checkpoint_aliases(record, records, root)
    if len(aliases) > 1:
        reasons.append('checkpoint has shared model-ID bindings; relocate to independent verified copies before pruning')
    for alias in aliases:
        if alias.get('management', {}).get('protected') or alias.get('protected'):
            reasons.append(f'model/checkpoint alias is manually protected: {alias["id"]}')
    if inspection['checkpoint_status'] != 'available':
        reasons.append('checkpoint identity is not verified available')
    candidates = []
    try:
        directory, expected = expected_paths(record, root=root, allow_external=False)
        reasons.extend(active_process_reasons(record, records, root))
        if not directory.is_relative_to(Path(root).absolute() / 'outputs'):
            reasons.append('prune is restricted to the project outputs directory')
        for name, candidate, identity in expected:
            if _WEIGHT.fullmatch(name):
                if candidate.exists() and candidate.stat().st_nlink != 1:
                    reasons.append(f'hard-linked weight is forbidden: {name}')
                candidates.append({'path': str(candidate), 'name': name, **identity,
                                   'bytes': candidate.stat().st_size if candidate.is_file() else identity.get('bytes')})
        if not candidates:
            reasons.append('no allowlisted adapter/tara weights in expected_files')
        if directory.is_dir():
            actual = {p.name for p in directory.iterdir() if _WEIGHT.fullmatch(p.name)}
            if actual - {item['name'] for item in candidates}:
                reasons.append('untracked adapter/tara weights present; identity incomplete')
        # Re-read ownership and nested evaluation locks, not just stale DB fields.
        for parent in (directory, directory.parent):
            owner_path = parent / '.attempt_owner.json'
            if owner_path.exists() or owner_path.is_symlink():
                try:
                    if owner_path.is_symlink():
                        raise ValueError('symlink owner marker')
                    owner = json.loads(owner_path.read_text(encoding='utf-8'))
                    if not isinstance(owner, dict):
                        raise ValueError('malformed owner marker')
                    if pid_alive(owner.get('pid')):
                        reasons.append('live filesystem training owner PID')
                except (ValueError, OSError):
                    reasons.append('unreadable filesystem owner marker')
        if directory.parent.is_dir():
            for current, directories, files in os.walk(directory.parent, followlinks=False):
                directories[:] = [name for name in directories if not (Path(current) / name).is_symlink()]
                if any(name.endswith('.lock') and _lock_blocks(Path(current) / name) for name in files):
                    reasons.append('nested writer/evaluation lock present')
                    break
        # Do not mistake a sibling experiment's permanent claim file for ours.
        below = directory
        for parent in (directory, *directory.parents):
            if parent == Path(root).absolute():
                break
            if parent in (directory, directory.parent):
                locks = list(parent.glob('*.lock')) if parent.is_dir() else []
            else:
                locks = [parent / ('.' + below.name + '.claim.lock')]
                locks += [parent / name for name in ('.write.lock', 'writer.lock', 'train.lock', 'eval.lock')]
            if any(_lock_blocks(lock) for lock in locks):
                reasons.append(f'writer/evaluation lock present: {parent}')
                break
            below = parent
    except (ValueError, OSError) as exc:
        reasons.append(str(exc))
    for other in (record, *records):
        if any(_related(alias, other) for alias in aliases) and (
                other.get('active_writer') or pid_alive(other.get('active_pid'))):
            reasons.append('active training/evaluation PID or writer for checkpoint/alias')
            break
    alias_ids = {alias['id'] for alias in aliases}
    children = [r for r in records if r.get('kind') == 'model' and r.get('parent_model_id') in alias_ids]
    for child in children:
        if child.get('incremental') is not False or child.get('self_contained') is not True:
            reasons.append(f'child dependency is incremental/unknown: {child.get("id")}')
        elif inspect_checkpoint(child, root=root)['checkpoint_status'] != 'available':
            reasons.append(f'child is not independently verified available: {child.get("id")}')
    return {'id': record.get('id'), 'dry_run': True, 'eligible': not reasons,
            'blocked_reasons': sorted(set(reasons)), 'files': candidates,
            'bytes_to_free': sum(item.get('bytes') or 0 for item in candidates),
            'inspection': inspection,
            'execution_policy': 'explicit ID + --execute + nonempty --reason; all safety gates must pass',
            'warnings': ['Only explicitly selected IDs may be executed; latest/continuation candidates are not bulk-selected.']}


def execute_prune(record, records=(), *, reason, root=ROOT):
    """Delete only allowlisted, verified weights after explicit human authorization."""
    if not reason or not reason.strip():
        raise ValueError('--execute requires a nonempty --reason')
    plan = plan_prune(record, records, root)
    if not plan['eligible']:
        raise ValueError('prune blocked: ' + '; '.join(plan['blocked_reasons']))
    # Re-check every identity immediately before deletion. Metadata is not allowlisted.
    for item in plan['files']:
        candidate = safe_path(item['path'], root)
        if candidate.stat().st_nlink != 1 or sha256_file(candidate) != item['sha256'].lower():
            raise ValueError('checkpoint changed after prune preview')
    active = active_process_reasons(record, records, root)
    if active:
        raise ValueError('prune blocked: ' + '; '.join(active))
    for item in plan['files']:
        safe_path(item['path'], root).unlink()
    return {**plan, 'dry_run': False, 'executed': True, 'reason': reason,
            'deleted_files': [item['name'] for item in plan['files']]}
