#!/usr/bin/env python3
"""Stdlib-only tracking management CLI; MLflow lives behind TrackingStore's worker.

Integration: add_parser(subparsers), then dispatch(args) for command='track'.
Standalone: python experiment_tracking.py track pending (or just pending).
No command launches training, evaluation, an MLflow server, or moves checkpoints.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import uuid

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))

from efficient_llm.training.tracking.checkpoints import checkpoint_aliases, execute_prune, inspect_checkpoint, plan_prune, safe_path, verify_relocation  # noqa: E402

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[3]
MANAGEMENT_FIELDS = ('management', 'managed_location', 'managed_pruned', 'checkpoint_events')
_THREAD_LOCKS = {}
_THREAD_LOCKS_GUARD = threading.Lock()
_HELD_LOCKS = threading.local()


@contextmanager
def management_lock(directory, *, root=ROOT):
    """Serialize all management mutations across processes and threads; reentrant."""
    import fcntl
    directory = _tracking_dir(root, directory)
    key = str(directory)
    with _THREAD_LOCKS_GUARD:
        thread_lock = _THREAD_LOCKS.setdefault(key, threading.RLock())
    with thread_lock:
        held = getattr(_HELD_LOCKS, 'paths', None)
        if held is None:
            held = _HELD_LOCKS.paths = set()
        if key in held:
            yield
            return
        directory.mkdir(parents=True, exist_ok=True)
        lock_path = safe_path(directory / '.management.lock', root)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            held.add(key)
            try:
                yield
            finally:
                held.remove(key)
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _utcnow():
    return datetime.now(timezone.utc).isoformat()


def _tracking_dir(root, value=None):
    return safe_path(value or Path(root) / 'experiment_tracking', root)


def _store(args, root):
    from efficient_llm.training.tracking.mlflow_store import TrackingStore  # noqa: E402
    return TrackingStore(tracking_dir=_tracking_dir(root, getattr(args, 'tracking_dir', None)),
                         python=getattr(args, 'tracking_python', None), root=root)


def _refresh(record, root):
    if (record.get('kind') != 'model' or record.get('method') == 'base'
            or (record.get('config') or {}).get('method') == 'base'):
        return dict(record)
    refreshed = {**record, **inspect_checkpoint(record, root=root)}
    refreshed['status'] = refreshed['checkpoint_status']
    return refreshed


def _validate_receipt(action):
    if not isinstance(action, dict) or action.get('schema_version') != 1 or action.get('kind') != 'model':
        raise ValueError('unsupported receipt schema')
    if not isinstance(action.get('id'), str) or not action['id'].strip():
        raise ValueError('receipt id must be a nonempty string')
    if action.get('action') not in {'protect', 'unprotect', 'relocate', 'prune'}:
        raise ValueError('unsupported receipt action')
    stamp = action.get('created_at')
    if not isinstance(stamp, str):
        raise ValueError('receipt created_at must be an ISO timestamp')
    _datetime(stamp)
    if action.get('state') not in {'prepared', 'committed'}:
        raise ValueError('invalid receipt state')
    patch = action.get('record_patch')
    if not isinstance(patch, dict) or not isinstance(patch.get('management'), dict):
        raise ValueError('receipt record_patch/management must be objects')
    if patch['management'].get('updated_at') != stamp:
        raise ValueError('receipt management timestamp mismatch')
    for field in ('protected', 'pruned'):
        if field in patch['management'] and type(patch['management'][field]) is not bool:
            raise ValueError('receipt protection/prune flags must be boolean')
    for field in ('managed_location', 'managed_pruned'):
        if field in patch and type(patch[field]) is not bool:
            raise ValueError('receipt managed flags must be boolean')
    if 'checkpoint_path' in patch and patch['checkpoint_path'] is not None and not isinstance(patch['checkpoint_path'], str):
        raise ValueError('receipt checkpoint_path must be a string')
    for field in ('status', 'checkpoint_status'):
        if field in patch and not isinstance(patch[field], str):
            raise ValueError('receipt checkpoint status must be a string')
    if 'checkpoint_events' in patch and (not isinstance(patch['checkpoint_events'], list)
            or any(not isinstance(event, dict) for event in patch['checkpoint_events'])):
        raise ValueError('receipt checkpoint_events must be a list of objects')
    return action


def _read_receipts(tracking_dir):
    """Recovery only: each action is one JSON receipt, not an alternate run ledger."""
    latest = {}
    warnings = []
    for path in sorted((tracking_dir / 'actions').glob('*.json')):
        if path.is_symlink():
            warnings.append(f'symlink management receipt ignored: {path}')
            continue
        try:
            action = _validate_receipt(json.loads(path.read_text(encoding='utf-8')))
            key = action['id']
            if action.get('state') != 'committed':
                warnings.append(f'incomplete management action requires inspection: {path}')
                continue
            if key not in latest or action['created_at'] > latest[key]['created_at']:
                latest[key] = action
        except (ValueError, TypeError, KeyError, OSError) as exc:
            warnings.append(f'invalid management receipt {path}: {exc}')
    return latest, warnings


def _managed_overlay(incoming, previous):
    merged = dict(incoming)
    for key in MANAGEMENT_FIELDS:
        if key in previous:
            merged[key] = deepcopy(previous[key])
    if previous.get('managed_location'):
        merged['checkpoint_path'] = previous.get('checkpoint_path')
    if previous.get('managed_pruned'):
        merged['checkpoint_status'] = 'pruned'
        merged['status'] = 'pruned'
    return merged


def sync_records(store, collected, *, root=ROOT, tracking_dir=None):
    with management_lock(_tracking_dir(root, tracking_dir), root=root):
        return _sync_records_locked(store, collected, root=root, tracking_dir=tracking_dir)


def _sync_records_locked(store, collected, *, root=ROOT, tracking_dir=None):
    root = Path(root)
    directory = _tracking_dir(root, tracking_dir)
    existing = {(r['kind'], r['id']): r for r in store.records()}
    safe_path(directory / 'actions', root)
    receipts, receipt_warnings = _read_receipts(directory)
    records = []
    for source in collected.get('records', []):
        key = source['kind'], source['id']
        previous = existing.get(key, {})
        record = _managed_overlay(source, previous)
        if source['kind'] == 'model' and source['id'] in receipts:
            receipt = receipts[source['id']]
            old_time = previous.get('management', {}).get('updated_at', '')
            if receipt['created_at'] >= old_time:
                record = _managed_overlay(record, receipt['record_patch'])
        records.append(_refresh(record, root))
    stored = store.upsert(records) if records else []
    return {'records': stored, 'count': len(stored),
            'warnings': list(collected.get('warnings', [])) + receipt_warnings}


def _receipt(directory, record, action, reason, *, root=ROOT, state='committed', receipt_path=None, plan=None):
    directory = safe_path(directory, root)
    actions = safe_path(directory / 'actions', root)
    actions.mkdir(parents=True, exist_ok=True)
    stamp = record['management']['updated_at']
    patch = {key: deepcopy(record[key]) for key in MANAGEMENT_FIELDS if key in record}
    for key in ('checkpoint_path', 'checkpoint_status', 'status'):
        if key in record:
            patch[key] = record[key]
    payload = {'schema_version': 1, 'kind': 'model', 'id': record['id'],
               'action': action, 'reason': reason, 'created_at': stamp,
               'state': state, 'record_patch': patch}
    if plan is not None:
        payload['prune_plan'] = deepcopy(plan)
        payload['expected_deleted_files'] = [item['name'] for item in plan['files']]
    path = Path(receipt_path) if receipt_path else actions / (stamp.replace(':', '-') + '-' + uuid.uuid4().hex + '.json')
    fd, temporary = tempfile.mkstemp(prefix='.receipt-', suffix='.tmp', dir=actions)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if receipt_path:
            os.replace(temporary, path)  # Never truncate the sole prepared recovery evidence.
        else:
            os.link(temporary, path)  # Exclusive atomic publication, never overwrite a receipt.
            os.unlink(temporary)
        directory_fd = os.open(actions, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def manage_record(store, record, action, *, root=ROOT, tracking_dir=None,
                  destination=None, reason=None, execute=False):
    """Serialize the complete action and re-read metadata, never trust a stale caller."""
    if record.get('kind') != 'model':
        raise ValueError('checkpoint management requires a model record')
    with management_lock(_tracking_dir(root, tracking_dir), root=root):
        current = store.get('model', record['id'])
        if current is None:
            raise ValueError(f'unknown model ID: {record["id"]}')
        return _manage_record_locked(store, current, action, root=root, tracking_dir=tracking_dir,
                                     destination=destination, reason=reason, execute=execute)


def _manage_record_locked(store, record, action, *, root=ROOT, tracking_dir=None,
                          destination=None, reason=None, execute=False):
    if record.get('kind') != 'model':
        raise ValueError('checkpoint management requires a model record')
    directory = _tracking_dir(root, tracking_dir)
    updated = deepcopy(record)
    records = store.records()
    if action == 'prune':
        preview = plan_prune(record, records, root)
        if not execute:
            return preview
        if not reason or not reason.strip():
            raise ValueError('--execute requires --reason')
    elif action == 'relocate':
        if not reason or not reason.strip():
            raise ValueError('relocate requires --reason')
        updated.update(verify_relocation(record, destination, root))
        if any(alias['id'] != record['id'] for alias in checkpoint_aliases(updated, records, root)):
            raise ValueError('relocation target is already bound to another model ID')
        updated.update(managed_location=True, managed_pruned=False, status='available')
    elif action not in {'protect', 'unprotect'}:
        raise ValueError(f'unsupported management action: {action}')
    stamp = _utcnow()
    management = deepcopy(updated.get('management', {}))
    management.update(updated_at=stamp, last_action=action, reason=reason or '')
    if action in {'protect', 'unprotect'}:
        management['protected'] = action == 'protect'
    if action == 'relocate':
        management.update(pruned=False, relocated_path=updated['checkpoint_path'])
    updated['management'] = management
    event = {'action': action, 'created_at': stamp, 'reason': reason or ''}
    if action == 'relocate':
        event.update(old_path=record.get('checkpoint_path'), new_path=updated['checkpoint_path'])
    updated['checkpoint_events'] = list(updated.get('checkpoint_events', [])) + [event]
    receipt_path = None
    if action == 'prune':
        if not preview['eligible']:
            raise ValueError('prune blocked: ' + '; '.join(preview['blocked_reasons']))
        receipt_path = _receipt(directory, updated, action, reason, root=root, state='prepared', plan=preview)
        try:
            result = execute_prune(record, records, reason=reason, root=root)
        except Exception:
            # Leave a prepared receipt for explicit recovery after a partial OS failure.
            raise
        management['pruned'] = True
        updated.update(managed_pruned=True, checkpoint_status='pruned', status='pruned')
        event['deleted_files'] = result['deleted_files']
    else:
        result = {'id': record['id'], 'action': action}
    _receipt(directory, updated, action, reason, root=root, receipt_path=receipt_path,
             plan=preview if action == 'prune' else None)
    stored = store.upsert([updated])[0]
    return {**result, 'record': stored}


def resolve_record(store, kind, alias):
    """Resolve a unique CLI alias without changing stored identity or lineage."""
    exact = store.get(kind, alias)
    if exact is not None:
        return exact
    matches = []
    for record in store.records(kind=kind):
        aliases = {str(record.get('experiment_id') or ''),
                   str((record.get('config') or {}).get('experiment_id') or '')}
        for source in record.get('source_paths') or []:
            for component in Path(source).parts:
                aliases.add(component)
                aliases.add(component.rsplit('-', 1)[-1])
        if alias in aliases or (len(alias) >= 6 and record['id'].startswith(alias)):
            matches.append(record)
    if len(matches) != 1:
        qualifier = 'ambiguous' if matches else 'unknown'
        raise ValueError(f'{qualifier} {kind} ID/alias: {alias}')
    return matches[0]


def lineage(records, model_id):
    models = {r['id']: r for r in records if r.get('kind') == 'model'}
    if model_id not in models:
        raise ValueError(f'unknown model ID: {model_id}')
    chain, seen = [], set()
    current = model_id
    while current:
        if current in seen:
            raise ValueError(f'cycle in model lineage at {current}')
        seen.add(current)
        if current not in models:
            chain.append({'id': current, 'missing_record': True})
            break
        chain.append(models[current])
        current = models[current].get('parent_model_id')
    children = [r for r in models.values() if r.get('parent_model_id') == model_id]
    return {'id': model_id, 'ancestors': chain, 'children': children}


def protocol_identity(path):
    data = Path(path).read_bytes()
    manifest = json.loads(data)
    protocol = manifest.get('protocol_sha256')
    if manifest.get('scope') != 'full' or not isinstance(protocol, str) or len(protocol) != 64:
        raise ValueError('pending requires a full manifest with protocol_sha256')
    return {'protocol_sha256': protocol, 'manifest_sha256': hashlib.sha256(data).hexdigest()}


def _dev_accuracy(model_id, records):
    values = []
    for record in records:
        if (record.get('kind') != 'evaluation' or record.get('model_id') != model_id
                or record.get('evaluation_scope') != 'dev' or record.get('split') != 'train'
                or record.get('status') != 'completed' or record.get('integrity', {}).get('passed') is not True):
            continue
        value = record.get('metrics', {}).get('accuracy', record.get('accuracy'))
        if isinstance(value, (float, int)) and not isinstance(value, bool) and 0 <= value <= 1:
            values.append(float(value))
    return max(values) if values else None


def pending_models(records, identity, *, include_smoke=False):
    completed = {r.get('model_id') for r in records if r.get('kind') == 'evaluation'
                 and r.get('verified_full_test') is True
                 and r.get('protocol_sha256') == identity['protocol_sha256']
                 and r.get('manifest_sha256') == identity['manifest_sha256']}
    result = []
    for model in records:
        if model.get('kind') != 'model' or model['id'] in completed:
            continue
        if not include_smoke and (model.get('smoke') or model.get('scope') in {'smoke', 'synthetic'}):
            continue
        result.append({**model, 'dev_accuracy': _dev_accuracy(model['id'], records),
                       'pending_reason': 'no verified full test for the exact formal protocol/manifest'})
    return result


def _datetime(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def filter_records(records, args):
    result = []
    for record in records:
        config = record.get('config') or {}
        if getattr(args, 'rank', None) is not None and record.get('rank', config.get('rank')) != args.rank:
            continue
        if getattr(args, 'method', None) is not None and record.get('method', config.get('method')) != args.method:
            continue
        if not getattr(args, 'include_smoke', False) and (record.get('smoke') or record.get('scope') in {'smoke', 'synthetic'}):
            continue
        after, before = getattr(args, 'created_after', None), getattr(args, 'created_before', None)
        if after or before:
            if not record.get('created_at'):
                continue
            created = _datetime(record['created_at'])
            if (after and created < _datetime(after)) or (before and created > _datetime(before)):
                continue
        minimum = getattr(args, 'dev_min', None)
        if minimum is not None and (record.get('dev_accuracy') is None or record['dev_accuracy'] < minimum):
            continue
        result.append(record)
    sort = getattr(args, 'sort', 'created_at')
    reverse = sort.startswith('-')
    key = sort.lstrip('-')
    if key not in {'id', 'created_at', 'rank', 'method', 'dev_accuracy', 'checkpoint_bytes', 'weight_bytes'}:
        raise ValueError(f'unsupported sort field: {key}')
    present = [r for r in result if r.get(key) is not None]
    absent = [r for r in result if r.get(key) is None]
    present.sort(key=lambda r: (r[key], r['id']), reverse=reverse)
    return present + sorted(absent, key=lambda r: r['id'])


def _filters(parser):
    parser.add_argument('--rank', type=int)
    parser.add_argument('--method')
    parser.add_argument('--created-after', help='Inclusive ISO-8601 timestamp; timezone-less values use UTC')
    parser.add_argument('--created-before', help='Inclusive ISO-8601 timestamp; timezone-less values use UTC')
    parser.add_argument('--dev-min', type=float, help='Minimum TRAIN dev accuracy, on the 0..1 scale')
    parser.add_argument('--sort', default='created_at', help='Field, optionally prefixed with - (use --sort=-created_at)')
    parser.add_argument('--include-smoke', action='store_true', help='Include smoke and synthetic records')


def _common(parser, suppress=False):
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument('--tracking-dir', default=default, help='Default: experiment_tracking (SQLite mlflow.db)')
    parser.add_argument('--tracking-python', default=default, help='Independent MLflow worker Python')
    parser.add_argument('--json', action='store_true', default=argparse.SUPPRESS, help='JSON output (the default)')
    parser.add_argument('--details', action='store_true', default=argparse.SUPPRESS,
                        help='Print complete stored records, including raw snapshots/row metadata')


def add_parser(subparsers):
    parser = subparsers.add_parser('track', help='MLflow tracking and safe checkpoint management')
    _common(parser)
    actions = parser.add_subparsers(dest='track_command', required=True)
    for name in ('list', 'pending'):
        child = actions.add_parser(name)
        _common(child, True)
        _filters(child)
        if name == 'list':
            child.add_argument('--kind', default='model', choices=('model', 'training', 'evaluation', 'all'))
        else:
            child.add_argument('--protocol', '--manifest', dest='protocol', default=None,
                               help='Full formal manifest; default outputs/gsm8k_full_v1/manifest.json')
    child = actions.add_parser('sync', help='Idempotently import collector records and restore management receipts')
    _common(child, True)
    child.add_argument('path', nargs='?')
    for name in ('show', 'lineage', 'refresh', 'relocate', 'prune', 'protect', 'unprotect'):
        child = actions.add_parser(name)
        _common(child, True)
        child.add_argument('id', nargs='?' if name == 'refresh' else None)
        if name == 'show':
            child.add_argument('--kind', default='model', choices=('model', 'training', 'evaluation'))
        if name == 'relocate':
            child.add_argument('destination')
        if name in {'relocate', 'prune', 'protect', 'unprotect'}:
            child.add_argument('--reason', required=name == 'relocate')
        if name == 'prune':
            mode = child.add_mutually_exclusive_group()
            mode.add_argument('--execute', action='store_true', help='Explicitly delete verified selected weights; requires --reason')
            mode.add_argument('--dry-run', action='store_true', help='Default; never deletes files')
    return parser


_SUMMARY_FIELDS = (
    'kind', 'id', 'model_id', 'mlflow_run_id', 'rank', 'method', 'parent_model_id', 'training_id',
    'created_at', 'completed_at', 'scope', 'smoke', 'status', 'checkpoint_path_relative',
    'checkpoint_path', 'checkpoint_status', 'checkpoint_bytes', 'weight_bytes', 'dev_accuracy',
    'verified_full_test', 'protocol_sha256', 'manifest_sha256', 'accuracy', 'correct', 'total',
    'pending_reason', 'missing_record', 'management', 'active_pid', 'active_writer',
)
_RAW_FIELDS = frozenset({'snapshots', 'rows_metadata', 'loss_curve', 'raw_rows'})


def _without_raw(value):
    if isinstance(value, dict):
        return {key: _without_raw(item) for key, item in value.items() if key not in _RAW_FIELDS}
    if isinstance(value, list):
        return [_without_raw(item) for item in value]
    return value


def _record_summary(record):
    summary = {key: record[key] for key in _SUMMARY_FIELDS if key in record}
    config = record.get('config') or {}
    budget = {key: config[key] for key in ('rank', 'method', 'epochs', 'steps', 'effective_batch_size',
                                          'parent_experiment') if key in config}
    if budget:
        summary['config_summary'] = budget
    if record.get('metrics'):
        summary['metrics'] = {key: value for key, value in record['metrics'].items()
                              if isinstance(value, (str, int, float, bool)) or value is None}
    return summary


def compact_output(command, result, *, evaluations=()):
    """Only the printed view is compact; API callers retain complete records."""
    if command == 'sync':
        records = result['records']
        kinds = sorted({record['kind'] for record in records})
        return {'count': result['count'],
                'counts_by_kind': {kind: sum(record['kind'] == kind for record in records) for kind in kinds},
                'ids_by_kind': {kind: [record['id'] for record in records if record['kind'] == kind] for kind in kinds},
                'warnings': result['warnings']}
    if command in {'list', 'pending', 'refresh'}:
        summaries = []
        for record in result:
            summary = _record_summary(record)
            related = [_record_summary(e) for e in evaluations if e.get('kind') == 'evaluation'
                       and record.get('kind') == 'model' and e.get('model_id') == record['id']]
            if related:
                summary['evaluations'] = related
            summaries.append(summary)
        return summaries
    if command == 'lineage':
        return {'id': result['id'], 'ancestors': [_record_summary(r) for r in result['ancestors']],
                'children': [_record_summary(r) for r in result['children']]}
    view = _without_raw(result)
    if command == 'show' and result.get('kind') == 'model':
        view['evaluations'] = [_record_summary(e) for e in evaluations
                               if e.get('model_id') == result['id']]
    return view


def dispatch(args, *, root=ROOT, store=None):
    """Print JSON and return structured results; exceptions stay visible to the lead."""
    root = Path(root).absolute()
    store = store if store is not None else _store(args, root)
    command = args.track_command
    if command == 'sync':
        from efficient_llm.training.tracking.records import collect_all, collect_experiment  # noqa: E402
        collected = (collect_experiment(args.path, root=root) if args.path else collect_all(root=root))
        result = sync_records(store, collected, root=root, tracking_dir=args.tracking_dir)
        for warning in result['warnings']:
            print(f'tracking warning: {warning}', file=sys.stderr)
    elif command in {'list', 'pending'}:
        records = store.records()
        if command == 'pending':
            identity = protocol_identity(args.protocol or root / 'outputs/gsm8k_full_v1/manifest.json')
            selected = pending_models(records, identity, include_smoke=args.include_smoke)
        else:
            selected = [r for r in records if args.kind == 'all' or r['kind'] == args.kind]
            selected = [{**r, 'dev_accuracy': _dev_accuracy(r['id'], records)} if r['kind'] == 'model' else r
                        for r in selected]
        # Cheap metadata filters first: a rank-specific query must not hash every
        # other model's potentially multi-GB residual just to discard it later.
        prefilter = argparse.Namespace(**vars(args))
        prefilter.sort = 'id'
        selected = filter_records(selected, prefilter)
        result = filter_records([_refresh(r, root) for r in selected], args)
    elif command == 'lineage':
        result = lineage(store.records(), resolve_record(store, 'model', args.id)['id'])
        result['ancestors'] = [_refresh(r, root) for r in result['ancestors']]
        result['children'] = [_refresh(r, root) for r in result['children']]
    elif command == 'refresh':
        with management_lock(_tracking_dir(root, args.tracking_dir), root=root):
            records = [resolve_record(store, 'model', args.id)] if args.id else store.records(kind='model')
            if any(r is None for r in records):
                raise ValueError(f'unknown model ID: {args.id}')
            result = store.upsert([_refresh(r, root) for r in records])
    else:
        kind = getattr(args, 'kind', 'model')
        record = resolve_record(store, kind, args.id)
        if command == 'show':
            result = _refresh(record, root)
        else:
            result = manage_record(store, record, command, root=root,
                tracking_dir=args.tracking_dir, destination=getattr(args, 'destination', None),
                reason=args.reason, execute=getattr(args, 'execute', False))
    if getattr(args, 'details', False):
        view = result
    else:
        evaluations = (records if command in {'list', 'pending'} else
                       store.records(kind='evaluation') if command == 'show' and result.get('kind') == 'model' else ())
        view = compact_output(command, result, evaluations=evaluations)
    print(json.dumps(view, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(dest='command', required=True))
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] != 'track' and argv[0] not in {'-h', '--help'}:
        argv.insert(0, 'track')
    args = parser.parse_args(argv)
    try:
        dispatch(args)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f'tracking error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
