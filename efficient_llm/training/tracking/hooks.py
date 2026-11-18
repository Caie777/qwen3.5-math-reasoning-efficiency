"""Best-effort manifest-to-MLflow hooks; never change a training/evaluation result.

MLflow runs in its own Python environment. Raw experiment files remain the source
of truth; `experiment.py track sync` repairs missed registrations idempotently.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import uuid

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[3]


def _disabled():
    return os.environ.get('PEFT_TRACKING_DISABLED', '').lower() in ('1', 'true', 'yes')


def _tracking_dir():
    value = os.environ.get('PEFT_MLFLOW_TRACKING_DIR')
    return Path(value).resolve() if value else ROOT / 'experiment_tracking'


def _failure(kind, source, event, error):
    receipt = {'kind': kind, 'source': str(source), 'event': event,
               'at': datetime.now(timezone.utc).isoformat(),
               'error_type': type(error).__name__, 'error': str(error),
               'recovery': 'Re-run experiment.py track sync from the original manifests.'}
    try:
        folder = _tracking_dir() / 'sync_failures'
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (uuid.uuid4().hex + '.json')).open('x') as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    except Exception:
        pass  # Even receipt failures cannot turn a saved checkpoint into failure.
    try:
        print(f'[MLflow tracking warning] {event}: {type(error).__name__}: {error}; '
              'original experiment files are intact; retry with `experiment.py track sync`.',
              file=sys.stderr, flush=True)
    except Exception:
        pass  # A closed logger is not permission to fail successful training.
    return {'tracking_failed': True, 'error': receipt['error']}


def _publish(bundle):
    from efficient_llm.training.tracking.mlflow_store import TrackingStore  # noqa: E402
    records = bundle.get('records', [])
    include_nonproduction = os.environ.get('PEFT_TRACKING_INCLUDE_NONPRODUCTION') == '1'
    if not include_nonproduction:
        records = [r for r in records if r.get('scope', 'production') not in
                   ('test', 'smoke', 'synthetic', 'fixture')]
    if not records:
        return {'synced': 0, 'warnings': bundle.get('warnings', [])}
    store = TrackingStore(tracking_dir=_tracking_dir(),
                          python=os.environ.get('PEFT_MLFLOW_PYTHON') or None, root=ROOT)
    saved = store.upsert(records)
    return {'synced': len(saved), 'warnings': bundle.get('warnings', [])}


def safe_sync_experiment(path, *, event='training_completed'):
    """Register pending/running/completed/failed stage facts, without throwing."""
    if _disabled():
        return {'disabled': True}
    try:
        from efficient_llm.training.tracking.records import collect_experiment  # noqa: E402
        return _publish(collect_experiment(Path(path), root=ROOT))
    except Exception as exc:
        return _failure('training', path, event, exc)


def safe_sync_evaluation(output_jsonl, summary_path, *, context=None,
                         event='evaluation_completed'):
    """Register one eval prefix/result, preserving the collector's full-test gate."""
    if _disabled():
        return {'disabled': True}
    try:
        from efficient_llm.training.tracking.records import collect_evaluation  # noqa: E402
        hint = {'evaluation_started': 'running', 'evaluation_failed': 'incomplete',
                'evaluation_completed': None}.get(event)
        bundle = collect_evaluation(Path(output_jsonl), Path(summary_path),
                                    context=context, root=ROOT, status_hint=hint)
        return _publish(bundle)
    except Exception as exc:
        return _failure('evaluation', output_jsonl, event, exc)
