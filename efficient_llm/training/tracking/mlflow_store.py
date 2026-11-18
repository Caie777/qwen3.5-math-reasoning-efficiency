"""Local MLflow metadata storage with an isolated, stdlib-only worker bridge.

The training interpreter never imports MLflow.  Run this file with ``--worker``
using ``.venv-mlflow/bin/python``; stdin/stdout carry a single JSON request/reply.
Only MLflow owns its SQLite schema.  Checkpoint weights are never artifacts.
"""
from __future__ import annotations

import contextlib
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlparse

# Project root; single source of truth is efficient_llm.core.common.ROOT.
ROOT = Path(__file__).resolve().parents[3]
KINDS = ("training", "model", "evaluation")
MLFLOW_VERSION = "3.18.0"
EXPERIMENT_NAMES = {kind: f"peft_{kind}" for kind in KINDS}


class TrackingStoreError(RuntimeError):
    """A local worker or MLflow operation failed; no silent fallback is used."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _validate_verified_schema(record):
    if record.get("kind") == "evaluation" and (
            record.get("status") == "verified" or record.get("verified_full_test") is True):
        if record.get("status") != "verified" or record.get("verified_full_test") is not True:
            raise ValueError("verified evaluation requires status='verified' AND verified_full_test=True")


def _validate_record(record):
    if not isinstance(record, dict):
        raise ValueError("each record must be a JSON object")
    if record.get("kind") not in KINDS:
        raise ValueError(f"record kind must be one of {KINDS}")
    if not isinstance(record.get("id"), str) or not record["id"].strip():
        raise ValueError("record id must be a nonempty stable string, not an MLflow run id")
    # A JSON round trip also prevents callers mutating stored nested values.
    result = json.loads(_json(record))
    result.pop("mlflow_run_id", None)
    _validate_verified_schema(result)
    for field in ("created_at", "completed_at"):
        if result.get(field) is not None:
            _timestamp_ms(result[field])
    return result


def _verified(record):
    return record.get("status") == "verified" or record.get("verified_full_test") is True


def _unknown_identity(value):
    return value is None or value == "" or value == {} or value == []


def _immutable_merge(previous, incoming, path):
    """Fill unknown identity/evidence without forgetting or rewriting known facts."""
    if _unknown_identity(incoming):
        return previous
    if _unknown_identity(previous):
        return incoming
    if isinstance(previous, dict) and isinstance(incoming, dict):
        merged = dict(previous)
        for key, value in incoming.items():
            merged[key] = _immutable_merge(previous.get(key), value, f"{path}.{key}")
        return merged
    if previous != incoming:
        raise TrackingStoreError(
            f"immutable record conflict at {path}; use a new entity/evaluation id for different evidence")
    return previous


def _merge_record(previous, incoming):
    """Merge metadata, retaining immutable identity, evidence and managed paths."""
    _validate_verified_schema(incoming)
    if previous is None:
        return incoming
    _validate_verified_schema(previous)
    entity = f"{previous['kind']}:{previous['id']}"
    if (previous["kind"], previous["id"]) != (incoming["kind"], incoming["id"]):
        raise TrackingStoreError(f"immutable record conflict at {entity}.kind/id")
    # Lower-trust rediscovery cannot alter a verified record. A second verified
    # import may add absent evidence, but must never replace established facts.
    if _verified(previous) and not _verified(incoming):
        return previous
    merged = {**previous, **incoming}
    if incoming["kind"] == "evaluation" and _verified(previous):
        for key in ("model_id", "training_id", "base_id", "base_identity", "protocol_sha256",
                    "protocol_hash", "protocol_digest", "protocol_identity", "manifest_sha256",
                    "raw_sha256", "raw_digest", "raw_file", "rows_metadata", "integrity",
                    "metrics", "correct", "total", "accuracy", "config", "snapshots",
                    "phase", "split", "evaluation_scope", "verified_full_test"):
            if key in previous or key in incoming:
                merged[key] = _immutable_merge(previous.get(key), incoming.get(key), f"{entity}.{key}")
        if previous.get("status") == "verified":
            merged["status"] = "verified"
    if incoming["kind"] == "model":
        for key in ("model_id", "parent_model_id", "base_id", "training_id", "base_identity", "expected_files"):
            if key in previous or key in incoming:
                merged[key] = _immutable_merge(previous.get(key), incoming.get(key), f"{entity}.{key}")
        # A normal scanner never sets managed_*; only explicit management does.
        if previous.get("managed_location") and not incoming.get("managed_location"):
            for key in ("checkpoint_path", "checkpoint_path_relative", "checkpoint_status", "status", "managed_location"):
                if key in previous:
                    merged[key] = previous[key]
        if previous.get("managed_pruned") and not incoming.get("managed_location"):
            for key in ("checkpoint_path", "checkpoint_path_relative", "checkpoint_status", "status",
                        "managed_pruned", "managed_location"):
                if key in previous:
                    merged[key] = previous[key]
        events = []
        seen = set()
        for event in previous.get("checkpoint_events", []) + incoming.get("checkpoint_events", []):
            signature = _json(event)
            if signature not in seen:
                events.append(event)
                seen.add(signature)
        if events:
            merged["checkpoint_events"] = events
    return merged


def _timestamp_ms(value):
    """Accept source ISO8601, epoch seconds or epoch milliseconds, never mtime now."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("timestamp cannot be boolean")
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                value = parsed.timestamp()
            except ValueError as exc:
                raise ValueError(f"invalid source timestamp: {value!r}") from exc
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid source timestamp: {value!r}")
    return int(value if value >= 100_000_000_000 else value * 1000)


def _run_status(record):
    status = record.get("status")
    # Checkpoint availability is NOT the outcome of an earlier training run.
    # A model entity (including an external base or a subsequently pruned model)
    # is a completed metadata entity unless explicitly declared incomplete.
    if status in ("running", "pending"):
        return "RUNNING"
    if status in ("failed", "invalid", "error"):
        return "FAILED"
    if status in ("incomplete", "interrupted", "killed", "aborted"):
        return "KILLED"
    if status in ("completed", "verified") or record["kind"] == "model":
        return "FINISHED"
    return "KILLED"  # Unknown training/evaluation outcomes must not imply success.


class TrackingStore:
    """Thin subprocess API; all records and relationships use stable entity IDs.

    ``upsert`` returns saved records with an additional ``mlflow_run_id``.
    ``get`` returns None only when the entity genuinely does not exist; backend
    failures always raise TrackingStoreError. No tracking server is contacted.
    """

    def __init__(self, tracking_dir=None, python=None, root=ROOT):
        self.root = Path(root).resolve()
        directory = tracking_dir if tracking_dir is not None else self.root / "experiment_tracking"
        if "://" in str(directory):
            raise ValueError("tracking_dir must be a local directory, not a URI/server")
        self.tracking_dir = Path(directory).expanduser().resolve()
        self.python = Path(python) if python is not None else self.root / ".venv-mlflow" / "bin" / "python"

    @property
    def tracking_uri(self):
        return "sqlite:///" + str(self.tracking_dir / "mlflow.db")

    def _request(self, operation, **kwargs):
        request = {"operation": operation, "tracking_dir": str(self.tracking_dir), **kwargs}
        env = {key: value for key, value in os.environ.items() if not key.startswith("MLFLOW_")}
        env.update(MLFLOW_ENABLE_TELEMETRY="false", DO_NOT_TRACK="1")
        try:
            completed = subprocess.run(
                [str(self.python), str(Path(__file__).resolve()), "--worker"],
                input=_json(request), text=True, capture_output=True, env=env,
                timeout=180, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TrackingStoreError(f"MLflow worker unavailable ({self.python}): {exc}") from exc
        if completed.returncode:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise TrackingStoreError(f"MLflow worker failed ({completed.returncode}): {detail}")
        try:
            response = json.loads(completed.stdout)
            if not isinstance(response, dict) or "result" not in response:
                raise ValueError("missing result")
            return response["result"]
        except (ValueError, TypeError) as exc:
            raise TrackingStoreError(f"MLflow worker returned invalid JSON: {completed.stdout[:500]}") from exc

    def upsert(self, records):
        if not isinstance(records, (list, tuple)):
            raise ValueError("upsert expects a list of record dictionaries")
        return self._request("upsert", records=[_validate_record(record) for record in records])

    def records(self, kind=None):
        if kind is not None and kind not in KINDS:
            raise ValueError(f"unknown record kind: {kind}")
        return self._request("records", kind=kind)

    def get(self, kind, id):
        _validate_record({"kind": kind, "id": id})
        return self._request("get", kind=kind, id=id)


class _Backend:
    """MLflow API adapter, also injectable with a fake client for unit tests."""

    def __init__(self, client, tracking_dir):
        self.client = client
        self.tracking_dir = Path(tracking_dir).resolve()
        self.artifacts = self.tracking_dir / "artifacts"
        self.experiments = {}

    def _experiment(self, kind, create=False):
        if kind in self.experiments:
            return self.experiments[kind]
        name = EXPERIMENT_NAMES[kind]
        experiment = self.client.get_experiment_by_name(name)
        if experiment is None:
            if not create:
                return None
            artifact_dir = self.artifacts / kind
            artifact_dir.mkdir(parents=True, exist_ok=True)
            experiment_id = self.client.create_experiment(name, artifact_location=artifact_dir.as_uri())
        else:
            if experiment.lifecycle_stage != "active":
                raise TrackingStoreError(f"MLflow experiment {name} is deleted")
            self._local_artifact_path(experiment.artifact_location)
            experiment_id = experiment.experiment_id
        self.experiments[kind] = str(experiment_id)
        return str(experiment_id)

    def _local_artifact_path(self, uri):
        parsed = urlparse(uri)
        if parsed.scheme not in ("", "file") or parsed.netloc not in ("", "localhost"):
            raise TrackingStoreError(f"nonlocal MLflow artifact URI refused: {uri}")
        path = Path(unquote(parsed.path)).resolve()
        if not path.is_relative_to(self.artifacts):
            raise TrackingStoreError(f"artifact location outside tracking directory refused: {uri}")
        return path

    def _runs(self, kind, key=None):
        experiment = self._experiment(kind)
        if experiment is None:
            return []
        result = []
        token = None
        while True:
            page = self.client.search_runs(
                [experiment], filter_string=f"tags.`record_key` = '{key}'" if key else "",
                max_results=1000, page_token=token,
            )
            result.extend(page)
            token = getattr(page, "token", None)
            if not token:
                return result

    def _read(self, run):
        pointer = run.data.tags.get("record_pointer")
        if not pointer:
            # An interrupted first write has no committed record yet.
            return None
        try:
            manifest = json.loads(pointer)
            relative, expected_digest = manifest["path"], manifest["digest"]
        except (ValueError, KeyError, TypeError) as exc:
            raise TrackingStoreError("invalid committed record pointer") from exc
        base = self._local_artifact_path(run.info.artifact_uri)
        path = (base / relative).resolve()
        if not path.is_relative_to(base):
            raise TrackingStoreError("unsafe record artifact pointer")
        try:
            record = _validate_record(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            raise TrackingStoreError(f"cannot read committed MLflow record {run.info.run_id}: {exc}") from exc
        if _digest(record) != expected_digest:
            raise TrackingStoreError(f"MLflow record digest mismatch: {run.info.run_id}")
        return {**record, "mlflow_run_id": run.info.run_id}

    def get(self, kind, id):
        key = _digest([kind, id])
        runs = self._runs(kind, key)
        if len(runs) > 1:
            raise TrackingStoreError(f"duplicate MLflow entity runs for {kind}:{id}")
        return self._read(runs[0]) if runs else None

    def records(self, kind=None):
        result = []
        keys = set()
        for selected in (kind,) if kind else KINDS:
            for run in self._runs(selected):
                if not run.data.tags.get("record_key"):
                    continue
                record = self._read(run)
                if record is None:
                    continue
                key = (record["kind"], record["id"])
                if key in keys:
                    raise TrackingStoreError(f"duplicate MLflow entity runs for {key}")
                keys.add(key)
                result.append(record)
        return sorted(result, key=lambda record: (record["kind"], record["id"]))

    def _index(self, run, record):
        run_id = run.info.run_id
        tags = {"entity_kind": record["kind"], "entity_id": record["id"]}
        for key in ("training_id", "model_id", "parent_model_id", "base_id", "status",
                    "checkpoint_status", "scope", "verified_full_test", "created_at", "completed_at"):
            if record.get(key) is not None:
                tags[key] = str(record[key])[:5000]
        for key, value in record.get("tags", {}).items():
            if isinstance(value, (str, int, float, bool)):
                tags[f"metadata.{key}"] = str(value)[:5000]
        params = {}
        for field in ("config", "params"):
            if isinstance(record.get(field), dict):
                params.update({key: value for key, value in record[field].items()
                               if isinstance(value, (str, int, float, bool)) and value is not None})
        for key, value in params.items():
            text = str(value)[:500]
            # MLflow params are immutable. Preserve first-observed values and
            # expose mutable current values as tags rather than swallowing errors.
            if key not in run.data.params:
                self.client.log_param(run_id, key, text)
            tags[f"current_param.{key}"] = text
        for key, value in record.get("metrics", {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                self.client.log_metric(run_id, key, float(value))
        for key in ("loss", "train_loss", "final_loss", "accuracy", "exact_match"):
            value = record.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                self.client.log_metric(run_id, key, float(value))
        for key, value in tags.items():
            self.client.set_tag(run_id, key, value)

    def _set_run_status(self, run, record):
        status = _run_status(record)
        if status == "RUNNING":
            self.client.update_run(run.info.run_id, status="RUNNING")
        else:
            end_time = _timestamp_ms(record.get("completed_at"))
            if end_time is None and getattr(run.info, "status", None) == status:
                end_time = getattr(run.info, "end_time", None)
            self.client.set_terminated(run.info.run_id, status=status, end_time=end_time)
        self.client.set_tag(run.info.run_id, "run_status_source", str(record.get("status", "unknown")))
        start_source = "record.created_at" if record.get("created_at") is not None else "import_time"
        end_source = ("not_completed" if status == "RUNNING" else
                      "record.completed_at" if record.get("completed_at") is not None else "import_time")
        self.client.set_tag(run.info.run_id, "start_time_source", start_source)
        self.client.set_tag(run.info.run_id, "end_time_source", end_source)

    def upsert(self, records):
        result = []
        for raw in records:
            incoming = _validate_record(raw)
            kind, id = incoming["kind"], incoming["id"]
            key = _digest([kind, id])
            experiment = self._experiment(kind, create=True)
            runs = self._runs(kind, key)
            if len(runs) > 1:
                raise TrackingStoreError(f"duplicate MLflow entity runs for {kind}:{id}")
            run = runs[0] if runs else self.client.create_run(
                experiment, start_time=_timestamp_ms(incoming.get("created_at")),
                tags={"record_key": key, "entity_kind": kind, "entity_id": id,
                      "mlflow.runName": f"{kind}:{id}"[:250]},
            )
            previous = self._read(run)
            if previous is not None:
                previous = _validate_record(previous)
            record = _merge_record(previous, incoming)
            digest = _digest(record)
            if previous is None or digest != _digest(previous):
                self._local_artifact_path(run.info.artifact_uri)
                relative = f"versions/{digest}/record.json"
                # Immutable content-addressed snapshots plus a UI-friendly latest
                # artifact; the pointer switches only after successful logging.
                self.client.log_dict(run.info.run_id, record, relative)
                self.client.log_dict(run.info.run_id, record, "record.json")
                self._index(run, record)
                self.client.set_tag(run.info.run_id, "record_digest", digest)
                self.client.set_tag(run.info.run_id, "record_path", relative)
                # One atomic MLflow tag update commits BOTH pointer and digest.
                self.client.set_tag(run.info.run_id, "record_pointer", _json({"path": relative, "digest": digest}))
            # Reconcile even unchanged imported records, including older runs
            # whose UI status previously defaulted to FINISHED.
            self._set_run_status(run, record)
            result.append({**record, "mlflow_run_id": run.info.run_id})
        return result


@contextlib.contextmanager
def _locked(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".store.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _execute(request):
    directory = request["tracking_dir"]
    if "://" in str(directory):
        raise ValueError("tracking_dir must be local")
    directory = Path(directory).resolve()
    operation = request["operation"]
    if operation not in ("upsert", "records", "get"):
        raise ValueError(f"unsupported operation: {operation}")
    if operation != "upsert" and request.get("kind") is not None and request["kind"] not in KINDS:
        raise ValueError("invalid record kind")
    # Import only in the isolated interpreter, never in the training process.
    import mlflow
    from mlflow import MlflowClient
    if mlflow.__version__ != MLFLOW_VERSION:
        raise TrackingStoreError(f"MLflow {MLFLOW_VERSION} required, found {mlflow.__version__}")
    with _locked(directory):
        backend = _Backend(MlflowClient(tracking_uri="sqlite:///" + str(directory / "mlflow.db")), directory)
        if operation == "upsert":
            return backend.upsert(request["records"])
        if operation == "get":
            return backend.get(request["kind"], request["id"])
        return backend.records(request.get("kind"))


def _main():
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Use TrackingStore from Python, or --worker with a JSON request on stdin")
    try:
        request = json.load(sys.stdin)
        # Library startup messages must not corrupt the single JSON response.
        with contextlib.redirect_stdout(sys.stderr):
            result = _execute(request)
        sys.stdout.write(_json({"result": result}) + "\n")
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
