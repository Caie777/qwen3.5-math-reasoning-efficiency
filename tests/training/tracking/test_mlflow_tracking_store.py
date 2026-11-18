"""Fake API tests plus opt-in isolated MLflow SQLite integration tests.

Run real tests with MLFLOW_REAL_TESTS=1 using ANY Python; the bridge itself
uses .venv-mlflow/bin/python. All fixtures stay under the integration sandbox.
"""
import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import efficient_llm.training.runner as experiment  # noqa: E402

import efficient_llm.training.tracking.mlflow_store as store  # noqa: E402

SANDBOX = store.ROOT / "outputs" / "peft_experiments" / "_mlflow_integration_v1"

class Page(list):
    token = None

class FakeClient:
    def __init__(self):
        self.experiments = {}
        self.runs = {}
        self.artifact_calls = []
        self.fail_artifact = False

    def get_experiment_by_name(self, name):
        return self.experiments.get(name)

    def create_experiment(self, name, artifact_location):
        experiment_id = str(len(self.experiments) + 1)
        self.experiments[name] = SimpleNamespace(
            experiment_id=experiment_id, artifact_location=artifact_location, lifecycle_stage="active")
        return experiment_id

    def create_run(self, experiment_id, tags, start_time=None):
        run_id = f"run-{len(self.runs) + 1}"
        experiment = next(value for value in self.experiments.values() if value.experiment_id == experiment_id)
        artifact_uri = f"{experiment.artifact_location}/{run_id}/artifacts"
        run = SimpleNamespace(
            info=SimpleNamespace(run_id=run_id, experiment_id=experiment_id, artifact_uri=artifact_uri,
                                 start_time=start_time, end_time=None, status="RUNNING"),
            data=SimpleNamespace(tags=dict(tags), params={}, metrics={}))
        self.runs[run_id] = run
        return run

    def search_runs(self, experiment_ids, filter_string="", **kwargs):
        key = filter_string.split("'")[1] if filter_string else None
        return Page(run for run in self.runs.values() if run.info.experiment_id in experiment_ids
                    and (key is None or run.data.tags.get("record_key") == key))

    def log_dict(self, run_id, dictionary, artifact_file):
        if self.fail_artifact:
            raise RuntimeError("artifact disk unavailable")
        run = self.runs[run_id]
        path = Path(store.unquote(store.urlparse(run.info.artifact_uri).path)) / artifact_file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dictionary), encoding="utf-8")
        self.artifact_calls.append((run_id, artifact_file))

    def set_tag(self, run_id, key, value):
        self.runs[run_id].data.tags[key] = value

    def log_param(self, run_id, key, value):
        existing = self.runs[run_id].data.params.get(key)
        if existing is not None and existing != value:
            raise RuntimeError("immutable parameter")
        self.runs[run_id].data.params[key] = value

    def log_metric(self, run_id, key, value):
        self.runs[run_id].data.metrics[key] = value

    def update_run(self, run_id, status):
        self.runs[run_id].info.status = status

    def set_terminated(self, run_id, status, end_time=None):
        self.runs[run_id].info.status = status
        self.runs[run_id].info.end_time = end_time

class FakeStoreTests(unittest.TestCase):
    def setUp(self):
        SANDBOX.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="store-fake-", dir=SANDBOX)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.client = FakeClient()
        self.backend = store._Backend(self.client, self.directory)

    def test_idempotent_separate_entity_kinds_and_snapshots(self):
        records = [{"kind": kind, "id": "same-stable-id", "model_id": "stable-model"}
                   for kind in store.KINDS]
        saved = self.backend.upsert(records)
        self.assertEqual(len(self.client.runs), 3)
        self.assertEqual(len(self.client.experiments), 3)
        self.assertTrue(all(record["id"] != record["mlflow_run_id"] for record in saved))
        calls = len(self.client.artifact_calls)
        self.assertEqual(saved, self.backend.upsert(saved))
        self.assertEqual(calls, len(self.client.artifact_calls))
        self.assertEqual(len(self.backend.records()), 3)
        self.assertEqual(len(self.backend.records("model")), 1)
        self.assertIsNone(self.backend.get("model", "missing"))

    def test_metrics_params_and_metadata_only_artifacts(self):
        record = {"kind": "training", "id": "stage", "config": {"rank": 8},
                  "metrics": {"loss": 1.25, "accuracy": 0.8}, "model_id": "m",
                  "checkpoint_path": "/do/not/read/adapter.safetensors",
                  "snapshots": {"config.json": {"rank": 8}}, "rows_metadata": [{"id": 1}]}
        self.backend.upsert([record])
        run = next(iter(self.client.runs.values()))
        self.assertEqual(run.data.params["rank"], "8")
        self.assertEqual(run.data.metrics["loss"], 1.25)
        self.assertEqual(run.data.tags["model_id"], "m")
        self.assertEqual(self.backend.get("training", "stage")["snapshots"], record["snapshots"])
        self.assertTrue(all(path.endswith("record.json") for _, path in self.client.artifact_calls))
        self.backend.upsert([{**record, "config": {"rank": 16}}])
        self.assertEqual(run.data.params["rank"], "8")
        self.assertEqual(run.data.tags["current_param.rank"], "16")
        self.assertEqual(len(list(self.directory.glob("artifacts/*/*/artifacts/versions/*/record.json"))), 2)

    def test_verified_cannot_be_downgraded(self):
        verified = {"kind": "evaluation", "id": "e", "status": "verified",
                    "verified_full_test": True, "metrics": {"correct": 488},
                    "rows_metadata": [{"hash": "original"}]}
        saved = self.backend.upsert([verified])[0]
        weaker = {**verified, "status": "incomplete", "verified_full_test": False,
                  "metrics": {"correct": 0}, "rows_metadata": []}
        self.assertEqual(self.backend.upsert([weaker])[0], saved)
        self.assertEqual(self.backend.get("evaluation", "e"), saved)

    def test_model_identity_merge_retains_known_values_and_allows_upgrades(self):
        old = {"kind": "model", "id": "m", "model_id": "m", "parent_model_id": "parent",
               "base_id": "base", "training_id": "train", "expected_files": {
                   "adapter.safetensors": {"sha256": "original", "bytes": 100}}}
        weak = {"kind": "model", "id": "m", "parent_model_id": None, "base_id": "",
                "training_id": None, "expected_files": {"adapter.safetensors": {"sha256": None}},
                "checkpoint_status": "missing"}
        merged = store._merge_record(old, weak)
        for key in ("parent_model_id", "base_id", "training_id", "expected_files"):
            self.assertEqual(merged[key], old[key])
        self.assertEqual(merged["checkpoint_status"], "missing")
        unknown = {"kind": "model", "id": "m", "parent_model_id": None, "expected_files": {}}
        self.assertEqual(store._merge_record(unknown, old), old)
        for key, value, conflict_path in (
                ("model_id", "other", "model_id"), ("parent_model_id", "other", "parent_model_id"),
                ("base_id", "other", "base_id"), ("training_id", "other", "training_id"),
                ("expected_files", {"adapter.safetensors": {"sha256": "changed"}}, "sha256"),
                ("expected_files", {"adapter.safetensors": {"bytes": 101}}, "bytes")):
            with self.subTest(key=conflict_path), self.assertRaisesRegex(store.TrackingStoreError, conflict_path):
                store._merge_record(old, {**weak, key: value})

    def test_model_upsert_conflicts_do_not_commit_or_erase_lineage(self):
        record = {"kind": "model", "id": "child", "parent_model_id": "parent",
                  "base_id": "base", "training_id": "train", "expected_files": {
                      "adapter.safetensors": {"sha256": "original", "bytes": 100}}}
        saved = self.backend.upsert([record])[0]
        self.assertEqual(self.backend.upsert([{**record, "parent_model_id": None,
                                             "expected_files": {}}])[0], saved)
        calls = len(self.client.artifact_calls)
        for change in ({"parent_model_id": "different"}, {"base_id": "different"},
                       {"training_id": "different"}, {"expected_files": {
                           "adapter.safetensors": {"sha256": "changed"}}}):
            with self.subTest(change=change), self.assertRaisesRegex(store.TrackingStoreError, "immutable record conflict"):
                self.backend.upsert([{**record, **change}])
            self.assertEqual(self.backend.get("model", "child"), saved)
            self.assertEqual(len(self.client.artifact_calls), calls)

    def test_verified_evaluation_same_id_conflicting_evidence_rejected(self):
        record = {"kind": "evaluation", "id": "e", "status": "verified", "verified_full_test": True,
                  "model_id": "m", "protocol_sha256": "protocol", "manifest_sha256": "manifest",
                  "raw_file": {"sha256": "raw", "bytes": 100}, "rows_metadata": [{"id": 1}],
                  "correct": 488, "metrics": {"correct": 488, "total": 1319}}
        saved = self.backend.upsert([record])[0]
        missing = {**record, "model_id": None, "protocol_sha256": None, "raw_file": None,
                   "metrics": {}, "rows_metadata": []}
        self.assertEqual(self.backend.upsert([missing])[0], saved)
        calls = len(self.client.artifact_calls)
        for change in ({"model_id": "other"}, {"protocol_sha256": "other"},
                       {"raw_file": {"sha256": "other"}}, {"correct": 489},
                       {"metrics": {"correct": 489}}, {"rows_metadata": [{"id": 2}]}):
            with self.subTest(change=change), self.assertRaisesRegex(store.TrackingStoreError, "immutable record conflict"):
                self.backend.upsert([{**record, **change}])
            self.assertEqual(self.backend.get("evaluation", "e"), saved)
            self.assertEqual(len(self.client.artifact_calls), calls)
        self.assertEqual(self.backend.upsert([{**record, "id": "e-new-output"}])[0]["id"], "e-new-output")

    def test_inconsistent_verified_schema_rejected_before_merge_or_upsert(self):
        verified = {"kind": "evaluation", "id": "e", "status": "verified", "verified_full_test": True}
        saved = self.backend.upsert([verified])[0]
        for patch in ({"verified_full_test": False}, {"verified_full_test": None},
                      {"status": "invalid"}, {"status": "incomplete"}):
            malformed = {**verified, **patch}
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, "requires status"):
                store._merge_record(verified, malformed)
            with self.assertRaisesRegex(ValueError, "requires status"):
                self.backend.upsert([malformed])
            self.assertEqual(self.backend.get("evaluation", "e"), saved)

    def test_managed_relocation_and_pruning_survive_source_sync(self):
        original = {"kind": "model", "id": "m", "checkpoint_path": "/old",
                    "checkpoint_path_relative": "old", "checkpoint_status": "present", "status": "missing"}
        self.backend.upsert([original])
        relocated = {**original, "checkpoint_path": "/new", "checkpoint_path_relative": "new",
                     "status": "available", "managed_location": True,
                     "checkpoint_events": [{"action": "relocate"}], "management": {"protected": True}}
        self.backend.upsert([relocated])
        saved = self.backend.upsert([{**original, "checkpoint_events": [{"action": "scan"}]}])[0]
        self.assertEqual(saved["checkpoint_path"], "/new")
        self.assertEqual(saved["checkpoint_path_relative"], "new")
        self.assertEqual(saved["status"], "available")
        self.assertTrue(saved["management"]["protected"])
        self.assertEqual(len(saved["checkpoint_events"]), 2)
        self.backend.upsert([{**saved, "managed_pruned": True, "checkpoint_status": "pruned"}])
        saved = self.backend.upsert([original])[0]
        self.assertEqual(saved["checkpoint_status"], "pruned")
        self.assertTrue(saved["managed_pruned"])
        restored = {**saved, "managed_location": True, "managed_pruned": False,
                    "checkpoint_path": "/restored", "checkpoint_status": "available"}
        self.backend.upsert([restored])
        saved = self.backend.upsert([original])[0]
        self.assertFalse(saved["managed_pruned"])
        self.assertEqual(saved["checkpoint_path"], "/restored")
        self.assertEqual(saved["checkpoint_status"], "available")

    def test_artifact_failure_is_not_swallowed_and_previous_pointer_survives(self):
        first = {"kind": "model", "id": "m", "checkpoint_status": "present"}
        saved = self.backend.upsert([first])[0]
        self.client.fail_artifact = True
        with self.assertRaisesRegex(RuntimeError, "disk unavailable"):
            self.backend.upsert([{**first, "checkpoint_status": "missing"}])
        self.assertEqual(self.backend.get("model", "m"), saved)

    def test_pointer_commit_failure_preserves_old_record(self):
        first = {"kind": "model", "id": "m", "checkpoint_status": "present"}
        saved = self.backend.upsert([first])[0]
        setter = self.client.set_tag
        def fail_pointer(run_id, key, value):
            if key == "record_pointer":
                raise RuntimeError("cannot commit")
            setter(run_id, key, value)
        with mock.patch.object(self.client, "set_tag", side_effect=fail_pointer):
            with self.assertRaisesRegex(RuntimeError, "cannot commit"):
                self.backend.upsert([{**first, "checkpoint_status": "missing"}])
        self.assertEqual(self.backend.get("model", "m"), saved)

    def test_corruption_and_duplicate_runs_raise(self):
        self.backend.upsert([{"kind": "model", "id": "m"}])
        run = next(iter(self.client.runs.values()))
        pointer = json.loads(run.data.tags["record_pointer"])
        path = self.backend._local_artifact_path(run.info.artifact_uri) / pointer["path"]
        path.write_text('{"kind":"model","id":"changed"}', encoding="utf-8")
        with self.assertRaisesRegex(store.TrackingStoreError, "digest mismatch"):
            self.backend.get("model", "m")
        self.client.create_run(run.info.experiment_id, run.data.tags)
        with self.assertRaisesRegex(store.TrackingStoreError, "duplicate"):
            self.backend.get("model", "m")

    def test_run_status_mapping_recovery_and_source_times(self):
        expected = {"completed": "FINISHED", "verified": "FINISHED", "failed": "FAILED",
                    "invalid": "FAILED", "incomplete": "KILLED", "pending": "RUNNING", "running": "RUNNING"}
        for status, run_status in expected.items():
            record = {"kind": "training", "id": status, "status": status,
                      "created_at": "2026-10-01T01:00:00Z", "completed_at": 1790816460.0}
            saved = self.backend.upsert([record])[0]
            run = self.client.runs[saved["mlflow_run_id"]]
            self.assertEqual(run.info.status, run_status)
            self.assertEqual(run.info.start_time, 1790816400000)
            if run_status != "RUNNING":
                self.assertEqual(run.info.end_time, 1790816460000)
        saved = self.backend.upsert([{"kind": "training", "id": "incomplete", "status": "running"}])[0]
        self.assertEqual(self.client.runs[saved["mlflow_run_id"]].info.status, "RUNNING")
        saved = self.backend.upsert([{"kind": "training", "id": "incomplete", "status": "completed"}])[0]
        self.assertEqual(self.client.runs[saved["mlflow_run_id"]].info.status, "FINISHED")
        self.assertEqual(store._timestamp_ms(1790816400000), 1790816400000)
        self.assertEqual(store._timestamp_ms("2026-10-01T01:00:00+00:00"), 1790816400000)
        with self.assertRaises(ValueError):
            store._timestamp_ms("not-a-time")

    def test_local_artifact_boundary(self):
        for uri in ("https://example.com/artifacts", "s3://bucket/key", "file:///tmp/outside"):
            with self.subTest(uri=uri), self.assertRaises(store.TrackingStoreError):
                self.backend._local_artifact_path(uri)
        with self.assertRaises(ValueError):
            store.TrackingStore("https://server")

    def test_frontend_lazy_import_and_worker_contract(self):
        frontend = store.TrackingStore(tracking_dir=self.directory, python="isolated-python")
        record = {"kind": "model", "id": "stable"}
        with mock.patch.dict(os.environ, {"MLFLOW_TRACKING_URI": "https://never-contact"}):
            with mock.patch.object(store.subprocess, "run", return_value=SimpleNamespace(
                    returncode=0, stdout=json.dumps({"result": [record]}), stderr="")) as run:
                self.assertEqual(frontend.upsert([record]), [record])
        kwargs = run.call_args.kwargs
        self.assertNotIn("MLFLOW_TRACKING_URI", kwargs["env"])
        self.assertEqual(run.call_args.args[0][0], "isolated-python")
        self.assertEqual(json.loads(kwargs["input"])["operation"], "upsert")
        self.assertEqual(frontend.tracking_uri, "sqlite:///" + str(self.directory / "mlflow.db"))
        self.assertNotIn("mlflow", sys.modules)

    def test_frontend_errors_are_explicit(self):
        frontend = store.TrackingStore(tracking_dir=self.directory)
        for response in (SimpleNamespace(returncode=1, stdout="", stderr="backend unavailable"),
                         SimpleNamespace(returncode=0, stdout="not json", stderr="")):
            with mock.patch.object(store.subprocess, "run", return_value=response):
                with self.assertRaises(store.TrackingStoreError):
                    frontend.records()
        with mock.patch.object(store.subprocess, "run", side_effect=FileNotFoundError("missing python")):
            with self.assertRaisesRegex(store.TrackingStoreError, "unavailable"):
                frontend.records()
        for record in ({"kind": "bad", "id": "a"}, {"kind": "model", "id": ""},
                       {"kind": "model", "id": "x", "metrics": {"loss": float("nan")}}):
            with self.assertRaises(ValueError):
                frontend.upsert([record])

@unittest.skipUnless(os.environ.get("MLFLOW_REAL_TESTS") == "1", "set MLFLOW_REAL_TESTS=1 for isolated SQLite tests")
class RealSQLiteTests(unittest.TestCase):
    def setUp(self):
        SANDBOX.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="store-sqlite-", dir=SANDBOX)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.frontend = store.TrackingStore(tracking_dir=self.directory)

    def test_real_roundtrip_idempotency_history_and_verified_protection(self):
        records = [
            {"kind": "training", "id": "t", "config": {"rank": 8}, "metrics": {"loss": 1.2}},
            {"kind": "model", "id": "m", "training_id": "t", "parent_model_id": "base",
             "checkpoint_path": "/no/weight/copy", "checkpoint_status": "present"},
            {"kind": "evaluation", "id": "e", "model_id": "m", "status": "verified",
             "verified_full_test": True, "metrics": {"correct": 488}, "rows_metadata": [{"id": 1}]},
        ]
        saved = self.frontend.upsert(records)
        self.assertEqual(saved, self.frontend.upsert(saved))
        self.assertEqual(len(self.frontend.records()), 3)
        self.assertTrue((self.directory / "mlflow.db").is_file())
        self.assertIsNone(self.frontend.get("model", "not-found"))
        updated = {**saved[1], "checkpoint_path": "/relocated", "managed_location": True}
        self.frontend.upsert([updated])
        self.frontend.upsert([records[1], {**records[2], "status": "incomplete", "verified_full_test": False}])
        self.assertEqual(self.frontend.get("model", "m")["checkpoint_path"], "/relocated")
        self.assertEqual(self.frontend.get("evaluation", "e")["status"], "verified")
        versions = list((self.directory / "artifacts").glob("**/versions/*/record.json"))
        self.assertEqual(len(versions), 4)
        self.assertTrue(all(path.suffix == ".json" for path in (self.directory / "artifacts").rglob("*") if path.is_file()))

    def test_real_immutable_lineage_verified_evidence_and_managed_status(self):
        model = {"kind": "model", "id": "child", "parent_model_id": "parent", "base_id": "base",
                 "training_id": "train", "checkpoint_path": "/new", "checkpoint_path_relative": "new",
                 "managed_location": True, "status": "available", "checkpoint_status": "available",
                 "expected_files": {"adapter.safetensors": {"sha256": "original", "bytes": 100}}}
        evaluation = {"kind": "evaluation", "id": "eval", "status": "verified", "verified_full_test": True,
                      "model_id": "child", "protocol_sha256": "protocol", "raw_file": {"sha256": "raw"},
                      "metrics": {"correct": 488, "total": 1319}, "rows_metadata": [{"id": 1}]}
        saved = self.frontend.upsert([model, evaluation])
        weak_model = {**model, "parent_model_id": None, "expected_files": {}, "managed_location": False,
                      "checkpoint_path": "/old", "checkpoint_path_relative": "old",
                      "status": "missing", "checkpoint_status": "missing"}
        self.assertEqual(self.frontend.upsert([weak_model])[0], saved[0])
        snapshots = len(list((self.directory / "artifacts").glob("**/versions/*/record.json")))
        for record in ({**model, "parent_model_id": "different"},
                       {**model, "expected_files": {"adapter.safetensors": {"sha256": "changed"}}},
                       {**evaluation, "model_id": "other"}, {**evaluation, "protocol_sha256": "other"},
                       {**evaluation, "raw_file": {"sha256": "other"}},
                       {**evaluation, "metrics": {"correct": 489}}):
            with self.subTest(record=record), self.assertRaisesRegex(store.TrackingStoreError, "immutable record conflict"):
                self.frontend.upsert([record])
        self.assertEqual(self.frontend.get("model", "child"), saved[0])
        self.assertEqual(self.frontend.get("evaluation", "eval"), saved[1])
        self.assertEqual(len(list((self.directory / "artifacts").glob("**/versions/*/record.json"))), snapshots)
        self.frontend.upsert([{"kind": "model", "id": "unknown", "parent_model_id": None}])
        upgraded = self.frontend.upsert([{"kind": "model", "id": "unknown", "parent_model_id": "parent"}])[0]
        self.assertEqual(upgraded["parent_model_id"], "parent")

    def test_real_concurrent_ensure_creates_only_one_run(self):
        record = {"kind": "model", "id": "concurrent-entity", "checkpoint_status": "present"}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            results = list(executor.map(lambda _: self.frontend.upsert([record])[0], range(3)))
        self.assertEqual(len({record["mlflow_run_id"] for record in results}), 1)
        self.assertEqual(len(self.frontend.records("model")), 1)

    def test_real_run_status_mapping_source_times_and_recovery(self):
        statuses = {"completed": "FINISHED", "verified": "FINISHED", "failed": "FAILED",
                    "invalid": "FAILED", "incomplete": "KILLED", "pending": "RUNNING", "running": "RUNNING"}
        records = [{"kind": "training", "id": status, "status": status,
                    "created_at": "2026-10-01T01:00:00Z", "completed_at": "2026-10-01T01:01:00Z"}
                   for status in statuses]
        saved = self.frontend.upsert(records)
        def infos():
            code = ("import json,sys; from mlflow import MlflowClient; "
                    "c=MlflowClient(tracking_uri=sys.argv[1]); "
                    "print(json.dumps([{k:getattr(c.get_run(r).info,k) for k in "
                    "('status','start_time','end_time')} for r in sys.argv[2:]]))")
            result = subprocess.run([str(self.frontend.python), "-c", code, self.frontend.tracking_uri,
                                     *[record["mlflow_run_id"] for record in saved]],
                                    text=True, capture_output=True, check=True, timeout=60)
            return json.loads(result.stdout)
        for record, info in zip(records, infos()):
            self.assertEqual(info["status"], statuses[record["status"]])
            self.assertEqual(info["start_time"], 1790816400000)
            if info["status"] != "RUNNING":
                self.assertEqual(info["end_time"], 1790816460000)
        self.frontend.upsert([{"kind": "training", "id": "incomplete", "status": "running"}])
        self.assertEqual(infos()[4]["status"], "RUNNING")
        self.frontend.upsert([{"kind": "training", "id": "incomplete", "status": "completed"}])
        self.assertEqual(infos()[4]["status"], "FINISHED")

    def test_real_missing_artifact_is_error_not_missing_record(self):
        self.frontend.upsert([{"kind": "model", "id": "m"}])
        shutil.rmtree(self.directory / "artifacts")
        with self.assertRaisesRegex(store.TrackingStoreError, "cannot read committed"):
            self.frontend.get("model", "m")

if __name__ == "__main__":
    unittest.main()
