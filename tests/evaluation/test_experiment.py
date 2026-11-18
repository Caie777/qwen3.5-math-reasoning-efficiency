"""Run-record schema: required fields, config hash, no merged score, no fabrication."""
import json
import tempfile
from pathlib import Path
import unittest

from tests.evaluation.support import ROOT

from efficient_llm.core.experiment import (
    REQUIRED_RECORD_FIELDS, RUN_SCHEMA_VERSION, DataIdentity, ModelIdentity, BackendIdentity,
    assert_same_protocol, build_run_record, environment_snapshot, summarize_for_console,
    validate_run_record, write_run_record,
)

TASKS = ("gsm8k", "math", "svamp", "arc_challenge")


def identities(sample_ids=("1", "2")):
    return {task: DataIdentity(dataset=f"pinned/{task}", revision="ref", split="test",
                               sample_ids=sample_ids, source_kind="study_fixture") for task in TASKS}


def results(accuracy=0.5):
    return {task: {"accuracy": accuracy, "correct": 1, "graded": 2, "total": 2,
                   "completion": {"rate": 1.0}, "truncation": {"rate": 0.0},
                   "checking": {"label": "numeric_decimal"}} for task in TASKS}


def record(**overrides):
    values = dict(
        model=ModelIdentity(model_id="qwen35-0.8b", route="0.8b", backend="transformers"),
        backend=BackendIdentity(name="transformers", version="5.3.0"),
        data=identities(), generation={"max_new_tokens": 512, "thinking_mode": "disabled"},
        results=results(), protocol={"protocol_version": "benchmark-protocol-v1"},
        environment={"python": "3.12.3"}, result_file="outputs/x.json",
        experiment_time="2026-11-18T00:00:00+00:00",
    )
    values.update(overrides)
    return build_run_record(**values)


class SchemaTests(unittest.TestCase):
    def test_every_required_field_is_present(self):
        body = record()
        for field in REQUIRED_RECORD_FIELDS:
            with self.subTest(field=field):
                self.assertIn(field, body)
        self.assertEqual(body["schema_version"], RUN_SCHEMA_VERSION)

    def test_record_is_json_safe_and_validates(self):
        body = record()
        json.dumps(body, allow_nan=False)
        summary = validate_run_record(body)
        self.assertEqual(sorted(summary["datasets"]), sorted(TASKS))
        self.assertEqual(summary["accuracies"]["gsm8k"], 0.5)

    def test_no_aggregate_accuracy_is_ever_produced(self):
        body = record()
        self.assertIsNone(body["aggregate_accuracy"])
        validate_run_record(body)
        body["aggregate_accuracy"] = 0.7
        with self.assertRaisesRegex(ValueError, "aggregate"):
            validate_run_record(body)

    def test_unmeasured_metrics_carry_reasons(self):
        body = record()
        for key in ("ttft_seconds", "tpot_seconds", "peak_rss_bytes"):
            with self.subTest(key=key):
                self.assertIn(key, body["unmeasured_reasons"])

    def test_config_hash_and_run_id_are_content_addressed(self):
        first, second = record(), record()
        self.assertEqual(first["config_sha256"], second["config_sha256"])
        self.assertEqual(first["run_id"], second["run_id"])
        changed = record(generation={"max_new_tokens": 256, "thinking_mode": "disabled"})
        self.assertNotEqual(first["config_sha256"], changed["config_sha256"])
        self.assertNotEqual(first["run_id"], changed["run_id"])

    def test_dataset_sample_ids_change_the_config_hash(self):
        first = record(data=identities(("1", "2")))
        second = record(data=identities(("1", "3")))
        self.assertNotEqual(first["config_sha256"], second["config_sha256"])

    def test_missing_token_budget_is_refused(self):
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            record(generation={"thinking_mode": "disabled"})

    def test_accuracy_must_be_a_fraction(self):
        broken = results()
        broken["gsm8k"]["accuracy"] = 50.0
        with self.assertRaisesRegex(ValueError, "fraction"):
            validate_run_record(record(results=broken))


class IdentityTests(unittest.TestCase):
    def test_all_three_routes_are_supported(self):
        for route, config_dump in (("qwen35-0.8b", {"model_id": "qwen35-0.8b", "backend": "transformers"}),
                                   ("qwen35-4b", {"model_id": "qwen35-4b", "backend": "llama_cpp"}),
                                   ("qwen35-9b", {"model_id": "qwen35-9b", "backend": "llama_cpp"})):
            from types import SimpleNamespace

            identity = ModelIdentity.from_model_config(SimpleNamespace(**config_dump))
            with self.subTest(route=route):
                self.assertEqual(identity.model_id, route)
                self.assertFalse(identity.identity_verified)

    def test_data_identity_requires_unique_ids(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            DataIdentity(dataset="d", revision="r", split="test", sample_ids=("1", "1"))
        with self.assertRaisesRegex(ValueError, "split"):
            DataIdentity(dataset="d", revision="r", split="", sample_ids=("1",))

    def test_comparability_requires_matching_protocol_and_ids(self):
        one = record(experiment_time="2026-11-18T00:00:00+00:00")
        two = record(experiment_time="2026-11-18T00:00:01+00:00")
        assert_same_protocol([one, two])
        other = record(data=identities(("9",)), experiment_time="2026-11-18T00:00:02+00:00")
        with self.assertRaisesRegex(ValueError, "sample IDs"):
            assert_same_protocol([one, other])


class WritingTests(unittest.TestCase):
    def test_write_refuses_to_overwrite(self):
        body = record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_run_record(path, body)
            self.assertTrue(path.is_file())
            with self.assertRaises(FileExistsError):
                write_run_record(path, body)

    def test_console_summary_keeps_benchmarks_separate(self):
        view = summarize_for_console(record())
        self.assertIsNone(view["aggregate_accuracy"])
        self.assertEqual(sorted(view["per_benchmark"]), sorted(TASKS))

    def test_environment_snapshot_is_json_safe(self):
        snapshot = environment_snapshot()
        json.dumps(snapshot, allow_nan=False, default=str)
        self.assertIn("cwd", snapshot)
        self.assertIn("env_offline", snapshot)


if __name__ == "__main__":
    unittest.main()
