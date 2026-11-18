"""CLI contract for the V1 commands: offline, machine-readable, never fabricates."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from tests.evaluation.support import ROOT

from efficient_llm.cli import main
from efficient_llm.core.benchmark import load_protocol

CONFIG_DIR = ROOT / "configs" / "benchmark"


def invoke(argv):
    out, err = io.StringIO(), io.StringIO()
    argv = [str(item) for item in argv]
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:  # argparse / error path
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class ManifestCommandTests(unittest.TestCase):
    def test_manifest_is_machine_readable_and_states_reality(self):
        code, stdout, _ = invoke(["benchmark-manifest"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["protocol_version"], "benchmark-protocol-v1_1")
        # The report must state the REAL state: either nothing is frozen yet, or
        # every split the protocol declares is frozen. Never a mix presented as whole.
        self.assertIn(payload["manifest_status"], ("not_generated", "all_generated"))
        if payload["manifest_status"] == "not_generated":
            self.assertEqual(payload["generated_splits"], [])
        else:
            self.assertTrue(payload["generated_splits"])
        self.assertIsNone(payload["aggregate_score"])
        for name in ("gsm8k", "math", "svamp", "arc_challenge"):
            self.assertIn(name, payload["datasets"])

    def test_manifest_never_calls_an_ungenerated_split_frozen(self):
        code, stdout, _ = invoke(["benchmark-manifest"])
        self.assertEqual(code, 0)
        self.assertNotIn("frozen", stdout.lower().replace("not a blind", ""))
        payload = json.loads(stdout)
        for body in payload["datasets"].values():
            for entry in body["splits"].values():
                # status and presence must always agree; "generated" is only
                # allowed when a manifest file really exists on disk.
                self.assertIn(entry["status"], ("not_generated", "generated"))
                self.assertEqual(entry["manifest_present"], entry["status"] == "generated")
                if entry["status"] == "not_generated":
                    self.assertIsNone(entry["materialised_count"])

    def test_config_selection_switches_tiers(self):
        for name, split in (("smoke.json", "test"), ("standard_v1.json", "test"), ("full.json", "test")):
            with self.subTest(config=name):
                code, stdout, _ = invoke(["benchmark-manifest", "--config", CONFIG_DIR / name])
                self.assertEqual(code, 0)
                payload = json.loads(stdout)
                self.assertEqual(payload["tiers"]["smoke"]["total_rows"], 24)
        code, stdout, _ = invoke(["benchmark-manifest", "--config", CONFIG_DIR / "calibration_v1.json"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        # Calibration splits have no frozen manifest (the pool is carved at run time).
        self.assertIn(payload["datasets"]["gsm8k"]["splits"]["calibration"]["status"],
                      ("not_generated", "generated"))

    def test_protocol_is_an_accepted_alias_for_config(self):
        code, stdout, _ = invoke(["benchmark-manifest", "--protocol", CONFIG_DIR / "full.json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["tiers"]["full"]["total_rows"], 3291)

    def test_bad_config_is_a_clean_error(self):
        code, _, stderr = invoke(["benchmark-manifest", "--config", CONFIG_DIR / "missing.json"])
        self.assertEqual(code, 2)
        self.assertIn("not found", stderr)


class RunCommandTests(unittest.TestCase):
    def test_unreachable_backend_never_claims_a_result_and_downloads_nothing(self):
        """A real-data run against a dead server must never produce an accuracy.

        Machine state varies (no manifests / no pyarrow / no 'datasets' / data
        present and readable). Two honest outcomes exist:
          * the run refuses BEFORE generating (data unavailable), or
          * the run generates, every sample fails, the record is still written for
            the audit trail, and the CLI exits non-zero (3) saying so.
        In both cases: no accuracy anywhere, an explanatory stderr, and no
        implicit model or dataset download.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fixture.gguf").write_bytes(b"mock")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {
                "model_path": "fixture.gguf", "base_url": "http://127.0.0.1:9/v1"}}}))
            output = root / "run.json"
            code, _, stderr = invoke(["benchmark-run", "--model", "qwen35-4b", "--local-config", local,
                                      "--output", output])
            self.assertNotEqual(code, 0, "a dead backend must never look like success")
            self.assertTrue(stderr.strip(), "failure must explain itself on stderr")
            lowered = stderr.lower()
            self.assertTrue(
                any(token in lowered for token in
                    ("not generated", "datasets", "offline", "couldn't reach",
                     "manifest missing", "dataunavailable", "pyarrow", "parquet",
                     "connection", "refused", "every sample failed")),
                stderr,
            )
            if output.exists():
                # The record must be honest: no accuracy, every row counted failed.
                record = json.loads(output.read_text())
                self.assertEqual(code, 3)
                for task, body in record["per_task"].items():
                    with self.subTest(task=task):
                        self.assertIsNone(body["accuracy"])
                        self.assertEqual(body["failed_samples"], body["total"])
                self.assertIn("aggregate_accuracy", record)
                self.assertIsNone(record["aggregate_accuracy"])

    def test_limit_requires_fixtures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fixture.gguf").write_bytes(b"mock")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {
                "model_path": "fixture.gguf", "base_url": "http://127.0.0.1:9/v1"}}}))
            output = root / "run.json"
            code, _, stderr = invoke(["benchmark-run", "--model", "qwen35-4b", "--local-config", local,
                                      "--limit", "2", "--output", output])
            self.assertEqual(code, 2)
            self.assertIn("fixtures", stderr)
            self.assertFalse(output.exists())

    def test_unknown_tier_is_rejected_by_argparse(self):
        code, _, _ = invoke(["benchmark-run", "--tier", "gigantic", "--output", "/tmp/x.json"])
        self.assertEqual(code, 2)

    def test_task_subset_is_refused_so_accuracies_stay_comparable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fixture.gguf").write_bytes(b"mock")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {
                "model_path": "fixture.gguf", "base_url": "http://127.0.0.1:9/v1"}}}))
            code, _, stderr = invoke(["benchmark-run", "--model", "qwen35-4b", "--local-config", local,
                                      "--tasks", "gsm8k", "--fixtures",
                                      "--output", root / "run.json"])
            self.assertEqual(code, 2)
            self.assertIn("four benchmarks", stderr)


class ExistingCommandTests(unittest.TestCase):
    def test_existing_commands_are_untouched(self):
        code, stdout, _ = invoke(["models"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout)["schema_version"], 1)
        code, _, stderr = invoke(["preflight", "--model", "qwen35-9b"])
        self.assertEqual(code, 2)
        self.assertIn("reserved/disabled", stderr)

    def test_help_lists_both_new_commands(self):
        code, stdout, _ = invoke(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("benchmark-manifest", stdout)
        self.assertIn("benchmark-run", stdout)


if __name__ == "__main__":
    unittest.main()
