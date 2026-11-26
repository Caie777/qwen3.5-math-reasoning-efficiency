"""CLI contract for the V1 commands: offline, machine-readable, never fabricates."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from efficient_llm.backends import GenerationResult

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

    def test_math_smoke_uses_ordered_prefix_and_isolates_budget_on_resume(self):
        rows = [{"sample_id": f"id-{i}", "question": f"Question {i}", "answer": r"\boxed{5}"}
                for i in [9, 3, 8, 1, 7, 2, 6]]
        frozen = Mock()
        frozen.__len__ = lambda _: len(rows)
        frozen.first.side_effect = lambda n: Mock(normalized_rows=lambda: rows[:n])
        backend = Mock()
        backend.inspect_server.return_value = {"context_length": 4096}
        backend.metadata.return_value = {}
        backend.generate.return_value = GenerationResult(r"\boxed{5}", 40, 10, 0.25, "stop")
        with tempfile.TemporaryDirectory() as directory, \
                patch("efficient_llm.data.frozen.load_frozen", return_value=frozen) as load, \
                patch("efficient_llm.backends.create_backend", return_value=backend):
            root = Path(directory)
            (root / "fixture.gguf").write_bytes(b"mock")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {"model_path": "fixture.gguf"}}}))
            args = ["benchmark-run", "--local-config", local, "--tier", "smoke", "--tasks", "math"]
            expected_ids = [row["sample_id"] for row in rows[:6]]
            records = []
            for budget in (512, 1024, 2048):
                backend.generate.reset_mock()
                output = root / f"{budget}.json"
                resume = root / f"journal-{budget}"
                code, _, err = invoke([*args, "--max-new-tokens", budget, "--resume", resume, "--output", output])
                self.assertEqual(code, 0, err)
                self.assertEqual(backend.generate.call_count, 6)
                self.assertTrue(all(call.kwargs["max_new_tokens"] == budget for call in backend.generate.call_args_list))
                self.assertEqual(backend.configure_generation.call_args.args[0].thinking_mode, "disabled")
                record = json.loads(output.read_text())
                records.append(record)
                self.assertEqual(list(record["per_task"]), ["math"])
                self.assertEqual(record["protocol"]["diagnostic"], "math_smoke_subset")
                self.assertEqual(record["data"]["math"]["sample_ids"], expected_ids)
                self.assertEqual(record["per_task"]["math"]["correct"], 6)
                self.assertEqual(record["per_task"]["math"]["samples"][0]["generated_tokens"], 10)
            self.assertEqual(len({r["resume_identity_sha256"] for r in records}), 3)
            self.assertTrue(all(call.args == ("math", "dev") for call in load.call_args_list))
            backend.generate.reset_mock()
            code, _, err = invoke([*args, "--resume", root / "journal-512", "--output", root / "replay.json"])
            self.assertEqual(code, 0, err)
            self.assertIn("resume: 6 completed", err)
            code, _, err = invoke([*args, "--max-new-tokens", 2048, "--resume", root / "journal-512",
                                   "--output", root / "mismatch.json"])
            self.assertEqual(code, 2)
            self.assertIn("different run", err)
            backend.generate.assert_not_called()
            code, _, err = invoke([*args, "--tier", "standard", "--output", root / "standard.json"])
            self.assertEqual(code, 2)
            self.assertIn("four benchmarks", err)

    def test_math_pair_probe_gate_fixed_modes_and_resume_identity(self):
        rows = [{"sample_id": str(i), "question": f"Question {i}", "answer": r"\boxed{5}"}
                for i in range(25)]
        frozen = Mock()
        frozen.__len__ = lambda _: len(rows)
        frozen.first.side_effect = lambda n: Mock(normalized_rows=lambda: rows[:n])
        backend = Mock()
        backend.metadata.return_value = {}
        backend.inspect_server.return_value = {
            "context_length": 4096, "total_slots": 1, "server_version": "b12257-17701e48d",
            "reported_model_path_matches_config": True, "chat_template_sha256": "sha",
        }

        def generate(prompt, max_new_tokens):
            settings = backend.configure_generation.call_args.args[0]
            thinking = settings.thinking_mode == "enabled"
            return GenerationResult(
                "" if thinking else r"\boxed{5}", 42, 4, 0.25, "stop",
                {"usage": {"prompt_tokens": 42, "completion_tokens": 4},
                 "raw_content": None if thinking else r"\boxed{5}",
                 "reasoning_content": "reasoning" if thinking else None,
                 "server_timings": {"predicted_n": 4, "predicted_ms": 200}},
            )

        backend.generate.side_effect = generate
        with tempfile.TemporaryDirectory() as directory, \
                patch("efficient_llm.data.frozen.load_frozen", return_value=frozen), \
                patch("efficient_llm.backends.create_backend", return_value=backend) as create, \
                patch("efficient_llm.quantization.gguf.inspect_gguf",
                      return_value=Mock(ok=True, architecture="qwen35", file_type_id=15,
                                        chat_template_sha256="sha")):
            root = Path(directory)
            (root / "fixture.gguf").write_bytes(b"mock")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {
                "model_path": "fixture.gguf", "context_length": 4096}}}))
            base = ["benchmark-run", "--local-config", local, "--math-pair"]
            code, _, err = invoke([*base, "off", "--probe-only", "--output", root / "probe.json"])
            self.assertEqual(code, 0, err)
            self.assertEqual(create.call_args.kwargs["timeout_seconds"], 1800)
            self.assertEqual([c.kwargs["max_new_tokens"] for c in backend.generate.call_args_list], [64, 64])
            self.assertIsNone(json.loads((root / "probe.json").read_text())["thinking_probe"]["on"]["content"])
            for mode, count, budget in (("off", 24, 1024), ("on", 6, 1536)):
                backend.generate.reset_mock()
                output = root / f"{mode}.json"
                code, _, err = invoke([*base, mode, "--resume", root / mode, "--output", output])
                self.assertEqual(code, 0, err)
                self.assertEqual([c.kwargs["max_new_tokens"] for c in backend.generate.call_args_list],
                                 [64, 64] + [budget] * count)
                result = json.loads(output.read_text())
                self.assertEqual(result["data"]["math"]["sample_ids"], [str(i) for i in range(count)])
                self.assertTrue(result["data"]["math"]["manifest_sha256"])
                self.assertEqual(result["performance"]["server_decode_tokens_per_second"], 20)
                self.assertEqual(result["per_task"]["math"]["correct"], count if mode == "off" else 0)
            backend.generate.reset_mock()
            code, _, err = invoke([*base, "off", "--http-timeout-seconds", 2400,
                                   "--resume", root / "off", "--output", root / "replay.json"])
            self.assertEqual(code, 0, err)
            self.assertEqual(create.call_args.kwargs["timeout_seconds"], 2400)
            self.assertEqual([c.kwargs["max_new_tokens"] for c in backend.generate.call_args_list], [64, 64])
            create.reset_mock()
            code, _, err = invoke(["benchmark-run", "--local-config", local, "--http-timeout-seconds", 1800,
                                   "--output", root / "invalid-timeout.json"])
            self.assertEqual(code, 2)
            self.assertIn("requires --math-pair", err)
            create.assert_not_called()
            backend.generate.reset_mock()
            code, _, err = invoke([*base, "on", "--resume", root / "off", "--output", root / "mismatch.json"])
            self.assertEqual(code, 2)
            self.assertIn("different run", err)
            backend.generate.assert_not_called()
            backend.generate.side_effect = None
            backend.generate.return_value = generate("test", 64)
            code, _, err = invoke([*base, "on", "--output", root / "no-thinking.json"])
            self.assertEqual(code, 2)
            self.assertIn("Thinking probe", err)
            self.assertFalse((root / "no-thinking.json").exists())
            self.assertTrue(all(c.kwargs["max_new_tokens"] == 64 for c in backend.generate.call_args_list))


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
