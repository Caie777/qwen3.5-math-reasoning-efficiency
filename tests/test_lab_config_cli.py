"""Stdlib-only registry and real loopback mock-HTTP CLI contract tests; no weights."""
from contextlib import redirect_stdout, redirect_stderr
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import tempfile
import threading
import unittest
from unittest.mock import patch

from efficient_llm.cli import load_rows, main, server_command, write_result
from efficient_llm.config import DEFAULT_LLAMA_SERVER, ModelConfig, load_config, require_local_assets

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_registry_routes_and_reserved_model(self):
        self.assertEqual(load_config("qwen35-0.8b").backend, "transformers")
        self.assertEqual(load_config("qwen35-4b").backend, "llama_cpp")
        with self.assertRaisesRegex(ValueError, "reserved/disabled"):
            require_local_assets(load_config("qwen35-9b"))
        with self.assertRaisesRegex(ValueError, "not configured"):
            require_local_assets(load_config("qwen35-4b"))

    def test_local_paths_resolve_relative_to_config(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "asset.gguf"
            model.write_bytes(b"not a model; mock fixture only")
            local = root / "local.json"
            local.write_text(json.dumps({"models": {"qwen35-4b": {"model_path": "asset.gguf"}}}))
            c = load_config("qwen35-4b", local)
            self.assertEqual(c.model_path, str(model))
            require_local_assets(c)
            self.assertNotIn(str(root), json.dumps(c.as_public_dict()))
            command = server_command(c)
            self.assertEqual(shlex.split(shlex.join(command)), command)
            self.assertEqual(command[0], str(DEFAULT_LLAMA_SERVER))
            self.assertIn("--jinja", command)
            self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
            self.assertEqual(command[command.index("--parallel") + 1], "1")
            self.assertEqual(command[command.index("--threads-batch") + 1], str(c.threads))
            self.assertEqual(command[command.index("--reasoning-format") + 1], "deepseek")
            self.assertEqual(command[command.index("--cache-ram") + 1], "0")
            for flag in ("--no-cache-prompt", "--no-cache-idle-slots", "--no-context-shift", "--no-ui"):
                self.assertIn(flag, command)
            self.assertNotIn("--chat-template-kwargs", command)

            local.write_text(json.dumps({"models": {"qwen35-4b": {
                "model_path": "asset.gguf", "llama_server_path": "bin/llama server"}}}))
            c = load_config("qwen35-4b", local)
            self.assertEqual(server_command(c)[0], str(root / "bin/llama server"))
            self.assertNotIn(str(root), json.dumps(c.as_public_dict()))

    def test_env_substitution_and_unknown_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "local.json"
            p.write_text(json.dumps({"models": {"qwen35-4b": {"model_path": "${LAB_TEST_UNSET}/x.gguf"}}}))
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "unresolved"):
                load_config("qwen35-4b", p)
            p.write_text('{"models":{"qwen35-4b":{"typo":1}}}')
            with self.assertRaisesRegex(ValueError, "unknown model config"):
                load_config("qwen35-4b", p)
            p.write_text('{"models":{"qwen35-4b":{"threads":false}}}')
            with self.assertRaisesRegex(ValueError, "threads"):
                load_config("qwen35-4b", p)
            p.write_text('{"models":{"qwen35-typo":{}}}')
            with self.assertRaisesRegex(ValueError, "unknown local model"):
                load_config("qwen35-4b", p)

    def test_invalid_registry_shape_and_tls_launch_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "registry.json"
            for payload in ({"schema_version": True, "models": {}},
                            {"schema_version": 1, "models": {"x": 7}},
                            {"schema_version": 1, "models": {"x": {}}}):
                p.write_text(json.dumps(payload))
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    load_config("x", registry=p)
        c = ModelConfig(model_id="x", backend="llama_cpp", base_url="https://localhost:8080/v1")
        with self.assertRaisesRegex(ValueError, "plain HTTP"):
            server_command(c)

    def test_hash_is_original_bytes_and_url_default_port_matches_http(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "fixture.json"
            raw = b'[{\r\n"sample_id":0,"question":"x","answer":"#### 1"\r\n}]'
            p.write_bytes(raw)
            _, digest = load_rows(p, 1)
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())
        c = ModelConfig(model_id="x", backend="llama_cpp", base_url="http://localhost/v1")
        command = server_command(c)
        self.assertEqual(command[command.index("--port") + 1], "80")

    def test_config_validation(self):
        for kwargs in ({"backend": "bad"}, {"threads": 0}, {"context_length": -1},
                       {"seed": True}, {"enabled": "yes"},
                       {"base_url": "http://user:secret@localhost/v1"},
                       {"base_url": "http://localhost/v1?secret=yes"}, {"adapter_path": "x"}):
            values = {"model_id": "test", "backend": "llama_cpp", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ModelConfig(**values)

    def test_fixture_and_output_exclusivity(self):
        fixture = Path(__file__).resolve().parents[1] / "data/fixtures/gsm8k_smoke.json"
        rows, digest = load_rows(fixture, 2)
        self.assertEqual(len(digest), 64)
        self.assertEqual(len(rows), 2)
        with self.assertRaises(ValueError):
            load_rows(fixture, 3)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "out.json"
            write_result(p, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_result(p, {"a": 2})
            self.assertEqual(json.loads(p.read_text()), {"a": 1})


class MockHTTPCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "fixture.gguf").write_bytes(b"Mock asset, NOT a quantized model")
        self.calls = []
        self.get_calls = []
        self.health = {"status": "ok"}
        self.models = {"data": [{"id": "qwen35-4b", "meta": {
            "n_vocab": 248320, "n_ctx": 2048, "n_ctx_train": 262144,
            "size": 3002058752, "ftype": "Q4_K - Medium"}}]}
        self.props = {
            "build_info": "b12257-17701e48d", "model_alias": "qwen35-4b",
            "model_ftype": "Q4_K - Medium", "model_path": str(self.root / "fixture.gguf"),
            "default_generation_settings": {"n_ctx": 2048, "params": {"temperature": 0.8}},
            "total_slots": 1, "chat_template": "test template, not real",
        }
        case = self
        calls = self.calls
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def reply(self, body):
                content = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            def do_GET(self):
                case.get_calls.append(self.path)
                bodies = {"/health": case.health, "/v1/models": case.models, "/props": case.props}
                if self.path in bodies:
                    self.reply(bodies[self.path])
                else:
                    self.send_error(404)
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(data)
                question = data["messages"][0]["content"]
                answer = "12" if "pencils" in question else "5"
                self.reply({"model": "qwen35-4b", "choices": [{"message": {"content": "#### " + answer},
                    "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 3},
                    "timings": {"predicted_ms": 2.0}})
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)
        self.local = self.root / "local.json"
        self.local.write_text(json.dumps({"models": {"qwen35-4b": {
            "model_path": "fixture.gguf", "base_url": f"http://127.0.0.1:{self.server.server_port}/v1"}}}))

    def close_server(self):
        self.server.shutdown()
        self.thread.join(timeout=5)
        self.server.server_close()

    def invoke(self, command, *extra):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main([command, "--model", "qwen35-4b", "--local-config", str(self.local), *map(str, extra)])

    def test_all_http_entrypoints_end_to_end_against_mock(self):
        self.assertEqual(self.invoke("preflight", "--check-server"), 0)
        self.assertEqual(self.get_calls, ["/health", "/v1/models", "/props"])
        self.assertEqual(self.invoke("server-command"), 0)
        self.assertEqual(self.calls, [])
        generated = self.root / "generate.json"
        self.assertEqual(self.invoke("generate", "--output", generated), 0)
        generated_data = json.loads(generated.read_text())
        self.assertEqual(generated_data["generation"]["text"], "#### 5")
        observed = generated_data["backend_metadata"]["server"]
        self.assertEqual(observed["server_version"], "b12257-17701e48d")
        self.assertEqual(observed["context_length"], 2048)
        self.assertEqual(observed["total_slots"], 1)
        self.assertEqual(observed["model_meta"]["n_ctx_train"], 262144)
        self.assertTrue(observed["reported_model_path_matches_config"])
        self.assertFalse(observed["weights_identity_verified"])
        self.assertEqual(observed["chat_template_sha256"], hashlib.sha256(self.props["chat_template"].encode()).hexdigest())
        self.assertNotIn(self.props["chat_template"], json.dumps(observed))
        self.assertNotIn(str(self.root), json.dumps(observed))
        fixture = Path(__file__).resolve().parents[1] / "data/fixtures/gsm8k_smoke.json"
        evaluation = self.root / "eval.json"
        self.assertEqual(self.invoke("evaluate", "--dataset", fixture, "--limit", 2, "--output", evaluation), 0)
        data = json.loads(evaluation.read_text())
        self.assertEqual(data["quality"]["correct"], 2)  # mock answers, NOT model quality
        self.assertIsNone(data["performance"]["ttft_seconds"])
        benchmark = self.root / "benchmark.json"
        self.assertEqual(self.invoke("benchmark", "--warmup", 1, "--repeats", 2, "--output", benchmark), 0)
        data = json.loads(benchmark.read_text())
        self.assertEqual(data["performance"]["count"], 2)
        self.assertEqual(len(data["warmup_runs"]), 1)
        self.assertEqual(len(self.calls), 6)
        self.assertTrue(all(c["chat_template_kwargs"]["enable_thinking"] is False for c in self.calls))

    def test_bad_health_and_missing_alias_do_not_generate(self):
        self.health = {"status": "loading model"}
        with self.assertRaises(SystemExit):
            self.invoke("generate", "--output", self.root / "unhealthy.json")
        self.assertEqual(self.get_calls, ["/health"])
        self.health = {"status": "ok"}
        self.models = {"data": [{"id": "unrelated-model"}]}
        with self.assertRaises(SystemExit):
            self.invoke("generate", "--output", self.root / "wrong-alias.json")
        self.assertEqual(self.get_calls, ["/health", "/health", "/v1/models"])
        self.assertFalse(self.calls)

    def test_benchmark_run_samples_and_resume(self):
        resume = self.root / "journal"
        first, replay = self.root / "first.json", self.root / "replay.json"
        config = self.root / "benchmark-config.json"
        body = json.loads((ROOT / "configs/benchmark/v1.json").read_text())
        body["generation"].update(temperature=0.7, do_sample=True, top_p=0.91,
                                  top_k=30, seed=12345, enable_thinking=True)
        config.write_text(json.dumps(body))
        fixtures = self.root / "fixtures"
        for task in body["datasets"]:
            target = fixtures / task / "smoke.json"
            target.parent.mkdir(parents=True)
            target.write_bytes((ROOT / "data/fixtures" / task / "smoke.json").read_bytes())
        args = ("--fixtures", "--limit", 1, "--config", config, "--fixture-dir", fixtures, "--resume", resume)
        self.assertEqual(self.invoke("benchmark-run", *args, "--output", first), 0)
        self.assertEqual(len(self.calls), 4)
        for payload in self.calls:
            self.assertEqual({k: payload[k] for k in ("temperature", "top_p", "top_k", "seed", "max_tokens")},
                             {"temperature": 0.7, "top_p": 0.91, "top_k": 30, "seed": 12345, "max_tokens": 512})
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
        before = json.loads(first.read_text())
        self.assertEqual(before["status"], "fixture_selfcheck")
        self.assertEqual(before["backend"]["server_version"], "b12257-17701e48d")
        self.assertEqual(before["model"]["artifact_kind"], "gguf")
        self.assertEqual(before["model"]["artifact_sha256"],
                         hashlib.sha256((self.root / "fixture.gguf").read_bytes()).hexdigest())
        self.assertFalse(before["model"]["identity_verified"])
        for task, run in before["per_task"].items():
            self.assertEqual(len(run["samples"]), 1)
            sample = run["samples"][0]
            self.assertEqual(sample["sample_id"], before["data"][task]["sample_ids"][0])
            self.assertEqual(len(before["data"][task]["rows_sha256"]), 64)
            self.assertIn("correct", sample)
            self.assertIn("prompt", sample)
            self.assertIn("backend_metrics", sample)

        self.assertEqual(self.invoke("benchmark-run", *args, "--output", replay), 0)
        self.assertEqual(len(self.calls), 4)
        after = json.loads(replay.read_text())
        self.assertEqual(before["resume_identity_sha256"], after["resume_identity_sha256"])
        for task in before["per_task"]:
            self.assertEqual(before["per_task"][task]["samples"], after["per_task"][task]["samples"])

        def reject(tag):
            with self.assertRaises(SystemExit) as exc:
                self.invoke("benchmark-run", *args, "--output", self.root / f"rejected-{tag}.json")
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(len(self.calls), 4)

        body["generation"]["enable_thinking"] = False
        config.write_text(json.dumps(body))
        reject("thinking")
        body["generation"]["enable_thinking"] = True
        config.write_text(json.dumps(body))
        self.props["build_info"] = "different-build"
        reject("server")
        self.props["build_info"] = "b12257-17701e48d"
        target = fixtures / "gsm8k" / "smoke.json"
        data = json.loads(target.read_text())
        data["samples"][0]["question"] += " (data changed with same sample ID)"
        target.write_text(json.dumps(data))
        reject("data")

    def test_bad_input_and_existing_output_do_not_generate(self):
        out = self.root / "out.json"
        out.write_text("historical")
        with self.assertRaises(SystemExit) as exc:
            self.invoke("generate", "--output", out)
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(out.read_text(), "historical")
        bad = self.root / "bad.json"
        bad.write_text('[{"sample_id":0,"question":"x","answer":"missing ground truth"}]')
        with self.assertRaises(SystemExit):
            self.invoke("evaluate", "--dataset", bad, "--limit", 1, "--output", self.root / "bad-out.json")
        self.assertEqual(self.calls, [])
        self.assertFalse((self.root / "bad-out.json").exists())


if __name__ == "__main__":
    unittest.main()
