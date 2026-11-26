"""Offline backend contract tests: no model downloads or real servers."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.error

from efficient_llm.backends import (
    BackendError, GenerationResult, OpenAIHTTPBackend, TransformersBackend,
    create_backend,
)
from efficient_llm.evaluation.protocol import GenerationSettings


ROOT = Path(__file__).resolve().parents[1]


def config(**overrides):
    values = dict(model_id="test-model", backend="vllm", model_path="",
                  adapter_path=None, base_url="http://127.0.0.1:8000/v1",
                  served_model="served-alias", threads=2, context_length=1024,
                  seed=3407, revision=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def response(data):
    result = Mock()
    result.status = 200
    result.read.return_value = json.dumps(data).encode()
    result.__enter__ = Mock(return_value=result)
    result.__exit__ = Mock(return_value=False)
    return result


def completion(**overrides):
    data = {"id": "request-1", "model": "server-model",
            "choices": [{"message": {"content": "42"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}
    data.update(overrides)
    return data


class HTTPBackendTests(unittest.TestCase):
    def backend(self, **kwargs):
        with patch("efficient_llm.backends.urllib.request.build_opener") as build:
            backend = create_backend(config(**kwargs))
            return backend, build.return_value

    def test_factory_uses_shared_http_adapter_for_both_engines(self):
        for name in ("vllm", "llama_cpp"):
            backend, _ = self.backend(backend=name)
            self.assertIsInstance(backend, OpenAIHTTPBackend)
            self.assertEqual(backend.metadata()["backend"], name)

    def test_request_and_usage(self):
        backend, opener = self.backend()
        opener.open.return_value = response(completion())
        with patch("efficient_llm.backends.time.perf_counter", side_effect=[10, 12]):
            result = backend.generate("你好", 9)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual((result.text, result.prompt_tokens, result.generated_tokens), ("42", 12, 3))
        self.assertEqual(result.latency_seconds, 2)
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.backend_metrics["tokens_per_second"], 1.5)
        self.assertIsNone(result.backend_metrics["ttft_seconds"])
        request = opener.open.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "你好"}])
        self.assertEqual(payload["model"], "served-alias")
        self.assertEqual(payload["max_tokens"], 9)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["seed"], 3407)
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 600)

    def test_factory_timeout_override_reaches_http_opener(self):
        with patch("efficient_llm.backends.urllib.request.build_opener") as build:
            backend = create_backend(config(backend="llama_cpp"), timeout_seconds=1800)
        opener = build.return_value
        opener.open.side_effect = TimeoutError("simulated timeout")
        with self.assertRaisesRegex(BackendError, "timed out after 1800s"):
            backend.generate("question", 9)
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 1800)
        self.assertEqual(backend.metadata()["timeout_seconds"], 1800)

    def test_absent_usage_does_not_invent_counts(self):
        backend, opener = self.backend()
        for usage in ({}, None):
            opener.open.return_value = response(completion(usage=usage))
            result = backend.generate("hello", 2)
            self.assertIsNone(result.prompt_tokens)
            self.assertIsNone(result.generated_tokens)
            self.assertIsNone(result.backend_metrics["tokens_per_second"])

    def test_partial_usage_zero_and_finish_reason_are_preserved(self):
        backend, opener = self.backend()
        data = completion(usage={"completion_tokens": 0})
        data["choices"][0]["finish_reason"] = "length"
        opener.open.return_value = response(data)
        result = backend.generate("hello", 2)
        self.assertEqual(result.generated_tokens, 0)
        self.assertIsNone(result.prompt_tokens)
        self.assertEqual(result.finish_reason, "length")

    def test_root_base_url_and_model_fallback(self):
        backend, _ = self.backend(base_url="http://localhost:8080/", served_model="")
        self.assertEqual(backend.url, "http://localhost:8080/v1/chat/completions")
        self.assertEqual(backend.served_model, "test-model")

    def test_errors_are_not_successful_results(self):
        backend, opener = self.backend()
        errors = [
            TimeoutError("timeout"), urllib.error.URLError("connection refused"),
            urllib.error.HTTPError(backend.url, 503, "unavailable", {}, io.BytesIO(b"busy")),
        ]
        for error in errors:
            opener.open.side_effect = error
            with self.subTest(error=type(error).__name__), self.assertRaises(BackendError):
                backend.generate("hello", 2)

    def test_rejects_invalid_responses(self):
        backend, opener = self.backend()
        invalid = [[], {"error": {"message": "bad"}}, {}, completion(choices=[]),
                   completion(choices=[{}]), completion(usage=[]),
                   completion(usage={"prompt_tokens": -1}),
                   completion(usage={"completion_tokens": True}),
                   completion(usage={"completion_tokens": 1.5}),
                   completion(choices=[{"message": {"content": None}}]),
                   completion(choices=[{"message": {"content": "a"}, "finish_reason": 3}])]
        for data in invalid:
            with self.subTest(data=data):
                opener.open.return_value = response(data)
                with self.assertRaises(BackendError):
                    backend.generate("hello", 2)
        malformed = response({})
        malformed.read.return_value = b"not-json"
        opener.open.return_value = malformed
        with self.assertRaisesRegex(BackendError, "invalid JSON"):
            backend.generate("hello", 2)

    def test_invalid_requests_do_not_call_server(self):
        backend, opener = self.backend()
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                backend.generate("hello", limit)
        with self.assertRaises(TypeError):
            backend.generate(None, 2)
        opener.open.assert_not_called()

    def test_metadata_does_not_claim_server_measurements(self):
        backend, _ = self.backend(backend="llama_cpp", threads=7, context_length=4096)
        meta = backend.metadata()
        self.assertEqual(meta["threads"], 7)
        self.assertEqual(meta["context_length"], 4096)
        self.assertIn("not verified", meta["runtime_note"])
        self.assertIn("--jinja", meta["chat_template_note"])
        self.assertIn("not measured", meta["memory_note"])
        self.assertIsNone(meta["ttft_seconds"])
        self.assertIsNone(meta["tpot_seconds"])

    def test_rejects_invalid_endpoint_and_client_adapter(self):
        for url in (None, "file:///tmp/server", "http://", "http://localhost/v1?x=1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                create_backend(config(base_url=url))
        with self.assertRaisesRegex(ValueError, "server"):
            create_backend(config(adapter_path="some-adapter"))

    def test_greedy_top_k_translation_and_unspecified_thinking(self):
        for engine, top_k in (("llama_cpp", 0), ("vllm", -1)):
            backend, opener = self.backend(backend=engine)
            opener.open.return_value = response(completion())
            backend.configure_generation(GenerationSettings(max_new_tokens=5, thinking_mode="unspecified"))
            backend.generate("hello", 5)
            payload = json.loads(opener.open.call_args.args[0].data)
            self.assertEqual(payload["top_k"], top_k)
            self.assertEqual(payload["temperature"], 0)
            self.assertNotIn("chat_template_kwargs", payload)
            self.assertNotIn("do_sample", payload)

    def test_reasoning_only_llama_response_keeps_empty_final_answer(self):
        backend, opener = self.backend(backend="llama_cpp")
        opener.open.return_value = response(completion(choices=[{
            "message": {"content": None, "reasoning_content": "ongoing"}, "finish_reason": "length",
        }]))
        result = backend.generate("hello", 3)
        self.assertEqual(result.text, "")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.generated_tokens, 3)
        self.assertEqual(result.backend_metrics["reasoning_content"], "ongoing")

    def test_native_timings_are_preserved_without_normalization(self):
        backend, opener = self.backend(backend="llama_cpp")
        timings = {"predicted_per_second": 17.2, "prompt_ms": 52.0}
        opener.open.return_value = response(completion(timings=timings))
        result = backend.generate("hello", 2)
        self.assertEqual(result.backend_metrics["server_timings"], timings)
        self.assertIsNone(result.backend_metrics["ttft_seconds"])
        opener.open.return_value = response(completion())
        self.assertIsNone(backend.generate("hello", 2).backend_metrics["server_timings"])

    def test_metadata_respects_public_config_redaction(self):
        cfg = config(base_url="http://example.test/private-endpoint",
                     model_path="/private/model", served_model="/private/served")
        public = {"backend": "vllm", "base_url": "[redacted]",
                  "model_path": "[redacted]", "served_model": "[redacted]"}
        cfg.as_public_dict = Mock(return_value=public)
        with patch("efficient_llm.backends.urllib.request.build_opener"):
            meta = create_backend(cfg).metadata()
        self.assertEqual(meta["base_url"], "[redacted]")
        self.assertEqual(meta["served_model"], "[redacted]")
        self.assertNotIn("private", json.dumps(meta))
        cfg.as_public_dict.assert_called_once_with()

    def test_disabled_config_fails_before_any_io(self):
        with patch("efficient_llm.backends.urllib.request.build_opener") as build:
            with self.assertRaisesRegex(ValueError, "disabled"):
                create_backend(config(enabled=False))
            build.assert_not_called()

    def test_proxy_bypass_only_for_loopback(self):
        with patch("efficient_llm.backends.urllib.request.build_opener") as build, \
                patch("efficient_llm.backends.urllib.request.ProxyHandler") as proxy:
            create_backend(config())
            proxy.assert_called_once_with({})
            build.assert_called_once_with(proxy.return_value)
        with patch("efficient_llm.backends.urllib.request.build_opener") as build, \
                patch("efficient_llm.backends.urllib.request.ProxyHandler") as proxy:
            create_backend(config(base_url="https://example.test/v1"))
            proxy.assert_not_called()
            build.assert_called_once_with()


class TransformersBackendTests(unittest.TestCase):
    def test_local_model_and_adapter_reuse_common(self):
        common = Mock()
        common.load_model.return_value = ("model", "tokenizer")
        common.generate.return_value = {"text": "answer", "prompt_tokens": 8,
                                        "generated_tokens": 2, "latency_seconds": 0.5,
                                        "tokens_per_second": 4}
        with patch("efficient_llm.backends.importlib.import_module", return_value=common):
            backend = create_backend(config(backend="transformers", model_path=str(ROOT),
                                            adapter_path=str(ROOT), revision="declared-local-snapshot"))
            result = backend.generate("question", 4)
        self.assertIsInstance(backend, TransformersBackend)
        common.configure_runtime.assert_called_once_with(threads=2, seed=3407)
        common.load_model.assert_called_once_with(str(ROOT), adapter_path=str(ROOT))
        common.generate.assert_called_once_with("model", "tokenizer", "question", max_new_tokens=4)
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.latency_seconds, 0.5)
        self.assertIsNone(result.finish_reason)
        self.assertEqual(result.backend_metrics["tokens_per_second"], 4)
        self.assertEqual(backend.metadata()["device"], "cpu")
        self.assertIsNone(backend.metadata()["effective_revision"])

    def test_transformers_reports_protocol_overrides_it_does_not_honor(self):
        common = Mock()
        common.load_model.return_value = ("model", "tokenizer")
        with patch("efficient_llm.backends.importlib.import_module", return_value=common):
            backend = create_backend(config(backend="transformers", model_path=str(ROOT)))
            backend.configure_generation(GenerationSettings(
                max_new_tokens=15, temperature=0.7, do_sample=True, top_p=0.9,
                top_k=40, seed=111, thinking_mode="enabled",
            ))
        contract = backend.metadata()["generation_contract"]
        self.assertEqual(set(contract["not_honored"]),
                         {"temperature", "do_sample", "top_p", "top_k", "seed", "thinking_mode"})
        self.assertFalse(contract["effective"]["do_sample"])
        self.assertEqual(contract["effective"]["max_new_tokens"], 15)

    def test_transformers_metadata_does_not_reintroduce_redacted_model_source(self):
        common = Mock()
        common.load_model.return_value = ("model", "tokenizer")
        cfg = config(backend="transformers", model_path=str(ROOT), adapter_path=str(ROOT))
        cfg.as_public_dict = Mock(return_value={"model_path": "[redacted]",
                                               "adapter_path": "[redacted]"})
        with patch("efficient_llm.backends.importlib.import_module", return_value=common):
            meta = create_backend(cfg).metadata()
        self.assertNotIn(str(ROOT), json.dumps(meta))
        self.assertNotIn("model_source", meta)
        self.assertEqual(meta["model_path"], "[redacted]")
        cfg.as_public_dict.assert_called_once_with()

    def test_missing_model_fails_before_ml_import_or_download(self):
        with patch("efficient_llm.backends.importlib.import_module") as imp:
            for path in ("", str(ROOT / "does-not-exist-model")):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "local model_path"):
                    create_backend(config(backend="transformers", model_path=path))
            imp.assert_not_called()

    def test_missing_adapter_rejected(self):
        with self.assertRaisesRegex(ValueError, "adapter_path"):
            create_backend(config(backend="transformers", model_path=str(ROOT),
                                  adapter_path=str(ROOT / "missing-adapter")))

    def test_unknown_backend_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported backend"):
            create_backend(config(backend="unsupported"))


if __name__ == "__main__":
    unittest.main()
