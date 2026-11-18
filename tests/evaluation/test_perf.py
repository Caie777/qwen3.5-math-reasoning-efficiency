"""efficient_llm.inference.perf: warmup exclusion, p95, RSS, native-timing honesty."""
import json
import unittest

from tests.evaluation.support import MockBackend, ScriptedClock

from efficient_llm.inference import perf


class P95Tests(unittest.TestCase):
    def test_nearest_rank_p95_matches_the_legacy_rule(self):
        values = list(range(1, 21))  # 1..20
        # ceil(0.95*20)-1 = 18 -> value 19 (no interpolation)
        self.assertEqual(perf.nearest_rank_p95(values), 19)
        self.assertEqual(perf.nearest_rank_p95([5]), 5)
        self.assertIsNone(perf.nearest_rank_p95([]))

    def test_summary_matches_evaluation_module(self):
        from efficient_llm.evaluation.legacy_api import _performance
        from types import SimpleNamespace

        records = [SimpleNamespace(latency_seconds=float(v), generated_tokens=2, prompt_tokens=3,
                                   limit_hit=False) for v in (1, 2, 3, 9)]
        legacy = _performance([{"latency_seconds": r.latency_seconds, "generated_tokens": 2,
                                "prompt_tokens": 3, "limit_hit": False} for r in records])
        summary = perf.latency_summary([1, 2, 3, 9])
        self.assertEqual(summary["p95"], legacy["latency_seconds"]["p95"])
        self.assertEqual(summary["median"], legacy["latency_seconds"]["median"])
        self.assertEqual(summary["mean"], legacy["latency_seconds"]["mean"])


class WarmupTests(unittest.TestCase):
    def test_warmup_is_excluded_from_every_summary(self):
        backend = MockBackend(["warmup text", "a", "b"], tokens=5)
        clock = ScriptedClock([99, 1, 3])
        result = perf.run_perf(backend, [perf.PerfCase("case", "prompt", 8)], warmup=perf.WARMUP_CASE,
                               repeats=1, clock=clock)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(result["warmup"]["text"], "warmup text")
        case = result["cases"][0]
        self.assertEqual(case["latency_seconds"]["count"], 1)
        # Warmup took 99s; the measured case must be 1s, never 99 or 100.
        self.assertEqual(case["group_wall_seconds"], 1)
        self.assertNotIn(99, [case["group_wall_seconds"]])

    def test_warmup_can_be_disabled(self):
        backend = MockBackend(["a"])
        result = perf.run_perf(backend, [perf.PerfCase("case", "prompt", 8)], warmup=None,
                               repeats=1, clock=ScriptedClock([2]))
        self.assertIsNone(result["warmup"])
        self.assertEqual(len(backend.calls), 1)


class MeasurementHonestyTests(unittest.TestCase):
    def test_unmeasurable_metrics_are_none_with_reasons(self):
        result = perf.run_perf(MockBackend(["x"]), [perf.PerfCase("c", "p", 4)], warmup=None,
                               repeats=1, clock=ScriptedClock([1]))
        for key in ("ttft_seconds", "tpot_seconds", "itl_seconds"):
            with self.subTest(key=key):
                self.assertIsNone(result[key])
                self.assertIn(key, result["unmeasured"])
        json.dumps(result, allow_nan=False, default=str)

    def test_unknown_token_counts_do_not_become_a_rate(self):
        result = perf.run_perf(MockBackend(["x"], tokens=None), [perf.PerfCase("c", "p", 4)],
                               warmup=None, repeats=2, clock=ScriptedClock([1, 2]))
        case = result["cases"][0]
        self.assertIsNone(case["total_output_tokens"])
        self.assertIsNone(case["output_tokens_per_second"])
        self.assertIsNone(result["output_tokens_per_second"])

    def test_native_server_timings_are_retained_verbatim(self):
        class Native(MockBackend):
            def generate(self, prompt, max_new_tokens=256):
                result = super().generate(prompt, max_new_tokens)
                result.backend_metrics = {"predicted_ms": 12.5, "native_unit": "ms"}
                return result

        output = perf.run_perf(Native(["x"]), [perf.PerfCase("c", "p", 4)], warmup=None,
                               repeats=1, clock=ScriptedClock([1]))
        native = output["cases"][0]["responses"][0]["native"]
        self.assertEqual(native, {"predicted_ms": 12.5, "native_unit": "ms"})
        self.assertIn("NOT comparable", output["native_timings_note"])

    def test_failed_request_is_a_failure_not_a_zero_latency_success(self):
        result = perf._one_call(MockBackend(["x"]), "p", 4, ScriptedClock([1]))
        self.assertEqual(result["text"], "x")
        breaker = MockBackend([], failure=RuntimeError("down"))
        with self.assertRaises(RuntimeError):
            perf._one_call(breaker, "p", 4, ScriptedClock([1]))

    def test_invalid_arguments_are_refused_before_any_call(self):
        for kwargs in ({"repeats": 0}, {"repeats": True}):
            with self.subTest(kwargs=kwargs):
                backend = MockBackend([])
                with self.assertRaises(ValueError):
                    perf.run_perf(backend, [perf.PerfCase("c", "p", 4)], repeats=kwargs["repeats"])
                self.assertEqual(backend.calls, [])
        for case in (("", "p", 4), ("c", "", 4), ("c", "p", 0), ("c", "p", True)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                perf.PerfCase(*case)


class ConcurrencyTests(unittest.TestCase):
    def test_concurrency_group_reports_failures_without_inventing(self):
        result = perf.run_concurrency(MockBackend(["a", "b"]), perf.PerfCase("c", "p", 4),
                                       requests=2, concurrency=1, clock=ScriptedClock([1]))
        self.assertEqual(result["successful_requests"], 2)
        self.assertEqual(result["failed_requests"], 0)
        self.assertIsNone(result["ttft_seconds"])
        with self.assertRaises(ValueError):
            perf.run_concurrency(MockBackend([]), perf.PerfCase("c", "p", 4), requests=1, concurrency=2)


class DeletedScriptContractTests(unittest.TestCase):
    """The contract of benchmark_vllm.py, carried over end-to-end through the real backend.

    The root script was deleted; these assertions preserve what it proved: the
    per-case request loop (4 and 6 requests/case), and that token counts come from
    HTTP ``usage`` only. Here the REAL ``OpenAIHTTPBackend`` is driven by a mocked
    urllib opener, so the HTTP boundary is exercised, not simulated.
    """

    def config(self, backend="vllm"):
        from types import SimpleNamespace

        return SimpleNamespace(model_id="mock-model", backend=backend, model_path="",
                               adapter_path=None, base_url="http://127.0.0.1:8000/v1",
                               served_model="mvp", threads=2, context_length=2048,
                               seed=3407, revision=None, enabled=True)

    def backend(self):
        from unittest.mock import Mock, patch

        def fake_open(request, timeout=None):
            response = Mock()
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"message": {"content": "84"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }).encode()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            return response

        from efficient_llm.backends import OpenAIHTTPBackend

        with patch("efficient_llm.backends.urllib.request.build_opener") as build:
            instance = OpenAIHTTPBackend(self.config())
        build.return_value.open.side_effect = fake_open
        return instance

    def test_method_records_actual_requests_per_case(self):
        for requests in (4, 6):
            with self.subTest(requests=requests):
                backend = self.backend()
                result = perf.run_perf(backend, [perf.PerfCase("short_c1", "What is 12 times 7?", 8)],
                                       warmup=perf.WARMUP_CASE, repeats=requests,
                                       clock=ScriptedClock([1]))
                self.assertEqual(len(result["cases"][0]["responses"]), requests)
                self.assertEqual(
                    result["method"],
                    "fixed cases; one warmup generation excluded from every summary; "
                    f"{requests} measured run(s) per case; end-to-end latency includes tokenize/"
                    "generate/decode and excludes model loading",
                )
                # One warmup + requests measured calls, each a real HTTP generation.
                self.assertEqual(len(backend.generate.__self__.opener.open.call_args_list), requests + 1)

    def test_token_counts_come_from_http_usage_only(self):
        backend = self.backend()
        result = perf.run_perf(backend, [perf.PerfCase("c", "prompt", 8)], warmup=None, repeats=2,
                               clock=ScriptedClock([1, 1]))
        case = result["cases"][0]
        self.assertEqual(case["total_output_tokens"], 4)          # 2 completion tokens x 2 calls
        self.assertEqual(case["responses"][0]["prompt_tokens"], 10)
        self.assertEqual(case["output_tokens_per_second"], 4 / (1 + 1))
        self.assertEqual(result["warmup"], None)

    def test_server_native_timings_are_kept_verbatim_through_the_http_backend(self):
        from unittest.mock import Mock, patch

        def fake_open(request, timeout=None):
            response = Mock()
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"message": {"content": "84"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                "timings": {"predicted_ms": 12.5},
            }).encode()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            return response

        from efficient_llm.backends import OpenAIHTTPBackend

        with patch("efficient_llm.backends.urllib.request.build_opener") as build:
            backend = OpenAIHTTPBackend(self.config("llama_cpp"))
        build.return_value.open.side_effect = fake_open
        result = perf.run_perf(backend, [perf.PerfCase("c", "prompt", 8)], warmup=None, repeats=1,
                               clock=ScriptedClock([1]))
        native = result["cases"][0]["responses"][0]["native"]
        self.assertEqual(native["server_timings"], {"predicted_ms": 12.5})
        self.assertIn("NOT comparable", result["native_timings_note"])


class EnvironmentTests(unittest.TestCase):
    def test_environment_reports_unknown_values_as_none(self):
        import sys

        snapshot = perf.system_environment()
        self.assertEqual(snapshot["python"], f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
        self.assertIsNone(snapshot["gpu"])
        self.assertIn("packages", snapshot)
        json.dumps(snapshot, allow_nan=False)

    def test_rss_probe_returns_an_integer_or_none(self):
        value = perf._read_rss_bytes()
        self.assertTrue(value is None or (isinstance(value, int) and value > 0))

    def test_monitor_rejects_a_bad_interval(self):
        with self.assertRaises(ValueError):
            perf.RssMonitor(interval_seconds=0)


if __name__ == "__main__":
    unittest.main()
