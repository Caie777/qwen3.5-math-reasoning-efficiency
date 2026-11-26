"""Thinking A/B checks with a scripted backend (no service or network)."""

from dataclasses import replace
import json
import unittest

from efficient_llm.backends import GenerationResult
from efficient_llm.evaluation.protocol import GenerationSettings
from efficient_llm.inference.thinking_probe import probe_thinking


_OFF = GenerationResult("323", 21, 2, 0.125, "stop", {
    "raw_content": " 323\n",
    "usage": {"prompt_tokens": 21, "completion_tokens": 2, "total_tokens": 23},
    "server_timings": {"predicted_ms": 12.5},
})
_ON = GenerationResult("", 20, 64, 0.25, "length", {
    "raw_content": None,
    "reasoning_content": " 17 × 20 − 17 = 323.\n",
    "usage": {"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 84},
})


class _Backend:
    def __init__(self, off=_OFF, on=_ON):
        self.responses = {"disabled": off, "enabled": on}
        self.configurations = []
        self.requests = []

    def configure_generation(self, settings):
        self.configurations.append(settings)

    def generate(self, prompt, max_new_tokens):
        settings = self.configurations[-1]
        self.requests.append((prompt, max_new_tokens))
        response = self.responses[settings.thinking_mode]
        if isinstance(response, Exception):
            raise response
        return response


class ThinkingProbeTests(unittest.TestCase):
    def setUp(self):
        self.generation = GenerationSettings(
            max_new_tokens=123, temperature=0.8, do_sample=True,
            top_p=0.95, top_k=40, seed=17, thinking_mode="unspecified",
        )

    def test_identical_greedy_requests_retain_raw_observations_and_restore(self):
        backend = _Backend()
        report = probe_thinking(backend, self.generation)
        off, on, restored = backend.configurations
        self.assertEqual(off, GenerationSettings(max_new_tokens=64, seed=17))
        self.assertEqual(on, replace(off, thinking_mode="enabled"))
        self.assertIs(restored, self.generation)
        self.assertEqual(backend.requests, [(report["prompt"], 64)] * 2)
        self.assertEqual(report["max_new_tokens"], 64)
        self.assertEqual(report["seed"], 17)
        self.assertEqual(report["off"], {
            "content": " 323\n", "reasoning_content": None,
            "usage": _OFF.backend_metrics["usage"],
            "prompt_tokens": 21, "completion_tokens": 2,
            "finish_reason": "stop", "latency_seconds": 0.125,
            "server_timings": {"predicted_ms": 12.5},
        })
        self.assertIsNone(report["on"]["content"])
        self.assertEqual(report["on"]["reasoning_content"], _ON.backend_metrics["reasoning_content"])
        self.assertEqual(report["on"]["finish_reason"], "length")
        self.assertIsNone(report["on"]["server_timings"])
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

    def test_fallback_to_text_only_when_raw_content_is_absent(self):
        metrics = dict(_OFF.backend_metrics)
        del metrics["raw_content"]
        off = replace(_OFF, backend_metrics=metrics)
        on = replace(_ON, finish_reason="stop", backend_metrics={**_ON.backend_metrics, "raw_content": ""})
        report = probe_thinking(_Backend(off=off, on=on), self.generation)
        self.assertEqual(report["off"]["content"], "323")
        self.assertEqual(report["on"]["content"], "")

    def test_rejects_invalid_off_and_stops_before_on(self):
        for overrides, message in (
            ({"reasoning_content": "thinking"}, "unexpected nonempty reasoning_content"),
            ({"raw_content": None}, "missing final content"),
            ({"raw_content": "<think>inline analysis</think>323"}, "thinking markup"),
        ):
            with self.subTest(overrides=overrides):
                backend = _Backend(off=replace(_OFF, backend_metrics={**_OFF.backend_metrics, **overrides}))
                with self.assertRaisesRegex(RuntimeError, f"OFF failed: .*{message}"):
                    probe_thinking(backend, self.generation)
                self.assertEqual(len(backend.requests), 1)
                self.assertIs(backend.configurations[-1], self.generation)

    def test_rejects_on_without_nonempty_reasoning(self):
        for reasoning in (None, "", "  \n"):
            with self.subTest(reasoning=reasoning):
                backend = _Backend(on=replace(_ON, backend_metrics={**_ON.backend_metrics,
                                                                  "reasoning_content": reasoning}))
                with self.assertRaisesRegex(RuntimeError, "ON failed: missing nonempty reasoning_content"):
                    probe_thinking(backend, self.generation)
                self.assertIs(backend.configurations[-1], self.generation)

    def test_rejects_invalid_usage_finish_and_timing(self):
        def on_with_usage(usage, **fields):
            return replace(_ON, backend_metrics={**_ON.backend_metrics, "usage": usage}, **fields)

        for on, message in (
            (on_with_usage({}), "prompt_tokens"),
            (on_with_usage({"prompt_tokens": 20, "completion_tokens": True}), "completion_tokens"),
            (on_with_usage({"prompt_tokens": 20, "completion_tokens": 65}, generated_tokens=65), "completion_tokens"),
            (on_with_usage({"prompt_tokens": 20, "completion_tokens": 63}, generated_tokens=63), "token budget"),
            (on_with_usage({"prompt_tokens": 20, "completion_tokens": 64, "total_tokens": 42}), "total_tokens"),
            (replace(_ON, generated_tokens=1), "adapter counts"),
            (replace(_ON, finish_reason="content_filter"), "finish_reason"),
            (replace(_ON, latency_seconds=float("inf")), "latency"),
            (replace(_ON, backend_metrics={**_ON.backend_metrics,
                                           "server_timings": {"predicted_ms": float("nan")}}), "JSON"),
        ):
            with self.subTest(message=message):
                backend = _Backend(on=on)
                with self.assertRaisesRegex(RuntimeError, f"ON failed: .*{message}"):
                    probe_thinking(backend, self.generation)
                self.assertIs(backend.configurations[-1], self.generation)

        backend = _Backend(off=replace(_OFF, finish_reason="length"))
        with self.assertRaisesRegex(RuntimeError, "OFF failed: .*finish_reason"):
            probe_thinking(backend, self.generation)
        self.assertIs(backend.configurations[-1], self.generation)

    def test_generation_error_is_wrapped_and_original_settings_restored(self):
        failure = OSError("backend unavailable")
        backend = _Backend(on=failure)
        with self.assertRaisesRegex(RuntimeError, "ON failed: backend unavailable") as caught:
            probe_thinking(backend, self.generation)
        self.assertIs(caught.exception.__cause__, failure)
        self.assertIs(backend.configurations[-1], self.generation)

    def test_restore_failure_cannot_report_probe_success(self):
        class RestoreFailure(_Backend):
            def configure_generation(self, settings):
                if settings.thinking_mode == "unspecified":
                    raise ValueError("restore failed")
                super().configure_generation(settings)

        with self.assertRaisesRegex(RuntimeError, "could not restore generation settings"):
            probe_thinking(RestoreFailure(), self.generation)
