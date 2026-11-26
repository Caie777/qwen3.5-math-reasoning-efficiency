"""Generation adapters with explicit measurement boundaries and lazy dependencies.

HTTP engines are external services: start vLLM or llama-server separately (the
latter loads GGUF itself). This module never launches a server or downloads a
GGUF, and never imports llama-cpp-python.
"""
from dataclasses import dataclass, field
import importlib
import json
from pathlib import Path
import socket
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: Optional[int]
    generated_tokens: Optional[int]
    latency_seconds: float
    finish_reason: Optional[str]
    backend_metrics: dict[str, Any] = field(default_factory=dict)


class BackendError(RuntimeError):
    """An engine failed; no successful/zero-token measurement is substituted."""


def _validate_request(prompt, max_new_tokens):
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")


def _config_metadata(config):
    public_dict = getattr(config, "as_public_dict", None)
    if callable(public_dict):
        return dict(public_dict())
    return {name: getattr(config, name, None) for name in (
        "model_id", "backend", "model_path", "adapter_path", "base_url",
        "served_model", "threads", "context_length", "seed", "revision",
    )}


class TransformersBackend:
    """CPU Transformers implementation using the existing common helpers."""

    def __init__(self, config):
        self.config = config
        self.source = getattr(config, "model_path", None)
        if not self.source or not Path(self.source).is_dir():
            raise ValueError("Transformers requires an existing local model_path directory; automatic downloads are disabled")
        if getattr(config, "adapter_path", None) and not Path(config.adapter_path).exists():
            raise ValueError(f"Local adapter_path does not exist: {config.adapter_path}")
        self.common = importlib.import_module("efficient_llm.core.common")
        # Local snapshots are loaded as supplied; a declared revision is not
        # independently verifiable from a plain local directory.
        actual_revision = None
        self.common.configure_runtime(threads=config.threads, seed=config.seed)
        started = time.perf_counter()
        self.model, self.tokenizer = self.common.load_model(
            self.source, adapter_path=getattr(config, "adapter_path", None)
        )
        self.load_seconds = time.perf_counter() - started
        self.actual_revision = actual_revision
        self.generation_contract = None

    def configure_generation(self, settings):
        # Keep the shared Transformers helper's existing behavior. Explicitly
        # expose where it differs from a requested benchmark protocol.
        requested = settings.as_dict()
        effective = {
            "max_new_tokens": settings.max_new_tokens, "temperature": 0.0,
            "do_sample": False, "top_p": 1.0, "top_k": 0,
            "seed": self.config.seed, "thinking_mode": "disabled",
        }
        self.generation_contract = {
            "effective": effective,
            "not_honored": [key for key, value in effective.items()
                            if requested[key] != value
                            and not (key == "thinking_mode" and requested[key] == "unspecified")],
            "note": "common.generate uses fixed greedy decoding and requests enable_thinking=False; seed is set at model initialization",
        }

    def generate(self, prompt, max_new_tokens=256):
        _validate_request(prompt, max_new_tokens)
        # common.generate reports tokenization + model.generate + decode time;
        # it does not expose the actual stopping reason or token timestamps.
        result = self.common.generate(
            self.model, self.tokenizer, prompt, max_new_tokens=max_new_tokens
        )
        return GenerationResult(
            text=result["text"], prompt_tokens=result["prompt_tokens"],
            generated_tokens=result["generated_tokens"],
            latency_seconds=result["latency_seconds"], finish_reason=None,
            backend_metrics={"tokens_per_second": result.get("tokens_per_second"),
                             "ttft_seconds": None, "tpot_seconds": None},
        )

    def metadata(self):
        return {
            **_config_metadata(self.config),
            "effective_revision": self.actual_revision,
            "load_seconds": self.load_seconds, "device": "cpu", "dtype": "float32",
            "latency_note": "common.generate: tokenization, generation and decoding; excludes model loading",
            "token_count_note": "Actual tokenizer/model sequence lengths from common.generate",
            "finish_reason_note": "Not exposed by common.generate; null rather than inferred",
            "context_length_note": "Configured context_length is not a measurement of effective model capacity",
            "ttft_seconds": None, "tpot_seconds": None,
            "memory_note": "Not measured by this adapter",
            "generation_contract": self.generation_contract,
        }


class OpenAIHTTPBackend:
    """Non-streaming stdlib client shared by vLLM and external llama-server."""

    def __init__(self, config, timeout_seconds=600):
        self.config = config
        base_url = getattr(config, "base_url", None)
        if not isinstance(base_url, str):
            raise ValueError("HTTP backends require an explicit base_url")
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("base_url must be an http(s) API base without query or fragment")
        self.base_url = base_url.rstrip("/")
        # Accept both server root and the conventional OpenAI /v1 API base.
        if not urllib.parse.urlsplit(self.base_url).path.rstrip("/"):
            self.base_url += "/v1"
        self.url = self.base_url + "/chat/completions"
        self.served_model = getattr(config, "served_model", None) or config.model_id
        if not self.served_model:
            raise ValueError("HTTP backends require served_model or model_id")
        if getattr(config, "adapter_path", None):
            raise ValueError("HTTP adapter_path cannot be loaded by the client; configure it on the server and select served_model")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = timeout_seconds
        # Bypass environment proxies only for explicitly loopback destinations.
        local = parsed.hostname.lower() in ("localhost", "127.0.0.1", "::1")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local else urllib.request.build_opener()
        self.generation_contract = None
        self.server_info = None
        self.server_check_error = None

    def inspect_server(self):
        if self.config.backend == "llama_cpp":
            from .inference.llama_server import probe_llama_server

            try:
                self.server_info = probe_llama_server(
                    self.opener, self.base_url, self.served_model, self.config.model_path,
                )
            except ValueError as exc:
                self.server_info = None
                self.server_check_error = str(exc)
                raise
            self.server_check_error = None
            return self.server_info
        request = urllib.request.Request(self.base_url + "/models", headers={"Accept": "application/json"})
        with self.opener.open(request, timeout=10) as response:
            data = json.load(response)
        models = data.get("data") if isinstance(data, dict) else None
        if not isinstance(models, list) or not any(
            isinstance(row, dict) and row.get("id") == self.served_model for row in models
        ):
            raise ValueError("configured served_model is absent from /v1/models")
        return {"reachable": True, "served_alias_found": True,
                "weights_identity": "operator-declared; API alias does not verify file identity"}

    def configure_generation(self, settings):
        # Both engines use temperature zero for greedy decoding, not a separate
        # do_sample flag. vLLM uses -1 for unbounded top-k rather than llama.cpp's 0.
        parameters = {
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "top_k": -1 if self.config.backend == "vllm" and settings.top_k == 0 else settings.top_k,
            "seed": settings.seed,
        }
        if settings.thinking_mode != "unspecified":
            parameters["chat_template_kwargs"] = {"enable_thinking": settings.thinking_mode == "enabled"}
        self.generation_contract = {
            "request_parameters": {**parameters, "max_tokens": settings.max_new_tokens},
            "note": "Sent to the server; do_sample maps to temperature. Template and sampler behavior are server-side.",
        }

    def generate(self, prompt, max_new_tokens=256):
        _validate_request(prompt, max_new_tokens)
        if self.server_check_error is not None:
            raise BackendError(self.server_check_error)
        parameters = (self.generation_contract["request_parameters"] if self.generation_contract else {
            "temperature": 0, "seed": self.config.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        payload = {
            **parameters,
            "model": self.served_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens, "stream": False,
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.timeout_seconds) as response:
                status = response.status
                raw = response.read()
            elapsed = time.perf_counter() - started
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:2000]
            raise BackendError(f"{self.config.backend} HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise BackendError(f"{self.config.backend} request timed out after {self.timeout_seconds}s") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise BackendError(f"{self.config.backend} request failed: {exc}") from exc
        if not 200 <= status < 300:
            raise BackendError(f"{self.config.backend} unexpected HTTP status {status}")
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise BackendError("Server returned invalid JSON") from exc
        if not isinstance(data, dict):
            raise BackendError("Server response must be a JSON object")
        if data.get("error"):
            raise BackendError(f"Server returned an error: {data['error']}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise BackendError("Server response has no valid completion choice")
        choice = choices[0]
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        reasoning = message.get("reasoning_content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            # A length-limited reasoning response can contain no final answer.
            # Keep that as empty final text, not a transport failure or an answer.
            if self.config.backend == "llama_cpp" and content is None and isinstance(reasoning, str) and reasoning:
                content = ""
            else:
                raise BackendError("Server completion has no text message content")
        finish_reason = choice.get("finish_reason")
        if finish_reason is not None and not isinstance(finish_reason, str):
            raise BackendError("Server returned an invalid finish_reason")
        usage = data.get("usage")
        if usage is None:
            usage = {}
        if not isinstance(usage, dict):
            raise BackendError("Server returned invalid usage")
        counts = []
        for key in ("prompt_tokens", "completion_tokens"):
            count = usage.get(key)
            if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
                raise BackendError(f"Server returned invalid usage.{key}")
            counts.append(count)
        return GenerationResult(
            text=content, prompt_tokens=counts[0], generated_tokens=counts[1],
            latency_seconds=elapsed, finish_reason=finish_reason,
            backend_metrics={
                "http_status": status, "usage": usage,
                "server_timings": data.get("timings"),
                "raw_content": message.get("content"),
                "reasoning_content": reasoning if isinstance(reasoning, str) else None,
                "response_model": data.get("model"), "response_id": data.get("id"),
                "tokens_per_second": counts[1] / elapsed if counts[1] is not None and elapsed > 0 else None,
                "ttft_seconds": None, "tpot_seconds": None,
            },
        )

    def metadata(self):
        return {
            **_config_metadata(self.config), "timeout_seconds": self.timeout_seconds,
            "transport": "OpenAI-compatible HTTP chat completions; non-streaming",
            "server_management": "External server; client does not load models or launch processes",
            "latency_note": "Client wall time through complete response read; includes HTTP, queueing, prefill and decode",
            "token_count_note": "HTTP usage only; missing token counts remain null",
            "rate_note": "Completion tokens / request wall time, not decode-only throughput",
            "runtime_note": "Model path, revision, threads and context length are declared config, not verified server settings",
            "chat_template_note": "The default request disables thinking; configured benchmark settings override it. llama-server requires --jinja and a compatible template.",
            "generation_contract": self.generation_contract,
            "server_version": self.server_info.get("server_version") if self.server_info else None,
            "server": self.server_info,
            "server_check_error": self.server_check_error,
            "ttft_seconds": None, "tpot_seconds": None,
            "memory_note": "Server memory not measured; client RSS must not be used as server memory",
        }


def create_backend(config, *, timeout_seconds=600):
    """Construct the configured engine without eager imports of ML packages."""
    if not getattr(config, "enabled", True):
        raise ValueError("Cannot create a disabled backend configuration")
    if config.backend == "transformers":
        return TransformersBackend(config)
    if config.backend in ("vllm", "llama_cpp"):
        return OpenAIHTTPBackend(config, timeout_seconds=timeout_seconds)
    raise ValueError(f"Unsupported backend: {config.backend!r}")
