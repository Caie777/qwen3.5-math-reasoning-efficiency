"""Bounded A/B check that llama-server separates thinking from final content."""

from dataclasses import replace
import json
import math


_PROMPT = "What is 17 times 19? Answer with only the number."
_MAX_NEW_TOKENS = 64


def _response_record(result, mode):
    metrics = result.backend_metrics
    content = metrics.get("raw_content", result.text)
    reasoning = metrics.get("reasoning_content")
    if content is not None and not isinstance(content, str):
        raise ValueError("content is not text or null")
    if reasoning is not None and not isinstance(reasoning, str):
        raise ValueError("reasoning_content is not text or null")
    if mode == "off":
        if reasoning and reasoning.strip():
            raise ValueError("unexpected nonempty reasoning_content")
        if not content or not content.strip():
            raise ValueError("missing final content")
        if "<think>" in content or "</think>" in content:
            raise ValueError("unexpected thinking markup in final content")
    elif not reasoning or not reasoning.strip():
        raise ValueError("missing nonempty reasoning_content")

    usage = metrics.get("usage")
    if not isinstance(usage, dict):
        raise ValueError("missing token usage")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if type(prompt_tokens) is not int or prompt_tokens < 1:
        raise ValueError("usage.prompt_tokens must be a positive integer")
    if type(completion_tokens) is not int or not 1 <= completion_tokens <= _MAX_NEW_TOKENS:
        raise ValueError(f"usage.completion_tokens must be an integer in [1, {_MAX_NEW_TOKENS}]")
    if prompt_tokens != result.prompt_tokens or completion_tokens != result.generated_tokens:
        raise ValueError("token usage does not match the adapter counts")
    if "total_tokens" in usage:
        total = usage["total_tokens"]
        if type(total) is not int or total != prompt_tokens + completion_tokens:
            raise ValueError("usage.total_tokens does not match the sum of prompt and completion tokens")

    finish_reason = result.finish_reason
    allowed = ("stop",) if mode == "off" else ("stop", "length")
    if finish_reason not in allowed:
        raise ValueError(f"unexpected finish_reason {finish_reason!r}; expected {', '.join(allowed)}")
    if finish_reason == "length" and completion_tokens != _MAX_NEW_TOKENS:
        raise ValueError("length finish did not reach the requested token budget")
    latency = result.latency_seconds
    if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
        raise ValueError("invalid client latency_seconds")

    record = {
        "content": content,
        "reasoning_content": reasoning,
        "usage": usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "latency_seconds": latency,
        "server_timings": metrics.get("server_timings"),
    }
    # Keep the observed fields intact, and fail rather than write invalid JSON.
    json.dumps(record, allow_nan=False)
    return record


def probe_thinking(backend, generation):
    """Run OFF/ON at the same greedy settings and restore the run's generation.

    OFF must finish normally with final content and without reasoning. ON
    must expose reasoning, but need not yield a final answer within the budget.
    The output records behavior, not answer correctness or model identity.
    """
    report = {"prompt": _PROMPT, "max_new_tokens": _MAX_NEW_TOKENS, "seed": generation.seed}
    try:
        for label, mode in (("off", "disabled"), ("on", "enabled")):
            try:
                settings = replace(
                    generation, max_new_tokens=_MAX_NEW_TOKENS, thinking_mode=mode,
                    temperature=0.0, do_sample=False, top_p=1.0, top_k=0,
                )
                backend.configure_generation(settings)
                result = backend.generate(_PROMPT, max_new_tokens=_MAX_NEW_TOKENS)
                report[label] = _response_record(result, label)
            except Exception as exc:
                raise RuntimeError(f"Thinking probe {label.upper()} failed: {exc}") from exc
    finally:
        try:
            backend.configure_generation(generation)
        except Exception as exc:
            raise RuntimeError(f"Thinking probe could not restore generation settings: {exc}") from exc
    return report
