"""Shared offline test doubles: mock backend, scripted clock, row builders."""
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ScriptedClock:
    """Deterministic perf_counter replacement; never patches the stdlib module."""

    def __init__(self, durations):
        self.durations = list(durations)
        self.current = 100.0
        self.calls = 0

    def __call__(self):
        if self.calls % 2 == 0:
            start = self.current
            self.calls += 1
            return start
        duration = self.durations[(self.calls // 2) % len(self.durations)]
        self.current += duration + 1
        self.calls += 1
        return self.current - 1


class MockBackend:
    """Deterministic offline backend: answers come from a queue or a callable.

    Every call is recorded so a test can assert the exact prompt ordering.
    """

    def __init__(self, answers=None, *, tokens=4, prompt_tokens=12, latency=0.25,
                 reason="stop", failure=None, metadata=None):
        self.answers = list(answers or [])
        self.tokens = tokens
        self.prompt_tokens = prompt_tokens
        self.latency = latency
        self.reason = reason
        self.failure = failure
        self._metadata = metadata if metadata is not None else {"backend": "mock", "note": "offline test double"}
        self.calls = []

    def generate(self, prompt, max_new_tokens=256):
        self.calls.append({"prompt": prompt, "max_new_tokens": max_new_tokens})
        if self.failure is not None:
            raise self.failure
        text = self.answers[len(self.calls) - 1] if len(self.calls) <= len(self.answers) else ""
        if callable(text):
            text = text(prompt)
        tokens = self.tokens(prompt) if callable(self.tokens) else self.tokens
        return SimpleNamespace(text=text, prompt_tokens=self.prompt_tokens, generated_tokens=tokens,
                               latency_seconds=self.latency, finish_reason=self.reason,
                               backend_metrics={"mock": True})

    def metadata(self):
        return dict(self._metadata)


def gsm8k_row(sample_id=0, answer="#### 2"):
    return {"sample_id": sample_id, "question": f"Question {sample_id}?", "answer": answer}


def math_row(sample_id=0, answer=r"The answer is $\boxed{5}$", subject="Algebra", level="Level 1"):
    return {"sample_id": sample_id, "question": f"Math {sample_id}?", "answer": answer,
            "type": subject, "level": level}


def svamp_row(sample_id=0, answer="7"):
    return {"sample_id": sample_id, "question": f"SVAMP {sample_id}?", "answer": answer}


def arc_row(sample_id=0, answer="B", labels=("A", "B", "C"), texts=("wrong", "right", "other")):
    return {"sample_id": sample_id, "question": f"ARC {sample_id}?",
            "choices": {"label": list(labels), "text": list(texts)}, "answer": answer}
