"""Shared evaluation protocol: prompt rendering, generation budget, grading policy.

One object describes everything that must be identical for two model runs to be
comparable. It is JSON-safe and its digest goes into every result record.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from efficient_llm.core.benchmark import config_hash, sha256_json
from efficient_llm.evaluation.answers import AnswerPolicy

EVAL_SCHEMA_VERSION = 1
DEFAULT_MAX_NEW_TOKENS = 512

# Prompt rules are part of the measurement: changing one changes the result.
PROMPT_RULES = {
    "gsm8k": {
        "template": "{question}\nPlease solve step by step and end with \"#### <number>\".",
        "rule": "Verified legacy GSM8K prompt (identical to common.math_prompt).",
    },
    "svamp": {
        "template": "{question}\nPlease solve step by step and end with \"#### <number>\".",
        "rule": "SVAMP reuses the GSM8K answer format so the numeric checker applies; answers are single numbers.",
    },
    "math": {
        "template": "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
        "rule": "MATH: final answer must be inside \\boxed{}; the last boxed group is graded.",
    },
    "arc_challenge": {
        "template": (
            "{question}\n\n{choices}\n\nAnswer the question with just the letter of the correct option."
        ),
        "rule": "ARC: options are rendered as 'A. text' lines and exactly one letter is expected.",
    },
}

THINKING_MODES = ("disabled", "enabled", "unspecified")


@dataclass(frozen=True)
class GenerationSettings:
    """Declared generation parameters; a backend that ignores one must say so."""

    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    temperature: float = 0.0
    do_sample: bool = False
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 3407
    thinking_mode: str = "disabled"

    def __post_init__(self):
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if self.thinking_mode not in THINKING_MODES:
            raise ValueError(f"thinking_mode must be one of {THINKING_MODES}")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.temperature != 0.0 and not self.do_sample:
            raise ValueError("a non-zero temperature requires do_sample=True; otherwise decoding is greedy")
        if self.do_sample and self.temperature == 0.0:
            raise ValueError("do_sample=True with temperature 0 is ambiguous; use greedy (do_sample=False)")

    def as_dict(self) -> dict:
        return {"max_new_tokens": self.max_new_tokens, "temperature": self.temperature,
                "do_sample": self.do_sample, "top_p": self.top_p, "top_k": self.top_k,
                "seed": self.seed, "thinking_mode": self.thinking_mode,
                "decoding": "greedy" if not self.do_sample else "sampled"}

    @property
    def sha256(self) -> str:
        return sha256_json(self.as_dict())


@dataclass(frozen=True)
class EvaluationProtocol:
    """Everything that must match for two runs to be comparable."""

    tasks: tuple
    generation: GenerationSettings
    answer_policy: AnswerPolicy = field(default_factory=AnswerPolicy)
    split: str = "test"
    schema_version: int = EVAL_SCHEMA_VERSION

    def __post_init__(self):
        if not self.tasks:
            raise ValueError("an evaluation protocol needs at least one task")
        for task in self.tasks:
            if task not in PROMPT_RULES:
                raise ValueError(f"unknown evaluation task {task!r}; expected one of {sorted(PROMPT_RULES)}")
        if type(self.schema_version) is not int:
            raise ValueError("schema_version must be an integer")

    def render_prompt(self, task: str, question: str, choices: Optional[Mapping] = None) -> str:
        """Render the single, recorded prompt for one sample."""
        rule = PROMPT_RULES.get(task)
        if rule is None:
            raise ValueError(f"unknown evaluation task {task!r}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a nonempty string")
        rendered_choices = format_choices(choices) if task == "arc_challenge" else ""
        return rule["template"].format(question=question.strip(), choices=rendered_choices)

    def prompt_rule(self, task: str) -> dict:
        return dict(PROMPT_RULES[task])

    def as_dict(self) -> dict:
        return {"schema_version": self.schema_version, "tasks": list(self.tasks),
                "split": self.split, "generation": self.generation.as_dict(),
                "answer_policy": self.answer_policy.as_dict(),
                "prompt_rules": {task: self.prompt_rule(task) for task in self.tasks}}

    @property
    def sha256(self) -> str:
        return config_hash(self.as_dict())


def format_choices(choices) -> str:
    """Render ARC-style choices as 'A. text' lines, deterministically."""
    if not isinstance(choices, Mapping):
        raise ValueError("choices must be a mapping with 'label' and 'text'")
    labels, texts = choices.get("label"), choices.get("text")
    if not isinstance(labels, (list, tuple)) or not isinstance(texts, (list, tuple)):
        raise ValueError("choices must contain 'label' and 'text' lists")
    if len(labels) != len(texts) or len(labels) < 2:
        raise ValueError("choices must have matching label/text lists of length >= 2")
    lines = []
    for label, text in zip(labels, texts):
        if not isinstance(label, str) or len(label) != 1:
            raise ValueError(f"choice label {label!r} must be a single letter")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"choice {label} has empty text")
        lines.append(f"{label.upper()}. {text.strip()}")
    return "\n".join(lines)


def protocol_from_config(protocol, *, tiers: Optional[tuple] = None, max_new_tokens: Optional[int] = None,
                         tasks: Optional[tuple] = None, thinking_mode: Optional[str] = None) -> EvaluationProtocol:
    """Build an EvaluationProtocol from a BenchmarkProtocol's declared settings."""
    generation = dict(protocol.generation or {})
    settings = GenerationSettings(
        max_new_tokens=max_new_tokens if max_new_tokens is not None
        else int(generation.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS),
        temperature=float(generation.get("temperature", 0.0)),
        do_sample=bool(generation.get("do_sample", False)),
        top_p=float(generation.get("top_p", 1.0)),
        top_k=int(generation.get("top_k", 0)),
        seed=int(generation.get("seed", protocol.seed)),
        thinking_mode=thinking_mode or ("disabled" if generation.get("enable_thinking") is False else "unspecified"),
    )
    chosen_tiers = tuple(tiers or ())
    splits = []
    for tier in chosen_tiers:
        for split in protocol.tier(tier).splits:
            if split not in splits:
                splits.append(split)
    if len(splits) != 1:
        # A single run reports one split; mixing splits in one accuracy is forbidden.
        raise ValueError(
            f"a run must target exactly one split, got {splits}; the four accuracies are never merged "
            "and train/dev/test rows are never mixed into one percentage"
        )
    return EvaluationProtocol(tasks=tuple(tasks or protocol.dataset_names),
                              generation=settings, split=splits[0])
