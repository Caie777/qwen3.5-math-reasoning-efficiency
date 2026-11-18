"""ARC-Challenge task adapter: deterministic multiple-choice scoring."""
from __future__ import annotations

from typing import Any, Mapping

from efficient_llm.core.benchmark import ProtocolError, TaskAdapter, register_adapter
from efficient_llm.evaluation import answers
from efficient_llm.evaluation.protocol import format_choices

TASK = "arc_challenge"


class ARCAdapter(TaskAdapter):
    name = TASK
    requires_choices = True

    def validate_row(self, row: Mapping, index: int = 0) -> tuple:
        sample_id = row.get("sample_id")
        if isinstance(sample_id, bool) or not isinstance(sample_id, (int, str)):
            raise ProtocolError(f"arc row {index}: sample_id must be an integer or nonempty string")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError(f"arc row {index}: question must be a nonempty string")
        choices = row.get("choices")
        try:
            format_choices(choices)
        except ValueError as exc:
            raise ProtocolError(f"arc row {index}: {exc}") from exc
        labels = [str(label).upper() for label in choices["label"]]
        reference = str(row.get("answer") or "").strip().upper()
        if reference not in labels:
            raise ProtocolError(f"arc row {index}: answer {row.get('answer')!r} is not one of {labels}")
        return str(sample_id), question, reference

    def extract_reference(self, row: Mapping) -> Any:
        return str(row.get("answer") or "").strip().upper()

    def grade(self, reference: Any, generation: str, policy, row: Mapping = None) -> dict:
        row = row or {}
        choices = row.get("choices") or {"label": [], "text": []}
        options = self.choice_texts(row) if policy.arc_text_fallback else None
        return answers.mc_correct(str(reference), generation or "", len(choices.get("label") or []),
                                  option_texts=options)

    def sample_meta(self, row: Mapping) -> dict:
        return {}


ADAPTER = ARCAdapter()
register_adapter(TASK, type(ADAPTER))
