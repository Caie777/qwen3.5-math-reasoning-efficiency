"""MATH task adapter: mathematical-expression equivalence, never string equality."""
from __future__ import annotations

from typing import Any, Mapping

from efficient_llm.core.benchmark import ProtocolError, TaskAdapter, register_adapter
from efficient_llm.evaluation import answers

TASK = "math"
STRATIFY_FIELDS = ("type", "level")


class MATHAdapter(TaskAdapter):
    name = TASK

    def __init__(self):
        # sample ids whose reference had no \boxed{} (recorded, never repaired silently)
        self._bare = set()

    def validate_row(self, row: Mapping, index: int = 0) -> tuple:
        sample_id = row.get("sample_id")
        if isinstance(sample_id, bool) or not isinstance(sample_id, (int, str)):
            raise ProtocolError(f"math row {index}: sample_id must be an integer or nonempty string")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError(f"math row {index}: question must be a nonempty string")
        raw = row.get("answer") or ""
        reference = answers.extract_math_ground_truth(raw)
        if reference is None or not str(reference).strip():
            # A MATH solution without \boxed{} is not silently repaired: the whole
            # (stripped) answer becomes the reference and the row is marked
            # `bare_answer` in its metadata so the run record shows it.
            if not isinstance(raw, str) or not raw.strip():
                raise ProtocolError(f"math row {index}: empty reference answer")
            reference = answers.strip_latex_wrappers(raw)
            if not reference:
                raise ProtocolError(f"math row {index}: no usable reference answer")
            self._bare.add(str(sample_id))
        return str(sample_id), question, reference

    def extract_reference(self, row: Mapping) -> Any:
        return answers.extract_math_ground_truth(row.get("answer") or "")

    def grade(self, reference: Any, generation: str, policy, row: Mapping = None) -> dict:
        prediction = answers.extract_math_prediction(generation or "")
        verdict = answers.math_equal(str(reference), prediction,
                                     degraded_policy=policy.math_degraded_policy)
        return verdict.as_dict()

    def sample_meta(self, row: Mapping) -> dict:
        """Stratification fields, copied verbatim when present."""
        meta = {key: row[key] for key in STRATIFY_FIELDS
                if isinstance(row.get(key), str) and row[key]}
        if str(row.get("sample_id")) in getattr(self, "_bare", set()):
            meta["reference_form"] = "bare_answer_without_boxed"
        return meta


ADAPTER = MATHAdapter()
register_adapter(TASK, type(ADAPTER))
