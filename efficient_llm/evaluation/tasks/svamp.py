"""SVAMP task adapter: single-number answers, same numeric checker as GSM8K."""
from __future__ import annotations

from typing import Any, Mapping, Optional

from efficient_llm.core.benchmark import ProtocolError, TaskAdapter, register_adapter
from efficient_llm.evaluation import answers

TASK = "svamp"


class SVAMPAdapter(TaskAdapter):
    name = TASK

    def validate_row(self, row: Mapping, index: int = 0) -> tuple:
        sample_id = row.get("sample_id")
        if isinstance(sample_id, bool) or not isinstance(sample_id, (int, str)):
            raise ProtocolError(f"svamp row {index}: sample_id must be an integer or nonempty string")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError(f"svamp row {index}: question must be a nonempty string")
        raw = row.get("answer")
        if not isinstance(raw, str) or not raw.strip():
            raise ProtocolError(f"svamp row {index}: answer must be a nonempty string")
        # SVAMP stores a bare number; accept the GSM8K '#### n' form too so the
        # checker is shared, but never invent a value from other fields.
        reference = answers.extract_gsm8k_ground_truth(raw) or answers.extract_gsm8k_prediction(raw)
        if reference is None:
            raise ProtocolError(f"svamp row {index}: answer {raw!r} is not a parseable number")
        return str(sample_id), question, reference

    def extract_reference(self, row: Mapping) -> Optional[str]:
        raw = row.get("answer")
        if not isinstance(raw, str):
            return None
        return answers.extract_gsm8k_ground_truth(raw) or answers.extract_gsm8k_prediction(raw)

    def grade(self, reference: Any, generation: Optional[str], policy, row: Mapping = None) -> dict:
        prediction = answers.extract_gsm8k_prediction(generation or "")
        verdict = {"correct": answers.numeric_equal(str(reference), prediction),
                   "method": answers.METHOD_NUMERIC, "fidelity": answers.FIDELITY_EXACT,
                   "reference": str(reference), "predicted": prediction}
        verdict["extractor"] = answers.grading_method_for_numeric()
        return verdict

    def sample_meta(self, row: Mapping) -> dict:
        # SVAMP rows carry the underlying problem type in some releases; never invent it.
        return {}


ADAPTER = SVAMPAdapter()
register_adapter(TASK, type(ADAPTER))
