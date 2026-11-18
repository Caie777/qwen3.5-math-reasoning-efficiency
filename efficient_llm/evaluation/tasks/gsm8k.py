"""GSM8K task adapter: numeric answers via the verified legacy extraction protocol."""
from __future__ import annotations

from typing import Any, Mapping, Optional

from efficient_llm.core.benchmark import ProtocolError, TaskAdapter, register_adapter
from efficient_llm.evaluation import answers

TASK = "gsm8k"


class GSM8KAdapter(TaskAdapter):
    name = TASK

    def validate_row(self, row: Mapping, index: int = 0) -> tuple:
        sample_id = row.get("sample_id")
        if isinstance(sample_id, bool) or not isinstance(sample_id, (int, str)):
            raise ProtocolError(f"gsm8k row {index}: sample_id must be an integer or nonempty string")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ProtocolError(f"gsm8k row {index}: question must be a nonempty string")
        reference = answers.extract_gsm8k_ground_truth(row.get("answer") or "")
        if reference is None:
            raise ProtocolError(f"gsm8k row {index}: no parseable '#### <number>' ground truth")
        return str(sample_id), question, reference

    def extract_reference(self, row: Mapping) -> Optional[str]:
        return answers.extract_gsm8k_ground_truth(row.get("answer") or "")

    def grade(self, reference: Any, generation: Optional[str], policy, row: Mapping = None) -> dict:
        prediction = answers.extract_gsm8k_prediction(generation or "")
        verdict = {"correct": answers.numeric_equal(str(reference), prediction),
                   "method": answers.METHOD_NUMERIC, "fidelity": answers.FIDELITY_EXACT,
                   "reference": str(reference), "predicted": prediction}
        verdict["extractor"] = answers.grading_method_for_numeric()
        return verdict


ADAPTER = GSM8KAdapter()
register_adapter(TASK, type(ADAPTER))
