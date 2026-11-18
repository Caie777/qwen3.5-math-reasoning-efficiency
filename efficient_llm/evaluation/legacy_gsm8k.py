#!/usr/bin/env python3
"""Evaluate the same seeded GSM8K test subset with a base model or a LoRA.

Only main() imports common, so answer extraction and its stdlib tests do not
need torch, transformers, datasets, model weights, or network access.

Extraction contract (not a mathematical-expression evaluator):
* Ground truth: first numeric value after the last ``####``; no fallback.
* Prediction: first valid number after the last ``####``; otherwise the last
  numeric \\boxed{...}; otherwise the last numeric value in the entire output.
* Numbers support optional signs (including Unicode minus), properly grouped
  thousands commas, decimals, a/b and LaTeX \\frac{a}{b}. No percentage scaling,
  unit conversion, scientific notation, mixed numbers, or expression solving.
* Canonical values use Decimal, never float. Division uses 50 significant
  digits, ROUND_HALF_EVEN. Trailing fractional zeros and signed zero disappear.
  Invalid numbers and division by zero produce None, never a correct answer.

Existing output files are refused: there is deliberately no resume/append mode.
A failed run leaves flushed JSONL rows for inspection; use a new output prefix
for a fresh run, rather than mixing configurations or counting rows twice.
"""

from __future__ import annotations

import argparse
import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import json
from pathlib import Path
import re
from typing import Sequence


_UNSIGNED = r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_SCALAR = rf"[+-]?{_UNSIGNED}"
_SLASH_FRACTION = rf"{_SCALAR}\s*/\s*{_SCALAR}"
_LATEX_FRACTION = rf"[+-]?\\frac\s*\{{\s*{_SCALAR}\s*\}}\s*\{{\s*{_SCALAR}\s*\}}"
_VALUE = rf"(?:{_LATEX_FRACTION}|{_SLASH_FRACTION}|{_SCALAR})"
_NUMBER_RE = re.compile(rf"(?<![\w.]){_VALUE}(?!\w|\.\d)")
_SCALAR_RE = re.compile(rf"{_SCALAR}\Z")
_LATEX_RE = re.compile(
    rf"(?P<sign>[+-]?)\\frac\s*\{{\s*(?P<num>{_SCALAR})\s*\}}"
    rf"\s*\{{\s*(?P<den>{_SCALAR})\s*\}}\Z"
)
_BOX_START_RE = re.compile(r"\\boxed\s*\{")

EXTRACTION_RULE = {
    "ground_truth": "First valid numeric value after the last ####; no fallback.",
    "prediction": (
        "First valid numeric value after the last ####; otherwise last boxed "
        "numeric value; otherwise last numeric value in the generated text."
    ),
    "normalization": (
        "Decimal; optional +/- or Unicode minus; grouped thousands commas; "
        "decimals; simple a/b or LaTeX frac fractions. Division: 50 significant "
        "digits, ROUND_HALF_EVEN. Remove trailing decimal zeros and signed zero. "
        "No percent/unit conversion or expression evaluation; invalid/zero "
        "denominator is unparseable. Exact canonical-string equality."
    ),
}
TRUNCATION_RULE = (
    "limit_hit means generated_tokens >= max_new_tokens. possible_truncation uses the same "
    "conservative proxy: the common.generate interface does not expose EOS/stop "
    "reason, so a limit hit is not proof that the answer was cut off."
)


def _clean(text: str) -> str:
    return text.replace("\N{MINUS SIGN}", "-")


def normalize_number(value: str) -> str | None:
    """Return a canonical Decimal string, or None for an unsupported value."""
    value = _clean(value).strip()
    latex = _LATEX_RE.fullmatch(value)
    try:
        if latex:
            numerator = Decimal(latex["num"].replace(",", ""))
            denominator = Decimal(latex["den"].replace(",", ""))
            if latex["sign"] == "-":
                numerator = numerator.copy_negate()
        elif "/" in value:
            parts = value.split("/")
            if len(parts) != 2 or not all(
                _SCALAR_RE.fullmatch(part.strip()) for part in parts
            ):
                return None
            numerator, denominator = (
                Decimal(part.strip().replace(",", "")) for part in parts
            )
        else:
            if not _SCALAR_RE.fullmatch(value):
                return None
            numerator, denominator = Decimal(value.replace(",", "")), None
        if denominator is not None:
            if denominator == 0:
                return None
            with localcontext() as context:
                context.prec = 50
                context.rounding = ROUND_HALF_EVEN
                number = numerator / denominator
        else:
            number = numerator
        if not number.is_finite():
            return None
        if number == 0:
            return "0"
        result = format(number, "f")
        return result.rstrip("0").rstrip(".") if "." in result else result
    except (InvalidOperation, ArithmeticError):
        return None


def _numbers(text: str) -> list[str]:
    values = []
    for match in _NUMBER_RE.finditer(_clean(text)):
        normalized = normalize_number(match.group())
        if normalized is not None:
            values.append(normalized)
    return values


def _boxed_contents(text: str) -> list[str]:
    """Balanced braces also handle \\boxed{\\frac{1}{2}} without dependencies."""
    boxes = []
    for match in _BOX_START_RE.finditer(text):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    boxes.append(text[start:index])
                    break
    return boxes


def extract_ground_truth(answer: str) -> str | None:
    """Extract the dataset's final #### answer; never grade against reasoning."""
    if "####" not in answer:
        return None
    values = _numbers(answer.rsplit("####", 1)[1])
    return values[0] if values else None


def extract_prediction(text: str) -> str | None:
    """Use last-####, then last numeric box, then last numeric-token priority."""
    if "####" in text:
        values = _numbers(text.rsplit("####", 1)[1])
        if values:
            return values[0]
    for box in reversed(_boxed_contents(text)):
        # A box must contain a single number, not e.g. an unevaluated 2+3.
        value = normalize_number(box)
        if value is not None:
            return value
    values = _numbers(text)
    return values[-1] if values else None


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--output_prefix", default="outputs/evaluation/base_eval")
    parser.add_argument("--samples", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--max_new_tokens", type=positive_int, default=256)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    jsonl_path = Path(f"{args.output_prefix}_{args.samples}.jsonl")
    summary_path = Path(f"{args.output_prefix}_summary.json")
    for path in (jsonl_path, summary_path):
        if path.exists():
            parser.error(f"refusing existing output {path}; resume is unsupported, use a new prefix")

    # Shared helpers own CPU loading, seeded sampling and greedy generation.
    from efficient_llm.core import common  # noqa: E402  (attribute-resolved, so it stays patchable)

    common.configure_runtime(threads=args.threads, seed=args.seed)
    dataset = common.gsm8k_subset("test", args.samples, seed=args.seed)
    if len(dataset) != args.samples:
        raise ValueError(f"requested {args.samples} test samples, got {len(dataset)}")
    samples = []
    seen_ids = set()
    for row in dataset:
        sample_id = int(row["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"duplicate GSM8K sample_id: {sample_id}")
        seen_ids.add(sample_id)
        gt = extract_ground_truth(row["answer"])
        if gt is None:
            raise ValueError(f"invalid GSM8K #### ground truth for sample_id={sample_id}")
        samples.append((sample_id, row["question"], gt))

    model, tokenizer = common.load_model(
        args.model_name_or_path, adapter_path=args.adapter_path
    )
    config = {
        **vars(args),
        "dataset": "openai/gsm8k",
        "dataset_config": "main",
        "split": "test",
        "sample_ids": [row[0] for row in samples],
        "device": "cpu",
        "dtype": "float32",
    }
    correct = output_tokens = limit_hits = 0
    total_generation_seconds = 0.0
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation and refusal above intentionally avoid resume/config-mix.
    with jsonl_path.open("x", encoding="utf-8") as output:
        for index, (sample_id, question, gt) in enumerate(samples, 1):
            prompt = common.math_prompt(question)
            generated = common.generate(
                model, tokenizer, prompt, max_new_tokens=args.max_new_tokens
            )
            text = generated["text"]
            pred = extract_prediction(text)
            is_correct = pred is not None and pred == gt
            generated_tokens = int(generated["generated_tokens"])
            latency_seconds = float(generated["latency_seconds"])
            limit_hit = generated_tokens >= args.max_new_tokens
            record = {
                "sample_id": sample_id,
                "question": question,
                "gt": gt,
                "text": text,
                "pred": pred,
                "correct": is_correct,
                "prompt_tokens": int(generated["prompt_tokens"]),
                "generated_tokens": generated_tokens,
                "latency_seconds": latency_seconds,
                "tokens_per_second": float(generated["tokens_per_second"]),
                "limit_hit": limit_hit,
                "possible_truncation": limit_hit,
            }
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            correct += int(is_correct)
            output_tokens += generated_tokens
            total_generation_seconds += latency_seconds
            limit_hits += int(limit_hit)
            print(
                f"[{index}/{len(samples)}] sample_id={sample_id} "
                f"gt={gt} pred={pred} correct={is_correct} "
                f"latency={latency_seconds:.3f}s tokens={generated_tokens} "
                f"limit_hit={limit_hit} accuracy={correct / index:.4f}",
                flush=True,
            )
    summary = {
        "config": config,
        "prompt_rule": common.math_prompt("{question}"),
        "extraction_rule": EXTRACTION_RULE,
        "correct": correct,
        "total": len(samples),
        "accuracy": correct / len(samples),
        "total_generation_seconds": total_generation_seconds,
        "output_tokens": output_tokens,
        "limit_hit": limit_hits,
        "possible_truncation": limit_hits,
        "truncation_rule": TRUNCATION_RULE,
        "jsonl_path": str(jsonl_path),
    }
    common.write_json(summary_path, summary)
    print(
        f"Saved {jsonl_path} and {summary_path}: {correct}/{len(samples)} "
        f"accuracy={summary['accuracy']:.4f}, limit_hits={limit_hits}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
