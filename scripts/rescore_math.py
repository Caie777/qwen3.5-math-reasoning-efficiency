"""Offline MATH regrading; write a sidecar, never modify a generation run."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

from efficient_llm.evaluation import answers


def rescore(source: Path) -> dict:
    raw = source.read_bytes()
    run = json.loads(raw)
    math = run["per_task"]["math"]
    rows = math["samples"]
    ids = [row["sample_id"] for row in rows]
    if (not ids or ids != run["data"]["math"]["sample_ids"]
            or len(ids) != len(set(ids)) or len(ids) != math["total"]):
        raise ValueError("MATH sample count or ordered IDs do not match the source run")
    policy = answers.AnswerPolicy(
        math_degraded_policy=run["generation"]["answer_policy"]["math_degraded_policy"])
    samples = []
    for row in rows:
        grading = None
        if row["correct"] is not None:
            if not isinstance(row["text"], str) or not isinstance(row["reference"], str):
                raise ValueError(f"Missing generation or reference for {row['sample_id']}")
            grading = answers.check_math(row["reference"], row["text"], policy)
        samples.append({"sample_id": row["sample_id"], "original_correct": row["correct"],
                        "original_grading": row.get("grading"), "grading": grading,
                        "source_error_type": row.get("error_type")})
    graded = [s for s in samples if s["grading"] is not None]
    old = sum(s["original_correct"] is True for s in graded)
    new = sum(s["grading"]["correct"] is True for s in graded)
    if old != math["correct"] or len(graded) != math["graded"]:
        raise ValueError("Source MATH counts do not match its per-sample verdicts")
    return {
        "schema_version": 1, "kind": "offline_math_rescore",
        "rescored_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"path": str(source), "sha256": hashlib.sha256(raw).hexdigest(),
                   "run_id": run["run_id"], "protocol_version": run["protocol_version"],
                   "max_new_tokens": run["generation"]["max_new_tokens"]},
        "checker": {"answers_py_sha256": hashlib.sha256(Path(answers.__file__).read_bytes()).hexdigest(),
                    "math_verify": version("math-verify"), "sympy": version("sympy"),
                    "policy": policy.as_dict()},
        "summary": {"total": len(rows), "graded": len(graded), "original_correct": old,
                    "rescored_correct": new, "rescored_accuracy": new / len(graded) if graded else None,
                    "changed_correctness_ids": [s["sample_id"] for s in graded
                                                if s["original_correct"] != s["grading"]["correct"]]},
        "samples": samples,
        "note": "MATH grading only; source remains authoritative for text, timings, performance and journals. Previously ungraded rows stay ungraded.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New sidecar JSON; never overwritten")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        record = rescore(args.source)
        payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(record["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
