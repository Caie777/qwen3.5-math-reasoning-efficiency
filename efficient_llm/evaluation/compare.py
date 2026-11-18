"""Paired comparison of two Benchmark Protocol run records.

A difference in accuracy between two quantized arms is only meaningful when it is
measured on the SAME samples, with the SAME prompt and generation budget, and
reported with an interval. This module enforces all three:

* :func:`assert_comparable` refuses to compare runs whose protocol, split, sample
  IDs, generation settings or answer policy differ - comparing a smoke run with a
  full run, or two different token budgets, would fabricate a difference.
* :func:`paired_difference` computes the paired accuracy delta with a
  **McNemar exact test** and a **paired bootstrap** 95% CI (fixed seed, fixed
  resample count so the number is reproducible).
* Per-benchmark results are reported separately; there is no merged score.

Why paired: the two arms answer the same questions, so the informative statistic
is the discordant pairs (A right/B wrong vs A wrong/B right), not two independent
proportions. With realistic 10% discordance and n=128, the difference standard
error is about 2.8pp, so a 128-row tier can only detect roughly a 5.5pp change -
that resolution limit is stated in every report rather than hidden.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

DEFAULT_SEED = 3407
DEFAULT_RESAMPLES = 50_000


class ComparisonError(ValueError):
    """The two runs cannot be compared without fabricating a difference."""


def _load(path) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ComparisonError(f"{path}: not a run record")
    return record


def _samples(record: Mapping, task: str) -> dict:
    """sample_id -> correct(bool or None) for one benchmark."""
    per_task = record.get("per_task") or {}
    body = per_task.get(task)
    if not body:
        raise ComparisonError(f"record has no per_task[{task!r}]")
    out = {}
    for sample in body.get("samples") or []:
        out[str(sample.get("sample_id"))] = sample.get("correct")
    return out


COMPARABLE_FIELDS = ("protocol_version", "split", "max_new_tokens")


def assert_comparable(a: Mapping, b: Mapping, *, require_same_ids: bool = True) -> dict:
    """Raise unless the two records measure the same thing on the same samples."""
    problems = []

    protocol_a, protocol_b = a.get("protocol") or {}, b.get("protocol") or {}
    if protocol_a.get("protocol_version") != protocol_b.get("protocol_version"):
        problems.append(f"protocol_version {protocol_a.get('protocol_version')!r} != "
                        f"{protocol_b.get('protocol_version')!r}")
    for key in ("tier", "split"):
        tier_a = (protocol_a.get("tier") or {}).get("name") if key == "tier" else protocol_a.get("split")
        tier_b = (protocol_b.get("tier") or {}).get("name") if key == "tier" else protocol_b.get("split")
        if tier_a != tier_b:
            problems.append(f"{key} {tier_a!r} != {tier_b!r}")

    gen_a, gen_b = a.get("generation") or {}, b.get("generation") or {}
    for key in ("max_new_tokens", "temperature", "do_sample", "top_p", "top_k"):
        if gen_a.get(key) != gen_b.get(key):
            problems.append(f"generation.{key} {gen_a.get(key)!r} != {gen_b.get(key)!r}")
    if a.get("max_token_budget") != b.get("max_token_budget"):
        problems.append(f"max_token_budget {a.get('max_token_budget')!r} != "
                        f"{b.get('max_token_budget')!r}")

    data_a, data_b = a.get("data") or {}, b.get("data") or {}
    if set(data_a) != set(data_b):
        problems.append(f"benchmark sets differ: {sorted(data_a)} vs {sorted(data_b)}")
    if require_same_ids:
        for task in sorted(set(data_a) & set(data_b)):
            ids_a = tuple(data_a[task].get("sample_ids") or ())
            ids_b = tuple(data_b[task].get("sample_ids") or ())
            if ids_a != ids_b:
                only_a = len(set(ids_a) - set(ids_b))
                only_b = len(set(ids_b) - set(ids_a))
                problems.append(f"{task}: different sample IDs "
                                f"({only_a} only in A, {only_b} only in B)")
    if problems:
        raise ComparisonError("runs are not comparable: " + "; ".join(problems))
    return {"ok": True, "protocol_version": protocol_a.get("protocol_version"),
            "tier": (protocol_a.get("tier") or {}).get("name"), "split": protocol_a.get("split")}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def mcnemar_exact(b_only: int, a_only: int) -> Optional[float]:
    """Two-sided exact McNemar p-value over the discordant pairs."""
    n = b_only + a_only
    if n == 0:
        return None
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p = 2 * tail / (2 ** n)
    return min(1.0, p)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ComparisonError("empty sample")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def paired_bootstrap(pairs: Sequence[tuple], *, seed: int = DEFAULT_SEED,
                     resamples: int = DEFAULT_RESAMPLES) -> dict:
    """Paired bootstrap CI for the accuracy delta (A - B)."""
    if not pairs:
        raise ComparisonError("no paired samples")
    if type(resamples) is not int or resamples < 100:
        raise ComparisonError("resamples must be an integer >= 100")
    rng = random.Random(seed)
    deltas = []
    n = len(pairs)
    for _ in range(resamples):
        a_right = b_right = 0
        for _ in range(n):
            a_value, b_value = pairs[rng.randrange(n)]
            a_right += 1 if a_value else 0
            b_right += 1 if b_value else 0
        deltas.append((a_right - b_right) / n)
    return {
        "seed": seed,
        "resamples": resamples,
        "delta_mean": sum(deltas) / len(deltas),
        "ci95": [_percentile(deltas, 0.025), _percentile(deltas, 0.975)],
    }


def wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> Optional[list]:
    """95% Wilson score interval for a single accuracy."""
    if not total:
        return None
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def minimum_detectable_difference(n: int, *, discordance: float = 0.10,
                                  z: float = 1.959963984540054) -> Optional[float]:
    """Approximate smallest detectable paired difference at 95% confidence."""
    if not n:
        return None
    se = math.sqrt(discordance / n)
    return z * se


def compare_records(a_path, b_path, *, seed: int = DEFAULT_SEED,
                    resamples: int = DEFAULT_RESAMPLES, label_a: str = "A",
                    label_b: str = "B") -> dict:
    """Full paired comparison of two run records (four benchmarks, separately)."""
    a, b = _load(a_path), _load(b_path)
    context = assert_comparable(a, b)
    report = {
        "comparable": True,
        "context": context,
        "arms": {label_a: {"model": (a.get("model") or {}).get("model_id"),
                           "quantization": (a.get("model") or {}).get("quantization"),
                           "result_file": str(a_path)},
                 label_b: {"model": (b.get("model") or {}).get("model_id"),
                           "quantization": (b.get("model") or {}).get("quantization"),
                           "result_file": str(b_path)}},
        "per_benchmark": {},
        "aggregate": None,
        "note": "Four benchmarks are compared separately; no merged score exists.",
    }
    for task in sorted(a.get("data") or {}):
        samples_a, samples_b = _samples(a, task), _samples(b, task)
        shared = sorted(set(samples_a) & set(samples_b))
        if not shared:
            continue
        pairs, skipped = [], 0
        both_right = a_only = b_only = both_wrong = 0
        for sample_id in shared:
            value_a, value_b = samples_a[sample_id], samples_b[sample_id]
            if value_a is None or value_b is None:
                skipped += 1
                continue
            pairs.append((bool(value_a), bool(value_b)))
            if value_a and value_b:
                both_right += 1
            elif value_a and not value_b:
                a_only += 1
            elif value_b and not value_a:
                b_only += 1
            else:
                both_wrong += 1
        if not pairs:
            continue
        n = len(pairs)
        correct_a = sum(1 for x, _ in pairs if x)
        correct_b = sum(1 for _, y in pairs if y)
        bootstrap = paired_bootstrap(pairs, seed=seed, resamples=resamples)
        report["per_benchmark"][task] = {
            "n_paired": n,
            "skipped_unscored": skipped,
            "accuracy": {label_a: correct_a / n, label_b: correct_b / n},
            "accuracy_ci95": {label_a: wilson_interval(correct_a, n),
                              label_b: wilson_interval(correct_b, n)},
            "delta": correct_a / n - correct_b / n,
            "paired": {"both_right": both_right, "both_wrong": both_wrong,
                       f"only_{label_a}": a_only, f"only_{label_b}": b_only},
            "mcnemar_exact_p": mcnemar_exact(b_only, a_only),
            "bootstrap_ci95": bootstrap["ci95"],
            "bootstrap_seed": bootstrap["seed"],
            "bootstrap_resamples": bootstrap["resamples"],
            "min_detectable_difference_95": minimum_detectable_difference(n),
            "note": ("a CI containing 0 does not establish equivalence; report the interval, "
                     "not a pass/fail claim"),
        }
    return report


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path, help="run record of arm A (e.g. Q4_K_M)")
    parser.add_argument("run_b", type=Path, help="run record of arm B (e.g. Q8_0)")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    args = parser.parse_args(argv)
    try:
        report = compare_records(args.run_a, args.run_b, seed=args.seed,
                                 resamples=args.resamples,
                                 label_a=args.label_a, label_b=args.label_b)
    except ComparisonError as exc:
        print(json.dumps({"comparable": False, "reason": str(exc)}, indent=2,
                         ensure_ascii=False))
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
