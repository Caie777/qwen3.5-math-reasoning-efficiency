# Benchmark Protocol V1

> **状态（2026-11-18）：本文件描述的是 V1，已被 V1.1 取代。**
> V1.1 的三处修正见 [README §3](../README.md#3-benchmark-protocol-v11)：SVAMP 改用官方
> Train/Test 划分（test = 官方 300，Full 总量 3291）、MATH-500 拥有独立 repo/revision/SHA256、
> 统一 `max_new_tokens=512`。V1 的清单仍在 `data/manifests/benchmark_protocol_v1/` 作为历史保留。
> 下文凡出现 `saramp 872`、`3863`、`not_generated` 的地方，均以 V1.1 为准。


> **Status: the protocol is DEFINED; the real-data split manifests are NOT GENERATED.**
> No real benchmark number exists in this repository yet. Everything the CLI can print
> today is either a protocol *target* (a declared sample count) or a *fixture self-check*
> on hand-written synthetic rows. Read §7 before quoting any number.

This document specifies how a benchmark result is produced, recorded and compared for the
three model routes (`qwen35-0.8b` Transformers, `qwen35-4b` llama.cpp/GGUF, `qwen35-9b`
disabled). It is deliberately strict about what counts as evidence.

---

## 1. Four benchmarks, four accuracies, never one score

| benchmark | task type | answer checking | reported as |
|---|---|---|---|
| GSM8K | grade-school arithmetic word problems | exact Decimal numeric equality | `gsm8k.accuracy` |
| MATH (test = MATH-500) | competition mathematics | mathematical-expression equivalence | `math.accuracy` |
| SVAMP | simple arithmetic word problems | exact Decimal numeric equality | `svamp.accuracy` |
| ARC-Challenge | science multiple choice | deterministic letter scoring | `arc_challenge.accuracy` |

Every record carries `aggregate_accuracy: null` and an `aggregate_note`.
`efficient_llm.core.experiment.validate_run_record` raises if a record carries a non-null
aggregate, and `efficient_llm.evaluation.report` exposes no function that averages tasks.
A "four-benchmark average" is not a number this framework can produce by accident.

## 2. Split composition (V1)

| dataset | train | dev | test |
|---|---|---|---|
| GSM8K | 256 from `main/train` | 128 more from `main/train` | official `main/test`, all 1319 |
| MATH | 256 from `hendrycks_math/train`, stratified by `type` × `level` | 128 more from train | MATH-500 (500) |
| SVAMP | — (no training pool) | fixed 128 of the 1000 rows | remaining 872 |
| ARC-Challenge | — (not yet) | 128 of official `validation` | official `test`, all 1172 |

Declared in [`configs/benchmark/v1.json`](../configs/benchmark/v1.json); loaded and
validated by `efficient_llm.core.benchmark.load_protocol`.

Every config file also carries a `split_policy` block whose `version` is
`"benchmark-protocol-v1"`; the loader refuses a config that omits it or pins a different
version, so a split policy can never silently drift:

```json
"split_policy": {
  "version": "benchmark-protocol-v1",
  "stable_sample_ids": true,
  "pinned_dataset_revision_required": true,
  "train_dev_disjoint": true,
  "re_randomise_between_runs": false,
  "stratify_math_by": ["type", "level"],
  "calibration_source": "training_pool_only"
}
```

### Provenance statements that every report repeats

* **MATH-500 ⊆ MATH test.** MATH-500 is a curated, published subset of the MATH test
  problems and is itself widely reported. It is *not* a blind holdout.
* **SVAMP dev ⊂ SVAMP 1000.** The dev-128 is inside the same 1000 rows, so a "SVAMP 1000"
  figure overlaps dev and is flagged `overlaps_dev: true` on the SVAMP test split plan.
* **GSM8K test is historically used.** This project has already reported GSM8K test
  numbers, so the split is `blind: false, historical_use: true`.
* **ARC-Challenge test** is the official 1172-row test split (`historical_use: true`;
  many public models trained on ARC-train/validation, so it is not blind either).

### Tiers

| tier | rows per benchmark | total | config |
|---|---|---|---|
| Smoke | 6 | 24 | `configs/benchmark/smoke.json` |
| Standard V1 | 128 | 512 | `configs/benchmark/standard_v1.json` |
| Full | 1319 / 500 / 872 / 1172 | 3863 | `configs/benchmark/full.json` |

### Calibration pool (`CALIBRATION_V1`)

`configs/benchmark/calibration_v1.json` adds a calibration split that is carved **only**
from the training pool (GSM8K 128, MATH 32). It has its own version
(`calibration-pool-v1`), its own sample list and its own provenance block, and it is
adjacent to — never part of — train/dev/test. The quantization route imports:

```python
from efficient_llm.data import build_calibration_pool, calibration_status

pool = build_calibration_pool(dataset="gsm8k", train_rows=rows, size=128, seed=3407,
                              exclude_ids=published_train_and_dev_ids)
pool.sample_ids        # tuple[str, ...]  the calibration set (upstream row indices)
pool.provenance()      # JSON-safe block for the quantization result record
```

SVAMP and ARC-Challenge declare no training pool, therefore no calibration split exists
for them — the loader refuses rather than reaching into dev/test.

## 3. Determinism contract

* **Seed**: `3407`, pinned in the config (`seed`), never taken from the clock.
* **Pinned dataset revision**: every `DatasetSpec.revision` must be a tag or commit. A
  floating ref (`main`, `master`, `HEAD`, `latest`) is rejected at load time.
* **Stable sample IDs**: the upstream row index within the pinned upstream split, as a
  string. Documented in `efficient_llm.data.manifest.SAMPLE_ID_RULE`.
* **Re-derivable manifest**: `build_split_manifest` records the dataset identity, seed,
  selection rule, ordered sample list and a `content_sha256`. Re-running the same
  generator reproduces the same bytes, and `validate_manifest` re-checks the digest.
* **Never re-randomised**: `selection_seed(...)` derives the RNG seed from
  `sha256` of the explicit identity, so a permutation is a pure function of
  (dataset, split, seed). Growing a later request can only append; see
  `tests/evaluation/test_selection.py`.
* **train/dev disjointness**: enforced by construction (`carve_pool` hands out
  prefix-contiguous slices in the declared order train → dev → calibration) *and*
  checked afterwards (`disjoint()`), plus `assert_manifest_disjoint` for on-disk
  manifests.
* **Stratification**: MATH train/dev are `stratified_sample` over `type` × `level` with
  sorted strata and round-robin drawing, so every stratum appears before any repeats.

## 4. What every result record contains

Produced by `efficient_llm.core.experiment.build_run_record`, validated by
`validate_run_record` before it is written (`REQUIRED_RECORD_FIELDS`):

| requirement | field |
|---|---|
| dataset name + version + sample IDs | `data.<task>.{dataset, revision, split, sample_ids, manifest_sha256}` |
| model version / path identifier | `model.{model_id, route, backend, model_path, adapter_path, revision, quantization, artifact_sha256, identity_verified}` |
| inference backend + version | `backend.{name, version, server_version, transport, metadata}` |
| thinking mode | `generation.thinking_mode` (`disabled` / `enabled` / `unspecified`) |
| generation params | `generation.{temperature, do_sample, top_p, top_k, seed, decoding}` |
| max token budget | `max_token_budget` (= `generation.max_new_tokens`) |
| accuracy | `results.<task>.accuracy` (four separate values) |
| completion rate | `results.<task>.completion.rate` |
| truncation rate | `results.<task>.truncation.rate` |
| per-sample generation record + error type | `per_task.<task>.samples[*]` (`text`, `prediction`, `correct`, `grading`, `generated_tokens`, `finish_reason`, `limit_hit`, `error_type`, `error`) |
| experiment time | `experiment_time` (ISO-8601, UTC) |
| hardware/software environment | `environment` (`python`, `platform`, `cpu_count_logical`, package versions, `gpu: null`, memory) |
| result file + config hash | `result_file`, `config_sha256`, `run_id` |

### Error taxonomy

`error_type` is one of `backend_error`, `grading_error`, `empty_generation`, or `null`.
A failed call is recorded as a failure with `correct: null` — it is never a zero-latency
success and never silently dropped. `results.<task>.failed_samples` counts them and the
record `status` becomes `completed_with_errors`.

## 5. Answer checking is per task, and it states its own fidelity

`efficient_llm/evaluation/answers.py`:

* **GSM8K / SVAMP — `numeric_decimal`.** Reuses the already-verified extraction protocol
  from `efficient_llm.evaluation.legacy_gsm8k` (Decimal, never float; `#### n`, boxed
  numbers, `a/b`, `\frac{a}{b}`). Fidelity `exact`.
* **MATH — expression equivalence.** Preference order:
  1. `sympy_symbolic` (`sympy` importable) → `sympy.simplify(reference - prediction) == 0`,
     fidelity `exact`;
  2. `stdlib_rational` (no sympy) → exact `fractions.Fraction` arithmetic over
     `+ - * / ^` and integer/perfect-square roots, fidelity `exact`;
  3. otherwise → method `unparsable`, fidelity `low`, `correct: false`.
  String comparison is used **only** when a caller explicitly opts in with
  `math_degraded_policy="normalized_string"`, and the verdict then records
  `method: normalized_string, fidelity: low`.
* **ARC-Challenge — `mc_letter`.** Deterministic letter extraction ("the answer is X",
  `(X)`, a lone letter). Two different candidate letters → `None` (no guess). Option-text
  matching exists only behind `arc_text_fallback=True` and is recorded as a secondary
  criterion.

Every sample carries `grading.method` / `grading.fidelity`, and the per-task block carries
`checking.methods` plus the full `checking.policy`, so a degraded checker is visible.

**Environment reality** (measured, not assumed): `/usr/bin/python3` has no `sympy`, so a
run under it reports `math_checker.method = "stdlib_rational"`; the `.venv-tara`
interpreter has `sympy 1.14.0` and reports `"sympy_symbolic"`. A MATH accuracy produced by
these two interpreters is therefore **not** directly interchangeable for irrational
answers, and the record says which one produced it.

## 6. Performance measurement (`efficient_llm/inference/perf.py`)

Ported from the three retired root scripts — semantics preserved:

| source | carried over |
|---|---|
| `benchmark_transformers.py` | fixed cases with explicit budgets; one warmup excluded from all summaries; end-to-end latency = tokenize+generate+decode, model loading reported separately |
| `benchmark_vllm.py` | non-streaming full-response wall time; per-request and group `output_tokens_per_second`; token counts from HTTP `usage` only; optional process-tree RSS sampling with the sum-RSS caveat; failures recorded as failures |
| `benchmark_inference_optimization.py` | server-native timings kept verbatim under `native` and explicitly **not** cross-backend comparable; resource stats carry scope + caveats (sampling interval, shared-page double counting, missed peaks) |

Statistic: **nearest-rank p95** = `sorted[ceil(0.95·n) − 1]`, no interpolation (matches
the legacy `efficient_llm.evaluation.benchmark`).

### Unmeasurable → `None`, always with a reason

| metric | why it is `None` |
|---|---|
| `ttft_seconds` | the client is non-streaming; there is no first-token timestamp |
| `tpot_seconds` | no per-token timing exists in a non-streaming response |
| `itl_seconds` | no inter-token timing exists |
| `gpu_memory_bytes` | CPU-only routes |
| `power_watts` | no power meter is attached |
| `peak_rss_bytes` | only when RSS was not sampled for that run |
| `total_generated_tokens` / `generated_tokens_per_second` | `None` as soon as **any** sample lacks a measured token count — never inferred from text length |
| `completion.rate` / `truncation.rate` | `None` with a `reason` when token counts or `finish_reason` are missing |

Server memory is never approximated by the client's RSS.

## 7. Real data status (verified offline, 2026-11-18)

`python -m efficient_llm.cli benchmark-manifest` reports, per split:
`generated` | `not_generated` | `available` (also surfaced in
`configs/benchmark/v1.json` under `"manifest_status"`, reconciled against the on-disk
manifest for each split).

Current reality — every split is **`not_generated`**:

| dataset | reason |
|---|---|
| GSM8K / MATH / SVAMP / ARC-Challenge | no local copy under `data/local/`, and the HuggingFace cache contains no dataset (only the 0.8B model snapshot); the harness refuses to download |

What *does* exist: six hand-written synthetic rows per benchmark under
`data/fixtures/<task>/smoke.json`, used exclusively by
`benchmark-run --fixtures` (status `fixture_selfcheck`). A fixture run says nothing about
model quality.

To generate real manifests (deliberate, operator-initiated, network required):

```bash
# the harness itself never downloads; this is the documented manual path
export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
python - <<'PY'
# example: GSM8K train — resolve the pinned revision first, then generate
from efficient_llm.core.benchmark import load_protocol, carve_pool
from efficient_llm.data.loaders import load_upstream_rows
from efficient_llm.data.manifest import build_split_manifest, write_manifest
protocol = load_protocol()
spec = protocol.datasets["gsm8k"]
rows = load_upstream_rows(spec, "train", allow_network=True)
slices = train_dev = carve_pool(len(rows), {"train": 256, "dev": 128}, protocol.seed, dataset="gsm8k")
write_manifest(protocol.manifest_path("gsm8k", "train"),
               build_split_manifest(dataset="gsm8k", split="train",
                                    dataset_identity=spec.identity(), seed=protocol.seed,
                                    selection_rule={"method": "seeded_sample"},
                                    samples=slices["train"], upstream_row_count=len(rows)))
PY
```

After that, `manifest_status` in `configs/benchmark/v1.json` must be updated from
`not_generated` to `generated` for the affected splits — the CLI reports on-disk reality,
and the config's own status field is reconciled against the manifest file at read time
(`describe_split` reports both `status` and `manifest_present`).

## 8. CLI

For the available 4B CPU route, first follow the [environment and server setup](<EFFICIENT_LAB.md>). The default `v1.json` selects V1.1. This example intentionally runs only Smoke:

```bash
# Machine-readable manifest inventory; no model requests.
.venv-cpu/bin/python -m efficient_llm.cli benchmark-manifest

# Real model against six frozen dev samples per task (24 total, wiring check only).
.venv-cpu/bin/python -m efficient_llm.cli benchmark-run --model qwen35-4b \
  --local-config configs/local.json --tier smoke \
  --resume outputs/lab/4b-smoke-journal --output outputs/lab/4b-v1_1-smoke.json
```

Unfrozen data is refused. `--fixtures` is an explicit synthetic-data check; it does not mock the selected model backend. `--config` (alias `--protocol`) can select a different protocol configuration. `--resume` checks the run identity and the recorded sample prompts before reusing journal entries. Output files are never overwritten. See the [actual CPU validation](<CPU_4B_VALIDATION_20261118.md>) for results and measurement boundaries.

## 9. Module map

| module | responsibility |
|---|---|
| `efficient_llm/core/benchmark.py` | protocol dataclasses, strict config loader, `TaskAdapter` base + registry, deterministic selection, manifest report |
| `efficient_llm/core/experiment.py` | unified run record, config hash, comparability check |
| `efficient_llm/data/{manifest,loaders}.py` | split manifests, offline loaders, `CalibrationPool` |
| `efficient_llm/evaluation/{answers,protocol,report}.py` | per-task checking, shared prompt/generation protocol, result assembly |
| `efficient_llm/evaluation/tasks/{gsm8k,math,svamp,arc}.py` | one adapter per benchmark |
| `efficient_llm/evaluation/legacy_api.py` | the previously verified GSM8K evaluation API (re-exported by the package) |
| `efficient_llm/inference/perf.py` | latency/throughput/RSS measurement, `None` when unmeasurable |
| `efficient_llm/backends.py` | generation adapters (unchanged; the only place that touches model libraries, lazily) |

All of the above import under plain `/usr/bin/python3` with **no** torch, numpy, sympy or
`datasets`; those are optional and imported lazily at use sites.

## 10. Tests

```bash
# new V1 suite (offline, fixtures + mock backends only)
/usr/bin/python3 -m unittest discover -s tests/evaluation -t .

# previously verified lab suite (unchanged behaviour)
/usr/bin/python3 -m unittest discover -s tests -p 'test_lab_*.py'
```

Determinism, disjointness, stratification, per-task checking fidelity, the
`None`-when-unmeasured rules, the four-separate-accuracies rule and the CLI contract are
all covered by `tests/evaluation/`.
