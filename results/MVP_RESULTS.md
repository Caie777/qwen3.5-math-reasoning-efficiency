# CPU LoRA / SFT MVP Results

This document summarizes frozen experiments on Qwen3.5-0.8B. Release preparation did not rerun training, evaluation, merging or benchmarks. The JSON files here are curated projections of the historical results, not new measurements. Full logs, generated-answer JSONL, checkpoints and transport metadata are retained in the separate experiment archive, not distributed with this repository.

## Environment and pipeline

Intel i5-12500H, WSL2 Ubuntu 24.04, approximately 7.6 GiB WSL RAM, Python 3.12, CPU-only.
Training and Transformers inference used torch 2.10.0+cpu, Transformers 5.3.0, PEFT 0.18.1 and TRL 0.29.1. vLLM 0.32.0+cpu used a separate environment with torch 2.13.0+cpu and Transformers 5.19.0.

```text
Qwen3.5-0.8B → GSM8K subset → LoRA/SFT → Evaluation → Merge
             → Transformers inference → vLLM HTTP serving
```

[Model/data provenance](<provenance.json>) records the downloaded model and dataset revisions and the historical training-manifest hashes. Weights and the manifests' full text are not bundled.

## Training configuration

- Model: Qwen3.5-0.8B text causal LM, float32 CPU training.
- Seed: 3407; GSM8K train subset: 256 examples.
- Max sequence length: 384; batch size 1; accumulation 4; learning rate 2e-4.
- AdamW, constant scheduler, no warmup, gradient checkpointing; no packing.
- Full-sequence causal-LM loss, including question and answer; padding labels=-100.
- LoRA r=8, alpha=16, dropout=0.05, bias=none.
- Base parameters: 752,393,024; including adapters: 755,587,904.
- Trainable parameters: **3,194,880 / 0.4228336614557556%**.

[Actual module inspection](<lora_module_inspection.json>) found 96 Linear targets: q/k/v/o projections in 6 layers each, plus gate/up/down projections in 24 layers each. The target list was checked against the loaded model rather than assumed to match every layer.

[Token-length statistics](<token_length_stats.json>): min 103, median 196.5, p90 310.5, p95 329, max 462 tokens. Seven of 256 rendered sequences exceeded 384 tokens (2.734375%) and were right-truncated.

## Training measurements

| Run | Steps | Outer train timer | Seconds/step | Sampled peak RSS |
|---|---:|---:|---:|---:|
| Smoke | 10 | 287.611 s | 28.761 | 6.35 GiB |
| Formal MVP | 50 | 1439.030 s | 28.781 | 6.31 GiB |

The smoke run took about 4.8 minutes, **not** 28.76 seconds total. The formal run took approximately 24 minutes. Trainer's independently reported runtimes were 293.5727 s and 1477.3245 s respectively; do not substitute these for the outer timer.

Formal logged step loss changed from 1.9424242973327637 to 0.9084211587905884. These are different mini-batches, not held-out loss or evidence of improved reasoning. Fifty accumulation steps present 200 examples, less than a full traversal of the 256-example subset.

[Smoke summary](<train_smoke_summary.json>) · [Formal summary](<train_mvp_summary.json>)

The historical checkpoint included optimizer state. Release cleanup uses public adapter/tokenizer/Trainer-state saving rather than private optimizer/RNG save calls; recorded checkpoint size remains a historical observation, not a promise about newly generated release-code output.

## Fixed 32-question evaluation

Same seeded GSM8K test IDs, same prompt, float32 Transformers, greedy decoding, thinking disabled, max_new_tokens=256. Ground truth uses the last `####` marker. Prediction extraction uses last `####`, then a numeric boxed answer, then the last numeric fallback; Decimal normalization and exact canonical-string comparison are covered by offline tests.

| Variant | Exact match | Generation-limit hits | Total generated tokens | Generation time |
|---|---:|---:|---:|---:|
| Base | 7/32 = 21.875% | 25/32 | 8085 | 986.273 s |
| Base + LoRA | 15/32 = 46.875% | 4/32 | 4224 | 542.288 s |

**The score difference is confounded by generation-length behavior and must not be described as a pure mathematical-reasoning improvement.** A length-limit hit is only a possible-truncation proxy; fallback extraction can also select a number from unfinished reasoning. This is a small subset, not a full benchmark. BF16 vLLM-serving accuracy was not reevaluated.

The published summaries retain `limit_hit`; the redundant historical `truncated` alias and raw JSONL paths are omitted rather than regrading or changing any answers.

[Base evaluation](<base_eval_summary.json>) · [LoRA evaluation](<lora_eval_summary.json>) · [Extraction tests](<../tests/test_answer_extraction.py>)

## Merge and independent reload

The saved adapter was merged through PEFT, then the merged directory was reloaded without passing an adapter or remote base model. Generation succeeded, verifying the loading chain—not mathematical correctness. The recorded check predicted **280** against a ground-truth answer of **160**. No post-merge full accuracy claim is made.

The merged model occupied 3,029,644,992 bytes. No weights are published. See [merge summary](<merge_summary.json>) and [merge implementation](<../merge_lora.py>).

## Transformers benchmark

Merged model, float32, greedy, 4 threads. One warmup and **one measured run per case**. End-to-end time includes tokenization, prefill, generation and decoding, but excludes model loading; throughput is not decode-only.

| Case | Input / actual output tokens | Latency | Output tok/s |
|---|---:|---:|---:|
| Short input, short output | 24 / 16 | 2.205 s | 7.255 |
| Long input, short output | 280 / 32 | 5.895 s | 5.429 |
| Short input, longer output | 29 / 78 | 9.006 s | 8.661 |

Sampled peak process RSS during the cases was approximately 3.43 GiB. [Full aggregate metrics](<transformers_benchmark.json>).

## vLLM CPU HTTP serving check

vLLM 0.32.0+cpu, merged BF16, original small-run guards: context 512, max_num_seqs=2, KV=256 MiB, 4 threads and exposed logical CPUs 0–3. These are historical settings, not a portable recommendation for another machine. The release launchers use platform auto or locally derived topology instead of hard-coded CPU IDs.

| Case | C | Requests | Input / output per request | Mean latency | Request/s | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Short input | 1 | 2 | 24 / 8 | 1.659 s | 0.603 | 4.822 |
| Short input | 2 | 2 | 24 / 8 | 3.001 s | 0.659 | 5.273 |
| Longer input | 1 | 2 | 61 / 8 | 2.774 s | 0.360 | 2.884 |

All measured requests returned HTTP 200. Sampled peak tree RSS was approximately 4.55 GiB. This non-streaming MVP check did **not** measure TTFT/TPOT. The published schema records the actual 2 requests/case, replacing an old default-count description without changing measurements.

These workloads, output budgets, dtypes and methods differ from the Transformers cases: **do not compute a framework speedup ratio from the two tables**. The later optimization study uses its own 20-request streaming baseline, not this tiny check.

[vLLM aggregate metrics](<vllm_benchmark.json>) · [CPU inference optimization study](<INFERENCE_OPTIMIZATION.md>)

## Scope and release boundary

This is a small-model, CPU/WSL, limited-subset experiment, not production serving. Accuracy, generation length and performance are separate observations. The release contains independently implemented/reorganized pipeline code and selected numerical results, not the old repository's history or unlicensed original implementations. See the [README acknowledgements](<../README.md#acknowledgements>).
