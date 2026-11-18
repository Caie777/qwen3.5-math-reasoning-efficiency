# CPU Inference Optimization Study

Frozen Qwen3.5-0.8B LoRA-merged model, vLLM 0.32.0+cpu, BF16 throughout. Experiments were completed before public-release preparation; no training, merging or performance experiment was rerun for the release.

The public [optimization summary](<inference_optimization_summary.json>) consolidates the baseline, binding, scheduler and prefix-cache aggregates at their original numerical precision. It removes local endpoints, PIDs, command paths, generated text and pointers to unpublished raw files. Full experimental provenance remains in the separate original archive, not in this public repository.

## Environment and controls

- Intel i5-12500H, WSL2 Ubuntu 24.04, approximately 7.62 GiB WSL RAM and 2 GiB swap.
- Sixteen visible logical CPUs in eight exposed SMT CORE groups; one socket/node. WSL topology does not reliably establish host physical P/E-core identity. MAXMHZ was unavailable.
- Python 3.12, vLLM 0.32.0+cpu, torch 2.13.0+cpu, Transformers 5.19.0.
- CPU lacked native BF16 acceleration; the serving library reported a Torch linear fallback. This is a serving-configuration study, not a custom-kernel result.
- Common safety guards: context=1536, max_num_seqs=4, KV budget=536870912 bytes, chunked prefill enabled, enforce-eager, single parallel rank.
- Baseline used externally unset binding and the CPU OpenAI server's default 2048-token budget. It is **not unrestricted vLLM defaults**: the common memory/context guards above apply to every arm.
- Same local endpoint, model, dtype, workload order and output budget within each comparison; one server at a time, fresh server instances for the cache OFF/ON pair.

## Workloads and measurement

### Standard workload

Twenty fixed synthetic prompts, exactly **128 input / 32 output tokens** per request. Prompt/server seed=3407, official CLI seed=0; no shuffle or oversampling, greedy decoding, ignore_eos, thinking disabled. Concurrency=1 and 4; C4 completed successfully without needing a C2 fallback. Two warmup requests were excluded from each timed group. Prefix caching was OFF for all binding/scheduler comparisons.

Prompts were pre-rendered with the model chat template and supplied as an official ShareGPT-format input container; completion placeholders were never sent. The benchmark wrapper (now [efficient_llm/inference/perf.py](<../efficient_llm/inference/perf.py>) after the 2026-11-18 refactor) delegates streaming timing to **official `vllm bench serve`**, not a custom SSE load generator.

### Metric definitions

- TTFT/TPOT/ITL/E2E are official client-observed streaming metrics. TPOT=(latency−TTFT)/(output_tokens−1); ITL pools stream-chunk gaps, not guaranteed one token per chunk.
- E2E excludes client semaphore waiting; it includes server queuing, prefill, decode and streaming transport. This is closed-loop fixed concurrency, not fixed-arrival-rate production SLA testing.
- Output throughput=successful output tokens/timed group wall time; request throughput=successful requests/wall time.
- The JSON contains mean, p50, p90, p95 and std. RSS samples the server process tree every 100 ms, may double-count shared pages and miss peaks, and excludes model-loading lifecycle peaks.
- Coarse CPU% includes CLI initialization/warmup, not only the timed requests; one logical CPU=100%. It is auxiliary, not an energy measurement.

## Baseline and repetition drift

A morning A0 run was followed by a long interruption. A repeat **A0r was designated in advance as the comparison baseline**, immediately before A1/A2, rather than choosing whichever repetition maximized improvement. Earlier data remain separately reported.

| Config | C | Mean TTFT (s) | Mean TPOT (ms) | Mean E2E (s) | Request/s | Output tok/s | Peak tree RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0r auto / 2048 | 1 | 3.759 | 71.053 | 5.961 | 0.16772 | 5.367 | 4.717 |
| A0r auto / 2048 | 4 | 11.581 | 259.799 | 19.635 | 0.20364 | 6.516 | 4.754 |

| Repetition | C | Mean E2E (s) | Output tok/s |
|---|---:|---:|---:|
| Earlier A0 | 1 | 7.792 | 4.106 |
| Primary A0r | 1 | 5.961 | 5.367 |
| Earlier A0 | 4 | 22.635 | 5.652 |
| Primary A0r | 4 | 19.635 | 6.516 |

The same configuration changed by **23.50% in C1 mean latency** and **15.30% in C4 throughput** between repetitions. Small binding/scheduler differences below this scale are descriptive observations, not established stable causal gains. Repetitions were not silently pooled.

## Thread binding

The measured WSL groups were `(0,1), (2,3), …, (14,15)`. These IDs describe this experiment; the release launcher derives local groups at runtime rather than hard-coding them.

| Arm | Measured worker CPU set | Measured worker team |
|---|---|---:|
| A0/A0r | External variable unset; auto selected 1,3,5,7,9,11,13 and reserved 15 | 7 |
| A1 | 0,2,4,6,8,10,12,14 | 8 |
| A2 | 0,2,4,6,8,10 | 6 |

Platform auto **already avoided same-core SMT competition**. Official binding also changed worker team size, so this is not affinity in isolation. A2 left headroom but did not isolate OS cores or pin the API only to omitted CPUs.

| Arm | C | Mean TTFT (s) | Mean E2E / p95 (s) | Output tok/s |
|---|---:|---:|---:|---:|
| A0r | 1 | 3.759 | 5.961 / 7.321 | 5.367 |
| A0r | 4 | 11.581 | 19.635 / 21.244 | 6.516 |
| A1 | 1 | 3.653 | 5.925 / 7.408 | 5.400 |
| A1 | 4 | 10.532 | 17.524 / 17.761 | 7.301 |
| A2 | 1 | 3.741 | 5.774 / 5.947 | 5.541 |
| A2 | 4 | 11.311 | 18.946 / 19.280 | 6.754 |

Relative to A0r at the same concurrency, A2 had the lowest C1 mean latency (**−3.14%**); A1 had the highest C4 throughput (**+12.05%**). A1's C1 p95 was slightly worse. These small gains do not establish significance or a pure-affinity mechanism given the repetition drift and team-size change.

The prespecified scheduler-binding rule chose **A1**: highest C4 throughput among candidates whose C1 mean latency was no worse than baseline.

## Scheduler / batching

A1 binding and max_num_seqs=4 were fixed. Only max_num_batched_tokens changed. B0 **reuses A1/default measurements**, not an independent replication.

Budgets 128/512/default-2048 were selected because four 128-token prompts require 512 prefill tokens. This is a small controlled comparison, not a parameter grid.

| Arm | Budget | C | Mean TTFT (s) | Mean TPOT (ms) | Mean E2E (s) | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 2048 | 1 | 3.653 | 73.276 | 5.925 | 5.400 |
| B1 | 128 | 1 | 3.336 | 59.935 | 5.194 | 6.161 |
| B2 | 512 | 1 | 3.592 | 67.971 | 5.699 | 5.614 |
| B0 | 2048 | 4 | 10.532 | 225.554 | 17.524 | 7.301 |
| B1 | 128 | 4 | 9.284 | 390.590 | 21.392 | 5.974 |
| B2 | 512 | 4 | 10.788 | 227.920 | 17.854 | 7.167 |

- In C1, B1 mean E2E was 12.34% lower than B0. All three budgets already fit one 128-token prompt, so this difference cannot be attributed confidently to batching alone.
- In C4, B1 mean TTFT improved **11.85%**, but mean E2E worsened **22.07%** and throughput fell **18.19%**. TTFT p95 worsened from 13.056 to 16.051 s; ITL p95 grew from **170.007 to 3385.374 ms**, and E2E p95 from 17.761 to 25.669 s.
- Smaller budgets change prefill/decode interleaving. The observed trade-off is real in this run, but no kernel trace established the cause of each stall.
- B2 C4 throughput was 1.84% lower than B0 and E2E 1.88% higher; these small differences are not strong evidence of stable degradation.
- Throughput-optimal remained the default 2048. There was no additional search to force a positive result.

## Automatic Prefix Caching

The **separate long-prefix workload** shared 774 tokens and used different suffix questions, complete inputs of 797–798 tokens, output=16, C1. OFF and ON used the same model/dtype/prompts/order/seed/binding/batching/resource guards.

Both arms warmed computation with an unrelated equal-length document, measured one independent cold request, then measured the same subsequent 20 prompts. Official warmup and ready-probe counts were zero. A fresh server supplied an empty cache for each arm.

ON automatically selected the hybrid model's `align` cache mode and a 640-token aligned block. The 128-token standard workload cannot fill such a reusable block. Feature enablement also changes internal cache layout; this is the full feature effect, not a lookup-only microbenchmark.

| Cache | Independent cold TTFT, n=1 | Subsequent20 mean TTFT | Subsequent20 mean E2E | Output tok/s | Peak tree RSS |
|---|---:|---:|---:|---:|---:|
| OFF | 22.934 s | 23.757 s | 25.568 s | 0.626 | 4.798 GiB |
| ON | 26.928 s | 7.651 s | 9.296 s | 1.721 | 5.607 GiB |

| Cache | First follow-up TTFT | Remaining19 mean TTFT | Subsequent20 TTFT p95 | Queried-token delta | Hit-token delta |
|---|---:|---:|---:|---:|---:|
| OFF | 26.104 s | 23.633 s | 25.923 s | 0 (lookup off) | 0 |
| ON | 25.832 s | 6.694 s | 8.810 s | 15951 | 12160 |

The ON independent cold request had zero hit-token increment. Subsequent20 token-hit ratio was **12160/15951=76.23%**, not a request-hit rate. The numerical equivalence 12160=19×640 is consistent with the observed cold-like first follow-up and faster remaining19, but no per-request hit trace was collected: **do not call all20 fully warm**.

Why the independent cold CLI did not visibly warm the first request of the next CLI remains unknown. A read-only source check did not find automatic random cache_salt in this path; a random request ID is not an established explanation. No engine patch or further tuning was attempted.

The main matched comparison retains **all20**, including ON's 25.832 s first follow-up:

- Mean TTFT: 23.756883329350025 → 7.650987776550005 s, **−67.79464852151828%**.
- Mean E2E: 25.56839218270004 → 9.295738116500037 s, **−63.6436344918486%**.
- Output throughput: 0.6257371449126494 → 1.7209735273092917 tok/s, **+175.0313835931113%**.
- Peak tree RSS: 5151834112 → 6020276224 bytes, about **+0.809 GiB**. This is not a direct physical-KV allocation measurement.

Prefix reuse primarily reduces repeated **prefill** work. It does not directly reduce per-token decode computation. TPOT differed (120.767 vs109.650 ms), but layout and runtime variation were not isolated, so this is not evidence of a decode-kernel optimization.

## Measured best configurations

- **Standard C1 mean-latency candidate:** B1, A1 binding, budget=128. Mean E2E **5.194 s**, TTFT **3.336 s**, p95 E2E **5.433 s**. C4 has the throughput/tail costs above.
- **Standard C4 throughput candidate:** A1/B0, A1 binding, default budget=2048. **7.301 output tok/s**, mean E2E **17.524 s**, TTFT **10.532 s**, p95 E2E **17.761 s**.
- **Repeated-prefix feature case:** A0 auto, default budget, APC ON. This was not combined with the best binding/scheduler configurations; independent gains must not be added.

All are candidates from the tested small set, not global or universal optima. Runtime LoRA was optional and **not performed**.

## Code and release notes

[Server launcher](<../scripts/run_vllm.sh>) · [Topology-derived arm launcher](<../scripts/run_inference_optimization.sh>) · [Official benchmark wrapper (relocated)](<../efficient_llm/inference/perf.py>)

Launchers use the active CPU environment and runtime topology. The wrapper writes future prompts/commands/raw metrics under ignored `outputs/inference_optimization/`, refuses existing result files and uses SHA-256 to guard request consistency. Its `prepare` action needs an existing local merged model. Release preparation ran only offline tests/static checks, not these experiment actions.

## Limitations

CPU/WSL, consumer processor, small model, one 20-request batch per candidate/concurrency, no randomized multi-round significance testing. Baseline drift, unobservable host frequency/thermal/background effects, client chunk timing and sampled/shared RSS limit interpretation. Closed-loop, ignore_eos synthetic workloads measure serving behavior, not answer quality or production SLA. No result should be extrapolated to other hardware or all inference workloads.

Public JSON preserves aggregate numerical values and uncertainty, but excludes generated answers, installation/server logs, command dumps, PIDs and local paths. Historical raw artifacts are not claimed to be included or newly validated by this public release.
