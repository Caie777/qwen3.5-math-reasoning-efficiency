# Qwen3.5-0.8B: Resource-Constrained PEFT Research

Exploratory CPU-only research on LoRA target selection, TaRA-derived initialization/optimization and native DoRA deployment, alongside the historical inference pipeline. This is an empirical engineering study, **not a claim to have invented LoRA/TaRA/DoRA or established their general superiority**.

## Overview

This project uses Qwen3.5-0.8B on a consumer CPU / WSL2 system to run GSM8K LoRA/SFT, evaluation, model merging, Transformers inference and vLLM serving, then study thread binding, continuous-batching/scheduler budgets and Automatic Prefix Caching (APC).

## Research guide

- [中文研究首页](research/README.md): questions, established observations and limitations.
- [Experiment log](research/experiment_log.md): real budgets, data splits, checkpoint lineage, negative results and append-only templates.
- [Research notes](research/research_notes.md): facts vs hypotheses, counter-evidence and proposed next steps.
- [Manuscript outline](research/manuscript_outline.md): potential future structure, not a completed novelty claim.
- [Reproduction guide](REPRODUCIBILITY.md) and [public configurations](configs/research/README.md): clean-clone setup, explicit opt-in commands and remaining archival dependencies.

### Frozen full-test observations

Same GSM8K official TEST natural-order1319 / greedy256 / thinkingoff / CPU FP32 protocol; one seed. A is the historical LR1e-4 epoch1 snapshot, not its epoch2 checkpoint.

|Model / targets|Adapter parameters|Correct/1319|Accuracy|Candidate−A (pp)|Paired95%CI (pp)|
|---|---:|---:|---:|---:|---|
|A: historical96 =24 attention+72FFN|6,389,760|525|39.8029%|—|—|
|E: full-attention BLOCK subset,24 attention+18FFN|2,408,448|516|39.1205%|−0.682|[−3.033,+1.668]|
|G:72FFN subset of A|5,308,416|512|38.8173%|−0.986|[−2.805,+0.834]|

E reduces adapter parameters62.3%, G16.9%; neither number is a proportional whole-model RAM/compute saving. E is **not pure Attention-only**. Paired percentile bootstrap: seed3407,50,000 resamples. The official TEST has been reused during exploration; intervals containing zero **do not establish equivalence, non-inferiority or no loss**. See [curated aggregate evidence](results/peft_research_summary.json) and the research log for sources, failures and different-budget historical results. Checkpoints, raw answers and local archives are not shipped; archival paths are deliberately non-clickable references.

### Core implementation and checks

- [Unified PEFT CLI](experiment.py), [configuration/budgets](experiment_config.py), [actual module selection](experiment_placement.py), [native frozen evaluation/resume](experiment_evaluation.py).
- [Guided initialization](experiment_initialization.py), [TaRA mathematics](tara.py), [factor balancing](tara_factor_balance.py), [diagnosis and method boundaries](TARA_DIAGNOSIS.md).
- [Descriptive comparison](compare_experiments.py), [verified full-test paired analysis](compare_fulltest.py), [stage/epoch semantics](LORA_CONTINUATION.md), [optional local tracking](MLFLOW_TRACKING.md).

```bash
# Offline synthetic-tensor / mock / JSON checks only; no model download or training.
python scripts/run_unit_tests.py
```

Actual tiny training tests are opt-in via `PEFT_RUN_TRAINING_SMOKE=1` and are excluded from this safe runner. No cron/nohup overnight controller is part of this release. Model and dataset downloads, calibration, training, generation, tracking cleanup and serving are all explicit manual actions; merely importing the code does not launch them.

## Pipeline

```text
Qwen3.5-0.8B → GSM8K → LoRA/SFT → Evaluation → Merge
             → Transformers → vLLM Serving → CPU Inference Optimization
```

## Environment

- Intel i5-12500H; WSL2 Ubuntu 24.04; CPU-only.
- WSL memory limit approximately 7.6 GiB.
- Qwen3.5-0.8B; vLLM 0.32.0+cpu.
- Python 3.12; training: torch 2.10.0+cpu / Transformers 5.3.0 / PEFT 0.18.1 / TRL 0.29.1.
- Serving used a **separate environment**: torch 2.13.0+cpu / Transformers 5.19.0, resolved with the official vLLM CPU wheel.
- WSL exposed 16 logical CPUs in 8 CORE groups. This does **not** reliably identify the host's physical P/E-core topology.

## Inference Optimization

### Automatic Prefix Caching — main result

**Mean TTFT decreased by 67.8% for a repeated shared-prefix workload.**

The paired workload used a **774-token shared prefix**, different short questions, **20 subsequent requests**, concurrency 1 and exactly 16 output tokens/request. Full inputs were 797–798 tokens. This is not an overall inference speedup claim.

| Metric | APC OFF | APC ON | Change |
|---|---:|---:|---:|
| Mean TTFT | 23.757 s | 7.651 s | −67.79% |
| Mean latency | 25.568 s | 9.296 s | −63.64% |
| Output throughput | 0.626 tok/s | 1.721 tok/s | +175.03% (2.75×) |
| Peak server-tree RSS | 4.798 GiB | 5.607 GiB | +0.809 GiB |

Prometheus counters showed **12,160 cached tokens** over 15,951 queried tokens. The ON mean includes a slow first follow-up request; this was **not 20/20 fully warm cache hits**. RSS sums sampled process-tree pages and can double-count shared memory. Prefix reuse primarily avoids repeated prefill; it does not directly remove per-token decode computation.

### Thread binding and scheduler trade-offs

Thread-binding candidates showed a highest **12.05% output-throughput difference at concurrency 4**, and a lowest **3.14% mean-latency difference at concurrency 1**. Repeated baseline latency itself drifted by 23.50%; these small differences are **not claimed as stable affinity-only causal gains**. Binding also changed worker team size.

Smaller token budgets can improve some latency/TTFT metrics while hurting aggregate throughput. In C4, budget 128 reduced TTFT mean by 11.85%, but increased mean latency by 22.07% and reduced throughput by 18.19% relative to budget 2048 at the same binding.

- **Latency-oriented, standard C1:** A1 binding, `max_num_batched_tokens=128`; mean latency **5.194 s**, TTFT **3.336 s**.
- **Throughput-oriented, standard C4:** A1 binding, `max_num_batched_tokens=2048`; output throughput **7.301 tok/s**, mean latency **17.524 s**.

Standard tests used 20 requests/case, 128 input / 32 output tokens, warmup and official streaming metrics. The long-prefix workload is separate; independent gains are not added together. Full controls, negative results, cold handling and limitations: [inference optimization report](<results/INFERENCE_OPTIMIZATION.md>).

## Historical MVP fine-tuning (separate comparison family)

- GSM8K train subset: **256**; maximum sequence length: **384**.
- LoRA: **r=8, alpha=16, dropout=0.05**.
- **3,194,880 trainable parameters (0.423%)**, 96 matched projection modules.
- **50 steps**, batch size 1, gradient accumulation 4, learning rate 2e-4.
- Training time **1439.03 s (approximately 24 minutes)**; sampled peak RSS **6.31 GiB**.
- Full-sequence causal-LM loss; seven of 256 rendered examples exceeded the sequence cap and were right-truncated.

See [MVP results](<results/MVP_RESULTS.md>), [training summary](<results/train_mvp_summary.json>) and [module inspection](<results/lora_module_inspection.json>).

## Evaluation

Fixed 32-question GSM8K test subset, greedy Transformers float32 generation:

| Model | Exact match |
|---|---:|
| Base | 7/32 = 21.875% |
| Base + LoRA | 15/32 = 46.875% |

**Important limitation:** at `max_new_tokens=256`, **Base hit the generation limit 25/32 times; LoRA 4/32**. The difference must not be interpreted directly as a pure mathematical-reasoning improvement. This is a small, length-confounded check, not the main claim or a BF16-serving accuracy evaluation.

## Experiment tracking

Training stages, stable model/checkpoint identities, lineage and evaluations are tracked locally with **MLflow 3.18.0** in an isolated `.venv-mlflow` environment and a metadata-only SQLite database (`experiment_tracking/mlflow.db`). Raw experiment files remain the source of truth; `sync` can repopulate tracking metadata without regenerating results, and checkpoint weights are never copied into the artifact store.

```bash
.venv-tara/bin/python experiment.py track sync
.venv-tara/bin/python experiment.py track pending
.venv-tara/bin/python experiment.py track lineage MODEL_ID
```

See [MLflow tracking guide](<MLFLOW_TRACKING.md>) for the UI command, queries, relocation and guarded manual pruning.

## Project Highlights

- LoRA fine-tuning of Qwen3.5-0.8B with only 0.423% trainable parameters on CPU.
- OpenAI-compatible local serving with vLLM CPU backend.
- CPU inference optimization through thread binding, batching/scheduler tuning and prefix-cache reuse.
- Local MLflow metadata tracking with stable model IDs and verified full-test status.

## Running the code

Weights, adapters and caches are **not included**. Commands below are opt-in reproduction examples, not the limited release-validation procedure. New run artifacts go under ignored `outputs/`; curated [results](<results/>) are frozen historical summaries and are not updated by release validation.

### Training / Transformers environment

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -r requirements.txt
bash scripts/train_mvp.sh
python eval_gsm8k.py --adapter_path outputs/lora --output_prefix outputs/evaluation/lora_eval
python merge_lora.py
```

Use each Python entry point's `--help` for options. `inference.py`, `benchmark_transformers.py` and `benchmark_vllm.py` retain small standalone interfaces; the MVP HTTP benchmark is non-streaming and must not be used to infer TTFT.

### vLLM CPU environment

Use Linux x86-64 / glibc 2.39-compatible surroundings, and install the system runtime dependency `libnuma1` through the distribution package manager. Do not mix this environment with the training pins.

```bash
python3.12 -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install uv
uv pip install --python .venv-vllm/bin/python --torch-backend cpu --only-binary :all: \
  'https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl'
bash scripts/run_vllm.sh
```

Install the wheel with its normal dependencies. The launcher assumes a locally prepared merged model. Optimization uses [the official-benchmark wrapper](<benchmark_inference_optimization.py>) and [a topology-derived launcher](<scripts/run_inference_optimization.sh>); there is no custom streaming load generator.

Conservative offline checks (synthetic tensors/mocks/JSON, no real model or training):

```bash
python -B scripts/run_unit_tests.py
```

Broader discovery includes opt-in numerical/calibration tests. Real tiny SFT updates require `PEFT_RUN_TRAINING_SMOKE=1`; they were not run during this publication.

## Results and scope

[MVP report](<results/MVP_RESULTS.md>) · [Inference optimization report](<results/INFERENCE_OPTIMIZATION.md>) · [Optimization aggregates](<results/inference_optimization_summary.json>) · [Model/data revisions](<results/provenance.json>)

This is a CPU/WSL, small-model, small-sample experiment, not production-scale testing. Results should not be extrapolated to other hardware. Published JSON retains numerical precision but omits raw generated answers, local paths, process/transport metadata and temporary logs. The full original experiment archive is retained separately, not republished. vLLM runtime LoRA was not tested; this does not refer to the Transformers adapter evaluations.

**Historical initial-release model-level smoke validation passed (not rerun for this research publication):** the clean [training entry point](<train.py>) completed a 2-sample / 1-optimizer-step run, and the clean [inference entry point](<inference.py>) loaded the pre-existing merged checkpoint and generated a non-empty response using the existing training environment and local cache. All new artifacts remain under ignored `outputs/`; historical result files are unchanged. These are functional compatibility checks only—not new benchmarks, accuracy measurements, full retraining or validation of the vLLM serving path.

## Acknowledgements

Initial experimentation referenced the public [samyou/qwen3.5-fine-tuning](https://github.com/samyou/qwen3.5-fine-tuning) repository. The current training, evaluation, serving, and inference-optimization pipeline was reorganized and implemented around the public APIs of Hugging Face Transformers, TRL, PEFT and vLLM.

This clean release does not include source code from the referenced upstream repository or its Git history.

The [MIT license](<LICENSE>) applies to this repository's original code and documentation, not to the referenced repository or third-party libraries, models or datasets. Model weights and third-party source code are not bundled.
