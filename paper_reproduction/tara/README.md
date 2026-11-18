# TaRA: original-method, scaled-down reproduction preparation

**Historical preparation specification, not the current experiment status.** At the time of this preparation no formal experiment had started; later original/derived runs, negative results and budgets are recorded in the [research log](../../research/experiment_log.md). This file preserves the earlier method definition, not headline accuracy claims.

The legacy formal entrypoints require unshipped local fixed-data/step0 artifacts. Use the [current reproduction guide](../../REPRODUCIBILITY.md) for the unified CLI and public inputs. Local archive references below are intentionally non-clickable; no weights, raw answers or caches are bundled.

## Source and scope

Taehyeon Kim and Eunhyeok Park, *TaRA: Training-Aware Low-Rank Adaptation
Initialization*, arXiv:2609.02639v1 (2026-09-02), EMNLP 2026 Main Conference
(venue supplied by the reproduction request).

- [Original paper / Algorithm 1](https://arxiv.org/html/2609.02639v1#alg1)
- [Damping, section 3.3](https://arxiv.org/html/2609.02639v1#S3.SS3)
- [Experimental setup](https://arxiv.org/html/2609.02639v1#S4.SS1)
- [Calibration and alpha discussion](https://arxiv.org/html/2609.02639v1#A7)

As of this preparation stage, no author official implementation has been relied
on. This is an independent implementation of the public paper's Algorithm 1;
no third-party TaRA implementation was used as a code source.

The paper uses substantially larger models (including LLaMA-2-7B,
LLaMA-3.1-8B, Qwen-3-8B), A100 80GB GPUs, much larger training datasets,
and mostly ranks 32/64/128. We use **Qwen3.5-0.8B, CPU/WSL2 (7.6 GiB),
rank 8, GSM8K train 256**, and plan 50 optimizer steps. This is a **scaled-down
method reproduction**, not reproduction of the paper's headline accuracy or
GPU initialization overhead. There are no rank/damping/calibration-size sweeps,
new shrinkage methods, extra methods, or multi-seed experiments.

## Mathematics

For a linear layer `W0` of shape `(d_out,d_in)`, collect input activations
`X` of shape `(d_in,N)` and **loss gradients with respect to that layer's
output** `G` of shape `(d_out,N)`:

```text
ΣX = X X^T                 ΣG = G G^T
βX = mean(singular_values(ΣX))
βG = mean(singular_values(ΣG))
c = 0.01                  # fixed; never automatically adjusted
ΣX <- ΣX + c βX I         ΣG <- ΣG + c βG I
M = ΣG W0 ΣX
U, S, V^T = torch.linalg.svd(M, full_matrices=False)
A_paper = solve(ΣG, U[:, :r] sqrt(S[:r]))       # (d_out,r)
B_paper = sqrt(S[:r]) V^T[:r, :] ΣX^(-1)       # (r,d_in)
Wres = W0 - A_paper B_paper
```

The right inverse action uses `solve(ΣX.T, right.T).T`, **not an explicit
inverse**. The SVD of M is exact dense SVD, not randomized/truncated approximate
SVD. Only the resulting factors are truncated to rank r. Symmetric covariance
spectra may use `eigvalsh`; absolute eigenvalues equal singular values for a
symmetric covariance, including tiny round-off negative eigenvalues. This does
not change the damping definition or replace the SVD of M.

We accumulate uncentered **float32 sums**, without division by N and without
mean subtraction. A common positive normalization applied to both covariances
(and thus both beta/damping values) cancels in both mapped-back factors.
Independently scaling the two covariances would preserve their product but
**rebalance the two factors and alter parameter-gradient geometry**; we do not
do that. This does not authorize reweighting examples. Each calibration example uses
batch size 1 and mean causal-LM cross-entropy (question and answer tokens,
right truncation, no padded examples); output gradients inherit that loss
reduction. The paper does not specify all such data/loss-reduction details.
Zero covariance with beta=0 is an error, not a reason to tune c.

### Paper notation / wording ambiguities

The request names the output-side factor `A_paper` and the input-side factor
`B_paper`. In the actual published Algorithm 1 they are **B and A respectively**.
We map by dimensions, never by an assumed name.

Algorithm 1 says “weight gradients” for G but gives shape `(d_out, batch*length)`.
A literal weight gradient has shape `(d_out,d_in)` and cannot be that G. The
K-FAC context and covariance dimensions require **linear output gradients**.
Our hook observes `∂loss/∂linear_output`, not `∂loss/∂weight` or LoRA gradients.
This interpretation is explicitly tested on a toy model.

### PEFT mapping and scaling

The installed PEFT Linear source is recorded by the preflight utility. In this
convention:

```text
lora_A: (r,d_in)          lora_B: (d_out,r)
ΔW = s * lora_B @ lora_A
s = alpha/r              # ordinary LoRA
lora_B = A_paper / sqrt(s)
lora_A = B_paper / sqrt(s)
base_weight = W0 - s * lora_B @ lora_A
```

Thus `base_weight + s*B@A ≈ W0` for arbitrary finite positive s, not only s=1.
Paired presets use **r=alpha=8, s=1**. Historical alpha=16 results are not used
as the new baseline and are not edited.

Function preservation is checked in **eval mode (dropout disabled)**. Nonzero
LoRA dropout in train mode makes exact per-sample equality impossible for a
nonzero adapter component; both experiments retain the same dropout 0.05.

## Implementation and memory discipline

- [Mathematical core](../../efficient_llm/training/peft/tara.py): `tara_factors`, fixed damping diagnostics,
  `StreamingCovariance`, `initialize_tara`.
- [Preflight and bounded smoke](../../tara_prepare.py): actual model inventory,
  per-target/block covariance memory estimates, fixed dataset manifest, exact
  real-layer SVD timing, function preservation and tiny gradient diagnostic.
- [Gradient diagnostic](../../tara_diagnostics.py): streaming full-weight
  gradients without allocating all model parameter gradients.
- [Paired presets](../../tara_presets.py) and [training CLI](../../train.py).
- [Residual checkpoint support](../../tara_checkpoint.py), integrated into
  [model loader](../../common.py).
- [Core tests](../../tests/test_tara.py),
  [gradient mapping tests](../../tests/test_tara_diagnostics.py),
  [preset tests](../../tests/test_tara_presets.py), and
  [preflight/checkpoint tests](../../tests/test_tara_preparation.py).

For each target the covariance storage is exactly
`4 * (d_in**2 + d_out**2)` bytes. No full token X/G arrays are retained across
examples/layers. All model parameters are temporarily frozen for calibration;
a differentiable activation path obtains output gradients. Flags/hooks are
restored. The calibration path runs in eval mode, without optimizer steps.

The formal CLI uses **one Transformer block per group**, reiterating the same
fixed examples for each block. Dense statistics are released between groups.
Only low-rank factors are staged for all layers; base residuals/factors are
installed after *all* groups finish. Therefore every group's statistics come
from the same original function, not previously changed/dropout-perturbed
blocks. Grouping changes storage/recomputation, not targets, rank, c, sample
selection or the mathematics. Full-model activation memory and LAPACK workspaces
are additional to covariance bytes; the estimate must not be called peak RSS.

Raw numerical rank, singular/eigenvalue extrema, rank tolerance, beta, damping,
pre/post condition numbers and shapes are recorded. Rank-deficient raw matrices
are reported as `"inf"` / singular, not artificially well conditioned. The real
smoke initializes only one target, not all 96 targets; full-target success must
not be inferred from it.

### Gradient fidelity definition

For PEFT `W_eff = Wres + s B A`, the differential is:

```text
dW = s (dB A + B dA)
grad_A = s B^T G_full
grad_B = s G_full A^T
D_positive = s (grad_B A + B grad_A)
D_SGD_descent = -D_positive
```

We compare `cos(D_positive, G_full)` (equivalently both descent directions),
**not** a negative descent direction to a positive gradient. This is a
Euclidean/SGD first-order diagnostic, not an Adam preconditioned update. Finite
differences and autograd check the map, including non-unit scaling. Eval mode
makes `G_full = grad_output.T @ input` exact for additive linear adapters; the
full model's frozen parameters never receive `.grad`. For multiple batches,
`G_full = sum_b(g_b.T @ x_b)`: each batch's mean loss is equally weighted,
without extra token normalization. Each layer uses `cos(sumG, D(sumG))`;
the global `summary` is the **layer-level** distribution (mean/median/p10/p90).
Per-batch values remain in `observation_summary`. Zero-norm cases are identified.
The current smoke has only **one** target, so its mean/median/p10/p90 coincide
and are not a distribution across the model's 96 targets.

## Dataset identity and paired control

The unchanged historical helper selects
`load_dataset('openai/gsm8k','main',split='train').shuffle(seed=3407).select(range(256))`.
No complete historical 256-row manifest is present in this checkout, so the
preparation utility reconstructs that **same deterministic rule** and writes
sample IDs, content and SHA256. It does not silently choose a different seed
or sampling rule. Calibration and fine-tuning deliberately use the same fixed
training subset; their overlap is recorded in experiment metadata. Only the
first two of those examples are used in this round's smoke.

The new presets `tara-study-vanilla` and `tara-study-tara` differ only in
initialization. Metadata comparison ignores only artifact path/run identity
fields; any other parameter mismatch fails the pair check. Common parameters:
rank 8, alpha 8, dropout 0.05, same seven target suffixes, AdamW, LR 2e-4,
seed 3407, batch size 1, accumulation 4, max length 384, 256 examples, 50 steps,
constant scheduler and the same gradient-checkpointing setting. No historical
results JSON, adapter or merged model is overwritten.

A TaRA adapter **cannot be loaded onto unchanged W0**: its frozen residual must
also be saved/restored. The CLI writes `tara_residual.safetensors` and metadata
beside the PEFT adapter. The common loader restores those residual target weights
first, then loads the adapter; historical adapters use the unchanged no-op path.
Keep both residual and adapter files when moving checkpoints. Use the identical
original base checkpoint: when an upstream commit hash is available it is
recorded and checked on residual restore. If a local checkpoint has no commit
hash, the caller must ensure base identity; shape checks alone cannot prove it.

## Preparation commands (not formal experiments)

From the project root, with all cache paths kept inside this project:

```bash
python3 -m venv .venv-tara
PIP_CACHE_DIR="$PWD/.cache/pip" .venv-tara/bin/python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_DISABLE_XET=1
.venv-tara/bin/python -m unittest discover -s tests -v
.venv-tara/bin/python -m py_compile efficient_llm/training/peft/tara.py efficient_llm/training/peft/prepare.py efficient_llm/training/peft/diagnostics.py efficient_llm/training/peft/checkpoint.py efficient_llm/training/peft/presets.py efficient_llm/training/sft.py
# NEW output directory only; at most 2 examples, 1 target, 0 optimizer steps:
.venv-tara/bin/python tara_prepare.py --smoke --smoke_samples 2 --max_length 128
```

Preflight writes model structure（本地未发布：`outputs/tara/preflight_model_structure.json`）
and covariance memory estimate（本地未发布：`outputs/tara/covariance_memory_estimate.json`）.
The utility never overwrites canonical preflight files: identical inventories may
be reused, conflicting inventories fail. It also refuses an existing preparation
run directory. Logs and environment locks remain under
TaRA outputs（本地未发布：`outputs/tara`）. The formal CLI separately checks its whole-model
post-initialization logits before allowing SFT to start.

## Measured preparation evidence (2026-11-01; not formal results)

The offline suite（本地未发布：`outputs/tara/unit_test_summary.json`） passed **68/68**
tests, including explicit X/G covariance equivalence, autograd/finite-difference
mapping, common covariance normalization, PEFT scaling, grouping memory release,
residual loading, and preset-only-init differences. `py_compile` and
`git diff --check` also passed. The 48 recorded historical-file hashes were
unchanged（本地未发布：`outputs/tara/frozen_history_verification.json`）.

The two-example smoke（本地未发布：`outputs/tara/preparation/smoke.json`） used the first
fixed sample IDs **4117, 6769**, truncated to 128 tokens each, and initialized
only `model.layers.3.self_attn.q_proj` (4096 × 1024). There were **zero optimizer
steps** and no evaluation/generation. The entire model was forwarded for the
logits comparison, but the other 95 targets were **not** TaRA-initialized.

| Function-preservation check | max absolute error | relative L2 error |
| --- | ---: | ---: |
| Effective weight reconstruction | 7.45e-9 | 1.90e-8 |
| Real linear output | 1.31e-6 | 3.55e-7 |
| Whole-model logits | 7.39e-5 | 1.09e-6 |

Actual model: Qwen3_5ForCausalLM, hidden 1024, intermediate 3584, 24 layers
(18 linear-attention, 6 full-attention), **96 targets**. Shapes `(out,in)`:
gate/up `(3584,1024)` ×24 each, down `(1024,3584)` ×24,
q `(4096,1024)` ×6, k/v `(512,1024)` ×6 each, o `(1024,2048)` ×6.

Covariance storage（本地未发布：`outputs/tara/covariance_memory_estimate.json`）:
all targets 4,617,928,704 bytes (**4.301 GiB**), maximum block 269,484,032 bytes
(**257 MiB**), maximum single target 71,303,168 bytes (**68 MiB**).
One block per group requires **24 calibration passes**, each replaying the
same 256 examples (**6144 sample forward/backward executions**). Rank, c,
targets and calibration size are unchanged. The all-target-at-once strategy
is not suitable alongside the model and activation/workspace memory.

The observed one-target init took **8.263 s**, including **5.453 s** collection
and **2.741 s** factorization; exact dense SVD itself took **0.277 s**.
Sampled initialization peak RSS was **6,484,283,392 bytes (6.039 GiB)**.
This is the measured *short, single-target* run, not a full-sequence/full-block
RSS guarantee. The planning reserve for block collection is about 6.09 GiB,
but the real 384-token peak is not tested and remains a formal-run risk.

Cost estimates（本地未发布：`outputs/tara/preparation/calibration_cost_estimate.json`）
extrapolate collection to about **4.65 hours at the short smoke length**, or
**13.96 hours under a simple 384/128 linear length projection**. These are rough
planning proxies, not a confidence interval or guaranteed bounds: per-block
covariance GEMMs, truncated backward paths, token lengths and allocator behavior
differ. No full pass was run. Exact SVD at the maximum work shape is feasible;
no approximate SVD was substituted. CPU collection/recomputation is the major
cost, not this measured SVD.

### Diagnostic warning: preservation is not alignment improvement

The one-layer, two-example summed-gradient cosine was:

- Vanilla: **0.0805962**.
- TaRA: **0.0204805** (lower, **not an improvement**).
- TaRA effective Euclidean direction norm: **1.738e9**, versus full-weight
  gradient norm **6.449**.
- PEFT factor norms: input A **0.001318**, output B **141243**.

The factor imbalance is consistent with the sensitivity to activation/gradient
covariance scale. If `ΣX -> a ΣX`, `ΣG -> b ΣG`, homogeneous mean-singular
damping and Algorithm 1 give `A -> sqrt(b/a) A`, `B -> sqrt(a/b) B` while
preserving `BA`. The tangent direction depends on both factor Gram matrices,
so product/function preservation does not guarantee a better cosine. In
particular the paper does not fully specify loss-reduction/calibration gradient
scaling conventions. The current mean causal-LM loss is recorded, not silently
changed to obtain a favorable diagnostic. Scale imbalance is a plausible
mechanism, **not a proven sole explanation** of the lower cosine.

The numerical and execution smoke passed, but gradient fidelity **did not
improve** on this tiny check. No factor rebalancing, loss changes, damping
changes, optimizer step, further seed, or corrective sweep was performed.
Review this risk before authorizing the formal pair.

## Future formal experiments — STOP, user authorization required

**Do not execute the following commands as part of preparation.** They are the
manual plan after explicit authorization, not scheduled/background work.

First verify the pair without loading a model:

```bash
.venv-tara/bin/python - <<'PY'
from train import parse_args
from tara_presets import validate_study_pair
v = vars(parse_args(['--preset', 'tara-study-vanilla']))
t = vars(parse_args(['--preset', 'tara-study-tara']))
print(validate_study_pair(v, t))
PY
```

Experiment V — new alpha=8 Vanilla baseline, 50 steps:

```bash
HF_HOME="$PWD/.cache/huggingface" HF_DATASETS_CACHE="$PWD/.cache/huggingface/datasets" \
  .venv-tara/bin/python train.py --preset tara-study-vanilla --max_steps 50 --train_samples 256
```

Experiment T — original TaRA, full 256-sample calibration followed by 50 steps:

```bash
HF_HOME="$PWD/.cache/huggingface" HF_DATASETS_CACHE="$PWD/.cache/huggingface/datasets" \
  .venv-tara/bin/python train.py --preset tara-study-tara --max_steps 50 --train_samples 256 \
  --tara_calibration_samples 256 --tara_damping_c 0.01
```

Run these sequentially, not concurrently in 7.6 GiB. Use new artifact paths for
any future rerun. No formal evaluation command is executed or authorized here.
Later, after separate permission, compare initialization seconds/peak RSS,
covariance diagnostics, initial gradient alignment, loss curve, seconds/step,
training peak RSS and fixed small GSM8K evaluation. A full-target calibration
may require hours of CPU recomputation; review measured smoke timings and the
memory report before authorization. If exact dense SVD proves unacceptable,
stop and report rather than switching to an approximation.

**TaRA reproduction code ready; formal experiment not started.**
