# Qwen3.5 Mathematical Reasoning Efficiency

**Resource-Constrained Model Adaptation, Compression & Inference for Mathematical Reasoning**

[GitHub 仓库](https://github.com/Caie777/qwen3.5-math-reasoning-efficiency)

```bash
git clone https://github.com/Caie777/qwen3.5-math-reasoning-efficiency.git
cd qwen3.5-math-reasoning-efficiency
```

从干净克隆开始：按[环境说明](<docs/PYTHON_ENVIRONMENT.md>)重建独立 Python 环境，[测试入口](<scripts/run_unit_tests.py>)使用训练依赖环境但不启动训练；接入已下载权重和冻结数据见 [CPU 运行指南](<docs/EFFICIENT_LAB.md>) 和[资产清单](<docs/ASSETS.md>)。根目录的[旧学习率对照脚本](<run_lora_lr_compare_2ep_v1.sh>)保留用于历史复核和 mock 回归，硬编码旧工作区路径，不是本基线的启动入口，请勿直接运行。

在普通消费级设备（Intel i5-12500H、16GB RAM、无独立 GPU、WSL2 内存上限约 7.6 GiB）和有限实验时间下，通过模型选择、训练适配、量化压缩和推理优化，在内存与延迟约束内获得尽可能强的数学与定量推理能力。

这是一个**目标驱动的算法研究项目**，不是 LoRA、量化或剪枝的技术展示集合。优化手段不被预先限定；三条模型路线共享同一套评测协议与实验数据结构。

| 路线 | 定位 | 当前状态 | 不应误读为 |
|---|---|---|---|
| **Qwen3.5-0.8B** | 小模型能力适配 | 已完成 LoRA/TaRA/DoRA 训练、实验追踪、GSM8K 评测与 CPU 推理优化；历史结果与负结果保留 | 新的跨模型结论；official TEST 已反复使用，非盲测 |
| **Qwen3.5-4B** | 中模型压缩与能力权衡（近期主线） | 已实测 Q4_K_M 的 WSL2 CPU 加载、生成与判题；见 [4B CPU 验证记录](<docs/CPU_4B_VALIDATION_20261118.md>) | 正式精度基线、量化实验或精度–内存权衡结论 |
| **Qwen3.5-9B** | 大模型资源约束部署 | 仅保留 disabled 配置与扩展入口 | 可用或已验证的极低比特部署 |

> 此阶段仅验证 4B Q4_K_M CPU 推理与 Smoke，不做 Standard/Full、训练、量化搜索或模型转换。

---

## 1. 当前状态：已完成 / 未执行 / 未来计划

这一节是本仓库最重要的诚实边界。**框架完成不等于量化算法研究完成。**

### 已完成（有真实证据）

| 项目 | 证据 |
|---|---|
| 0.8B LoRA / TaRA / DoRA 训练与筛选 | [research/experiment_log.md](research/experiment_log.md)、[results/](results/) |
| 0.8B GSM8K 全量 TEST1319 配对对比（A/E/G） | 下表「Frozen full-test observations」 |
| CPU vLLM APC / 线程绑定 / 调度器优化 | [results/INFERENCE_OPTIMIZATION.md](results/INFERENCE_OPTIMIZATION.md) |
| MLflow 本地追踪 | [MLFLOW_TRACKING.md](MLFLOW_TRACKING.md) |
| 统一 CLI（模型切换 / 预检 / 生成 / 评测 / benchmark） | [efficient_llm/cli.py](efficient_llm/cli.py) |
| Benchmark Protocol V1 协议、任务适配器、判题、记录结构 | [docs/BENCHMARK_PROTOCOL_V1.md](docs/BENCHMARK_PROTOCOL_V1.md) |
| 三后端生成适配器（Transformers / vLLM / llama.cpp HTTP） | [efficient_llm/backends.py](efficient_llm/backends.py) |
| GGUF 元数据检查器（stdlib，离线） | [efficient_llm/quantization/gguf.py](efficient_llm/quantization/gguf.py) |

- **Benchmark Protocol V1.1 的十项数据划分和数据源修订已锁定**（[V1.1 配置](<configs/benchmark/v1.json>)）。V1 清单保留为历史。

### 尚未执行或仍处于计划阶段

- 4B 的正式 Standard / Full 评测、PTQ 校准、量化敏感度分析、混合精度搜索。
- 9B 路线保持 `enabled: false`，本阶段未加载或运行。

### 未来研究计划

4B 主线顺序：标准 GGUF 基线 → PTQ/校准 → 敏感度分析 → 混合精度量化 → 精度–内存–延迟前沿。详见 [docs/QUANTIZATION_ROADMAP.md](docs/QUANTIZATION_ROADMAP.md) 与 [docs/BENCHMARK_PROTOCOL_V1.md](docs/BENCHMARK_PROTOCOL_V1.md)。

---

## 2. 目录结构与模块职责

```text
qwen3.5-math-reasoning-efficiency/
├── efficient_llm/
│   ├── cli.py             统一入口：models / preflight / server-command / generate /
│   │                      evaluate / benchmark / benchmark-manifest / benchmark-run
│   ├── config.py          模型注册表 + 本地覆盖 + ${ENV} 解析（无隐式下载）
│   ├── backends.py        三个推理适配器（Transformers / vLLM / llama.cpp OpenAI-HTTP）
│   ├── core/
│   │   ├── common.py      唯一 ROOT 与项目内路径守卫、运行时/生成辅助
│   │   ├── benchmark.py   Protocol V1 协议、TaskAdapter 注册、确定性抽样、清单状态
│   │   └── experiment.py  统一 run record、配置哈希、可比较性检查
│   ├── data/              V1 划分清单、离线加载器、校准池 CalibrationPool
│   ├── evaluation/
│   │   ├── answers.py     分任务判题（数值 / 数学表达式等价 / 选择题确定性）
│   │   ├── protocol.py    单次运行的样本、Prompt 与生成协议
│   │   ├── tasks/         gsm8k / math / svamp / arc_challenge 四个适配器
│   │   ├── report.py      汇总 run record，输出四项独立准确率
│   │   ├── legacy_api.py  已验证的 backend-neutral 评测 API（CLI 的 evaluate/benchmark 仍用它）
│   │   └── legacy_gsm8k.py 已验证的 GSM8K 抽取/判分协议（复用，未重写）
│   ├── inference/perf.py  TTFT / decode throughput / e2e 延迟 / RSS（未测即 None）
│   ├── quantization/      GGUF 检查、校准池接线、敏感度接口（算法未实现）
│   └── training/
│       ├── sft.py         CPU SFT 入口（原 train.py）
│       ├── config.py, sampling.py, placement.py, initialization.py, runtime.py
│       ├── runner.py      配置驱动的 PEFT 筛选（原 experiment.py）
│       ├── dev_eval.py, evaluation_runner.py, screening.py, continuation.py
│       ├── epoch_checkpoints.py, merge.py, legacy_inference.py
│       ├── peft/          TaRA 数学实现、预设、检查点、形式化运行、因子平衡、诊断
│       └── tracking/      MLflow 记录、检查点管理、hooks、本地 store
├── configs/
│   ├── models.json        公开模型注册表（三条路线）
│   ├── local.example.json 私有路径模板（真实 local.json 被 .gitignore 忽略）
│   ├── benchmark/         V1 协议、smoke、standard_v1、full、calibration_v1
│   └── research/          历史 0.8B 研究配置（冻结协议）
├── experiments/
│   ├── qwen35_0p8b/       历史记录与指针（只读）
│   ├── qwen35_4b/         4B 首次真实实验配置（基线/Q8/Q5/Q4/Q3/F16/混合精度计划）
│   ├── qwen35_9b/         占位（disabled）
│   └── validate_configs.py 配置结构校验（拒绝任何伪造指标）
├── scripts/               训练、vLLM、单元测试运行器
├── tests/                 training/ peft/ tracking/ evaluation/ quantization/ + 根级历史测试
├── docs/                  BENCHMARK_PROTOCOL_V1 / MIGRATION / QUANTIZATION_ROADMAP /
│                          EFFICIENT_LAB / VALIDATION_*
├── research/              研究首页、实验台账、研究笔记、论文大纲
├── results/               冻结的历史结果摘要
└── pyproject.toml
```

历史文件到新模块的完整迁移对应见 [docs/MIGRATION.md](docs/MIGRATION.md)。

---

## 3. Benchmark Protocol V1.1

四个公开 Benchmark **分别报告，绝不合并成单一总分**。

| 数据集 | 训练 | 开发验证 (dev) | 最终测试 (test) |
|---|---:|---:|---:|
| GSM8K | Train 中固定 256 | Train 中另取 128 | 官方 Test 1319 |
| MATH | Train 中固定 256（按学科/难度分层） | Train 中另取 128 | MATH-500 500 |
| SVAMP | 不训练 | **官方 Train** 抽 128 | **官方 Test 300** |
| ARC-Challenge | 暂不训练 | 官方 Validation 抽 128 | 官方 Test 1172 |

**评测档位**（V1.1 语义）：

| 档位 | 数据来源 | 题量 | 用途 |
|---|---|---:|---|
| Smoke | 每集 dev 的前 6 行 | 24 | 只验证调用链，**不是**任何准确率结论 |
| Standard | 每集 dev 全 128 行 | 512 | 开发/筛选（**选择集**，非测试结果） |
| Full | 各集官方 test 全量 | **3291** | 确认性结论 |

**V1.1 相对 V1 的修正**（V1 清单保留在 `data/manifests/benchmark_protocol_v1/` 作为历史）：

- **SVAMP 改用官方划分**。V1 把官方 train(700)+test(300) 拼成 1000 池再随机切分，导致 `svamp.test` 的 872 行里 **606 行来自官方 train**，与公开 SVAMP 结果不可比。V1.1 中 dev 从官方 Train 抽 128，test 就是官方 Test 300。
- **MATH-500 拥有独立身份**：`HuggingFaceH4/MATH-500 @ 6e4ed1a2…`，文件 SHA256 直接来自该文件本身。V1 的 `file_sha256` 是一个被字符串化的 Python dict（伪值），且 run record 把 500 行归到了 `hendrycks_math` 的 revision。
- **统一生成预算 `max_new_tokens=512`**（V1 实际回退到 64，会把 CoT 截断）。
- **`manifest_status` 由磁盘推导**，不再手写：任何配置文件都不会再声称"未生成"而实际已冻结。

**必须诚实标注的口径**：MATH-500 是 MATH Test 的子集，不是独立 Benchmark；GSM8K 官方 Test 已被历史 0.8B 实验反复使用，**不是全新盲测集**；Standard 档用的是 dev，解读时必须写成"选择集"而不是测试成绩。

```bash
python3 -m efficient_llm.cli benchmark-manifest                  # 每个 split 的真实状态（磁盘）
.venv-cpu/bin/python -m efficient_llm.cli benchmark-assets      # 冻结清单 + 三档题量
.venv-cpu/bin/python -m efficient_llm.cli benchmark-freeze --verify-only   # 重算并比对
python3 -m efficient_llm.cli compare-runs A.json B.json          # 配对比较（McNemar + bootstrap CI）
```

---

## 4. 统一入口：先检查，后手动运行

完整配置、4B 启动步骤与测量边界见 [Efficient Lab 使用与研究指南](<docs/EFFICIENT_LAB.md>) 和 [独立 Python 环境说明](<docs/PYTHON_ENVIRONMENT.md>)。公共注册表为 [models.json](<configs/models.json>)，私有路径模板为 [local.example.json](<configs/local.example.json>)。

```bash
# 第一次设置时运行；已存在 .venv-cpu 时直接使用，不要覆盖。
bash scripts/bootstrap_python.sh
bash scripts/install_llama_cpu.sh

# 无需加载模型：查看三条路线。
python3 -m efficient_llm.cli models

# 手动准备现有本地资产；路径由操作者替换。
cp -n configs/local.example.json configs/local.json
export QWEN35_4B_GGUF='/path/to/existing/qwen3.5-4b.gguf'
python3 -m efficient_llm.cli preflight --model qwen35-4b --local-config configs/local.json

# 只打印命令，不启动服务。
python3 -m efficient_llm.cli server-command --model qwen35-4b --local-config configs/local.json

# 在另一终端手动启动打印出的命令之后，才检查 API 并发起请求。
python3 -m efficient_llm.cli preflight --model qwen35-4b --local-config configs/local.json --check-server
python3 -m efficient_llm.cli generate --model qwen35-4b --local-config configs/local.json \
  --prompt 'Compute 2 + 3. End with #### <number>.' --max-new-tokens 32 \
  --output outputs/lab/4b-generate.json
python3 -m efficient_llm.cli evaluate --model qwen35-4b --local-config configs/local.json \
  --dataset data/fixtures/gsm8k_smoke.json --limit 2 --max-new-tokens 64 \
  --output outputs/lab/4b-smoke.json
# V1.1 的真实 24 题 dev Smoke，保留逐题 journal；不是正式成绩。
.venv-cpu/bin/python -m efficient_llm.cli benchmark-run --model qwen35-4b \
  --local-config configs/local.json --tier smoke \
  --resume outputs/lab/4b-smoke-journal --output outputs/lab/4b-v1_1-smoke.json
```

输出必须使用不存在的新文件名（不覆盖历史记录）。[两题 fixture](<data/fixtures/gsm8k_smoke.json>) 是自造算术题，不是 V1.1 的冻结 dev 样本。非流式入口不测 TTFT/TPOT/RSS；服务器内存由操作系统单独记录。

---

## 5. 离线研究资产（模型 + 数据）

完整台账（revision、逐文件 SHA256、许可证）见 **[docs/ASSETS.md](docs/ASSETS.md)**；已完成 / 下载中 / 待完成的分项状态见 **[docs/ASSET_PREP_STATUS.md](docs/ASSET_PREP_STATUS.md)**。

资产全部位于仓库**之外**，放在 WSL2 虚拟磁盘（物理位于 Windows D 盘）：

```text
/home/caie/models/qwen3.5/4b/original/   Qwen/Qwen3.5-4B BF16 源模型（PTQ/混合精度的输入）
/home/caie/models/qwen3.5/4b/gguf/       Q8_0 / Q6_K / Q4_K_M 标准量化基线
/home/caie/models/qwen3.5/9b/gguf/       Q4_K_M / Q3_K_M / Q2_K（路线仍禁用）
/home/caie/datasets/                     gsm8k / math / math500 / svamp / arc-challenge
```

路径一律通过 `QWEN35_DATASETS` 与被 Git 忽略的 `configs/local.json` 解析，**源码中没有机器绝对路径**。

| 资产 | Repo | 精确 Revision | 许可 |
|---|---|---|---|
| 4B BF16 | `Qwen/Qwen3.5-4B` | `851bf6e806ef…cd0a` | apache-2.0 |
| 4B GGUF | `bartowski/Qwen_Qwen3.5-4B-GGUF` | `4168f45a16a1…5d6` | apache-2.0 |
| 9B GGUF | `bartowski/Qwen_Qwen3.5-9B-GGUF` | `182be2fd6c7b…f549` | apache-2.0 |
| GSM8K | `openai/gsm8k` | `740312add88f…8b9e` | mit |
| MATH | `EleutherAI/hendrycks_math` | `21a5633873b6…4a3` | mit |
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79a…d3be` | 见仓库 |
| SVAMP | `ChilleD/SVAMP` | `5e0bf1e5e7c0…b7ef` | mit |
| ARC-Challenge | `allenai/ai2_arc` | `210d026faf99…0453` | cc-by-sa-4.0 |

> **GGUF 口径**：`Q4_K_M` / `Q6_K` 文件本身是**混合精度分配**，不是"所有参数统一 4-bit"。
> 真实比特分布须从 GGUF 元数据读取：`efficient_llm/quantization/gguf.py`。

### 5.1 Benchmark Protocol V1.1 已冻结

当前入口使用 [V1.1 清单](<data/manifests/benchmark_protocol_v1_1/>)；题量和切分见第 3 节。旧的 [V1 清单](<data/manifests/benchmark_protocol_v1/>) 仅用于复查历史记录，尤其不能将其 SVAMP 的 872 题当成 V1.1 官方测试集。

### 5.2 资产完整性校验

`configs/assets.lock.json` 固定全部 18 个模型文件的**预期大小与 SHA256**（在 pinned revision 上解析一次）。
校验完全离线：

```bash
python3 scripts/verify_assets.py                  # 严格模式：缺失或哈希不符 => 退出码 1
python3 scripts/verify_assets.py --allow-missing  # 下载过程中的进度检查
```

**已核实的口径**：MATH-500 是 MATH Test 的 500/500 子集，不是独立 Benchmark；SVAMP 全量 1000 题中 128 题曾用于 dev；
GSM8K 官方 Test 已被历史实验反复使用，不是全新盲测集；GSM8K Train 与 Test 无题目文本重复。

---

## 6. 测试

两套环境，职责不同：

```bash
# 完整测试套件（需隔离的训练环境：torch/transformers/peft）。
.venv-train-local/bin/python -B scripts/run_unit_tests.py

# 纯标准库框架测试（不需要 torch）。
python3 -m unittest discover -s tests/evaluation -t .
python3 -m unittest discover -s tests/quantization -t .
python3 -m unittest discover -s tests/data -t .
python3 -m unittest discover -s tests -p 'test_lab_*.py'
```

| 套件 | 结果 |
|---|---|
| 全量（`scripts/run_unit_tests.py`） | **810 项通过、14 项跳过、0 失败** |
| `tests/evaluation` | 125 通过（无 torch） |
| `tests/quantization` | 99 通过（无 torch） |
| `tests/data`（Protocol V1 冻结 + 资产台账） | 38 通过（无 torch） |
| `tests/data` 真实数据集成 | 6 通过（无数据时自动跳过） |

跳过的 14 项与重构前基线一致，全部是需要显式 opt-in 的真实训练 / MLflow / SQLite 集成测试。

---

## Appendix A — Preserved 0.8B research and historical results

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

- [Unified PEFT CLI](efficient_llm/training/runner.py), [configuration/budgets](efficient_llm/training/config.py), [actual module selection](efficient_llm/training/placement.py), [native frozen evaluation/resume](efficient_llm/training/evaluation_runner.py).
- [Guided initialization](efficient_llm/training/initialization.py), [TaRA mathematics](efficient_llm/training/peft/tara.py), [factor balancing](efficient_llm/training/peft/factor_balance.py), [diagnosis and method boundaries](TARA_DIAGNOSIS.md).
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
.venv-train-local/bin/python experiment.py track sync
.venv-train-local/bin/python experiment.py track pending
.venv-train-local/bin/python experiment.py track lineage MODEL_ID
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

Use the separate [hash-locked training environment](<docs/PYTHON_ENVIRONMENT.md#cpu-training-a-separate-fresh-venv>), not the legacy `.pth` bridge or the `.venv-cpu` benchmark environment.

```bash
# Build .venv-train-local first using the hash-locked instructions linked below.
source .venv-train-local/bin/activate
bash scripts/train_mvp.sh
python -m efficient_llm.evaluation.legacy_gsm8k --adapter_path outputs/lora --output_prefix outputs/evaluation/lora_eval
python -m efficient_llm.training.merge
```

Use each Python entry point's `--help` for options. The three former standalone benchmark scripts now live in [efficient_llm/inference/perf.py](<efficient_llm/inference/perf.py>); the non-streaming HTTP measurement must not be used to infer TTFT.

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

Install the wheel with its normal dependencies. The launcher assumes a locally prepared merged model. Optimization uses the official-benchmark wrapper ported into [efficient_llm/inference/perf.py](<efficient_llm/inference/perf.py>) and [a topology-derived launcher](<scripts/run_inference_optimization.sh>); there is no custom streaming load generator.

Conservative offline checks (synthetic tensors/mocks/JSON, no real model or training):

```bash
python -B scripts/run_unit_tests.py
```

Broader discovery includes opt-in numerical/calibration tests. Real tiny SFT updates require `PEFT_RUN_TRAINING_SMOKE=1`; they were not run during this publication.

## Results and scope

[MVP report](<results/MVP_RESULTS.md>) · [Inference optimization report](<results/INFERENCE_OPTIMIZATION.md>) · [Optimization aggregates](<results/inference_optimization_summary.json>) · [Model/data revisions](<results/provenance.json>)

This is a CPU/WSL, small-model, small-sample experiment, not production-scale testing. Results should not be extrapolated to other hardware. Published JSON retains numerical precision but omits raw generated answers, local paths, process/transport metadata and temporary logs. The full original experiment archive is retained separately, not republished. vLLM runtime LoRA was not tested; this does not refer to the Transformers adapter evaluations.

**Historical initial-release model-level smoke validation passed (not rerun for this research publication):** the clean [training entry point](<efficient_llm/training/sft.py>) completed a 2-sample / 1-optimizer-step run, and the clean [inference entry point](<efficient_llm/training/legacy_inference.py>) loaded the pre-existing merged checkpoint and generated a non-empty response using the existing training environment and local cache. All new artifacts remain under ignored `outputs/`; historical result files are unchanged. These are functional compatibility checks only—not new benchmarks, accuracy measurements, full retraining or validation of the vLLM serving path.

## Acknowledgements

Initial experimentation referenced the public [samyou/qwen3.5-fine-tuning](https://github.com/samyou/qwen3.5-fine-tuning) repository. The current training, evaluation, serving, and inference-optimization pipeline was reorganized and implemented around the public APIs of Hugging Face Transformers, TRL, PEFT and vLLM.

This clean release does not include source code from the referenced upstream repository or its Git history.

The [MIT license](<LICENSE>) applies to this repository's original code and documentation, not to the referenced repository or third-party libraries, models or datasets. Model weights and third-party source code are not bundled.
