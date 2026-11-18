# Qwen3.5-0.8B：历史记录索引（只读）

本目录**不包含实验，也不包含新结果**。它只是把本仓库中已经存在的 0.8B 证据集中索引，方便与 4B / 9B 路线并列查看。所有数字都来自仓库内已有文件，本文不重新计算、不重新评测、不改写。

**本目录下的路径全部是仓库内相对路径。** 历史原始输出（checkpoint、raw 回答、诊断档案）留在本机、未发布，属于非点击路径，不在本索引中引用绝对路径。

---

## DONE（真实存在，已被历史运行产生）

| 证据 | 位置 | 内容 |
|---|---|---|
| 冻结全量测试汇总（A/E/G） | [results/peft_research_summary.json](../../results/peft_research_summary.json) | 1319 题、三个 adapter 的 correct/total、参数数、limit_hit、bootstrap 区间、limitations |
| 基座评测汇总 | [results/base_eval_summary.json](../../results/base_eval_summary.json) | 历史基座评测 |
| LoRA 评测汇总 | [results/lora_eval_summary.json](../../results/lora_eval_summary.json) | 历史 LoRA 评测 |
| 模块/placement 检查 | [results/lora_module_inspection.json](../../results/lora_module_inspection.json) | 实际选中的投影模块 |
| 模型/数据 revision | [results/provenance.json](../../results/provenance.json) | 来源与 revision |
| MVP 训练汇总 | [results/train_mvp_summary.json](../../results/train_mvp_summary.json), [results/MVP_RESULTS.md](../../results/MVP_RESULTS.md) | 训练预算、耗时、采样 RSS |
| 推理优化汇总 | [results/inference_optimization_summary.json](../../results/inference_optimization_summary.json), [results/INFERENCE_OPTIMIZATION.md](../../results/INFERENCE_OPTIMIZATION.md) | APC、线程绑定、调度预算 |
| 实验台账 | [research/experiment_log.md](../../research/experiment_log.md) | 真实预算、数据划分、checkpoint lineage、**负结果** |
| 研究笔记 | [research/research_notes.md](../../research/research_notes.md) | 事实与假设、反证、下一步 |
| TaRA 诊断 | [TARA_DIAGNOSIS.md](../../TARA_DIAGNOSIS.md) | 公式复核、公平性、退化机制 |
| LoRA 续训语义 | [LORA_CONTINUATION.md](../../LORA_CONTINUATION.md) | stage/epoch 语义 |
| MLflow 追踪 | [MLFLOW_TRACKING.md](../../MLFLOW_TRACKING.md) | 本地 metadata-only 追踪 |
| 复现指南 | [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md) | 干净克隆的 opt-in 步骤 |
| TaRA 论文复现说明 | [paper_reproduction/tara/README.md](../../paper_reproduction/tara/README.md) | 复现对应关系 |
| 框架升级验证 | [docs/VALIDATION_20261117.md](../../docs/VALIDATION_20261117.md) | 旧测试 501 项、新 lab 测试、0.8B 最小 smoke |

### 历史冻结的全量测试结果（原样转述，不做重算）

同一 GSM8K 官方 TEST 自然序 1319 / greedy 256 / thinking off / CPU FP32 协议；**A 是历史 LR1e-4 epoch1 checkpoint，不是 epoch2**。数字出自 [results/peft_research_summary.json](../../results/peft_research_summary.json)（`status` 字段自述为 `curated_projection_of_completed_historical_runs_not_a_new_evaluation`）。

| 模型 | 目标层 | 可训练参数 | 正确/总数 | 准确率 | limit_hit |
|---|---|---:|---:|---:|---:|
| A | 24 attention + 72 FFN（96 层） | 6,389,760 | 525/1319 | 39.80% | 140 |
| E | full-attention BLOCK 子集，24 attention + 18 FFN（42 层） | 2,408,448 | 516/1319 | 39.12% | 161 |
| G | A 的 72 FFN 子集（72 层） | 5,308,416 | 512/1319 | 38.82% | 143 |

**这些数字必须连同其限制一起引用**（`paired` 与 `limitations` 字段）：

- E 减少 adapter 参数 62.3%、G 减少 16.9%，**这不是整模型 RAM/算力的等比节省**。
- E **不是纯 Attention-only**。
- 配对百分位 bootstrap（seed 3407，50,000 次重采样）区间含零，**不能据此主张等价、非劣或无损**。
- 官方 TEST 在探索过程中已被复用，**不是 blind test set**。

### 0.8B 骨架在本轮的确切状态

| 项 | 状态 |
|---|---|
| 模型注册项 `qwen35-0.8b`（`backend=transformers`，`quantization=float32`） | 存在：[configs/models.json](../../configs/models.json) |
| Transformers CPU FP32 后端 | 真实代码：[efficient_llm/backends.py](../../efficient_llm/backends.py) |
| 统一 CLI 的 0.8B generate/evaluate/benchmark 入口 | 真实代码；需要 `$QWEN35_08B_MODEL` + 隔离 torch 环境 |
| 最小真实 smoke（生成 `5`、2 token；单题 evaluate；单次 benchmark） | 已在 2026-11-17 执行，见 [docs/VALIDATION_20261117.md](../../docs/VALIDATION_20261117.md) |
| 训练/LoRA/TaRA/DoRA/tracking 管线 | `peft-migrator` 迁移中，权威位置是 `efficient_llm/training/**`（本目录不复制、不转述其细节） |

## NOT RUN（不要误读为已完成）

| 项 | 事实 |
|---|---|
| 本轮新的 0.8B 训练 | **未执行**。`run_*.sh` 均为历史用户脚本，本轮不启动 |
| 本轮新的 0.8B 全量评测 | **未执行**。冻结数字是历史结果，不是本轮重跑 |
| 0.8B 量化 | **完全没有**。`quantization=float32`；本仓库没有任何 0.8B 量化实验 |
| 4B 真实 GGUF 运行 | **未执行**（见 [4B 路线](../qwen35_4b/README.md)） |
| 9B | **禁用**，未下载未运行（见 [9B 占位](../qwen35_9b/README.md)） |
| 官方 TEST 的 blind 复测 | **不存在**。历史 TEST 已被复用 |

## FUTURE（计划，无实现）

- 用 V1 协议（`benchmark-protocol-v1`）重新评测 0.8B 基座与 adapter：这是**新的一次运行**，必须标为 new run，**不得**与上表冻结数字合并或替换它们。
- 0.8B 作为 4B 的**同协议对照**：不同 tokenizer / 不同规模，只能作描述性对照，不能得出"量化 vs 微调"的因果结论。
- 具体计划见实验配置 [08b-transformers-fp32-historical-001.json](configs/08b-transformers-fp32-historical-001.json)（`family="historical"`，`results.status="not_run"`）与 [量化路线图](../../docs/QUANTIZATION_ROADMAP.md)。

---

## 引用纪律

1. 引用历史数字时同时引用其 **protocol SHA / manifest SHA**（见 JSON 内 `historical_protocol_sha256`、`historical_manifest_sha256`）。
2. 不要把 `outputs/` 下的 smoke 产物当作质量结论：两题 fixture 是自造题。
3. 历史 `results/` 是**冻结**文件，本轮与后续均不更新；新的运行写到被忽略的 `outputs/`。
4. 本文档出现的所有数值均可回溯到上表列出的文件；本文没有引入任何新计算。
