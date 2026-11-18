# 结构与迁移记录 — 包化重构

> **本文是结构重构记录，不是研究进展声明。** 本轮做的是代码搬迁与导入路径改写：算法实现、默认超参数、随机种子、采样协议、JSON schema、评分规则与文件哈希均未改变。

## 1. 一句话结论

**57 个文件通过 `git mv` 迁移**（33 个源码模块 + 23 个测试 + 1 个评测模块）；`efficient_llm/evaluation.py` 折入 `efficient_llm/evaluation/` 包并在包根**重新导出同名 API**（`validate_rows` / `evaluate_gsm8k` / `benchmark` / `METHODOLOGY` / `PROMPT_SUFFIX` / `SCHEMA_VERSION`），因此既有调用点无需修改。迁移以外，只新增了目录分层与两个 `__init__` 的导出声明。

## 2. 迁移对应表

### 2.1 源码模块（33）

| 旧路径 | 新模块 |
|---|---|
| `common.py` | `efficient_llm/core/common.py` |
| `eval_gsm8k.py` | `efficient_llm/evaluation/legacy_gsm8k.py` |
| `efficient_llm/evaluation.py` | `efficient_llm/evaluation/legacy_api.py` |
| `experiment.py` | `efficient_llm/training/runner.py` |
| `experiment_config.py` | `efficient_llm/training/config.py` |
| `experiment_sampling.py` | `efficient_llm/training/sampling.py` |
| `experiment_placement.py` | `efficient_llm/training/placement.py` |
| `experiment_initialization.py` | `efficient_llm/training/initialization.py` |
| `experiment_runtime.py` | `efficient_llm/training/runtime.py` |
| `experiment_dev.py` | `efficient_llm/training/dev_eval.py` |
| `experiment_evaluation.py` | `efficient_llm/training/evaluation_runner.py` |
| `experiment_screening.py` | `efficient_llm/training/screening.py` |
| `experiment_continuation.py` | `efficient_llm/training/continuation.py` |
| `experiment_epoch_checkpoints.py` | `efficient_llm/training/epoch_checkpoints.py` |
| `train.py` | `efficient_llm/training/sft.py` |
| `merge_lora.py` | `efficient_llm/training/merge.py` |
| `inference.py` | `efficient_llm/training/legacy_inference.py` |
| `tara.py` | `efficient_llm/training/peft/tara.py` |
| `tara_presets.py` | `efficient_llm/training/peft/presets.py` |
| `tara_prepare.py` | `efficient_llm/training/peft/prepare.py` |
| `tara_checkpoint.py` | `efficient_llm/training/peft/checkpoint.py` |
| `tara_formal.py` | `efficient_llm/training/peft/formal.py` |
| `tara_formal_runtime.py` | `efficient_llm/training/peft/formal_runtime.py` |
| `tara_formal_eval.py` | `efficient_llm/training/peft/formal_eval.py` |
| `tara_eval_models.py` | `efficient_llm/training/peft/eval_models.py` |
| `tara_eval_integrity.py` | `efficient_llm/training/peft/eval_integrity.py` |
| `tara_factor_balance.py` | `efficient_llm/training/peft/factor_balance.py` |
| `tara_balance_prepare.py` | `efficient_llm/training/peft/balance_prepare.py` |
| `tara_diagnostics.py` | `efficient_llm/training/peft/diagnostics.py` |
| `experiment_tracking.py` | `efficient_llm/training/tracking/cli.py` |
| `experiment_tracking_records.py` | `efficient_llm/training/tracking/records.py` |
| `experiment_tracking_checkpoints.py` | `efficient_llm/training/tracking/checkpoints.py` |
| `experiment_tracking_hooks.py` | `efficient_llm/training/tracking/hooks.py` |
| `mlflow_tracking_store.py` | `efficient_llm/training/tracking/mlflow_store.py` |

评测模块的兼容性说明：`efficient_llm/evaluation.py` 被折入包后，`efficient_llm.evaluation` 在包根绑定**同一批函数对象**，因此 `efficient_llm.evaluation.evaluate_gsm8k is efficient_llm.evaluation.legacy_api.evaluate_gsm8k`。既有测试对假时钟的 patch 点仍然有效，没有发生"重新实现同名函数"的情况。

### 2.2 测试（23）

| 旧路径 | 新路径 |
|---|---|
| `tests/test_experiment_{config, continuation, dev, dora, epoch_checkpoints, evaluation, initialization, placement, runner, runtime, sampling, screening, stage_budget, stage_runner}.py` | `tests/training/<同名>` |
| `tests/test_tara{,_checkpoint,_diagnostics,_factor_balance,_formal,_preparation,_presets}.py` | `tests/training/peft/<同名>` |
| `tests/test_experiment_tracking_{hooks, management, records}.py`、`tests/test_mlflow_tracking_store.py` | `tests/training/tracking/<同名>` |

测试文件本身除导入路径与仓库根 bootstrap（`sys.path.insert(..., parents[N])` 的 N 随深度调整）外未改写断言；测试函数数量与迁移前一致。

## 3. 保留在仓库根目录的文件及理由

这些是 **historical analysis tooling**：它们读取既有研究产物（`results/`、`research/`、历史 outputs），属于证据链读取器。V1 协议（`configs/benchmark/*.json`、`efficient_llm/evaluation/`、`efficient_llm/inference/perf.py`）在功能上取代了它们，但**不删除**：删除会让历史结论失去可复核的读取路径。

| 文件 | 保留理由 |
|---|---|
| `compare_experiments.py` | 读取历史 PEFT 实验目录做描述性对比 |
| `compare_fulltest.py` | 历史全量测试配对分析（verification protocol 读取器） |
| `gsm8k_full_benchmark.py` | 历史全量评测驱动；已改为导入 `efficient_llm.core.common` |
| `gsm8k_sampling_audit.py` | 历史采样审计；已改为导入 `efficient_llm.training.sampling` |
| `experiment.py` | 轻量转发 shim，保留 `python experiment.py ...` 旧调用方式；实现位于 `efficient_llm.training.runner` |

这五个文件**不新增功能**。它们引用的历史产物若不存在（如未发布的 checkpoint/raw），运行时手工报错，不会自动下载或重建。

## 4. 迁移中移除的重复实现

`benchmark_transformers.py` / `benchmark_vllm.py` / `benchmark_inference_optimization.py` 的测量逻辑并入 `efficient_llm/inference/perf.py`：

- warmup 生成早于任何测量，且**不计入**汇总；
- p95 使用 nearest-rank 规则（`sorted[ceil(0.95n)-1]`）；
- RSS 采样移植自 `common.MemoryMonitor` 与 `benchmark_vllm.rss_tree`，同为进程树求和（**可能重复计入共享页**）；
- 服务端原生 timings 原样保留，并声明**不可跨后端比较**。

**状态：已迁移并已删除。** 三个根目录脚本已用 `git rm` 移除；其测量语义由 `efficient_llm/inference/perf.py` 承载，并由 `tests/evaluation/test_perf.py`（13 项）覆盖。

随之调整的测试：`tests/test_answer_extraction.py` 中原 `BenchmarkContractTests.test_method_records_actual_requests_with_mocked_http` 直接导入 `benchmark_vllm.main` 并断言 mock HTTP 约定，脚本删除后该用例移除（17 → 16 项）；同一约定（非流式、token 仅取 HTTP `usage`、按 case 的请求数、warmup 不计入汇总）改由 `tests/evaluation/test_perf.py` 覆盖。

## 5. 语义保持约束

本次重构**不改变**：

- TaRA / LoRA / DoRA 的数学实现与数值路径；
- 默认超参数（rank、alpha、learning rate、batch、accum、max length 等）；
- 随机种子与采样协议（含 `data_seed`、split 选取顺序）；
- JSON schema、字段命名与 run record 结构；
- 评判规则、答案抽取规则、prompt 模板；
- 既有产物的文件哈希与 `results/` 冻结内容。

**仅改变**：模块的导入路径，以及项目根目录的推导方式。原 `ROOT = Path(__file__).resolve().parents[N]` 在迁移后深度变化，必须相应修正；这正是下一节问题的来源。

## 6. 教训：深度变化让 ROOT 推导与安全守卫同时失效

这是本轮真实发生、并已被修复的事故，记录以备复现：

**现象。** 模块从仓库根搬到 `efficient_llm/<pkg>/<sub>/` 后，`Path(__file__).resolve().parents[N]` 里的 N 不再指向仓库根。有的模块因此把 `efficient_llm/core/` 当成项目根，产生了形如 `efficient_llm/core/configs/...` 的**伪根目录**；同时，"目标路径必须位于项目内"的安全守卫也一并失效，因为它比较的基准根已经错了。结果是 **71 个测试错误**，且错误呈现为"文件找不到"而非"路径越界"，很容易被误判为数据缺失。

**为什么危险。** 伪根目录不是一个立即崩溃的错误：它会安静地创建错位的目录、写入错位的产物，并让守卫认为一切合法。这比直接抛异常更难察觉。

**修复方式。**

1. `efficient_llm/core/common.py` 导出**唯一的** `ROOT`（`parents[2]`，由该文件自身位置推导），作为项目根的唯一事实；
2. 其余模块**一律从 `efficient_llm.core.common` 导入 `ROOT`**，不再各自用 `parents[N]` 重新推导；
3. 安全守卫的基准根同步改为该导入值，**守卫本身没有被削弱或绕过**——只是把基准根从"各模块自算"改成"唯一来源"。

**遗留的小分歧（如实记录）。** `efficient_llm/config.py` 仍保留自己的 `ROOT = parents[1]`（位于 `efficient_llm/` 下，结果相同）。两者目前一致，但这是两个来源；统一到一个来源是后续可做的小清理，不影响当前行为。

## 7. 未迁移项

**没有遗漏的 `git mv` 迁移**，但**存在尚未改写的旧式导入**，如实列出如下（这是本节的真实结论，不是"清理干净"）。

确认方式与实际结果：

```bash
# 旧式顶层导入（`import common` / `from common import`）
grep -rn "^import common$\|^from common import" --include=*.py . | grep -v "\.venv"
# 旧模块名的导入
grep -rn "from experiment_\|import experiment_config\|import experiment_evaluation" --include=*.py . | grep -v "\.venv"
```

**旧式顶层导入：已全部改写完毕。** 下列位置在迁移后被发现仍引用旧顶层模块名，现已改写为包路径（仅改导入行，未改逻辑）：

| 位置 | 原导入 | 现导入 |
|---|---|---|
| `compare_fulltest.py` | `from experiment_evaluation import ...` | `from efficient_llm.training.evaluation_runner import ...` |
| `gsm8k_sampling_audit.py` | `from experiment_sampling import ...` / `from experiment_runtime import ...` | `from efficient_llm.training.sampling / runtime import ...` |
| `scripts/smoke_lora_continuation.py` | `from common / experiment_config / experiment_continuation import ...` | `efficient_llm.core.common / training.config / training.continuation` |
| `efficient_llm/backends.py` | `importlib.import_module("common")` | `importlib.import_module("efficient_llm.core.common")`（否则真实 0.8B `generate` 直接失败） |
| `benchmark_transformers.py` | `from common import ...` | 不适用：该脚本已删除（第 4 节） |

校验方式（实际执行，非仅语法解析）：`compare_fulltest.py`、`gsm8k_sampling_audit.py`、`gsm8k_full_benchmark.py`、`compare_experiments.py`、`scripts/smoke_lora_continuation.py` 的 `--help` 均正常退出。仓库级检索 `grep -rn "from experiment_\|import experiment_config\|import experiment_evaluation\|import common" --include=*.py .` 不再命中旧顶层模块名。

**结论：** 迁移的文件无遗漏，导入改写缺口已闭合；统一 CLI（`efficient_llm.cli`）与 V1 评测路径不依赖这些历史脚本。

## 8. 测试结果

使用隔离训练环境（`torch 2.10.0+cpu` / `transformers 5.3.0` / `peft 0.18.1`）：

| 入口 | 结果 |
|---|---|
| `.venv-train/bin/python -B scripts/run_unit_tests.py` | `Ran 791 tests ... OK (skipped=14)` |
| `python3 -m unittest discover -s tests/evaluation -t .`（无 torch） | `Ran 125 tests ... OK` |
| `python3 -m unittest discover -s tests/quantization -t .`（无 torch） | `Ran 96 tests ... OK` |
| `python3 -m unittest discover -s tests -p 'test_lab_*.py'`（无 torch） | `Ran 40 tests ... OK` |

重构前基线为 507 项（14 项跳过）；重构后 791 项通过、14 项跳过（新增 `tests/data` 的 Protocol V1 冻结测试）。**跳过的 14 项与基线完全一致**，全部是需要显式 opt-in 的真实训练 / 真实 MLflow / 真实 SQLite 集成测试，因此没有测试被静默丢失或静默跳过。

本轮新增的离线测试（量化框架、4B/9B 路线、实验配置 schema）与被移动测试的通过数分开统计；移动测试断言的**内容**应与迁移前一致，若出现数量差异，属于迁移副作用，需要单独解释而不是计入"通过"。
