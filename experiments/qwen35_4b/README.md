# Qwen3.5-4B：部署实验与历史路线

**当前阶段：** 已完成社区 Q4_K_M 四项全量评测，以及本地 BF16 GGUF / 社区 Q4_K_M 在 MATH dev 上的配对诊断。见[部署结果与来源](<../../research/stage_inference.md>)和[现行启动与评测指南](<../../docs/EFFICIENT_LAB.md>)。现有计划 JSON 不是这批运行的结果，保持原样。

以下为首次部署前的历史设计记录，NOT RUN 和当时资源状态仅描述设计阶段，不是项目现状；复跑请使用上面的现行指南。尚未完成自主 PTQ、逐层敏感度或混合精度算法，也未核实社区文件与本地 BF16 完全同源。

历史硬件与预算：

| 项 | 值 | 来源 |
|---|---|---|
| CPU | Intel Core i5-12500H，16 逻辑 CPU / 8 核 2 线程 | `lscpu` |
| GPU | 无独立 GPU → `--n-gpu-layers 0` 是强制的 | — |
| WSL2 内存上限 | `MemTotal` = 7,991,488 KiB = **7.62 GiB**（Available ≈ 6.6 GiB），swap 2 GiB | `/proc/meminfo` |

---

## DONE（真实存在、可复核）

| 内容 | 位置 | 性质 |
|---|---|---|
| 模型注册项 `qwen35-4b`：`backend=llama_cpp`、`base_url=http://127.0.0.1:8080/v1`、`served_model=qwen35-4b` | [configs/models.json](../../configs/models.json) | 配置，不含机器路径 |
| 私有路径模板 `${QWEN35_4B_GGUF}` | [configs/local.example.json](../../configs/local.example.json) | 模板；实际 `configs/local.json` 被忽略规则排除 |
| HTTP 后端（OpenAI chat completions，非流式）+ mock 测试 | [efficient_llm/backends.py](../../efficient_llm/backends.py) | 真实代码 |
| `preflight` / `server-command` / `generate` / `evaluate` / `benchmark` 五个子命令 | [efficient_llm/cli.py](../../efficient_llm/cli.py) | 真实代码 |
| 不使用模型即可打印启动命令 `server-command` | 同上 | 真实代码；只打印，不执行 |
| GGUF 元数据解析器（version / tensor 数 / `general.architecture` / `general.file_type` / SHA256，越界安全） | [efficient_llm/quantization/gguf.py](../../efficient_llm/quantization/gguf.py) | 真实代码，纯 stdlib、离线 |
| 量化方法注册表（9 项，全部 `status="planned"`） | [efficient_llm/quantization/registry.py](../../efficient_llm/quantization/registry.py) | 真实代码，无实现 |
| 校准池接线：`CalibrationPlan` 原样嵌入 `CalibrationPool.provenance()` | [efficient_llm/quantization/calibration.py](../../efficient_llm/quantization/calibration.py) | 真实代码；选择逻辑唯一来源是 `efficient_llm.data` |
| 校准池状态诚实上报 | `efficient_llm.quantization.calibration.pool_status()` | 当前 `status="not_generated"`（离线无上游数据） |
| 本目录 7 份 schema 校验通过的实验配置 | `configs/*.json` | 计划，不是结果 |
| loopback mock 服务端到端的 CLI 测试（含 alias 预检、两题评分、warmup 分离） | [tests/test_lab_config_cli.py](../../tests/test_lab_config_cli.py) | 真实测试，**mock 答案不是模型结果** |

配置校验（离线，不加载模型）：

```bash
cd <repo-root>      # 仓库根目录；本文不写死机器路径
python3 experiments/validate_configs.py -v
python3 -m unittest discover -s tests/quantization -t .
```

## NOT RUN（本机缺失的东西，不要当成"已完成"）

| 缺失项 | 实测状态 | 影响 |
|---|---|---|
| `llama-server` 二进制 | `which llama-server` → 未找到；PATH 中没有 | 无法启动任何 4B 服务 |
| 支持 Qwen3.5 GGUF 架构的 llama.cpp 构建 | 无 | 架构/chat template 兼容性**完全未验证** |
| Qwen3.5-4B GGUF 文件 | 本机不存在（仓库**不会**下载） | 无法 preflight 通过、无法生成 |
| 4B 真实生成 / 评测 / benchmark | **未执行** | 没有 4B 准确率、延迟、内存数字 |
| V1 协议配置 `configs/benchmark/*.json` | **已存在**（`v1` / `smoke` / `standard_v1` / `full` / `calibration_v1`） | 配置已指向真实 tier 名并通过校验 |
| V1 split manifest | `manifest_status` 全部 `not_generated` | **只阻塞 standard / full**；smoke/integration 不受影响 |
| 每层敏感度 / 混合精度 | `run_layer_sensitivity` 抛 `NotImplementedError` | 见 [量化路线图](../../docs/QUANTIZATION_ROADMAP.md) |

`configs/*.json` 中所有 `expected_bytes_approx` 都是 **PREDICTED, NOT MEASURED**（字段 `expected_bytes_basis` 写明推导方式）。真实的 `gguf_file_bytes` 只能由 GGUF 解析器报告。

## FUTURE（研究计划，当前无任何实现）

- Q4_K_M / Q5_K_M / Q8_0 / Q3_K_M 四臂的 V1 standard 对比 → 需要真实 GGUF + 已生成的 V1 manifest。
- 校准式 PTQ（RTN / GPTQ / AWQ）→ 数学未实现，且 CPU 16 GiB 级内存下单层重构都可能放不下。
- 逐层敏感度排序 → 混合精度分配 → 需要先有一份真实 Q4_K_M 基线。
- F16 参考臂 → **本机结构上不可行**（预测 ≥8.0e9 B > 7.62 GiB），在配置里被明确标为 `blocked` 而不是静默删除。

---

## 第一次真实实验的完整命令序列

> 全部命令都**没有**被执行过。步骤顺序是设计约束：身份先于数字。

### 0. 前置条件（操作者手工完成，仓库一概不做）

**软件 — llama.cpp 构建**（仓库外构建，不要装进本仓库或训练环境）：

```bash
cd /path/outside/this-repo
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8 --target llama-server
./build/bin/llama-server --version    # 记录版本/commit，写进实验记录
./build/bin/llama-server --help       # 先确认下面用到的 flag 都存在！
```

`server-command` 生成的命令使用 `--jinja` 与 `--chat-template-kwargs '{"enable_thinking":false}'`。
**这两个 flag 是否存在于你的构建，本仓库无法验证**（本机没有二进制）。若 `--help` 中缺失，必须改用该构建支持的等价方式，并在记录中写下实际使用的参数——不要静默删掉 thinking 开关继续跑。

**模型产物**（用户自行获取，仓库不下载、不校验来源真实性）：

```bash
export QWEN35_4B_GGUF='/abs/path/to/qwen3.5-4b-XXXX.gguf'
```

**环境变量清单**（其余一律不需要）：

| 变量 | 必需 | 用途 |
|---|---|---|
| `QWEN35_4B_GGUF` | 是 | 主臂 GGUF（Q4_K_M） |
| `QWEN35_4B_GGUF_ALT` | 第二臂起 | 其它量化臂（Q5_K_M / Q8_0 / Q3_K_M）。配置里 `artifact_path_env` 已区分，**要么设此变量，要么给每臂一份 local override** |
| `QWEN35_08B_MODEL` | 否 | 跑 0.8B 才需要 |
| `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1` | — | CLI 内部已设置 |

本地配置：`configs/local.json`（被忽略规则排除）已存在。若从零开始：`cp -n configs/local.example.json configs/local.json`。

**内存预算检查**（在启动服务之前做，不要靠猜）：权重 + KV cache + 运行时开销 < 7.62 GiB。KV 预算随 `--ctx-size` 线性增长，所以**改变 ctx 会让该臂与其它臂不可比**。

### 1. 只验证配置（不加载模型、不联网）

```bash
cd <repo-root>      # 仓库根目录
python3 -m efficient_llm.cli models
python3 -m efficient_llm.cli preflight   --model qwen35-4b --local-config configs/local.json
python3 -m efficient_llm.cli server-command --model qwen35-4b --local-config configs/local.json
```

`preflight` 只确认本地 `.gguf` 存在并报告 `llama-server` 是否在 PATH。**存在 ≠ 能加载**。

### 2. 记录产物身份（在相信任何量化标签之前）

```bash
python3 - <<'PY'
import json, os
from efficient_llm.quantization.gguf import inspect_gguf, describe_file_type
info = inspect_gguf(os.environ["QWEN35_4B_GGUF"])
print(json.dumps({**info.as_dict(), "file_type_scheme": describe_file_type(info.file_type_id)}, indent=2))
PY
```

要抄进实验记录的事实：`sha256`、`file_bytes`、`version`、`tensor_count`、`architecture`（声明值）、`file_type_label`（声明值）。
`verified_by_container` 永远为 `false`：标签是打包者写的声明，不是逐张量验证。公共注册表里的 "Q4_K_M (verify actual artifact)" 正是这个意思。

### 3. 启动服务（第二个终端，人工审阅后执行）

```bash
llama-server --model "$QWEN35_4B_GGUF" --alias qwen35-4b \
  --host 127.0.0.1 --port 8080 --threads 4 --ctx-size 2048 \
  --n-gpu-layers 0 --parallel 1 --jinja \
  --chat-template-kwargs '{"enable_thinking":false}'
```

保留该终端日志——它是"实际加载了哪个文件、哪个构建"的唯一证据。API alias 只是别名，证明不了文件身份。

### 4. 检查 API，然后取最小测量

```bash
python3 -m efficient_llm.cli preflight --model qwen35-4b --local-config configs/local.json --check-server

python3 -m efficient_llm.cli generate  --model qwen35-4b --local-config configs/local.json \
  --prompt 'Compute 2 + 3. End with #### <number>.' --max-new-tokens 32 \
  --output outputs/lab/4b-generate-YYYYMMDD.json

python3 -m efficient_llm.cli evaluate  --model qwen35-4b --local-config configs/local.json \
  --dataset data/fixtures/gsm8k_smoke.json --limit 2 --max-new-tokens 64 \
  --output outputs/lab/4b-smoke-YYYYMMDD.json

python3 -m efficient_llm.cli benchmark --model qwen35-4b --local-config configs/local.json \
  --prompt 'Compute 2 + 3. End with #### <number>.' --warmup 1 --repeats 3 \
  --max-new-tokens 32 --output outputs/lab/4b-benchmark-YYYYMMDD.json
```

`--output` 拒绝覆盖已有文件：复跑请换新名字。两题 fixture 是自造题，**即使 2/2 也不是 GSM8K 准确率**。该入口不测 TTFT/TPOT/服务端内存，未测项为 `null`。

### 5. 首个真实实验（本目录配置的用途）

```bash
# 冒烟整合：先证明链路通，再谈量化
python3 experiments/validate_configs.py -v
# 五份 planned 配置在 prerequisites 全部满足前会显示 blocked：
#   - llama.cpp 构建未记录
#   - GGUF 未提供
#   - standard/full 档需要已生成的 V1 split manifest；smoke 档不需要
```

在 V1 产物就绪前，**不要**用 fixture 结果填写 `benchmark-protocol-v1` 的任何准确率字段。

---

## 本目录配置一览

| 文件 | 臂 | status | 说明 |
|---|---|---|---|
| [4b-smoke-integration-001.json](configs/4b-smoke-integration-001.json) | 任一 | planned | 最先跑：2 题 fixture，只验证链路 |
| [4b-q4km-rebaseline-001.json](configs/4b-q4km-rebaseline-001.json) | Q4_K_M 4bit/g256 | planned | 设计点基线 |
| [4b-q5km-near-lossless-001.json](configs/4b-q5km-near-lossless-001.json) | Q5_K_M 5bit/g256 | planned | 近无损对照 |
| [4b-q8-loadnearbreference-001.json](configs/4b-q8-loadnearbreference-001.json) | Q8_0 8bit/g32 | planned | 7.62 GiB 内最后可容臂 |
| [4b-q3km-lowbit-stress-001.json](configs/4b-q3km-lowbit-stress-001.json) | Q3_K_M 3bit/g256 | planned | 低比特压力臂；变差也是结果 |
| [4b-f16-reference-arm-001.json](configs/4b-f16-reference-arm-001.json) | F16 | **blocked** | 权重预测 ≥8.0e9 B > 7.62 GiB，本机不可行 |
| [4b-mixed-precision-plan-001.json](configs/4b-mixed-precision-plan-001.json) | 混合精度 | **blocked** | 敏感度/分配/GGUF 写入均未实现 |

配置里 `results.status` 一律是 `"not_run"`，且校验器**拒绝**任何非 `null` 的指标字段——配置文件在结构上就无法承载编造的数字。

## 已知测量边界（引用现有文档，不重复）

- 串行、非流式、单客户端：不是并发压测；`latency` 含传输与 prefill。
- 不同 tokenizer 下"相同 `max_new_tokens`"不是相同算力预算。
- 跨臂比较需要完全相同的样本 ID、prompt、抽取规则、生成预算与服务端参数。
- 详见 [Efficient Lab 指南 §5](../../docs/EFFICIENT_LAB.md) 与 `docs/BENCHMARK_PROTOCOL_V1.md`（由 `benchmark-builder` 提供；文件就绪前不加链接，避免死链）。
