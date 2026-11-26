# Efficient LLM Lab：运行入口与研究边界

## 1. 定位与已实现范围

本仓库从 0.8B CPU PEFT 研究渐进扩展，不替换既有训练入口，也不将历史测量冒充新模型结果。

| 模型 ID | 默认后端 | 当前用途与边界 |
|---|---|---|
| `qwen35-0.8b` | `transformers` | 本地 FP32 模型；保留既有 LoRA / TaRA / DoRA、评测与 MLflow 证据链。历史 vLLM 服务仍使用独立环境。 |
| `qwen35-4b` | `llama_cpp` | 已在 WSL2 CPU 上实际加载 Q4_K_M，并完成生成与判题。使用固定的 llama-server，Python 仅调用 HTTP API。 |
| `qwen35-9b` | `llama_cpp`，`enabled: false` | 未来探索占位；当前禁止运行，不下载模型。 |

这里的 `llama_cpp` 是后端标识，**不是安装或导入 `llama-cpp-python`**。集成入口没有实现 PTQ 校准、逐层敏感度分析、混合精度搜索、GGUF 转换或量化构建；选择某个已有 GGUF 不等于实现了这些研究方法。公共配置中的 Q4_K_M 只是预期标签，必须核对实际文件。

[README](<../README.md>) 保留完整历史结果；[复现指南](<../REPRODUCIBILITY.md>)、[研究首页](<../research/README.md>) 与 [MLflow 指南](<../MLFLOW_TRACKING.md>) 继续管理 0.8B 训练与追踪，统一 CLI 不提供训练或 tracking 子命令。

## 2. 环境隔离与本地资产

### 2.1 4B 独立评测环境

从本仓库根目录操作。按 [Python 环境说明](<PYTHON_ENVIRONMENT.md>) 建立 `.venv-cpu`，它不依赖旧项目的 `site-packages` 或 `.pth` 桥接。注册、Preflight 和 HTTP 客户端仅用标准库；真实 V1.1 样本的 Parquet 读取和 MATH 等价性判定需要该环境中的锁定依赖。0.8B Transformers、训练和历史 vLLM 的环境保持分离。

安装已实测的上游 Linux x86-64 CPU 发行包，只解包到本仓库忽略的目录，不要求 `sudo`，不下载模型：

```bash
bash scripts/install_llama_cpu.sh
# 也可传入已下载的官方归档；安装器始终校验 SHA-256。
# bash scripts/install_llama_cpu.sh /path/to/llama-b12257-bin-ubuntu-x64.tar.gz
```

固定版本是 `b12257`（`17701e48d7fa3b7dac949cb9e5e6d241a382333c`）；二进制位于 `third_party/llama.cpp/bin/llama-server`，不使用 PATH 上的同名程序。构建参数、真实性边界及测量见 [4B CPU 验证记录](<CPU_4B_VALIDATION_20261118.md>)。

### 2.2 配置格式和路径规则

[公共注册表](<../configs/models.json>) 不包含私有模型路径；[本地模板](<../configs/local.example.json>) 使用 `${QWEN35_08B_MODEL}` 和 `${QWEN35_4B_GGUF}`。先复制模板：

```bash
cp -n configs/local.example.json configs/local.json  # 保留已有本地配置

# 只运行 4B 时，只需设置这一变量；路径须指向已存在的 .gguf 文件。
export QWEN35_4B_GGUF='/path/to/existing/qwen3.5-4b.gguf'

# 要运行 0.8B 时才需要它；须指向已存在的完整本地模型目录。
# export QWEN35_08B_MODEL='/path/to/existing/0.8b-snapshot'
```

本地配置由 [忽略规则](<../.gitignore>) 排除，模板例外保留。每次仅解析所选模型的 override，因此选择 4B 不要求解析 0.8B 的环境变量，反之亦然。所选路径中未解析的变量会报错，不会触发下载。相对模型/adapter 路径以**定义该字段的配置文件所在目录**为基准，不以终端当前目录为基准；推荐显式绝对路径变量减少歧义。

本地 override 的顶层格式为 `{"models": {"qwen35-4b": {...}}}`。模型字段由 [配置实现](<../efficient_llm/config.py>) 校验：

- `backend`：`transformers`、`vllm` 或 `llama_cpp`。
- `model_path`：Transformers/vLLM 为本地目录；llama_cpp 为已存在的 `.gguf` 文件。即使 HTTP 服务已启动，CLI 也要求本地资产路径通过检查。
- `adapter_path`：可选本地目录，仅支持 Transformers；HTTP 客户端不替服务端加载 adapter。
- `base_url`、`served_model`：HTTP API 基址与 `/v1/models` 中可见的服务别名。4B 模板为 `http://127.0.0.1:8080/v1`、`qwen35-4b`。
- `threads`、`context_length`：正整数；模板为 4 线程、2048 上下文。`server-command` 使用这两个值；对独立启动的 HTTP 服务，实际参数取决于该进程。`--check-server` 可观察服务报告的上下文长度，不能确认线程数。
- `llama_server_path`：通常维持 `null`，使用仓库内固定安装位置；可在本地配置覆盖。覆盖后需自行核对构建版本和参数兼容性。
- `seed` 默认 3407；`revision` 和 `quantization` 是来源声明。`benchmark-run` 记录本地 GGUF 的 SHA-256，仍不能证明远程服务加载的是相同字节。

`models` 仅打印公共注册表，不加载模型；其余子命令默认选择 `qwen35-4b`。为可复现性，示例仍显式指定模型 ID。

## 3. 4B：准备、打印启动命令、再调用

### 3.1 检查本地配置

```bash
.venv-cpu/bin/python -m efficient_llm.cli models
.venv-cpu/bin/python -m efficient_llm.cli preflight --model qwen35-4b --local-config configs/local.json
.venv-cpu/bin/python -m efficient_llm.cli server-command --model qwen35-4b --local-config configs/local.json
```

不加 `--check-server` 的 Preflight 只检查本地路径和配置，不加载 GGUF，也不自动启动服务。`server-command` **只打印 shell 命令，不执行**；在专用终端审阅并执行它，停止时按 Ctrl-C。生成的命令只接受 loopback `/v1` 地址，不要把未认证的验证服务暴露到网络。

默认是 CPU 4 线程（生成和 prefill）、2048 上下文、单槽、无 prompt cache / RAM cache / context shift，使用模型内嵌的 Jinja 模板。服务用 `--reasoning auto --reasoning-format deepseek` 允许请求控制 Thinking，评测请求显式关闭；不要把服务的 `auto` 误解为评测的 Thinking 模式。该配置只是可复现的首条链路，未做线程或上下文调优。

### 3.2 手动启动服务后检查

在另一终端审阅并执行打印出的命令，等待服务加载成功，再回到仓库根目录：

```bash
python -m efficient_llm.cli preflight --model qwen35-4b \
  --local-config configs/local.json --check-server
```

llama.cpp 的 `--check-server` 检查 `/health`、`/v1/models` 和 `/props`，记录构建版本、上下文、并行槽、报告的模型信息和模板 SHA-256。它不生成 token；**服务报告的路径与本地文件一致也不等于 API 证明了已加载字节的哈希**。保留服务启动日志和本地文件哈希。vLLM 只做 `/v1/models` 别名检查。

### 3.3 三个真实调用入口

以下命令只在资产和服务准备好后手动执行；不代表已完成的验证。

```bash
python -m efficient_llm.cli generate --model qwen35-4b --local-config configs/local.json \
  --prompt 'Compute 2 + 3. End with #### <number>.' --max-new-tokens 32 \
  --output outputs/lab/4b-generate.json

python -m efficient_llm.cli evaluate --model qwen35-4b --local-config configs/local.json \
  --dataset data/fixtures/gsm8k_smoke.json --limit 2 --max-new-tokens 64 \
  --output outputs/lab/4b-smoke.json

python -m efficient_llm.cli benchmark --model qwen35-4b --local-config configs/local.json \
  --prompt 'Compute 2 + 3. End with #### <number>.' \
  --warmup 1 --repeats 3 --max-new-tokens 32 --output outputs/lab/4b-benchmark.json
```

这三个短入口默认 32 个生成 token；下文的 `benchmark-run` 默认使用协议预算 512。上限小于上下文长度不代表“prompt + 输出”一定放得下；非 Smoke 的长输入仍需单独控制。

`--output` 必填，父目录可创建，但已有文件拒绝覆盖；复跑请使用新的 run 名称。HTTP 使用非流式 chat completions，默认 `temperature=0`、配置 seed，并请求关闭 Thinking。错误不会被替换成零耗时或零 token 的成功样本。

### 3.4 V1.1 的 24 题 Smoke（不是正式分数）

确认 [冻结数据与资产](<ASSETS.md>) 均在本机；显式设置 `QWEN35_DATASETS` 指向存放数据集的本地目录。使用独立的 `.venv-cpu`：

```bash
env -u PYTHONPATH -u PYTHONHOME OPENBLAS_NUM_THREADS=1 \
  .venv-cpu/bin/python -s -B -m efficient_llm.cli benchmark-run \
  --model qwen35-4b --local-config configs/local.json --tier smoke \
  --resume outputs/lab/4b-smoke-journal --output outputs/lab/4b-v1_1-smoke.json
```

这不是 `--fixtures`：四个任务分别读取冻结 dev 清单前 6 行。V1.1 向 llama-server 发送 `max_tokens=512`、`temperature=0`、`top_p=1`、`top_k=0`、`seed=3407` 和 `enable_thinking=false`。运行中断时，保留同一个 `--resume` 目录；输出文件已经存在则指定新路径。Journal 会检查模型/后端、协议与数据身份；不要将同一 journal 给多个并发进程使用。最后的 JSON 含 `per_task.<任务>.samples`、实际 token 计数、停止原因、判题和服务 timings；四任务应分开解读。

### 3.5 BF16 与 Q4_K_M：MATH dev 配对诊断

结果、量化资产来源和评分口径见[部署研究报告](<../research/stage_inference.md>)。先设置 `QWEN35_4B_GGUF`、`QWEN35_4B_BF16_GGUF` 和 `QWEN35_DATASETS`。二选一启动后端，每个服务须使用 llama.cpp `b12257-17701e48d`、单槽、4 线程、4096 上下文；确认服务的路径、模板及别名与本地文件匹配。BF16 must be a GGUF, not an HF snapshot.

```bash
# 仅打印启动命令；手动运行打印出的命令后才能调用 benchmark-run。
.venv-cpu/bin/python -m efficient_llm.cli server-command \
  --model qwen35-4b --local-config configs/math-pair.json

# 示例：对当前运行的 Q4 服务执行 Off 臂（24 个 dev 样本，1024 tokens）。
.venv-cpu/bin/python -m efficient_llm.cli benchmark-run \
  --model qwen35-4b --local-config configs/math-pair.json --tier smoke --math-pair off \
  --resume outputs/lab/math-off-q4-journal --output outputs/lab/math-off-q4.json
```

BF16 使用 `qwen35-4b-bf16`，另选 journal 与输出路径。`--math-pair on` 使用冻结 dev 前 6 题、1536 tokens，不能与 Off 合并；`--probe-only` 只执行模板 Thinking 门禁。每臂应使用独立 journal。四项全量的不同协议使用 `--tier full`，不传 `--math-pair`；历史 Q4 1024-token 比较须显式指定 `--max-new-tokens 1024`。这些是手动运行示例，文档检查不执行推理。

## 4. 0.8B 与既有 vLLM 的衔接

使用已准备的 0.8B 本地快照及兼容训练解释器：

```bash
export QWEN35_08B_MODEL='/path/to/existing/0.8b-snapshot'
python -m efficient_llm.cli preflight --model qwen35-0.8b --local-config configs/local.json
python -m efficient_llm.cli generate --model qwen35-0.8b --local-config configs/local.json \
  --max-new-tokens 32 --output outputs/lab/08b-generate.json
```

需要 adapter 时，在本地 0.8B override 中显式增加 `adapter_path`。此路线复用 [核心运行时](<../efficient_llm/core/common.py>) 的 CPU FP32 加载与生成；模型加载发生在构造后端时，不计入共享评测的逐请求延迟，后端元数据另记加载耗时。原有训练、合并、tracking 和详细实验预算仍使用原入口，不会因统一 CLI 自动运行。

统一适配层也支持 `vllm` HTTP：操作者在本地 override 设置 `backend: "vllm"`、本地模型目录、`base_url`、`served_model`，并在独立环境手动启动既有 vLLM 服务。`server-command` 不支持 vLLM；不要把 llama-server 参数用于 vLLM，也不要认为客户端设置了线程和上下文就改变了已运行的服务。运行时 LoRA 不在此 HTTP 客户端的实现范围内。

## 5. 数据、质量与性能必须分开解读

### 5.1 两题 fixture 不是官方 GSM8K 成绩

[data fixture](<../data/fixtures/gsm8k_smoke.json>) 只有两道自造算术题，ID 为 `synthetic-smoke-*`，不是官方 GSM8K 切分，也不是随机抽样。它仅验证输入、请求、答案提取和 JSON 输出调用链；即使 2/2 也不能称为模型 GSM8K 准确率或量化无损。

`evaluate` 读取操作者提供的本地 JSON 列表或 JSONL，不下载数据。每条需要唯一、显式的 `sample_id`、非空 `question`、字符串 `answer`；答案须有可解析的 `#### <number>`。选取文件顺序前 `--limit` 条，默认 2、CLI 最大 32；请求条数超过文件长度会报错。选中记录在加载模型/发送请求前验证，保留文件 SHA256 与选取规则，不自动生成 ID。

共享评测复用 [原答案提取协议](<../efficient_llm/evaluation/legacy_gsm8k.py>)，prompt 为原问题加逐步解题与 `#### <number>` 指令。输出将 `quality`（ID、正确数、准确率、提取失败数）与 `performance` 分开；每样本保留输出文本、预测、token 数、finish reason 与 `limit_hit`。达到 token 上限不必然代表答案被截断，但长度混杂必须报告；未知停止/计数信息不应默认为未触顶。

跨模型质量对比要求相同样本 ID、原始数据、顺序/抽样、prompt、thinking 设置、答案提取和生成预算；不同 tokenizer 的同一 token 上限也不是相同算力预算。小样本不能证明等价、非劣或可推广的准确率提升。

### 5.2 性能口径

[共享评测实现](<../efficient_llm/evaluation/report.py>) 是串行、非流式、单客户端调用，不是并发压测或持续批处理实验：

- 外层 `time.perf_counter` 记录每次 `backend.generate` 墙钟时间，包含客户端/适配层开销；HTTP 包含传输、排队、prefill、decode，不是纯 decode 时间。模型加载和答案评分不计入逐次延迟，后端自己的计时另保留。
- `benchmark` 默认 warmup 1 次、测量 3 次；`warmup_runs` 与 `measurements` 分开，warmup 不进入汇总。CLI 将 warmup 限制在 0–10、repeats 限制在 1–100。三次测量仅是小型检查，不足以稳定估计尾延迟。
- 延迟汇总提供 mean、median、min、max、nearest-rank p95；3 次时 p95 即最大值。
- 吞吐率为“测量阶段总输出 token / 测量调用墙钟时间之和”，不是逐请求速率平均、decode-only tok/s 或服务最大吞吐率。重复相同 prompt 可能受到服务端 prefix/prompt cache 影响，warmup 不代表所有缓存已预热。
- Transformers 使用真实序列长度；HTTP 只用服务返回的 `usage`。未知计数保留 `null`，任何测量样本未知时，对应总数/速率也为 `null`；不按字符数估算 token，不补零。
- 统一入口不测 TTFT、TPOT 或进程/服务端内存：`ttft_seconds`、`tpot_seconds`、`rss_bytes` 为 `null`。服务端特有字段保留于 `backend_metrics`，不强行映射为跨后端同口径指标，也不把客户端 RSS 当成服务端内存。

历史 [0.8B 优化报告](<../results/INFERENCE_OPTIMIZATION.md>) 的 streaming TTFT、APC 和进程树 RSS 有独立方法；不得与此非流式 smoke benchmark 直接混合、叠加收益或据此声称 4B 已达到相同效果。

### 5.3 每个正式实验至少另行记录

- 模型来源、许可、确切 revision；GGUF 文件名、字节数、SHA256、实际量化方案及其构建/校准来源，adapter 身份及训练 lineage。
- llama.cpp/vLLM/Transformers 的版本或 commit、编译 flags、CPU 指令集、Python/依赖版本；模型 API alias 不是构建身份。
- 物理硬件、WSL/系统与内存限制、线程数/亲和性、上下文长度、并行槽/并发数、KV cache 类型及预算、实际启动命令。
- chat template、thinking 是否实际关闭、prompt/token 长度、seed、sampling 和停止条件、冷启动/模型加载是否计时。
- cache 开关、冷热状态、prefix 复用、warmup 内容/次数、测量重复次数/顺序、后台负载与漂移；比较时保持或显式说明差异。
- 数据文件 hash、来源、完整样本 ID、提取协议、质量结果和长度触顶比例；内存/TTFT 若另测，明确工具、采样间隔与边界。

V1.1 `benchmark-run` 记录本地 GGUF 哈希、服务报告的版本/模板和逐样本数据，不声称认证服务所加载的字节，也不会测量服务进程 RSS。输出可能含生成文本和本地元数据；公开前检查隐私，不提交原始 outputs。

## 6. 验证与交接口径

```bash
# 既有 0.8B 离线 synthetic/mock/JSON 检查
python scripts/run_unit_tests.py

# 新增 unified lab 的离线 mock / config / evaluation 测试
python -m unittest discover -s tests -p 'test_lab_*.py'
```

本阶段的真实 4B 数据和测量边界见 [4B CPU 验证记录](<CPU_4B_VALIDATION_20261118.md>)。更早的 [框架升级验证报告](<VALIDATION_20261117.md>) 保留旧单元测试及最小真实 0.8B 验证；不要与本次 4B 结果混用。9B 保持禁用。
