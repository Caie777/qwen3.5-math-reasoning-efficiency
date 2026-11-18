# Qwen3.5-4B Q4_K_M：WSL2 CPU 推理验证（2026-11-18）

本次只验证加载、真实生成、判题、记录和恢复。Smoke 是 24 条冻结 **dev** 样本的接线检查，不是正式精度或量化比较。没有运行 Standard 512 题或 Full 模型评测，没有训练、量化搜索、转换或 9B 推理。

## 可复现环境

| 项目 | 实际值 |
|---|---|
| 主机 / WSL | Intel Core i5-12500H，宿主 16 GB RAM；Ubuntu 24.04 x86-64，kernel `6.6.87.2-microsoft-standard-WSL2`；启动前 WSL 可见约 7.6 GiB RAM、2.0 GiB swap |
| Python | CPython 3.12.3，仓库 `.venv-cpu`；PyArrow 26.0.0、NumPy 2.5.4、Math-Verify 0.9.0、SymPy 1.14.0；完整版本和 wheel 哈希见 [CPU 依赖锁](<../requirements-cpu.lock.txt>) |
| llama.cpp | 上游 [Linux x86-64 CPU 官方发行 b12257](https://github.com/ggml-org/llama.cpp/releases/tag/b12257)，commit `17701e48d7fa3b7dac949cb9e5e6d241a382333c`；`llama-server --version`: `0.9.0-dev (build 12257, commit 17701e48d)`，GNU 11.4.0 |
| 二进制 | `third_party/llama.cpp/bin/llama-server`；SHA-256 `4a4a4f0da0714a9b654a21868c8dbdc706a193fab62f848854dae470d6bc6ed4`；进程实际映射 `libggml-cpu-alderlake.so` |
| 发行包 | `llama-b12257-bin-ubuntu-x64.tar.gz`，23,262,474 B，SHA-256 `75c55c9d5c4b620cf305c034149ea2ed33832542af78b719f3888af1d1359996`，与上游 release digest 一致 |

选择校验并安装上游二进制，没有本机编译。固定 commit 的 [发行流水线](https://github.com/ggml-org/llama.cpp/blob/17701e48d7fa3b7dac949cb9e5e6d241a382333c/.github/workflows/release.yml#L171-L238) 在 Ubuntu 22.04 构建 x64 CPU `Release`，显式启用 `GGML_BACKEND_DL=ON`、`GGML_CPU_ALL_VARIANTS=ON`、`GGML_NATIVE=OFF`、`LLAMA_FATAL_WARNINGS=ON`、`GGML_RPC=ON`、`LLAMA_CONNECT=ON`、`LLAMA_BUILD_SERVER=ON`、`LLAMA_BUILD_TOOLS=ON`，关闭 `LLAMA_BUILD_EXAMPLES` 和 `LLAMA_BUILD_TESTS`，使用 `$ORIGIN` RPATH。这是上游声明的构建参数，不是本机 CMake 实测。运行时未用 GPU 或 RPC。

[安装器](<../scripts/install_llama_cpu.sh>) 验证包哈希和可执行文件/版本，已实测干净解包、重复调用和拒绝截断包。WSL 中直连 GitHub/PyPI 时曾发生超时/截断；本次可用方法是通过宿主 `curl.exe` 下载官方归档/轮子到工作区，再由 WSL 按哈希校验并离线安装。可按 [复现入口](<EFFICIENT_LAB.md>) 和 [Python 说明](<PYTHON_ENVIRONMENT.md>) 重建。新评测环境无需旧 `.pth`；旧训练环境未改写。另从训练锁及本地 wheelhouse 离线安装 `.venv-train-local`，`pip check` 和 Torch `2.10.0+cpu`、Transformers `5.3.0`、PEFT `0.18.1`、TRL `0.29.1` 等独立导入通过；未加载训练模型或运行训练。

## 模型身份和实得元数据

- 使用 `Qwen_Qwen3.5-4B-Q4_K_M.gguf`，来源 [bartowski/Qwen_Qwen3.5-4B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/tree/4168f45a16a1290d65a4ec0fa312ae917a4c15d6) 固定修订 `4168f45a16a1290d65a4ec0fa312ae917a4c15d6`，本地全文件 SHA-256 `13c16f426047e2de38cd075bdade4a7bcbc8c774384876f677740cda65f8a983`、3,013,027,808 B（2.806 GiB），符合 [资产锁](<../configs/assets.lock.json>)。
- [GGUF reader](<../efficient_llm/quantization/gguf.py>) 读取：GGUF v3、`qwen35`、`general.file_type=15 / MOSTLY_Q4_K_M`、量化版本 2，46 个 KV、441 个张量描述、嵌入维度 2560、词表 248,320、声明上下文 262,144（未实测），内嵌 base repo 声明为 `Qwen/Qwen3.5-4B-Base`。张量类型计数：F32 232、Q4_K 124、Q5_K 16、Q6_K 49、Q8_0 20；不是全张量 4 bit，计数也不是按字节的精度占比。
- 内嵌 Jinja 模板 UTF-8 7,756 B，SHA-256 `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715`，与 `/props` 返回模板匹配。服务启动读入上述本地路径，报告 `Q4_K - Medium`、`n_params=4326350848`、服务上下文 2048、单槽。启动日志提示未使用 33 个容器 block 中的 `blk.32` MTP 相关张量；本次没有启用或验证 MTP 推测解码。API 的 `meta.size` 是服务器报告值，不是全文件字节数。
- 本地哈希、启动日志、服务路径/模板与真实响应共同支持本次本机身份；HTTP 没有回报已加载字节的 SHA-256。运行记录保留这个区别，`identity_verified_against_server` 仍是 `false`。

## 服务与最小端到端

最终服务由 `server-command` 打印的命令启动：`127.0.0.1:8080`、`--alias qwen35-4b --threads 4 --threads-batch 4 --ctx-size 2048 --n-gpu-layers 0 --parallel 1 --jinja --reasoning auto --reasoning-format deepseek --no-cache-prompt --cache-ram 0 --no-cache-idle-slots --no-context-shift --no-ui`。不依赖 PATH 中的 `llama-server`；Python 只走 HTTP，服务独立启停。`/health`、`/v1/models`、`/props` 均 HTTP 200，Preflight 读回 `b12257-17701e48d`、实际上下文/槽、路径匹配和模板摘要。

- 真实 CLI `generate`：算术 prompt 输出 32 tokens、`finish_reason=length`；真实单题 GSM8K 合成 fixture 得到 `#### 5`、96 tokens、`stop`、判对。随后四任务各一条 fixture 从生成到 V1.1 判题与落盘均成功，其中 MATH 在 128 token 的临时上限触顶；这不是正式 Smoke 的 512-token 设置。
- `/apply-template` 与 `/v1/chat/completions` A/B：同一算术 prompt，`enable_thinking=false` 的模板预填空且已闭合的 `<think>` 区段，返回内容 `5`，无 `reasoning_content`，2 个 completion tokens（API 含停止 token 的计数）、`stop`。`enable_thinking=true` 则以未闭合的 `<think>` 开始，24-token 小预算实际返回 `reasoning_content`、空最终答案和 `length`。**关闭 Thinking 不等于禁止最终答案正文写解题过程。**
- `max_tokens=1` 实测返回 1 token + `length`；相同 greedy 请求复跑的 choice 相同（不是跨硬件复现承诺）。原生 `/completion` 回显 `temperature=0`、`top_k=0`、`top_p=1`、`seed=3407`、`n_predict=4`。OpenAI chat 路径不回显所有采样字段，V1.1 记录实际发出的请求参数，不能把别名/默认设置当成每次请求的实际值。

## Smoke 实测与复查

V1.1 `smoke / dev / frozen_manifest`，每集前 6 条，`max_tokens=512`、greedy、`top_p=1`、`top_k=0`、seed `3407`、Thinking off。2026-11-18 18:52:52–19:07:47（UTC+08:00），退出码 `0`、状态 `completed`；24/24 有输出并判题，0 个服务/判题异常，24 个请求的缓存 token 均为 0。

| 冻结 dev 子集 | 判对 / 已判 | 命中 512 token 上限 |
|---|---:|---:|
| GSM8K | 6 / 6 | 0 |
| MATH | 1 / 6 | 5 |
| SVAMP | 6 / 6 | 0 |
| ARC-Challenge | 6 / 6 | 0 |

全档停止原因：19 `stop`、5 `length`。MATH 包含 `exact_string`、`sympy_symbolic` 和 `unparsable` 判定路径，也记录到低保真判定。上限命中不是传输故障，也不是最终答案一定被截断的证据；MATH 的分数不能脱离上限命中率解读。四任务不合成为一个准确率。

- **延迟与速度**：CLI 墙钟 **14m 54.97s**（包含本地数据准备、哈希、生成、评分和写盘）。24 次非流式请求累计 **877.60 s**，中位 **38.52 s**、nearest-rank P95 **67.00 s**，共 1,989 输入 / 6,760 输出 token。客户端端到端 **7.70 输出 tok/s**；服务原生 decode 按 `Σpredicted_n / Σpredicted_ms × 1000` 为 **8.31 tok/s**，单请求原生 decode 速率范围约 **6.37–10.21 tok/s**；服务原生 prefill 加权速率 **31.58 tok/s**。没有测 TTFT/独立 TPOT，也未验证更高并发、长上下文或跨机器速度。
- **内存与加载**：最后一轮服务启动日志在约 **8.11 s** 报就绪，资产此前已被访问，不是冷盘加载测量。记录实际服务器 PID 的 `/proc/<pid>/status`：运行前 RSS 4,343,008 KiB（**4.14 GiB**），24 题后 RSS/HWM 4,432,624 KiB（**4.23 GiB**），两次 `VmSwap=0`。`/usr/bin/time -v` 的服务进程全生命周期最大 RSS 4,432,752 KiB，客户端最大 RSS 354,816 KiB（约 347 MiB），两者不是同一指标。停止服务后释放运行内存。
- **恢复**：使用同一 4 个真实 journal 和新输出路径复跑，复用 24 条，样本、身份哈希和原始性能记录相同；服务日志的生成任务数在复跑前后均为 24（新增 0）。将预算改为 511 时拒绝使用原 journal，未生成、未落盘无效结果。另有离线回归覆盖 journal 崩溃尾行恢复；没有在真实 Smoke 中强杀服务。

本机证据保存在 Git 忽略的 [`outputs/cpu-4b-20261118/`](<../outputs/cpu-4b-20261118/>)：[真实运行记录](<../outputs/cpu-4b-20261118/smoke-v1_1.json>)、[验证摘要](<../outputs/cpu-4b-20261118/verified-smoke-summary.json>)、[恢复记录](<../outputs/cpu-4b-20261118/smoke-v1_1-replay.json>)、[最终 Thinking 探针](<../outputs/cpu-4b-20261118/api-final-thinking-generation.json>)、[Preflight](<../outputs/cpu-4b-20261118/preflight-final.json>)、[GGUF 元数据](<../outputs/cpu-4b-20261118/gguf-q4_k_m.json>)及服务/内存日志。不同机器没有这些本地输出，按运行指南可重新生成。

## 回归检查与 Git 基线建议

在独立评测环境运行 343 项聚焦测试（评估 154、数据 39、量化相关解析/配置 105、Lab CLI/后端 45），全部通过；`benchmark-freeze --verify-only` 重算十项冻结清单，无不匹配。上游 llama-server 是实际模型验证，以上单元测试并不替代它。

`main` 的 HEAD 为 `1e08295`，与本地的 `origin/main` 指针无 ahead/behind。工作区在接手时已有架构迁移、P0 修改和未跟踪清单；原暂存区的二进制 diff SHA-256 前后相同，已确认 `git diff --check` 和 `git diff --cached --check` 均通过。没有设置作者、提交或推送。

建议先由作者整理一份**可从干净 checkout 运行**的框架/V1.1 基线：现有重命名要与其导入路径、测试、冻结清单和资产锁一起纳入，不能直接提交当前不完整的 index。然后按路径和 hunk 暂存本轮独立依赖、固定推理工具、真实服务接线、验证文档和回归测试。若跨文件改动无法干净拆分，优先一个可复现的基线提交，不要制造中间不可运行的提交。模型权重、工具二进制、venv、私有配置、原始输出和日志均保持忽略；提交前由作者提供 Git 身份并逐项复核。

尚未验证：正式规模的精度、长上下文/并发上限、MTP、其他 GGUF 量化档和 9B 路线。当前回环服务用于单机验证，未配置认证；不要把它直接暴露到共享网络。
