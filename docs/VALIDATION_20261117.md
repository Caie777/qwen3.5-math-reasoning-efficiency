# 框架升级与验证记录 — 2026-11-17

## 范围

本轮是 **Resource-Constrained Qwen3.5 Adaptation, Quantization & Inference Optimization** 的框架升级，不是新的训练、量化算法或跨模型实验报告。

- 原有 0.8B 训练、LoRA/TaRA/DoRA、追踪、评测、Transformers 与 vLLM 实现保留；未整体移动或重写。
- 新增 [模型注册表](<../configs/models.json>)、[本地配置模板](<../configs/local.example.json>)、[统一 CLI](<../efficient_llm/cli.py>)、[后端接口](<../efficient_llm/backends.py>)、[共享评测/性能统计](<../efficient_llm/evaluation.py>)。
- 4B 以独立 llama-server 加载现成 GGUF，通过共享 OpenAI HTTP 客户端完成生成、评测、串行 benchmark 的集成入口；没有实现 GGUF 转换、PTQ 校准、敏感度分析或混合精度搜索。
- 9B 仅保留 disabled 配置，没有下载或运行。

## 安全迁移

原项目未直接重构；新项目为同级 `qwen3.5-efficient-llm-lab`。采用 `git clone --no-hardlinks`，不依赖原仓库的对象硬链接或 alternates。

1. 审计时原分支为 `main`，本地 HEAD 与已有 `origin/main` 一致，无相对本地 remote-tracking ref 的未推送提交。本轮没有 fetch，因此这不是 GitHub 实时状态认证。
2. 原历史包含 `3f69508` 和 `1e08295` 两个提交，均完整继承。Git bundle 校验成功，另有二进制 patch、未跟踪文件归档、文件 SHA256 清单；安全副本位于仓库外的同级目录，不包含大模型资产。
3. 原项目有两处已跟踪文档修改和七个未跟踪文件，合计九个工作文件。全部复制到新目录，SHA256 与备份及旧目录相同；这些用户工作未纳入本轮框架暂存区。
4. 新项目 `origin` 已从本地 clone 源修正为 `https://github.com/Caie777/qwen3.5-0.8b-lora-cpu-inference.git`。未新建、重命名远程仓库，未推送。（历史记录；当前地址为 [qwen3.5-math-reasoning-efficiency](https://github.com/Caie777/qwen3.5-math-reasoning-efficiency)。）
5. 原模型、49 份 adapter checkpoint、历史 outputs、缓存、追踪数据库等留在原位。对原 outputs/cache/tracking 的 3,193 个文件记录 inode、大小、mtime 和 symlink 目标并复核一致；**未对全部约 23 GiB 历史权重重新计算哈希**。
6. 最终核对原 HEAD、工作树状态、二进制 diff 和九个工作文件 SHA256 未变。新仓库的私有本地配置独立引用旧模型缓存；不复制环境、模型或历史 outputs。
7. 本轮仅暂存 15 个经过检查的框架代码、配置、测试和文档文件；原九个工作文件保持未暂存/未跟踪。尝试创建本地提交时，Git 因缺少作者身份拒绝提交；没有擅自设置全局或本地身份、冒用历史作者，也没有创建新提交或推送。现有两个历史提交完整，升级内容保留在新目录与暂存区，待操作者自行确认身份后提交。

恢复的历史未跟踪 shell 脚本仍可能带旧绝对路径；这是原样保留的用户工作，不是统一 CLI 的新接口。本轮不执行其真实训练动作，公开/迁移运行前应另行审核，不能在新目录盲目启动。

## 实际执行

使用现有隔离训练环境 Python 3.12.3 / torch 2.10.0+cpu / Transformers 5.3.0 运行旧测试与真实 0.8B smoke。仅新框架标准库测试使用系统 Python。所有命令均在新仓库根目录运行；未安装、升级或合并任何依赖。

| 验证 | 结果 | 解释 |
|---|---|---|
| `python -B scripts/run_unit_tests.py` | `Ran 501 tests ... OK (skipped=12)` | 原 reviewed allowlist；489 项成功、12 项按原策略跳过，不含真实训练或全量评测 |
| `python -B -m unittest discover -s tests -p 'test_lab_*.py' -v` | 40 项全部通过 | 配置验证、路径/变量、9B禁用、后端mock、共享评分、未知token、warmup/p95、HTTP端到端与输出不覆盖 |
| `python -B -m unittest tests.test_lr_compare_script -v` | 2 项全部通过 | 恢复的用户测试；仅假解释器测试 shell 顺序和失败停止，不训练 |
| 0.8B `generate` | 成功，输出 `5`，2 个生成token | 本地原快照、CPU FP32，输出上限4 tokens |
| 0.8B `evaluate` | 单题调用与JSON写入成功 | 自造fixture，输出上限8 tokens；触顶、预测错误，**不作为 GSM8K 质量结果** |
| 0.8B `benchmark` | 单次调用与统计写入成功 | warmup=0 / repeats=1 / 输出上限4 tokens；仅入口smoke，不作为性能结论 |
| 4B HTTP 路由 | loopback mock 服务端到端通过 | 包括 alias预检、生成、两题评分、warmup/测量分离；mock答案不能作为模型结果 |
| 4B 真实 GGUF 加载/推理 | **未执行** | 已知路径未发现4B GGUF，PATH无llama-server；没有下载或安装 |
| 9B | **未执行** | 配置禁用，预检明确拒绝 |
| Git完整性/原目录安全 | 通过 | 两个旧提交仍为祖先；`git fsck --full`无损坏，已有dangling blobs不作清理 |

真实 smoke 产物仅保存在被忽略的新 `outputs/lab_validation_20261117/` 命名空间，未改写历史结果，不提交原始回答或性能 JSON。生成过程中出现原环境的可选 fast-path 缺失提示和 greedy 参数提示；实际使用现有 torch fallback 并成功退出，没有为消除提示改变依赖。

新增测试额外覆盖审阅发现的边界：原始字节 SHA256（CRLF 不归一化）、HTTP 默认端口与打印命令一致、TLS 启动请求明确拒绝、配置类型/字段严格检查、元数据脱敏、保留服务端原生 timings。机器评测记录明确标记为 GSM8K-format records、官方身份未验证；fixture 不是官方数据。

## 研究口径与仍未满足的条件

- 三条路线共用同一答案提取和评测逻辑，不各复制一份评分器；质量字段与性能字段分开。
- 此统一性能入口为非流式串行客户端测量，warmup不进入汇总。TTFT/TPOT/服务端RSS未测，保留 null；后端原生timings不等价于跨后端同口径指标。原有 vLLM streaming/APC/RSS benchmark 保留且不与新结果混合。
- 4B真实运行需要操作者提供：**确实支持 Qwen3.5 的 llama.cpp/llama-server 构建、可信来源的标准量化 GGUF、实际文件hash及量化元数据、可用内存/上下文/KV预算**。API alias存在不能验证文件身份。
- PTQ校准、量化敏感度、混合精度配置搜索及9B极限部署均是后续工作；没有伪造完成结果。
- 运行命令与限制见 [4B 使用指南](<EFFICIENT_LAB.md#3-4b准备打印启动命令再调用>)。全量GSM8K、耗时训练和大型benchmark均未运行。
