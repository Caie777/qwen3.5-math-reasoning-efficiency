# 资产准备状态 — 2026-11-18

本轮目标：一次性准备长期可复用的离线研究资产（模型权重 + 四套 Benchmark），
并冻结 Benchmark Protocol V1。**不是**新的模型实验：没有训练、没有量化搜索、
没有加载 9B、没有正式评测。

> **最终结论：资产阶段已完成。**
> `python3 scripts/verify_assets.py` → `ok=True missing=0 mismatched=0`（退出码 0）。
> 18 个模型文件、36.45 GB 全部下载完成并通过 SHA256 校验；5 个数据集与 10 项 V1 划分已冻结。
> **4B 路线可以直接开始真实部署与量化研究。**

## 1. 已完成（可复现、已校验）

| 项 | 状态 | 证据 |
|---|---|---|
| 5 个数据集下载 | 完成 | `docs/ASSETS.md` §3，逐文件 SHA256 |
| Protocol V1 十项划分冻结 | 完成 | `data/manifests/benchmark_protocol_v1/`（224 KB，随 Git 版本化） |
| `benchmark-freeze --verify-only` | `verify: ok` | 从原始数据重算，与磁盘清单逐项一致 |
| 三档题量 | 24 / 512 / **3291**（V1.1） | `benchmark-assets`，与协议声明一致 |
| 真实样本判题（四任务） | 全通过 | 每个任务对/错两向各验，见 §4 |
| 全量 3291 行 adapter 校验 | 0 无效 | `tests/data/test_real_data_integration.py` |
| 资产哈希台账 | 18 个模型文件已 pin | `configs/assets.lock.json` |
| 4B BF16 源模型 | 完成并校验 | 见 §2 |
| 4B GGUF Q8_0 / Q6_K | 完成并校验 | 见 §2 |
| 单元测试 | 810 通过 / 14 跳过 / 0 失败 | 无回归 |

## 2. 模型资产

| 文件 | 大小 | 校验 |
|---|---:|---|
| `4b/original/model.safetensors-00001-of-00002.safetensors` | 5.33 GB | SHA256 匹配 |
| `4b/original/model.safetensors-00002-of-00002.safetensors` | 3.99 GB | SHA256 匹配 |
| `4b/original/` tokenizer/config/LICENSE 等 10 个文件 | 0.03 GB | 匹配 |
| `4b/gguf/Qwen_Qwen3.5-4B-Q8_0.gguf` | 4.62 GB | SHA256 匹配 |
| `4b/gguf/Qwen_Qwen3.5-4B-Q6_K.gguf` | 3.81 GB | SHA256 匹配 |
| `4b/gguf/Qwen_Qwen3.5-4B-Q4_K_M.gguf` | 3.01 GB | SHA256 匹配 |

**4B 路线已全部就绪：BF16 9.32 GB + GGUF 11.44 GB = 20.76 GB，全部校验通过。**

四个 GGUF 均通过 `gguf.inspect_gguf` 解析：v3、4B 各 441 张量、9B 442 张量、arch 均为 `qwen35`。

## 3. 9B 资产（已完成，但路线仍禁用）

| 文件 | 大小 | 校验 |
|---|---:|---|
| `9b/gguf/Qwen_Qwen3.5-9B-Q4_K_M.gguf` | 6.17 GB | SHA256 匹配 |
| `9b/gguf/Qwen_Qwen3.5-9B-Q3_K_M.gguf` | 5.18 GB | SHA256 匹配 |
| `9b/gguf/Qwen_Qwen3.5-9B-Q2_K.gguf` | 4.32 GB | SHA256 匹配 |

**下载过程说明**：本机代理带宽约 3–4 MB/s（单流仅 236 KB/s，已确认是代理瓶颈而非 HF 限速），
且代理多次主动断开连接（`peer closed connection without sending complete message body`）。
所有中断均由 `hf_hub_download` 的**断点续传自动恢复**，未产生任何不完整文件。
若进程被中断，重跑同一条命令即可从断点继续。

**9B 只是资产准备**：路线在配置中仍为 `enabled: false`，本轮没有加载、没有推理、没有测速。

## 3.1 磁盘占用（实测）

| 项 | 占用 |
|---|---:|
| `/home/caie/models`（18 个模型文件） | 36.45 GB |
| `/home/caie/datasets`（5 个数据集） | 8.8 MB |
| HF 缓存（各 `.cache` 目录） | 140 KB |
| 仓库内冻结清单 | 224 KB |
| **WSL 磁盘剩余** | **约 887 GB** |

无重复副本、无硬链接：实际字节数与 18 项的账目精确吻合（36.45 GB）。
数据与权重都在 `/home/caie`（WSL 虚拟磁盘，物理位于 D 盘），**未向 C 盘写入任何内容**。

## 4. 真实样本判题验证（四任务）

每个任务取冻结 smoke 清单的第 1 行，分别用"完美答案"和"错误答案"各判一次：

| 任务 | 参考答案 | 完美答案 | 错误答案 | 判题方式 |
|---|---|---|---|---|
| gsm8k | `46` | True | False | numeric_decimal |
| math | `x^{11}+10x^9+7x^8+6x^7+3x^3+5x+8` | True | False | sympy_symbolic |
| svamp | `345` | True | False | numeric_decimal |
| arc_challenge | `B` | True | False | mc_letter |

判题器不会把"解析失败"伪装成"数学等价"：MATH 在无 sympy 时降级为精确有理数路径，
并在记录里标注 `method` 与 `fidelity`；无法解析记为 `unparsable`，不算正确。

## 5. 已修复的两个真实缺陷

1. **GGUF 数组字节序**：GGUF 的数组布局是 `[element_type][length]`，旧实现按 `length` 在前读取，
   导致真实文件里 `general.tags` 被解析成 42 亿个元素。已修正并补回归测试。
2. **`benchmark-assets` 依赖 pyarrow**：清单题量本应只需读 JSON。已改为只读清单，
   纯 python3 下即可报告 24/512/3291，行级加载能力单独、诚实地报告。

## 6. 尚未执行（属于下一阶段）

- 4B 真实部署：需要支持 Qwen3.5 的 `llama-server` 构建（本机 PATH 中无，`llama_server_in_path: False`）。
  这是唯一剩下的前置条件；模型、数据、清单、判题器均已就绪。
- PTQ 校准、量化敏感度、混合精度搜索：`efficient_llm/quantization` 全部 `status="planned"`。
- 9B 任何加载/推理/测速：配置 `enabled: false`，三层代码拒绝。
- Standard V1 / Full 档位的模型评测。

## 7. 如何检查（自测命令）

```bash
cd /home/caie/projects/qwen3.5-math-reasoning-efficiency

# 1) 资产完整性（严格：缺失或哈希不符 => 退出码 1）
python3 scripts/verify_assets.py
#    下载过程中的进度视图（缺失算 pending，哈希不符仍失败）
python3 scripts/verify_assets.py --allow-missing

# 2) 冻结清单状态与三档题量（纯 python3，无需 pyarrow）
python3 -m efficient_llm.cli benchmark-manifest
python3 -m efficient_llm.cli benchmark-assets

# 3) 从原始数据重算清单并比对（需要训练环境）
.venv-train/bin/python -m efficient_llm.cli benchmark-freeze --verify-only

# 4) 测试
/abs/path/.venv-train/bin/python -B scripts/run_unit_tests.py     # 全量 810 通过 / 14 跳过
python3 -m unittest discover -s tests/data -t .                  # 38 通过（真实数据测试 6 项跳过）
```

## 8. 数据口径（必须保留的诚实说明）

- **MATH-500 是 MATH Test 的 500/500 子集**，不是独立 Benchmark。
- **SVAMP 全量 1000 题中 128 题曾用于 dev**，报告 1000 题成绩时必须注明。
- **GSM8K 官方 Test 已被历史 0.8B 实验反复使用**，不是全新盲测集。
- **bartowski 的 4B GGUF 元数据记录来源为 `Qwen3.5 4B Base`**，而本仓库要求的
  `Qwen/Qwen3.5-4B` 是指令模型。正式实验前必须核实并声明，不能把 GGUF 基线成绩
  当作指令模型的成绩。
- **GGUF 的 `Q4_K_M`/`Q6_K` 是混合精度分配**，不是所有参数统一 N-bit。
- 该 GGUF **没有 `general.file_type` 字段**，量化标签只在文件名里。
