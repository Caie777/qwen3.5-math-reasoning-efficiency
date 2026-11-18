# 量化路线图：Qwen3.5 在 7.6 GiB / 无 GPU 下的可行路径

> **本文件是计划，不是结果。** 当前仓库**没有任何已实现的量化方法**：注册表 9 项全部 `status="planned"`，校准数学、逐层敏感度、混合精度搜索、GGUF 写入都**未实现**。任何报告"4B 已完成量化实验"的说法都与本仓库事实不符。

## 0. 硬约束（来自本机实测）

| 约束 | 实测值 | 来源 | 对量化研究的直接影响 |
|---|---|---|---|
| 内存上限 | `MemTotal` = 7,991,488 KiB = **7.62 GiB**（Available ≈ 6.6 GiB），swap 2 GiB | `/proc/meminfo` | ≥8 giB 权重的臂（F16、部分 Q8）不可行 |
| GPU | 无独立 GPU | — | 只能 CPU 推理，`--n-gpu-layers 0` 强制 |
| CPU | i5-12500H，16 逻辑 / 8 核 2 线程，L3 18 MiB | `lscpu` | 长上下文/大批量解码代价高，实验吞吐是研究节奏的上限 |
| 解释器 | `/usr/bin/python3` 3.12.3：**无** numpy / torch | 实测 | `efficient_llm/quantization/` 必须纯 stdlib（已成测试约束） |

由此得到的第一原则：**在 4B 上研究量化，而不是在 9B 上**。4B 是唯一能在 Q4–Q8 区间同时容纳"权重 + KV cache + 运行时"的规模。

## 1. 现状：哪些是真的

| 层 | 模块 | 状态 |
|---|---|---|
| GGUF 读取 | [efficient_llm/quantization/gguf.py](../efficient_llm/quantization/gguf.py) | **已实现**：header/metadata 解析、版本 1/2/3、SHA256、越界与恶意输入安全 |
| 方法注册表 | [registry.py](../efficient_llm/quantization/registry.py) | **已实现**（表结构 + 守卫）；9 项方法全部 `planned`，`implemented=0` |
| 校准样本选择 | [calibration.py](../efficient_llm/quantization/calibration.py) | **已实现**：确定性、可复现、带池 hash 的 id 选择 + 计划记录 |
| 校准数学 / PTQ | 同上 `quantize()` | **未实现**：`NotImplementedError` |
| 敏感度 | [sensitivity.py](../efficient_llm/quantization/sensitivity.py) | **已实现**：单张量 Frobenius 代理；**未实现**：逐层测量、困惑度增量、混合精度搜索 |
| GGUF 写入 / 转换 | — | **未实现**：本仓库只读 GGUF |
| 4B 真实运行 | — | **未执行**：无二进制、无 GGUF，见 [4B 路线](../experiments/qwen35_4b/README.md) |
| 9B | — | **禁用**：配置与代码双重守卫，见 [9B 占位](../experiments/qwen35_9b/README.md) |

**关键区别：** 使用一个别人做好的 Q4_K_M GGUF ≠ 实现了一种量化方法。前者是部署，后者是本研究的问题。注册表把这两件事分开登记（`kind`: `pre-quantized artifact` vs `post-training`）。

## 2. 方法注册表一览（全部 planned）

| 键 | 方法 | bits | group | 校准池 | 类型 | 需要的真实条件 |
|---|---|---:|---:|---|---|---|
| `gguf-q4_k_m` | llama.cpp k-quant | 4 | 256 | — | 预制产物 | 仅需操作者提供文件 |
| `gguf-q5_k_m` | llama.cpp k-quant | 5 | 256 | — | 预制产物 | 同上 |
| `gguf-q8_0` | round-to-nearest | 8 | 32 | — | 预制产物 | 同上（内存最紧） |
| `gguf-q3_k_m` | llama.cpp k-quant | 3 | 256 | — | 预制产物 | 同上 |
| `gguf-f16` | 未量化参考 | 16 | — | — | 预制产物 | **本机不可行** |
| `ptq-gptq` | GPTQ | — | 128 | `calibration_v1` | 训练后量化 | 权重 + 反向重构；本机内存存疑 |
| `ptq-awq` | AWQ | 4 | 128 | `calibration_v1` | 训练后量化 | 权重 + 激活统计 |
| `ptq-rtn` | RTN 基线 | 4 | 128 | `calibration_v1` | 训练后量化 | 唯一可能纯 CPU 完成者 |
| `mixed-precision-plan` | 混合精度分配 | — | — | `calibration_v1` | 混合精度 | 依赖敏感度排序（未实现） |

注册表不包含任何指标字段——它在结构上就无法给出"准确率"。`status="implemented"` 还需要同时置 `implemented_in_this_round=True`，否则构造即报错。

## 3. 分阶段路线

每个阶段都写明**进入条件**与**诚实的完成判据**。没有真实测量之前，阶段不会"完成"。

### 阶段 0 — 部署骨架（本轮已完成，不含量化）

- **产物**：注册表、GGUF 读取器、校准选择器、四臂配置、三份 experiments README、9B 禁用证明。
- **完成判据**：`/usr/bin/python3` 下全部测试通过；`registry.implemented_methods() == ()`；9B 在任何 I/O 前被拒。
- **明确不包含**：模型加载、推理、量化。

### 阶段 1 — 4B 真实基线（阻塞中）

- **进入条件**：① 支持 Qwen3.5 GGUF 的 llama.cpp 构建；② 操作者提供的 Q4_K_M GGUF；③ V1 split manifest。
  ③ 的现状（`configs/benchmark/v1.json` 已落盘，但 `manifest_status` 里 10 个 split 全部为 `not_generated`）：
  协议骨架存在、数据划分尚未生成。校验器直接读该字段，所以配置会如实显示"V1 split manifests not generated: ..."。
  **未生成的 manifest 不得被描述为已冻结。**
- **要测量**：`gguf_sha256`、`gguf_file_bytes`、四数据集准确率分列、completion/truncation 比例、串行延迟与吞吐。
- **判据**：四份 JSON 产物 + 服务端日志；任一未测量项为 `null`。
- **常见陷阱**：把两题 fixture 的 2/2 当准确率；把 alias 当文件身份；跨 tokenizer 比较相同 `max_new_tokens`。

### 阶段 2 — 预制量化产物对比（4B，Q4/Q5/Q8/Q3）

- **进入条件**：阶段 1 基线完成，且每个臂都有各自的 GGUF fact record（**同一文件不许冒充两个臂**）。
- **要测量**：各臂相对基线的**配对**差异（同样本 ID、同 prompt、同抽取、同预算）。
- **判据**：报告必须给出区间而不是点估计；区间含零时结论只能是"未观察到差异"，不是"无损"。
- **负结果处理**：Q3_K_M 变差是合法结论，必须记录，不许从报告里删除。

### 阶段 3 — 校准式 PTQ（RTN 优先）

- **前置实现**（当前全部缺失）：
  1. `calibration.quantize()` 的真实实现（对称/非对称分组量化 + 反量化）；
  2. 权重加载（需要一个能读 safetensors/GGUF 张量的路径——**目前连读 tensor 表都没有**）；
  3. 校准池接线（Lead 在集成阶段把 `efficient_llm.data` 的真实池接上）；
  4. 把量化结果**写回**一个可被 llama.cpp 读取的产物（GGUF 写入，未实现）。
- **为什么先 RTN**：无 Hessian、无反向、无激活统计，单层独立处理，内存代价最低，是唯一在这台机器上"可能跑完"的校准式方法。
- **诚实警告**：即便 RTN 跑通，"量化后的模型在 CPU 上能加载"仍取决于写入格式与目标运行时兼容性——这是阶段 3 的真正难点，不是数学。
- **判据**：`registry` 中 `ptq-rtn` 的 `status` 改为 `implemented` **且**有真实产出的 GGUF + 评测 JSON。二者缺一不得改状态。

### 阶段 4 — 敏感度与混合精度

- **前置实现**：`sensitivity.run_layer_sensitivity()`（逐层输出误差/困惑度增量）与 `plan_mixed_precision()`（分配搜索），以及阶段 3 的写入能力。
- **量化风险**：逐层测量需要 **FP 与量化两套前向**，在这台 7.62 GiB 机器上很可能放不下 4B 的 FP 副本 + 量化副本。
- **可能的替代**：只在选定层做局部测量；或先用 `estimate_noise_to_signal` 的权重空间代理排序做**候选筛选**，再用少量真实前向验证。必须明确写出哪一步是代理、哪一步是测量。

### 阶段 5 — 9B（暂不评估）

- **进入条件**：阶段 2–4 在 4B 上给出"低比特仍保精度"的证据；独立的 `enabled` 变更审阅；可演示的内存方案。
- 在 7.62 GiB 下，9B 即便 2-bit 也接近上限，KV cache 与运行时开销基本没有余量。**这是预测，不是测量。**

## 4. 反模式清单（本仓库明确拒绝的做法）

| 反模式 | 为什么危险 | 本仓库的替代 |
|---|---|---|
| 让 `numpy`/`torch` 进入 quantization 包导入路径 | 系统 python 无这些包，整个防线（9B 守卫、GGUF 读取）直接不可用 | 纯 stdlib；AST 级测试断言无第三方 import |
| 在代码里用 `entry_points`/`importlib` 自动发现方法 | 装上某个包就悄悄改变研究结论 | 显式字面量注册表，新增方法需要 review |
| 用文件名字符串推断量化类型 | 文件名可以随便起 | 读 `general.file_type`，且标注 `verified_by_container=false` |
| 把未测量的内存/延迟留空让下游填 0 | 报告会出现凭空数字 | 一律 `None`，配置校验器拒绝非 null 指标 |
| 用 Q8_0 冒充"无损参考" | Q8_0 依然是量化，误差非零 | F16 臂显式标 `blocked`，承认本机做不到无损参考 |
| 把 fixture 结果写进 V1 协议字段 | 两题自造题不是 benchmark | fixture 只用于链路 smoke，不计准确率 |
| 静默删除跑不起来的臂 | 读者会以为对比是完整的 | 保留 `status: blocked` + 缺什么 |

## 5. 复现入口

```bash
cd <repo-root>          # 仓库根目录；本文不写死机器路径

# 量化框架自检（纯 stdlib，无 torch、无网络）
python3 -m unittest discover -s tests/quantization -t . -v

# 注册表状态（必须显示 implemented=0，直到有真实实现）
python3 -c "from efficient_llm.quantization import registry as r; print(r.status_summary())"

# 实验配置 schema 校验（缺失前置条件会被如实标为 blocked）
python3 experiments/validate_configs.py -v
```

## 6. 给论文/报告写作的边界

- "4B 在 Q4_K_M 下准确率 = X%"：仅在阶段 2 有真实 JSON 产物后成立，且必须附协议名、样本 ID、manifest hash。
- "量化无损"：本路线图**不允许**这个结论，除非区间证据支持非劣（且需说明 TEST 已被复用）。
- "混合精度优于均匀 Q4"：阶段 4 之前写出来就是虚假陈述。
- 真实的、已经可以写的贡献：**受约束条件下可审计的研究基础设施**——离线优先、I/O 前拒绝、未测量即 `null`、跨规模同一评测口径。这才是本仓库当前能站得住的主张。
