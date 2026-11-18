# Qwen3.5 数学推理效率项目 — 技术审查报告

- 审查对象：`/home/caie/projects/qwen3.5-math-reasoning-efficiency`
- 审查日期：2026-11-18
- 审查视角：LLM 算法研究员 + ML Systems Engineer（独立审查，不默认现有设计合理）
- 审查方式：只读代码/配置/数据/模型资产 + 低成本实测；未下载、未训练、未跑真实 4B 推理或 Benchmark；除本文件外未修改项目代码
- 本地实测环境：WSL2 Ubuntu 24.04，Python 3.12.3，Intel i5-12500H，`MemTotal = 7,991,488 KiB = 7.62 GiB`，`available ≈ 6.9 GiB`，swap 2 GiB，无 GPU
- 原始分报告（仅本地、被 `.gitignore` 忽略）：[env_repro_audit.md](../outputs/review/env_repro_audit.md)、[eval_audit.md](../outputs/review/eval_audit.md)、[inference_quant_audit.md](../outputs/review/inference_quant_audit.md)、[training_audit.md](../outputs/review/training_audit.md)

---

## 0. 结论摘要（TL;DR）

### 0.1 当前能不能开始 4B 真实推理实验？

**不能。** 但差距不是"模型或数据没准备好"，而是**执行层有 5 个会直接产出错误数字/不可比结论的 P0、工具链缺失 1 个硬前置、可复现基线尚未建立**。

已经为真的部分：

- 18 个模型文件、36,454,268,622 B，全部 SHA256 校验通过；4B BF16 + Q4_K_M/Q6_K/Q8_0、9B Q4/Q3/Q2 均在盘。
- 5 套数据集 + 10 份 V1 冻结清单（GSM8K 256/128/1319、MATH 256/128/500、SVAMP 128/872、ARC 128/1172），`benchmark-freeze --verify-only` 重算 10/10 一致。
- 全量 810 项测试通过 / 14 项跳过；`tests/evaluation` 125、`tests/quantization` 99、`tests/data` 38、`test_lab_*` 40。
- 0.8B 的 `AutoModelForCausalLM.from_pretrained` 实际加载正确（我逐权重核对过；见 §1.4 纠错）。

仍然阻断的部分：

1. `benchmark-run --tier smoke/standard` 实测各跑 **3863 行 test、max_new_tokens=64**，不是 24/512 与 512；`--config smoke/standard_v1/full.json` 又被配置文件里过期的 `manifest_status=not_generated` 直接拒绝（P0-1）。
2. MATH 判题器对 **66/500（13.2%）** 的 MATH-500 gold 答案，即使把 gold 原样输出也判错；完美模型上限只有 **86.8%**（P0-2）。
3. ARC-Challenge 有 **22/1172** 行因数字选项标签无法判分，被从 accuracy 分母中静默剔除（P0-3）。
4. `svamp.test` 的 872 行里 **606 行来自官方 train**，官方 test 300 行被拆进 dev(34)/test(266)；当前 SVAMP 数字不可与公开结果比较（P0-4）。
5. MATH-500 的 dataset identity 没有 pin；清单里 `file_sha256.test` 是一个 Python dict 的字符串，run record 把 500 行归到 `hendrycks_math` 的 revision（P0-5）。
6. Git 没有 author identity，HEAD 仍是旧扁平结构，99 个文件未跟踪；项目内没有 `.venv*`，文档里的 `.venv-tara/bin/python` 全部 exit 127（P0-6）。
7. 本机没有 `llama-server` / `llama-cli` / `llama-quantize`，没有 llama.cpp 源码，没有 pin 版本；Qwen3.5 是混合 linear-attention + full-attention + MTP 的新 arch（`qwen35`），不是任意旧版 llama.cpp 能加载的（P0-7）。

### 0.2 最重要的三个判断

- **这套项目的"评测协议/数据冻结/诚实语义"工程质量很高，但"实验执行层"没有接上协议。** 数据和清单是对的，跑出来的数字目前不是协议声明的数字。这不是"再补点测试"的问题，是执行路径与声明不一致。
- **量化研究的技术路线选错了层。** 在 7.62 GiB / 无 GPU 下，4B 用 transformers 做全模型 PTQ 算术上不可能（bf16 text 8.41 GB > 7.62 GiB）；GPTQ/AWQ/llm-compressor 也是死路。真正可行且有研究价值的路线是 **llama.cpp 的 imatrix + per-tensor type override**，而项目现有 `quantization/` 包（1,132 行）恰好不覆盖这条路。
- **项目范围明显大于个人算力所能支撑的研究问题。** `efficient_llm/training` 10,433 行 + `tests/training` 8,542 行，占全仓 34,165 行 Python 的 55.5%，但它与 4B 主线没有 import 关系；4B 在 7.6 GiB 上不可训练。训练/追踪/TaRA/DoRA 应归档，不应继续维护。

### 0.3 建议的最小可行路线

```
修 P0（约 2–4 人日；llama.cpp 构建排错另计）
  → 建立 git + venv 基线
  → 构建/固定支持 qwen35 的 llama.cpp，跑通 Q4_K_M 真加载
  → E0 smoke：24 行 dev × 4 benchmark（约 10–15 分钟/臂）
  → E1 部署基线：Q4_K_M / Q6_K / Q8_0，各 128 行 dev × 4（约 4–6 小时/臂）
  → E2 方法实验：imatrix A/B + per-tensor type override（1–2 天）
  → E3 确认：仅 2 个最终臂跑 full test（每个约 1–2 天），配对 CI 报告
```

**不要**在 4B 上做 SFT/LoRA/QLoRA，**不要**做 9B，**不要**自写 GGUF writer，**不要**用 accuracy 去证明"量化无损"（分辨率不够，见 §5.2）。

---

## 1. 事实基线

### 1.1 机器与资产（实测，不是文档转述）

| 项 | 实测值 | 证据 |
|---|---:|---|
| WSL2 内存上限 | 7,991,488 KiB = **7.62 GiB** | `/proc/meminfo` |
| 可用内存 | ≈ 6.9 GiB | `free -h` |
| swap | 2.0 GiB | `free -h` |
| CPU | 16 逻辑 / 8 core，i5-12500H | `lscpu` |
| GPU | 无 | `nvidia-smi` 不存在 |
| 4B BF16 源模型 | 5,329,387,520 + 3,990,350,336 = **9.3197 GB** | `configs/assets.lock.json` + 文件实测 |
| 4B GGUF | Q4_K_M 3.013 GB / Q6_K 3.805 GB / Q8_0 4.622 GB | 实测 |
| 9B GGUF | Q4_K_M 6.169 GB / Q3_K_M 5.179 GB / Q2_K 4.323 GB | 实测 |
| 资产总校验 | 18 文件 / 36,454,268,622 B，`ok=True missing=0 mismatched=0` | `python3 scripts/verify_assets.py`，耗时 2:13 |
| 数据集 | `/home/caie/datasets` 5 套，共 8.8 MB | 实测 |
| 冻结清单 | 10 份，全部 `generated`；重算一致 | `benchmark-freeze --verify-only` = ok |

**资产层面是可信的。** 这是项目目前最扎实的部分。

### 1.2 代码、测试、环境的真实状态

| 项 | 实测 | 含义 |
|---|---|---|
| 全量测试 | 57 模块 / **810 passed, 14 skipped, 0 failed**（45 s） | README 的 810/14 属实 |
| 无 torch 子集 | evaluation 125 / quantization 99 / data 38（6 skip） / lab 40 | stdlib-only 声明成立 |
| 训练环境 | 只在旧项目：`/home/caie/projects/qwen3.5-0.8b-lora-cpu-inference/.venv-tara`；本项目内无 `.venv*` | 文档命令不可直接执行 |
| 训练环境版本 | Python 3.12.3 / torch 2.10.0+cpu / transformers 5.3.0 / peft 0.18.1 / trl 0.29.1 / datasets 4.6.1 / sympy 1.14.0 | 与 `requirements.txt` 一致 |
| 缺包 | `bitsandbytes`、`mlflow`、`vllm`、`pyarrow`（系统 python）、`llama-cpp-python` | 影响训练/追踪/serving/数据路径 |
| llama.cpp | `llama-server`/`llama-cli`/`llama-quantize` 全部不在 PATH，无源码 | 4B 硬前置缺失 |
| Git | HEAD `1e08295` 仍是旧扁平结构；index 133 文件 / 工作树 239；99 untracked；`git var GIT_AUTHOR_IDENT` fatal | 重构未被提交 |
| 0.8B 缓存 | 只在旧项目 `.cache/huggingface`（1.7 GB），不在 `assets.lock.json` | 换机/删旧项目即断链 |

### 1.3 文档与现实的主要矛盾（只列会影响实验判断的）

| 文档断言 | 实测现实 |
|---|---|
| `README.md:38` "十项划分全部 `not_generated`；本机没有任何数据集缓存" | 10 份清单齐全，`benchmark-manifest` 报 `all_generated` |
| `README.md:39` "MATH/SVAMP/ARC revision 仍是 `main-pending-pin`" | `v1.json` 中全是 40 位 commit |
| `README.md:40` "本机无 4B GGUF" | Q4/Q6/Q8 都在，SHA256 匹配 |
| `README.md:41` "9B 从未下载" | 9B Q4/Q3/Q2 都在 |
| `README.md:119` "当前所有划分 not_generated" | 默认 `v1.json` 是 `all_generated`；只有 tier 配置文件过期 |
| `README.md:227` / `docs/ASSET_PREP_STATUS.md:114` 的 `.venv-tara/bin/python` | 项目内不存在，exit 127 |
| `README.md:242` "tests/data 6 通过" | 6 项在系统 python 下是 skip（无 pyarrow），在 venv 下才通过 |
| `docs/BENCHMARK_PROTOCOL_V1.md:3-6,201-217` "协议已定义，清单未生成" | 清单已生成并重算通过 |
| `docs/ASSET_PREP_STATUS.md:130` "GGUF 没有 `general.file_type`" | **有**：Q4_K_M 的 `general.file_type=15`；是项目解析器截断了 metadata（见 P1-5） |
| `docs/ASSETS.md:29` "Qwen/Qwen3.5-4B 指令模型" vs §8 "GGUF 来源是 Base" | `general.base_model.*` 是"训练基座"不是"本文件来源"；GGUF 的 chat template 与本地指令模型快照逐字节相同（7756 B），极可能是指令模型，但缺少权重级证明（见 P1-6） |
| `README.md:191` "清单随 Git 版本化" | `data/manifests/` 目前是 `??` untracked |
| `experiments/qwen35_4b/configs/*.json` prerequisites "manifests not generated" | 已 generated；`validate_configs.py` 因此给出假 blocked 理由 |
| `docs/QUANTIZATION_ROADMAP.md:94` "9B 即便 2-bit 也接近上限" | 9B Q2_K 4.32 GB、Q4_K_M 6.17 GB，7.62 GiB 下 Q4 也能跑；真正的否决是吞吐与科研价值，不是内存（P1-13） |

这些不是"文档小错"，而是**同一仓库对"数据是否已冻结、档位是什么、环境怎么跑"给出三套互相矛盾的说法**。正式实验前必须收敛成一套。

### 1.4 交叉核验纠错（避免按错误 P0 返工）

分报告里有两个"P0"经我独立复核**不成立**，最终报告中不采纳：

1. **"`AutoModelForCausalLM` 加载 Qwen3.5 会加载 0 个权重"——不成立（至少 0.8B 已被实测推翻）。**
   我用项目自己的环境直接执行：
   ```python
   AutoModelForCausalLM.from_pretrained(D, dtype=torch.bfloat16, output_loading_info=True)
   # class Qwen3_5ForCausalLM, params 752,393,024
   # missing_keys = 0, unexpected_keys = 0
   ```
   并逐权重比对 `model.embed_tokens.weight` 与 safetensors 中的
   `model.language_model.embed_tokens.weight`，`torch.equal(...) == True`。
   0.8B 与 4B 的 checkpoint key 布局相同（都是 `model.language_model.*`），因此"4B 一定 0 权重"的推论不成立；4B 只是**装不下**（fp32 18.64 GB / bf16 text 8.41 GB > 7.62 GiB）。
   **保留的有效建议**：加载后应断言 `missing_keys`（除 tied `lm_head` 与忽略的 `mtp.*`/`model.visual.*`），并把 `transformers.__version__` 写进 metadata；但这属于 P2，不是 P0。
2. **"4B GGUF 没有 `general.file_type`"——不成立。**
   我写了一个完整消费 metadata 的独立解析器，读出：
   ```
   general.file_type = 15  (MOSTLY_Q4_K_M)
   quantize.imatrix.file = /models_out/.../Qwen_Qwen3.5-4B-imatrix.gguf
   quantize.imatrix.dataset = /training_dir/calibration_datav5.txt
   quantize.imatrix.entries_count = 248
   quantize.imatrix.chunks_count = 802
   ```
   项目 `inspect_gguf` 返回 `None` 是**解析器 bug**：`_parse_metadata` 在遇到 248,320 个 token 的大数组后把 budget 置 0 并 `break`，后续 metadata（含 `general.file_type`、`tokenizer.chat_template`）根本没读（`efficient_llm/quantization/gguf.py:259-276`）。真实缺陷是"解析器截断 + 文档据此下了错误结论"，不是"字段不存在"（见 P1-5）。

### 1.5 未验证 / 不能在本机闭环的事项（不要把推断当测量）

| 事项 | 状态 | 影响 |
|---|---|---|
| 4B `AutoModelForCausalLM.from_pretrained` 真实加载 | **未直接执行**（fp32 18.64 GB / bf16 text 8.41 GB 均超 7.62 GiB）；只验证了 0.8B 加载 + 4B 相同 key 布局 | 结论"4B 跑不动"由内存决定，不依赖加载器正确性；但 4B 加载器行为仍需在有内存的机器上确认一次 |
| llama.cpp qwen35 支持 / 版本 / flag | **未闭环**；本机无二进制、无源码；`PR #19468` 是外部资料 | P0-7 的构建必须实测 `--version` + 加载 + 生成；不要仅凭文档/PR 判断 |
| HTTP `--jinja` / `enable_thinking` 实际生效 | **未闭环**（无服务端） | 这是 4B 结果是否可信的关键；P0-7 的行为探针必须在正式跑前通过 |
| 4B 实际 RSS / decode tok/s / TTFT | **未测**（无二进制） | 本报告的 3.4–3.7 GiB / 5.0–5.3 GiB 是预算估算；正式记录必须用服务器 `/proc/<pid>/status` 实测 |
| MATH 5,000 test 自评 603 失败 | 来自 eval-auditor 的独立脚本，Lead 未重跑 | 方向与 500/500 的 66 失败一致；正式修复后应把 5,000 行自评纳入 opt-in 测试 |
| 9B Q4 常驻 6.0–6.1 GiB | 计算值，未实测 RSS | 不影响"9B 停止投入"的结论（理由是吞吐/科研价值） |
| 0.8B 历史全量结果在 transformers 5.3.0 下重跑 | **未重跑**（CPU 数小时） | 历史数字只能标 historical；不要与新实验混表 |
| ARC `arc_text_fallback` 假阳性率 | 机制已读，未统计 | 默认关闭；开启前必须量化 |

---

## 2. P0 — 正式实验前必须修

> 判定标准：不修就会产出**错误数字**、**不可复现的记录**，或**根本无法启动** 4B。以下每条都给出文件:行号、实测证据、最小修复与验收标准。

### P0-1 执行路径三重断裂：tier 行数、token 预算、manifest 状态互相矛盾

**问题（三套语义，没有一套与声明一致）**

| 组件 | smoke | standard | full | 依据 |
|---|---|---|---|---|
| `configs/benchmark/*.json` 声明 | 6 / test | 128 / test | 1319/500/872/1172 / test | `configs/benchmark/v1.json:172-195` |
| `load_tier()` / `benchmark-assets` | dev 前 6 | **dev 128** | test 全量 | `efficient_llm/data/frozen.py:235-255`、`cli.py:404-452` |
| `benchmark-run` 真实路径 | **test 全量 3863** | **test 全量 3863** | test 全量 3863 | `efficient_llm/cli.py:226-269` |

同时：

- `tier.rows_per_benchmark` 只在 `--fixtures` 分支被使用（`cli.py:249`），真实路径不截断；
- `--limit` 对真实运行被明确拒绝（`cli.py:213-214`）；
- `max_new_tokens`：`v1.json` 的 `generation` 段没有这个键，`cli.py:229-231` 回退到 `or 64`；`full.json` 又单独写 1024；experiments 配置写 512。实际 smoke/standard 都是 **64**；
- `configs/benchmark/{smoke,standard_v1,full,calibration_v1}.json` 各自硬编码了 10 项 `not_generated`，按 `benchmark.py:524-528` 覆盖 `v1.json` 的 `generated`，于是 `benchmark-run --config smoke/standard_v1/full` 被 `cli.py:246-259` 拒绝。

**证据（Lead 独立复现，不加载模型）**

用 fake backend 打桩 `create_backend`，直接调用 `_run_benchmark`：

```
TIER smoke    exit 0  generations 3863  per_task totals {gsm8k:1319, math:500, svamp:872, arc:1172}  max_new_tokens 64
TIER standard exit 0  generations 3863  per_task totals {gsm8k:1319, math:500, svamp:872, arc:1172}  max_new_tokens 64
```

再用真实 CLI：
```
benchmark-manifest --config configs/benchmark/smoke.json        -> manifest_status: not_generated
benchmark-manifest --config configs/benchmark/full.json         -> manifest_status: not_generated
benchmark-run ... --config configs/benchmark/standard_v1.json   -> error: benchmark data is not generated ... (exit 2)
```

**风险**

- `--tier smoke` 本来用于 10 分钟连通性检查，实际会跑 3863 次 4B 生成（数小时到数天），极可能中途 OOM/断电；
- 64 token 预算下 GSM8K/MATH 的 CoT 几乎必然截断（项目自己的 `results/token_length_stats.json`：GSM8K median 196.5、p90 310.5），accuracy 与 latency 都不可解释；
- 各量化臂都截断时差异被压平，会得到"Q4 无损"的假结论；
- `experiments/qwen35_4b/configs/*.json` 的 `config_path` 全部指向 `standard_v1.json`/`smoke.json`，**4B standard 实验即使装了 llama-server 也会被 data 门禁拒绝**。

**最小修复**

1. **确定唯一语义（建议）**：
   - smoke = 每 benchmark **6 行 dev**（wiring only）；
   - standard = 每 benchmark **128 行 dev**（开发/筛选，`selection_set=true`）；
   - full = 各 benchmark 官方 test 全量（确认性，不再调参）。
   这与 `load_tier()` 的现有行为一致，也与 V1 的"dev 用于开发、test 用于最终"精神一致；只需把 config 的 `splits` 从 `test` 改到 `dev`，并修正文档。
2. `cli.py:_run_benchmark` 改为消费 `load_tier(args.tier)`（或对 `FrozenDataset.first(n)` 取前缀），不再只取 `tier.splits[0]`。
3. 删除 `smoke.json`/`standard_v1.json`/`full.json` 里重复的 `manifest_status`，让它们从 `v1.json` 继承；只保留 `calibration_v1.json` 中真正未生成的 calibration 两项。
4. `v1.json` 增加 `generation.max_new_tokens: 512`；`cli.py:231` 的 `or 64` 改为 `or DEFAULT_MAX_NEW_TOKENS`（512），消除双默认值。
5. `write_run_record` 前断言：`per_task[task].total == tier.rows_per_benchmark(task)`（非 fixture 时），不等即 raise。

**验收标准（可直接写成测试）**

- fake backend 下：`--tier smoke` = 24 次生成、`--tier standard` = 512 次、`--tier full` = 3863 次；
- 三个 tier 的 run record：`gsm8k.total` 分别为 6/128/1319，`generation.max_new_tokens` 均为 512；
- `benchmark-manifest --config smoke.json` / `standard_v1.json` / `full.json` 均报 `all_generated`；
- `benchmark-run --config standard_v1.json --tier standard` 在没有服务时应失败在**后端连接**阶段，而不是 data 阶段。

---

### P0-2 MATH 判题系统性假阴性：完美模型上限只有 86.8%

**问题**

`efficient_llm/evaluation/answers.py:447-490` 的 `math_equal` 在 sympy 可用时先做
`sympy.simplify(expand(left - right))`；对元组、区间、角度、矩阵、方程、`\pm`、单位、逗号分组的整数等答案，`sympify` 失败后走有理数解析也失败，最终返回 `method="unparsable", correct=False`。即使预测与 gold **逐字符相同**。

**证据（Lead 独立复现）**

用项目自己的 `load_frozen('math','test')` + `MATHAdapter` + venv 的 sympy 1.14.0，把每条 gold 原样包成 `\boxed{<gold>}`：

```
MATH-500 rows 500  self-check failures 66   (13.2%)
correct under normalized_string policy: 500 / 500
```

失败类别（计数为 Lead 复核）：

| 类别 | 数量 | 例子 |
|---|---:|---|
| tuple / list / interval | 20 | `\left( 3, \frac{\pi}{2} \right)`、`(3,4]` |
| degree | 14 | `90^\circ`、`120^\circ` |
| LaTeX 命令/函数 | 13 | `\cot x`、`288 \pi` |
| matrix / 环境 | 7 | `\begin{pmatrix}...\end{pmatrix}` |
| equation | 4 | `x=5`、`5x-7y+11z+4=0` |
| `\pm` | 3 | `1 \pm \sqrt{19}` |
| 其他/单位/分组 | 5 | `10,\!080`、`\$32,\!348`、`5.4 \text{ cents}` |

eval-auditor 另测 5,000 行 MATH test，**603/5,000 = 12.1%** 同类失败。

**风险**

- 任何 `math.accuracy` 都被系统性低估最多 13.2pp；
- 这个偏差不是随机噪声，而集中在 tuple/区间/角度/矩阵题上（往往也是较难/较有区分度的题）；
- 若 0.8B/4B 的答案格式分布不同（例如 4B 更常输出 `(3,4]`），两个模型的 MATH 差异会被判题器伪造。

**最小修复**

短期（低风险、立刻可做）：

1. 在 `math_equal` 里加**安全的精确字符串短路**：`strip_latex_wrappers(reference) == strip_latex_wrappers(prediction)` → `correct=True, method="exact_string", fidelity="exact"`。这能恢复上述 66/500 的自评，且不会把错误答案判对（字符串完全相同就是完全相同）。
2. **改用/引入 `math_verify`（HuggingFace）或 lm-eval-harness 的 MATH checker** 作为主判题器；项目手写的 sympy/rational 路径保留为 fallback，并在 record 中记录实际 method。
3. 给 `MathVerdict.as_dict()` 增加 `predicted` 字段；`unparseable` 改为按 `grading.method == "unparsable"` 统计（当前 `prediction` 恒为 null，见 P1-4）。

**验收标准**

- `tests/data/test_real_data_integration.py` 新增：MATH-500 **gold 自评 500/500 correct**；MATH 5,000 test 自评 5,000/5,000（可 opt-in、耗时可控）；
- 对每道题把 gold 值 +1 或加一个错误项，**500/500 判 incorrect**（防假阳性）；
- 任一正式 MATH record 的 `unparseable_predictions` 应等于真实不可解析数（不能等于 total）。

**注意**：不要用 `math_degraded_policy="normalized_string"` 作为正式方案。它能修复自评，但会把 `1/2` 与 `0.5` 等字符串不同、数学等价的答案判错，也会把 `"2"` 与 `"12"` 这类子串关系判对，fidelity 是 low。

---

### P0-3 ARC 数字选项标签导致 22/1172 行结构性不可判

**问题**

ARC-Challenge 的 test/validation 中有一小部分行把选项标签写成 `"1","2","3","4"`，`answerKey` 也是数字；`ARCAdapter.validate_row` 用 labels 校验所以能通过，但 `answers.mc_correct` 只接受 `A..J`（`answers.py:577-590`），于是 `grade()` 抛 `ValueError`，在 `report.py:213-219` 被记为 `grading_error`，`correct=None`，从 `graded` 分母中消失。

**证据**

```
dev:  graded ok 126/128; grade errors 2  ("reference letter '1'/'4' is not one of A..D")
test: graded ok 1150/1172; grade errors 22
```

即 ARC 的 accuracy 实际是 `correct/1150`，不是 `correct/1172`；`total` 仍写 1172，形成"分母分裂"。

**风险**

- ARC 准确率被高估或低估取决于这些行是否更难；至少它不再是一个完整的 test 集准确率；
- `status=completed_with_errors` 只在顶层，`results.arc_challenge.accuracy` 看起来仍是正常数字；
- 22 行虽小（1.9%），但 ARC 的标准误在 n≈1172 时约 ±2.5pp，1.9% 的缺失不可忽略。

**最小修复**

- 在 `_arc_row` 归一化时把数字标签映射为字母：`{"1":"A","2":"B","3":"C","4":"D", ...}`；`choices.label` 同步映射。
- 或更通用：`mc_correct` 接受任意单字符标签，按 labels 顺序判断，而不是硬编码 A–J。
- `report.py` 增加 `coverage = graded/total`，`coverage < 1` 时把 accuracy 标为 `provisional`，并禁止在正式表格中只写 accuracy 不写 coverage。

**验收标准**

- ARC dev 128/128、test 1172/1172 全部可判分；
- gold 自评全对；错误字母自评全错；
- 正式 record 的 `graded == total`，或 `coverage` 字段显式存在。

---

### P0-4 `svamp.test` 不是官方 SVAMP test：872 行里 606 行来自官方 train

**问题**

`efficient_llm/data/freeze.py:187-194` 把 `ChilleD/SVAMP` 的 `train(700) + test(300)` 拼成 1000 行池，再随机抽 128 行作 dev、其余 872 行作 test。于是：

```
official train/test sizes: 700 / 300
dev  128: 94 行来自官方 train, 34 行来自官方 test
test 872: 606 行来自官方 train, 266 行来自官方 test
```

`configs/benchmark/v1.json:140-153`、`README.md:117,216`、`docs/BENCHMARK_PROTOCOL_V1.md:60-61` 只写了"dev ⊂ SVAMP 1000"，没有披露这两个关键事实。

**风险**

- `svamp.accuracy` 不是 SVAMP test 准确率，不能与任何公开 SVAMP 数字比较；
- 872 行中 69.5% 是官方训练集，公开模型普遍见过 SVAMP train，会**高估**本项目的泛化能力；
- dev 里含 34 行官方 test（11.3%），一旦用 dev 做任何选择/早停，就污染官方 test；
- 这不是"重复样本"问题（题面 0 重复），而是 **split 语义错误**。

**最小修复（二选一，必须写进 V1 文档）**

- **(A) 官方口径（推荐）**：`svamp.test` = 官方 test 300；`svamp.dev` 从官方 train 700 抽 128；报告写明 "official SVAMP test (300)"。缺点：test 只有 300 行，CI 更宽。
- **(B) 池口径**：保留 1000 池，但把 split 改名为 `pool_dev` / `pool_heldout`，并在 manifest、run record、报告表头强制标注 "not official SVAMP test; 606/872 rows are official train"。
- 无论 A/B，拒绝在 dev 上做选择后再把它当 test 报告。

**验收标准**

- 复算脚本断言：若选 A，`test ∩ official train = 0`、`dev ∩ official test = 0`；若选 B，record 必须含 `official_split="mixed"` 与 606/266 计数；
- 任何 SVAMP 结果表头出现 "official SVAMP test" 或 "pool-heldout (official train included)"；
- 更新 `docs/BENCHMARK_PROTOCOL_V1.md`、`README.md`、`configs/benchmark/v1.json` 的 provenance。

---

### P0-5 MATH-500 身份失效：清单里的 `file_sha256` 是伪值，run record 归错数据集

**问题（三层叠加）**

1. `configs/benchmark/v1.json:52-62` 只为 `math` 声明了 `EleutherAI/hendrycks_math@21a563...`，**没有 math500 的 dataset spec/revision**。MATH-500 的真实来源是 `/home/caie/datasets/math500/test.jsonl`。
2. `efficient_llm/data/freeze.py:305-313` 构造 `math:test` 的 identity 时，把 MATH **train** 的 `sha256` dict 当成 math500 的 hash，写成了字符串：

```
data/manifests/benchmark_protocol_v1/math/test.json:
  dataset_identity.dataset = "math500"
  dataset_identity.revision = None
  dataset_identity.file_sha256.test = "{'algebra': '73347f5b...', ...}"   # 字符串，不是 hex
真实 sha256 /home/caie/datasets/math500/test.jsonl = 35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132
```

3. `cli.py:278-285` 写 run record 时用 `protocol.datasets['math'].revision`，于是正式记录把 500 行 MATH-500 归到 **hendrycks_math 的 revision**；按记录重放会指向完全不同的题。
4. `benchmark-freeze --verify-only` 用同一套 buggy 代码重算，因此永远 `ok`，发现不了。
5. 附带 bug：`frozen.py:70-83` 定义了 `_math500_row`（会保留 `answer` 字段与 `subject`），但 `NORMALIZERS`（`frozen.py:105-110`）只注册了 `_math_row`，所以 math:test 实际走 `_math_row`：`answer` 取的是 **solution**（虽然 500 行都含 `\boxed`、抽取结果恰好等于 gold），`subject` 字段丢失（`MATHAdapter.sample_meta` 只能拿到 `level`）。这会让按学科分层的分析无法做，也是“MATH-500 identity 没接好”的同一类问题。

**风险**

- MATH-500 是四个 benchmark 中唯一"原始文件身份不可校验"的 test 集；
- record 的 `data.math.sample_ids`（"0".."499"）若按 `hendrycks_math/test` 解释会指错题；
- 与协议文档"pinned dataset revision + content_sha256 可重算"的承诺冲突。

**最小修复**

1. `v1.json` 增加 `math500` dataset spec：`name: HuggingFaceH4/MATH-500`（或实际下载源）、pinned revision、`source_kind: local_json`、`local_sha256: 35dc...`；`math:test` 引用它。
2. `freeze.py` 把 `m500["sha256"]["test"]` 直接传给 `freeze_math`，不要从 train rows 取 hash。
3. `validate_manifest` 增加 `file_sha256` 值必须是 64 位小写 hex；`--verify-only` 对 math:test 重新哈希 `math500/test.jsonl` 比对。
4. run record 的 `data.math.dataset` 写成 `math500`（或 structure 里拆分 `train_pool` 与 `test_source`）。

**验收标准**

- `math/test.json` 的 `file_sha256.test == 35dc4108...`，`dataset_identity.dataset == "math500"`，`revision` 非空；
- 篡改 math500 一行后 `benchmark-freeze --verify-only` 返回 MISMATCH / 非 0；
- 任一 MATH record 能唯一定位到本地 `math500/test.jsonl` 并通过 hash 复核。

---

### P0-6 可复现基线未建立：Git、venv、文档三处断裂

**问题**

- **Git**：HEAD `1e08295` 仍是旧扁平结构（`train.py`、`tara.py`、`common.py`）；新包 `efficient_llm/**`、`pyproject.toml`、`data/manifests/`、`configs/benchmark/`、多份 docs 未跟踪；`git var GIT_AUTHOR_IDENT` fatal（无 user.name/email），当前根本 commit 不了；`backup/pre-refactor-20261118` 与 `main` 指向同一 commit，不是回滚保险。直接 commit 当前 index 会得到"新路径 + 旧内容 + 缺 pyproject/manifests"的不可 import 半成品。
- **venv**：项目内无 `.venv*`；README/docs 的 `.venv-tara/bin/python` 全部 exit 127；唯一真实环境在旧项目目录。
- **文档**：§1.3 的 13 处矛盾，方向是把"已完成"写成"未完成"（README §1）或把"未生成"写成"已生成"（tier 配置）。

**风险**

- 一次 `git checkout -- .` / `git clean -fd` 会永久丢失整个重构与协议冻结；
- 任何"实验前提交基线"都无从谈起；
- 外部评审先质疑文档可信度，后面所有数字都会被连带怀疑。

**最小修复（按顺序）**

```bash
git config user.name  "<name>"      # 本地即可
git config user.email "<email>"
git add -A
git status --short                  # 人工核对：不应包含 configs/local.json、outputs/、.venv*
git commit -m "refactor: package layout, Benchmark Protocol V1 freeze, asset ledger"
git tag baseline-20261118-post-refactor
```

环境：
```bash
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install -r requirements.txt
.venv-train/bin/python -m pip freeze > requirements-train.lock.txt
.venv-train/bin/python -B scripts/run_unit_tests.py
```
把 README/docs/MLFLOW 里的 `.venv-tara/bin/python` 统一改为 `.venv-train/bin/python`（或定义 `VENV=.venv-train`）。

文档：以 `docs/ASSET_PREP_STATUS.md` 为事实源重写 README §1；删除 tier 配置里的 `manifest_status`；修正 `.venv`、测试数（810/14）、links。

**验收标准**

- `git status --porcelain -uall` 为空；`git cat-file -e HEAD:pyproject.toml`、`HEAD:data/manifests/benchmark_protocol_v1/gsm8k/train.json`、`HEAD:configs/assets.lock.json` 全部 exit 0；
- 干净 clone 中 `tests/evaluation`=125、`tests/quantization`=99、`tests/data`=38、全量=810/14；
- `grep -rn "\.venv-tara/bin" README.md docs/` 每处都有"外部解释器/先创建"的上下文。

---

### P0-7 4B 运行工具链缺失，且 GGUF 工件身份尚未验证

**问题**

- 本机没有 `llama-server` / `llama-cli` / `llama-quantize`，没有 llama.cpp 源码；`preflight` 只报告 `llama_server_in_path: false`。
- Qwen3.5-4B 的 GGUF arch 是 `qwen35`（33 blocks：32 + 1 MTP，`full_attention_interval=4`，`ssm.*` 字段，无 vision 张量，441 tensors）。它需要**支持 qwen35 的 llama.cpp 构建**；仓库没有 pin 任何 tag/commit。外部资料显示 qwen35 文本支持在 PR #19468（2026-02-10）合入，但这条外部信息未被本仓库验证，**必须以实际构建的 `--version` + 加载测试为准**。
- 4B BF16 是 `Qwen3_5ForConditionalGeneration`（multimodal）；GGUF 是 text-only（无 visual 张量）。文本任务可用，但"GGUF 与 BF16 源是否同一权重子集"没有证据。
- `docs/ASSET_PREP_STATUS.md:126` 担心 GGUF 来自 Base；我核对 `tokenizer.chat_template` 与本地 `Qwen/Qwen3.5-4B` 指令模型快照**逐字节相同（7756 B）**，`general.license.link` 也指向指令模型。更可能是指令模型，`general.base_model.*` 只是"训练基座"元数据。但还缺少权重级证明，正式记录必须写清"推断 + 验证方式"。

**风险**

- 没有真实加载测试就开跑，最常见的失败是 arch 不支持、chat template 未生效、thinking 未关闭、MTP 层处理错误；
- `server-command` 依赖 `--jinja` + `--chat-template-kwargs '{"enable_thinking":false}'`；若服务端不支持，客户端**无法感知**，4B 会输出完整 `<think>` 链，在 512 token 预算下几乎必然截断，却被归因为"量化降质"；
- 预量化 GGUF 的 `Q4_K_M` 不是 4-bit：实测参数加权 **5.551 bpw**（Q4_K 54.5% / Q6_K 37.2% / Q8_0 5.7% / Q5_K 2.4% / F32 0.1%），且由 bartowski 的 `calibration_datav5.txt`（802 chunks）imatrix 生成。把它当"统一 4-bit"会误导研究问题。

**最小修复（运维 + 少量代码）**

1. 在仓库外构建并 pin llama.cpp commit（`cmake -B build -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DCMAKE_BUILD_TYPE=Release`），记录 `llama-server --version`、commit、编译 flags。
2. 用 Q4_K_M 跑 3 条命令：`/v1/models`、一条 32-token 生成、一条 512-token 生成；检查输出不以 `<think>` 开头、`timings` 存在、`/proc/<pid>/status` RSS 记录。
3. `preflight --check-server` 增加**行为探针**：同 prompt 分别请求 `enable_thinking=false/true`，若输出相同或第一条以 `<think>` 开头 → `thinking_control: ignored_by_server`，拒绝继续。
4. `preflight` 校验 GGUF：`sha256`、`file_bytes`、`architecture=qwen35`、`tensor_count=441`、`file_type`（用修好的解析器或 `gguf-py`）、**张量类型直方图**；与实验臂声明比对，不一致即退出非 0。
5. run record 写入 `artifact_sha256`、`gguf_file_bytes`、`file_type`、`tensor_type_histogram`、`llama_server_version/commit`；不再写 `identity_verified=False` 就结束。

**验收标准**

- `preflight` 输出包含 `artifact: {sha256, file_bytes, architecture, file_type, type_histogram}` 且 `arm_match: true`；
- 故意把 `QWEN35_4B_GGUF` 指向 Q8_0 时 `arm_match: false`、exit != 0；
- `preflight --check-server` 输出 `{"thinking_control":"honored"}`；去掉 `--jinja` 后变为 `ignored_by_server`；
- 一次 32-token 生成的输出可读、非空、不含 `<think>`；
- 服务器 RSS 峰值 < 6.6 GiB（Q4 目标 < 3.5 GiB，Q8 目标 < 5.2 GiB）。

---

## 3. P1 — 建议在近期修复（影响结论解释/长期可复现）

### P1-1 `standard` 若改用 dev，会把"选择集"当"测试集"；MATH dev 与 test 的难度分布不同

- `MATH` 的 train/dev 用 `stratified_select` 的 **round-robin 均衡分配**（每层 7–8 行），不是按池比例；而 docstring 写 "proportional"（`benchmark.py:695-734`）。
  - 实测：pool `L1 7.5% / L5 30.7%`；train `L1 19.9% / L5 19.5%`；dev（`carve_pool`，实际不是 stratified）`L1 7.0% / L5 35.9%`；MATH-500 test `L1 8.6% / L5 26.8%`。
  - 用 dev 作为 standard，会得到比 test 更难/分布不同的数字，**标准档与 full 档不可直接比较**。
- V1 gsm8k dev128 与历史 MVP train256 重叠 6 行、与历史 train512 重叠 8 行；虽然很小，但方向是乐观偏置。
- 修复：明确写 "balanced (equal-per-stratum) stratification"；dev 改成真正的比例分层（或把 config 的 method 改为 `pool_carve`）；若 standard 用 dev，record 标 `selection_set=true`，报告禁止与 full test 混排。

**验收**：`benchmark-manifest` 的 method 与 manifest `selection_rule.method` 一致；manifest 记录每层计数；standard record 的 split 不是 `test`，或显式 `selection_set=true`。

### P1-2 没有置信区间 / 配对统计；128 行档位分辨率不足

- `report.py` 只输出点估计；`core/experiment.assert_same_protocol` **没有任何调用者**；配对 bootstrap/McNemar 只在旧的 `compare_fulltest.py` 里，且不认 V1 record。
- 分辨率（p≈0.4/0.5，95% Wilson）：n=6 → ±40pp；n=128 → ±8.4–8.7pp；n=500 → ±4.3pp；n=1319 → ±2.6pp。
- 配对设计（10% discordance）：n=128 的差值标准误约 2.8pp，可检测约 5.5pp；Q4_K_M 与 Q8_0 的真实差异很可能 <2pp → **128 行档位无法回答"量化损失多少"**。
- 建议：新增 `efficient_llm/evaluation/compare.py` + `cli compare-runs`：先 `assert_same_protocol`，再配对 McNemar / 配对 bootstrap（固定 seed 3407，重采样 50,000 次），输出 Δ 与 95% CI；报告标准档强制附 CI；文档写最小可检测差异。
- **更重要的研究设计**：把 **NLL / KL divergence / perplexity delta** 作为量化损伤的主指标（便宜、敏感、可用 teacher-forcing 在 Q4/Q8 两套 logits 上算），accuracy 只作为二级指标。见 §5.2。

**验收**：任意两份 record 的比较输出带 95% CI 与 p 值；不同 budget/manifest 的比较被拒绝；有单测证明。

### P1-3 `accuracy = correct/graded` 会隐藏失败

- `report.py:224-245` 的分母是 `graded`，ARC 的 22 行 `grading_error` 被剔除后仍报 `accuracy=1.0`。
- 建议：每个 task 增加 `coverage = graded/total`；`coverage < 1` 时 accuracy 标 `provisional`；正式表格必须同时显示 `graded/total`；若 `failed_samples > 0` 或 `coverage < 0.99`，`benchmark-run` 退出码非 0。

### P1-4 MATH record 的 `prediction` 恒为 null，`unparseable_predictions` 恒等于 total

- `MathVerdict.as_dict()` 没有 `"predicted"` 键（`answers.py:431-444`），`report.py:220` 取 `verdict.get("predicted")` 永远 None；`unparseable` 因此对 MATH 恒等于 total（oracle 复现：500/500）。
- 修复：`MathVerdict` 增加 `predicted`；`MATHAdapter.grade` 补 `predicted`；`unparseable` 只按 `method=="unparsable"` 统计。
- 同时：无 sympy 时 `math_checking_label` 仍返回 `fidelity="exact"`（`answers.py:511-524`），但实测 MATH-500 gold 只有 373/500 能被有理数解析器接受（上限 74.6%）。无 sympy 应标 `fidelity="reduced"`，并让 `benchmark-run` 在 MATH + 无 sympy 时拒绝或显式警告。

### P1-5 GGUF 解析器在 token 大数组处截断 metadata，且不读张量表

- `gguf.py:220-257` 的 `_skip_or_parse_array` 在 `too_big` 时把 `budget["remaining"]=0`；`_parse_metadata` 下一轮直接 `break`（`gguf.py:259-276`），于是 4B GGUF 中位于 tokens 之后的 `general.file_type`、`tokenizer.chat_template`、`quantize.imatrix.*` 全部丢失。`inspect_gguf` 对 4B 返回 `file_type=None`、`name='Qwen3.5 4B'`；9B 因为键顺序不同才读到 `file_type=15`。
- 文档 `docs/ASSETS.md:151-157` 与 `docs/ASSET_PREP_STATUS.md:130` 因此下了两个错误结论："没有 file_type"、"由 Base 转换"。实际上：`general.file_type=15`，且 imatrix 元数据完整。
- 修复：实现完整 metadata 消费（跳过数组但继续读后续 kv），并增加 `with_tensor_table=True`（约 60 行）报告逐张量类型直方图；或直接依赖 llama.cpp 的 `gguf-py`。文档以实测为准重写。
- 验收：`inspect_gguf(Q4_K_M)` 返回 `file_type=15`、`file_type_label=MOSTLY_Q4_K_M`、`has_chat_template=True`、`type_histogram={Q4_K:124, Q6_K:49, Q8_0:20, Q5_K:16, F32:232}`；与 `gguf-py` 对照一致。

### P1-6 工件/构建身份没有进入 record；Base vs Instruct 仍是推断

- `ModelIdentity.identity_verified=False` 永远为假；`artifact_sha256` 从未设置；`BackendIdentity.version` 取 `metadata.torch_version`（HTTP 后端没有这个键）→ None；没有 llama.cpp version/commit、没有 tokenizer/chat-template hash、没有实际 chat 文本。
- `preflight` 只检查文件存在，不检查 arch/file_type/tensor count。
- 修复：见 P0-7；另外在 `benchmark-run` 中记录 `tokenizer_sha256`、`chat_template_sha256`、`rendered_prompt_sha256`（或至少首条 prompt 的 template hash），保证"跨后端 prompt 相同"可审计。
- Base/Instruct：用 3 条 instruction-following prompt + Q4/Q8 输出一致性检查，记录结论；不要只靠 `general.base_model` 字段。

### P1-7 协议参数没有下发到后端，record 却记录了协议值

- `backends.py:131-137` 硬编码 `temperature=0`、`thinking=False`，`top_p/top_k/seed/thinking_mode` 从 `GenerationSettings` 取出后**从未传给 backend**。今天贪心解码下 argmax 不受 top_p/top_k 影响，结果"恰好等价"；但这是依赖服务端默认值恰好无害。
- `TransformersBackend.metadata()` 的 `"dtype": "float32"` 是硬编码字符串。
- 修复：`generate(prompt, max_new_tokens, settings=None)` 真正下发；不支持的设置写进 `metadata.unsupported_settings`；`dtype` 从模型读取；`thinking_mode` 从 protocol 取。
- 验收：loopback mock 断言 payload 含 `top_p/top_k`；`thinking_mode="enabled"` 时 payload 的 `enable_thinking` 必须为 `true`。

### P1-8 长跑没有 resume / 增量落盘 / 重试

- `benchmark-run` 只在全部结束后 `write_run_record`；`evaluate_task` 逐样本串行、无 checkpoint、无 HTTP retry。4B standard（512 样本）预计 4–6 小时/臂，一次 WSL 崩溃/OOM 全部白跑。
- `cli.py:330-338` 只在"全部样本失败"时退出非 0；部分失败仍写一个看似完整的 accuracy。
- 修复：每样本追加 JSONL（`outputs/lab/runs/<run_id>/samples.jsonl`），启动时按 `(protocol_sha256, sample_id)` 校验并 resume；HTTP 对 5xx/timeout 重试 2 次；失败率 >1% 或 coverage <0.99 时拒绝出正式报告。

### P1-9 校准池没有真正冻结，`calibration_v1` 只是计划文本

- `freeze_all` 只生成 10 个 train/dev/test 清单，不生成 calibration；`calibration_v1.json` 的 128/32 无代码消费；`calibration_v1` 的 tier 算术还把没有 calibration split 的 SVAMP/ARC 算进去。
- `build_calibration_pool` 默认 `exclude_ids=()`，不强制排除已发布 train/dev，未来 PTQ 一旦接上就可能泄漏。
- `quantization/` 的 `quantize(model, plan, spec)` 接口形状把后来者推向"整模型 in-process"，而 4B 在 7.6 GiB 下走不通。
- 建议：用 **llama.cpp imatrix** 作为校准路径（见 §5.3）；为 imatrix 生成一份 GSM8K-train-128 的校准清单并冻结；`build_calibration_pool` 强制要求 `exclude_ids`；`calibration_v1` 只声明 gsm8k/math。

### P1-10 4B 训练不可行，训练包应归档；训练数据协议与 V1 未接通

- 4B 文本 4.206B 参数：fp32 16.82 GB、bf16 8.41 GB，均 > 7.62 GiB；`.venv-tara` 无 bitsandbytes，CPU 4-bit 训练不在支持面。**4B SFT/LoRA/QLoRA 不是"慢"，是"装不下"。**
- 0.8B 训练是可行的（历史 1439 s/50 步、峰值 6.31 GiB；实测加载/96 目标/3,194,880 可训练参数与历史一致），但当前树没有 `.venv`/`.cache`，`scripts/train_mvp.sh:5` 仍调用已不存在的 `train.py`。
- 训练仍用 `load_dataset("openai/gsm8k")` + `shuffle(seed=3407)`，从不读 `data/manifests/benchmark_protocol_v1/gsm8k/{train,dev}.json`；传统 256 池与 V1 train 只重叠 8 行。`README.md:7` 的"三条路线共享同一套数据协议"不成立。
- `sft.py` 与 `runner.py`/`runtime.py` 是两套并行训练实现/双 schema；MLflow（0.8B）与 benchmark run record（4B）两套追踪互不相通。
- 建议：立即冻结 4B 训练计划；把 `efficient_llm/training` 中除 `sft.py`/`merge.py`/`legacy_inference.py`/`peft/presets.py`（约 493 行）外的部分归档到 `archive/0p8b_peft/`（保留 git 历史，从默认测试发现中移除），docs 指向归档；若未来做 0.8B SFT，先接 V1 train/dev manifest（或明确标为 historical pool）。

### P1-11 "Q4_K_M" 不是 4-bit；混合精度在 llama.cpp 里已经存在

- 实测 Q4_K_M：参数加权 **5.551 bpw**（Q4_K 54.5% / Q6_K 37.2% / Q8_0 5.7% / Q5_K 2.4% / F32 0.1%），并由 `calibration_datav5.txt` imatrix 生成。把它描述成"4-bit 基线"会误导：
  - 与 Q6_K（6.56 bpw）的差距只有约 1 bpw，不是 2.5 bpw；
  - 与 Q8_0（8.5 bpw）的"量化损失"部分来自本来就用 Q6_K 的敏感张量。
- 若研究"任务感知混合精度"，需要一个**统一基线**（如 Q4_K_S / Q4_0）和 `llama-quantize --tensor-type-file` 的 per-tensor 覆盖；bartowski 的 Q4_K_M 是一个现成的通用 recipe，不是本项目的任务感知分配。
- 验收：registry/文档把 `gguf-q4_k_m` 标为 "mixed k-quant ≈5.55 bpw"，不要写 "4-bit"；实验臂明确写出实际 bpw。

### P1-12 ARC/MATH 的"exact" fidelity 标注过于乐观

- GSM8K/SVAMP 的抽取在无 `####` 时回退"最后一个数字"（`legacy_gsm8k.py:153-165`）；这是启发式，不是 exact。`docs/BENCHMARK_PROTOCOL_V1.md:147-149` 把 fidelity 写成 exact，容易让读者以为抽取也是精确的。
- ARC `arc_text_fallback=True` 时用选项文本子串匹配（`answers.py:584-589`），短选项（"2"、"0"）可能把错误字母判对；默认关闭，但一旦开启就会引入假阳性。
- 建议：record 区分 `extraction=exact|fallback`，统计 fallback 命中率；`arc_text_fallback` 只对长度 ≥N 的选项启用，且 text_match 只作为辅助证据，不作为 OR 判对。

### P1-13 9B 应停止投入；理由不是内存

- 9B Q4_K_M 6.169 GB，KV 16 MiB @2048、SSM state 48 MiB，常驻约 6.0–6.1 GiB，available 6.9 GiB 下**能跑**；Q2_K 更宽松。`docs/QUANTIZATION_ROADMAP.md:94` 的"2-bit 也接近上限"是错的。
- 真正理由：吞吐（比 4B 慢约 2.2×，standard 512 样本可能十几小时）、科研价值与 4B 同构、没有 BF16 源做 PTQ、6.0 GiB 常驻 + WSL 浏览器/编辑器容易 OOM。
- 建议：保持 `enabled:false`；文档改写成"吞吐/科研价值否决"，不要写"内存不可行"；不要为 9B 做 Q4/Q3/Q2 评测。

### P1-14 WSL2 的 7.62 GiB 是默认值，不是硬上限

- `/etc/wsl.conf` 无 memory 项，`.wslconfig` 只有 mirrored/dnsTunneling/autoProxy/swapFile；7.62 GiB = 宿主 15.73 GiB × 50% 默认值，swap 2 GiB = 25% 默认值。
- 这是**可选优化**：`memory=10GB`、`swap=8GB`、`processors=12` 可让 Q8_0/9B 更从容，也可能让 4B BF16 的逐层 PTQ 更好做（但仍不建议全模型 bf16）。
- 风险：设置过高会挤压 Windows；改完后要重新测 `free -h` 并写进实验记录。不要把它当成解决 4B 训练/PTQ 的银弹。

### P1-15 历史 0.8B 结果的复现边界要写清

- 历史结果（A/E/G full-1319、32 题 base/LoRA、vLLM APC）是**冻结的历史测量**，不是本次环境重跑。原 vLLM 环境（vLLM 0.32.0+cpu / torch 2.13 / transformers 5.19）已不存在；0.8B 原始训练用 transformers 4.57.0.dev0，而当前 venv 是 5.3.0。
- 0.8B 全量重跑在 CPU 上要数小时到十几小时，且数值可能因 transformers 版本变化；不要把"历史数字"与"新跑数字"混在同一张表里。
- 建议：`results/` 保留为 historical；新实验另开 `results/v1_2026/`，record 里写 `historical_measurement=false` 与 `transformers_version`。

---

## 4. P2 — 可以暂缓甚至不做

1. **删除/归档重复实现**：`gsm8k_full_benchmark.py`（1,001 行）、`compare_fulltest.py`（460）、`compare_experiments.py`（219）与新的 `evaluation/` 功能重叠；`inference/perf.py`、`evaluation/report.py`、`legacy_api.py` 三处各有一套 latency/p95 实现。保留历史读取器可以，但不要再扩展。
2. **`run_perf` 的 `latency_seconds` 汇总把"每次 group wall"当 latency**（`perf.py:300-330`）；`repeats=3` 时 p95 就是最大值。建议 n<20 不输出 p95，或改名为 `group_wall`。
3. **`materialised_count` 永远 None**（`benchmark.py:849`）；`load_frozen` 不调用 `validate_manifest`（`frozen.py:169-176`）；`FrozenDataset.first()` 不重算 `content_sha256`（`frozen.py:150-156`）。低价修复。
4. **`data_status` 的 upstream 可用性只看 `data/local/`**（`loaders.py:339-345`），与 `/home/caie/datasets` 现实不符；`calibration_status` 的 reason 也过期。
5. **`benchmark-assets` 的 tier→split 映射硬编码**（`cli.py:410-417`），应读 config；`math/test.json` 的 fake hash 修复后重新 freeze。
6. **`run_id` 包含 `experiment_time`**（`experiment.py:223-224`），不是纯内容寻址；文档"stable run id (not from clock)"不准确。`artifact_sha256` 从未填。
7. **run record 内联全部 samples**（`build_result` 的 `samples` + `per_task`），5,000 行 × 长文本会让 JSON 到几十 MB；建议 samples 单独 JSONL，record 只存路径/hash。
8. **`.gitignore`/锁文件卫生**：`assets.lock.json` 的 `root` 是绝对路径；`requirements-mlflow.lock.txt` 与旧 venv 一致但训练无 lock；0.8B 不在 assets.lock；`*.jsonl` 全局忽略可能误伤未来校准数据。
9. **`math500_vs_math_test()` 定义了但从未调用**（`freeze.py:476-493`）；"500/500 overlap 已验证"缺少可执行证据。加一个 opt-in 测试即可。
10. **`TierSpec.total` 的 `isinstance(datasets,int)` 分支**（`benchmark.py:229-231`）是死代码；`SPLIT_PROVENANCE`/`FULL_TEST_ROWS` 与 config 重复维护；`configs/benchmark/v1.json:16` 的 name 是 `benchmark-standard-v1`，与文件/协议不一致。
11. **WSL/CPU 调优**：`--threads 4` 对 16 逻辑/8 core 可能偏小，需实测 4/8/12；`--n-gpu-layers 0` 正确；开 `--no-mmap`/`--mlock` 要谨慎（mlock 7.6 GiB 会失败）。
12. **`scripts/train_mvp.sh` 的 `train.py` 路径**：一行修复；但 4B 不训练，优先级低。

---

## 5. 架构、Scope 与研究设计判断

### 5.1 架构：好的部分很好，坏的部分是"新旧两套并存 + 范围膨胀"

**做得好的（建议保留）**

- `efficient_llm/core/benchmark.py` 的协议 dataclass、严格 config 校验、确定性抽样、清单状态——**设计意图和执行质量都不错**。
- `data/manifest.py` + `data/freeze.py` 的冻结思路（stable sample IDs、content hash、互斥检查、可重算）——这是项目最有价值的资产。
- `evaluation/answers.py` 的"每任务独立判题 + fidelity 标注"方向正确（虽然 MATH 实现要换）。
- `core/experiment.py` 的"四项独立、aggregate 强制 null、未测量 None + reason"——比大多数个人项目严谨。
- 后端适配器的"不静默忽略、失败不写成成功、HTTP token 只信 usage"——好的工程习惯。

**结构性问题**

1. **三套并行栈**：
   - 评测：`legacy_api.py`（CLI `evaluate`/`benchmark` 用）vs `evaluation/report.py`（`benchmark-run` 用）；
   - 数据：训练用 `load_dataset + shuffle` vs V1 用 `data/frozen`；
   - 追踪：MLflow（0.8B）vs run record（4B）。
   重构没有统一，而是"保留旧的 + 新增一层"，导致 34k 行里真正服务 4B 主线的约 6k 行，其余是历史/接口/重复。
2. **过度设计的量化层**：`quantization/` 1,132 行，`registry` 9 项全 `planned`，`sensitivity`/`calibration` 的 `quantize`/`run_layer_sensitivity`/`plan_mixed_precision` 全是 `NotImplementedError`。这些代码本身"诚实"，但**接口形状**（`quantize(model, plan, spec)`）把后来者推向整模型 in-process，而这条路在 7.6 GiB 下走不通。真正该做的是 llama.cpp 工具链集成，不是继续扩这个包。
3. **训练包占 55.5%**：10,433 行 + 8,542 行测试，与 4B 主线无 import 关系；4B 又不可训练。它现在的主要作用是增加维护/回归成本。
4. **重复的"真值来源"**：config vs manifest vs 代码常量三处维护 tier 行数/方法/provenance；这正是 P0-1/P0-4/P0-5 的温床。

**建议的目标结构（不要求一次做完）**

```
efficient_llm/
  core/          # 协议 + run record（保留）
  data/          # manifest/frozen/loaders（保留，修 identity）
  evaluation/    # answers/protocol/report（保留，换 MATH checker）
  inference/     # backends + perf（保留，补 server RSS/streaming）
  cli.py         # 只做编排（修 tier 接线）
  archive/       # training/peft/tracking（从主包移出，默认不 import）
experiments/     # 每臂一个可执行 manifest（不再只是计划 JSON）
scripts/         # build_llama.sh / run_server.sh / run_arm.sh / compare_runs.py
docs/            # 单一事实源
```

### 5.2 研究问题与统计分辨率：现在这套设计无法回答"量化损失多少"

这是比代码 bug 更根本的问题。

- 4 个 benchmark × 5 个量化臂 × standard 128 行 = 2,560 次生成；4B CPU 每次 20–60 s，约 14–43 小时。即使跑完，n=128 的 point accuracy CI 是 ±8.4pp，配对后可检测差异约 5.5pp。
- Q4_K_M（5.55 bpw）vs Q8_0（8.5 bpw）在 GSM8K 上的差异经验上通常只有 1–3pp；MATH 可能 1–5pp。**用 accuracy 作为主指标，在这个算力下大概率得到"无显著差异"，而这不是"无损"，只是分辨率不够。**
- 推荐的指标层级：
  1. **部署指标（最硬、最便宜）**：服务器 RSS、加载时间、TTFT/TPOT（用流式或 llama.cpp `timings`）、decode tok/s、prefill tok/s、每 token 能量（可选）。这些只需几十次调用，重复性高。
  2. **分布指标（量化损伤的主指标）**：在固定 128–512 条 held-out 文本/题目上，用 teacher-forcing 计算 Q4 vs Q8 的 **NLL / perplexity / per-token KL**。llama.cpp 有 `llama-perplexity`；也可用 Python 读 GGUF logits（慢但样本少）。KL 对量化误差的敏感度远高于 accuracy。
  3. **任务指标（二级）**：GSM8K/MATH dev 128 的 accuracy + 配对 CI；只在 KL/NLL 显示明显差异时，才值得上 full test。
- 结论表述规则：
  - 不得写"Q4_K_M 无损"；只能写"在本样本量下未观察到 >Xpp 的差异，95% CI 上限为 Y"；
  - 不得把 standard（dev/128）与 full（test）数字混排；
  - 不得把 0.8B 历史数字与 4B 新数字直接比较（tokenizer/预算/后端不同）。

### 5.3 量化的现实路线：llama.cpp imatrix + per-tensor type，不是 Python PTQ

**为什么 Python PTQ 不可行**

| 方案 | 权重常驻 | vs 7.62 GiB | 结论 |
|---|---:|---|---|
| fp32 全模型（`common.load_model` 现状） | 18.64 GB | +144% | 不可能 |
| bf16 全模型（含 vision + mtp） | 9.32 GB = 8.68 GiB | 缺 1.06 GiB | 不可能 |
| bf16 text-only（去 vision/mtp） | 8.41 GB = 7.83 GiB | 缺 0.21 GiB（vs available 缺 0.93） | 不可能 |
| `device_map="cpu"` / `low_cpu_mem_usage` | 同上 | — | 不改变常驻 |
| `device_map="disk"` 换页 | 每层 263 MB 换入换出 | 理论可行 | 一次校准数百次 8 GB 级 swap，量级否决 |
| **逐层流式 RTN** | 单层 ~263 MB + 激活 | 峰值可 <1.5 GiB | **唯一可行形态**，但需要自己写 GGUF writer/转换 |

**为什么 llama.cpp 路线更值得**

- llama.cpp 已支持 `llama-imatrix`（激活重要性）与 `llama-quantize` 的 `--imatrix`、`--tensor-type` / `--tensor-type-file`（具体 flag 以实际构建 `--help` 为准）。
- 在 7.6 GiB 下，Q4_K_M 模型（3.0 GB）做 imatrix 前向是可行的（Q4 常驻 3.0–3.4 GiB）；llama.cpp 输出 imatrix 后再 quantize 回 Q4/Q5/Q6，不需要 Python 全模型。
- 现有的 `Q4_K_M` 已由 bartowski 的 `calibration_datav5.txt`（802 chunks）生成。**可直接做的受控 A/B**：用项目自己的 GSM8K-train-128（或 MATH-train-32）替换校准语料，重跑 imatrix + 同一 `--tensor-type-file`，比较 Q4_K_M 的 NLL/KL 与 dev accuracy。
- 进一步：用 `--tensor-type-file` 把敏感张量（例如 `blk.N.ffn_down`、`attn_qkv`）升到 Q6_K/Q8_0，测内存/延迟/精度三角；这才是"任务感知混合精度"的可发表形态。
- **不要**做：GPTQ/AWQ/llm-compressor（产物 llama.cpp 不认、CPU 无 kernel）、自写 GGUF writer（格式/量化 block 太复杂）、F16 参考臂（8.6 GB，装不下）。

### 5.4 Scope：哪些工作可以完全停止

| 工作 | 判断 | 理由 |
|---|---|---|
| 9B 任何推理/量化/训练 | **停止（保持 disabled）** | 4B 已够慢；9B 与 4B 同构、无 BF16 源、科研价值重复；内存其实够（Q4 6.0–6.1 GiB） |
| 4B SFT/LoRA/QLoRA | **停止** | fp32 16.8 GB / bf16 8.4 GB > 7.6 GiB；无 bitsandbytes；CPU 4-bit 训练不支持 |
| 4B 知识蒸馏 / RLVR | **停止（近期）** | 教师/策略推理成本 × 数据量 = 数周；4B 无法训练；0.8B RLVR 也要大量 CPU 时间 |
| 自写 Python PTQ（RTN 除外） | **停止** | GPTQ/AWQ 的 Hessian/激活统计在 7.6 GiB 下不可行；产物与 llama.cpp 不兼容 |
| 自写 GGUF writer / 逐层 RTN 写 GGUF | **暂缓** | 只有做"新量化算法"才需要；当前研究问题用 llama.cpp 工具即可 |
| 逐层 torch 敏感度 / 混合精度搜索 | **停止** | 需要 FP+量化两套前向；改用 imatrix + `--tensor-type-file` |
| F16 参考臂 | **停止** | 8.6 GB，结构性不可行；用 Q8_0 作 near-lossless 参考并声明 fidelity |
| vLLM for 4B/9B | **停止** | 4B 走 llama.cpp；vLLM 只保留 0.8B 历史结果，不要重建环境 |
| MLflow 现行能力 | **归档** | 新仓库无 `.venv-mlflow`；以 run record 为唯一记录 |
| TaRA/DoRA/formal/continuation/tracking 维护 | **归档** | 0.8B 一次性研究，已冻结；不再修 bug/加功能 |
| 在 accuracy 上证明"量化无损" | **停止** | 分辨率不足（§5.2）；用 NLL/KL + 部署指标 |
| 让 `verified_by_container=True` | **停止** | 容器只能声明，不能证明；记录 hash + tensor histogram 即可 |
| 非流式客户端测 TTFT/TCP | **停止** | 物理上不可测；要 TTFT 就上流式/llama.cpp `timings` |
| dev/test 双口径并存 | **停止** | 选一套并冻结；禁止 standard 与 full 混排 |
| 继续扩 `quantization/registry` | **停止** | 不是研究产出；9 项 planned 没有信息增量 |

---

## 6. 建议的 4B 实验设计（个人算力版）

### 6.1 阶段与预算

| 阶段 | 内容 | 样本 | 预计时间 | 产出 |
|---|---|---|---:|---|
| E0 连通性 | llama-server + Q4_K_M；3 条 prompt；thinking probe；RSS/延迟 | 24 | 15 min | runtime smoke JSON |
| E1 部署基线 | Q4_K_M / Q6_K / Q8_0；GSM8K+MATH+SVAMP+ARC dev 128 | 512×3 | 4–6 h/臂 | 每臂 record + 服务器 RSS/延迟 |
| E2 量化损伤 | Q4/Q8 在同一 512 条上的 NLL/KL（teacher forcing，Q8 作参考） | 512 | 1–2 h | KL/NLL 表 |
| E3 方法实验 | imatrix A/B（bartowski vs 本项目 GSM8K-train-128）+ `--tensor-type-file` 2–3 个分配 | 512×2–3 | 1–2 天 | 受控对比 |
| E4 确认 | 仅 2 个最终臂跑 full test；配对 CI | 3863×2 | 1–2 天/臂 | 最终表 |

**关键点**：E1/E2 用 dev 128 做筛选与损伤测量；E4 才碰 test，且只碰一次/臂。不要一上来跑 full（官方 test 被历史 0.8B 用过，重复使用会进一步降低其证据价值）。

### 6.2 内存/延迟预算（Q4/Q8）

```
Q4_K_M 权重 3.013 GB
KV cache（2048 ctx）= 8 full-attn layers × 4 KV heads × (256+256) × 2 B = 8192 B/token × 2048 = 16.8 MB
SSM state = 24 linear layers × 4096 inner × 128 state × 4 B = 50.3 MB
运行时/计算缓冲 ≈ 0.3–0.6 GB
=> Q4 常驻 ≈ 3.4–3.7 GB（< 6.9 GiB available，余量充足）
Q8_0 权重 4.622 GB => 常驻 ≈ 5.0–5.3 GB（可行，但别同时开浏览器）
Q6_K 3.805 GB => ≈ 4.2–4.5 GB
F16 ≈ 8.6 GB => 不可行
```

注：KV 只有 16 MiB 是因为 qwen35 只有 8/32 层是 full attention；这是该架构在长上下文 CPU 部署上的优势，值得写进研究记录。

### 6.3 指标与报告

- **必须记录**：GGUF sha256/file_bytes/file_type/tensor histogram、llama.cpp version+commit、启动命令、threads/ctx/parallel、chat template hash、实际 prompt token 数、finish_reason、生成 token 数、每样本延迟、服务器 RSS 采样（`/proc/<pid>/status`，不是客户端 RSS）。
- **报告格式**：四 benchmark 分列 + `graded/total` + 95% CI + 截断率 + 每样本失败数；不做总分。
- **统计**：两臂比较用同 sample IDs 的配对 McNemar/配对 bootstrap；先跑 `assert_same_protocol`。
- **结论边界**：如果 95% CI 跨 0，只能写"未观察到显著差异"，不能写"无损/非劣"；如果 n=128，明确写"最小可检测差异约 5.5pp"。

---

## 7. 直接回答四个问题

### 7.1 当前项目是否已经具备开始 4B 真实推理实验的条件？

**不具备。** 资产、数据、清单、判题框架的"骨架"已就绪，但：

- 执行层 P0-1（tier/预算/状态）会让 `--tier smoke` 实际跑 3863 行 @64 token；
- 判题 P0-2/P0-3 会让 MATH/ARC 数字错误；
- 数据 P0-4/P0-5 会让 SVAMP/MATH-500 结论不可比/不可复现；
- 工具链 P0-7 没有 llama-server，且没有 pin 版本；
- 可复现 P0-6 没有 git/venv 基线。

**修复 P0-1/2/3/6/7 后（约 2–3 人日），即可开始 E0/E1。** P0-4/P0-5 是数据口径决策，建议在 E1 前完成（否则 SVAMP/MATH 的正式数字要重跑）。

### 7.2 哪些问题必须在第一次正式实验前修复？

必须：P0-1、P0-2、P0-3、P0-4、P0-5、P0-6、P0-7。
建议同时：P1-2（CI/配对工具）、P1-3（coverage）、P1-4（MATH prediction）、P1-5（GGUF 解析器）、P1-6（工件身份）、P1-8（resume）。
如果时间极紧，最小集合是：**P0-1 + P0-2 + P0-3 + P0-7 + P0-6**；但 SVAMP/MATH-500（P0-4/5）不修，就只能报告 "GSM8K + ARC" 两个指标。

### 7.3 哪些架构或环境工作完全可以停止折腾？

见 §5.4。一句话：**9B、4B 训练、Python PTQ（GPTQ/AWQ）、自写 GGUF writer、F16 臂、vLLM、MLflow 现行能力、TaRA/DoRA/formal/tracking 维护、用 accuracy 证明无损、非流式测 TTFT、dev/test 双口径、继续扩 quantization registry**。

### 7.4 如果交给另一个成本更低的编程模型实施，最合理的修改任务如何划分？

见 §8。原则：

- **先修"会产生错误数字"的代码（T1/T2/T3），再修"可复现基线"（T4），最后修"工具链/统计/归档"（T5–T8）**；
- 每个任务有**互不重叠的写范围**和**可自动验收的命令**；
- 研究设计决策（SVAMP 口径、标准档用 dev 还是 test、量化路线取舍）**不要交给低成本模型**，由你/Lead 决策后写成明确 spec；
- 低成本模型适合做：tier 接线、判题器替换/短路、ARC 标签归一化、CI/配对工具、归档移动、文档数字对齐；
- 不适合做：MATH 判题器从零重写（需要数学/评测经验）、llama.cpp 构建排错、量化方案取舍。

---

## 8. 实施任务拆分（可直接交给低成本模型）

> 约定：每个任务只改自己列出的文件；先写失败测试/验收命令，再改实现；不要顺手重构无关模块；不要改 `outputs/`、不要提交/推送；完成后在 `outputs/review/` 留一份简短变更说明。

| ID | 任务 | 写范围 | 依赖 | 验收 | 预估 |
|---|---|---|---|---|---|
| T1 | **tier/预算接线**：统一 smoke=6 dev、standard=128 dev、full=test；删除 tier 配置里的 `manifest_status`；`v1.json` 加 `max_new_tokens:512`；`cli.py` 消费 `load_tier`；record 断言行数 | `efficient_llm/cli.py`、`efficient_llm/data/frozen.py`、`configs/benchmark/*.json`、`tests/evaluation/test_cli_benchmark.py`（新增 fake backend 计数测试） | 无 | fake backend：24/512/3863；`--config smoke/standard/full` 均 `all_generated`；`max_new_tokens=512`；测试全绿 | 0.5–1 d |
| T2 | **判题器修复**：MATH 加 exact-string 短路并接入 `math_verify`（或等价替换）；ARC 数字标签归一化；`MathVerdict` 增加 `predicted`；`unparseable` 按 method 统计 | `efficient_llm/evaluation/answers.py`、`tasks/math.py`、`tasks/arc.py`、`report.py`、`tests/evaluation/test_answers.py`、`tests/data/test_real_data_integration.py` | 无 | MATH-500 gold 500/500；5,000 test 5,000/5,000；ARC 1172/1172；错误答案 500/500 拒绝；正式 record 的 `predicted` 非空 | 1–2 d |
| T3 | **数据口径**（需 owner 决策）：SVAMP 官方 split 或改名 pool；MATH-500 dataset spec + 真 hash；重冻 V1.1（保留旧清单只读）；更新 docs/config | `configs/benchmark/v1.json`、`efficient_llm/data/freeze.py`、`data/manifests/benchmark_protocol_v1/**`、`docs/BENCHMARK_PROTOCOL_V1.md`、`README.md`、`tests/data/*` | owner 先选 A/B | `svamp.test ∩ official train = 0`（A）或 record 带 mixed 标记（B）；`math/test.json` hash 正确；`--verify-only` 能发现篡改 | 1–2 d |
| T4 | **可复现基线**：git identity + `git add -A` + commit/tag；创建 `.venv-train` + lock；修正 README/docs 的 `.venv`、状态、测试数；修 `scripts/train_mvp.sh` | `.git/config`、`README.md`、`docs/*.md`、`requirements-train.lock.txt`、`scripts/train_mvp.sh` | T1–T3（干净树） | `git status` clean；clone 后测试 810/14；`grep .venv-tara` 有上下文；README §1 与实测一致 | 0.5–1 d |
| T5 | **4B 运行时**（运维）：构建/固定 qwen35 llama.cpp；写 `scripts/build_llama.sh`、`scripts/run_4b.sh`、`scripts/probe_server.py`；`preflight` 校验 GGUF hash/arch/file_type/tensor histogram + thinking probe | `scripts/*`、`efficient_llm/cli.py`（preflight）、`efficient_llm/quantization/gguf.py`（或调用 gguf-py）、`docs/EFFICIENT_LAB.md` | T4（环境） | `/v1/models`、32-token 生成、`thinking_control=honored`、RSS<6.6 GiB；preflight `arm_match`；记录 version/commit | 1–2 d |
| T6 | **比较与统计**：`efficient_llm/evaluation/compare.py` + `cli compare-runs`；`assert_same_protocol` 前置；配对 McNemar/bootstrap；CI；coverage/provisional | `efficient_llm/evaluation/compare.py`（新）、`cli.py`、`report.py`、`tests/evaluation/test_compare.py`（新） | T1 | 两份 record 输出 Δ/CI/p；不同 budget/manifest 被拒；单测 | 1 d |
| T7 | **量化路线收敛**：修 `gguf.py` metadata 截断 + `with_tensor_table`；文档改 "Q4_K_M≈5.55bpw"；`calibration_v1` 只保留 gsm8k/math；写 `docs/IMATRIX_PLAN.md`（不实现 PTQ math） | `efficient_llm/quantization/gguf.py`、`docs/QUANTIZATION_ROADMAP.md`、`docs/ASSETS.md`、`configs/benchmark/calibration_v1.json`、`tests/quantization/test_gguf_parser.py` | T5 | `inspect_gguf` 返回 file_type=15/chat_template/type histogram；与 gguf-py 对照；文档无 "Base/无 file_type" 错误 | 1 d |
| T8 | **归档训练/追踪**：把 `training` 除 493 行外移到 `archive/0p8b_peft/`；从默认测试发现移除；docs 指向归档；`efficient_llm.cli` 保持不 import torch | `efficient_llm/training/**`、`archive/**`、`tests/training/**`、`scripts/run_unit_tests.py`、`docs/MIGRATION.md` | T4 | `efficient_llm/training` ≤1,000 行；测试数约 300–350、<20s；历史 docs 链接不失效 | 1–2 d |
| T9 | **长跑鲁棒性**：每样本 JSONL、resume、HTTP retry、失败率/coverage 门禁 | `efficient_llm/evaluation/report.py`、`cli.py`、`tests/evaluation/test_cli_benchmark.py` | T1/T6 | 中断后可 resume；部分失败时 exit!=0 且 accuracy=provisional | 0.5–1 d |
| T10 | **P2 卫生**：`materialised_count`、`load_frozen` 校验、`first()` hash、`run_id`、record samples 外置、`.gitignore`、`math500_vs_math_test` 测试 | 对应小文件 | T1–T8 | 单测 + 文档 | 0.5 d |

**建议执行顺序**：T1 → T2 → T3 → T4 → T5 → T6 → T7 → T8 → T9 → T10。
T1/T2/T3 可并行（文件不重叠）；T4 必须等前三者完成；T5 可与 T6 并行；T8 最后（避免移动文件造成 merge 冲突）。

**给低成本模型的硬约束**：

1. 不许改 `configs/local.json`（gitignored，属于操作者）；
2. 不许在实现 T1/T2 时顺便"优化"协议 dataclass 或重命名模块；
3. 数学判题器（T2）必须保留 `method/fidelity` 记录，不得把 `unparsable` 静默当 correct；
4. T3 重冻清单必须保留旧清单副本（`data/manifests/benchmark_protocol_v1_pre_v1_1/`）并写迁移说明；
5. 每个任务结束跑 `.venv-train/bin/python -B scripts/run_unit_tests.py`，不许降低现有 810 项；
6. 不要新增依赖到 stdlib-only 层（`math_verify` 只能作为可选依赖，缺失时降级并标 fidelity）。

---

## 9. 附：本次审查执行的证据命令（可复现）

```bash
# 环境/资产/测试
free -h; grep MemTotal /proc/meminfo; lscpu
python3 scripts/verify_assets.py                    # ok=True missing=0 mismatched=0（2:13）
/home/caie/projects/qwen3.5-0.8b-lora-cpu-inference/.venv-tara/bin/python -B scripts/run_unit_tests.py
                                                    # 810 tests, 14 skipped, OK
python3 -m unittest discover -s tests/evaluation -t .   # 125 OK
python3 -m unittest discover -s tests/quantization -t . # 99 OK
python3 -m unittest discover -s tests/data -t .         # 38 OK（6 skip）
python3 -m efficient_llm.cli benchmark-manifest         # all_generated
python3 -m efficient_llm.cli benchmark-assets           # 24/512/3863（但 standard 来自 dev）

# P0-1：fake backend 证明 smoke/standard 都跑 3863 行 @64 token
# 见 §2 P0-1 的脚本；也可用 tests 中的 fake backend 复现

# P0-2：MATH gold 自评 66/500 失败
# 见 §2 P0-2 的脚本；5000 行 MATH test 为 603 失败

# P0-3：ARC 22/1172 grading_error
# 见 §2 P0-3 的脚本

# P0-4：SVAMP 官方 split 混入
# 见 §2 P0-4 的脚本

# P0-5：MATH-500 伪 hash
sha256sum /home/caie/datasets/math500/test.jsonl
python3 -c "import json; d=json.load(open('data/manifests/benchmark_protocol_v1/math/test.json')); print(d['dataset_identity'])"

# P0-7：GGUF 元数据（完整解析 vs 项目解析器）
python3 -c "from efficient_llm.quantization.gguf import inspect_gguf; i=inspect_gguf('/home/caie/models/qwen3.5/4b/gguf/Qwen_Qwen3.5-4B-Q4_K_M.gguf', with_sha256=False); print(i.file_type_id, i.architecture, i.tensor_count)"
# 完整解析：general.file_type=15, chat_template=7756 B, imatrix dataset=calibration_datav5.txt
```

**原始分报告**（本地、未入库）：

- `outputs/review/env_repro_audit.md`（607 行）
- `outputs/review/eval_audit.md`（854 行）
- `outputs/review/inference_quant_audit.md`（717 行）
- `outputs/review/training_audit.md`（693 行）

**交叉核验纠错**（见 §1.4）：

- "AutoModelForCausalLM 加载 0 权重"不成立（0.8B 实测 missing=0/unexpected=0，权重逐元素相等）；
- "4B GGUF 没有 general.file_type"不成立（实际 15；是项目解析器在 token 大数组处截断）。

---

## 10. 一句话总结

**这个项目最值钱的是"冻结数据 + 诚实语义 + 可审计 run record"；最危险的是"执行层没接上协议"和"用 128 行的 accuracy 去回答量化损失"。先把 7 个 P0 的判题/档位/身份/工具链修好、把 llama-server 固定到支持 qwen35 的构建、把训练/9B/vLLM/Python PTQ 全部归档或停掉，再用 imatrix + per-tensor type + KL/NLL + 部署指标做 4B 量化研究——这才是一个 CPU-only 个人项目能站得住的贡献。**
