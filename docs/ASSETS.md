# 模型与 Benchmark 资产台账 — 2026-11-18

本文件记录本项目所有**长期可复用的离线研究资产**：模型权重、公开数据集的来源、精确 revision、文件大小与 SHA256。

> **资产不在 Git 仓库内。** 模型权重大约 36 GB、原始数据约 8 MB，全部保存在 `/home/caie/` 下、项目仓库之外。
> 仓库内只保存**冻结的样本清单**（`data/manifests/benchmark_protocol_v1/`，共 224 KB）与协议配置文件。

## 1. 目录布局

```text
/home/caie/                      # WSL2 虚拟磁盘，物理位于 Windows D 盘
├── models/qwen3.5/
│   ├── 4b/original/             # Qwen/Qwen3.5-4B BF16 源模型（PTQ 与混合精度量化的输入）
│   ├── 4b/gguf/                 # Q8_0 / Q6_K / Q4_K_M 标准量化基线
│   └── 9b/gguf/                 # Q4_K_M / Q3_K_M / Q2_K 极限部署研究（暂不训练）
└── datasets/
    ├── gsm8k/  math/  math500/  svamp/  arc-challenge/
```

路径通过环境变量 `QWEN35_DATASETS`（默认 `/home/caie/datasets`）与 `.gitignore` 保护的 `configs/local.json` 引用，
**不写死在源码里**。模型注册表 `configs/models.json` 只保存公开身份（backend / revision / 量化声明）。

## 2. 模型资产

### 2.1 Qwen3.5-4B — 主要研究模型

| 项 | 值 |
|---|---|
| Hugging Face Repo | `Qwen/Qwen3.5-4B`（**指令模型**，不是 `-Base`，不含任何微调变体） |
| 精确 Revision | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| 精度 | BF16（safetensors，2 个分片） |
| 许可证 | apache-2.0 |
| 落盘位置 | `/home/caie/models/qwen3.5/4b/original/` |

### 2.2 现成 GGUF 基线

| 项 | 值 |
|---|---|
| Hugging Face Repo | `bartowski/Qwen_Qwen3.5-4B-GGUF` |
| 精确 Revision | `4168f45a16a1290d65a4ec0fa312ae917a4c15d6` |
| 格式 | Q8_0、Q6_K、Q4_K_M（**每个都是单文件，不是分片**，已核对远端文件清单） |
| 许可证 | apache-2.0 |
| 落盘位置 | `/home/caie/models/qwen3.5/4b/gguf/` |

> **重要口径**：bartowski 的 `Q4_K_M`/`Q6_K` 等文件本身采用**混合精度**分配（例如部分张量用更高比特）。
> 不得把 `Q4_K_M` 表述为"全部参数统一 4-bit"。真实比特分布需从 GGUF 元数据读取，见
> `efficient_llm/quantization/gguf.py`（`inspect_gguf()` 会报告 declared file_type 与逐张量类型）。

### 2.3 Qwen3.5-9B — 极限部署研究

| 项 | 值 |
|---|---|
| Hugging Face Repo | `bartowski/Qwen_Qwen3.5-9B-GGUF` |
| 精确 Revision | `182be2fd6c7bc44887d88a91cb03ff009cc9f549` |
| 格式 | Q4_K_M、Q3_K_M、Q2_K |
| 许可证 | apache-2.0 |
| 落盘位置 | `/home/caie/models/qwen3.5/9b/gguf/` |

9B **BF16 原始权重不下载**。9B 在本项目中仍是 `enabled: false`：CI/CLI 层拒绝运行，
仅保留资产以便未来研究。本轮不加载、不推理、不测速。

## 3. Benchmark 数据

| 数据 | Repo | 精确 Revision | 许可证 | 官方规模 |
|---|---|---|---|---|
| GSM8K | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | mit | Train 7473 / Test 1319 |
| MATH（7 学科） | `EleutherAI/hendrycks_math` | `21a5633873b6a120296cce3e2df9d5550074f4a3` | mit | Train 7500 / Test 5000 |
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | 见仓库 | 500（MATH Test 子集） |
| SVAMP | `ChilleD/SVAMP` | `5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef` | mit | 1000（train 700 + test 300） |
| ARC-Challenge | `allenai/ai2_arc`（`ARC-Challenge` 配置） | `210d026faf9955653af8916fad021475a3f00453` | cc-by-sa-4.0 | Train 1119 / Val 299 / Test 1172 |

### 3.1 逐文件校验

| 数据集 | 文件 | MB | SHA256 |
|---|---|---:|---|
| `arc-challenge` | `ARC-Challenge/test-00000-of-00001.parquet` | 0.20 | `62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9` |
| `arc-challenge` | `ARC-Challenge/train-00000-of-00001.parquet` | 0.19 | `e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb` |
| `arc-challenge` | `ARC-Challenge/validation-00000-of-00001.parquet` | 0.06 | `395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05` |
| `gsm8k` | `main/test-00000-of-00001.parquet` | 0.42 | `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59` |
| `gsm8k` | `main/train-00000-of-00001.parquet` | 2.31 | `ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d` |
| `math` | `algebra/test-00000-of-00001.parquet` | 0.35 | `0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5` |
| `math` | `algebra/train-00000-of-00001.parquet` | 0.51 | `73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f` |
| `math` | `counting_and_probability/test-00000-of-00001.parquet` | 0.18 | `c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966` |
| `math` | `counting_and_probability/train-00000-of-00001.parquet` | 0.33 | `d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31` |
| `math` | `geometry/test-00000-of-00001.parquet` | 0.26 | `98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a` |
| `math` | `geometry/train-00000-of-00001.parquet` | 0.55 | `9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f` |
| `math` | `intermediate_algebra/test-00000-of-00001.parquet` | 0.39 | `e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb` |
| `math` | `intermediate_algebra/train-00000-of-00001.parquet` | 0.58 | `0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6` |
| `math` | `number_theory/test-00000-of-00001.parquet` | 0.18 | `ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9` |
| `math` | `number_theory/train-00000-of-00001.parquet` | 0.31 | `81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4` |
| `math` | `prealgebra/test-00000-of-00001.parquet` | 0.27 | `301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc` |
| `math` | `prealgebra/train-00000-of-00001.parquet` | 0.38 | `765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc` |
| `math` | `precalculus/test-00000-of-00001.parquet` | 0.24 | `da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c` |
| `math` | `precalculus/train-00000-of-00001.parquet` | 0.35 | `28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e` |
| `math500` | `test.jsonl` | 0.45 | `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` |
| `svamp` | `data/test-00000-of-00001.parquet` | 0.05 | `9e77ea83fd48aa4a7840fd5f15efaf1cb6eacffda414dd87d5a952012b5ac1fe` |
| `svamp` | `data/train-00000-of-00001.parquet` | 0.11 | `c910f362fb2e863642414e9957d7712c82261f266ebe8d5681f5519a4a28248a` |

## 4. 数据划分冻结

样本清单存放在 `data/manifests/benchmark_protocol_v1/<dataset>/<split>.json`，
由 `python3 -m efficient_llm.cli benchmark-freeze` 生成，种子 `3407`。

| 数据集 | train | dev | test |
|---|---:|---:|---:|
| GSM8K | 256 | 128 | 1319 |
| MATH | 256（按 type×level 分层） | 128 | 500（MATH-500） |
| SVAMP | — | 128 | 872（1000 − 128） |
| ARC-Challenge | — | 128（官方 validation） | 1172 |

校验命令：

```bash
python3 -m efficient_llm.cli benchmark-assets        # 冻结状态 + 三个档位题量
python3 -m efficient_llm.cli benchmark-manifest      # 每个 split 的真实状态
```

## 5. 已知数据事实（不修改协议，仅记录证据）

- **MATH-500 是 MATH Test 的子集**：500/500 行的 `problem` 文本在 MATH Test 中可找到对应。它不是独立 Benchmark。
- **GSM8K Train 与 Test 之间没有题目文本重复**（7473 条 Train 问题全部唯一，0 条与 Test 重复）。
  早期一次误报来自"跨文件比较行号"，已在 `check_disjoint` 中修正为**只在同一上游文件内比较行号**。
- **SVAMP 全量 1000 题中有 128 题曾用于 dev**：报告全量 1000 题成绩时必须注明这一点，
  不得把 1000 题称为完全 held-out。
- **GSM8K 官方 Test 已被历史 0.8B 实验反复使用**，不是全新盲测集。
- 跨数据集重复题目检查结果：0 条碰撞（在 ≥20 字符的规范化题目文本上）。

## 6. 资产校验（离线）

`configs/assets.lock.json` 固定了每个文件的**预期字节数与 SHA256**（在 pinned revision 上从 HF API 解析一次）。
`scripts/verify_assets.py` 只用本地文件做校验，不联网：

```bash
python3 scripts/verify_assets.py                  # 严格：缺失或哈希不符即失败（退出码 1）
python3 scripts/verify_assets.py --allow-missing  # 下载过程中的进度检查（缺失算 pending，哈希不符仍失败）
python3 scripts/verify_assets.py --json
```

已核实（本轮实测）：

| 文件 | 远端 lfs.sha256 | 本地 SHA256 | 结论 |
|---|---|---|---|
| `Qwen_Qwen3.5-4B-Q8_0.gguf` | `5c74c0ed…8db7` | `5c74c0ed…8db7` | **一致** |

### 6.1 关于 GGUF 量化标签的实测结论

用 `efficient_llm/quantization/gguf.py` 解析已下载的 `Qwen_Qwen3.5-4B-Q8_0.gguf`：

- `version=3`、`tensor_count=441`、`general.architecture=qwen35`、`general.size_label=4B`
- `qwen35.block_count=33`、`qwen35.embedding_length=2560`、`qwen35.context_length=262144`
- `general.base_model.0.name = "Qwen3.5 4B Base"`（bartowski 由 Base 转换而来，见下）
- **该文件没有 `general.file_type` 字段**：量化标签只存在于**文件名**里。
  因此 `file_type_id` / `file_type_label` 返回 `None`，`verified_by_container` 恒为 `false`。
  复核格式必须依赖文件名 + 逐张量类型，不能假设元数据里有量化标签。

> **转写注意**：本仓库要求的 `Qwen/Qwen3.5-4B` 是**指令模型**，但 bartowski 这份 GGUF 的元数据
> 记录其来源为 `Qwen3.5 4B Base`。二者差异必须在正式实验前核实并在结果中声明，
> 不能把 GGUF 基线的成绩直接当作指令模型的成绩。

### 6.2 解析器缺陷修复记录

首次解析真实文件时暴露了 `_skip_or_parse_array` 的字段顺序 bug：GGUF 数组的磁盘布局是
`[element_type:uint32][length:uint64]`，旧实现按 `length` 在前读取，于是把元素类型 `8`（string）
误当成 "8 个元素"，随后把一个 `uint32` 当成长度读出 `4294967304`。已修正并补充回归测试
（`tests/quantization/test_gguf_parser.py::RealFileFormatRegressionTests`），测试构造器也同步改为正确顺序。

## 7. 磁盘占用

**当前状态与自测命令见 [ASSET_PREP_STATUS.md](ASSET_PREP_STATUS.md)**（该文件记录已完成/下载中/待完成的分项，
以及 `scripts/verify_assets.py` 的用法）。本文件不记录易变的剩余空间，避免过期数字被当作当前事实。

校验：

```bash
python3 scripts/verify_assets.py                  # 严格模式，哈希/大小不符即失败
python3 scripts/verify_assets.py --allow-missing  # 下载进度视图
```
