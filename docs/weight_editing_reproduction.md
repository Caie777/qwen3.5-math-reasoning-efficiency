# Weight Editing V1/V2：公开离线复现

本页说明如何在 Linux/WSL 的新 clone 上启动**新实验**。公开工具不含模型、第三方补丁、题目与答案、历史排除语料或历史运行记录。正式运行不下载数据、不下载权重、不训练。为了复核已经完成的历史运行，请使用原始工具版本和已封存的资产；新工具不会重写旧 run identity。

## 本地准备

从仓库根目录执行。使用 Python 3.12、Linux/WSL；运行依赖 `fcntl` 及本地 CPU PyTorch。历史测量环境的主要版本是 `torch 2.10.0+cpu`、`transformers 5.3.0`、`tokenizers 0.22.2`、`numpy 2.5.4`、`psutil 7.2.2`、`safetensors 0.8.0`。数据物化另需 `pyarrow`（本工具验证过 26.0.0）；补丁下载、帮助和报告不需要 ML 依赖。请用独立环境，安装适合本机的 CPU wheel，例如：

```bash
python3.12 -m venv .venv-weight-edit
source .venv-weight-edit/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip install 'transformers==5.3.0' 'tokenizers==0.22.2' 'numpy==2.5.4' \
  'psutil==7.2.2' 'safetensors==0.8.0' 'pyarrow==26.0.0'
```

工具使用本地固定资产：

- [官方 Qwen/Qwen3.5-0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，revision `2fc06364715b967f1860aea9cf38778875588b17`。若 snapshot 不在默认本地 Hugging Face cache，设置 `THINKING_SNAPSHOT` 为其**目录**的绝对路径。不能用其他 revision、量化版、作者修改过的 checkpoint 或附带其他模型配置的目录替代。Preflight 会检查模型及 tokenizer 文件哈希。
- [官方 GSM8K Train parquet](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet)，revision `740312add88f781978c0658806c59bc2815b9866`，SHA-256 `ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d`。指向已有文件；本工具不下载数据集。
- 补丁在 `WEIGHT_EDIT_ASSETS`（也可通过 `--edit-assets` 指定）。V1 需要 [Astra p50c 的 `manifest.json` 与 `edit.npz`](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/edit)，分别放 `astra/manifest.json`、`astra/edit.npz`；V1/V2 均需 [CLC-sel 的 `clc_sel.json`](https://github.com/zichuanxu/closing-the-loop/blob/f0c8d2b9d542bb02a170f2794d2bb2a93c79e7d1/edits/clc_sel.json)，放 `clc/clc_sel.json`。可手动放入已有副本，或使用下面的显式下载命令。它只下载固定的小补丁（V1 总计 435,825 字节；V2 46,880 字节），校验 SHA-256，不覆盖现有文件，不执行外部代码。

```bash
export THINKING_SNAPSHOT=/absolute/path/to/official-qwen-snapshot
export WEIGHT_EDIT_ASSETS="$PWD/outputs/weight_editing_assets"
# 可跳过下载：在 WEIGHT_EDIT_ASSETS 放入上面列出的原始文件。
python -m scripts.weight_edit_assets fetch-patches --version 1
```

## 从公开 ID 清单物化与 preflight

[固定 ID 清单](<../scripts/weight_edit_assets.py>) 只发布有顺序的官方 Train 行号，不发布题目或答案。由本地固定 parquet 查回相同行和真值；物化后的最小 JSON 会核验整体 SHA-256，不是假冒含完整选择审计的历史冻结文件。若手头已有原封存 `frozen_audited.json`（V1）/`frozen.json`（V2），也可把原始文件放到新的实验目录并跳过物化。

```bash
TRAIN=/absolute/path/to/train-00000-of-00001.parquet
RUN1="$PWD/outputs/weight-edit-fresh-v1"
RUN2="$PWD/outputs/weight-edit-fresh-v2"
python -m scripts.weight_edit_assets materialize --version 1 --train-parquet "$TRAIN" --root "$RUN1"
python -m scripts.weight_edit_assets materialize --version 2 --train-parquet "$TRAIN" --root "$RUN2"
python -m scripts.run_weight_edit_v1 --portable --root "$RUN1" --preflight
python -m scripts.run_weight_edit_v2 --portable --root "$RUN2" --preflight
```

`--preflight` 仅核验冻结集、模型文件、代码、依赖版本和补丁；不构建模型、不生成、不写运行记录。可进一步分别执行张量级验证（只读取指定本地张量，不构建模型、不做推理）：

```bash
python -m scripts.weight_edit_astra --model-path "$THINKING_SNAPSHOT" --edit-dir "$WEIGHT_EDIT_ASSETS/astra"
python -m scripts.weight_edit_clc --base-snapshot "$THINKING_SNAPSHOT" --spec "$WEIGHT_EDIT_ASSETS/clc/clc_sel.json"
```

## 运行、恢复与报告

成功 preflight 后，显式运行以下命令；它们会开始较长的 CPU 推理。V2 可先用 `--smoke` 做独立短冒烟，也会推理。V1 的首题冒烟是正式 V1 的一部分。两者均要求单一写入者和足够内存。

```bash
python -m scripts.run_weight_edit_v1 --portable --root "$RUN1"
python -m scripts.run_weight_edit_v2 --portable --root "$RUN2"
# 恢复本版工具启动的未完成新实验时，保持其余参数和资产不变，加 --resume。
python -m scripts.report_weight_edit_v1 --root "$RUN1" --stdout markdown
python -m scripts.report_weight_edit_v2 --root "$RUN2" --stdout markdown
```

如需后台执行 V2，可用 `WEIGHT_EDIT_ROOT="$RUN2" WEIGHT_EDIT_PYTHON="$VIRTUAL_ENV/bin/python" WEIGHT_EDIT_PORTABLE=1 bash scripts/weight_edit_v2_session.sh start`（需要 tmux），同样参数可用 `status` 或 `resume`。默认 bundled Thinking parser、legacy 数字提取与 CPU 运行工具不依赖旁边的旧项目。只有在明确核验并信任自备 Python 源文件时，才使用 `THINKING_PARSER`、`THINKING_EXTRACTOR`、`THINKING_COMMON` 覆盖它们；这些文件会实际执行，并纳入新运行的身份。

历史 `freeze_weight_edit_v1`、`freeze_weight_edit_audited`、`freeze_weight_edit_v2` 用于完整复核当时的抽样和排除链，**不是新 clone 的必要步骤**。它们需要旧项目的官方 cache 和完整历史 Thinking 审计资产（`--old-project`，按 Thinking 工具文档准备）、已封存的前序计划与报告，以及 `--source-cache` 下按 `astra/` 和 `clc/` 分类的指定公开来源文件。来源 revision 和 SHA-256 见 [完整审计器](<../scripts/freeze_weight_edit_audited.py>)；新 clone 不含这些历史材料。新版 Thinking 工具源码的哈希也可能与旧冻结证明不同；如需逐字节重算，使用原始脚本与原始资产布局。不要用物化的最小 JSON 代替历史审计资产。

## 评测边界

- V1：同一组 32 道 GSM8K Train 留出题，Base/Astra/CLC-sel 都以 Thinking On、1024 新 token 上限运行；其中预选 16 道另以 4096 上限运行。两个预算不汇总。
- V2：Base/CLC-sel；32 道 On（4096 上限）、16 道独立 Off（256 上限），与 V1 留出题不相交。On 的 1024/2048/3072 截点只表示同一 4096 轨迹上已发生的事件，不是这些 token 上限的独立运行。
- 两版均采用 CPU FP32 SDPA、四线程、贪婪单束、历史 `#### <number>` 提示，记录自然 EOS 和有效 Final 的唯一显式正确数值；不强制闭合、不注入 Final 或 EOS。Astra 使用作者发布的 BF16 稀疏后像；CLC-sel 以发布公式和参数重建 BF16 并校验。只在当前进程内改权重，不改磁盘上的 Base。
- 这是权重编辑与本地协议的复现，不是原作者的 vLLM/sampling/32768-token 成绩复现；历史排除链也不能证明题目与作者所有使用的数据独立。使用新工具和本机依赖得到新 run identity。归档结果可以用 `--stdout` 从所提供的完整记录只读验证和汇总，不需要模型或补丁，也不修改历史输出。
