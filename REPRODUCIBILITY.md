# 复现与公开边界

本仓库提供长期维护的PEFT代码、公开配置、轻量测试、聚合结果和研究记录；**不是所有本地实验目录的镜像**。以下命令是读者自行选择执行的复现示例；本次发布没有运行训练、校准、生成或下载模型。

## 1. 什么可以复现，什么未随仓库发布

- 可重新执行：固定数据选择规则、Vanilla/模块LoRA/原生DoRA训练、明确命名的TaRA-derived初始化、checkpoint-bound DEV/FULL完整性检查、逐题配对统计。
- 可检查：研究文档、聚合A/E/G结果、目标模块与参数量、原始证据的内容身份、统计方法。
- 不包含：原始base/adapter/merged权重、校准因子/残差、历史raw预测、历史完整summary/state/数据库、HF缓存与环境。这些仍为本地档案，文档用不可点击的项目相对路径和ID/hash引用。
- 因为没有发布历史权重/raw，clean clone不能独立重新评分既有525/516/512或重算其逐题配对。它可以检查公开四格并按相同协议生成**新运行**；跨依赖/CPU/RNG历史不保证新checkpoint字节或分数完全相同。不可把新结果冒充原历史结果。

历史事实入口：[研究台账](research/experiment_log.md)、[聚合结果JSON](results/peft_research_summary.json)。后续 Thinking SFT/GRPO 不是上述 PEFT 流程，见[文本后训练复现边界](docs/text_post_training_reproduction.md)。

## 2. 环境与数据准备（明确联网、手工选择）

使用Git clone而非仅解压源码：provenance会读取Git revision/status。推荐Linux/WSL2、Python3.12，训练与vLLM保持独立环境。CPU FP32训练历史约7.6GiB RAM，需要额外磁盘保存cache/新输出；不承诺在同时运行其他任务时适配同一内存上限。

```bash
python3.12 -m venv .venv-tara
.venv-tara/bin/python -m pip install -r requirements.txt
export HF_HOME="$PWD/.cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# 显式联网获取公开模型/数据。不是运行训练或评测。
.venv-tara/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from datasets import load_dataset
from common import BASE_MODEL_NAME, BASE_MODEL_REVISION
snapshot_download(BASE_MODEL_NAME, revision=BASE_MODEL_REVISION)
load_dataset('openai/gsm8k', 'main', split='train')
load_dataset('openai/gsm8k', 'main', split='test')
PY
```

Qwen模型revision固定为`2fc06364715b967f1860aea9cf38778875588b17`，只对该原始Hub模型生效，不改本地merged路径的加载方式。数据集版本、IDs、fingerprint和内容hash不一致时拒绝绑定，而不是静默重新抽样。下载和再分发仍须遵循模型/数据集的各自许可，仓库MIT许可不覆盖它们。

`experiment.py`入口设置项目内HF缓存及Hub offline模式，因此需先准备缓存。训练环境主要版本见[requirements](requirements.txt)，其中NumPy固定为历史抽样使用的2.5.4。没有安装、升级或将vLLM加入该训练环境的自动操作。

## 3. 公开配置和历史默认值

参见[配置索引](configs/research/README.md)。两个最小clean-clone适配保留既有本地行为：

1. 有本地历史冻结训练配置时优先沿用；缺失时读取公开的[TRAIN512/DEV256绑定](configs/research/frozen_train512_dev256_seed3407.json)。它仅含IDs/指纹/抽样元数据，不含问题、答案文本或预测。
2. historical targets优先沿用旧adapter配置；缺失时使用公开的[目标后缀定义](configs/research/historical_targets.json)，再对真实named_modules解析和核查；不是盲目使用all-linear。

所有新输出都在ignored `outputs/`。给新的复现实验分配独立output root，不覆盖历史目录。相同rank/LR不保证不同方法的功能更新尺度一致。

## 4. 训练、初始化与DEV：均为opt-in

```bash
# 这些run命令会训练，仅在你明确计划重新实验时执行。
export PEFT_TRACKING_DISABLED=1
.venv-tara/bin/python experiment.py run \
  --config configs/research/lora_r16_lr1e4_2ep_snapshots.json \
  --output-root outputs/reproduction/lora_A
.venv-tara/bin/python experiment.py run \
  --config configs/research/lora_E_r16_1ep.json \
  --output-root outputs/reproduction/lora_E
.venv-tara/bin/python experiment.py run \
  --config configs/research/lora_G_r16_1ep.json \
  --output-root outputs/reproduction/lora_G
.venv-tara/bin/python experiment.py run \
  --config configs/research/dora_historical_r16_1ep.json \
  --output-root outputs/reproduction/dora_H
```

**A对应两epoch连续计划的Epoch1 snapshot**。用于A比较的目录是新run内`epochs/epoch-1`，不是run根目录的Epoch2最终权重。E/G/H各为fresh1epoch128更新。配置默认跳过生成式dev，不自动启动full。目录名/UUID以实际保存结果为准。

TaRA-derived另需明确的校准动作，不因普通run隐式启动：

```bash
# 会进行TRAIN校准/backprop，耗时/内存需计入；本仓库未包含历史cap32张量。
.venv-tara/bin/python experiment.py prepare-guided \
  --config configs/research/tara_derived_balanced_r16_1ep.json \
  --rank-capacity 32 --artifact-out outputs/reproduction/guided_cap32
.venv-tara/bin/python experiment.py run \
  --config configs/research/tara_derived_balanced_r16_1ep.json \
  --guided-artifact outputs/reproduction/guided_cap32 \
  --output-root outputs/reproduction/tara_C
```

当前统一CLI的guided路径使用Algorithm1思想加per-rank L2 balancing，是**TaRA-derived**，不等同原论文原始gauge。低LR的T1在同一配置上显式覆盖`--learning-rate 2e-5`；T2再覆盖`--lora-dropout 0`。它们的历史成绩仅DEV100/105，未有full结果。原论文缩小规模的历史formal入口另见第8节。

独立DEV生成（需要实际checkpoint；会运行模型）：

```bash
.venv-tara/bin/python experiment.py dev --experiment-dir outputs/REPLACE_WITH_REAL_RUN
```

DEV从该checkpoint绑定的TRAIN划分读取，不是官方TEST；新attempt目录不得覆盖旧partial。继续训练语义与连续epoch不同，详见[continuation说明](LORA_CONTINUATION.md)。

## 5. 完整TEST与manifest身份

[公开full协议metadata](configs/research/gsm8k_full_protocol.json)保留同1319题IDs、哈希、GT数值标量、prompt token统计、模型/tokenizer身份和协议规则；**无问题原文、解题过程、模型预测或本机路径，不是HF数据集缓存**。原数据仍需自行下载。

该文件是经过最小化整理的新公开manifest：

- protocol SHA保持`b0a4141347c96e418620a35a0e5592fb009367c48e89f826e39a344bf7c28952`；rows content SHA亦保持原值。
- 由于移除了本机cache路径、旧formal adapter/reference收据，**文件字节SHA不同于原档案manifest**；公开文件hash记录在聚合结果JSON。
- 新verify会将公开manifest文件SHA绑定到**新**输出header；不允许拿它替换旧state绑定、伪造旧结果为已重验或修改历史文件。

```bash
# 会生成1319题，成本高且使用的TEST已被反复探索，必须明确选择执行。
.venv-tara/bin/python experiment.py verify \
  --experiment-dir outputs/REPLACE_WITH_REAL_CHECKPOINT \
  --manifest configs/research/gsm8k_full_protocol.json --resume
```

原生输出在各run的`full_verification/`，完整有序IDs、模型/协议绑定、提取与summary一致性共同决定验证状态。只有合法完整前缀可恢复；corrupt不通过覆盖修好。用partial正确率替代full或修改max_new_tokens均不符合这个协议。

**统计边界**：当前官方TEST已被反复用于探索，不是untouched holdout。未来确认性比较需先确定新/未使用数据并核查训练/调参历史，事前固定候选/seed/预算/margin；不能把历史TEST重命名为全新确认集。

## 6. 只读分析与增量研究记录

`compare_experiments.py`是描述性跨运行摘要，明确不计算配对统计。`compare_fulltest.py`是从实际使用的A/E/G报告器提升的只读完整结果审计与paired分析器：不加载模型/数据集、不训练、不修复源raw；会读并hash指定adapter/config以核身份。

```bash
mkdir -p outputs/research_fulltest
cp configs/research/fulltest_comparison_plan.example.json outputs/research_fulltest/plan.json
# 先编辑plan中的A/E/G路径：A必须指正确epoch snapshot；不要保留占位目录。
.venv-tara/bin/python compare_fulltest.py --root outputs/research_fulltest --no-write
# 确认计划后可去掉--no-write，只写该新suite的结果JSON/Markdown。
```

分析器固定本研究1319题、A/E/G标签；expected参数/模块/target说明由plan声明。可选`baseline_expected_correct`只用于审计明确已知的历史基线，不默认要求新复现必须得525。配对bootstrap seed3407、50,000次；双对/双错差为0。CI含0不证明等效/非劣；没有预注册margin，亦不修正历史选型偏差。

后续每轮只需按[台账模板](research/experiment_log.md)追加RUN-ID，并给[假设笔记](research/research_notes.md)追加支持/反证；无需重写整个项目。

## 7. 安全轻量测试（本次实际采用的范围）

```bash
.venv-tara/bin/python -B scripts/run_unit_tests.py
```

该入口只运行明确review过的35个测试模块：synthetic tensors/forward-backward、Mock Trainers、JSON/身份/断点/配对校验。强制offline、禁用真实MLflow集成和tracking hooks，限制Torch线程；不下载/加载Qwen，不执行optimizer更新、正式校准或生成。

两个真实tiny SFT测试已加`PEFT_RUN_TRAINING_SMOKE=1`门禁；保守入口始终排除它们及tiny calibration smoke。它们仅作为人工opt-in复现测试源公开，本次没有执行。一次性夜间shell及对应shell-only测试未纳入版本。

## 8. 历史入口、可选依赖与未解决边界

- `tara_formal.py`/`tara_formal_eval.py`保留历史缩小规模协议，可依赖本地fixed256、step0收据和原formal目录；不是clean clone默认一键入口。`tara_formal_runtime.py`同时是现统一训练guard的核心依赖，不能因legacy命名删除。
- `gsm8k_full_benchmark.py preflight/base/lora`保留最初formal Vanilla参考协议，有旧adapter依赖；现研究应使用上面的`experiment.py verify --manifest ...`，不把旧CLI默认值误当新checkpoint。
- MLflow第三方包可选；源码桥接仍属CLI依赖。可显式`PEFT_TRACKING_DISABLED=1`；若启用，按[MLflow说明](MLFLOW_TRACKING.md)建独立环境，数据库/metadata/raw artifacts不上传。
- tracking cleanup具显式ID/理由/dry-run/execute保护，但用户仍须谨慎；本次没有运行任何prune/relocate、没有删除本地数据。
- vLLM采用独立环境和不同负载，当前PEFT研究不保证vLLM runtime adapter/DoRA支持，也未重新验证其服务。
- 无历史权重/raw、无多seed确认、CPU负载差异和模型/数据许可仍是公开复现的实际边界。公开聚合数字是历史投影，原始档案保存在本地，不暗示可由文档独立重算全部实测指标。
