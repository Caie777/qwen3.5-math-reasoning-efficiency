# LoRA 分阶段训练：新模型版本，而非精确 resume

公开版说明：下文B1/A3/B2父adapter与历史smoke收据保留本地路径，不随仓库发布；涉及它们的命令是显式训练示例，不会自动执行，也不表示clean clone包含父权重。当前通用入口、环境准备与公开配置见[复现指南](REPRODUCIBILITY.md)。

## 行为

现有 [experiment.py](<experiment.py>) 的 `run` 支持：

- 不传 `--parent-experiment`：从原始 base 创建一次 LoRA adapter。
- 传父实验目录或直接 adapter 目录：读取父 PEFT config、实际 A/B 权重形状和内容 SHA256；恢复必要的 TaRA residual，然后只调用一次 `PeftModel.from_pretrained(..., is_trainable=True)`。不运行 fresh/guided 初始化，不叠第二层 adapter。
- 加载后逐 tensor 检查数值与父权重完全一致；允许 fp16/bf16 到 fp32 的无损扩展，禁止有损转换。训练起点仍是父版本，不是原始 base。
- 每次普通 `run` 分配新的 stage UUID，将其绑定进 config hash/run ID。即使父版本、数据和超参相同，也能产生独立分叉，绝不覆盖既有版本。
- 每阶段新建 Trainer、optimizer、scheduler，调用 `train()` 而不是 `train(resume_from_checkpoint=...)`；不复用父 optimizer/scheduler/RNG 状态。原有显式 failed-attempt retry 仍保留，但同样不是精确 resume。
- `plan` 只是计划与兼容性检查；它未分配执行时的 UUID，显示的计划 hash/ID 不等于后续 `run` 的最终版本 ID。

## 预算与默认值

训练 CLI 的新阶段默认 `epochs=1`，不再隐含旧的 25-step cap。历史完整配置中显式保存的 `steps` 仍按原预算执行，旧 schema-1 配置 hash 保持兼容。

- 仅显式 `--steps N`：按 optimizer steps 运行；不另加默认 epoch cap。
- 仅显式 `--epochs N`：按 epoch 运行，SFTConfig 使用 `max_steps=-1`。
- 同时存在两个非 null 的显式预算（包括 CLI 和配置交叉指定）：报错，绝不静默选择优先级。
- JSON epoch 预算可以写 `{"epochs": 1, "steps": null}`；steps 预算可以写 `{"steps": 64, "epochs": null}`。
- 保留 micro batch=1、gradient accumulation=4，默认 learning rate=2e-4、训练 seed=3407、max_seq_len=384。学习率、batch、累积、训练数据规模、随机种子、预算等可通过现有 CLI/config 调整。

默认优先读取历史冻结配置（本地未发布：`outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json`），clean clone缺失时回退到[公开同一数据绑定](configs/research/frozen_train512_dev256_seed3407.json)：train512/dev256、sampling_seed3407、dev_pool1024。训练前重放原抽样器并核验固定 IDs 和内容哈希；训练入口另核验实际 train_rows 的内容身份。

默认批设置下，真实 smoke 的 DataLoader 为 512 batches，梯度累积4，对应每 epoch **128 optimizer steps**。训练运行时会重新检查实际 DataLoader，并记录 Trainer 最终 `state.max_steps/global_step/epoch`；不使用“约128”替代完成校验。

有意使用自定义数据：未显式提供绑定的自定义 CLI/config 请求可重新抽样。**显式冻结配置的 sampling_identity 不会因 CLI 改 count/seed 而被丢弃**；如要换数据，请提供独立的数据配置，而不是让冻结身份悄悄改变。

这512条包含以前的256条 train。继续训练是新阶段，数据重叠是已知事实，不能解释成从头训练或精确恢复旧训练。

## 结构兼容性

默认继承父版本的 rank、alpha、dropout、base model、placement/target modules、必要的 guided 方法元数据；不继承父版本的学习率/数据量/训练预算作为新默认。

必须兼容：

- rank、实际 target 全名集合、A/B 的输入输出形状、原始 base 身份。
- alpha/scaling 保持父值，避免权重虽不变却静默改变已学函数；rank/target/base/scaling 冲突会明确报错，不回退到随机初始化。
- dropout 可以安全修改；target 全名相同的等价 placement 标识也允许。
- 支持当前普通 Linear LoRA、RSLoRA 及现有 residual 布局，不执行 TaRA calibration。若父没有强 base 内容身份，仅能检查来源和已有 revision，加载报告会明确标记较弱验证。

当前训练框架只支持单 adapter、uniform-rank Linear LoRA。DoRA、modules_to_save、bias 训练、异构 rank/alpha pattern、非 Linear factor 等超出此框架的结构会明确拒绝，而不是丢权重继续。父版本没有 optimizer 文件也不妨碍新阶段训练。

## 新阶段产物

输出仍位于 `outputs/peft_experiments/` 下新的独立实验目录。每阶段保存：

- `config.json`：完整预算、训练超参、父内容身份、stage UUID、base/数据身份、结构。
- `sampling.json`、`training_tokens.json`：实际数据 IDs、内容与抽样设置、训练输入长度。
- `stage.json`、`provenance.json`：父路径/身份、新 checkpoint 路径、optimizer/scheduler fresh 标记、是否 exact_resume、父未变检查。
- `init/initialization.json`：加载前后 tensor 相等、missing/unexpected keys、dtype 无损转换、residual load order。
- `training_budget.json`、`train_metrics.json`：实际 DataLoader、每 epoch 更新数、请求预算、Trainer 最终步数/epoch、训练曲线。
- `adapter/`：新的 PEFT adapter、tokenizer、trainer state；这些新 optimizer 状态没有从父恢复。

`--no-dev-evaluation` 只跳过 TRAIN-dev 生成，不改变冻结的256 dev IDs，也不触碰 GSM8K test。此时保存 `dev_skipped.json`。不加此选项则保留原来的 dev 生成行为；full-test 仍需独立显式 `verify`，不会自动启动。

## B1 / A3 / B2：继续训练1 epoch

以下命令在项目根目录运行，**本次没有执行正式 epoch 命令**。示例只训练并保存新版本，跳过生成评测；可按计划修改学习率等非结构参数。

```bash
DATA=configs/research/frozen_train512_dev256_seed3407.json

# B1: historical r4, 原96 steps
.venv-tara/bin/python experiment.py run \
  --parent-experiment outputs/peft_experiments/vanilla-historical-r4-g0-s3407-47bf130df345 \
  --config "$DATA" --epochs 1 --learning-rate 2e-4 --no-dev-evaluation

# A3: historical r8, 原128 steps
.venv-tara/bin/python experiment.py run \
  --parent-experiment outputs/peft_experiments/vanilla-historical-r8-g0-s3407-8deaf2e89921 \
  --config "$DATA" --epochs 1 --learning-rate 2e-4 --no-dev-evaluation

# B2: historical r16, 原96 steps
.venv-tara/bin/python experiment.py run \
  --parent-experiment outputs/peft_experiments/vanilla-historical-r16-g0-s3407-0a0e2b4ca13a \
  --config "$DATA" --epochs 1 --learning-rate 2e-4 --no-dev-evaluation
```

从原始 base 新训练一阶段：

```bash
.venv-tara/bin/python experiment.py run \
  --config "$DATA" --epochs 1 --method vanilla --placement historical \
  --rank 8 --alpha 8 --learning-rate 2e-4 --no-dev-evaluation
```

## 本次验证（不代表正式模型性能）

- 单元测试与 tiny smoke 汇总（本地未发布：`outputs/peft_experiments/_continuation_support_v1/test_summary.json`）、日志（本地未发布：`outputs/peft_experiments/_continuation_support_v1/unit_and_tiny_smoke.log`）：配置/预算/父加载/CLI/历史兼容/冻结数据测试；真实 tiny-Llama 上8条合成数据训练1 epoch，实际2个 optimizer steps，保存后逐 tensor reload 一致。
- 真实 checkpoint smoke 汇总（本地未发布：`outputs/peft_experiments/_continuation_support_v1/real_smoke_summary.json`）：B1、A3、B2 各**只训练1 step**，max_seq_len32，仍保持冻结512+256数据。每组加载时192/192 tensor与父相等，训练后192/192 tensor有更新，新adapter重新加载逐tensor相等；未进行任何生成或calibration。
- 最终历史核验（本地未发布：`outputs/peft_experiments/_continuation_support_v1/final_verification.json`）：对修改前冻结的历史文件逐 SHA256/字节数比较，同时检查历史 config hash；未更改既有实验/checkpoint。
- 父版本识别清单（本地未发布：`outputs/peft_experiments/_continuation_support_v1/parent_inventory.json`）；准确命令 JSON（本地未发布：`outputs/peft_experiments/_continuation_support_v1/continuation_commands.json`）。

历史一次性 smoke 脚本 `scripts/smoke_lora_continuation.py` 依赖本地三个父checkpoint，保留本地但不随公开版本提交；它不是clean clone的测试入口。公开的无训练检查使用[保守单测入口](scripts/run_unit_tests.py)，真实tiny训练单测仍须显式opt-in，不覆盖旧证据或历史版本。
