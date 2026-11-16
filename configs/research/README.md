# 公开研究配置

本目录是从已保存配置/manifest整理的**小型复现输入**，不是模型、数据集缓存、预测或后台调度器。细节与opt-in命令见[复现指南](../../REPRODUCIBILITY.md)。

|文件|用途与限定|
|---|---|
|[frozen_train512_dev256_seed3407.json](frozen_train512_dev256_seed3407.json)|TRAIN7473固定permutation，训练前512、独立末1024 dev pool中前256、校准TRAIN前32；IDs/指纹/内容hash，不含问题/答案文本|
|[historical_targets.json](historical_targets.json)|原historical目标后缀；由真实named_modules解析；Qwen当前预期96 =24 attention+72FFN，非all-linear或DeltaNet-core|
|[lora_r16_lr1e4_2ep_snapshots.json](lora_r16_lr1e4_2ep_snapshots.json)|A来源的连续2epoch计划、每epoch快照；当前A比较取Epoch1，不是最终Epoch2|
|[lora_E_r16_1ep.json](lora_E_r16_1ep.json)|完整列名42 targets，24 attention+18FFN；2,408,448参数，非pure Attention-only|
|[lora_G_r16_1ep.json](lora_G_r16_1ep.json)|完整列名72个FFN gate/up/down，5,308,416参数|
|[dora_historical_r16_1ep.json](dora_historical_r16_1ep.json)|原生PEFT DoRA，同A96 targets，6,623,232参数；额外magnitude使其不与LoRA严格等参|
|[tara_derived_balanced_r16_1ep.json](tara_derived_balanced_r16_1ep.json)|Algorithm1思想+per-rank L2 balance派生路径，LR1e-4/dropout.05；需另行显式生成并传入guided artifact，不冒称原论文参数化|
|[gsm8k_full_protocol.json](gsm8k_full_protocol.json)|完整1319自然顺序的协议/行指纹metadata，包含GT数值标量和prompt统计，无问题/解题原文/模型预测；非HF缓存|
|[fulltest_comparison_plan.example.json](fulltest_comparison_plan.example.json)|只读A/E/G分析器的计划模板；占位模型路径必须先手工替换，不是已存在的checkpoint|

训练共同设置：CPU FP32、4 threads、r16/alpha16、seed3407、TRAIN512/DEV256、max_seq_len384、microbatch1×accum4；1epoch128更新。默认`dev_evaluation=false`，因此run不隐式启动生成式dev/full。低LR T1/T2分别用同派生配置手工覆盖LR2e-5，T2另设dropout0；不得把DEV100/105写成full成绩。

## 身份与公开manifest

公开full manifest去掉了本机cache路径、旧formal adapter和reference收据，protocol SHA与原rows content SHA保持相同；文件SHA不同，见[聚合记录](../../results/peft_research_summary.json)。**不能替换历史state绑定的原manifest文件**。它是新运行的确定性输入，不是对旧实验重新验证的声明。

现有本地历史冻结配置/adapter后缀定义存在时，统一CLI仍优先使用它们；clean clone缺失时才回退到本目录。实际使用的配置/数据/目标/源码身份会写入每个新run，不用公开模板的名字替代实际运行receipt。

主模型revision在[共享加载器](../../common.py)固定；新运行仍需用户下载原模型和GSM8K，可能受依赖/硬件/RNG影响，不保证重现相同checkpoint字节或准确率。历史原始checkpoint、校准因子/残差、raw预测和完整summary/state未随库公开。
