# Thinking LoRA-SFT V1 · 预登记协议

固定原作者 Qwen3.5-0.8B CLC-sel（第 15、19 层原方向和掩码，α=6）。不读入任何 LSWE 学习后 alpha/权重。CLC 基座保持冻结且不重写；LoRA 目标是零索引层 16–23 的 MLP gate/up/down，排除第 19 层 down_proj；第 15 层不在目标范围。rank=8、alpha=16、dropout=0，A Kaiming，B=0；单样本、AdamW LR 1e-4（常数）、weight decay=0、seed=3407、完整 1 epoch。初始 logits 对比及真实短、中、长序列梯度/参数更新、短 dense assistant CE 对照是正式训练前的硬门槛。

GSM8K 官方训练集固定抽取 512 train / 32 validation / 128 generation dev；官方 test 和历史开发/留出不进入新训练，按官方行号和核对过的题面排除；新划分间排除归一化题面重复。只用人工官方解题过程，验算并去掉计算器标注；通过实际 Qwen chat template 生成 Thinking 的 assistant 监督文本，不冒充模型轨迹。完整样本至唯一 assistant EOS；`</think>` 后 `Final Answer:` 和独立 `#### <number>` 行。无截断、无 prompt loss、无其他加权目标。

工程审计用历史封存 LSWE **轨迹而非权重** 的 1208/3346-token 完整正例做资源对照，明确不用于正式 SFT，也不计入新验证/生成。用真实官方数据和少量长样本做逐因素对照；固定先审计、再短中长资源门槛、再训练。失败保留诊断停止，不自动降低数据规模或改算法。选择后冻结所有运行设置。

开发评测双臂同一数学 prompt、计分、batch=4、threads=12、Thinking on、greedy、4096 max new tokens。1800 秒批次紧急上限沿用旧生成器，非 EOS/非触顶的提前停止是执行失败并单列。报告全体题分母：严格正确完成、自主有效关闭、显式错答 EOS、触顶、显式最终答正确、生成长度分位数及有效吞吐。另做 8 道固定手写 Non-Thinking 跨任务 MCQ 哨兵，B1/128 max，letters-only；不据此调参，不使用独立正式测试集选择。配对百分位 bootstrap 4000 次。

单模型进程串行；训练两槽保留最新和上一步原子 checkpoint，包含 LoRA、AdamW、RNG、运行身份、训练步日志。完成后额外导出本地 LoRA adapter；不复制基座。生成一臂一模型，逐批不可变回执可续跑。输出 RSS、Swap、Windows headroom、WSL PSI，紧急时留停止回执。阶段失败由用户审阅诊断后决定是否使用原配置续跑。先做 SFT，无强化学习/采样。
