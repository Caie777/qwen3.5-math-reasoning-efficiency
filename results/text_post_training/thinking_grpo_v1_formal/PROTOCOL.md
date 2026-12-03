# Thinking GRPO V1 正式实验 — 固定 512 题在线单轮

从原始 Thinking SFT adapter 初始化（独立于试点临时更新），共享作者 CLC-sel α=6 冻结基座；rank、targets 和 847,872 个 LoRA 参数沿用 SFT。固定 reference=相同初始 SFT adapter；只在无待反传图时切换，不复制完整基座。训练沿用试点 no_grad 前缀、DeltaNet128、LM Head 8、后缀 checkpointing 与无损 BF16 backing/FP32 计算；解码阶段为同一个模型暂时恢复精确 FP32 frozen 矩阵，逐组释放，验证基座哈希，保留原 watchdog。

选题按 seed 73108 固定顺序，512 个官方 GSM8K train 独立新题。复用原审计排除集合（SFT train/val、已知 dev/cross/历史模型选择和冻结留出、官方 test 题面），另排除 32 道试点题的 ID 和归一化题面。按清单顺序不经正确率筛选，仅一轮。

严格在线：每题先用当前已提交的 policy 采样 4 条（逐条原子持久化，2048 cap，temperature=.8，top_p=1、top_k=0），再从真实 sampled old logp 做当前/ref 的同温度重算。只有混合二元奖励组一步 AdamW (LR 1e-5、wd=0、beta=.01、epsilon=.2)，零方差组完全跳过。R=1 只给严格正确且正常完成，无额外奖励。训练仅用有效 completion token（自然 EOS 属于 completion，cap 不补 EOS）；每条按有效 token 均值，四条等权。下一题必须用新提交的策略。ratio、clip fraction 及**改变目标分支**的有效 clip fraction 都在同组唯一优化步之前测量；此时 ratio 按设计接近 1，不将稳定性归功于裁剪。学习不做同组多轮，不根据开发集决定追加步骤。

提交顺序：每条 rollout 绑定 run ID/游标/行为策略版本及 adapter hash；每组更新后先原子提交 adapter、optimizer、PyTorch/Python RNG、游标和组回执到两槽日志，再导出组回执；每 32 组原子保留完整 checkpoint（含第 0 组初始版本）。进程退出发生在提交和导出之间时，从提交记录补导出，不重复更新；未提交则回滚到已提交策略并复用该版本已完成的 rollout。保留所有完整组轨迹、组日志和 32 组统计。训练奖励只描述过程。

完成后只生成 GRPO 臂：原封存 128 道 Thinking dev，Greedy、4096 tokens、原 prompt/判题/batch4/12 threads；另原封存 8 道 Non-Thinking cross，原 128-token/单道 greedy。CLC/SFT 完整回执做配对对照，验证逐题身份，不生成基线。报告 GRPO 与两基线的配对百分位 bootstrap、长度/吞吐、严格正确完成与终止指标，以及原两基线 21/20/26/61 四类题的保留/恢复/改善率。无正式测试集；不改 SFT、CLC 或试点资产。
