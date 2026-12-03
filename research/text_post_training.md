# CPU 文本后训练：Thinking LoRA-SFT V1 与在线 GRPO V1

两个历史运行均基于冻结的 Qwen3.5-0.8B CLC-sel。它们不是对原始 Qwen 或全新测试集的比较；本次发布仅整理证据，不重跑。

| 冻结 Thinking dev，128 题，greedy / 4096 token | CLC-sel | LoRA-SFT | GRPO |
|---|---:|---:|---:|
| 严格正确完成（显式正确 Final + 正常 EOS） | 41/128 | 47/128 | 58/128 |
| 自主有效闭合 | 63/128 | 128/128 | 120/128 |
| 显式错答且 EOS | 6/128 | 81/128 | 61/128 |

SFT 与 CLC-sel 的严格正确率差为 +4.69 pp（按题配对 bootstrap 95% CI [−5.47, +15.62]）；闭合变好，但错误提交也增加。GRPO 相对 SFT 为 +8.59 pp [ +2.34, +14.84 ]，错答 EOS 下降，闭合率回落。分母包含执行失败（GRPO 1 次）。8 题 Non-Thinking 哨兵三臂均 6/8，不能据此推广。单次训练链、内部 dev 比较，不证明外部泛化。

- **RUN-THINKING-SFT-V1**：512 步、1 epoch、847,872 个 LoRA 参数；历史验证 assistant CE 1.395964 → 0.736621。[协议](../results/text_post_training/thinking_lora_sft_v1/PROTOCOL.md) · [训练汇总](../results/text_post_training/thinking_lora_sft_v1/TRAINING_SUMMARY.md) · [评测](../results/text_post_training/thinking_lora_sft_v1/EVALUATION.md)。
- **RUN-THINKING-GRPO-V1-FORMAL**：由 SFT adapter 初始化，512 组 / 2,048 条轨迹、246 次更新。每个混合奖励组仅一步；优化前的有效裁剪率为 0%，不将结果归功于裁剪。训练奖励不是泛化正确率。[协议](../results/text_post_training/thinking_grpo_v1_formal/PROTOCOL.md) · [训练汇总](../results/text_post_training/thinking_grpo_v1_formal/TRAINING_SUMMARY.md) · [评测](../results/text_post_training/thinking_grpo_v1_formal/EVALUATION.md)。
- **后续机制探索**：LSWE v2 正式 DPO 因资源门禁没有启动（0 步）；激活分析只用历史已暴露样本，不作为确认性证据。源码和测试保留，未发布原始轨迹或权重。

[复现边界与代码入口](../docs/text_post_training_reproduction.md)
