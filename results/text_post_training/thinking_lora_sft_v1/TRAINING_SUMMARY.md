# Thinking LoRA-SFT V1：完整训练摘要

- Run ID: `fc26c2046eeb3bbc5439d994ce64e20187a3e21f4ba2c580721b23c90701da31`；512 步，1 epoch；847,872 个 LoRA 可训练参数。
- Token：assistant 50,068 / 总计 92,582；AdamW 学习率 [0.0001]。
- 训练 CE：按样本平均 0.781141；按监督 token 加权统计 0.785490；前/后 32 步 1.115797 / 0.714394。
- 独立验证 assistant-token CE：1.395964 → 0.736621。
- 梯度范数最小/中位/最大：1.21806 / 2.77770 / 6.87688。
- 训练步计算合计 2580.6s；最近训练进程内部墙钟 2742.3s；19.40 assistant tok/s；训练步峰值 RSS 4.71 GiB。
- 完整 adapter 已与最终 checkpoint 逐张量验证。SHA-256: `d6c28c3cac6928c9c704132c1f4c1e670123434e9705f8f2bf289e7912a8c5b7`。
- 逐步 loss、LR、梯度、tokens、RSS、吞吐和墙钟保留在 `training/complete.json` 的 history。
