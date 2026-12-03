# Thinking 文本后训练：复现与封存边界

本次发布不重跑历史实验。公开的是研究源码、单元测试、固定协议和聚合结果；不是带权重的训练快照，也不是一键从零重建这两个历史 run。

## 从干净克隆检查

按 [Python 环境说明](PYTHON_ENVIRONMENT.md) 准备 Python 3.12 及 CPU 训练依赖（历史 PyTorch 2.10.0+cpu / Transformers 5.3.0）。在仓库根目录运行：

```bash
python -B -m unittest discover -s tests -p 'test_thinking_*.py'
python -B -m scripts.thinking_lora_sft_v1 --help
python -B -m scripts.thinking_grpo_v1_formal --help
```

单元测试不加载完整权重；有些测试按依赖可用性跳过。公开协议与分母、置信区间见[研究台账](../research/text_post_training.md)。

## 使用已存在的私有档案

- 基座用公开 Qwen3.5-0.8B 固定版本；`THINKING_SNAPSHOT` 或 `HF_HUB_CACHE` 指向读者自己的快照/缓存。CLC-sel 编辑参数及上游来源见[权重编辑复现](weight_editing_reproduction.md)。GSM8K 官方训练/测试 parquet 可通过 `THINKING_TRAIN_PARQUET` / `THINKING_TEST_PARQUET` 指定，须符合源文件哈希。旧文本工程路径若用于核对历史排除，由 `THINKING_OLD_PROJECT` 指定；它不是 VLM 仓库。
- SFT 历史入口 `python -B -m scripts.thinking_lora_sft_v1 start` 校验已有排除清单、LSWE 封存轨迹、编辑资产（默认位于 `outputs/weight_editing_reproduction_v1/clc/clc_sel.json`）与本地 `outputs/thinking_lora_sft_v1/PROTOCOL.md`。封存轨迹仅用于资源审计，不属于 SFT 训练数据。完整历史输入不随仓库分发。
- 正式 GRPO 历史入口 `python -B -m scripts.thinking_grpo_v1_formal start` 校验原 SFT adapter、身份配置、试点预检/rollout、原配对基线、本地 `outputs/thinking_grpo_v1_formal/PROTOCOL.md`。不可用公开摘要替代这些材料，也不可仅给官方基座即声称复现。
- 两个入口默认写入各自的本地 `outputs/`，并使用 WSL/Windows 资源监控。`start` 不应在已封存的目录上运行；恢复只使用通过输入/源码哈希校验的原工作树与运行记录，不修改历史封存或绕开校验。各阶段源码的相互依赖保留在同一仓库。

扩展的 LSWE、激活诊断和编辑脚本作为历史研究代码保留：单元测试不表明这些流程有可发布的权重或完成了训练。
