# Qwen3.5 Mathematical Reasoning Efficiency

在消费级 CPU 和有限内存下，研究小模型的数学任务适配、推理终止与低比特部署。项目使用 Qwen3.5-0.8B 和 4B，保留冻结评测协议、配对结果和有解释价值的负结果。

## 1. 参数高效微调 · LoRA / PEFT

- **0.8B 数学适配：** GSM8K 官方 Test 全量 **1,319 题**，贪婪解码、256-token 上限，准确率 **23.50% → 41.47%**。
- **另一组 LoRA 目标模块消融：** 可训练参数 **6.39M → 2.41M（−62.3%）**，准确率 **39.80% → 39.12%**。这是不同的检查点对照，不能把 39.80% 与上面的 Base 混用。

[两组对照与来源](<research/stage_inference.md>) · [目标模块消融证据](<results/peft_research_summary.json>) · [复现指南](<REPRODUCIBILITY.md>)

## 2. 模型权重编辑 · Weight Editing

针对 0.8B Thinking 的循环生成、过度复查与无法提交，分析原始 token 轨迹和严格 Final/EOS 判分，并比较 Logit Bias、强制闭合、动态停止分析及 Final 输出控制。复现公开 [CLC-sel](https://zichuanxu.me/blog/closing-the-loop/)：在语言模型第 **15、19 层（0-based）** MLP `down_proj` 分别构造秩一更新，BF16 舍入后实际改变 **130,196** 个值（完整 checkpoint 的 **0.0149%**）。层、方向、列索引与编辑强度取自公开研究；本项目独立重建权重、逐位核验并设计本地实验。

| GSM8K Train 冻结留出集，CPU 贪婪 | Base → CLC-sel |
|---|---|
| V2：32 题，4096 tokens，显式正确 Final＋自然 EOS | **0/32 → 10/32** |
| V2：同批题，自主 Thinking 结束 | **0/32 → 17/32** |
| V1：预冻结的 16 题长预算诊断（V1 32 题的子集），严格正确完成 | **0/16 → 6/16** |

V1 实跑 1024 tokens 时两组均 **0/32**；V2 Thinking Off 守门为 **3/16 → 3/16**，小样本不支持等效结论。V2 的较短截点是长轨迹回顾，不是额外短预算推理。

[研究与原始证据索引](<research/weight_editing.md>) · [离线权重重建与评测](<docs/weight_editing_reproduction.md>) · [Thinking 诊断工具](<docs/thinking_research.md>)

## 3. 文本后训练 · Thinking SFT / GRPO

同一个 Qwen3.5-0.8B CLC-sel 基座、同一冻结 Thinking dev（128 题）：严格正确完成 **41 → 47 → 58 题**（CLC-sel → SFT → GRPO）。SFT 提升自主闭合，但增加错误 EOS；GRPO 相比 SFT 错误 EOS 减少，闭合率也回落。仅为内部开发集上的单次研究链，不是独立测试结论。

[固定协议、评测与研究台账](<research/text_post_training.md>) · [复现边界](<docs/text_post_training_reproduction.md>)

图像、视频与多模态后训练研究单独维护于 [Small VLM Reasoning & Post-Training](https://github.com/Caie777/small-vlm-reasoning-post-training)，不属于本仓库的依赖。

## 4. 低比特量化与推理部署 · Quantization & Inference

统一 Transformers、vLLM CPU 与 llama.cpp HTTP 的推理及评测入口。Qwen3.5-4B 本地 BF16 GGUF 与社区 Q4_K_M 在 **24 题 MATH dev 配对诊断**中各正确完成 **19 题**（BF16 有 **2 次超时**）；实测服务端 decode 吞吐 **2.93 → 9.70 tokens/s（3.31×）**，峰值 RSS **下降 48.5%**。这是部署对照，不是同源量化误差实验：社区文件的上游权重与本地 BF16 完全同源尚未核实，未实现自主 PTQ 算法。

社区 Q4_K_M 已尝试四项官方测试共 **3,291 题**。各项单独报告，不合并总分；评分版本和失败样本口径见[部署报告](<research/stage_inference.md>)。

| 社区 Q4_K_M · 全量测试 | 正确 / 尝试 | 按尝试数计 |
|---|---:|---:|
| GSM8K | 1199 / 1319 | **90.90%** |
| MATH-500 | 278 / 500 | **55.60%** |
| SVAMP | 281 / 300 | **93.67%** |
| ARC-Challenge | 1063 / 1172 | **90.70%** |

MATH-500 的 3 条未评分尝试不计正确；已评分口径为 278/497。离线应用窄范围数学空格判分修复后，该全量分数无翻转。

## 开始使用

```bash
python3 -m efficient_llm.cli models
python3 -m efficient_llm.cli benchmark-manifest
.venv-train-local/bin/python -B scripts/run_unit_tests.py
```

先按[独立 Python 环境](<docs/PYTHON_ENVIRONMENT.md>)和[CPU 实验室指南](<docs/EFFICIENT_LAB.md>)配置本地资产与后端；公开模型注册见 [models.json](<configs/models.json>)，实验最终写入本地忽略目录。历史实验运行于 WSL2 Ubuntu 24.04、Intel i5-12500H，资源上限按当时运行记录解释；发布核验时 WSL 可见 16 个逻辑 CPU、约 11 GiB RAM 和 2 GiB swap，并非所有旧实验都使用这组上限。

- [核心包](<efficient_llm/>)与[脚本](<scripts/>)：训练适配、评测判分、模型编辑及推理后端。
- [配置](<configs/>)与[实验入口](<experiments/>)：模型注册、冻结协议、实验配置。
- [文档](<docs/>)、[研究台账](<research/>)与[聚合结果](<results/>)：复现步骤、正负结果和版本边界。历史首页可在 [前一阶段提交](https://github.com/Caie777/qwen3.5-math-reasoning-efficiency/blob/93a81df687f9379a68a40cb632280c86967867c7/README.md) 查看。

**下一步：** 扩大独立终止验证，分离求解与提交失败；在固定同源权重、模板和运行时的前提下开展校准与混合精度敏感度实验。9B 路线仍保持禁用。[量化路线图](<docs/QUANTIZATION_ROADMAP.md>)

[MIT 许可证](<LICENSE>)只覆盖本仓库原创代码与文档；第三方模型、数据和方法按各自条款使用，见[资产和许可证台账](<docs/ASSETS.md>)。本仓库不随附模型权重、编辑资产或完整原始输出。
