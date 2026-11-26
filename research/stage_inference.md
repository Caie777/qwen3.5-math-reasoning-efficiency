# 4B 推理、判分复核与 0.8B LoRA：阶段结果

[机器可读汇总](<../results/stage_inference/summary.json>)只包含计数、协议与证据指纹。本次复核未训练或生成新答案。以下为三种不同对照，不能合并成一组改善数字。

## 4B：本地 BF16 和社区 Q4_K_M 的 MATH dev 配对

|设置|本地 MOSTLY_BF16|社区 Q4_K_M|
|---|---:|---:|
|Thinking Off，最多 1024 新 tokens，同一批 24 题|19/22 已判；另有 2/24 后端失败|19/24 已判|
|Thinking On，最多 1536 新 tokens，同一批 6 题|1/6 已判；5/6 触及上限|0/6 已判；6/6 触及上限|

预算或样本数不同的 On/Off 行之间不能直接归因。On 两臂均有 5 条没有可评分的可见答案，历史判分将其计为不正确，并非后端故障。Off 的 BF16 覆盖率是 91.67%；19/22 是条件比例，不能与 Q4 的 19/24 直接当作精度提升。按已尝试题数两臂都**观察到 19 次答对**，不等于把 BF16 的执行失败当模型答错或证明两臂等效。

BF16 是从 [Qwen 官方指令模型](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)本地转出的文本 GGUF，归档 8,665,619,904 B。Q4 是 [bartowski 社区 GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/tree/4168f45a16a1290d65a4ec0fa312ae917a4c15d6)，归档 3,013,027,808 B，有 imatrix 元数据。文件体积少 65.23%，不是 RSS 降幅。两臂的模板和架构元数据相符，但没有证明社区 Q4 从同一精确源权重修订、同构建和同转换流程产出；**不能称为同源受控量化实验或量化无损**。本地 BF16 转换与社区 Q4 部署证据不构成本项目完成 Q4 量化的证据。

**同一组 Thinking Off 归档的性能（BF16 → Q4）**：服务器原生加权 decode **2.93 → 9.70 tokens/s**，按 `Σpredicted_n / (Σpredicted_ms / 1000)`，不计 prefill 或客户端开销。BF16 为 15,242 tokens / 5,195.614053 秒（22 条有计时，排除 2 条后端失败）；Q4 为 17,320 tokens / 1,785.302094 秒（24 条有计时）。两臂按各自成功请求汇总，并非仅取共同成功题，也不是端到端吞吐。单个成功 `llama-server` 进程的 GNU `/usr/bin/time -v` 最大 RSS **8,774,592 → 4,522,428 KiB（−48.46%，约 −48.5%）**，减幅以 BF16 为分母；两份收据都是 CPU、4 线程、4096 上下文、1 槽、退出 0，不含客户端及系统总内存。具体计时收据和摘要在机器可读汇总中。

## 4B 社区 Q4：全量测试及再判分

冻结 V1.1 test，共计划 3,291 题；greedy 参数 `temperature=0, top_p=1, top_k=0, seed=3407`，Thinking Off、1024 新 tokens。这里的 SVAMP 是冻结 test **300 题**，非旧协议的 872。再判分用同一批缓存输出，没有重新生成；逐任务核验冻结 manifest 的内容摘要、顺序 ID、题目和参考答案。评分器与本地已归档的 spacing 修正 sidecar 一致（Math-Verify 0.9.0、SymPy 1.14.0、`rational_only`；ARC 文本 fallback 关闭）。保留原来未判分的样本，不用再判分静默改变覆盖率。

|任务|原归档 → 离线复核|覆盖|
|---|---:|---:|
|GSM8K|1199/1319 → 1199/1319（90.90%）|1319/1319|
|MATH-500|278/497 → 278/497（55.94%，暂定）|497/500；3 条判分异常|
|SVAMP|281/300 → 281/300（93.67%）|300/300|
|ARC-Challenge|1063/1172 → 1063/1172（90.70%）|1172/1172|

全量 3,288 条已判分中没有正误翻转。**另一个归档**：Standard **MATH dev** 的 spacing 修正由 71/128 变为 73/128（两条由错转对，无反向），不是上述 MATH-500 test 的改善，也不是新模型结果。不把四个数据集压成一个准确率。

## 0.8B：两条历史 LoRA 结果

历史同协议的 0.8B 未加 adapter Base 为 **310/1319（23.50%）**，GSM8K 官方 test，Thinking Off、最多 256 新 tokens；来源为历史 0.8B 仓库的 Base 汇总（摘要和协议指纹见机器可读汇总）。此数与下列 LoRA 数字均为历史归档，非本次重跑。

1. **连续性不同的 r16 阶段链（`CONT512-R16-1`）**：官方 GSM8K test 547/1319（41.47%）。父 adapter 在 TRAIN256 上做 96 次更新；子阶段以 LR `2e-4`、r16/alpha16 在 TRAIN512 上追加 128 次更新，加载父 adapter 但重建 optimizer/scheduler。两阶段数据有重合，不是精确 resume，也不是 fresh 224-step 对照。出处：[历史台账](<experiment_log.md#L105-L119>)及汇总中登记的历史归档指纹。
2. **目标模块子集 A/E**：固定 GSM8K test 配对，A 525/1319（39.80%），E 516/1319（39.12%）。可训练 adapter 参数 **6,389,760 → 2,408,448（−62.31%）**；E 使用 24 个 attention 投影和 18 个 FFN 投影（full-attention block 子集），不是纯 attention。E−A 为 −0.6823 个百分点，配对 bootstrap 95% 区间 [−3.0326,+1.6679] 个百分点；不是等效或非劣证据，也不是运行时间下降的证据。A 是 fresh r16、LR `1e-4` 的第一 epoch checkpoint，与 547 分数的 continuation 不是同一实验。出处：[同行审计汇总](<../results/peft_research_summary.json>)及[历史台账](<experiment_log.md>)。两个历史结果都受限于单一设置、重复使用的 test，不作新的确认性推断。

## 归档与发布边界

原始归档路径和 SHA-256 是审计定位符，不是公开下载入口。此发布不包含模型、权重、adapter、逐题记录、题干、参考解答、生成文本、令牌轨迹或私有日志。仓库[许可证](<../LICENSE>)不能替代第三方许可；模型及衍生 GGUF 以各自模型卡和附带许可为准，数据以 [GSM8K](https://huggingface.co/datasets/openai/gsm8k)、[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)、[原 MATH](https://github.com/hendrycks/math)、[SVAMP](https://github.com/arkilpatel/SVAMP)、[ARC](https://huggingface.co/datasets/allenai/ai2_arc) 的来源和版本为准。这份汇总不授予其再分发权利。
