# 资源受限条件下的推理研究记录

当前阶段：[文本 SFT 与 GRPO](<text_post_training.md>) · [Thinking 与权重编辑](<weight_editing.md>) · [4B 部署与 LoRA 汇总](<stage_inference.md>) · [项目首页](<../README.md>)。

以下保留 2026-11-16（北京时间）的 PEFT 专题索引。状态：**科研工作记录，不是已完成的创新性论文**。

本目录把已有的 Qwen3.5-0.8B 微调与 CPU 部署实践整理成可追踪的经验研究。记录初版仅只读整理既有配置、manifest、summary、状态与诊断报告，没有启动训练、评测、模型加载或新的性能测试。当前发布整理仅调整文档引用方式和发布边界；以下“已验证”指对应历史产物保存的验证状态，不意味着发布时重新运行了实验。

**引用约定**：公开研究文档、核心说明/代码及精选轻量统计保留可点击链接；未随仓库发布的实验档案以“可读标签（本地未发布：`项目根相对路径`）”显示，不提供失效的 GitHub 链接。RUN-ID、关键 SHA 和科学结论仍原样保留。

## 1. 主题与范围

主题：在约 7.6 GiB WSL RAM、CPU-only 等资源约束下，研究 **PEFT 的模块位置、优化尺度、训练预算和推理实现**如何共同影响质量与成本。

- 模型：Qwen/Qwen3.5-0.8B 的 text causal-LM 路径。
- 训练/Transformers 环境：历史记录为 Python3.12、PyTorch2.10.0+cpu、Transformers5.3.0、PEFT0.18.1、TRL0.29.1；近期对照主要用 CPU FP32/4 threads。
- 主数据：GSM8K。早期小 TEST 子集、固定 TRAIN-dev、完整官方 TEST 必须分开解释。
- LoRA、TaRA、DoRA 是已有方法。项目进行工程适配、缩小规模复现及受限条件下的经验比较，**不声称原创这些算法**。
- 旧 vLLM serving 使用独立环境和不同负载；不可把它与 Transformers GSM8K 评测直接合成加速比。环境与原项目范围见[项目说明](../README.md)和[MVP记录](../results/MVP_RESULTS.md)。

## 2. 四份文件如何分工

|文件|用途|低成本更新规则|
|---|---|---|
|本页|研究问题、稳定阶段结论、边界与导航|只有研究范围/主线结论改变时更新|
|[experiment_log](experiment_log.md)|时间轴、真实配置、预算、状态、划分、证据入口|每轮追加一个稳定 RUN-ID；不删除负结果|
|[research_notes](research_notes.md)|事实与假设的对应、反证、未解决问题|给相关 H-ID 追加证据行，保留旧判断日期|
|[manuscript_outline](manuscript_outline.md)|未来可能成文的结构与证据缺口|只有形成新研究问题/补齐证据时调整；不提前写创新结论|

命名约定：`RUN-*` 是台账记录，`F-*` 是可定位事实，`H-*` 是解释性假设，`P-*` 是尚未执行的建议。**建议列表不是执行授权**。

## 3. 数据与比较家族

|标签|含义|不能混淆的对象|
|---|---|---|
|MVP-32 / FORMAL-32|历史固定32题官方 TEST 子集；MVP与后续 formal 的 alpha/初始化不同|不是完整 TEST，也不是当前256 dev|
|DEV-64 / SCREEN-*|早期 TRAIN-dev64或显式 TEST 子集；以各自 manifest 为准|不能外推1319题成绩|
|DEV-256|从 GSM8K **TRAIN** 中冻结的256条；与该家族 TRAIN512 disjoint|不是官方独立 validation，也已被反复用于探索|
|FULL-1319|官方 TEST 自然顺序0..1318，冻结prompt/greedy256/thinkingoff/判分|虽完整，但已多轮使用，不再是未接触的确认集|
|PROBE / SMOKE|少量TRAIN样本的加载、前反向、数值或速度检查|不是正式模型性能，不以其loss代替泛化|

近期可比较家族主要固定 TRAIN512、DEV256、seed/sampling_seed3407、max_seq_len384、microbatch1×accum4、完整1epoch=128 optimizer steps。AdamW/constant scheduler/warmup0、full-sequence causal-LM loss 等细节以各运行保存的配置为准。不能把历史50/64/96/128 steps、不同训练样本量、继续训练与 fresh-base 混成一张“公平rank比较”。

数据证据：冻结训练配置（本地未发布：`outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json`）、full manifest（本地未发布：`outputs/gsm8k_full_v1/manifest.json`）。后者协议 SHA256：`b0a4141347c96e418620a35a0e5592fb009367c48e89f826e39a344bf7c28952`；完整文件 SHA256：`d4ec6a6ccc98a204477bf02910894ef5515d518f25d955e35d44ced6ccdccf69`，来源为已保存full审计（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/results.json`）。

## 4. 当前研究问题

1. **RQ1 模块位置与参数效率：** 在固定训练预算下，哪些明确列名的模块集合值得保留？较少 adapter 参数能否保持有用的质量/成本折衷？如何区分 block 类型、attention kernel 与 FFN 的贡献？
2. **RQ2 初始化与实际优化：** 函数保持、低秩代理拟合、factor gauge、LR、dropout、裁剪和最终有效 ΔW 之间是什么关系？同 rank/LR 是否真的对应同等功能更新尺度？
3. **RQ3 训练预算与血缘：** fresh1epoch、连续2epoch和加载父adapter后重置optimizer的新阶段，是否产生不同结果？历史数据能排除哪些混淆？
4. **RQ4 部署成本：** 数学等价的 adapter/merged 表示，在具体 PEFT/CPU 实现下为什么可能有数量级的速度差？如何同时记录数值误差、内存、磁盘和质量？
5. **RQ5 证据质量：** 单seed、反复使用dev/TEST和不同执行历史下，哪些话可以说，哪些需要预先隔离的新验证数据、多seed或参数匹配对照？

## 5. 已验证事实：阶段性概览

### F-MODULE：实际目标与命名

真实 named_modules 清单（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/inventory.json`）记录24个decoder blocks：索引3/7/11/15/19/23是full-attention，其余18个是 Gated DeltaNet。historical96 = **24个full-attention投影 +72个FFN投影**，没有 DeltaNet 内部投影。

- A：完整historical LoRA，96矩阵，6,389,760可训练参数。
- E：full-attention **block** 的historical子集，24 attention+18 FFN，共42矩阵、2,408,448参数；**不是纯Attention-only**。
- F：DeltaNet block 中54个FFN，3,981,312参数；**不是DeltaNet内核适配**。
- G：全24 blocks的FFN gate/up/down，共72矩阵、5,308,416参数，是A子集。
- H：同A96 targets的原生DoRA，6,623,232参数，含233,472个额外magnitude参数；rank相同不等于严格等参。

### F-FULL：A/E/G 完整1319题结果

公开可检查的[聚合证据JSON](../results/peft_research_summary.json)包含分数、成本、同题四格、置信区间和原结果hash；运行输入见[公开配置](../configs/research/README.md)与[复现指南](../REPRODUCIBILITY.md)。它们不是原权重/raw的替代品，也不是此次重跑评测。

三者均保存完整1319 IDs、checkpoint绑定和完整性状态；E/G真实退出码0。A为既有 **LR1e-4两epoch计划的Epoch1 snapshot**，不是Epoch2，也不是历史另一个同分525的继续训练版本。

|模型|Adapter参数|较A减少|Correct/1319|Accuracy|候选−A差值（pp）|配对bootstrap95%CI（pp）|
|---|---:|---:|---:|---:|---:|---|
|A|6,389,760|—|525|39.8029%|—|—|
|E|2,408,448|62.3077%|516|39.1205%|−0.682|[−3.033,+1.668]|
|G|5,308,416|16.9231%|512|38.8173%|−0.986|[−2.805,+0.834]|

配对方法为同1319题差值的 nonparametric percentile bootstrap：seed3407，50,000次 Multinomial 重采样。区间是各比较的探索性区间，不是多seed区间或同时置信保证。两区间含0，**不能据此宣称严格等效、非劣或无损**；也未排除区间所覆盖的退化。E的参数节省较大，值得保留为效率候选，但没有训练/推理时间同比降低证据。

权威入口：full比较报告（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/FULLTEST_COMPARISON.md`）、结果/配对/哈希（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/results.json`）、完成状态（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/status.json`）。原始summary/state/逐题路径详见台账与结果JSON，本目录不复制权重和逐题文本。

### F-TARA：balanced TaRA-derived 的负结果与后续修正

同TRAIN512/DEV256、1epoch、LR1e-4下，A/B Vanilla r16/r32为105/104；C/D **TaRA Algorithm1 + per-rank L2 gauge balancing 派生参数化**为77/63。未发现明确的残差存取/alpha硬错误，但不能把这当原论文原参数化的正式复现结论。

后续仅r16：LR降到2e-5，T1 dropout.05为100/256；T2 dropout0为105/256。相同96目标层的有效净漂移由C的4.673% W0，降至T1的1.323%、T2的1.185%；A为0.771%。这支持继续研究尺度与dropout交互，**不证明更小漂移必然提升泛化，也未得到T1/T2的完整TEST成绩**。

证据：[11/11机制诊断](../TARA_DIAGNOSIS.md)、低LR/dropout结果（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/SUMMARY.md`）。原诊断中的“尚无p0完整训练”是当时状态，后来的T1/T2是追加证据，不应抹去其时间顺序。

### F-DORA：部署表示改变成本，但没有本轮质量增益

H完成128步，DEV256为96/256，A/E/F/G分别105/104/99/103。原未合并DoRA曾持续生成92条后被12:00截止SIGINT中断，非已见卡死/OOM。原生安全merge经96层权重公式和TRAIN探针验证，消除了重复dense delta/row-norm计算的主要开销。最终H明确是 **92条原未合并预测 +164条合并预测**；不能称全256均为merged生成或bitwise等价。

首轮同进程重载超过自设保守RSS阈值被拒；分进程修复通过。探针提速10.33倍，但这是具体PEFT0.18.1/CPU情形，不是DoRA普遍算法加速结论。H没有full1319结果。

证据：模块DEV汇总（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/SUMMARY.md`）、DoRA最终诊断（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/FINAL_DIAGNOSIS.md`）。

## 6. 解释限制与研究定位

- 单一0.8B模型、主要单seed、有限CPU/WSL；历史代码/环境与执行顺序也不完全相同。
- 多轮探索使用同dev和官方TEST，选择偏差无法用当前配对CI自动消除。未来确认性评价必须使用**预先隔离、未参与训练/调参且经过历史交集核查**的数据，或新的外部数据；不能将当前TEST重新命名为全新holdout。
- 训练loss、初始函数保持、代理谱能量、grad clip次数、ΔW范数分别回答不同问题，不能互相替代。
- 部分prefix、smoke、计划配置不是完整结果；退出/完整性/唯一IDs/manifest身份必须一起看。未见summary不自动等于“训练失败”。
- 参数量、训练成本、生成tokens、实际生成时间、进程wall、采样RSS/生命周期峰值、合并磁盘开销应分开计量。
- 目前可支持的是**受限条件下可复核的工程与经验观察**；论文贡献、方法优越性和跨任务泛化尚待额外证据。

## 7. 每轮5—10分钟的更新约定

1. 在[实验台账](experiment_log.md)追加RUN-ID，记录family、起点/父版本、实际预算、完整/失败/partial、配置/summary/state/manifest路径与关键hash。
2. 仅对已完整验证的相同scope写score；不同scope分表。复用旧checkpoint也保留其原训练预算与血缘。
3. 在[研究笔记](research_notes.md)给相关H-ID追加“日期→新证据→支持/反证→仍未隔离的变量”，不删除负结果，不回写旧假设为当时已知事实。
4. 本页只同步少数稳定主结果；[论文提纲](manuscript_outline.md)只维护潜在结构/缺口。不必重写全部历史，也不自动运行任何实验。
5. 发布前人工审核四个Markdown的diff、链接和证据可访问性；明确挑选小型配置/统计是否另行公开，而不是复制整个输出树。

## 8. 本地档案与Git边界

公开相对链接以本目录为起点；不可点击的本地档案引用统一给出项目根相对路径，例如 `outputs/...`、`.cache/...`、`experiment_tracking/...`。现有[忽略规则](../.gitignore)排除这些实验输出、缓存、虚拟环境、模型张量和本地tracking等；本次文档整理不修改忽略规则。

创建历史：研究记录初版只在本地整理，未执行Git提交或推送。当前发布策略：经人工授权选择研究文档、核心代码/说明及现有轻量统计，由发布负责人审阅后执行commit/push；**本页不声明提交或推送已经完成**。本地档案没有随本次仓库内容发布，保留其精确路径、RUN-ID和关键hash用于获授权的本地追溯；公开材料与外部档案的可访问性不同，不把本地实存冒充公开可下载。

**不自动加入模型、cache、逐题预测、大日志或SQLite数据库。** 如需公开小型脱敏证据索引，应另行审核来源、许可、隐私与范围，不能复制整棵实验输出目录。
