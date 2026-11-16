# 潜在论文/技术研究报告提纲（工作草案）

更新：2026-11-16。**这是未来可能成文的结构和证据缺口，不是论文正文，不表示已有原创算法、已确认创新贡献或发表结论。** 当前材料也适合先形成诚实的工程研究报告；是否足以成为论文需在补齐证据后判断。

关联：[研究问题与主结果](README.md)、[完整实验台账](experiment_log.md)、[假设与反证](research_notes.md)。本页不包含可自动执行的实验计划，不启动任何任务。

## 暂定主题，而非成果标题

候选工作题目：**“资源受限CPU条件下Qwen3.5-0.8B的模块级PEFT与部署成本：一项探索性经验研究”**。

避免使用“新型LoRA算法”“原创TaRA/DoRA”“无损压缩已证明”“突破性泛化”等标题。若将来标题涉及某个实证发现，需要有与之相匹配的独立证据，而非只依据目前最高分。

## 0. 摘要占位：最后再写

未来摘要需填写五项，而不预先承诺正结果：

1. 研究问题：模块选择、功能更新尺度和部署表示在受限环境中的关系。
2. 明确环境/模型/数据/训练预算；不能模糊成普遍PEFT结论。
3. 当前可报告结果的范围：单seed探索性、官方TEST已反复使用；如新增独立确认材料，另标其协议和授权历史。
4. 正结果与负结果并列：缩减adapter参数的折衷、balanced TaRA-derived退化与后续dev变化、DoRA部署瓶颈及本轮质量未增益。
5. 限定：参数不等、历史预算不同、数值非bitwise、成本口径与选择偏差。

不在此处提前写“我们提出了……并显著优于……”的摘要。

## 1. 引言：问题，而非先写贡献

- 为什么冻结基座占主导资源时，仅报告trainable parameter count不足以说明真实成本？
- 混合full-attention/Gated DeltaNet架构下，“attention-only”或“historical targets”是否确实对应预期模块？
- 函数保持初始化为何不保证同LR下的优化等价或更好泛化？
- 同一训练checkpoint在不同推理表示下为何会出现大幅成本差异？

**当前可用**：真实模型清单和明确的场景约束。

**尚缺**：跨模型/跨任务外推证据、系统性文献缺口论证。不能把“本项目未比较过”当作“文献首次发现”。

## 2. 背景与相关工作

- LoRA：低秩可训练因子、rank/alpha/scaling、目标位置与预算。
- TaRA：原论文Algorithm1及其代理目标；原始参数化、缩小规模复现、per-rank L2 balanced派生版本必须分别命名。
- DoRA：已有weight-decomposition方法与原生PEFT实现；magnitude额外参数和merge路径。
- CPU小模型微调/部署：模型计算、optimizer状态、generation长度、cache、内存采样口径。

**引用要求**：正式写作前核对论文版本、作者、年份和使用实现的版本/许可证；不凭历史请求里提供的会议信息作未经核验的文献事实。实现来源与论文方法来源分别注明，不声称LoRA/TaRA/DoRA原创。

本地起点：[原方法准备说明](../paper_reproduction/tara/README.md)、[派生实现诊断](../TARA_DIAGNOSIS.md)、[项目来源与许可说明](../README.md#acknowledgements)。前者的“Preparation only”是历史阶段状态，不能覆盖其后独立目录中的实际运行记录。

## 3. 研究设计与可复现性

### 3.1 研究问题与比较家族

沿用RQ1—RQ5。每张表标family，不跨家族暗示公平：

- 早期MVP/32TEST与formal/32TEST；
- rank/step探索及训练采样冻结前后的阶段；
- parent-adapter continuation，含父预算/数据重叠/optimizer重置；
- fresh-r16 LR/连续epoch；
- matched128-step Vanilla与balanced TaRA-derived；
- E/F/G/H结构/方法DEV，以及A/E/G完整TEST；
- smoke、数值与部署探针单列，不混入性能表。

### 3.2 模型、数据、指标

- 模型/依赖revision、CPU/WSL RAM、FP32/threads、目标全名与形状；以实际named_modules为依据。
- TRAIN512/DEV256固定IDs/content hash和1epoch128更新；官方TEST1319的manifest/protocol hash。
- prompt、thinkingoff、greedy256、答案提取、cap-hit proxy；full-sequence训练loss与生成exact match分开。
- adapter参数、magnitude参数、校准成本、训练时间、generation时间、进程wall、采样RSS/生命周期峰值、磁盘分别列项。
- full结果须有1319唯一有序IDs、checkpoint绑定、完整性state；partial不提供完整准确率。

### 3.3 统计与确认性边界

目前有A对E/G的同题四格与paired bootstrap95%CI（seed3407、50,000次）。说明该CI不覆盖训练seed、选择历史和跨任务不确定性，也不是两对比较的同时保证。

任何“等效/非劣”主张都需要**事前**定义合理margin、数据和检验计划。不得用本次含0的区间事后证明无损。当前官方TEST已重复参与探索，不能作为未经接触的最终确认集。未来若要确认，需先隔离和核查新的评价证据，而非换一个“test”标签。

## 4. 经验研究一：模块位置与质量/成本折衷

**当前可以填的表**：A/E/G完整1319正确数525/516/512；参数6,389,760/2,408,448/5,308,416；配对差与置信区间、tokens/cap/time。证据见完整full比较（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/FULLTEST_COMPARISON.md`）。

**必须写的限定**：E是24 attention+18FFN的block子集，不是纯Attention-only；F的54个FFN不触及DeltaNet内核；G是A中已有FFN的删减，不是新增位置。E/F互斥划分A不等于分离两种attention kernel。各配置参数量不同。

**尚缺的辨别证据**：pure Attention-only、预声明DeltaNet内核packed/gating投影目标、必要的参数/成本匹配与多seed。它们是未来建议，未执行，不预填结果。

## 5. 经验研究二：初始化、factor gauge与优化尺度

- 方法定义：`Wres=W0-sB0A0`；有效更新必须按`Wres_saved+sBtAt-W0`计量。
- 解释balanced gauge保留低秩乘积但改变优化几何，不描述为原论文原参数化。
- 当前结果：r16/r32 Vanilla DEV105/104；对应派生C/D为77/63；低LR的T1/T2为100/105；T1/T2无full结果。
- 并列净漂移、clip频率、dropout机制探针和负结果。不得把weighted surrogate谱保留、终点ΔW余弦当作真实gradient alignment证据。

**尚缺**：本设置下原始gauge与balanced的充分完整反事实、full-gradient/AdamW诱导方向隔离、多seed及独立任务验证。不能由现有结果宣称TaRA原方法无效或发现通用最优LR/dropout。

## 6. 经验研究三：CPU部署表示与真实成本

- 既有H原生DoRA与普通LoRA的未合并路径成本；解释每token重复dense构建/row norm的代码路径，不把一次中断stack当作精确耗时剖析。
- 原生safe merge的96层权重公式检查、TRAIN logits误差与greedy探针、分进程内存控制。
- H的DEV96/256由92原未合并+164 merged组成，明确混合执行来源；没有H full1319。
- 首轮内存阈值拒绝、重载问题与受限修复也列入结果，不只展示最终提速。

**尚缺**：统一负载/重复试验/不同PEFT版本或dtype/硬件下的部署验证；当前10.33倍probe差不是通用算法加速。不要把此数值与vLLM APC收益或不同负载benchmark相加。

证据：DoRA终验报告（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/FINAL_DIAGNOSIS.md`）。

## 7. 综合讨论与有效性威胁

- 质量、参数、训练计算、decode成本之间的Pareto关系，应靠实际测量，不靠比例推导。
- 相近总体准确率可以对应不同独对题集；不要以少答对几题判模块不重要。
- 更长训练/继续训练不等于同一优化条件；历史547的continuation与当前A525不是同预算对照。
- 单模型、单seed、数据重用、模型选择、代码历史、CPU波动、长度/提取/截断代理、统计与混合推理来源的限制。
- 负结果、不完整结果和未测量值保留；无summary和明确失败区分。

## 8. 结论与可能贡献的“证据门槛”

当前只能总结**局部、可复核、探索性的经验发现**，不能预写新的算法贡献。若未来补齐证据，可能形成：

1. 清晰复现协议和失败/血缘记录的研究基础设施经验；
2. 受限条件下目标模块选择的质量/参数/成本观察；
3. 初始化函数保持、优化尺度与部署实现之间容易混淆的案例分析。

这些都须与已有文献比较后再判断新颖性，不因项目工程完成便自动称为论文创新。

## 9. 附录与公开边界

附录候选：目标矩阵清单、数据/协议hash、完整超参和预算表、原生完整性receipt字段、数值等价验证、全部失败/取消/partial索引、环境与统计方法。

当前发布策略区分公开文档/核心代码/精选轻量统计与未发布的本地实验档案：前者保留可解析的Markdown链接；后者采用“可读标签（本地未发布：`项目根相对路径`）”，保留RUN-ID和关键SHA，不伪装成GitHub可下载证据。[实验台账](experiment_log.md)维护这些路径与身份锚点。

原始权重、cache、逐题长预测、数据库和大日志不随本次仓库内容发布；如需公开其他小型配置/聚合统计，仍需人工审核来源、许可与隐私。记录初版创建时未作Git提交/推送；当前另行授权的文档与代码发布由负责人审阅后执行，**本页不声称已经commit/push**。此发布安排不改变前文任何科学数据、失败记录或确认性证据缺口。

## 后续修改本提纲的最小触发条件

- 新研究问题出现：新增小节及其HYP/P-ID，而非重写旧结果。
- 新一轮完成：先更新台账/笔记；只有产生稳定证据才同步提纲“当前可填”部分。
- 负结果推翻解释：保留旧日期与修正记录，不删失败。
- 形成确认性评价：事前记录协议/数据隔离，然后才允许更强结论；不得追溯宣称当前探索已预注册。
