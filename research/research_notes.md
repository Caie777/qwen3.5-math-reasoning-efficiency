# 研究笔记：事实、解释性假设与反证

更新：2026-11-16。初版只读汇集已有证据，没有启动新实验；当前发布整理仅调整引用与发布边界。完整运行配置和时间轴以[实验台账](experiment_log.md)为准，稳定主结果见[研究首页](README.md)。

**引用/发布约定**：公开研究文档、核心说明/代码与精选轻量统计保留可点击链接；实验原始档案未随仓库发布，以“标签（本地未发布：`项目根相对路径`）”引用，须经授权访问本地副本。RUN-ID、SHA、正负结果与解释边界不因发布而改写；提交/推送由发布负责人另行执行，本页不声明已经完成。

## 记录规则

- **已验证事实（F）**：有实际配置/状态/summary/manifest或受控探针支撑，写明scope与日期。
- **解释性假设（HYP）**：对事实的可能解释，不把相关性、单seed分数或局部机制自动升级为总体因果。
- **下一步建议（P）**：尚未执行，需先明确预算、比较变量和数据隔离，再由人决定是否运行。
- 状态只用“开放 / 局部支持 / 存在反证 / 当前不优先 / 待额外验证”；避免用“已证明方法优越”。旧判断应保留时间与追加证据，不追溯改写。

## HYP-01：较少的明确目标矩阵可能保留有用的质量/参数折衷

**状态：局部支持；不能称无损或统计非劣。关联：RQ1。**

**已验证事实**

- DEV256：A/E/G为105/104/103；FULL1319：A/E/G为525/516/512。E省62.3077% adapter参数，G省16.9231%。
- FULL的候选−A差：E −0.682pp、配对95%CI[−3.033,+1.668]pp；G −0.986pp、CI[−2.805,+0.834]pp。
- FULL配对：E的A独对/候选独对/双对/双错=129/120/396/674；G=79/66/446/728。点估计接近并不意味着相同题目表现。
- E包含24 attention投影和18 FFN；其FFN因子约占E adapter参数55.1%。F只有DeltaNet block里的FFN，G则是全24 blocks的FFN。三者不是等参数比较。

证据：full结果及配对（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/results.json`）、实际模块清单（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/inventory.json`）、DEV汇总（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/SUMMARY.md`）。

**解释性假设**：容量/位置限制可能形成有效约束；部分目标集合足以适应该小样本任务。但也可能是数据选择、单seed和有限评测分辨率造成相似点估计。

**反证/缺口**：两个full区间均仍允许实质性的负差；没有预声明非劣界限、多seed或独立确认集。不能从E104或F99推断Attention/DeltaNet本体的重要性。E/G也没有在这里带来同比推理提速。

**下一步建议 P-02**：在另行授权和隔离评价计划后，先做pure Attention-only的24个q/k/v/o矩阵，r16预算1,081,344参数，分离E中18个FFN的混淆；再考虑预先列名的DeltaNet内核投影。此处不是执行计划。

## HYP-02：同rank、alpha和LR不等于同功能更新尺度

**状态：实际尺度差异已观察；尺度解释泛化仍为局部支持。关联：RQ2。**

对普通LoRA，`s=alpha/r`，`W_eff=W0+sBA`。对本项目非零初始化TaRA-derived：

```text
Wres = W0 - s B0 A0
ΔW_effective(t) = Wres_saved + s Bt At - W0
```

不能把`‖sBtAt‖`或`‖sB0A0‖`直接称为训练净更新。当前范数分母是同96个target matrices的合并Frobenius范数，不是包含embedding的整个模型；终点净漂移不是累计更新路径长度。

**已验证事实**

|固定TRAIN512/DEV256家族|r/alpha|LR|dropout|DEV正确|最终‖ΔW‖/‖W0‖|grad_norm>1步数|
|---|---|---:|---:|---:|---:|---:|
|A Vanilla|16/16|1e-4|.05|105|0.7713%|0|
|C balanced TaRA-derived|16/16|1e-4|.05|77|4.6734%|51|
|T1 同派生初始化|16/16|2e-5|.05|100|1.3234%|106|
|T2 同派生初始化|16/16|2e-5|0|105|1.1845%|63|

C→T1预定主要变化为LR降低，T1→T2为dropout关闭；都独立fresh base、完整128步。原cap32产物身份经核验复用，本轮新校准0秒不等于原校准免费（历史约2719秒）。T1/T2没有full1319结果。

证据：[尺度/机制诊断](../TARA_DIAGNOSIS.md)、T1/T2配置计划（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/plan.json`）、最终低LR结果（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/SUMMARY.md`）。

**解释性假设**：降低LR使净漂移更接近Vanilla，可能改善了该初始化下的优化路径；这是可研究的中介变量，不是已识别的泛化因果机制。

**已有反证**：T1净漂移下降而clip步数从51增加到106，故“clip更频繁=终点漂移更大”不成立；T2达到相同dev105而漂移仍约为A的1.536倍，故“必须匹配A的范数才能匹配分数”也没有证据。低训练loss或高代理谱能量保留不保证更好dev。

**派生方法边界**：per-rank L2 gauge `A′=CA, B′=BC⁻¹`保留BA及加权低秩代理，却改变factor梯度与AdamW轨迹。局部SGD诱导量与`GAᵀA+BBᵀG`有关，不能把“乘积保持”称为“优化等价”。当前r16/r32未做原始gauge/derived gauge的充分完整训练反事实，**不能将C/D当原论文原参数化的性能结论，也不声称发明新TaRA**。

## HYP-03：非零初始化与adapter dropout的函数保持只在特定模式成立

**状态：初始局部机制已受控验证；对完整泛化贡献未完全隔离。关联：RQ2。**

令`M=sB0A0`，D为inverted input-dropout mask：

```text
y = (W0-M)x + M D x = W0 x + M(D-I)x
```

**已验证事实**：eval/p=0时残差抵消；非零BA且train p>.0时每个样本可能受初始噪声影响。11/11用2条TRAIN、128tokens、4个固定dropout seeds、0 optimizer steps的探针：基座平均CE约2.01137；C0/D0开启p=.05后平均约2.14191/2.20376。该机制不是balance独有，固定mask时同BA的gauge前后输出相同。

11/11原诊断认为尚无p0完整反事实；11/11夜至11/12追加T1/T2后，同低LR下p0的T2比T1多5题。两条证据应分开保留：探针隔离了起点扰动，完整训练提供描述性后续支持。

证据：[原探针/方法说明](../TARA_DIAGNOSIS.md)、原始探针JSON（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/dropout_probe.json`）、后续T1/T2（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/SUMMARY.md`）。

**不能推出**：dropout解释了C比A少28题的全部原因，或所有任务都应关dropout。A与C起点/优化几何不同，C→T2还同时改变LR与dropout；只有T1→T2接近单变量对照，且仍单seed、同一dev。

## HYP-04：Epoch/继续训练的效应取决于血缘和优化器状态

**状态：历史存在非单调结果，尚非完整因果矩阵。关联：RQ3。**

**已验证事实**：LR1e-4 fresh-r16连续两epoch计划的Epoch1是A；其full525，Epoch2为481。另一个LR5e-5计划的Epoch1/2为502/510。不能将某一LR上的epoch下降概括成“第二epoch一定更差”；另有2e-4 checkpoint但未见完整full的情形，不能补猜分数。

历史r16 continuation曾为547/1319，但不是A：先在TRAIN256/DEV128上以r16/alpha16、LR2e-4训练96步，再加载父adapter，在TRAIN512/DEV256追加1epoch128步，同时**重置optimizer/scheduler，不恢复其状态**。这是累计96+128=224个权重更新步骤的阶段链，不是fresh128、连续fresh224或精确resume。新512还包含旧256，不能当成全新不重叠训练集。

证据：continuation完整结果547（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-6ee9317a9c60/full_verification/summary.json`）、父配置（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-0a0e2b4ca13a/config.json`）、子stage血缘（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-6ee9317a9c60/stage.json`）、[接口语义](../LORA_CONTINUATION.md)。LR/epoch逐项证据索引见[实验台账](experiment_log.md)。

**解释性假设**：额外数据暴露、优化器重置、LR、dropout RNG、阶段顺序或过拟合均可能影响结果。

**不能推出**：547证明continuation算法优越，或最新A是全部历史最高分。历史547必须保留，但训练预算/血缘不同；若将它加入当前A/E/G参数效率表，需明确另一个比较家族。

## HYP-05：具体adapter推理实现可主导成本，方法质量与部署成本须解耦

**状态：当前PEFT0.18.1/CPU实例获得强机制与受控测速支持；非跨版本普遍断言。关联：RQ4。**

**已验证事实**：H训练128步，原未合并dev持续完成92条/13,835tokens，生成16,819.384秒，约0.823token/s；12:00截止SIGINT退出-2，最后完整题仍在11:59:53写入，未见OOM/卡死证据。调用路径每次forward经identity重建dense delta并算row norm，而模型参数在decode期间不变。

原生PEFT安全merge得到独立产物后，对全部96层验证：

```text
W_H = diag(m / row_norm(W0+sBA)) (W0+sBA)     # 当前bias-free Linear/普通scaling情形
```

两条TRAIN探针的logits最大相对/绝对误差约1.28e-6/8.40e-5、greedy24-token IDs一致；并非bitwise或对任意输入生成路径的保证。训练探针提速10.33倍；后164题merged为8.114token/s，跨不同题段约9.86倍的吞吐差不能冒称逐题配对测速。

**负结果也保留**：首轮同进程重载峰7.02GiB超保守验收阈值被拒；分进程校验后峰5.222GiB，评测外采峰3.550GiB。不是通过放宽阈值强行运行。最终DEV256 H=96，低于A105；H另有233,472 magnitude参数及更高训练成本，没有full1319结果。

证据：最终诊断（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/FINAL_DIAGNOSIS.md`）、数值验收（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/merge_validation.json`）、独立终验（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/final_audit.json`）。

**限制**：最终完整dev由92条未合并prefix+164条merged组成，来源和SHA明确，不能称全256merged；19,510秒是混合生成累计耗时，不是纯merged引擎耗时。合并另增加约2.822GiB部署文件。工程加速解决了瓶颈，不证明DoRA改善任务质量；当前不优先继续DoRA调参。

## HYP-06：缩减adapter参数不保证训练/推理时间或RAM同比降低

**状态：已观察到简单比例推断的反例；尚无标准化多次成本试验。关联：RQ1/RQ4。**

**已验证事实**：完整TEST生成秒数A/E/G为18,222.785/19,995.376/19,256.496，总tokens为178,501/181,178/178,499。E少62.3% adapter参数，却未在这些历史记录中体现同比生成时间减少。A没有同口径独立进程wall/RSS，不能补造。

证据：full成本表与限制（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/FULLTEST_COMPARISON.md`）。早期[32题MVP](../results/MVP_RESULTS.md)还存在Base25/32 vs LoRA4/32触及256token上限的长度混淆；小子集提分不能直接说成纯数学推理提升。

**解释性假设**：冻结基座仍参与前后向，attention/DeltaNet执行、token长度、cache与CPU状态主导部分成本。训练时冻结只省参数梯度/optimizer状态，不代表跳过基础网络。

**不能推出**：E模块选择本身导致固定百分比变慢。A/E/G历史时点、CPU负载、冷启动及输出序列不同；token总量、generation time、进程wall、采样RSS、合并磁盘需分别报告。vLLM不同环境/负载的APC收益也不能相加到本表。

## HYP-07：当前dev/TEST的接近分数可能被选择历史与评测分辨率放大

**状态：明确有效性威胁，未被现有统计消除。关联：RQ5。**

**已验证事实**：官方TEST和固定dev已被多轮rank/LR/epoch/方法/模块探索使用；A本身从历史模型与epoch中选作当前比较锚点。当前paired CI只在同一题集上重采样，不覆盖训练seed、模型选择和跨数据集不确定性。

**反证/边界**：完整1319比32或256子集覆盖更多题，但“完整”不意味着“从未接触”。95%CI含0不是等效；不能事后选一个恰好容纳区间的非劣margin，再把它当预注册检验。当前没有等价/非劣结论。

**下一步建议 P-01（方法学优先）**：先定义未来未触碰的确认数据与使用权限，核查所有历史训练/调参交集；预先固定候选、预算、seed集合、评价指标和应用可接受差异。旧TEST只保留为探索性回归检查，不再反复选配置后称其独立确认。

## 后续优先级（均未授权自动执行）

|建议ID|目的|启动前必须补齐的约束|
|---|---|---|
|P-01|隔离后续确认性证据|新的/核验未使用的数据、seed和统计计划；不能擦除既有test使用历史|
|P-02|pure Attention-only24定位|准确全名/维度、1,081,344参数预算，和E/G的家族及对照定义|
|P-03|DeltaNet内部projection LoRA|显式区分packed投影与a/b门控，不用all-linear代替；事先核参数和内存，说明不等参|
|P-04|TaRA-derived局部优化机制|如确有研究价值，先声明full-gradient与factor/AdamW诱导方向的定义；不把终点ΔW余弦冒充梯度alignment|
|P-05|部署路线复核|若换PEFT版本/硬件/精度，重新定义数值与内存门槛及对照负载，不沿用“10倍”作通用承诺|

## 可追加的笔记模板

```text
日期（Asia/Shanghai） / HYP-ID / 关联RUN-ID：
新增已验证事实：scope、实际预算、指标及单位、source路径/关键hash。
解释性假设：这条结果可能意味着什么？还有哪些竞争解释？
反证/未隔离变量：包括失败、partial、缺失测量与家族差异。
状态变化：旧状态 -> 新状态；保留旧判断日期，不回写成当时已知。
下一步建议：只列能区分解释的最小对照；未执行/需人工批准。
```

以后每轮只追加相关HYP的证据和状态，不必重新讲完整项目；如推翻原推断，保留原段并新增更正日期和证据链接。

<!-- BEGIN ATTENTION_FFN_20261116_V1 -->
## 2026-11-16 I/J：E的attention与FFN拆分（增量记录）

RUN family：`ATTENTION-FFN-20261116`；I=pure full-attention24投影（1,081,344参数），J=E中18个FFN投影（1,327,104参数）。二者目标互斥并组成E42，但独立从base训练的adapter不能相加重构E。
预算：train512/历史TRAIN-dev256，r16/alpha16、LR1e-4、dropout.05、seed3407、max_seq_len384、CPUfloat32、1epoch128更新；11-17 12:00后不启动新任务。此段只更新真实状态，不构成额外训练/评测授权。

|Model|训练/评测状态|完整dev正确/256|参数（验证后）|训练loop秒|训练stage wall秒|训练loop采样RSS峰bytes|
|---|---|---:|---:|---:|---:|---:|
|A|completed|105/256|6389760|4006.752|—|—|
|E|completed|104/256|2408448|3635.843|3819.412|6740439040|
|I|completed|113/256|1081344|3057.233|3335.941|6691753984|
|J|completed|98/256|1327104|2690.472|2936.356|6544273408|

完整同scope配对（候选−左侧；seed3407、20,000次paired multinomial percentile95%CI；未校正多比较）：
- E-I：独对17/26，双对/双错87/126；差+3.516pp，CI[-1.562,+8.594]pp。
- E-J：独对20/14，双对/双错84/138；差-2.344pp，CI[-6.641,+1.953]pp。
- I-J：独对32/17，双对/双错81/126；差-5.859pp，CI[-11.328,-0.781]pp。
- A-E：独对24/23，双对/双错81/128；差-0.391pp，CI[-5.859,+4.688]pp。
- A-I：独对21/29，双对/双错84/122；差+3.125pp，CI[-2.344,+8.594]pp。
- A-J：独对30/23，双对/双错75/128；差-2.734pp，CI[-8.203,+2.734]pp。

- E-I: candidate point difference +3.516pp, paired95%CI[-1.562,+8.594]pp. This quantifies proximity without a post-hoc equivalence margin.
- A-I: candidate point difference +3.125pp, paired95%CI[-2.344,+8.594]pp. This quantifies proximity without a post-hoc equivalence margin.
- E-J: candidate point difference -2.344pp, paired95%CI[-6.641,+1.953]pp. This quantifies proximity without a post-hoc equivalence margin.
- A-J: candidate point difference -2.734pp, paired95%CI[-8.203,+2.734]pp. This quantifies proximity without a post-hoc equivalence margin.
- I相对E记录的optimizer-loop耗时差-15.91%；这是不同时间运行的实测描述，不是受控CPU重复测速或参数量等比例计算收益。
- I训练loop采样RSS峰6691753984 bytes，E为6740439040 bytes；与完整stage/dev峰值分开解读。
- J相对E记录的optimizer-loop耗时差-26.00%；这是不同时间运行的实测描述，不是受控CPU重复测速或参数量等比例计算收益。
- J训练loop采样RSS峰6544273408 bytes，E为6740439040 bytes；与完整stage/dev峰值分开解读。
- I/J各自训练结果不能相加重构E；较低参数或相近单seed点估计不证明对应模块不重要。
- 若联合E点估计高于单独I/J，联合适配、容量或优化交互是可检验的竞争假设，而不是由此分解出的因果贡献；若某单组点估计接近E，也不能据此称另一组无用。
- 本轮每配置只有一个训练seed；完整性验证支持可复核，不等于跨seed稳定。可形成下一轮预定义研究问题，尚不足确认泛化或普适模块重要性。
- 新dev审计/结果状态：rejected；Historical-use audit rejected/unverifiable history: record-bounded unused candidates are not certified pristine holdout. Legacy dev only; no new-dev accuracy/manifest/claims are produced.
- 旧A105/256、E104/256仅在各自完整原输出通过身份/有序ID/问题GTprompt及原checker后复用；新scope不得混入旧dev表。
- 单seed、重复dev、参数/计算成本不等；CI含0不是等效/非劣。不得从结果宣称原创算法或普适模块重要性。
- 来源：本地未发布档案 `outputs/peft_experiments/attention_ffn_20261116_v1/plan.json`、本地未发布档案 `outputs/peft_experiments/attention_ffn_20261116_v1/models.json`、本地未发布档案 `outputs/peft_experiments/attention_ffn_20261116_v1/results.json`、本地未发布档案 `outputs/peft_experiments/attention_ffn_20261116_v1/SUMMARY.md`、本地未发布档案 `outputs/peft_experiments/attention_ffn_20261116_v1/dev_audit.json`；原始bundle路径与SHA见结果JSON。
- RUN `ATTENTION_FFN_20261116_V1-A`；model_id `981f56f45d074dbf9d60b6213cd40c21-epoch-1`；checkpoint SHA256 `86e1943b4e5202b173513f1560aa4fb024bea79bc69491fffae405b91a831d82`。
- RUN `ATTENTION_FFN_20261116_V1-E`；model_id `5370b8b96df24994af5a87d819cd95b3`；checkpoint SHA256 `bcf707be1fc915fee22f9c7ba615744a922f855a42c4b5495616a85f56720c0b`。
- RUN `ATTENTION_FFN_20261116_V1-I`；model_id `447b2d9cfa374fda998e267a268a7827`；checkpoint SHA256 `61e4fe9e81e1bfe053db8d559441c2c302c0acfb0cbdad2e21cfaac7b0cf2557`。
- RUN `ATTENTION_FFN_20261116_V1-J`；model_id `143453a0a58f4110b50b9a443cf950ed`；checkpoint SHA256 `097231123547f305dea578b4923bd47c8fd2492e530e1c9b8d8861ce0b164b60`。
- 假设状态：在完整I/J结果和审计到位前为开放；完成后仅追加局部支持/反证，不回写旧HYP判断。
<!-- END ATTENTION_FFN_20261116_V1 -->
