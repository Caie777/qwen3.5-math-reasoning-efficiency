# 实验台账：Qwen3.5-0.8B CPU PEFT 探索

> 记录截点：2026-11-16（Asia/Shanghai）。初版为**只读历史元数据整理**，不是重新训练、推理、判分或扫描大权重的报告。当前发布整理只调整文档引用与发布说明，不改变任何既有模型、原始输出、配置、收据或科学数据；不声明提交/推送已经完成。
>
> 本文中的 `RUN-ID` 是稳定的人类检索键；原生 `stage_id`、`config_hash`、checkpoint 摘要另列，不能把目录名、相同分数或 MLflow run ID 当成模型身份。可点击的公开文档/精选统计链接按本文所在目录解析；**本地未发布档案**则保留可读标签和项目根相对路径inline code，不提供失效的公开下载链接。多数 `outputs` 证据未随仓库发布；不得因此把权重、cache、完整raw或整棵实验目录加入Git。

## 2026-12-03 更新：Thinking 文本后训练

`RUN-THINKING-SFT-V1` 与 `RUN-THINKING-GRPO-V1-FORMAL` 的冻结协议、训练统计及配对比较另见[文本后训练台账](text_post_training.md)。下列 11 月 PEFT 条目不与该 dev128 混用。

## 1. 先固定比较口径

|Eval scope / family|分母与选择|训练预算及使用限制|
|---|---|---|
|`TEST32-MVP`|固定 seed3407 的 GSM8K TEST 子集32题|早期流水线验证；不是完整 TEST，且已用于观察效果|
|`TEST32-FORMAL`|后续 formal manifest 固定的32个 TEST IDs|不同 checkpoint / alpha；不能把它与 MVP 的 LoRA 分数合并|
|`TRAIN-DEV64`|从 TRAIN 固定 pool 取64题|早期 train256、小预算筛选；不与 dev128/256 的题数直接比|
|`TRAIN-DEV128`|从 TRAIN 固定 pool 取128题|rank/steps/placement 筛选；不是 TEST128|
|`TEST-SCREEN128`|显式 screen manifest 的 TEST128子集|不同于 TRAIN-dev128，也不是 full；只作历史筛选证据|
|`TRAIN-DEV256-FROZEN`|TRAIN7473题固定 permutation；末1024为 dev pool，取前256；训练取前512，二者不交叉|seed/sampling_seed3407；calibration 为所选训练的前32题，不进入 dev|
|`TEST1319-FROZEN`|官方 TEST1319题，自然顺序 IDs 0…1318|完整行、原评分、manifest/模型身份与完成收据均一致才标 full；partial 不报准确率|

固定512/256来源：冻结训练配置（本地未发布：`outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json`）；完整 TEST 来源：1319 manifest（本地未发布：`outputs/gsm8k_full_v1/manifest.json`）。后期 full 共用 protocol SHA256 `b0a4141347c96e418620a35a0e5592fb009367c48e89f826e39a344bf7c28952`，manifest 文件 SHA256 `d4ec6a6ccc98a204477bf02910894ef5515d518f25d955e35d44ced6ccdccf69`。

后期常见约束：CPU/float32、greedy、thinking off、max_new_tokens256；训练 max_seq_len384、microbatch1、accumulation4、AdamW/constant/no warmup。**相同 seed 并不意味着不同预算、训练起点或优化器状态可忽略。** 后文逐 family 列 LR、rank/alpha、dropout 与真实更新次数。

共同解释边界：
- `limit_hit` / `possible_truncation` 是 `generated_tokens >= 256` 的保守代理，不能当作精确语义截断或 EOS 记录。
- loss 是训练日志值，不是 held-out 推理能力。降低 loss、增大 rank、缩小有效更新范数都不自动改善泛化。
- TaRA、LoRA、DoRA 是所采用/复核的已有方法。这里的工作是本地工程实现、派生参数化和受限对照，**不宣称原创这些算法**。
- per-rank L2 balanced 明确称 **TaRA-derived balanced 变体**；不能借用“原论文参数化”标签宣传结果。
- dev 已用于选型，official TEST 也已反复使用；后续差异只能按探索性结果解释，不是假装一次性 untouched test 的确认性结论。

## 2. 时间索引

|日期依据|RUN-ID / comparison family|本轮状态与主要观察|
|---|---|---|
|早期 MVP，确切运行日 unknown|`MVP-R8A16-50` / `TEST32-MVP`|train256、50更新；Base7/32、LoRA15/32|
|早期 formal，精确执行日不由本文补猜|`FORMAL-R8A8-50` / `TEST32-FORMAL`|Vanilla16/32、原参数化 TaRA0/32、balanced8/32；均保留|
|11/02–03；早期无完整 stage 时钟，日期由配置文件元数据辅助定位|`HYB64-*` / `TRAIN-DEV64`|r8/guided split 与25/50更新筛选；完整但多项负结果|
|11/03–04，同上日期限制|`RANK128-*` / `TRAIN-DEV128`|steps64/96/128、rank4/8/16、placement 筛选|
|11/04–06；full 队列有明确时间收据|`CONT512-*` / `TEST1319-FROZEN`|**父 adapter 继续训练**后 full；不是 fresh epoch1 的 A|
|11/07–09；suite 名称和 checkpoint 元数据定位|`LR16-*` / LR×continuous epochs|三档 LR 各连续2epochs；A 是1e-4的 epoch1 snapshot|
|11/10–11；stage 收据|`ABCD-*` / `TRAIN-DEV256-FROZEN`|A105、B104、C77、D63；optional full 明确 skipped|
|11/11；既有诊断报告|`DIAG-ABCD-1111` / norm/dropout/配对诊断|无新训练；发现机制和覆盖缺口，不把假设写成因果|
|11/11夜–12凌晨；真实起止时间收据|`LOWLR-T1/T2` / LR/dropout|LR2e-5；T1 dev100、T2 dev105；不做 full|
|11/14夜–15下午；stage 与补评审计|`MODULE-E/F/G/H` / 目标模块与 DoRA|E104、F99、G103、H96 /256；H保留92条 partial 后安全合并补完|
|11/15 22:17–16 09:29；full stage 收据|`FULL-A/E/G-1115` / `TEST1319-FROZEN`|A525、E516、G512 /1319；完整 paired CI，非等效证明|

## 3. 早期 MVP 与 formal：两套32题 checkpoint 不混写

### RUN-ID：`MVP-R8A16-50`

- **配置/预算**：Qwen3.5-0.8B；train256；r8/alpha16；LR2e-4、dropout.05；50 optimizer steps。1×4有效 batch 下呈现200个训练样本，不能写成“完整1 epoch256题”。另有10-step smoke，其约287.6秒是总训练计时，不是每次运行仅28.8秒。
- **eval scope / family**：`TEST32-MVP`。固定32题 Base7/32（21.875%）、LoRA15/32（46.875%）；cap hits25→4，输出 tokens8085→4224。长度/终止行为明显变化，不能称纯数学推理能力增益。
- **状态**：历史 curated projection 标记 completed，明确不是发布时重测。训练外层计时1439.030秒；Trainer runtime 与外层时间不可互换。早期 merge/reload 的单题链路能加载成功，但答案280对GT160，不能由此声称合并后准确率已复测。
- **证据**：[MVP说明](<../results/MVP_RESULTS.md>)、[训练摘要](<../results/train_mvp_summary.json>)、[Base32摘要](<../results/base_eval_summary.json>)、[LoRA32摘要](<../results/lora_eval_summary.json>)、[merge摘要](<../results/merge_summary.json>)。

### RUN-ID：`FORMAL-R8A8-50`

- **配置/预算**：三方训练均 train256、50更新、r8/alpha8、LR2e-4；formal Vanilla 与前述 alpha16 MVP **不是同一 checkpoint**。calibration 使用 TRAIN 前32；不是32题 TEST 校准。
- **eval scope / family**：`TEST32-FORMAL`，由 formal32 manifest（本地未发布：`outputs/tara/formal_v1/evaluation_threeway_v1/manifest.json`） 固定协议与 artifact。

|Variant|状态|正确/32|Cap hits|训练 loss（各自 summary 的 Trainer 指标）|
|---|---|---:|---:|---:|
|Vanilla r8/alpha8|completed|16|4|0.995283|
|原参数化 TaRA r8|completed，负结果，不冒称“训练失败”|0|32|7.918026|
|balanced TaRA-derived r8|completed，未胜过 Vanilla|8|3|1.036605|

证据：三方评分摘要（本地未发布：`outputs/tara/formal_v1/evaluation_threeway_v1/three_way_summary.json`）、Vanilla训练摘要（本地未发布：`outputs/tara/formal_v1/vanilla/training/train_formal_v1_vanilla_summary.json`）、TaRA训练摘要（本地未发布：`outputs/tara/tara-study-tara/results/train_tara-study-tara_summary.json`）、balanced训练摘要（本地未发布：`outputs/tara/tara-study-tara-balanced/results/train_tara-study-tara-balanced_summary.json`）。后续最早 full 基线为 Base310/1319、formal Vanilla488/1319，见 Base full摘要（本地未发布：`outputs/gsm8k_full_v1/base/summary.json`）、formal LoRA full摘要（本地未发布：`outputs/gsm8k_full_v1/lora/summary.json`）；这不是将32题外推至1319。

**边界**：确切早期执行日和 MVP 发布投影以外的完整运行时钟没有在本文证据中统一补齐，记为 unknown；不以文件mtime冒充精确训练开始时刻。

## 4. 11/02–03：Hybrid / TaRA-derived 初次 TRAIN-dev

**Family：`TRAIN-DEV64`**。以下共有 train256/dev64、r8/alpha8、LR2e-4、dropout.05、historical targets、seed3407；guided rank 不是总 rank。

|稳定 RUN-ID（原 config_hash 前缀）|方法 / guided rank|Optimizer steps|Dev正确/64|状态|原始证据|
|---|---|---:|---:|---|---|
|`HYB64-V-5d6ea0a33759`|Vanilla /0|25|19|completed|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-5d6ea0a33759/config.json`） · dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-5d6ea0a33759/dev_summary.json`）|
|`HYB64-G2-c9504dbbb35f`|Hybrid /2|25|19|completed|config（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g2-s3407-c9504dbbb35f/config.json`） · dev（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g2-s3407-c9504dbbb35f/dev_summary.json`）|
|`HYB64-G4-49aa9b3c0e6b`|Hybrid /4|25|12|completed|config（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g4-s3407-49aa9b3c0e6b/config.json`） · dev（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g4-s3407-49aa9b3c0e6b/dev_summary.json`）|
|`HYB64-G6-be5d8aff8360`|Hybrid /6|25|13|completed|config（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g6-s3407-be5d8aff8360/config.json`） · dev（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g6-s3407-be5d8aff8360/dev_summary.json`）|
|`HYB64-G8-5b66ddc6674a`|TaRA-derived /8|25|9|completed|config（本地未发布：`outputs/peft_experiments/tara-historical-r8-g8-s3407-5b66ddc6674a/config.json`） · dev（本地未发布：`outputs/peft_experiments/tara-historical-r8-g8-s3407-5b66ddc6674a/dev_summary.json`）|
|`HYB64-G2-91f2e7a228ae`|Hybrid /2|50|20|completed|config（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g2-s3407-91f2e7a228ae/config.json`） · dev（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g2-s3407-91f2e7a228ae/dev_summary.json`）|
|`HYB64-G1-a8ae757a8a7f`|Hybrid /1；配置元数据日期11/03|50|26|completed|config（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g1-s3407-a8ae757a8a7f/config.json`） · dev（本地未发布：`outputs/peft_experiments/hybrid-historical-r8-g1-s3407-a8ae757a8a7f/dev_summary.json`）|

**边界**：不能跨25/50更新直接把差异归因 guided rank；不能把 dev64 的26对与后来 dev256 的分数直接排行。多 guided 分量在这轮没有稳定胜出的证据，负结果原样保留。早期 artifact 的具体来源/重参数化版本应沿各 config 的 `artifact_identity` 追溯，不能把所有 `method=tara/hybrid` 统一称为未修改论文方法。

## 5. 11/03–06：Rank/steps、placement 与512/256冻结

### Family：`RANK128`（train256 / TRAIN-dev128，不是 TEST128）

共有 LR2e-4、dropout.05、alpha=rank；这些是固定 steps 预算，不把配置中的默认 epochs 当实际完成 epoch。

|RUN-ID|Rank / placement|更新次数|Dev正确/128|证据|
|---|---|---:|---:|---|
|`RANK128-R8-S64`|r8 historical|64|58|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-6a75a1793e9c/config.json`） · dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-6a75a1793e9c/dev_summary.json`）|
|`RANK128-R8-S96`|r8 historical|96|52|dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-3fd707d87891/dev_summary.json`）|
|`RANK128-R8-S128`|r8 historical|128|60|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-8deaf2e89921/config.json`） · dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-8deaf2e89921/dev_summary.json`）|
|`RANK128-R4-S96`|r4 historical|96|59|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-47bf130df345/config.json`） · dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-47bf130df345/dev_summary.json`）|
|`RANK128-R16-S96`|r16 historical|96|44|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-0a0e2b4ca13a/config.json`） · dev（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-0a0e2b4ca13a/dev_summary.json`）|
|`RANK128-PLACE-ATTN`|r8 attention|96|57|dev（本地未发布：`outputs/peft_experiments/vanilla-attention-r8-g0-s3407-f06ee37b445e/dev_summary.json`）|
|`RANK128-PLACE-MLP`|r8 mlp|96|49|dev（本地未发布：`outputs/peft_experiments/vanilla-mlp-r8-g0-s3407-117d694c1495/dev_summary.json`）|
|`RANK128-PLACE-ALL`|r8 all-linear|96|53|dev（本地未发布：`outputs/peft_experiments/vanilla-all-linear-r8-g0-s3407-8096b1aec51d/dev_summary.json`）|

**边界**：rank更大、steps更多均未表现单调提升；placement名字不能跨代码/manifest版本自动套用为今天的 E/F 定义。另有显式 TEST-screen128 工具与复用检验，不能误写成这张 TRAIN-dev128 表；v3只读检查（本地未发布：`outputs/peft_experiments/_patch_v3/final_v3_report.json`） 明确该次只做既有输出复用、未新跑128推理或 full。

### Family：`CONT512`（承接父 adapter，不是 fresh512一轮）

切换固定 train512/dev256 后，下列训练记录 `training_start=parent_adapter`，新建 optimizer/scheduler，**不恢复旧优化器状态，不是 exact resume**。每次追加1epoch=128更新；设置 no-dev 的 run 不能从 `dev_samples=256` 推断实际已执行 dev。

|RUN-ID / stage_id|父预算 → 本阶段追加预算|训练 LR / rank / alpha|Full正确/1319|证据|
|---|---|---|---:|---|
|`CONT512-R4-1` / `308c8498968d411091743fcd91113a76`|父 train256×96 updates → train512×128 updates|2e-4 /4/4|525|stage（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-cee1ea4d6461/stage.json`） · full（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-cee1ea4d6461/full_verification/summary.json`）|
|`CONT512-R8-1` / `46fb2f5b087a4e3890766a06249f3f00`|父 train256×128 updates → train512×128 updates|2e-4 /8/8|525|stage（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-6f405fb330fd/stage.json`） · full（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-6f405fb330fd/full_verification/summary.json`）|
|`CONT512-R16-1` / `af319b8e7e524242be9ee4df810a1af1`|父 train256×96 updates → train512×128 updates|2e-4 /16/16|547|config（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-6ee9317a9c60/config.json`） · stage（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-6ee9317a9c60/stage.json`） · full（本地未发布：`outputs/peft_experiments/vanilla-historical-r16-g0-s3407-6ee9317a9c60/full_verification/summary.json`）|
|`CONT512-R4-2` / `2cba4fa88c7b45e78b7240f8bdf8150d`|接上R4-1，再追加 train512×128 updates|2e-4 /4/4|491|stage（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-73bebee9e64c/stage.json`） · full（本地未发布：`outputs/peft_experiments/vanilla-historical-r4-g0-s3407-73bebee9e64c/full_verification/summary.json`）|
|`CONT512-R8-2` / `9a23bb67334c413482416b70ba5e9651`|接上R8-1，再追加 train512×128 updates|2e-4 /8/8|476|stage（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-aaba19c52793/stage.json`） · full（本地未发布：`outputs/peft_experiments/vanilla-historical-r8-g0-s3407-aaba19c52793/full_verification/summary.json`）|

首批 r8/r16 full 的明确执行时间为11/04 22:36至11/05 09:25，均退出0，见 串行队列收据（本地未发布：`outputs/peft_experiments/_full_test_20261104_night_v1/queue_result.20261104_223650_968341.json`）。547这条权重链共经历96+128=224更新，但混合了256/512数据预算及优化器重置，不能当成 fresh128 的单变量 rank 对照。继续追加后491/476的负结果保留，不因 loss下降而隐藏。

**重要身份警示**：本节 r4的525、r8的525与后文 A的525只是分数巧合；后文 A来自 fresh r16/LR1e-4 的连续训练 epoch1，和本节 LR2e-4 continuation 的547不等价，不能从547→525推断“本轮模块方案退化”。

## 6. 11/07–09：r16学习率与连续 epoch checkpoint

**Family：`LR16-CONTINUOUS-EPOCHS`**。每个 LR 从原始 base 独立训练；r16/alpha16、historical96、dropout.05、Frozen512/256。**同一个 Trainer 连续2epochs，共256更新**；中途 epoch1 snapshot 是128更新，不是另启动一次训练，也不在两 epoch 间重置 optimizer/scheduler。

|RUN-ID|原生训练 stage_id|Epoch1 full /1319|Epoch2 full /1319|状态 /证据|
|---|---|---:|---:|---|
|`LR16-2e4`|`72d4541fe2ab4c3b92c1220c9e9acfaf`|未见完整摘要|未见完整摘要|训练256更新/2epochs已记录；**不因缺 full 就称训练或评测失败**。见 训练配置（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_2e-4/vanilla-historical-r16-g0-s3407-5cb62481b418/config.json`）|
|`LR16-1e4`|`981f56f45d074dbf9d60b6213cd40c21`|**525（A）**|481|epoch1 snapshot（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/epochs/epoch-1/checkpoint_snapshot.json`） · epoch1 full（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/epochs/epoch-1/full_verification/summary.json`） · epoch2 full（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/full_verification/summary.json`）|
|`LR16-5e5`|`cf75e3d19b204ac7887b4d5932c9081e`|502|510|epoch1 full（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_5e-5/vanilla-historical-r16-g0-s3407-db31facb1630/epochs/epoch-1/full_verification/summary.json`） · epoch2 full（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_5e-5/vanilla-historical-r16-g0-s3407-db31facb1630/full_verification/summary.json`）|

完整checkpoint映射：LR×epoch索引（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/checkpoints.tsv`）。这些 full 状态摘要均记录 completed；本文只整理既有记录，未触发重评。

### 固定复用基线：RUN-ID `A-EPOCH1`

- 原生 model/stage ID：`981f56f45d074dbf9d60b6213cd40c21-epoch-1`；`config_hash=f6eb6f994e255ed0659662091c09fbe86ed74895bccf204f57cd0e088c2023d5`。
- checkpoint摘要（来自既有 provenance，不是本次重扫权重）：`86e1943b4e5202b173513f1560aa4fb024bea79bc69491fffae405b91a831d82`。
- snapshot 明确 `independent_training_stage=false`、`optimizer_reinitialized=false`；**config中的planned epochs2不表示拿epoch2权重当A**。
- A用于后续比较的完整 dev 是 attempt2，105/256；原 attempt1中断prefix不计分。见 A完整dev摘要（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/epochs/epoch-1/dev_runs/rank_tara_20261110_attempt2/summary.json`）。
- 训练loss0.921692与4006.752秒由原训练首128条step日志重建，不是独立epoch进程wall；不能把它与后续run的完整进程wall作直接速度比。

**边界**：epoch1优于epoch2只在本次LR1e-4、固定协议下成立；5e-5反而为502→510。未做多seed，不能概括成“多训必坏”。这些 TEST 已参与观察/筛选，后续声明必须保留重复使用限制。

## 7. 11/10–11：A/B/C/D rank与balanced TaRA-derived对照

**Family：`ABCD-DEV256`**。Frozen512/256、seed3407、LR1e-4、dropout.05、128更新；alpha=rank、scaling1；相同historical96 targets。C/D fresh cap32 preparation 与共享TRAIN前32校准绑定，不直接套用历史r8残差。

|RUN-ID|原生 stage_id|方法 /r/alpha|参数|Dev正确/256|Train loss|状态|
|---|---|---|---:|---:|---:|---|
|`A-EPOCH1`|见上一节|Vanilla /16/16|6,389,760|105|0.921692|复用epoch1|
|`ABCD-B`|`e3b714a6a1784ff7adcfe67040c1f49d`|Vanilla /32/32|12,779,520|104|0.903279|completed|
|`ABCD-C`|`d72cc51b74584b938d2e62f496b02dd7`|balanced TaRA-derived /16/16|6,389,760|77|0.978441|completed，负结果|
|`ABCD-D`|`6a4c778daeb34497a1ac7ede08e50f05`|balanced TaRA-derived /32/32|12,779,520|63|0.999300|completed，负结果|

证据：冻结计划（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/plan.json`）、模型映射（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/models.json`）、机器结果（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/results.json`）、简表与失败/skip（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/summary.md`）。

共享cap32校准完整进程wall2719.403秒，只计算一次，不能隐去或在C/D重复收费。A-C差−28题，B-D差−41题；A-B仅1题，不能称rank32必差。06:00 cutoff后 optional full **skipped**，因此本轮没有C/D完整1319结论。A attempt1中断、attempt2完整的记录保留。

## 8. 11/11：优化几何、有效更新与dropout诊断

**RUN-ID：`DIAG-ABCD-1111`；scope是既有权重/训练日志与2条TRAIN探针，不是新准确率实验。**

证据：公式/执行路径复核（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/formula_review.md`）、优化设置与日志统计（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/fairness_and_optimization.json`）、既有权重诊断元数据（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/weight_stats.json`）、2条TRAIN dropout探针记录（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/dropout_probe.json`）、既有dev配对复核（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/dev_review.md`）。

- balanced 的互逆逐rank缩放保留BA与初始残差抵消，不等于保持后续因子优化几何。复核未发现所查维度、转置、damping、scaling、残差符号的明显代数错误；这不是证明全链路无bug。
- 非零低秩分量配合固定残差，只在eval/no-dropout下保持初始函数；train dropout引入 `sBA(dropout(x)−x)`。既有2样本/128token探针支持这一机制，但不是dev/test，也没有证明它是C/D退化的唯一主因。
- 有效更新必须包含残差：`Δ = Wres_saved + s·BtAt − W0`；不能用单独 `s·BtAt` 的大范数冒充相对原模型的漂移。所有下列norm指标覆盖**同一96个目标矩阵**，不是全模型。
- 日志中grad_norm>1更新数：A0、B1、C51、D100（分母各128）。这是记录到的裁剪阈值以上步数，不能仅由计数断言某一种初始化因果性失败。
- 旧dev分析排除了若干过度简单解释：提取失败A/B/C/D=0/0/0/1；双方均未cap-hit的子集中仍保留主要C/D劣势。并非所有差距都能归因答案格式或256token上限。

**事实缺口**：所查C/D没有同数据同rank、原始与balanced因子真实alignment方向的完整对照；产品保持性、norm或weighted-SVD误差不能替代它。旧的r8单层/全96层诊断也不能冒充这次r16/r32证据。

## 9. 11/11夜–12凌晨：T1/T2低LR与dropout

**Family：`LOWLR-DEV256`**。r16/alpha16、guided16、balanced TaRA-derived；historical96、Frozen512/256、1epoch128更新；复用原cap32，不新校准。T1训练11/11 23:02开始，T2 dev于11/12 03:02完成；以原stage收据为准，不把UTC报告时间误当本地日期。

|RUN-ID / stage_id|LR|Dropout|Dev正确/256|Train loss|grad_norm>1 /128|最终有效Δ/W0（96目标矩阵）|
|---|---:|---:|---:|---:|---:|---:|
|`A-EPOCH1`|1e-4|.05|105|0.921692|0|0.007712513|
|`ABCD-C`（旧对照）|1e-4|.05|77|0.978441|51|0.046733538|
|`LOWLR-T1` / `8f7e20fb6c684ca39ae3fd2037159c3b`|2e-5|.05|100|1.028115|106|0.013234251|
|`LOWLR-T2` / `f35db0287c7e4ec1b7a9211a60828c63`|2e-5|0|105|0.921824|63|0.011845356|

证据：计划与允许范围（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/plan.json`）、原生模型映射（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/models.json`）、机器结果（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/results.json`）、简表（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/SUMMARY.md`）、T1绑定/诊断元数据（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/per_model_metrics/T1.json`）。

**状态/边界**：T1/T2训练与完整dev均completed、退出0；本轮禁止full。T1对旧C：保持p.05，只把LR1e-4→2e-5，+23/256；T2对T1：保持LR2e-5，把p.05→0，+5/256。T1最终Δ较小但clip计数反而更高，不能只靠“更新更接近W0”解释泛化。T2与A同105题不代表逐题相同，更不是统计等效或优于Vanilla的证据。

初始有效Δ/W0约7.2813e-8，而初始低秩组件/W0约0.6791；两者因残差抵消而不同，不能混记。原共享校准wall2719.403秒，本轮额外校准0秒；仍需说明原始预处理成本。

## 10. 11/14–15：模块E/F/G与原生DoRA H

**Family：`MODULE-DEV256`**。Fresh runs、train512/dev256、r16/alpha16、LR1e-4、dropout.05、1epoch128更新；A只复用。实际覆盖由 实测模块inventory（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/inventory.json`） 定义，不按“attention”名字想象 packed QKV 或 DeltaNet 内部切片。

|RUN-ID / stage_id|真实目标定义|目标数|Trainable参数|Dev正确/256|相对A净题数|最终状态|
|---|---|---:|---:|---:|---:|---|
|`A-EPOCH1`|24 full-attention projections +72FFN|96|6,389,760|105|0|历史复用|
|`MODULE-E` / `5370b8b96df24994af5a87d819cd95b3`|full-attention **block**历史子集：24attention +18FFN，非pure attention-core|42|2,408,448|104|−1|completed|
|`MODULE-F` / `fb7f6a1921344dbab1c1d60505d9b69c`|DeltaNet **block**历史子集：54FFN，**零DeltaNet内核投影**|54|3,981,312|99|−6|completed|
|`MODULE-G` / `3d0e646a49374b439db333b22bf0dc2d`|所有24 blocks的gate/up/down；A的FFN子集|72|5,308,416|103|−2|completed|
|`MODULE-H` / `75b70bb341954d3592ef364b88eb87a1`|与A完全相同96目标的原生PEFT DoRA，另含magnitude|96|6,623,232|96|−9|下午补评后completed|

证据：计划（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/plan.json`）、模型映射（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/models.json`）、最终机器结果（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/results.json`）、汇总/原窗口及补评说明（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/SUMMARY.md`）。

**边界**：参数量不同，不是等参数消融。E的“节省62.3%”只指adapter可训练参数，不是全模型RAM或整机推理成本减少62.3%。不能由F99题断言DeltaNet内核不重要，因为F没有适配其内核。未执行的G-down-only fallback不能混进已完成G72的实测结论。

### RUN-ID：`MODULE-H-DEPLOY-REPAIR`（只合并/诊断/补评，不是新训练）

- 原H noon-window未合并dev在12:00截止前仍有进展，保留92条prefix；退出−2来自截止SIGINT，**未见OOM证据，不称卡死**。原prefix 13,835tokens /16,819.384秒，约0.823token/s。
- 原生DoRA未合并路径存在每forward构造dense delta/row norm的重复成本；受控merge探针与实际补评支持其为主要慢因，不能把未单独测得的norm耗时比例编成事实。
- 第一轮同进程merge/reload峰RSS7,539,568,640bytes触发保守内存阈值而拒绝，不是已证实OOM。保留失败stage；一次分进程修复，未放宽阈值。
- safe merge后96层权重公式校验通过；短训练探针greedy IDs相同、logits非bitwise相同，相对误差约1.28e-6。不能承诺任意输入/未来全部token逐位等价。
- 最终H256 = **原92条unmerged prefix +164条merged remainder**，不是全256 merged重跑；96/256通过完整绑定校验。新增164题21,835tokens，2690.934秒；总19510.318秒含慢prefix，不能称“全merged256用时”。
- H比A多233,472个magnitude参数，本轮没有质量收益；不据单seed宣布DoRA普遍劣于LoRA。

证据：收尾诊断（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/FINAL_DIAGNOSIS.md`）、终验审计（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/final_audit.json`）。这一补评当时无1319TEST、无新正式训练；下一节是后来**另行授权**的E/G full，不混算进11/14原窗口。

## 11. 11/15–16：完整A/E/G natural-order1319 TEST

**Family：`FULL-AEG-1115`；只评既有E/G，不训练新模型。** E执行11/15 22:17:05→11/16 03:56:36，G接续03:56:48→09:29:23；均真实退出0。A的既有525只复用，不重新生成。

证据：最终报告（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/FULLTEST_COMPARISON.md`）、机器结果与stage收据（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/results.json`）、full计划（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/plan.json`）。

|RUN-ID|正确/1319|Accuracy|Adapter参数 /相对A减少|Tokens|Cap hits|Generation秒|本轮process wall秒|PeakRSS bytes|
|---|---:|---:|---|---:|---:|---:|---:|---:|
|`A-EPOCH1`|525|39.803%|6,389,760 /0%|178,501|140|18,222.785|unknown|unknown|
|`FULL-E-1115`（复用MODULE-E）|516|39.121%|2,408,448 /62.308%|181,178|161|19,995.376|20,370.439|5,237,784,576|
|`FULL-G-1115`（复用MODULE-G）|512|38.817%|5,308,416 /16.923%|178,499|143|19,256.496|19,954.746|5,240,442,880|

本文另直接读取三者原 full state/summary，核到：`status=completed`、`completed_rows=1319`、summary IDs恰为0…1318、integrity.passed=true；state中的summary文件SHA与当前summary字节一致，state.raw_sha与summary.raw_sha一致。**这是元数据一致性核对，不是本次再次运行评分/评测或重扫权重。** 原报告的严格full校验与前置物理检查范围见机器结果的 `source_coverage`；报告自身不重hash1.7GB base cache。

|模型|完成state|完整summary|本文核对的summary文件SHA256|
|---|---|---|---|
|A|state（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/epochs/epoch-1/full_verification/verification_state.json`）|summary（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/lr_1e-4/vanilla-historical-r16-g0-s3407-12e45d6ce7c6/epochs/epoch-1/full_verification/summary.json`）|`6c8eacb4a0c1104f0905f7bad27e9e180a39fabc1da385b1dc4ccd84a0b0ac09`|
|E|state（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/E/attempt-001/vanilla-custom-r16-g0-s3407-7d5169368a5b/full_verification/verification_state.json`）|summary（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/E/attempt-001/vanilla-custom-r16-g0-s3407-7d5169368a5b/full_verification/summary.json`）|`ca123e4de9ba87bc7021bd11ff44d1ee98e5369245e5e428451f0b4fa80573ae`|
|G|state（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/G/attempt-001/vanilla-custom-r16-g0-s3407-dd6f3a90224d/full_verification/verification_state.json`）|summary（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/G/attempt-001/vanilla-custom-r16-g0-s3407-dd6f3a90224d/full_verification/summary.json`）|`41b3a629a362c21cc85759cc3c59502172404afdb2959bb85511df41f1760c9b`|

### 同题配对及区间：不是两个独立准确率的CI

|候选−A|A独对|候选独对|双方都对|双方都错|净题数|Δ accuracy百分点|Paired95%CI百分点|
|---|---:|---:|---:|---:|---:|---:|---|
|E−A|129|120|396|674|−9|−0.682|[−3.033,+1.668]|
|G−A|79|66|446|728|−13|−0.986|[−2.805,+0.834]|

统计方法为固定seed3407、50,000次paired empirical percentile bootstrap。三项Multinomial(1319；候选独对率、A独对率、其余率)等价地重采样逐题差值；双方都对/都错均贡献0。不是把A和候选当独立样本。

**结论边界**：E以少62.3%的adapter参数得到−0.682pp点估计差，是值得保留的效率trade-off；但本次生成tokens、时间并未比A的历史记录更少，不保证整机加速或RAM同比下降。G少16.9%参数、−0.986pp，轻量价值同样要结合成本。区间都含0，**不能写“证明无损”“统计等效”“已证非劣”**；没有预声明margin，不能事后造阈值。单seed、历史TEST反复使用和多模型/多比较限制必须同时披露。

## 12. 稳定身份与来源版本索引

### 12.1 可复用身份规则

1. 新增记录不改旧RUN-ID；同一checkpoint的dev、full、诊断用同一model ID，另加eval scope / family，不算成新训练。
2. 原生stage_id存在时保留；例如A的epoch1后缀来自真实snapshot元数据，不从目录后缀猜父子。
3. 老run无stage_id时，保留原config_hash与artifact指纹；本文短前缀只用于显示，完整值以原配置为准，不能自行补一个看似真实的UUID。
4. `file_sha256`是证据文件字节版本；原生`config_hash`是其规定的配置身份，两者不可互换。checkpoint SHA在本文只引用历史provenance/收据，不声称本次重新扫描张量。

### 12.2 初版整理时读取的小元数据文件SHA256

以下文件在初版整理时实际存在并只读计算了摘要；发布整理不改动这些历史hash或对应产物，也不归档权重/cache。公开精选统计保留链接；未发布的大型历史报告仅列本地档案路径，须在有权访问的本地档案中查看，不复制raw文本或逐层诊断进本台账。若后续报告被授权重汇总，应追加新版本记录，不悄悄把旧hash解释成新内容。

|证据文件|SHA256（文件字节）|
|---|---|
|[MVP训练](<../results/train_mvp_summary.json>)|`9f9c3c1efbc52a1c2e16015358b5df90eaa0db706e7feda5e87824c2f624c0f8`|
|[MVP Base32](<../results/base_eval_summary.json>)|`050591da293dee39b388325f877ba6f45fb8fd69063e723c2ffb5bf86164b895`|
|[MVP LoRA32](<../results/lora_eval_summary.json>)|`ba2a49c0dd98d40d2bbd36c8986e0329716e18a68c9ca9318eb36c0471f28b3d`|
|formal32 manifest（本地未发布：`outputs/tara/formal_v1/evaluation_threeway_v1/manifest.json`）|`f642f7c1eda0e2c0e4cac86abf737d5779921934afbe7b2712055210459b46c7`|
|formal32三方结果（本地未发布：`outputs/tara/formal_v1/evaluation_threeway_v1/three_way_summary.json`）|`1e7da5460f5ea511874f9d5b028ebaa6d9d3f371dbbc6e6450e85c5c6c57f3e3`|
|冻结512/256配置（本地未发布：`outputs/peft_experiments/_sampling_audit_512_256_seed3407_v1/training_config.json`）|`e969f63f1ee0bffa4225f27a045240d03491bd8db6300c28bf002a60f3a8edb1`|
|11/04 full队列收据（本地未发布：`outputs/peft_experiments/_full_test_20261104_night_v1/queue_result.20261104_223650_968341.json`）|`ee7e9b52bc582c40a782c708f08ca2dcc8fba869842ff7420ec2bd7c3c8937b8`|
|LR×epoch映射（本地未发布：`outputs/peft_experiments/lr_r16_2ep_20261107_v1/checkpoints.tsv`）|`cb964fbd5ed867391d8a79164e0f0f2b33d3fb827c6a7722dd26b13fce5a43cf`|
|ABCD机器结果（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/results.json`）|`47676d0ea640ebffbfe442d05e363a664c3e7f2ab84e2c9d901756fadca8cee5`|
|既有norm诊断元数据（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/weight_stats.json`）|`70c8c93149374fa79e7e2a7ade6acf89915b0954508a80c9df974d12a1eb809b`|
|既有dropout探针元数据（本地未发布：`outputs/peft_experiments/rank_tara_20261110_v1/diagnosis_20261111_v1/dropout_probe.json`）|`bb94f26022fcc78344a6abd5213d14763e7b462e5729aad3f7cd33901b95acf9`|
|T1/T2机器结果（本地未发布：`outputs/peft_experiments/tara_low_lr_20261111_v1/results.json`）|`2f8b3e1c1aa65d759e9cc86fb3153f5ce423e28cae0e8bb1848bdc9598f1d954`|
|模块inventory（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/inventory.json`）|`b6350be6a6e594020fbf99cf8f1f4e4c25f3272100c75358655036c1feca103d`|
|模块最终机器结果（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/results.json`）|`5572a74b869a8ec84f6e3b92fb39e9232400fc0f08afbc7e8b77b045937dcef4`|
|H下午终验（本地未发布：`outputs/peft_experiments/module_peft_20261114_v1/afternoon_20261115_v1/final_audit.json`）|`82f8dc70adb79876a5851783101d5d52866852a1af6ed945e57fa344bf44d4d8`|
|A/E/G full机器结果（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/results.json`）|`1d3c5feccc0060ac94dbbe151b78d4fd9916feedc42835b417d91e92b45ce2fd`|
|A/E/G full报告（本地未发布：`outputs/peft_experiments/module_fulltest_20261115_v1/FULLTEST_COMPARISON.md`）|`88298dcc3272f075e43f441c8289258edef86e8aef16dcdc5e9c3b80db5e6295`|

## 13. 失败、partial与事实缺口清单

|事项|已知状态|不能追加的推断|
|---|---|---|
|早期formal TaRA 0/32|训练与评测completed，但任务分数差|不能改成“没有训练成功所以不计入”|
|A dev attempt1|中断prefix保留；后用完整attempt2|不能按prefix估计正式准确率，也不能把attempt2当新训练|
|ABCD optional full|cutoff后skipped|不能补写C/D full分数或称已验证full性能|
|LR2e-4 epoch1/2 full|本次未见完整summary；训练完成记录存在|不等同失败，不猜分数或耗时|
|H首轮同进程merge/reload|保守内存门限拒绝；失败stage保留|不是已证OOM，不可删失败只留后续成功|
|H noon dev|92题prefix、deadline SIGINT−2；下午获授权补完|不能把原prefix当完整dev；不能把混合引擎耗时称全merged测速|
|早期执行时钟|部分仅配置mtime/发布投影|精确训练开始日、完整历史wall仍unknown|
|跨run真实微batch顺序|既有公平性审计标记未逐microbatch记录|同seed/采样manifest不等于已证明每一步执行完全相同|
|C/D真实alignment因果|缺同rank原始/平衡因子完整方向对照|不能用norm或产品保持性填补|
|重复TEST与单seed|多个family已复用officialTEST；无多seed方差|不能宣称确认性SOTA、无损、统计等效或普适算法优劣|

## 14. 新一轮追加模板（复制后填真实证据；不触发任何计算）

下面是字段模板，不是已有run；占位路径不是可点击证据。只填写已经存在、已读到的来源；未完成保留pending，无法核对写unknown。

```yaml
RUN-ID: <稳定且不复用的人类检索键>
recorded_at: <ISO8601 +08:00>
run_started_at: <来源时间或unknown；不要用目录mtime冒充>
run_finished_at: <来源时间或unknown>
comparison_family: <训练起点/数据/预算/协议可比的family>
model_id: <原stage_id或有证据的内容身份；不是MLflow run ID>
training_stage_id: <连续snapshot可共享同一训练stage>
parent_model_id: <明确父身份或null；不可按名字猜>
training_start: <fresh_base / parent_adapter / continuous_epoch_snapshot>
optimizer_state: <new / same_continuous_optimizer / restored_with_evidence / unknown>
configuration:
  method_and_variant: <Vanilla / 明确命名的TaRA-derived / nativeDoRA等>
  rank_alpha_dropout_lr: <真实值>
  target_definition_and_count: <来自实际inventory，不用含混简称>
  trainable_parameters: <含DoRA magnitude；给metadata来源>
  train_ids_hash_and_count: <例如512；有序身份>
  calibration_ids_hash_and_count: <无则0；不要与TEST混用>
  actual_updates_epochs: <计划值与实测值分开>
evaluation:
  scope: <TRAIN-dev / TEST-subset / natural-order TEST1319 / probe-only>
  ordered_ids_count_and_hash: <完整身份>
  protocol_manifest_sha256: <同协议才能配对>
  status: <pending / partial / failed / skipped / completed / verified>
  correct_total: <仅完整严格校验后填；否则null>
  raw_summary_state_paths: <分别列本地真实路径>
  raw_content_file_summary_hashes: <区别内容hash和文件字节hash>
  paired_baseline: <稳定model_id，不只写A>
  effect_and_ci: <方法/seed/reps/family；未算写unknown>
cost:
  train_generation_seconds: <各自计时口径>
  process_wall_seconds: <真实stage；是否含前次attempt必须说明>
  peak_rss_bytes: <采样范围/进程树/历史缺口>
failures_and_recovery: <保留原partial/失败；补跑是否获授权>
source_index:
  - <已存在metadata路径 + 文件SHA256 + 读取时间>
conclusion: <只描述已验证的点估计/成本trade-off>
limits: <单seed/选型dev/重复TEST/多比较/非等参数等>
unknowns: <明确列未读到或没有保存的证据>
```

低成本维护原则：每family保留一张紧凑表、一段边界、一个证据索引；细节留在原metadata，不复制长raw或tensor。新的失败/partial也是记录，不因后续成功而覆盖历史。本台账中的研究建议本身不构成启动训练/评测或上传实验数据的授权。当前文档与代码发布依据另行人工授权，由发布负责人审阅后执行；本文不声称已经commit或push。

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
<!-- END ATTENTION_FFN_20261116_V1 -->
