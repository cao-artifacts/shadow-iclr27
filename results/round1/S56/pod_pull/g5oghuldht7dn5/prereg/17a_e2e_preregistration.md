# 17a 第三轮端到端预注册（核心）：边界、主终点、任务集、区间方法、样本量与 S32/S33/S34/S56 的臂

- 写于 2026-09-25（UTC），步骤 S18（`reviews/round1_steps.md` S18，按 review2 审核修订版执行）。本文件在**第三轮任何新单位运行之前**冻结；冻结时刻与 sha256 记在 `results/round1/S18/prereg_registration.json` 与 `code/runpod/prereg_r3.json`，也写入 `results/e2e_r3/PLAN.json`。仓库不是 git，文件时间戳不能证明先后，先后关系只以写入冻结计划与账本的 sha256 为准：每个第三轮 GPU 步骤在第一个单位之前用 `python3 code/round1/S18/prereg_stamp.py stamp --step <S> --json <冻结计划> --json <code/runpod 账本>` 写入，`prereg_stamp.py check` 核对（验收 (b)）。
- 授权：作者 2026-09-25 审阅计划后写 "i have reviewed all documents. the budget is good. run all experiments as in round1.md"。`reviews/round1.md` 第 6 节第 8 项的推荐项（边界 5 分、剔除地板任务、每模型一个主比较；漂移变体不进 S56 主终点，只进 S71 或作附加任务）据此采用：**confirmed by the author delegation of 2026-09-25**。本文件中计划未写死、由 S18 在授权下补定的细节（新任务族的候选顺序、新输入的种子、S56 的分配规则、Holm 的 p 值定义等）逐条标 "S18 补定"，作者可以在对应步骤冻结前书面改动，改动须写成带日期的增补并重新登记 sha256。
- 登记者在写本文件时已经看过：第二轮（e2e_r2）的全部结果与 S08 的重分析（`results/round1/S08/`）、第一轮结果。所以第三轮中与 e2e_r2 **同一批 200 条输入**的运行（S32、S33、S34）不是新鲜确认；新鲜确认只有 S56（新题 + 一个没见过的模型）。
- 没有看过：任何第三轮新臂的单位（登记时 `results/e2e_r3/` 下只有 S15 的 `causality_tests.json` 与 S19 的跨 pod 冒烟 `repro_smoke/`；后者只含存档臂 exact、fixed_mean_1/4@a4、fixed_mean_1/4 的复现单位，不是注册的新臂，登记者没有读它们的结果；登记记录列出了登记时的全部文件）、S24/S47 的端到端相关结果、S74 的结果。
- 依据文件（sha256 前 16 位）：`results/round1/S08/pertask_stats.json`（`789997731ae80ba6`）；`docs/research_notes/15_e2e_round2_design.md`（`6680ad936b403607`）；`code/main_campaign/code/fulldepth_stats.py`（`2a160b9c2f08ebc8`）；`code/anchor/fd_anchor_pertask.py`（`7710967316444147`）；`code/anchor/anchor_gate_r3.py`（`312d82e26810174d`）；`code/anchor/fd_anchor_run_r3.py`（`70e5b1a0c3cc257e`）；`code/anchor/anchor_gate.py`（`80b25fcc187c518f`，r2）；`code/anchor/fd_anchor_run.py`（`50d1b854ac3dfcf8`，r2）。注册的分析代码 `code/round1/S18/prereg_analysis.py` 的完整 sha256 见第 4.5 节与登记记录。
- 功效表：`results/round1/S18/power_table.{json,md}`，由 `code/round1/S18/power_table.py` 从 S08 输出复算。

## 1. 历史（如实写）

1. **运行前写下的预期**：研究笔记 15（2026-09-10 20:56 CEST，早于第一个 e2e_r2 单位）的预测 P2 是"4 anchor + 均值余项在 N/8 或 N/4 时，**每个任务**回到 exact 的 3 个百分点以内"。主战役的统计代码 `fulldepth_stats.py` 把非劣界限写成 `MARGIN = 0.03`（Hoeffding 同时界，另有 `BASELINE_FLOOR = 0.10`）。第二轮的 `fd_anchor_stats` 只给描述性 bootstrap 区间，没有做非劣效判定。
2. **实际结果（fixed_mean_1/4@a4 对 exact，每模型 200 条，每任务 40 条）**：
   - 五任务总分（E5，现稿 tab:e2e 的口径）：Llama −.0182 [−.0563, +.0202]，Qwen −.0302 [−.0639, +.0027]。单侧 97.5% 下界（注册方法：分层配对 bootstrap 的 2.5% 分位）为 **−5.6 与 −6.4 分**，所以这些数据只在边界大于 **5.6 与 6.4 分**时才能通过非劣效。规格与审核写的 "−5.8/−6.4" 是正态近似下界（−.0577/−.0637），与 bootstrap 相差不到 0.2 分；本文件与论文用 bootstrap 的数。
   - 去掉地板任务 VT 后（E4，本文件的主终点）：Llama −.0227 [−.0704, +.0252]，Qwen −.0502 [−.0894, −.0125]；最小可通过边界 **7.0 与 8.9 分**。
   - P2 只在 Llama N/4 成立（Qwen N/4：NIAH −15 分、HotpotQA −3.3 分；N/8 两模型总分 −6.2/−14.7 分），见 `docs/planning/decisions_round1.md` 2.5 节。
3. **新边界取 5 分的理由**（S18 在看过上述结果后选定，理由如下；**选定 5 分并不让现有数据通过**：现有数据在 E5 上需要 5.6/6.4 分、在 E4 上需要 7.0/8.9 分）：
   - 二值终点的功效：五个任务中三个是 0/1 终点，逐输入配对差的 SD 在 0 到 .42 之间（Qwen FWE 没有不一致的配对，SD 为 0）。3 分边界只有在真实损失为 0 时才可行（E4 每任务 222/134 条；真实损失 2 分时要 1993/1199 条，3 分时任何 n 都不行），5 分边界在真实损失为 0 时每任务 80/48 条、2 分时 222/134 条（`power_table.md` 第 1 节）。
   - 地板任务的稀释：VT 上 exact 为 .025/.000，两臂的差几乎恒为 0（Qwen 上门控臂反而多答对 2 条，+.05），把它放进等权平均会把任何损失缩小 1/5。去掉 VT 的 E4 更严格：E4 上 5 分大约相当于 E5 上 4 分。
   - 规格说明：若作者坚持 3 分边界，必须改用连续终点（金标对数似然）并先在 S19 的 pod 上跑 20 条 pilot 估计方差；本轮**不采用**（授权取推荐项 5 分）。

## 2. 边界

| 项 | 值 | 说明 |
|---|---|---|
| 主边界 δ | **5 分**（得分尺度 0-1 上 0.05） | 主终点 E4 的非劣效与 S60 的 TOST 都用它 |
| 天花板任务的次要边界 | 10 分（0.10） | 只用于天花板任务的逐任务次要检验（第 3.3 节） |
| 3 分 | 不用 | 只作为历史预期在论文中报告（第 8 节） |

## 3. 终点与任务集

### 3.1 主终点 E4

- 逐输入主指标沿用 `fulldepth.PRIMARY`（`fd_anchor_stats.metric`）：NIAH、VT、FWE 为 `correct`（0/1），HotpotQA、2WikiMQA 为 `partial`（F1）；S56 的新任务族按第 6.4 节登记的 scorer。
- 配对差 = 臂 − 参照臂，按 seq_id 配对，要求 input_sha256 与 workload 相同。
- **主终点 E4** = 主任务集上各任务配对差均值的**等权平均**。
- **地板规则**：参照臂（exact）准确率 < **.10**（`fulldepth_stats.BASELINE_FLOOR`）的任务不进入推断。
- **开发输入（data/wl，S32/S33/S34）的主任务集已经确定**（由 e2e_r2 exact 臂算出，现在冻结，不随第三轮数据改变）：两个模型都是 {FWE, 2WikiMQA, HotpotQA, NIAH}，VT 被剔除（exact .025/.000）。exact 主指标均值（LongBench 为 F1）：Llama FWE .650、2Wiki .314、Hotpot .416、NIAH .975、VT .025；Qwen FWE .975、2Wiki .458、Hotpot .448、NIAH 1.000、VT .000。
- S56 的任务集按第 6.3 节的规则在其增补中冻结（地板为 S56 规格的 .30，用 pilot 或开发数据的 exact 准确率判定，不用确认数据本身）。

### 3.2 次要终点（都不参与主判定）

1. E5：五个任务的等权平均（与现稿 tab:e2e 的总分连续；引用 tab:e2e 已有数字的句子用 E5）。
2. 逐任务配对差与 95% 区间（未校正，另给五任务 Holm 校正的 bootstrap p，S08 口径），二值任务另给精确 McNemar（描述）。
3. 问题行相对误差 rel_q（`rel_question_mean`）的配对差，以及 r3 单位的新字段（`abs_question_mean`、`vrms_question_mean`、`rel_question_p{50,90,99}_mean`）。
4. 生成文本完全相同的比例（描述）。
5. 连续终点（金标答案对数似然）：用 `fd_anchor_run_r3.py --teacher-force gold`（只对 NIAH、VT 定义）。S56 必须开；S33 可选（开启不改变贪心输出与结构记录，见 S15 报告）。**只作次要终点**，不升为主终点（升级须先跑 20 条 pilot，本轮不做）。

### 3.3 天花板任务

- 参照臂准确率 ≥ **.90** 的任务为天花板任务。开发输入：Llama {NIAH}，Qwen {FWE, NIAH}。
- 天花板任务留在 E4 里（NIAH 是最敏感的任务，把它剔除会让主终点失去意义），另外逐任务做 10 分边界的次要非劣效检验，同一模型内的天花板任务之间做 Holm 校正（单侧 α=.025）。

## 4. 区间方法与判定

### 4.1 bootstrap（与 S08 的 `fd_anchor_pertask` 逐位一致）

- 分层配对 bootstrap：每个比较新建一个 `numpy.random.default_rng(20260726)`；任务按 sorted 顺序各抽一次 `rng.integers(0, n_t, (2000, n_t))`；端点为各任务均值的等权平均；百分位用 numpy 默认的线性插值。B = 2000，seed = 20260726。
- 只对终点所含任务抽样：E4 与 E5 各自新建 rng（E4 的抽样与 S08 `floor_sensitivity` 一致）。`tests_prereg_analysis.py` 核对了 E5 与 E4 在 e2e_r2 上与 S08 输出逐位相同。
- 派生量：单侧 97.5% 下界 `lb97_5` = 2.5% 分位（即双侧 95% 区间的下端）；`ci95` = [2.5%, 97.5%]；`ci90` = [5%, 95%]（TOST 用）；`lb98_75` = 1.25% 分位（Holm 第一步用，只作报告）。
- 非劣效 p 值（S18 补定，供 Holm 使用）：`p_ni = (1 + #{b : boot_b ≤ −δ}) / (B + 1)`。未校正判定为 `lb97_5 > −δ`。
- 判定只用注册的种子，不换种子重跑；bootstrap 端点的蒙特卡洛误差约 .001-.0016（S08 `seed_spread`），报告时写明。

### 4.2 为什么不用 Hoeffding

`fulldepth_stats.hoeffding_interval`（配对差 ∈ [−1, 1]，双侧 α=.05，单一比较）在 n=200 时半宽 **.192**，每任务 40 条时 .429，n=1000 时 .086，都远大于 5 分边界，没有检验力。它给的是不依赖分布的保证；这里的配对差有界、输入之间独立，分层 bootstrap 更合适。代价是百分位 bootstrap 在小样本下覆盖率只是近似的（第 7 节 Monte Carlo 核对：n=40/任务时，正态近似功效与注册 bootstrap 的模拟功效相差不超过 .07，方向不一）。

### 4.3 多重比较

- **每个模型只设一个主比较**；跨模型用 Holm（单侧 α = .025，按 `p_ni` 由小到大，第 i 个的门槛为 .025/(m−i+1)，逐步下降，前一个未通过则后面都不通过）。S33 有两个模型（m=2），S56 有三个模型（m=3）。**S56 规格写"单侧 97.5% 下界 ≥ −δ 为通过"，这里以 S18 的 Holm 规则为准**；未校正的下界同时报告。
- 各步骤的次要比较在其步骤内单独成族，族内 Holm（见各节）；描述性的量不做校正，也不据以下结论。
- 跨步骤（S32 与 S33）不合并成族：它们回答不同的问题（余项是否有贡献；因果选择器是否接近 exact）。

### 4.4 缺失与重跑

- 每个注册单位必须 `validation.passed`。失败的单位在同一 pod 上最多重跑两次；仍失败的输入从该比较的**所有臂**中去掉（配对分析要求完整），并报告去掉的 seq_id。任一模型去掉的输入超过 2%（200 条中 >4 条），该比较只作描述，不下判定。
- 不做中途分析与可选停止：一个注册臂的全部单位跑完、取回并核对之后才计算判定。
- 所有判定都由 `code/round1/S18/prereg_analysis.py` 的函数计算（第 4.5 节）；步骤报告须贴出函数输出的 JSON。

### 4.5 注册的分析代码

- `code/round1/S18/prereg_analysis.py`：`endpoint()`（端点与区间）、`ni_holm()`、`ceiling_checks()`、`s32_judgment()`、`s33_judgment()`、`recovered_fraction()`、`s34_rule()`、`s56_main_arm()`、`tost_branch()`（17b）、`s60_best_remainder_trigger()`（17b）、`s71_judgment()`（17c）、`task_sets()`。它调用 S08 的 `fd_anchor_pertask`（`load_units`、`boot_by_task`）。
- 测试 `code/round1/S18/tests_prereg_analysis.py`（36 项，含 e2e_r2 上与 S08 逐位一致的回归）。
- 两个文件与 `fd_anchor_pertask.py` 的 sha256 记在登记记录中。以后若要修 bug，测试必须仍全部通过，新 sha256 须在使用它的 run 的冻结计划（binding）中写明，时间早于该 run 的第一个单位。

## 5. 开发输入上的比较（S32、S33、S34；每模型 200 条，每任务 40 条，与 e2e_r2 单位配对）

共同规则：

- **样本量**：固定为 e2e_r2 的 200 条（E4 为 160 条）。这是配对设计决定的，不是功效计算的结果。以 fixed_mean_1/4@a4 的 SD 规划，E4 在 δ=5 分、真实损失为 0 时功效只有 **.51（Llama）与 .73（Qwen）**，真实损失等于观测值（2.3/5.0 分）时为 .19/.02（Monte Carlo：.26/.05）。所以"对 exact 不确定"是预期中最可能的结果，这时按第 8 节降级措辞。
- **跨 pod 配对门槛**：新单位与 e2e_r2 单位配对之前，S19 的跨 pod 冒烟必须通过（S19 验收 (c)(d)：exact 与 fixed_mean_1/4@a4 各至少 19/20 条 pred 相同，cost_frac 相同，|Δ rel_question_mean| ≤ .002）。不通过时按 S19 的退路排查；若确认为环境漂移或非确定性，参照臂（exact、fixed_mean_1/4@a4、以及需要的 fixed_mean_1/4）在同一 pod 上重跑 200 条，以重跑的单位为参照。这个选择只看 S19 的冒烟，在分析任何新臂之前决定，并写入冻结计划。
- **代码版本**：S32 可以用 r2（`fd_anchor_run.py` `50d1b854…` + `anchor_gate.py` `80b25fcc…`）或 r3（`fd_anchor_run_r3.py` + `anchor_gate_r3.py`，S15 已证明旧臂在 r3 下逐位不变）；用 r3 时先在冒烟子集上确认 fixed_mean_1/4@a4 的 gen_text 与 e2e_r2 相同（S32 规格）。S33、S34 必须用 r3。实际使用的文件 sha256 写入冻结计划与每个单位的 provenance。
- 成本核对：每个单位的 cost_frac 与 S09 `code/tools/cost_ledger.py` 的闭式相差 ≤1e-4（S32 验收）；下表是按两份输入的实际长度平均的闭式值（S18 用 `keypair_prefill_frac` 算，S32/S33 以 S09 的逐单位核对为准）。

### 5.1 S32：丢弃对照（判读规则在开跑前登记，S32 规格 review2 补充）

| 臂 | 优先级 | 触发 | 闭式 cost_frac（Llama / Qwen） |
|---|---|---|---|
| (1) `fixed_drop_1/4@a4`（同 m） | P0 | 无条件 | .3774 / .3773 |
| (2) `fixed_drop_71/256@a4`（与 fixed_mean_1/4@a4 同 MAC，eq:app_cost_ours） | P0 | 无条件 | .4046 / .4045 |
| (2′) `fixed_drop_17/64@a4`（同 key-pair 成本） | P1 | (1) 与 (2) 的判读类别在任一模型上不同，或投稿后为完整起见 | .3929 / .3928 |
| (3) `fixed_drop_1/4`（单锚点同 m） | P1 | 投稿后（补齐 m=N/4 的 2×2） | .2840 / .2839 |
| (4) `fixed_drop_71/256`（单锚点同 MAC） | P2 | 可选 | .3112 / .3111 |

参照：e2e_r2 的 `fixed_mean_1/4@a4`（.3931/.3930）、`fixed_mean_1/4`、`exact`。

- **主对比**：每个模型 Δ = `fixed_mean_1/4@a4` − `fixed_drop_71/256@a4`（同 MAC），E4，双侧 95% 区间。按模型分别判读，不做跨模型校正（"两个模型都为正"是交集判定，不需要校正；"任一模型为负"按模型写，句中点名模型）。
- **次要对比**：同 m，Δ = `fixed_mean_1/4@a4` − `fixed_drop_1/4@a4`。
- **描述**：Δ(drop − exact)、分任务区间与单侧下界、rel_q 配对差、生成文本相同比例、E5；(3) 跑过后报告交互 (a4 − a1) × (mean − drop) 的 bootstrap 区间（`fd_anchor_pertask.interaction_2x2`，E4 与 E5 都报）；同一张表放入已有的 1/8 档（mean − drop：Llama +.007 [−.043, +.056]，Qwen −.013 [−.045, +.017]，E5）。S34 的居中臂作为 4-anchor 行的第三个余项水平放进同表（描述）。
- **判读（`prereg_analysis.s32_judgment`，每条都用主对比的 E4 区间）**：
  - R1 两个模型都为正且不含 0：摘要与引言可以写余项在同算力下提高任务分，句中必须注明 'at equal arithmetic cost'。
  - R2 恰有一个模型为正且不含 0、另一个含 0：只在 §7 按模型分别写，摘要不写。
  - R3 两个模型都含 0：用 S32 的退路句加口径：`At $m = N/4$ the task-score recovery comes from the four-row selection; the zero-order remainder lowers the question-row error but does not raise the task score at equal arithmetic cost.`（S51 按模型分别表述，不写 "visible at the smaller budgets" 一类只对 Llama 单锚点成立的话。）
  - R4 任一模型为负且不含 0：写 `Spending the remainder's arithmetic on more exact keys scores higher on {model}.`，并由 S51 收窄摘要与引言中凡是暗示均值状态提高任务分的句子。R4 与 R2 可以同时成立（一正一负）。
  - R5 某模型同 m 为正（不含 0）而同 MAC 含 0：加 `The mean state carries information that the selected keys miss, but at equal cost more exact keys do as well.`
  - R6 交互区间含 0：不写 selector 与余项存在交互。
  - E5 与 E4 的判读类别不同时：论文用 E4 的类别，并在 App F 同时给出 E5 的数。

### 5.2 S33：严格因果选择器（主比较在此）

| 臂 | 角色 | 闭式 cost_frac（Llama / Qwen） |
|---|---|---|
| (c) `fixed_mean_1/4@prog4`：块内 progressive，子块 [0,10)、[10,21)、[21,31)、[31,32)，每个子块用不晚于其首行的 anchor | **主臂**（严格因果，QK 行数与 @a4 相同） | .3931 / .3930（与 @a4 同账） |
| (a) `fixed_mean_11/32`：单锚点，同成本 | 次要 | .3931 / .3930 |
| (b) `fixed_mean_1/4@prev4`：块首一行加上一块的第 31、21、10 行（`PREV_SETS[4] = [0, −1, −11, −22]`，只对 j < s_b 打分；S33 规格写的偏移 −32 由 S15 换成块首 0，因为零阶余项本来就要在块首倾斜） | 次要 | .3931 / .3930 |
| (d) `fixed_mean_13/64@b8`：block=8、每块单锚点 | 条件（见下） | .3917 / .3917 |

复用 e2e_r2 的 `exact`、`fixed_mean_1/4`（单锚点，本身严格因果，.2997/.2995）、`fixed_mean_1/4@a4`（前瞻）。上 pod 的门槛是 S33 的 0a/0b（token 级前缀不变性），0b 不过不开跑主臂。

- **主比较（每模型一个）**：`fixed_mean_1/4@prog4` 对 `exact`，E4，非劣效边界 δ=5 分，两个模型之间 Holm（`ni_holm`，单侧 α=.025）。
- **关键次要比较**：`fixed_mean_1/4@prog4` 对 `fixed_mean_1/4@a4`，E4，每模型单侧 97.5% 下界 > −δ（两个模型都要通过，交集判定，不校正）。
- **其余次要比较**：(a)、(b) 各自对 exact 的 E4 非劣效，同一模型内两者 Holm。天花板任务的 10 分次要检验（第 3.3 节）对主臂做。
- **描述**：每个臂的 E5、分任务、rel_q、每块选择次数与余项构建次数（cost_pairs 不计这两项）、生成文本相同比例；前瞻 @a4 对 exact 的比较是已知数据（第 1 节），只作对照。
- **判读（`s33_judgment`，交 S51 落地）**：
  - 因果臂作主结果：关键次要比较在两个模型上都通过，并且主臂的 NIAH 准确率在两个模型上都**不**比 @a4 更接近单锚点（操作定义：|NIAH_prog − NIAH_a1| < |NIAH_prog − NIAH_a4| 即"接近单锚点"）。此时正文以因果臂为主结果，前瞻臂降为消融。
  - 否则：写明端到端的恢复依赖块内前瞻，把方法限定为 chunked prefill。句子用 S33 的退路句 `A strictly causal selector that reads only rows already seen recovers $X$ of the $Y$-point single-anchor loss; the rest of the gain requires looking ahead within the 32-query prefill block, so the four-anchor selector applies to chunked prefill of a prompt that is available in full.`；Y = exact − 单锚点（E5，与 tab:e2e 的 12.3/21.2 一致），X = 主臂 − 单锚点（E5），由 `recovered_fraction()` 计算，另在 App F 给 E4 的对应值。
  - 对 exact 的主比较：Holm 通过的模型写 "meets the preregistered margin of 5 points"；未通过的模型按第 8 节降级。
- **(d) 的触发**：主比较在至少一个模型上未通过，并且 `s04_budget_schedule.py --spent` 显示余额足够（(d) 约 5 GPU-h）。(d) 是探索性的，只作描述（对 exact 的 E4 区间与下界），不进入任何校正族，不能替代主臂。

### 5.3 S34：k̄_O 居中余项（软门控，P2）

- 臂：`fixed_mean_1/4_ctr@a4`（cost_frac 与 @a4 同，.3931/.3930；S15 的直接掩码求和实现，T_d < 1e-6 时退回 k̄）。1-anchor 居中臂不跑。
- 门控（S34 规格，review2）：若 S24 显示两个模型在 m=1/4 上 k̄_O − k̄ 的 CI 都在 0 以下，或 S33 上 pod 时 S24 还没完成，就跑；S24 已完成且在 1/4 上没有改进，本步骤记 N/A。
- 判定（`s34_rule`）：rel_q 配对差（居中 − @a4）的 95% 区间上端 < 0，**并且** E4 上居中 − @a4 的单侧 97.5% 下界 > −δ，才由 S64 在表 2 加一行；否则作为负结果或旁证写入 App F（退路句见 S34 规格）。未经作者决定，不替换头条臂。只作描述，不进入任何校正族。
- 若 S34 在 S73 之前上 pod，App F 须说明它用的是 r2 的 T 写法（S15 报告第 5 节）。

## 6. 新输入与新模型上的确认（S56）

### 6.1 模型

- 新模型：**`mistralai/Mistral-7B-v0.3` @ `caa1feb0e54d415e2df31207e5f4e273e33509b1`**（S18 查询 HF API 所得，Apache-2.0，非 gated；config：32 层、32 个 query head、8 个 KV head、head_dim 128、`sliding_window: null`、max_position_embeddings 32768、rope_theta 1e6、`model_type: mistral`）。tokenizer 用同一 revision（tokenizer.json sha256 `e553af6fff7d7ad7…`）。
- 接入：S56 第 0 步把 `anchor_gate(_r3).attach` 的 model_type 白名单放开到 `mistral`，滑窗判据改为看 `use_sliding_window` 或各层实际类型；冒烟按 S56 规格（2 条输入：exact 经接口与 sdpa 逐位一致；`fixed_mean_1@a4` 相对 exact 的 rel ≤3e-3；逐层门禁通过）。
- 退路（S18 补定，按 S56 规格"退回同家族的新模型"）：冒烟不过时改用 **`unsloth/Meta-Llama-3.1-8B` @ `e9a141a2091ea561b96483212645a2a05e6f99fc`**（Llama 家族，32 层、8 个 KV head、head_dim 128、无滑窗；meta-llama 原仓库为 manual gated，用 unsloth 镜像，与 Llama-3.2-3B 的来源一致），并在文中写明它与发现所用的模型同家族、作为"没见过的模型"说服力较弱。

### 6.2 输入（交 S49；S18 补定的参数）

- 合成任务（NIAH、FWE、VT）：`build_synthetic` 显式传入 **seed = 20260925**（data/wl 用的是 20260726）；干扰书**不换**（沿用 FILLER_BOOKS 的前三本，与 data/wl 相同，这样"新题"不与"新文本"混在一起；代价是 filler 文本不新）。零重叠核对（needle、VT 值、FWE 词集与 data/wl 不重合）时，发生冲突的题按下标顺延到下一个不冲突的下标，冲突数与顺延记录写入 manifest。
- LongBench（HotpotQA、2WikiMQA）：从 `data/sources/longbench` 中排除两个模型 `meta_lb.json` 中 lb_id 的并集（Hotpot 用掉 40、2Wiki 用掉 41），按原规则（LB_PROMPT、≥4096 token、中间截断到 seq_len−512−BOS）按文件顺序**全部**取用。S18 用固定 tokenizer 预数（`results/round1/S18/lb_fresh_counts.json`）：Hotpot 160 条新题中合格 155（三个模型相同），2Wiki 159 条中合格 134（Llama）/137（Qwen）/142（Mistral）。S49 实建的条数为准。
- 新任务族：第 6.4 节。
- pilot 题：Mistral 上每个旧任务族取前 20 条新题做 exact pilot，这些题不进入 Mistral 的确认集；新任务族在三个模型上共用同一批 20 条 pilot 题，这 20 条不进入任何模型的确认集。
- 漂移变体（多问题、问题中途改换 target）**不构建进 S56 的主终点**（验收 (f)）；若 S49 作为附加任务构建，每模型不超过 40 条，单独报告。改变这一点须作者书面同意并写 17a 增补说明理由。

### 6.3 臂、主臂、任务集与样本量

- 臂：`exact`、`fixed_mean_1/4@a4`（前瞻）、S33 的最优因果臂；`fixed_mean_1/4`（单锚点）只在新模型上跑。
- **主臂规则（`s56_main_arm`，S33 完成后应用）**：若 S33 判定"因果臂作主结果"（第 5.2 节），S56 主臂 = `fixed_mean_1/4@prog4`，次要臂 = `fixed_mean_1/4@a4`；否则主臂 = `fixed_mean_1/4@a4`，次要臂 = S33 的最优因果臂。最优因果臂 = S33 已跑的因果臂 {@prog4、@prev4、11/32、(d) 若跑} 中，两个模型 E4 分数平均最高者；并列时取 @prog4 优先的注册顺序。
- **主比较**：每个模型（Llama、Qwen 用新题，Mistral 用新题）主臂对 exact，E4，δ=5 分，三个模型之间 Holm（单侧 α=.025）。次要：次要臂对 exact（同一模型内不另成族，只报告下界）；天花板任务 10 分检验；rel_q 与金标对数似然两个次终点。
- **任务集（S56 地板 .30，S56 规格）**：Llama、Qwen 的旧任务族用开发数据的 exact 准确率判定——两模型都是 {FWE, NIAH, HotpotQA, 2WikiMQA} 进入，VT 被剔除（Llama 2Wiki .314 刚过 .30，照规则进入）；Mistral 的旧任务族用 pilot 的 exact 准确率判定（≥ .30 进入）；新任务族用第 6.4 节的标定。确认数据上的 exact 准确率不改变任务集。
- **样本量（S18 补定的分配规则）**：Llama、Qwen 各 **1000 条**（S04：预算允许每模型 n=1000），Mistral **480 条**（S56 规格）。VT 每模型 10 条，只作结构检查，不进终点（Mistral 的 pilot 若显示 VT ≥ .30，VT 按主任务分配）。其余条数在主任务之间"等分、封顶"：LongBench 两个任务取全部合格新题（封顶 200），新任务族封顶 180（200 − 20 pilot），剩余等分给 NIAH 与 FWE。按预数：Llama NIAH 260、FWE 261、Hotpot 155、2Wiki 134、新任务族 180；Qwen 259、259、155、137、180；Mistral 各 94。
- **功效（规划 SD：e2e_r2 @a4 的逐任务 SD；新任务族取两个模型非地板任务 SD 的最大值 .423；Mistral 取两个模型的平均）**，δ=5 分：真实损失 0 / 2 / 3 分时，Llama .99 / .64 / .29，Qwen 1.00 / .78 / .39，Mistral .88 / .40 / .17（Holm 第一步 α/3 的保守值；未校正为 1.00/.79/.45、1.00/.89/.56、.95/.58/.30）。**真实损失接近开发输入上的观测值时（Qwen E4 5.0 分），任何 n 都通不过 5 分边界**；这正是预注册要记录的风险。
- **预算对账**：见第 7 节。若 S33 实测的因果臂单位耗时使 S56 超出 S04 余额，S56 增补按同一比例缩减 NIAH、FWE 与新任务族的条数（LongBench 不动）；若缩减后 Llama 或 Qwen 在真实损失 0、Holm 第一步下的功效 < .80，S56 只做描述性报告（分任务 CI、下界、最小可通过边界），不宣称非劣效（S18 负结果与退路）。

### 6.4 新任务族（S18 补定）

- 选择标准（S18 规格与 review2 补充）：能力与现有五个任务不同；20 条 pilot 上 exact 准确率在 **[.30, .90]**；不以考验块内 query 漂移为选择理由。
- **有序候选**（取第一个在三个模型上都满足标定的）：
  1. LongBench **TREC**（`THUDM/LongBench` 的 `trec`，200 条；长上下文中的大量少样本示例上的问题类型分类，考的是从分散在整个上下文中的示例归纳映射，不同于检索、聚合、变量追踪与多跳问答）。提示用 LongBench 官方模板（`Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}`），截断规则同 LongBench 任务；MAX_NEW = 64（LongBench 设置）；主指标 `correct` = 生成文本第一行中出现的类别名集合恰为 {gold}（即 LongBench `classification_score` = 1），`partial` = `classification_score`。
  2. LongBench **passage_retrieval_en**（200 条；判断摘要出自 30 段中的哪一段）；`correct` = 第一行中第一个 "Paragraph k" 的 k 等于 gold；MAX_NEW = 32。
- 标定只跑 exact 臂（不看任何门控臂），pilot 题固定为该数据文件顺序中合格的前 20 条。
- 某模型上候选 1 不满足而候选 2 满足：该模型用候选 2（任务集按模型登记在 S56 增补）。两个都不满足的模型：新任务族不进该模型的主终点，只作描述；这不阻塞 S56。
- 外部数据的下载、sha256 与许可登记由 S49 完成（`data/sources/sources.json`）；scorer 与单元测试由 S49 交付，其 sha256 写入 S56 增补。

### 6.5 S56 增补（S33 之后、S56 第一个单位之前冻结）

文件 `docs/research_notes/17a_S56_addendum.md`，由 S56 写，引用本文件的 sha256，内容只能是本节规则的实例化：主臂与次要臂（按 `s56_main_arm` 的输出）；每个模型的任务集与 pilot 数；每个任务的 n（按 S49 实际条数与第 6.3 节的分配规则）；S49 manifest 的 sha256；新任务族 scorer 与 PRIMARY/MAX_NEW 登记的 sha256；分析代码（`prereg_analysis.py`、`fd_anchor_pertask.py`）的 sha256；按 S33 实测单位耗时重算的 GPU-h。**不得改动** δ、主终点定义、地板与天花板规则、区间方法、Holm 规则与判定句。其 sha256 写入 S56 的冻结计划与账本，时间早于第一个单位。

- S56 的判定句（S56 规格）：通过 `On fresh inputs and on a model not used during development, the [headline] representation at $m = N/4$ meets the preregistered non-inferiority margin of $\delta$ points (paired $\Delta = x$, one-sided lower bound $l$).`；不通过 `On fresh inputs, the [headline] representation did not meet the preregistered margin of $\delta$ points on [model] (paired $\Delta = x$, 95\% CI $[a, b]$).`，并把正文的端到端表述降为 'within a few points of exact attention on the development tasks'。分任务 CI 一律报告，不对单个任务做非劣效判定（天花板任务的 10 分检验只作次要）。

## 7. 预算对账（`power_table.md` 第 6 节）

- e2e_r2：3200 个单位，账本 10.51 GPU-h，即每单位 **11.8 GPU·s**（规格的数）；单位 timing 合计 8.79 GPU-h，开销系数 1.195。门控臂每单位（纯计算）：Llama @a4 7.7 s、Qwen 13.2 s；exact .43/.78 s。
- 按此估计（因果 @prog4 暂按 @a4 的 1.3 倍，Mistral 按 Qwen 的 32/36）：S32 P0 两臂 2.8 GPU-h（计划 3.0）；S33 (a)(b)(c) 4.6（计划 8.3，含 0b 与余量）；S34 1.4（计划 1.4）；S56 确认 22.5 + pilot 0.04 + 下载与冒烟约 2 = **24.6**（S04：n=1000 约 24，计入批准上限的"另计"项）；S71 4.5（计划 7）。全部在 S04 的硬上限 129.5 GPU-h 之内；开 pod 前按 S04 先跑 `s04_budget_schedule.py --spent`。
- Monte Carlo 核对（`power_table.md` 第 4 节）：n=40/任务、E4、δ=5 时，正态近似功效与注册 bootstrap 的模拟功效为 Llama .19/.26（真实损失=观测值）、.51/.53（=0），Qwen .02/.05、.73/.67。

## 8. 论文如何表述（交 S31/S51/S61/S64）

### 8.1 现有 200 条数据（验收 (d)：三项同时给出，不宣称非劣效）

建议句（e2e.tex 局限段或 App F，替换 S08 第 4 节第 1 条的"事后"句；数字来自 `results/round1/S08/pertask_stats.json`，由 `power_table.json` 的 `existing_bounds` 复述）：

`Before these runs we expected every task to stay within three points of exact attention. The one-sided 97.5\% lower bounds of the paired difference in the task-averaged score are $-5.6$ points on Llama-3.2-3B and $-6.4$ points on Qwen3-8B-Base, so these data would pass a non-inferiority test only with margins above 5.6 and 6.4 points (7.0 and 8.9 points without VT, on which exact attention scores .025 and .000); we do not claim non-inferiority. For the runs reported below we fixed a margin of 5 points, the endpoint and the analysis in advance (\cref{app:e2e_details}).`

- 注意：S08 第 4 节的候选句用的是单侧 95% 下界（−5.1/−5.9 分）。17a 注册的是单侧 97.5%（等于 tab:e2e 中 95% 区间的下端），全文只用一种，建议用 97.5%。
- 最后一句只在 S32/S33 的结果进入正文时加上。

### 8.2 方法描述（e2e.tex，由 S51 在落地 S32/S33 时加入；App F 给细节）

`The margin (5 points on the task-averaged score), the endpoint (the equal-weight average over the tasks on which exact attention scores at least .10, which excludes VT), the arms and the analysis (paired bootstrap stratified by task, 2000 draws, one-sided 97.5\% lower bound, Holm across the two models) were registered before the first new run; the registration and its SHA-256 are in the supplementary material.`

### 8.3 降级规则（S18 负结果与退路）

- 预算撑不起 5 分边界所需的样本量（第 6.3 节的功效门槛）：第三轮只做描述性报告（分任务 CI、下界、最小可通过边界），不宣称非劣效。
- 5 分边界 inconclusive（主比较在某模型上未通过）：写作降级（S51、S61），**摘要不再用 near-exact**，端到端表述为 'within a few points of exact attention on the development tasks'，并给出下界。
- 作者若坚持 3 分边界：必须改用连续终点并先跑 20 条 pilot，本文件第 2 节须写增补。

## 9. 增补与偏离

- 本文件冻结后的任何改动都写成带日期的增补文件（不改本文件），说明理由，重新登记 sha256，时间早于受影响的第一个单位；已经跑过的单位不能用增补重新判读。
- 17b（S35、S60 的基线臂）与 17c（S71 的问题偏移）是独立文件，各自登记。
- 执行中任何偏离（例如 pod 故障导致只跑了一个模型）在步骤报告与论文 App F 中写明。
