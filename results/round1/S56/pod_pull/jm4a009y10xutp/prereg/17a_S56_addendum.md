# 17a 增补：S56 新输入与新模型确认的实例化（S33 之后、第一个确认单位之前冻结）

- 写于 2026-09-25T08:20:06Z，步骤 S56。依据 `docs/research_notes/17a_e2e_preregistration.md`（sha256 `d88a35f2625bcd12660ca00458e139fdfcc8355b78773daf2d5da1e609fed180`）第 6.5 节：本文件**只实例化** 17a 第 6.3、6.4 节的规则，不改动 δ（5 分）、主终点 E4 的定义（主任务集上各任务配对差的等权平均）、地板（S56 为 .30）与天花板（.90，次要 10 分检验）规则、区间方法（分层配对 bootstrap，seed 20260726，B=2000，单侧 97.5% 下界）、Holm 规则（三个模型，单侧 α=.025，`p_ni`）与判定句。confirmed by the author delegation of 2026-09-25。
- 本文件的 sha256 在第一个确认单位之前写入冻结计划 `results/e2e_r3/PLAN.json`（`runs.S56`）与绑定记录 `results/round1/S56/binding.json`（`prereg_stamp.py stamp --step S56`），并由运行器 `--prereg` 写进每个确认单位的 `provenance.prereg`。
- 登记时已看过的：S33 的全部结果（主臂规则的输入）；三个模型的 **exact 臂** pilot（17a 6.2/6.4：只跑 exact，不看任何门控臂）；S56 第 0 步冒烟（新模型 2 条 pilot 输入上的 exact 与 `fixed_mean_1@a4`，只用于核对接口）；黄金回归（开发输入上的存档臂）。**没有**任何确认输入上的单位，也没有任何新输入上的门控臂单位。

## 1. 臂与主臂（17a 6.3，`prereg_analysis.s56_main_arm` 的输出）

```json
{
 "s56_main_arm": {
  "main": "fixed_mean_1/4@a4",
  "secondary": "fixed_mean_1/4@prog4",
  "best_causal": "fixed_mean_1/4@prog4"
 },
 "causal_E4_scores_mean_over_models": {
  "fixed_mean_1/4@prog4": 0.5888196006579627,
  "fixed_mean_1/4@prev4": 0.45885822079667987,
  "fixed_mean_11/32": 0.49587245475113123,
  "fixed_mean_13/64@b8": 0.5229255282605466
 },
 "s33_causal_arm_is_headline": false
}
```

- 主臂 `fixed_mean_1/4@a4`，次要臂 `fixed_mean_1/4@prog4`（S33 判定因果臂不作主结果，按规则主臂为前瞻四锚点）。
- 各模型的臂：Llama、Qwen `exact`、`fixed_mean_1/4@a4`、`fixed_mean_1/4@prog4`；Mistral 另加单锚点 `fixed_mean_1/4`（17a 6.3）。所有臂 `--teacher-force gold`（17a 3.2 第 5 项：S56 必须记录金标对数似然，只对 NIAH、VT 定义）；`log_reference` 开（rel_q 次终点）。
- 主比较：每个模型主臂对 exact 的 E4，δ=5 分，三个模型之间 Holm（单侧 α=.025，按 `p_ni`）；未校正下界同时报告。次要：次要臂对 exact（只报告下界，不另成族）；天花板任务 10 分检验（同一模型内 Holm）；rel_q 与金标对数似然。

## 2. 新模型接入（S56 第 0 步）

- 新模型 `mistralai/Mistral-7B-v0.3` @ `caa1feb0e54d415e2df31207e5f4e273e33509b1`（17a 6.1），接入补丁通过：CPU 测试 `code/round1/S56/tests_s56_patch.py`（transformers 4.57.6 与 5.13.0 下各 42/42）；GPU 冒烟 PASS（`results/round1/S56/smoke/`）：两条 pilot 输入上 exact 经接口的 prefill logits 与全部 32 层 K/V 与原生 sdpa 逐位相同、生成 token 相同；解码步 logits 的差不超过原生 sdpa 自身两次运行之间的差（原生解码本身不逐位可复现，见 S56 报告）；`fixed_mean_1@a4` 的 rel_question_mean 1.59e-03, 1.58e-03（≤3e-3）；逐层门禁通过。所以不启用退路模型。
- 黄金回归：补丁后的运行器与接口在开发输入上重跑存档臂，30/30 个单位与存档单位逐位相同（gen_ids、cost、rel_q、全部逐层字段）；其余见 `results/round1/S56/golden_regress.json`。

## 3. 任务集、pilot 与天花板任务（17a 6.3、6.4）

| 模型 | pilot（exact，每任务 n） | 新任务族 | 主任务集（地板 .30） | 只作结构检查 | 天花板（≥.90） |
|---|---|---|---|---|---|
| Llama-3.2-3B | passage_retrieval_en 0.000, trec 0.600（n=[20]） | trec | fwe, lb_2wikimqa, lb_hotpotqa, niah, trec | vt | niah |
| Qwen3-8B-Base | passage_retrieval_en 0.900, trec 0.650（n=[20]） | trec | fwe, lb_2wikimqa, lb_hotpotqa, niah, trec | vt | fwe, niah |
| Mistral-7B-v0.3 | fwe 0.000, lb_2wikimqa 0.283, lb_hotpotqa 0.438, niah 1.000, passage_retrieval_en 0.000, trec 0.600, vt 0.000（n=[20]） | trec | lb_hotpotqa, niah, trec | fwe, lb_2wikimqa, vt | niah |

- 判定来源（17a 6.3）：Llama、Qwen 的旧任务族用开发数据（e2e_r2 exact）的准确率，与 17a 第 3.1 节登记的集合相同；Mistral 的旧任务族用它自己的 pilot；新任务族用三个模型共用的 20 条 pilot。天花板任务用同一来源的 exact 准确率。确认数据上的 exact 准确率不改变这些集合。
- 新任务族（17a 6.4）：TREC 在三个模型的 pilot 上都落在 [.30, .90]，所以三个模型都用 TREC。

## 4. 每个任务的条数（17a 6.3 的分配规则，S49 实际可用条数）

| 模型 | niah | fwe | lb_hotpotqa | lb_2wikimqa | trec | vt | 合计 | 单位数 |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 210 | 210 | 155 | 134 | 98 | 10 | 817 | 2451 |
| Qwen3-8B-Base | 208 | 208 | 155 | 137 | 100 | 10 | 818 | 2454 |
| Mistral-7B-v0.3 | 125 | 10 | 135 | 10 | 108 | 10 | 398 | 1592 |

- 取题：每个任务取 `data/wl_fresh/MANIFEST.json` → `runs.<run>.tasks.<task>.confirm` 的前 n 条（`build_fresh.py view`），所选 seq_id 与 npy 的 sha256 写在绑定记录。
- 实例化选择 1（地板任务的条数）：17a 6.3 只写了 VT 每模型 10 条作结构检查。Mistral 的 pilot 上还有 FWE（.000）和 2WikiMQA（.283）低于 .30，按同一规则处理：不进主终点，各 10 条只作结构检查；其余条数在主任务之间等分、封顶（S49 分配代码的注水法）。Mistral 的 FWE 为 0，是因为它在 FWE 提示之后第一个 token 就生成换行，运行器按固定的贪心解码协议在换行处停止（pilot 20/20 条都是这样）；不为此改提示或解码。
- 实例化选择 2（新任务族）：17a 6.4 按模型取第一个满足标定的候选。TREC 在三个模型的 pilot 上为 .600/.650/.600，都满足，所以三个模型都用 TREC；passage_retrieval_en 不用（Llama .000、Qwen .900、Mistral .000，只作记录）。
- 实例化选择 3（天花板任务的判定来源）：与主任务集同一来源（Llama、Qwen 旧任务用开发数据，17a 3.3 已登记 Llama {NIAH}、Qwen {FWE, NIAH}；新任务族与 Mistral 用 pilot）。
- 实例化选择 4（缩减只作用于主任务）：17a 6.3 的缩减规则作用于 NIAH、FWE 与新任务族中属于主任务集的那些；Mistral 的 FWE 是结构检查任务，保持 10 条。缩减后各任务 n = floor(比例 × 未缩减 n)。
- 执行方式（不改变任何单位的计算）：每个模型的确认集按任务在冻结顺序中轮流发牌分成 5 份（`code/round1/S56/make_parts.py`，`parts.json` 记 seq_id→份），每张 GPU 跑自己那份输入的全部臂，同一输入的各臂总在同一进程里（配对不跨 GPU 与 GPU 型号）。5 张卡为 4 张 H100 80GB 与 1 张 H200；单位 JSON 的 job 字段记录主机名，主机与 GPU 型号的对应记在 `results/round1/S56/gpu_ledger.json`。一个进程一次只跑一个模型（S56 实测：同一张 H100 上两个进程并行时吞吐为单进程的约 0.9 倍，不用并行）。

## 5. 预算（17a 6.3、6.5：按 S33 实测单位耗时重算）

- 每单位 GPU 秒：`code/round1/S56/timing_model.py` 在存档 H100 单位上拟合 t(N)=c2·N²+c1·N+c0（S33 的 @prog4 单位、S19 H100 复现单位、e2e_r2 单位；RMSE ≤ .6 s），按各任务确认题的实际长度取平均；Mistral 取 Qwen3 的 32/36（冒烟核对：同长度 NIAH 上 `fixed_mean_1@a4` 的耗时比为 0.892）。开销系数 1.195（17a 第 7 节）。
- 未缩减时的估计 32.7 GPU-h。S56 可用的余额：本步骤上限 30.0 GPU-h（计划估计 20 的 1.5 倍；S04 全局余额更大，这一步的上限更紧），减去冻结前已占用及开跑前将占用的约 2.70 GPU-h（冒烟、pilot、回归、上传与 pod 空闲），再留 1.0 GPU-h 给开跑时的上传与模型加载、结束时的取回与核对以及各 GPU 完成时间不齐，得 26.30 GPU-h。
- 超出余额，按 17a 6.3 的登记规则缩减：NIAH、FWE 与新任务族在三个模型上按同一比例 0.741 缩减（向下取整），LongBench 与只作结构检查的任务不动。缩减后估计 26.3 GPU-h。
- 功效（17a 6.3 的规划 SD，`power_table.power_alloc`，δ=5 分）：
  - Llama-3.2-3B：真实损失 0 / 2 / 3 分时 Holm 第一步（α/3）0.939 / 0.487 / 0.206，未校正 0.976 / 0.656 / 0.350。
  - Qwen3-8B-Base：真实损失 0 / 2 / 3 分时 Holm 第一步（α/3）0.980 / 0.608 / 0.269，未校正 0.994 / 0.761 / 0.428。
  - Mistral-7B-v0.3：真实损失 0 / 2 / 3 分时 Holm 第一步（α/3）0.579 / 0.201 / 0.087，未校正 0.737 / 0.343 / 0.178。
- 17a 6.3 的门槛（Llama 或 Qwen 在真实损失 0、Holm 第一步下功效 < .80 则只作描述）：未触发，S56 按预注册判定。

## 6. 哈希

| 文件 | sha256 |
|---|---|
| `fd_anchor_run_r3f.py` | `65ef8c35349a28db8c4e21a972132b497c6b003b7ad9322da7736230e4914110` |
| `anchor_gate_r3f.py` | `fd5246aa86743b4ec148eb5272ac1b9d4e0be70ce79bac840f1d4a4e1add9643` |
| `anchor_gate_r3.py` | `d7cad7b1ae05e69f05dd6401b9c2b11cf726c4e18247704e03fc869c2a69fb1f` |
| `fresh_tasks.py` | `867fa8d032ef043ebf29c0d9c28d4f2d4d8f8ade54e883ed81bc861e2df207ed` |
| `fulldepth.py` | `2e52f0f13ea7a893353c6d15f7f6c9d07edffa31c5a6ced7e5da99d2178a0992` |
| `fulldepth_models.py` | `dabbc95111c2f3c9c906734d14f5c2517083d2aaf1981dcd8d6b7cdfdbb37be7` |
| `prereg_analysis.py` | `714e38e8e65e3dfb540ffd994e3f44993bea02d36d263ebda41c4ae041d76356` |
| `fd_anchor_pertask.py` | `7710967316444147d5719fda06698f08c37bc2399da6578161ba73f991d90fcb` |
| `fd_anchor_stats.py` | `f6f2cf3fe844249c57b10053ede9ecf1ee38bfd4c9ae371dd261f920dc290c12` |
| `fresh_registry.py` | `3e32aa13f8fb0555e8b8e91e00e63d7140c180acf31aa219bf547f65d115fd74` |
| `analyze_s56.py` | `08eff4e82f37543272a290cdd7e2aeffdb385460cf80b75519f1118ed7069025` |
| `MANIFEST.json (S49)` | `65b1d59ed7a6cb578455b283560e2ca0cede7d72377f5dcc61c33c0e448eda54` |
| `s56_design.py` | `c1c39e6fa62f327138a282fc4ddc9141c76a149bf8d8d0f2777d05d2acbd6c11` |
| `timing_model.py` | `99f2a28b4ab38cbe141ee30daf795deb496eee1dc7eb2b7c449c9095d0e4e78d` |
| `worker.sh` | `81fb25d030975ca95f6c4a6afb4344e68146b55ebb0c275fa6b6c51d231d5132` |
| `tests_s56_patch.py` | `a27d78ff1a33068f424caf29d4f4bb055d49e66732556865803fe37a91ff81b2` |

- 运行器与接口：`fd_anchor_run_r3f.py` 是 `fd_anchor_run_r3.py`（`a4c3d26b…`）的拷贝加 S56 补丁；`anchor_gate_r3f.py` 只替换 `attach`，计算全部是 `anchor_gate_r3.py`（`d7cad7b1…`，S33 所用版本）。新任务族的 scorer、PRIMARY、MAX_NEW 在 `fresh_tasks.py`；分析端由 `fresh_registry.py` 在运行时登记进 `fd_anchor_stats.PRIMARY` 与 `fulldepth.PRIMARY/MAX_NEW`（不改任何已登记文件）。
- 判定一律由 `prereg_analysis.py` 的 `endpoint`、`ni_holm`、`ceiling_checks` 计算（`analyze_s56.py` 只做校验与调用）；缺失与重跑按 17a 4.4。
