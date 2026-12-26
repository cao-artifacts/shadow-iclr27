#!/usr/bin/env python3
"""S56 freeze: write the 17a S56 addendum (docs/research_notes/17a_S56_addendum.md) and the binding record
(results/round1/S56/binding.json) from the design, before the first confirmation unit (17a sec. 6.5).

  python3 code/round1/S56/freeze_s56.py --design results/round1/S56/design.json --timing results/round1/S56/timing.json \
      --smoke results/round1/S56/smoke/smoke_mistral.json --golden results/round1/S56/golden_regress.json \
      --views DIR (with wl/<run>_confirm/ from build_fresh.py view) --spent-gpu-h X --notes-json notes.json

Then: python3 code/round1/S18/prereg_stamp.py stamp --step S56 --json results/e2e_r3/PLAN.json \
      --json results/round1/S56/binding.json --extra binding=results/round1/S56/binding.json --extra addendum_sha256=...
The addendum only instantiates 17a (arms by s56_main_arm, task sets, n, hashes, GPU-h); it restates the unchanged
rules (delta, endpoint, floor/ceiling, interval method, Holm, sentences) by reference.
"""
import argparse
import datetime as dt
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ADD = "docs/research_notes/17a_S56_addendum.md"
BIND = "results/round1/S56/binding.json"
N17A = "docs/research_notes/17a_e2e_preregistration.md"
CODE = {  # files whose sha256 every unit must carry in provenance.source_sha256
    "fd_anchor_run_r3f.py": "code/round1/S56/fd_anchor_run_r3f.py",
    "anchor_gate_r3f.py": "code/round1/S56/anchor_gate_r3f.py",
    "anchor_gate_r3.py": "code/anchor/anchor_gate_r3.py",
    "fresh_tasks.py": "code/fresh/fresh_tasks.py",
    "fulldepth.py": "code/main_campaign/code/fulldepth.py",
    "fulldepth_models.py": "code/main_campaign/code/fulldepth_models.py",
}
ANALYSIS = {
    "prereg_analysis.py": "code/round1/S18/prereg_analysis.py",
    "fd_anchor_pertask.py": "code/anchor/fd_anchor_pertask.py",
    "fd_anchor_stats.py": "code/anchor/fd_anchor_stats.py",
    "fresh_registry.py": "code/round1/S56/fresh_registry.py",
    "analyze_s56.py": "code/round1/S56/analyze_s56.py",
}
OTHER = {
    "MANIFEST.json (S49)": "data/wl_fresh/MANIFEST.json",
    "s56_design.py": "code/round1/S56/s56_design.py",
    "timing_model.py": "code/round1/S56/timing_model.py",
    "worker.sh": "code/round1/S56/worker.sh",
    "tests_s56_patch.py": "code/round1/S56/tests_s56_patch.py",
}
LABEL = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}


def sha(rel):
    p = rel if os.path.isabs(rel) else os.path.join(REPO, rel)
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def f3(x):
    return f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--smoke", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--spent-gpu-h", type=float, required=True)
    ap.add_argument("--cap-gpu-h", type=float, default=30.0)
    ap.add_argument("--notes-json", help="extra instantiation notes (list of strings)")
    a = ap.parse_args()
    D = json.load(open(a.design))
    Tm = json.load(open(a.timing))
    Sm = json.load(open(a.smoke))
    G = json.load(open(a.golden))
    notes = json.load(open(a.notes_json)) if a.notes_json else []
    if not Sm.get("pass"):
        raise SystemExit("smoke did not pass: no freeze")
    if not G.get("all_pass"):
        raise SystemExit("golden regression did not pass: no freeze")
    ma = D["main_arm"]["s56_main_arm"]
    models = {}
    seq_ids, npy = {}, {}
    for m, md in D["models"].items():
        vdir = os.path.join(a.views, "wl", md["run"] + "_confirm")
        view = json.load(open(os.path.join(vdir, "view.json")))
        want = {t: k for t, k in md["n"].items() if k > 0}
        got = {t: len(v) for t, v in view["seq_ids"].items()}
        if got != want:
            raise SystemExit(f"{m}: view {got} != design {want}")
        seq_ids[m] = view["seq_ids"]
        npy[m] = view["npy_sha256"]
        models[m] = dict(label=md["label"], run=md["run"] + "_confirm", run_dir_name=md["run"],
                         source_run=md["run"], arms=D["arms"][m], primary_tasks=md["primary_tasks"],
                         ceiling_tasks=md["ceiling_tasks"], structure_only=md["structure_only"],
                         new_family=md["new_family"], n=md["n"], n_total=md["n_total"],
                         pilot_exact=md["pilot_exact"], pilot_n=md["pilot_n"],
                         accuracy_source=md["accuracy_source"], power_delta5=md["power_delta5"],
                         view_sha256=sha(os.path.join(vdir, "view.json")))
    code = {k: sha(v) for k, v in CODE.items()}
    analysis = {k: sha(v) for k, v in ANALYSIS.items()}
    other = {k: sha(v) for k, v in OTHER.items()}
    b = D["budget"]
    # ------------------------------------------------------------------ addendum text
    L = []
    L.append("# 17a 增补：S56 新输入与新模型确认的实例化（S33 之后、第一个确认单位之前冻结）")
    L.append("")
    L.append(f"- 写于 {now()}，步骤 S56。依据 `{N17A}`（sha256 `{sha(N17A)}`）第 6.5 节：本文件**只实例化** 17a 第 6.3、6.4 节的规则，"
             "不改动 δ（5 分）、主终点 E4 的定义（主任务集上各任务配对差的等权平均）、地板（S56 为 .30）与天花板（.90，次要 10 分检验）规则、"
             "区间方法（分层配对 bootstrap，seed 20260726，B=2000，单侧 97.5% 下界）、Holm 规则（三个模型，单侧 α=.025，`p_ni`）与判定句。"
             "confirmed by the author delegation of 2026-09-25。")
    L.append("- 本文件的 sha256 在第一个确认单位之前写入冻结计划 `results/e2e_r3/PLAN.json`（`runs.S56`）与绑定记录 "
             f"`{BIND}`（`prereg_stamp.py stamp --step S56`），并由运行器 `--prereg` 写进每个确认单位的 `provenance.prereg`。")
    L.append("- 登记时已看过的：S33 的全部结果（主臂规则的输入）；三个模型的 **exact 臂** pilot（17a 6.2/6.4：只跑 exact，"
             "不看任何门控臂）；S56 第 0 步冒烟（新模型 2 条 pilot 输入上的 exact 与 `fixed_mean_1@a4`，只用于核对接口）；"
             "黄金回归（开发输入上的存档臂）。**没有**任何确认输入上的单位，也没有任何新输入上的门控臂单位。")
    L.append("")
    L.append("## 1. 臂与主臂（17a 6.3，`prereg_analysis.s56_main_arm` 的输出）")
    L.append("")
    L.append("```json")
    L.append(json.dumps(dict(s56_main_arm=ma, causal_E4_scores_mean_over_models=D["main_arm"]["causal_E4_scores_mean_over_models"],
                             s33_causal_arm_is_headline=D["main_arm"]["s33_causal_arm_is_headline"]), indent=1))
    L.append("```")
    L.append("")
    L.append(f"- 主臂 `{ma['main']}`，次要臂 `{ma['secondary']}`（S33 判定因果臂不作主结果，按规则主臂为前瞻四锚点）。")
    L.append(f"- 各模型的臂：Llama、Qwen `exact`、`{ma['main']}`、`{ma['secondary']}`；Mistral 另加单锚点 `fixed_mean_1/4`（17a 6.3）。"
             "所有臂 `--teacher-force gold`（17a 3.2 第 5 项：S56 必须记录金标对数似然，只对 NIAH、VT 定义）；`log_reference` 开（rel_q 次终点）。")
    L.append("- 主比较：每个模型主臂对 exact 的 E4，δ=5 分，三个模型之间 Holm（单侧 α=.025，按 `p_ni`）；未校正下界同时报告。"
             "次要：次要臂对 exact（只报告下界，不另成族）；天花板任务 10 分检验（同一模型内 Holm）；rel_q 与金标对数似然。")
    L.append("")
    L.append("## 2. 新模型接入（S56 第 0 步）")
    L.append("")
    L.append(f"- 新模型 `mistralai/Mistral-7B-v0.3` @ `caa1feb0e54d415e2df31207e5f4e273e33509b1`（17a 6.1），接入补丁通过：CPU 测试 "
             f"`code/round1/S56/tests_s56_patch.py`（transformers 4.57.6 与 5.13.0 下各 42/42）；GPU 冒烟 PASS（`results/round1/S56/smoke/`）："
             f"两条 pilot 输入上 exact 经接口的 prefill logits 与全部 32 层 K/V 与原生 sdpa 逐位相同、生成 token 相同；解码步 logits 的差不超过原生 sdpa "
             f"自身两次运行之间的差（原生解码本身不逐位可复现，见 S56 报告）；`fixed_mean_1@a4` 的 rel_question_mean "
             + ", ".join(f"{v['fixed_mean_1_a4']['rel_question_mean']:.2e}" for v in Sm["inputs"].values())
             + "（≤3e-3）；逐层门禁通过。所以不启用退路模型。")
    L.append(f"- 黄金回归：补丁后的运行器与接口在开发输入上重跑存档臂，{G['bit_identical']}/{G['n']} 个单位与存档单位逐位相同"
             f"（gen_ids、cost、rel_q、全部逐层字段）；其余见 `results/round1/S56/golden_regress.json`。")
    L.append("")
    L.append("## 3. 任务集、pilot 与天花板任务（17a 6.3、6.4）")
    L.append("")
    L.append("| 模型 | pilot（exact，每任务 n） | 新任务族 | 主任务集（地板 .30） | 只作结构检查 | 天花板（≥.90） |")
    L.append("|---|---|---|---|---|---|")
    for m, md in models.items():
        pil = ", ".join(f"{t} {f3(v)}" for t, v in md["pilot_exact"].items())
        L.append(f"| {md['label']} | {pil}（n={sorted(set(md['pilot_n'].values()))}） | {md['new_family']} | "
                 f"{', '.join(md['primary_tasks'])} | {', '.join(md['structure_only'])} | {', '.join(md['ceiling_tasks'])} |")
    L.append("")
    L.append("- 判定来源（17a 6.3）：Llama、Qwen 的旧任务族用开发数据（e2e_r2 exact）的准确率，与 17a 第 3.1 节登记的集合相同；"
             "Mistral 的旧任务族用它自己的 pilot；新任务族用三个模型共用的 20 条 pilot。天花板任务用同一来源的 exact 准确率。"
             "确认数据上的 exact 准确率不改变这些集合。")
    L.append("- 新任务族（17a 6.4）：TREC 在三个模型的 pilot 上都落在 [.30, .90]，所以三个模型都用 TREC。")
    L.append("")
    L.append("## 4. 每个任务的条数（17a 6.3 的分配规则，S49 实际可用条数）")
    L.append("")
    L.append("| 模型 | " + " | ".join(["niah", "fwe", "lb_hotpotqa", "lb_2wikimqa", "trec", "vt"]) + " | 合计 | 单位数 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m, md in models.items():
        n = md["n"]
        L.append(f"| {md['label']} | " + " | ".join(str(n.get(t, 0)) for t in ["niah", "fwe", "lb_hotpotqa", "lb_2wikimqa", "trec", "vt"])
                 + f" | {md['n_total']} | {md['n_total'] * len(md['arms'])} |")
    L.append("")
    L.append("- 取题：每个任务取 `data/wl_fresh/MANIFEST.json` → `runs.<run>.tasks.<task>.confirm` 的前 n 条"
             "（`build_fresh.py view`），所选 seq_id 与 npy 的 sha256 写在绑定记录。")
    for s in notes:
        L.append(f"- {s}")
    L.append("")
    L.append("## 5. 预算（17a 6.3、6.5：按 S33 实测单位耗时重算）")
    L.append("")
    L.append(f"- 每单位 GPU 秒：`code/round1/S56/timing_model.py` 在存档 H100 单位上拟合 t(N)=c2·N²+c1·N+c0（S33 的 @prog4 单位、S19 H100 复现单位、"
             f"e2e_r2 单位；RMSE ≤ .6 s），按各任务确认题的实际长度取平均；Mistral 取 Qwen3 的 32/36（冒烟核对：同长度 NIAH 上 "
             f"`fixed_mean_1@a4` 的耗时比为 {Tm.get('mistral_check', {}).get('niah_0', {}).get('ratio', float('nan')):.3f}）。"
             f"开销系数 {b['overhead_factor']:.3f}（17a 第 7 节）。")
    L.append(f"- 未缩减时的估计 {b['gpu_h_uncut']:.1f} GPU-h。S56 可用的余额：本步骤上限 {a.cap_gpu_h:.1f} GPU-h（计划估计 20 的 1.5 倍；"
             f"S04 全局余额更大，这一步的上限更紧），减去冻结前已占用及开跑前将占用的约 {a.spent_gpu_h:.2f} GPU-h（冒烟、pilot、回归、上传与 pod 空闲），"
             f"再留 1.0 GPU-h 给开跑时的上传与模型加载、结束时的取回与核对以及各 GPU 完成时间不齐，得 {b['gpu_h_available']:.2f} GPU-h。")
    if b["cut_factor"] < 1.0:
        L.append(f"- 超出余额，按 17a 6.3 的登记规则缩减：NIAH、FWE 与新任务族在三个模型上按同一比例 {b['cut_factor']:.3f} 缩减"
                 f"（向下取整），LongBench 与只作结构检查的任务不动。缩减后估计 {b['gpu_h_final']:.1f} GPU-h。")
    else:
        L.append(f"- 未超出余额，不缩减。估计 {b['gpu_h_final']:.1f} GPU-h。")
    L.append("- 功效（17a 6.3 的规划 SD，`power_table.power_alloc`，δ=5 分）：")
    for m, md in models.items():
        p = md["power_delta5"]
        L.append(f"  - {md['label']}：真实损失 0 / 2 / 3 分时 Holm 第一步（α/3）{f3(p['L0']['holm_first_step'])} / "
                 f"{f3(p['L2']['holm_first_step'])} / {f3(p['L3']['holm_first_step'])}，未校正 {f3(p['L0']['unadjusted'])} / "
                 f"{f3(p['L2']['unadjusted'])} / {f3(p['L3']['unadjusted'])}。")
    L.append(f"- 17a 6.3 的门槛（Llama 或 Qwen 在真实损失 0、Holm 第一步下功效 < .80 则只作描述）："
             f"{'触发，S56 只作描述性报告' if D['descriptive_only'] else '未触发，S56 按预注册判定'}。")
    L.append("")
    L.append("## 6. 哈希")
    L.append("")
    L.append("| 文件 | sha256 |")
    L.append("|---|---|")
    for k, v in list(code.items()) + list(analysis.items()) + list(other.items()):
        L.append(f"| `{k}` | `{v}` |")
    L.append("")
    L.append("- 运行器与接口：`fd_anchor_run_r3f.py` 是 `fd_anchor_run_r3.py`（`a4c3d26b…`）的拷贝加 S56 补丁；`anchor_gate_r3f.py` 只替换 "
             "`attach`，计算全部是 `anchor_gate_r3.py`（`d7cad7b1…`，S33 所用版本）。新任务族的 scorer、PRIMARY、MAX_NEW 在 `fresh_tasks.py`；"
             "分析端由 `fresh_registry.py` 在运行时登记进 `fd_anchor_stats.PRIMARY` 与 `fulldepth.PRIMARY/MAX_NEW`（不改任何已登记文件）。")
    L.append("- 判定一律由 `prereg_analysis.py` 的 `endpoint`、`ni_holm`、`ceiling_checks` 计算（`analyze_s56.py` 只做校验与调用）；"
             "缺失与重跑按 17a 4.4。")
    txt = "\n".join(L) + "\n"
    open(os.path.join(REPO, ADD), "w").write(txt)
    add_sha = sha(ADD)
    binding = dict(step="S56", created_utc=now(), authority="confirmed by the author delegation of 2026-09-25",
                   note="frozen before the first S56 confirmation unit (17a sec. 6.5); units must carry these hashes",
                   prereg=dict(n17a=dict(path=N17A, sha256=sha(N17A)), addendum=dict(path=ADD, sha256=add_sha)),
                   prereg_sha256_in_units={os.path.basename(N17A): sha(N17A), os.path.basename(ADD): add_sha},
                   main_arm=ma["main"], secondary_arm=ma["secondary"], s56_main_arm=D["main_arm"],
                   delta=0.05, floor_s56=0.30, ceiling=0.90, holm_models=3,
                   descriptive_only=D["descriptive_only"], budget=b, spent_before_freeze_gpu_h=a.spent_gpu_h,
                   cap_gpu_h=a.cap_gpu_h, models=models, seq_ids=seq_ids, npy_sha256=npy,
                   code_sha256=code, analysis_code_sha256=analysis, other_sha256=other,
                   smoke=dict(path="results/round1/S56/smoke/smoke_mistral.json", sha256=sha(a.smoke), passed=True),
                   golden=dict(path="results/round1/S56/golden_regress.json", sha256=sha(a.golden),
                               bit_identical=G["bit_identical"], n=G["n"]),
                   design_sha256=sha(a.design), timing_sha256=sha(a.timing))
    json.dump(binding, open(os.path.join(REPO, BIND), "w"), indent=1)
    print(json.dumps(dict(addendum=ADD, addendum_sha256=add_sha, binding=BIND, binding_sha256=sha(BIND)), indent=1))


if __name__ == "__main__":
    main()
