#!/usr/bin/env python3
"""S18 power / sample-size table for the round-3 end-to-end preregistration (17a).

Everything is recomputed from the S08 output results/round1/S08/pertask_stats.json (per-task SD of
the per-input paired differences arm - exact, n = 40 per task, and the bootstrap bounds of the
existing 200 inputs), from the e2e_r2 unit timings and ledgers (GPU budget), from
results/round1/S18/lb_fresh_counts.json (fresh LongBench items available to S49/S56), and from
fulldepth_stats.hoeffding_interval (why Hoeffding is not used).

Normal approximation (the one the spec's audit used):
  equal-weight task mean over T tasks with n_t inputs per task:  Var = sum_t sd_t^2 / n_t / T^2
  one-sided non-inferiority at level alpha, power 1-beta, true difference -L, margin delta:
      n per task (equal n) = (z_{1-alpha} + z_{1-beta})^2 * sigma_eff^2 / (delta - L)^2,
      sigma_eff^2 = sum_t sd_t^2 / T^2;  infeasible (infinite n) when L >= delta.
  power(n)  = Phi((delta - L) / se(n) - z_{1-alpha}).
A Monte Carlo check resamples the observed per-input differences (true loss = observed, and the
same differences re-centred to true loss 0) and applies the registered stratified percentile
bootstrap (B = 2000); it only checks the normal approximation.

Usage (repo root):  python3 code/round1/S18/power_table.py --out results/round1/S18
Writes power_table.json and power_table.md.  Deterministic (fixed seeds); ~1-2 min CPU.
"""
import argparse, glob, hashlib, json, math, os, sys
from statistics import NormalDist

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

N01 = NormalDist()
ALPHA = 0.025            # one-sided
POWER = 0.80
Z = N01.inv_cdf(1 - ALPHA) + N01.inv_cdf(POWER)
FLOOR = 0.10             # fulldepth_stats.BASELINE_FLOOR: tasks whose exact accuracy is below it leave inference
CEIL = 0.90              # ceiling tasks (secondary per-task margin of 10 points)
PLAN_ARM = "fixed_mean_1/4@a4"
SENS_ARM = "fixed_mean_1/4"
RUNS = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
SPEC_AUDIT = {  # reviews/round1_steps.md S18 method 1 (normal approximation of the audit)
    "fd_llama3b_16k": {"delta5": {"L0": 52, "Lobs": 126, "L3": 320}, "delta3": {"L0": 142}},
    "fd_qwen8b_16k": {"delta5": {"L0": 37, "Lobs": 235, "L3": 235}, "delta3": {"L0": 103}},
}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def n_per_task(sig2, delta, loss):
    if loss >= delta:
        return None
    return int(math.ceil(Z * Z * sig2 / (delta - loss) ** 2 - 1e-12))


def power_equal(sig2, n, delta, loss, alpha=ALPHA):
    se = math.sqrt(sig2 / n)
    return N01.cdf((delta - loss) / se - N01.inv_cdf(1 - alpha))


def se_alloc(sds, ns):
    T = len(sds)
    return math.sqrt(sum(sds[t] ** 2 / ns[t] for t in sds)) / T


def power_alloc(sds, ns, delta, loss, alpha=ALPHA):
    return N01.cdf((delta - loss) / se_alloc(sds, ns) - N01.inv_cdf(1 - alpha))


def planning_sds(ps):
    out = {}
    for run in RUNS:
        r = ps[run]
        ref = r["ref_per_task"]
        tasks = sorted(ref)
        e4 = [t for t in tasks if ref[t] >= FLOOR]
        ceil = [t for t in tasks if ref[t] >= CEIL]
        arm = r["arms"][PLAN_ARM]
        sens = r["arms"][SENS_ARM]
        out[run] = dict(ref_per_task=ref, tasks_all=tasks, tasks_primary=e4, floor_tasks=[t for t in tasks if t not in e4],
                        ceiling_tasks=ceil,
                        sd=dict((t, arm["per_task"][t]["sd"]) for t in tasks),
                        sd_single_anchor=dict((t, sens["per_task"][t]["sd"]) for t in tasks),
                        obs_E5=-arm["total"]["diff"], obs_E4=-arm["floor_sensitivity"]["diff"],
                        n_per_task_existing=arm["per_task"][tasks[0]]["n"],
                        boot=dict(E5=dict(diff=arm["total"]["diff"], lo=arm["total"]["lo"], hi=arm["total"]["hi"],
                                          lb97_5=arm["total"]["lb_one_sided_97_5"], lb95=arm["total"]["lb_one_sided_95"],
                                          se=arm["total"]["se_analytic"]),
                                  E4=dict(diff=arm["floor_sensitivity"]["diff"], lo=arm["floor_sensitivity"]["lo"],
                                          hi=arm["floor_sensitivity"]["hi"],
                                          lb97_5=arm["floor_sensitivity"]["lb_one_sided_97_5"],
                                          lb95=arm["floor_sensitivity"]["lb_one_sided_95"],
                                          se=arm["floor_sensitivity"]["se_analytic"],
                                          dropped=arm["floor_sensitivity"]["dropped"])),
                        per_task=dict((t, dict(diff=arm["per_task"][t]["diff"], lo=arm["per_task"][t]["lo"],
                                               hi=arm["per_task"][t]["hi"])) for t in tasks))
    return out


def sig2_of(sds, tasks):
    return sum(sds[t] ** 2 for t in tasks) / len(tasks) ** 2


def table_power(P):
    rows = []
    for run, p in P.items():
        for ep, tasks, obs in (("E5_all_tasks", p["tasks_all"], p["obs_E5"]),
                               ("E4_no_floor", p["tasks_primary"], p["obs_E4"])):
            s2 = sig2_of(p["sd"], tasks)
            for delta in (0.03, 0.05):
                for lname, L in (("L0", 0.0), ("L2", 0.02), ("Lobs", obs), ("L3", 0.03)):
                    n = n_per_task(s2, delta, L)
                    rows.append(dict(run=run, endpoint=ep, tasks=tasks, sigma_eff=math.sqrt(s2), delta=delta,
                                     true_loss_name=lname, true_loss=L, n_per_task=n,
                                     n_total=None if n is None else n * len(tasks),
                                     power_at_existing_n=power_equal(s2, p["n_per_task_existing"], delta, L)))
    return rows


def audit_compare(rows):
    out = []
    for run, d in SPEC_AUDIT.items():
        for dk, cells in d.items():
            delta = 0.05 if dk == "delta5" else 0.03
            for lname, spec_n in cells.items():
                r = [x for x in rows if x["run"] == run and x["endpoint"] == "E5_all_tasks" and x["delta"] == delta
                     and x["true_loss_name"] == lname][0]
                r3 = [x for x in rows if x["run"] == run and x["endpoint"] == "E5_all_tasks" and x["delta"] == delta
                      and x["true_loss_name"] == "L3"][0] if lname == "L3" else None
                out.append(dict(run=run, delta=delta, loss=lname, spec=spec_n, recomputed=r["n_per_task"],
                                true_loss=r["true_loss"]))
    return out


def existing_bounds(P):
    """Existing 200 inputs: bootstrap (registered method, from S08) vs normal approximation."""
    import fulldepth_stats as FS
    z975 = N01.inv_cdf(0.975)
    out = {}
    for run, p in P.items():
        e = {}
        for ep in ("E5", "E4"):
            b = p["boot"][ep]
            e[ep] = dict(diff=b["diff"], boot_lb97_5=b["lb97_5"], boot_lb95=b["lb95"],
                         normal_lb97_5=b["diff"] - z975 * b["se"], se=b["se"],
                         min_passable_margin_boot97_5=max(0.0, -b["lb97_5"]),
                         min_passable_margin_normal97_5=max(0.0, -(b["diff"] - z975 * b["se"])))
        n = 5 * p["n_per_task_existing"]
        e["hoeffding"] = dict(n=n, radius_alpha05_family1=FS.hoeffding_interval(np.zeros(n), 1)["radius"],
                              radius_per_task_n40=FS.hoeffding_interval(np.zeros(p["n_per_task_existing"]), 1)["radius"],
                              radius_n1000=FS.hoeffding_interval(np.zeros(1000), 1)["radius"],
                              note="fulldepth_stats.hoeffding_interval (two-sided, alpha=.05, differences in [-1,1])")
        out[run] = e
    return out


# ---------------------------------------------------------------- Monte Carlo check (existing design n=40/task)
def mc_check(run_dir, tasks, n_per_task, delta, n_sims=300, seed=1809, center=False):
    import fd_anchor_pertask as T
    units = T.load_units(run_dir, arms=["exact", PLAN_ARM])
    ex, ar = units["exact"], units[PLAN_ARM]
    ids = sorted(set(ex) & set(ar))
    by = {}
    for s in ids:
        if ex[s]["workload"] in tasks:
            by.setdefault(ex[s]["workload"], []).append(ar[s]["score"] - ex[s]["score"])
    by = {t: np.asarray(v) for t, v in by.items()}
    if center:
        by = {t: v - v.mean() for t, v in by.items()}
    rng = np.random.default_rng(seed)
    passes = 0
    for _ in range(n_sims):
        boots = []
        for t in sorted(by):
            d = by[t][rng.integers(0, len(by[t]), size=n_per_task)]
            boots.append(d[rng.integers(0, n_per_task, size=(2000, n_per_task))].mean(axis=1))
        tb = np.mean(np.stack(boots), axis=0)
        if np.percentile(tb, 2.5) > -delta:
            passes += 1
    return passes / n_sims


# ---------------------------------------------------------------- S56 design and budget
def s56_design(P, lbc):
    new_cap = 180            # LongBench trec: 200 items minus the 20-item pilot
    vt_n = 10
    new_sd = max(max(P[r]["sd"][t] for t in P[r]["tasks_primary"]) for r in P)
    designs = {}
    for model, total, base_runs, lb_key in (("Llama-3.2-3B", 1000, ["fd_llama3b_16k"], "llama"),
                                            ("Qwen3-8B-Base", 1000, ["fd_qwen8b_16k"], "qwen"),
                                            ("Mistral-7B-v0.3", 480, list(RUNS), "mistral")):
        caps = {"lb_hotpotqa": lbc["datasets"]["hotpotqa"]["eligible"][lb_key],
                "lb_2wikimqa": lbc["datasets"]["2wikimqa"]["eligible"][lb_key],
                "new_family": new_cap, "niah": 10 ** 9, "fwe": 10 ** 9}
        tasks = ["fwe", "niah", "lb_hotpotqa", "lb_2wikimqa", "new_family"]
        budget = total - vt_n
        ns, left, open_t = {}, budget, list(tasks)
        while open_t:   # water-filling: equal shares, capped tasks take their cap
            share = left // len(open_t)
            capped = [t for t in open_t if caps[t] <= share]
            if not capped:
                for i, t in enumerate(sorted(open_t)):
                    ns[t] = share + (1 if i < left - share * len(open_t) else 0)
                break
            for t in capped:
                ns[t] = caps[t]
                left -= caps[t]
                open_t.remove(t)
        sds = {}
        for t in tasks:
            if t == "new_family":
                sds[t] = new_sd
            else:
                sds[t] = float(np.mean([P[r]["sd"][t] for r in base_runs]))
        pw = {}
        for L in (0.0, 0.02, 0.03):
            pw[f"L{int(round(L * 100))}"] = dict(unadjusted=power_alloc(sds, ns, 0.05, L, ALPHA),
                                                 holm_first_step_3models=power_alloc(sds, ns, 0.05, L, ALPHA / 3))
        designs[model] = dict(n_total=total, vt_structure_only=vt_n, n_per_task=ns, caps=caps, planning_sd=sds,
                              se=se_alloc(sds, ns), power_delta5=pw,
                              sd_source=("e2e_r2 fixed_mean_1/4@a4 per-task SD of paired differences; "
                                         "new family = max over both models' non-floor task SDs (conservative); "
                                         "Mistral = mean of the two models' SDs"))
    return designs


def timings():
    out = {}
    for run in RUNS:
        per = {}
        for f in glob.glob(os.path.join(REPO, "results", "e2e_r2", run, "*.json")):
            if f.endswith("summary.json"):
                continue
            d = json.load(open(f))
            if "timing" in d:
                per.setdefault(d["arm"], []).append(d["timing"]["total_s"])
        out[run] = {a: dict(n=len(v), mean_s=float(np.mean(v))) for a, v in sorted(per.items())}
    led = [json.load(open(os.path.join(REPO, "code", "runpod", f))) for f in ("ledger_e2e_r2a.json", "ledger_e2e_r2b.json")]
    gpu_h = sum(x["gpu_hours"] for x in led)
    compute_s = sum(v["mean_s"] * v["n"] for r in out.values() for v in r.values())
    units = sum(v["n"] for r in out.values() for v in r.values())
    return dict(per_run=out, ledger_gpu_hours=gpu_h, units=units, gpu_s_per_unit_ledger=gpu_h * 3600 / units,
                compute_gpu_h=compute_s / 3600, overhead_factor=gpu_h * 3600 / compute_s)


def budget(tm, designs):
    oh = tm["overhead_factor"]
    a4 = {r: tm["per_run"][r][PLAN_ARM]["mean_s"] for r in RUNS}
    ex = {r: tm["per_run"][r]["exact"]["mean_s"] for r in RUNS}
    one = {r: tm["per_run"][r][SENS_ARM]["mean_s"] for r in RUNS}
    causal_factor = 1.3     # planning assumption for @prog4 relative to @a4 (S33 measures the real value)
    mistral_factor = 32 / 36  # layers relative to Qwen3-8B (same hidden size, heads and KV heads)
    gh = lambda s: s * oh / 3600
    L, Q = "fd_llama3b_16k", "fd_qwen8b_16k"
    items = {}
    items["S32_P0_two_drop_arms"] = gh(2 * 200 * (a4[L] + a4[Q]))
    items["S33_a_b_c"] = gh(200 * (a4[L] + a4[Q]) * (1 + 1 + causal_factor))
    items["S34_center"] = gh(200 * (a4[L] + a4[Q]))
    mis_a4 = a4[Q] * mistral_factor
    mis_ex = ex[Q] * mistral_factor
    mis_one = one[Q] * mistral_factor
    s56 = gh(designs["Llama-3.2-3B"]["n_total"] * (ex[L] + a4[L] * (1 + causal_factor))
             + designs["Qwen3-8B-Base"]["n_total"] * (ex[Q] + a4[Q] * (1 + causal_factor))
             + designs["Mistral-7B-v0.3"]["n_total"] * (mis_ex + mis_a4 * (1 + causal_factor) + mis_one))
    pilot = gh(120 * mis_ex + 20 * (ex[L] + ex[Q]))
    items["S56_confirmation"] = s56
    items["S56_pilot_exact"] = pilot
    items["S56_total_plus_2h_setup"] = s56 + pilot + 2.0
    items["S71_offset"] = gh(80 * 3 * (ex[L] + a4[L] + a4[L] * causal_factor + ex[Q] + a4[Q] + a4[Q] * causal_factor)
                             + 80 * (one[L] + one[Q]))
    plan = {"S32_P0_two_drop_arms": 3.0, "S33_a_b_c": 8.3, "S34_center": 1.4, "S56_total_plus_2h_setup": 24.0,
            "S71_offset": 7.0}
    return dict(assumptions=dict(overhead_factor=oh, causal_factor_vs_a4=causal_factor,
                                 mistral_per_unit_vs_qwen=mistral_factor,
                                 note="compute seconds per unit from e2e_r2 unit timing (log_reference on), "
                                      "times the ledger overhead factor (pod GPU-h / summed unit compute)"),
                estimate_gpu_h=items, plan_or_S04_gpu_h=plan)


def render_md(res):
    L = ["# S18 功效表与样本量（由 S08 输出复算）", "",
         f"- 生成：`code/round1/S18/power_table.py`；输入 `results/round1/S08/pertask_stats.json`（sha256 `{res['inputs']['pertask_stats_sha256'][:16]}…`）、"
         f"`results/round1/S18/lb_fresh_counts.json`、`results/e2e_r2/*/*.json` 的 timing、`code/runpod/ledger_e2e_r2{{a,b}}.json`。",
         f"- 正态近似：单侧 α={ALPHA}，功效 {POWER}，(z_.975+z_.8)² = {Z * Z:.4f}；配对差 SD 取 `{PLAN_ARM}` 对 exact 的逐输入差（每任务 40 条）。",
         "- E5 = 五个任务等权平均（现稿 tab:e2e 的总分口径）；E4 = 剔除 exact 准确率 <.10 的地板任务后的等权平均（17a 主终点；两个模型剔除的都只有 VT）。",
         "- n 为**每任务**条数（各任务等 n）；`—` 表示真实损失 ≥ 边界，任何 n 都达不到 80% 功效。", ""]
    L += ["## 1. 功效表（每任务所需 n；括号内为现有 n=40/任务时的功效）", "",
          "| 模型 | 终点 | σ_eff | 边界 | L=0 | L=2 分 | L=观测值 | L=3 分 |", "|---|---|---|---|---|---|---|---|"]
    for run in RUNS:
        for ep in ("E5_all_tasks", "E4_no_floor"):
            for delta in (0.03, 0.05):
                cells = []
                rs = [r for r in res["power_table"] if r["run"] == run and r["endpoint"] == ep and r["delta"] == delta]
                obs = None
                for ln in ("L0", "L2", "Lobs", "L3"):
                    r = [x for x in rs if x["true_loss_name"] == ln][0]
                    if ln == "Lobs":
                        obs = r["true_loss"]
                    cells.append(("—" if r["n_per_task"] is None else str(r["n_per_task"])) + f" ({r['power_at_existing_n']:.2f})")
                L.append(f"| {RUNS[run]} | {ep.split('_')[0]} | {rs[0]['sigma_eff']:.4f} | {int(delta * 100)} 分 | "
                         + " | ".join(cells[:2]) + f" | {cells[2]}（L={100 * obs:.2f} 分） | {cells[3]} |")
    L += ["", "## 2. 与规格审核值的对照（E5，正态近似）", "", "| 模型 | 边界 | 真实损失 | 规格值 | 复算 |", "|---|---|---|---|---|"]
    for a in res["audit_compare"]:
        L.append(f"| {RUNS[a['run']]} | {int(a['delta'] * 100)} 分 | {a['loss']}（{100 * a['true_loss']:.2f} 分） | {a['spec']} | {a['recomputed']} |")
    L += ["", "差异来自规格审核时对 SE 的取整（Llama L=3：319 对 320；Qwen L=3：230 对 235，规格把观测值 3.02 分也用于 L=3 一列）；结论不变。", ""]
    L += ["## 3. 现有 200 条（每任务 40 条）：下界与最小可通过边界", "",
          "| 模型 | 终点 | Δ | bootstrap 单侧 97.5% 下界（注册方法） | 正态近似下界 | 最小可通过边界（bootstrap） |", "|---|---|---|---|---|---|"]
    for run in RUNS:
        for ep in ("E5", "E4"):
            e = res["existing_bounds"][run][ep]
            L.append(f"| {RUNS[run]} | {ep} | {e['diff']:+.4f} | {e['boot_lb97_5']:+.4f} | {e['normal_lb97_5']:+.4f} | "
                     f"{100 * e['min_passable_margin_boot97_5']:.2f} 分 |")
    h = res["existing_bounds"]["fd_llama3b_16k"]["hoeffding"]
    L += ["", f"Hoeffding（`fulldepth_stats.hoeffding_interval`，双侧 α=.05，单一比较）：n=200 时半宽 {h['radius_alpha05_family1']:.3f}，"
          f"每任务 n=40 时 {h['radius_per_task_n40']:.3f}，n=1000 时 {h['radius_n1000']:.3f}；远大于 5 分边界，所以不用。", ""]
    L += ["## 4. Monte Carlo 核对（现有设计 n=40/任务，E4，δ=5 分，注册的分层百分位 bootstrap，300 次）", "",
          "| 模型 | 真实损失=观测值：正态近似功效 / MC | 真实损失=0：正态近似 / MC |", "|---|---|---|"]
    for run in RUNS:
        m = res["mc_check"][run]
        L.append(f"| {RUNS[run]} | {m['normal_Lobs']:.3f} / {m['mc_Lobs']:.3f} | {m['normal_L0']:.3f} / {m['mc_L0']:.3f} |")
    L += ["", "## 5. S56 的样本量分配（E4 主终点 + 新任务族；VT 每模型 10 条只作结构检查）", "",
          "| 模型 | 总条数 | 每任务 n | 规划 SE | 功效 δ=5：L=0 / 2 / 3 分（未校正；Holm 第一步 α/3） |", "|---|---|---|---|---|"]
    for mname, d in res["s56_design"].items():
        pw = d["power_delta5"]
        L.append(f"| {mname} | {d['n_total']} | " + ", ".join(f"{t} {n}" for t, n in sorted(d["n_per_task"].items()))
                 + f" | {d['se']:.4f} | " + " / ".join(f"{pw[k]['unadjusted']:.2f}" for k in ("L0", "L2", "L3"))
                 + "（" + " / ".join(f"{pw[k]['holm_first_step_3models']:.2f}" for k in ("L0", "L2", "L3")) + "） |")
    L += ["", f"规划 SD：{res['s56_design']['Llama-3.2-3B']['sd_source']}。LongBench 可用条数来自 `lb_fresh_counts.json`（S49 实建为准）。", ""]
    b = res["budget"]
    L += ["## 6. GPU 预算对账", "",
          f"- e2e_r2：{res['timings']['units']} 个单位，账本 {res['timings']['ledger_gpu_hours']:.2f} GPU-h，即每单位 {res['timings']['gpu_s_per_unit_ledger']:.1f} GPU·s（规格的 11.8）；"
          f"单位 timing 合计 {res['timings']['compute_gpu_h']:.2f} GPU-h，开销系数 {res['timings']['overhead_factor']:.3f}。",
          f"- 规划假设：因果 @prog4 臂每单位为 @a4 的 {b['assumptions']['causal_factor_vs_a4']} 倍（S33 实测后由 S56 增补替换）；Mistral 每单位按 Qwen3-8B 的 32/36。", "",
          "| 项 | 估计 GPU-h | 计划 / S04 字段 |", "|---|---|---|"]
    for k, v in b["estimate_gpu_h"].items():
        L.append(f"| {k} | {v:.2f} | {b['plan_or_S04_gpu_h'].get(k, '')} |")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mc-sims", type=int, default=300)
    a = ap.parse_args()
    ps_path = os.path.join(REPO, "results", "round1", "S08", "pertask_stats.json")
    lb_path = os.path.join(REPO, "results", "round1", "S18", "lb_fresh_counts.json")
    ps = json.load(open(ps_path))
    lbc = json.load(open(lb_path))
    P = planning_sds(ps)
    rows = table_power(P)
    mc = {}
    for run, p in P.items():
        s2 = sig2_of(p["sd"], p["tasks_primary"])
        rd = os.path.join(REPO, "results", "e2e_r2", run)
        mc[run] = dict(normal_Lobs=power_equal(s2, 40, 0.05, p["obs_E4"]), normal_L0=power_equal(s2, 40, 0.05, 0.0),
                       mc_Lobs=mc_check(rd, p["tasks_primary"], 40, 0.05, a.mc_sims, 1809, False),
                       mc_L0=mc_check(rd, p["tasks_primary"], 40, 0.05, a.mc_sims, 1810, True))
    designs = s56_design(P, lbc)
    tm = timings()
    res = dict(generated_by="code/round1/S18/power_table.py",
               inputs=dict(pertask_stats=os.path.relpath(ps_path, REPO), pertask_stats_sha256=sha(ps_path),
                           lb_fresh_counts=os.path.relpath(lb_path, REPO), lb_fresh_counts_sha256=sha(lb_path)),
               constants=dict(alpha_one_sided=ALPHA, power=POWER, z_sum_sq=Z * Z, floor=FLOOR, ceiling=CEIL,
                              planning_arm=PLAN_ARM, sensitivity_arm=SENS_ARM),
               planning=P, power_table=rows, audit_compare=audit_compare(rows),
               existing_bounds=existing_bounds(P), mc_check=mc, s56_design=designs, timings=tm,
               budget=budget(tm, designs))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "power_table.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(a.out, "power_table.md"), "w") as f:
        f.write(render_md(res))
    print(render_md(res))


if __name__ == "__main__":
    main()
