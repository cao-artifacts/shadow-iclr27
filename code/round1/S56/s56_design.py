#!/usr/bin/env python3
"""S56 design: instantiate the registered rules of 17a sec. 6.3-6.5 (no new rule) and write the numbers the S56
addendum freezes.

  python3 code/round1/S56/s56_design.py --pilot results/e2e_fresh/pilot --timing results/round1/S56/timing.json \
      --budget-gpu-h X --out results/round1/S56/design.json --alloc-dir results/round1/S56/alloc

Steps (each one a rule of 17a, cited in the output):
  1. main / secondary arm: prereg_analysis.s56_main_arm(s33_judgment, causal E4 scores) from the S33 units
     (17a 6.3); causal E4 score = equal-weight mean over the development primary tasks of the arm's task means,
     averaged over the two models.
  2. new task family per model (17a 6.4): exact accuracy on the 20 shared pilot items (never gated arms);
     the first candidate (trec, then passage_retrieval_en) with accuracy in [.30, .90] on that model; none = the
     family leaves that model's primary endpoint (n = 0, descriptive pilot only).
  3. primary task set per model with the S56 floor .30 (17a 6.3): Llama/Qwen old tasks from the development
     exact accuracies (registered: {fwe, lb_2wikimqa, lb_hotpotqa, niah}, VT out); Mistral old tasks from its
     pilot exact accuracies; plus the calibrated new family.  Ceiling tasks (exact >= .90; 17a 3.3) from the same
     sources.  Confirmation-data accuracies never change these sets.
  4. n per task (17a 6.3 allocation, S49 allocation code instantiated on the actual confirm counts): VT (or any
     old task below the floor) 10 items for structure only; LongBench all confirm items (cap 200); new family
     cap 180 (actual confirm count); rest: Llama/Qwen NIAH/FWE halves, Mistral equal shares capped.
  5. budget (17a 6.3/6.5): GPU-h = sum over units of the per-unit seconds of timing_model.py (curves t(N) fitted on
     the archived H100 units, S33 for @prog4; Mistral = Qwen3 x 32/36, checked on the S56 smoke) evaluated at the
     lengths of each task's confirm items, x overhead factor (17a sec. 7: e2e_r2 ledger / unit compute = 1.195)
     / 3600, compared with the GPU-h available to S56.  If over: NIAH, FWE and the new family are
     cut by the same factor on every model (LongBench and structure-only items unchanged).
  6. power (17a 6.3, power_table.power_alloc with the registered planning SDs): if after a cut Llama or Qwen has
     power < .80 at true loss 0 and Holm first step (alpha/3), S56 is descriptive only.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
import fresh_registry  # noqa: E402

fresh_registry.register()
import fd_anchor_pertask as T  # noqa: E402
import prereg_analysis as P  # noqa: E402
import power_table as PT  # noqa: E402

RUNS = {"llama": "fd_llama3b_16k_fresh", "qwen": "fd_qwen8b_16k_fresh", "mistral": "fd_mistral7b_16k_fresh"}
LABEL = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}
DEV = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
TOTAL = {"llama": 1000, "qwen": 1000, "mistral": 480}
OLD = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]
NEW = ["trec", "passage_retrieval_en"]
FLOOR = P.FLOOR_S56          # .30
CEIL = P.CEIL                # .90
CAL = (0.30, 0.90)
NEW_CAP, LB_CAP, STRUCT_N = 180, 200, 10
OVERHEAD = 1.1952143397972699   # 17a sec. 7 (power_table.json timings.overhead_factor)
CAUSAL = ["fixed_mean_1/4@prog4", "fixed_mean_1/4@prev4", "fixed_mean_11/32", "fixed_mean_13/64@b8"]


def arm_task_means(run_dir, arm, tasks):
    u = P.load_arm(run_dir, arm)
    by = {}
    for r in u.values():
        by.setdefault(r["workload"], []).append(r["score"])
    return {t: float(np.mean(by[t])) for t in tasks}


def main_arm():
    s33 = json.load(open(os.path.join(REPO, "results", "round1", "S33", "s33_analysis.json")))
    totals = {}
    detail = {}
    for arm in CAUSAL:
        per_model = {}
        for m, run in DEV.items():
            tasks = P.PRIMARY_TASKS_DEV[run]
            tm = arm_task_means(os.path.join(REPO, "results", "e2e_r3", run), arm, tasks)
            per_model[LABEL[m]] = float(np.mean([tm[t] for t in tasks]))
        detail[arm] = per_model
        totals[arm] = float(np.mean(list(per_model.values())))
    out = P.s56_main_arm(s33["s33_judgment"], totals)
    return dict(s56_main_arm=out, causal_E4_scores_mean_over_models=totals, causal_E4_scores=detail,
                s33_causal_arm_is_headline=s33["s33_judgment"]["causal_arm_is_headline"])


def pilot_acc(pilot_dir, run):
    d = os.path.join(pilot_dir, run + "_pilot")
    units = P.load_arm(d, "exact")
    acc, n = {}, {}
    for r in units.values():
        acc.setdefault(r["workload"], []).append(r["score"])
    return {t: float(np.mean(v)) for t, v in sorted(acc.items())}, {t: len(v) for t, v in sorted(acc.items())}


def dev_acc(run):
    units = P.load_arm(os.path.join(REPO, "results", "e2e_r2", run), "exact")
    acc = {}
    for r in units.values():
        acc.setdefault(r["workload"], []).append(r["score"])
    return {t: float(np.mean(v)) for t, v in sorted(acc.items())}


def allocate(man, m, primary, struct, new_family):
    avail = {t: v["n_confirm"] for t, v in man["runs"][RUNS[m]]["tasks"].items()}
    n = {t: STRUCT_N for t in struct}
    if m in DEV:
        n["lb_hotpotqa"] = min(avail["lb_hotpotqa"], LB_CAP)
        n["lb_2wikimqa"] = min(avail["lb_2wikimqa"], LB_CAP)
        if new_family:
            n[new_family] = min(avail[new_family], NEW_CAP)
        rem = TOTAL[m] - sum(n.values())
        n["niah"] = rem // 2
        n["fwe"] = rem - n["niah"]
    else:
        main = [t for t in ["niah", "fwe", "lb_hotpotqa", "lb_2wikimqa", "vt"] if t in primary]
        if new_family:
            main.append(new_family)
        caps = {t: min(avail[t], NEW_CAP if t in NEW else LB_CAP if t.startswith("lb_") else 10 ** 9) for t in main}
        budget = TOTAL[m] - sum(n.values())
        share = {t: 0 for t in main}
        left, open_ = budget, list(main)
        while left > 0 and open_:          # S49 allocation(): equal shares, capped tasks keep their cap
            q, r = divmod(left, len(open_))
            for i, t in enumerate(list(open_)):
                share[t] += min(q + (1 if i < r else 0), caps[t] - share[t])
            left = budget - sum(share.values())
            open_ = [t for t in open_ if share[t] < caps[t]]
            if q == 0 and r == 0:
                break
        n.update(share)
    for t, k in n.items():
        if k > avail[t]:
            raise ValueError(f"{m}/{t}: {k} > {avail[t]} available")
    return n, avail


def gpu_h(n, sec, overhead=OVERHEAD, arms=None):
    """sec[m][arm][task] = fitted H100 seconds per unit (timing_model.py)."""
    s = 0.0
    for m, nt in n.items():
        for t, k in nt.items():
            s += k * sum(sec[m][a][t] for a in arms[m])
    return s * overhead / 3600.0


def power(m, n, primary, sds_reg):
    sds = {}
    for t in primary:
        key = "new_family" if t in NEW else t
        sds[t] = sds_reg[key]
    ns = {t: n[t] for t in primary}
    return dict(L0=dict(unadjusted=PT.power_alloc(sds, ns, 0.05, 0.0, P.ALPHA_NI),
                        holm_first_step=PT.power_alloc(sds, ns, 0.05, 0.0, P.ALPHA_NI / 3)),
                L2=dict(unadjusted=PT.power_alloc(sds, ns, 0.05, 0.02, P.ALPHA_NI),
                        holm_first_step=PT.power_alloc(sds, ns, 0.05, 0.02, P.ALPHA_NI / 3)),
                L3=dict(unadjusted=PT.power_alloc(sds, ns, 0.05, 0.03, P.ALPHA_NI),
                        holm_first_step=PT.power_alloc(sds, ns, 0.05, 0.03, P.ALPHA_NI / 3)),
                planning_sd=sds, se=PT.se_alloc(sds, ns))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True, help="dir with <run>_pilot/ unit dirs (exact only)")
    ap.add_argument("--timing", required=True, help="JSON: {model: {arm: seconds per unit}} + notes")
    ap.add_argument("--budget-gpu-h", type=float, required=True, help="GPU-h available for the confirmation units")
    ap.add_argument("--overhead", type=float, default=OVERHEAD)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alloc-dir", required=True)
    a = ap.parse_args()
    man = json.load(open(os.path.join(REPO, "data", "wl_fresh", "MANIFEST.json")))
    reg = json.load(open(os.path.join(REPO, "results", "round1", "S18", "power_table.json")))["s56_design"]
    tim = json.load(open(a.timing))
    sec = tim["seconds_per_unit"]
    arm_info = main_arm()
    main_a, sec_a = arm_info["s56_main_arm"]["main"], arm_info["s56_main_arm"]["secondary"]
    arms = {m: ["exact", main_a, sec_a] + (["fixed_mean_1/4"] if m == "mistral" else []) for m in RUNS}

    design = dict(step="S56", rules="17a sec. 6.3-6.5 (sha256 d88a35f2...), instantiated only", arms=arms,
                  main_arm=arm_info, models={})
    pilots = {m: pilot_acc(a.pilot, RUNS[m]) for m in RUNS}
    base_n = {}
    for m in RUNS:
        pacc, pn = pilots[m]
        # new family (17a 6.4)
        nf = next((t for t in NEW if CAL[0] <= pacc.get(t, -1) <= CAL[1]), None)
        # old tasks
        if m in DEV:
            dacc = dev_acc(DEV[m])
            src = {t: ("development exact (e2e_r2)", dacc[t]) for t in OLD}
            primary = list(P.PRIMARY_TASKS_DEV[DEV[m]])
            if sorted(primary) != sorted(t for t in OLD if dacc[t] >= FLOOR):
                raise AssertionError(f"{m}: registered dev primary set != floor .30 rule")
        else:
            src = {t: ("Mistral pilot exact", pacc[t]) for t in OLD}
            primary = [t for t in OLD if pacc[t] >= FLOOR]
        for t in NEW:
            src[t] = ("shared new-family pilot exact", pacc.get(t))
        if nf:
            primary = sorted(primary + [nf])
        primary = sorted(primary)
        struct = [t for t in OLD if t not in primary]
        ceiling = sorted(t for t in primary if src[t][1] >= CEIL)
        n, avail = allocate(man, m, primary, struct, nf)
        base_n[m] = n
        design["models"][m] = dict(label=LABEL[m], run=RUNS[m], pilot_exact=pacc, pilot_n=pn,
                                   accuracy_source={t: dict(source=v[0], exact=v[1]) for t, v in src.items()},
                                   new_family=nf, primary_tasks=primary, structure_only=struct,
                                   ceiling_tasks=ceiling, n_uncut=n, available=avail)
    est_uncut = gpu_h(base_n, sec, a.overhead, arms)
    f = 1.0
    # the cut applies to NIAH, FWE and the new family where they are primary tasks (structure-only items stay at 10)
    cuttable = {m: [t for t in ("niah", "fwe") + tuple(NEW) if t in design["models"][m]["primary_tasks"]] for m in RUNS}
    if est_uncut > a.budget_gpu_h:
        fixed = {m: {t: k for t, k in n.items() if t not in cuttable[m]} for m, n in base_n.items()}
        cut = {m: {t: k for t, k in n.items() if t in cuttable[m]} for m, n in base_n.items()}
        g_fixed, g_cut = gpu_h(fixed, sec, a.overhead, arms), gpu_h(cut, sec, a.overhead, arms)
        f = max(0.0, (a.budget_gpu_h - g_fixed) / g_cut)
        f = math.floor(f * 1000) / 1000.0
    final_n = {}
    for m, n in base_n.items():
        final_n[m] = {t: (int(math.floor(k * f)) if t in cuttable[m] else k) for t, k in n.items()}
    est = gpu_h(final_n, sec, a.overhead, arms)
    design["budget"] = dict(seconds_per_unit=sec, timing_notes=tim.get("notes"), overhead_factor=a.overhead,
                            gpu_h_available=a.budget_gpu_h, gpu_h_uncut=est_uncut, cut_factor=f, gpu_h_final=est,
                            rule="17a 6.3: if the measured unit timing puts S56 over the balance available to it, "
                                 "NIAH, FWE and the new family are cut by the same factor (LongBench unchanged)")
    desc_only = False
    for m in RUNS:
        md = design["models"][m]
        md["n"] = final_n[m]
        md["n_total"] = sum(final_n[m].values())
        md["power_delta5"] = power(m, final_n[m], md["primary_tasks"], reg[LABEL[m]]["planning_sd"])
        if m in DEV and f < 1.0 and md["power_delta5"]["L0"]["holm_first_step"] < 0.80:
            desc_only = True
    design["descriptive_only"] = desc_only
    design["units_total"] = {m: design["models"][m]["n_total"] * len(arms[m]) for m in RUNS}
    os.makedirs(a.alloc_dir, exist_ok=True)
    for m in RUNS:
        json.dump({RUNS[m]: {t: k for t, k in final_n[m].items() if k > 0}},
                  open(os.path.join(a.alloc_dir, RUNS[m] + ".json"), "w"), indent=1)
    json.dump(design, open(a.out, "w"), indent=1)
    print(json.dumps(dict(arms=arms, cut_factor=f, gpu_h_uncut=round(est_uncut, 2), gpu_h_final=round(est, 2),
                          n={m: design["models"][m]["n"] for m in RUNS},
                          primary={m: design["models"][m]["primary_tasks"] for m in RUNS},
                          ceiling={m: design["models"][m]["ceiling_tasks"] for m in RUNS},
                          power_L0_holm={m: round(design["models"][m]["power_delta5"]["L0"]["holm_first_step"], 3)
                                         for m in RUNS}, descriptive_only=desc_only), indent=1))


if __name__ == "__main__":
    main()
