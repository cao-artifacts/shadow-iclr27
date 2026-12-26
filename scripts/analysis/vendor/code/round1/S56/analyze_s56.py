#!/usr/bin/env python3
"""S56 analysis: validation of the confirmation units and the registered decision (17a sec. 4, 6.3, 6.5).

  source code/env.sh
  python3 code/round1/S56/analyze_s56.py --units results/e2e_fresh --binding results/round1/S56/binding.json \
      --out results/round1/S56

Every decision comes from code/round1/S18/prereg_analysis.py (endpoint, ni_holm, ceiling_checks); the new task
family is registered in the analysis tables by fresh_registry (run time, no registered file changes).  Outputs:
  s56_analysis.json   validation, primary endpoint per model (main arm - exact, E4 over the frozen primary task
                      set), Holm across the three models, unadjusted lower bounds, ceiling checks, secondary arm,
                      descriptive comparisons, rel_q and gold log-likelihood secondary endpoints, sentences
  summary.md          the tables
  pertask_stats_<run>.{json,md}   S08 fd_anchor_pertask.pertask on each run (per-task CIs, McNemar)
Nothing here is tuned after seeing the data: task sets, n, arms and delta come from the binding (addendum).
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
import fresh_registry  # noqa: E402

REGISTERED = fresh_registry.register()
import fd_anchor_pertask as T  # noqa: E402
import prereg_analysis as P  # noqa: E402

DELTA = P.DELTA


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pts(x):
    return None if x is None else round(100 * x, 1)


def load_raw(run_dir, arm):
    tag = T.arm_file_tag(arm)
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, f"*.{tag}.json"))):
        row = json.load(open(p))
        if row.get("arm") == arm:
            out[row["seq_id"]] = row
    return out


def validate(run_dir, m, b, arms):
    """Unit-by-unit checks against the binding (frozen view, code, preregistration)."""
    want_ids = sorted(s for v in b["seq_ids"][m].values() for s in v)
    npy = b["npy_sha256"][m]
    code = b["code_sha256"]
    prereg = b["prereg_sha256_in_units"]
    rep = dict(run_dir=os.path.relpath(run_dir, REPO), arms={}, failed_files=sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(run_dir, "*.failed"))))
    for arm in arms:
        raw = load_raw(run_dir, arm)
        bad = dict(missing=sorted(set(want_ids) - set(raw)), extra=sorted(set(raw) - set(want_ids)),
                   not_passed=[], input_sha=[], code_sha=[], prereg=[], teacher_force=[], gate_module=[])
        for s, r in raw.items():
            if not (r.get("validation") or {}).get("passed"):
                bad["not_passed"].append(s)
            if r["provenance"].get("input_sha256") != npy.get(s):
                bad["input_sha"].append(s)
            src = r["provenance"].get("source_sha256") or {}
            if any(src.get(k) != v for k, v in code.items()):
                bad["code_sha"].append(s)
            if r["provenance"].get("prereg") != prereg:
                bad["prereg"].append(s)
            tf = r.get("teacher_force") or {}
            if tf.get("mode") != "gold":
                bad["teacher_force"].append(s)
            if r.get("gate_module") != "anchor_gate_r3f":
                bad["gate_module"].append(s)
        rep["arms"][arm] = dict(n=len(raw), n_expected=len(want_ids),
                                ok=not any(bad.values()), **{k: v[:10] for k, v in bad.items()},
                                n_bad={k: len(v) for k, v in bad.items()})
    rep["ok"] = all(v["ok"] for v in rep["arms"].values()) and not rep["failed_files"]
    return rep


def paired_boot(a, b, key, tasks=None):
    """Descriptive paired difference a - b of a per-unit numeric field, stratified by task (S08 bootstrap)."""
    d = {}
    for s in sorted(set(a) & set(b)):
        va, vb = key(a[s]), key(b[s])
        if va is None or vb is None:
            continue
        t = a[s]["workload"]
        if tasks is not None and t not in tasks:
            continue
        d.setdefault(t, []).append(va - vb)
    if not d:
        return None
    tl, means, boots, total, tb = T.boot_by_task({t: np.asarray(v) for t, v in d.items()})
    return dict(tasks=list(tl), n={t: len(d[t]) for t in tl}, diff=float(total),
                ci95=[float(np.percentile(tb, 2.5)), float(np.percentile(tb, 97.5))],
                per_task={t: dict(diff=float(mm), ci95=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))])
                          for t, mm, bt in zip(tl, means, boots)})


def mean_field(units, key, tasks=None):
    v = [key(r) for r in units.values() if (tasks is None or r["workload"] in tasks) and key(r) is not None]
    return float(np.mean(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--binding", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = json.load(open(a.binding))
    models = b["models"]
    res = dict(step="S56", registered_note="docs/research_notes/17a_e2e_preregistration.md sec. 4, 6.3, 6.5",
               binding=os.path.relpath(a.binding, REPO), binding_sha256=sha(a.binding),
               analysis_code_sha256={k: sha(os.path.join(REPO, v)) for k, v in
                                     (("prereg_analysis.py", "code/round1/S18/prereg_analysis.py"),
                                      ("fd_anchor_pertask.py", "code/anchor/fd_anchor_pertask.py"),
                                      ("fresh_registry.py", "code/round1/S56/fresh_registry.py"),
                                      ("analyze_s56.py", "code/round1/S56/analyze_s56.py"))},
               registry=REGISTERED, delta=DELTA, validation={}, models={})
    primary = {}
    unadj = {}
    raw_units = {}
    for m, md in models.items():
        run_dir = os.path.join(a.units, md["run_dir_name"])
        arms = md["arms"]
        val = validate(run_dir, m, b, arms)
        res["validation"][m] = val
        U = {arm: P.load_arm(run_dir, arm) for arm in arms}
        raw_units[m] = U
        main_a, sec_a = b["main_arm"], b["secondary_arm"]
        tasks = md["primary_tasks"]
        ex = U["exact"]
        out = dict(label=md["label"], run=md["run"], primary_tasks=tasks, ceiling_tasks=md["ceiling_tasks"],
                   structure_only=md["structure_only"], n_per_task=md["n"])
        # registered primary comparison (17a 6.3): main arm vs exact, E4 over the frozen primary task set
        out["primary_main_vs_exact"] = primary[md["label"]] = P.endpoint(U[main_a], ex, tasks)
        unadj[md["label"]] = out["primary_main_vs_exact"]["ni_unadjusted"]
        out["secondary_vs_exact"] = P.endpoint(U[sec_a], ex, tasks)
        out["ceiling_checks_main_vs_exact"] = P.ceiling_checks(U[main_a], ex, md["ceiling_tasks"])
        # descriptive
        out["descriptive"] = dict(
            secondary_minus_main=P.endpoint(U[sec_a], U[main_a], tasks),
            main_vs_exact_all_tasks=P.endpoint(U[main_a], ex, sorted({r["workload"] for r in ex.values()})),
        )
        if "fixed_mean_1/4" in U:
            out["descriptive"]["single_anchor_vs_exact"] = P.endpoint(U["fixed_mean_1/4"], ex, tasks)
            out["descriptive"]["main_minus_single_anchor"] = P.endpoint(U[main_a], U["fixed_mean_1/4"], tasks)
        acc = {}
        for arm in arms:
            by = {}
            for r in U[arm].values():
                by.setdefault(r["workload"], []).append(r["score"])
            acc[arm] = {t: float(np.mean(v)) for t, v in sorted(by.items())}
            acc[arm]["E4_score"] = float(np.mean([acc[arm][t] for t in tasks]))
        out["task_scores"] = acc
        out["confirm_exact_below_floor"] = sorted(t for t in tasks if acc["exact"][t] < P.FLOOR_S56)
        out["gen_identical_to_exact"] = {arm: float(np.mean([U[arm][s]["gen_ids"] == ex[s]["gen_ids"] for s in ex]))
                                         for arm in arms if arm != "exact"}
        # secondary endpoints: rel_q and gold log-likelihood (17a 3.2 items 3 and 5)
        R = {arm: load_raw(run_dir, arm) for arm in arms}
        out["rel_question_mean"] = {arm: mean_field(U[arm], lambda r: r["rel_q"]) for arm in arms if arm != "exact"}
        out["rel_q_secondary_minus_main"] = paired_boot(U[sec_a], U[main_a], lambda r: r["rel_q"])
        tf = lambda r: (r.get("teacher_force") or {}).get("mean_logprob") if (r.get("teacher_force") or {}).get("defined") else None
        tfs = lambda r: (r.get("teacher_force") or {}).get("sum_logprob") if (r.get("teacher_force") or {}).get("defined") else None
        out["gold_loglik"] = dict(
            note="gold teacher forcing (17a 3.2 item 5), defined for niah/vt; per-token mean log-prob and sum; "
                 "paired arm - exact, stratified bootstrap by task (seed 20260726, B=2000); secondary only",
            mean_logprob={arm: mean_field(R[arm], tf) for arm in arms},
            **{f"{arm}_minus_exact": dict(mean_logprob=paired_boot(R[arm], R["exact"], tf),
                                         sum_logprob=paired_boot(R[arm], R["exact"], tfs))
               for arm in arms if arm != "exact"})
        out["cost_frac_mean"] = {arm: mean_field(U[arm], lambda r: r["cost_frac"]) for arm in arms}
        out["cost_equal_main_secondary"] = bool(all(U[main_a][s]["cost_frac"] == U[sec_a][s]["cost_frac"] for s in ex))
        res["models"][m] = out
    # Holm across the models (17a 4.3)
    holm = P.ni_holm(primary)
    res["ni_holm"] = holm
    res["ni_unadjusted"] = unadj
    res["descriptive_only"] = bool(b.get("descriptive_only"))
    res["all_validation_ok"] = all(v["ok"] for v in res["validation"].values())
    # sentences (17a 6.5; S56 acceptance)
    sents = {}
    for m, out in res["models"].items():
        e = out["primary_main_vs_exact"]
        lab = out["label"]
        if holm[lab]["passes"] and not res["descriptive_only"]:
            sents[m] = (f"On fresh inputs and on a model not used during development, the [headline] representation at "
                        f"$m = N/4$ meets the preregistered non-inferiority margin of $5$ points (paired $\\Delta = "
                        f"{pts(e['diff']):+.1f}$, one-sided lower bound ${pts(e['lb97_5']):+.1f}$).") + f"  [{lab}]"
        else:
            sents[m] = (f"On fresh inputs, the [headline] representation did not meet the preregistered margin of $5$ "
                        f"points on {lab} (paired $\\Delta = {pts(e['diff']):+.1f}$, 95\\% CI "
                        f"$[{pts(e['ci95'][0]):+.1f}, {pts(e['ci95'][1]):+.1f}]$).")
    res["sentences"] = sents
    res["all_pass_holm"] = bool(all(v["passes"] for v in holm.values()) and not res["descriptive_only"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "s56_analysis.json"), "w"), indent=1, sort_keys=False)
    # S08 per-task tables
    for m, md in models.items():
        run_dir = os.path.join(a.units, md["run_dir_name"])
        try:
            pt = T.pertask(run_dir, ref="exact", arms=[x for x in md["arms"] if x != "exact"])
            T.dump(pt, os.path.join(a.out, f"pertask_stats_{md['run']}.json"))
            T.write_text(T.render_pertask_md({md["run"]: pt}), os.path.join(a.out, f"pertask_stats_{md['run']}.md"))
        except Exception as exc:  # noqa: BLE001  (descriptive tables only)
            print(f"pertask {m}: {type(exc).__name__}: {exc}")
    write_md(res, os.path.join(a.out, "summary.md"))
    print(json.dumps(dict(validation_ok=res["all_validation_ok"], ni_holm=holm,
                          primary={k: dict(diff=v["diff"], ci95=v["ci95"], lb97_5=v["lb97_5"], p_ni=v["p_ni"])
                                   for k, v in primary.items()}, sentences=sents), indent=1))


def write_md(res, path):
    L = ["# S56 confirmation on fresh inputs (registered analysis)", "",
         f"binding sha256 `{res['binding_sha256']}`; delta = 5 points; Holm across 3 models (one-sided alpha .025).", "",
         "| model | primary tasks | n | main - exact (E4) [95% CI] | lb97.5 | p_ni | Holm | secondary - exact [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for m, o in res["models"].items():
        e, s = o["primary_main_vs_exact"], o["secondary_vs_exact"]
        h = res["ni_holm"][o["label"]]
        L.append(f"| {o['label']} | {', '.join(o['primary_tasks'])} | {sum(e['n_per_task'].values())} | "
                 f"{pts(e['diff']):+.1f} [{pts(e['ci95'][0]):+.1f}, {pts(e['ci95'][1]):+.1f}] | {pts(e['lb97_5']):+.1f} | "
                 f"{e['p_ni']:.3f} | {'pass' if h['passes'] else 'fail'} (thr {h['holm_threshold']:.4f}) | "
                 f"{pts(s['diff']):+.1f} [{pts(s['ci95'][0]):+.1f}, {pts(s['ci95'][1]):+.1f}] |")
    L += ["", "## Per task (main arm - exact; 95% CI; no per-task non-inferiority judgment)", ""]
    for m, o in res["models"].items():
        e = o["primary_main_vs_exact"]
        L.append(f"- {o['label']}: " + "; ".join(
            f"{t} {pts(v['diff']):+.1f} [{pts(v['ci95'][0]):+.1f}, {pts(v['ci95'][1]):+.1f}] (n={v['n']})"
            for t, v in e["per_task"].items()))
    L += ["", "## Task scores (confirmation data)", ""]
    for m, o in res["models"].items():
        for arm, acc in o["task_scores"].items():
            L.append(f"- {o['label']} {arm}: " + ", ".join(f"{t} {v:.3f}" for t, v in acc.items()))
    L += ["", "## Sentences", ""] + [f"- {v}" for v in res["sentences"].values()]
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
