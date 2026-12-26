#!/usr/bin/env python3
"""Registered analysis for the round-3 end-to-end runs (docs/research_notes/17a/17b/17c).

This file is part of the preregistration: its sha256 is written into 17a (section 4) and into the
registration record results/round1/S18/prereg_registration.json.  Downstream GPU steps (S32, S33,
S34, S56, S35, S60, S71) call these functions on their unit JSONs; they must not re-implement the
decision rules.  A later bug fix is allowed only if tests_prereg_analysis.py still passes and the
change is recorded (new sha256) in the binding record of the run that uses it, before its first unit.

Conventions (identical to code/anchor/fd_anchor_pertask.py, the S08 tool):
  paired difference = arm A - arm B per input (same seq_id, same input_sha256, same workload);
  stratified paired bootstrap: one numpy default_rng(20260726) per comparison, tasks visited in
  sorted order, idx = rng.integers(0, n_t, (2000, n_t)) per task, endpoint = equal-weight mean of
  the per-task means over the endpoint's task set; percentile interval (numpy linear interpolation).
Registered quantities (17a sec. 4):
  lb97_5     = 2.5th percentile of the bootstrap endpoint (one-sided 97.5% lower bound)
  p_ni       = (1 + #{b: boot_b <= -delta}) / (B + 1)    (non-inferiority p-value, margin delta)
  Holm across models at one-sided alpha = .025 on p_ni (ni_holm)
  ci95       = [2.5th, 97.5th] percentiles;  ci90 = [5th, 95th] percentiles (TOST, 17b)

CLI (repo root; `source code/env.sh` first):
  python3 code/round1/S18/prereg_analysis.py ni   --a DIR:ARM --b DIR:ARM --tasks fwe,niah,... [--delta .05]
  python3 code/round1/S18/prereg_analysis.py tasks --ref DIR:ARM             # floor/ceiling task sets
Library: endpoint(), ni_holm(), s32_judgment(), s33_judgment(), s34_rule(), s56_main_arm(),
         tost_branch(), s60_best_remainder_trigger(), s71_judgment().
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
import fd_anchor_pertask as T  # noqa: E402

DELTA = 0.05            # primary non-inferiority margin (5 points on the 0-1 score scale)
DELTA_CEIL = 0.10       # secondary per-task margin for ceiling tasks
ALPHA_NI = 0.025        # one-sided
FLOOR = 0.10            # exact accuracy below this: task leaves inference (fulldepth_stats.BASELINE_FLOOR)
FLOOR_S56 = 0.30        # S56 primary task floor (S56 spec), fixed from pilot / development exact accuracies
CEIL = 0.90             # exact accuracy at or above this: ceiling task (secondary 10-point per-task margin)
B = T.B_BOOT            # 2000
SEED = T.BOOT_SEED      # 20260726
# Primary task sets of the development inputs (data/wl, e2e_r2 exact arm; registered in 17a sec. 3)
PRIMARY_TASKS_DEV = {"fd_llama3b_16k": ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah"],
                     "fd_qwen8b_16k": ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah"]}
CEILING_TASKS_DEV = {"fd_llama3b_16k": ["niah"], "fd_qwen8b_16k": ["fwe", "niah"]}


# ------------------------------------------------------------------------------ loading
def load_arm(run_dir, arm, require_passed=True):
    """seq_id -> compact record (fd_anchor_pertask.load_units) of one arm; every unit JSON of the
    arm must have validation.passed == True (a failed unit makes the comparison incomplete)."""
    units = T.load_units(run_dir, arms=[arm]).get(arm, {})
    if require_passed:
        tag = T.arm_file_tag(arm)
        bad = []
        for path in glob.glob(os.path.join(run_dir, f"*.{tag}.json")):
            with open(path, encoding="utf-8") as fh:
                row = json.load(fh)
            if row.get("arm") == arm and not (row.get("validation") or {}).get("passed", False):
                bad.append(row.get("seq_id"))
        if bad:
            raise ValueError(f"{len(bad)} units of {arm} in {run_dir} have validation.passed != True, e.g. {bad[:3]}")
    if not units:
        raise ValueError(f"no units of arm {arm!r} in {run_dir}")
    return units


def split_spec(spec):
    d, arm = spec.rsplit(":", 1)
    return d, arm


# ------------------------------------------------------------------------------ core statistics
def _paired(a, b):
    ids_a, ids_b = set(a), set(b)
    if ids_a != ids_b:
        raise ValueError(f"seq_id sets differ: {len(ids_a - ids_b)} only in A, {len(ids_b - ids_a)} only in B")
    ids = sorted(ids_a)
    bad = [s for s in ids if a[s].get("input_sha256") is None or a[s].get("input_sha256") != b[s].get("input_sha256")]
    if bad:
        raise ValueError(f"input_sha256 differs or is missing for {len(bad)} inputs, e.g. {bad[:3]}")
    wl = [s for s in ids if a[s]["workload"] != b[s]["workload"]]
    if wl:
        raise ValueError(f"workload differs for {wl[:3]}")
    out = {}
    for s in ids:
        out.setdefault(a[s]["workload"], []).append(a[s]["score"] - b[s]["score"])
    return {t: np.asarray(v, dtype=float) for t, v in out.items()}


def endpoint(a, b, tasks, delta=DELTA, seed=SEED):
    """Registered endpoint A - B over `tasks` (equal-weight task mean). a, b: seq_id -> record."""
    d = _paired(a, b)
    missing = [t for t in tasks if t not in d]
    if missing:
        raise ValueError(f"endpoint tasks missing from the paired data: {missing}")
    tl, means, boots, total, tb = T.boot_by_task({t: d[t] for t in tasks}, b=B, seed=seed)
    q = lambda p: float(np.percentile(tb, p))
    res = dict(tasks=list(tl), n_per_task={t: int(len(d[t])) for t in tl}, diff=float(total),
               ci95=[q(2.5), q(97.5)], lb97_5=q(2.5), lb98_75=q(1.25), ci90=[q(5.0), q(95.0)],
               delta=delta, p_ni=float((1 + np.sum(tb <= -delta)) / (B + 1)),
               per_task={t: dict(diff=float(m), ci95=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                                 lb97_5=float(np.percentile(bt, 2.5)), n=int(len(d[t])))
                         for t, m, bt in zip(tl, means, boots)})
    res["ni_unadjusted"] = bool(res["lb97_5"] > -delta)
    res["excludes_zero"] = "pos" if res["ci95"][0] > 0 else ("neg" if res["ci95"][1] < 0 else "zero")
    return res


def ni_holm(results, alpha=ALPHA_NI):
    """results: label -> endpoint(); Holm step-down on p_ni.  -> label -> dict(pass, threshold)."""
    items = sorted(results.items(), key=lambda kv: (kv[1]["p_ni"], kv[0]))
    m, out, still = len(items), {}, True
    for i, (k, r) in enumerate(items):
        thr = alpha / (m - i)
        ok = still and r["p_ni"] <= thr
        out[k] = dict(p_ni=r["p_ni"], holm_threshold=thr, passes=bool(ok), lb97_5=r["lb97_5"])
        still = ok
    return out


def ceiling_checks(a, b, ceiling_tasks, alpha=ALPHA_NI):
    """Secondary: per-task non-inferiority at DELTA_CEIL on ceiling tasks, Holm across them."""
    res = {t: endpoint(a, b, [t], delta=DELTA_CEIL) for t in ceiling_tasks}
    return dict(per_task=res, holm=ni_holm(res, alpha) if res else {})


# ------------------------------------------------------------------------------ S32 (17a sec. 5.1)
def _sign(r):
    return r["excludes_zero"]


def s32_judgment(primary, same_m, interaction=None):
    """primary: model -> endpoint(mean_1/4@a4 - drop_71/256@a4); same_m: model -> endpoint(mean_1/4@a4 -
    drop_1/4@a4); interaction: optional model -> endpoint of (a4-a1)x(mean-drop) against 0."""
    signs = {m: _sign(r) for m, r in primary.items()}
    pos = [m for m, s in signs.items() if s == "pos"]
    neg = [m for m, s in signs.items() if s == "neg"]
    rules = []
    if neg:
        rules.append(dict(rule="R4_negative", models=neg,
                          sentence="Spending the remainder's arithmetic on more exact keys scores higher on {model}.",
                          action="S51 narrows every abstract/intro sentence implying that the mean state raises the task score"))
    if len(pos) == len(signs):
        rules.append(dict(rule="R1_positive_both", models=pos,
                          action="abstract/intro may say the remainder raises the task score, qualified 'at equal arithmetic cost'"))
    elif pos:
        rules.append(dict(rule="R2_disagree", models=pos,
                          action="report per model in Section 7 only; nothing in the abstract"))
    elif not neg:
        rules.append(dict(rule="R3_contains_zero", models=list(signs),
                          sentence=("At $m = N/4$ the task-score recovery comes from the four-row selection; the "
                                    "zero-order remainder lowers the question-row error but does not raise the task "
                                    "score at equal arithmetic cost.")))
    for m in primary:
        if m in same_m and _sign(same_m[m]) == "pos" and signs[m] == "zero":
            rules.append(dict(rule="R5_same_m_only", models=[m],
                              sentence=("The mean state carries information that the selected keys miss, but at equal "
                                        "cost more exact keys do as well.")))
    if interaction is not None:
        for m, r in interaction.items():
            rules.append(dict(rule="R6_interaction", models=[m], interaction_ci95=r["ci95"],
                              may_claim_interaction=bool(_sign(r) != "zero")))
    return dict(signs=signs, same_m_signs={m: _sign(r) for m, r in same_m.items()}, rules=rules)


# ------------------------------------------------------------------------------ S33 (17a sec. 5.2)
def s33_judgment(prog_vs_exact, prog_vs_a4, niah_acc, secondary_vs_exact=None, delta=DELTA):
    """prog_vs_exact / prog_vs_a4: model -> endpoint(); niah_acc: model -> dict(prog, a4, a1) NIAH accuracy
    of fixed_mean_1/4@prog4, fixed_mean_1/4@a4 and fixed_mean_1/4 on the same inputs;
    secondary_vs_exact: model -> {arm: endpoint()} for arms (a) and (b)."""
    primary = ni_holm(prog_vs_exact)
    key = {m: dict(lb97_5=r["lb97_5"], passes=bool(r["lb97_5"] > -delta)) for m, r in prog_vs_a4.items()}
    near_one = {m: bool(abs(v["prog"] - v["a1"]) < abs(v["prog"] - v["a4"])) for m, v in niah_acc.items()}
    causal_headline = all(k["passes"] for k in key.values()) and not any(near_one.values())
    sec = {}
    if secondary_vs_exact:
        for m, arms in secondary_vs_exact.items():
            sec[m] = ni_holm(arms)
    d_trigger = not all(v["passes"] for v in primary.values())
    return dict(primary_ni_vs_exact_holm=primary, key_secondary_ni_vs_a4=key, niah_closer_to_single_anchor=near_one,
                causal_arm_is_headline=causal_headline,
                wording=("causal headline: the strictly causal selector is the main e2e result, look-ahead a4 an ablation"
                         if causal_headline else
                         "look-ahead dependence: use the S33 fallback sentence (recovery requires in-block look-ahead; "
                         "chunked prefill of a prompt available in full)"),
                secondary_holm=sec, arm_d_triggered_if_budget_allows=d_trigger)


def recovered_fraction(total_prog, total_a1, total_exact):
    """X and Y of the S33 fallback sentence (E5 totals, as in tab:e2e): Y = exact - a1 (points),
    X = prog - a1 (points)."""
    return dict(X_points=100 * (total_prog - total_a1), Y_points=100 * (total_exact - total_a1))


# ------------------------------------------------------------------------------ S34 (17a sec. 5.3)
def s34_rule(center_vs_a4, relq_ci95, delta=DELTA):
    """center_vs_a4: endpoint(fixed_mean_1/4_ctr@a4 - fixed_mean_1/4@a4); relq_ci95: CI of the paired
    rel_question_mean difference (center - a4)."""
    lower_err = relq_ci95[1] < 0
    ni = center_vs_a4["lb97_5"] > -delta
    return dict(rel_q_lower=bool(lower_err), score_ni=bool(ni), table2_row=bool(lower_err and ni),
                else_where="App F (negative result or side evidence); never replaces the headline arm")


# ------------------------------------------------------------------------------ S56 (17a sec. 6.3)
def s56_main_arm(s33, causal_totals):
    """s33: output of s33_judgment; causal_totals: arm -> mean over both models of the E4 endpoint score of
    the causal arms {fixed_mean_1/4@prog4, fixed_mean_1/4@prev4, fixed_mean_11/32[, fixed_mean_13/64@b8]}.
    Ties: lower cost, then the registered order."""
    order = ["fixed_mean_1/4@prog4", "fixed_mean_1/4@prev4", "fixed_mean_11/32", "fixed_mean_13/64@b8"]
    best = sorted(causal_totals, key=lambda a: (-round(causal_totals[a], 12), order.index(a)))[0]
    if s33["causal_arm_is_headline"]:
        return dict(main="fixed_mean_1/4@prog4", secondary="fixed_mean_1/4@a4", best_causal=best)
    return dict(main="fixed_mean_1/4@a4", secondary=best, best_causal=best)


# ------------------------------------------------------------------------------ S35 / S60 (17b)
def tost_branch(ours_minus_base, delta=DELTA):
    """ours_minus_base: endpoint(ours - baseline).  Registered branches (17b sec. 3)."""
    lo95, hi95 = ours_minus_base["ci95"]
    lo90, hi90 = ours_minus_base["ci90"]
    equiv = bool(lo90 > -delta and hi90 < delta)
    if lo95 > 0:
        branch = "c_ours_better"
    elif hi95 < 0:
        branch = "d_baseline_better"
    elif equiv:
        branch = "a_equivalent"
    else:
        branch = "b_inconclusive"
    return dict(branch=branch, tost_equivalent=equiv, ci90=[lo90, hi90], ci95=[lo95, hi95],
                may_write_on_par=equiv)


def s60_best_remainder_trigger(s47_rows, cost_a4_quarter):
    """s47_rows: remainder -> dict(model -> dict(rel_improvement, ci95_diff, cost_frac)) for the 4-anchor
    selector at m/N = 1/4 on the test split (diff = variant - zero-order, window-mean L2/Vmax).
    Triggered only for a remainder other than k-bar_O centering with, on BOTH models, CI upper bound < 0,
    relative improvement >= 10% and whole-prefill key-pair cost <= 1.10 x the zero-order arm."""
    out = {}
    for rem, by_model in s47_rows.items():
        if rem in ("kbar_O", "center", "zero_order", "drop"):
            continue
        ok = all(v["ci95_diff"][1] < 0 and v["rel_improvement"] >= 0.10 and v["cost_frac"] <= 1.10 * cost_a4_quarter
                 for v in by_model.values())
        out[rem] = bool(ok)
    cands = [r for r, ok in out.items() if ok]
    best = max(cands, key=lambda r: min(v["rel_improvement"] for v in s47_rows[r].values())) if cands else None
    return dict(per_remainder=out, run_arm_3=best is not None, remainder=best)


# ------------------------------------------------------------------------------ S71 (17c)
def s71_judgment(v0_single_niah, orig_four_niah, v25_four_niah, exact_drop):
    """v0_single_niah: model -> endpoint(fixed_mean_1/4 - exact, ['niah']) on the row-0 variant;
    orig_four_niah: model -> endpoint(fixed_mean_1/4@a4 - exact, ['niah']) on the original inputs (e2e_r2);
    v25_four_niah: model -> same on the row-25 variant; exact_drop: (model, variant, task) -> exact accuracy
    on the variant minus exact accuracy on the original inputs (descriptive-only when < -0.10)."""
    overlap = lambda x, y: x[0] <= y[1] and y[0] <= x[1]
    frozen = {k: bool(v < -0.10) for k, v in exact_drop.items()}
    i_ok = {m: overlap(v0_single_niah[m]["ci95"], orig_four_niah[m]["ci95"]) and not frozen.get((m, "off0", "niah"), False)
            for m in v0_single_niah}
    ii_ok = {m: (v25_four_niah[m]["diff"] < orig_four_niah[m]["diff"]
                 and not overlap(v25_four_niah[m]["ci95"], orig_four_niah[m]["ci95"])
                 and not frozen.get((m, "off25", "niah"), False)) for m in v25_four_niah}
    out = dict(i_per_model=i_ok, ii_per_model=ii_ok, descriptive_only=frozen, sentences=[])
    if i_ok and all(i_ok.values()):
        out["sentences"].append("i")
    if any(ii_ok.values()):
        out["sentences"].append("ii")
    if not out["sentences"]:
        out["sentences"].append("iii")
    return out


# ------------------------------------------------------------------------------ task sets
def task_sets(ref_units, floor=FLOOR, ceil=CEIL):
    acc = {}
    for s, r in ref_units.items():
        acc.setdefault(r["workload"], []).append(r["score"])
    acc = {t: float(np.mean(v)) for t, v in sorted(acc.items())}
    return dict(exact_accuracy=acc, primary=[t for t in acc if acc[t] >= floor],
                floor=[t for t in acc if acc[t] < floor], ceiling=[t for t in acc if acc[t] >= ceil])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ni")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--delta", type=float, default=DELTA)
    p = sub.add_parser("tasks")
    p.add_argument("--ref", required=True)
    p.add_argument("--floor", type=float, default=FLOOR)
    a = ap.parse_args(argv)
    if a.cmd == "ni":
        A, Bm = load_arm(*split_spec(a.a)), load_arm(*split_spec(a.b))
        print(json.dumps(endpoint(A, Bm, a.tasks.split(","), a.delta), indent=1))
    elif a.cmd == "tasks":
        print(json.dumps(task_sets(load_arm(*split_spec(a.ref)), a.floor), indent=1))


if __name__ == "__main__":
    main()
