#!/usr/bin/env python3
"""Round-1 plan step S55: analysis of the 32K/64K end-to-end units (registered rules, prereg.json).

    source code/env.sh
    python3 code/round1/S55/s55_analyze.py [--root results/e2e_long] [--out results/round1/S55]

For every run directory results/e2e_long/<run>/ (unit JSONs downloaded from the pod):
  * integrity: every unit JSON parses and has validation.passed, no *.failed, input_sha256 matches the
    S16 sha list, unit counts = 120 exact + |selection| per gated arm, selection re-derived from the
    exact units with select_units.select() equals the pod's sel/<run>.json;
  * primary (registered): code/round1/S18/prereg_analysis.endpoint(fixed_mean_1/4@a4, exact,
    primary tasks, delta=.05) -> decision (a)/(b)/(c)/(d) and the spec's sentence;
    fixed m: endpoint(fixed_abs_4096@a4, exact) (64K: registered sentence); abs - quarter;
  * S08 tools: fd_anchor_pertask.pertask(...) -> <run>/pertask_stats.json (+ .md),
    fd_anchor_stats.build_table -> <run>/summary.json;
  * secondary: rel_q (unit rel_question_mean and r3 fields) per arm and abs - quarter paired;
    gold log-likelihood (teacher_force.sum_logprob / mean_logprob) arm - exact on niah / vt;
    prefill seconds, peak GPU memory, cost_frac per arm; ceiling tasks (10-point check).
Writes <out>/analysis.json and <out>/analysis.md.
"""
import argparse, glob, hashlib, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
sys.path.insert(0, HERE)
import fd_anchor_pertask as T      # noqa: E402  (S08)
import fd_anchor_stats as FS       # noqa: E402
import prereg_analysis as P        # noqa: E402  (S18, registered)
import select_units as SU          # noqa: E402

QUARTER, ABS, EXACT = "fixed_mean_1/4@a4", "fixed_abs_4096@a4", "exact"
ARMS = (EXACT, QUARTER, ABS)
RUNS = ("fd_llama3b_32k", "fd_qwen8b_32k", "fd_llama3b_64k")
LABEL = {"fd_llama3b_32k": "Llama-3.2-3B, 32K", "fd_qwen8b_32k": "Qwen3-8B-Base, 32K",
         "fd_llama3b_64k": "Llama-3.2-3B, 64K"}
KTOK = {"fd_llama3b_32k": "32K", "fd_qwen8b_32k": "32K", "fd_llama3b_64k": "64K"}
DELTA = P.DELTA
GATE = SU.GATE


def load_raw(run_dir):
    rows, bad, failed = {}, [], sorted(glob.glob(os.path.join(run_dir, "*.failed")))
    for p in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        name = os.path.basename(p)
        if name in ("summary.json", "pertask_stats.json"):
            continue
        with open(p, encoding="utf-8") as fh:
            r = json.load(fh)
        if "arm" not in r:
            continue
        if not (r.get("validation") or {}).get("passed", False):
            bad.append(name)
        rows.setdefault(r["arm"], {})[r["seq_id"]] = r
    return rows, bad, failed


def sha_list():
    out = {}
    with open(os.path.join(REPO, "results/round1/S16/data_wl_sha256.txt")) as fh:
        for line in fh:
            h, p = line.split()
            out["data/wl/" + p.replace("./", "")] = h        # lines are "<sha>  <run>/<file>"
    return out


def boot_mean(d, seed=P.SEED, b=P.B):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    bt = d[rng.integers(0, len(d), size=(b, len(d)))].mean(axis=1)
    return dict(n=int(len(d)), mean=float(d.mean()), ci95=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                median=float(np.median(d)))


def restrict(units, ids):
    return {s: units[s] for s in ids if s in units}


def category(ep, delta=DELTA):
    lo, hi = ep["ci95"]
    x = ep["diff"]
    if ep["lb97_5"] >= -delta:
        return "a"
    if hi < 0 and x < -delta:
        return "c"
    if lo <= -delta and hi >= 0:
        return "b"
    return "d"


def pts(x):
    return f"{100 * x:+.1f}"


def ci_pts(ci):
    return f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def sentence(cat, ep, ktok):
    x, ci = pts(ep["diff"]), ci_pts(ep["ci95"])
    d = int(round(100 * DELTA))
    if cat == "a":
        return (f"At {ktok} tokens, the four-anchor representation at $m = N/4$ stays within the preregistered "
                f"margin of ${d}$ points of exact attention (paired $\\Delta = {x}$, 95\\% CI ${ci}$).")
    if cat == "b":
        return (f"At {ktok} tokens the paired difference is ${x}$ (95\\% CI ${ci}$); the run is too small to establish "
                f"non-inferiority at the ${d}$-point margin, and we report it as a consistency check.")
    if cat == "c":
        return (f"At {ktok} tokens the four-anchor representation at $m = N/4$ loses ${-100 * ep['diff']:.1f}$ points "
                f"(95\\% CI ${ci}$), so our end-to-end evidence is limited to inputs of up to 16K tokens.")
    return (f"At {ktok} tokens the paired difference is ${x}$ (95\\% CI ${ci}$); a loss is detected, but the run "
            f"cannot tell whether it exceeds the ${d}$-point margin.")


def fixed_m_sentence(cat, ep):
    if cat == "a":
        return ("Holding the exact set at $m = 4096$ keys, the size that suffices at 16K, preserves task scores at 64K.")
    return (f"With the exact set held at $m = 4096$, scores fall by ${-100 * ep['diff']:.1f}$ points at 64K; the budget "
            "that preserves accuracy grows with $N$ on these tasks, consistent with the operator-level scaling in "
            "\\cref{app:cost_ledger}.")


def secondary(raw, ids_by_task, prim_tasks):
    out = {}
    # rel_q per arm (gated arms only)
    for arm in (QUARTER, ABS):
        if arm not in raw:
            continue
        rs = [raw[arm][s] for t in ids_by_task for s in ids_by_task[t] if s in raw[arm]]
        def col(k):
            v = [r.get(k) for r in rs if r.get(k) is not None]
            return dict(n=len(v), mean=float(np.mean(v)), median=float(np.median(v)),
                        p90=float(np.percentile(v, 90)), max=float(np.max(v))) if v else None
        out[f"relq.{arm}"] = {k: col(k) for k in ("rel_question_mean", "rel_question_max", "rel_question_p50_mean",
                                                  "rel_question_p90_mean", "rel_question_p99_max", "vrms_question_mean",
                                                  "abs_question_mean", "eps_del_mean", "cost_frac")}
        per_task = {}
        for t, ids in ids_by_task.items():
            v = [raw[arm][s]["rel_question_mean"] for s in ids if s in raw[arm]]
            per_task[t] = dict(n=len(v), median=float(np.median(v)) if v else None, mean=float(np.mean(v)) if v else None)
        out[f"relq.{arm}"]["per_task_rel_question_mean"] = per_task
    if QUARTER in raw and ABS in raw:
        ids = sorted(s for s in raw[QUARTER] if s in raw[ABS])
        d = [raw[ABS][s]["rel_question_mean"] - raw[QUARTER][s]["rel_question_mean"] for s in ids]
        r = [raw[ABS][s]["rel_question_mean"] / raw[QUARTER][s]["rel_question_mean"] for s in ids]
        out["relq.abs_minus_quarter"] = boot_mean(d)
        out["relq.abs_over_quarter_ratio"] = dict(median=float(np.median(r)), mean=float(np.mean(r)), n=len(r))
    # gold log-likelihood (niah / vt)
    for arm in (QUARTER, ABS):
        if arm not in raw:
            continue
        for t in ("niah", "vt"):
            if t not in ids_by_task:
                continue
            ds, dm, am = [], [], []
            for s in ids_by_task[t]:
                a, e = raw[arm].get(s), raw[EXACT].get(s)
                if not a or not e:
                    continue
                ta, te = a.get("teacher_force") or {}, e.get("teacher_force") or {}
                if not (ta.get("defined") and te.get("defined")):
                    continue
                if ta["target_ids"] != te["target_ids"]:
                    raise SystemExit(f"gold target differs for {s}")
                ds.append(ta["sum_logprob"] - te["sum_logprob"])
                dm.append(ta["mean_logprob"] - te["mean_logprob"])
                am.append(ta["argmax_match"] - te["argmax_match"])
            if ds:
                out[f"goldll.{arm}.{t}"] = dict(sum_logprob_diff=boot_mean(ds), mean_logprob_diff=boot_mean(dm),
                                                argmax_match_diff=boot_mean(am),
                                                role="primary" if t in prim_tasks else "structure")
    return out


def perf(raw):
    out = {}
    for arm, units in raw.items():
        pf = [u["timing"]["prefill_s"] for u in units.values()]
        tt = [u["timing"]["total_s"] for u in units.values()]
        mem = [u.get("gpu_memory", {}).get("peak_allocated_bytes", 0) / 2 ** 30 for u in units.values()]
        cf = [u["cost_frac"] for u in units.values()]
        jobs = sorted({u.get("job", "").split("/")[0] for u in units.values()})
        out[arm] = dict(n=len(units), prefill_s_median=float(np.median(pf)), prefill_s_mean=float(np.mean(pf)),
                        prefill_s_max=float(np.max(pf)), total_s_sum_h=float(np.sum(tt) / 3600),
                        peak_alloc_gib_max=float(np.max(mem)), peak_alloc_gib_median=float(np.median(mem)),
                        cost_frac_mean=float(np.mean(cf)), cost_frac_min=float(np.min(cf)), cost_frac_max=float(np.max(cf)),
                        hosts=jobs, versions=sorted({json.dumps(u.get("versions"), sort_keys=True) for u in units.values()}),
                        gate_sha=sorted({(u.get("provenance") or {}).get("source_sha256", {}).get("anchor_gate_r3.py", "") for u in units.values()}),
                        runner_sha=sorted({(u.get("provenance") or {}).get("source_sha256", {}).get("fd_anchor_run_r3.py", "") for u in units.values()}))
    return out


def analyze_run(run, run_dir, sel_path, shas):
    raw, bad, failed = load_raw(run_dir)
    res = dict(run=run, label=LABEL[run], arms_present=sorted(raw))
    # ---- integrity ----
    with open(sel_path, encoding="utf-8") as fh:
        sel_pod = json.load(fh)["runs"][run]
    sel = SU.select(list(raw.get(EXACT, {}).values()), run)
    sel_same = sel["seq_ids"] == sel_pod["seq_ids"] and sel["role"] == sel_pod["role"]
    sha_bad = []
    for arm, units in raw.items():
        for s, u in units.items():
            want = shas.get(f"data/wl/{run}/{s}.npy")
            if (u.get("provenance") or {}).get("input_sha256") != want:
                sha_bad.append(f"{arm}:{s}")
    counts = {arm: len(u) for arm, u in raw.items()}
    expect = {EXACT: 120, QUARTER: len(sel["seq_ids"]), ABS: len(sel["seq_ids"])}
    for arm in (QUARTER, ABS):
        if arm in raw and set(raw[arm]) != set(sel["seq_ids"]):
            expect[arm + "_ids_match"] = False
    res["integrity"] = dict(validation_failed=bad, failed_files=[os.path.basename(f) for f in failed],
                            selection_rederived_equal=bool(sel_same), input_sha_mismatch=sha_bad,
                            unit_counts=counts, expected_counts={k: v for k, v in expect.items() if k in ARMS},
                            complete={arm: counts.get(arm, 0) == expect[arm] and expect.get(arm + "_ids_match", True)
                                      for arm in ARMS})
    res["selection"] = dict(exact_accuracy=sel["exact_accuracy"], role=sel["role"], n_gated=len(sel["seq_ids"]))
    prim = sorted(t for t, r in sel["role"].items() if r == "primary")
    ids_by_task = {}
    for s in sel["seq_ids"]:
        ids_by_task.setdefault(SU.item(s)[0], []).append(s)
    res["primary_tasks"] = prim
    # ---- exact accuracy on the endpoint inputs ----
    ex_units = P.load_arm(run_dir, EXACT)
    res["exact_accuracy_all120"] = {t: float(np.mean([u["score"] for u in ex_units.values() if u["workload"] == t]))
                                    for t in sorted({u["workload"] for u in ex_units.values()})}
    # ---- endpoints (registered) ----
    eps = {}
    prim_ids = [s for t in prim for s in ids_by_task[t]]
    for arm in (QUARTER, ABS):
        if arm not in raw or not prim:
            continue
        a = P.load_arm(run_dir, arm)
        if not set(prim_ids) <= set(a):
            eps[arm] = dict(incomplete=True, n_have=len(set(prim_ids) & set(a)), n_need=len(prim_ids))
            continue
        ep = P.endpoint(restrict(a, prim_ids), restrict(ex_units, prim_ids), prim)
        ep["category"] = category(ep)
        # structure tasks: descriptive paired difference (no inference)
        struct = {}
        for t, r in sel["role"].items():
            if r != "structure":
                continue
            ids = ids_by_task[t]
            d = [a[s]["score"] - ex_units[s]["score"] for s in ids if s in a]
            struct[t] = dict(n=len(d), arm_acc=float(np.mean([a[s]["score"] for s in ids if s in a])) if d else None,
                             exact_acc=float(np.mean([ex_units[s]["score"] for s in ids])),
                             same_pred=int(sum(a[s]["pred"] == ex_units[s]["pred"] for s in ids if s in a)),
                             same_gen_text=int(sum(a[s]["gen_text"] == ex_units[s]["gen_text"] for s in ids if s in a)))
        ep["structure_tasks"] = struct
        ep["same_gen_text_primary"] = int(sum(a[s]["gen_text"] == ex_units[s]["gen_text"] for s in prim_ids))
        acc_arm = {t: float(np.mean([a[s]["score"] for s in ids_by_task[t]])) for t in prim}
        acc_ex = {t: float(np.mean([ex_units[s]["score"] for s in ids_by_task[t]])) for t in prim}
        ep["accuracy"] = dict(arm=acc_arm, exact=acc_ex)
        ceil = [t for t in prim if acc_ex[t] >= P.CEIL]
        ep["ceiling"] = P.ceiling_checks(restrict(a, prim_ids), restrict(ex_units, prim_ids), ceil) if ceil else None
        eps[arm] = ep
    if QUARTER in eps and ABS in eps and not eps[QUARTER].get("incomplete") and not eps[ABS].get("incomplete"):
        a, q = P.load_arm(run_dir, ABS), P.load_arm(run_dir, QUARTER)
        eps["abs_minus_quarter"] = P.endpoint(restrict(a, prim_ids), restrict(q, prim_ids), prim)
    res["endpoints"] = eps
    if QUARTER in eps and not eps[QUARTER].get("incomplete"):
        res["sentence_quarter"] = sentence(eps[QUARTER]["category"], eps[QUARTER], KTOK[run])
    if ABS in eps and not eps[ABS].get("incomplete"):
        res["sentence_abs"] = (fixed_m_sentence(eps[ABS]["category"], eps[ABS]) if run == "fd_llama3b_64k"
                               else sentence(eps[ABS]["category"], eps[ABS], KTOK[run]).replace("$m = N/4$", "$m = 4096$"))
    res["secondary"] = secondary(raw, ids_by_task, prim) if EXACT in raw else {}
    res["perf"] = perf(raw)
    return res


def s08_outputs(run_dir, dest=None):
    """S08 per-task tool (+ fd_anchor_stats summary.json) on the run directory; outputs go to dest
    (default: the run directory itself)."""
    dest = dest or run_dir
    os.makedirs(dest, exist_ok=True)
    data, meta = FS.load_results(run_dir)
    table = FS.build_table(data, meta)
    with open(os.path.join(dest, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=1, ensure_ascii=False)
    pt = T.pertask(run_dir, ref=EXACT, floor=GATE - 1e-9)
    T.dump(pt, os.path.join(dest, "pertask_stats.json"))
    note = ("> S55 note: generated by code/round1/S55/s55_analyze.py with the S08 renderer (its header text is "
            "S08's). For S55 the margin (5 points) and the primary endpoint were registered in advance "
            "(results/round1/S55/prereg.json); this table is the descriptive per-task view. Floor = exact < .30 "
            "(S55 gate); gated arms ran on the selected inputs only, pairs are the intersection.\n\n")
    T.write_text(note + T.render_pertask_md({pt["run"]: pt}), os.path.join(dest, "pertask_stats.md"))
    return dict(checks=pt["checks"], floor_tasks=pt["floor_tasks"],
                arms={a: dict(total=r["total"], floor_sensitivity=r.get("floor_sensitivity"),
                              mcnemar=r.get("mcnemar")) for a, r in pt["arms"].items()})


def render(res_all):
    L = ["# S55 analysis (generated by code/round1/S55/s55_analyze.py)", ""]
    L.append("Registered rules: results/round1/S55/prereg.json. Scores in points (0-100 scale); CI = stratified paired bootstrap, seed 20260726, B = 2000; LB = one-sided 97.5% lower bound; margin delta = 5 points.")
    L.append("")
    L.append("| run | exact acc (niah / fwe / vt, 120 inputs) | primary tasks | arm | n | Δ vs exact | 95% CI | LB97.5 | category | same gen_text |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for run, r in res_all["runs"].items():
        ea = r["exact_accuracy_all120"]
        acc = " / ".join(f"{ea.get(t, float('nan')):.3f}" for t in ("niah", "fwe", "vt"))
        for arm in (QUARTER, ABS):
            ep = r["endpoints"].get(arm)
            if not ep or ep.get("incomplete"):
                L.append(f"| {r['label']} | {acc} | {','.join(r['primary_tasks'])} | {arm} | incomplete | | | | | |")
                continue
            n = sum(ep["n_per_task"].values())
            L.append(f"| {r['label']} | {acc} | {','.join(ep['tasks'])} | {arm} | {n} | {pts(ep['diff'])} | {ci_pts(ep['ci95'])} | "
                     f"{100 * ep['lb97_5']:+.1f} | ({ep['category']}) | {ep['same_gen_text_primary']}/{n} |")
    L.append("")
    for run, r in res_all["runs"].items():
        L.append(f"## {r['label']} ({run})")
        L.append("")
        L.append(f"- integrity: {json.dumps(r['integrity'])}")
        L.append(f"- selection: {json.dumps(r['selection'])}")
        for arm in (QUARTER, ABS, "abs_minus_quarter"):
            ep = r["endpoints"].get(arm)
            if not ep or ep.get("incomplete"):
                continue
            pt = "; ".join(f"{t}: {pts(v['diff'])} {ci_pts(v['ci95'])} (n={v['n']})" for t, v in ep["per_task"].items())
            L.append(f"- {arm}: Δ {pts(ep['diff'])} CI {ci_pts(ep['ci95'])} LB97.5 {100 * ep['lb97_5']:+.1f} p_ni {ep['p_ni']:.4f}; per task {pt}")
            if ep.get("accuracy"):
                L.append(f"  - accuracy arm {json.dumps({k: round(v, 3) for k, v in ep['accuracy']['arm'].items()})} exact {json.dumps({k: round(v, 3) for k, v in ep['accuracy']['exact'].items()})}; structure {json.dumps(ep.get('structure_tasks'))}")
        for k in ("sentence_quarter", "sentence_abs"):
            if r.get(k):
                L.append(f"- {k}: {r[k]}")
        for k, v in r["secondary"].items():
            L.append(f"- {k}: {json.dumps(v)}")
        for arm, v in r["perf"].items():
            L.append(f"- perf {arm}: prefill median {v['prefill_s_median']:.1f} s (max {v['prefill_s_max']:.1f}), peak alloc {v['peak_alloc_gib_max']:.1f} GiB, cost_frac {v['cost_frac_mean']:.4f}, GPU time {v['total_s_sum_h']:.2f} h, hosts {v['hosts']}")
        L.append("")
    if res_all.get("holm_quarter"):
        L.append(f"- Holm over runs (fixed_mean_1/4@a4, p_ni, information only): {json.dumps(res_all['holm_quarter'])}")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "results", "e2e_long"))
    ap.add_argument("--sel-dir", default=os.path.join(REPO, "results", "round1", "S55", "sel"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S55"))
    ap.add_argument("--no-s08", action="store_true")
    ap.add_argument("--s08-out", help="write summary/pertask_stats to <dir>/<run>/ instead of the run directory")
    a = ap.parse_args(argv)
    shas = sha_list()
    res_all = dict(prereg_sha256=hashlib.sha256(open(os.path.join(REPO, "results/round1/S55/prereg.json"), "rb").read()).hexdigest(),
                   runs={})
    for run in RUNS:
        run_dir = os.path.join(a.root, run)
        sel = os.path.join(a.sel_dir, run + ".json")
        if not os.path.isdir(run_dir) or not os.path.exists(sel):
            continue
        r = analyze_run(run, run_dir, sel, shas)
        if not a.no_s08:
            r["s08"] = s08_outputs(run_dir, os.path.join(a.s08_out, run) if a.s08_out else None)
        res_all["runs"][run] = r
    q = {run: r["endpoints"][QUARTER] for run, r in res_all["runs"].items()
         if QUARTER in r["endpoints"] and not r["endpoints"][QUARTER].get("incomplete")}
    if q:
        res_all["holm_quarter"] = P.ni_holm(q)
    T.dump(res_all, os.path.join(a.out, "analysis.json"))
    T.write_text(render(res_all), os.path.join(a.out, "analysis.md"))
    print(render(res_all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
