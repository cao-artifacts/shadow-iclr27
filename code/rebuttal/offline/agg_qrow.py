"""Aggregate W1 (question-row error against the exact budget): the extended sweep of qrow_budget.py (m up to N), and for
the archived captures also the archived S27 curves (m <= N/4).

    source code/env.sh
    # archived captures (24 synthetic sequences, items 0-7; validated against results/round1/S27):
    python3 code/rebuttal/offline/agg_qrow.py --preset archived --sweep results/rebuttal/offline/qrow_budget/sweep \
        --out results/rebuttal/offline/qrow_budget
    # fresh collections: items, tasks and expected window counts from the frozen prereg (or --items/--tasks/--expect):
    python3 code/rebuttal/offline/agg_qrow.py --prereg code/rebuttal/fresh_struct/prereg.json --collection setA \
        --models llama,qwen,mistral --sweep <root>/setA/qrow_budget --out <dir> [--subset fwe=:fwe]

Item sets are never implied: the run fails unless the rows are exactly items x tasks clusters, every cluster has the same
(layer, head, window) units once each, and the row count equals the expected count (common.check_complete).
Statistics are those of code/round1/S27/b6_aggregate.py (archived, imported, not modified): window values averaged within
a cluster (task:seq), clusters equal within task, tasks equal; 95% intervals by the cluster bootstrap within task (2000,
seed 202609102, b4 RNG scheme). m_eps = first grid point at which the aggregated curve is <= eps, log m interpolated
linearly in log e between it and the previous grid point (b6_aggregate.m_eps_batch); its interval re-does the whole
curve and interpolation in each replicate (as d_m_to_target); a replicate whose curve never reaches eps inside the grid is
right-censored (m_eps = inf) and the share of such replicates is reported. Following the S27 rule, m = N (exact
attention) is not part of the interpolation grid; it is only the sanity check (error 0).
Targets: the fixed grid {.20, .15, .10, .075, .05, .03}. Of these, .05 is the target S27 fixed before its sweep, and S27
chose it near the end-to-end question-row error of the four-anchor runs at m = N/4 (results/round1/S27/prereg.json
eps_grid.rationale); it is therefore NOT a target independent of N/4. What does not depend on N/4 is the whole error-vs-m
curve and the fixed grid read as a whole. The end-to-end target column (archived models only) is the circular target the
reviewer criticised, shown for continuity.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                     # noqa: E402

B = C.load_archived("b6_aggregate_archived", C.S / "code" / "round1" / "S27" / "b6_aggregate.py")
TARGETS = (0.20, 0.15, 0.10, 0.075, 0.05, 0.03)
PRE_TARGET = 0.05     # S27 prereg eps_grid.primary rel: fixed before the S27 sweep, chosen near the e2e N/4 question-row error
SELECTORS = ("first", "max4", "own")
REMAINDERS = ("zero", "drop")
METRICS = ("rel_q", "l2v_q", "rel", "l2v", "rel_q_med")
ARCHIVED = dict(items=tuple(range(8)), tasks=("fwe", "niah", "vt"), expected={"llama": 1344, "qwen": 1728},
                subsets={"test": ((4, 5, 6, 7), ("fwe", "niah", "vt"))})


def sanitize(x):
    """Strict JSON: non-finite floats become "inf" / "-inf" / null (as b6_aggregate.rnd)."""
    if isinstance(x, dict):
        return {k: sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [sanitize(v) for v in x]
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    if isinstance(x, np.integer):
        return int(x)
    return x


def load_archived_windows(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] != "question":
                continue
            rows.append(dict(model=r["model"], cluster=r["cluster"], seq=r["seq"], unit=r["unit"], window=r["window"],
                             layer=r["layer"], head_index=r["head_index"], m=r["m"], N=r["N"],
                             E={k[4:]: np.asarray(v, float) for k, v in r.items() if k.startswith("err.")}))
    return rows


def cluster_curves(wins, key):
    acc = defaultdict(list)
    for w in wins:
        acc[w["cluster"]].append(w["E"][key])
    return {c: np.mean(v, axis=0) for c, v in sorted(acc.items(), key=lambda kv: C.ckey(kv[0]))}


def curve_stats(cvm, ms):
    mean = B.te_dict(cvm)
    ci = [B.cluster_bootstrap({c: v[g] for c, v in cvm.items()})["ci95"] for g in range(len(ms))]
    per_task = {t: np.mean([v for c, v in cvm.items() if C.cluster_task(c) == t], axis=0).tolist()
                for t in sorted({C.cluster_task(c) for c in cvm})}
    return dict(mean=[float(x) for x in mean], ci95=ci, per_task=per_task)


def m_eps_stats(cvm, ms, eps, N):
    """m_eps on the aggregated curve, bootstrap CI and censoring shares (b6_aggregate machinery)."""
    m, flag = B.m_eps_one(ms, B.te_dict(cvm), eps)
    tasks = B.task_split(cvm)
    draws = B.draws_for(tasks)
    CB = np.mean([np.stack([cvm[c] for c in cs])[draws[t]].mean(axis=1) for t, cs in tasks.items()], axis=0)
    mb, fb = B.m_eps_batch(ms, CB, np.full(CB.shape[0], eps))
    curve = B.te_dict(cvm)
    reach = [g for g, e in enumerate(curve) if e <= eps]
    return dict(eps=eps, m=m if math.isfinite(m) else None, flag=flag, m_over_N=(m / N) if math.isfinite(m) else None,
                ci95=B.pct(mb), ci95_over_N=[x / N if math.isfinite(x) else None for x in B.pct(mb)],
                boot_right_censored_share=float((fb == 2).mean()), boot_left_censored_share=float((fb == 1).mean()),
                first_grid_point_reaching=ms[reach[0]] if reach else None,
                first_grid_fraction_reaching=(ms[reach[0]] / N) if reach else None)


def analyse(wins, ms, N, targets, extra_targets=None):
    out = dict(curves={}, m_eps={})
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in METRICS:
                key = f"{sel}.{rem}.{met}"
                if key not in wins[0]["E"]:
                    continue
                cvm = cluster_curves(wins, key)
                out["curves"][key] = curve_stats(cvm, ms)
                if met in ("rel_q", "l2v_q", "rel_q_med"):
                    ts = list(targets) + list((extra_targets or {}).get(met, ()))
                    out["m_eps"][key] = {f"{eps:g}": m_eps_stats(cvm, ms, eps, N) for eps in ts}
    return out


def load_rows_checked(root, model, items, tasks, expected, label):
    rows = C.load_rows(os.path.join(root, model, "summary.jsonl"))
    info = C.check_complete(rows, items, tasks, expected, label=label)
    for r in rows:
        if r["scalars"]["n_qrows"] <= 0:
            raise C.Incomplete(f"{label}: window without question rows {r['unit']} {r['window']}")
    nw = []
    for r in rows:
        s = r["scalars"]
        nw.append(dict(model=r["model"], cluster=r["cluster"], seq=r["seq_index"], task=r["task"], unit=r["unit"],
                       window=r["window"], layer=r["layer"], m=s["m"], N=s["N"], sanity=s["sanity.max_rel_at_N"],
                       n_qrows=s["n_qrows"], E={k[4:]: np.asarray(v, float) for k, v in s.items() if k.startswith("err.")}))
    return nw, info


def extended_block(nw, subsets, targets, extra):
    """Statistics of one model on the extended grid, for every named (items, tasks) subset."""
    grid = nw[0]["m"]
    N = nw[0]["N"]
    if any(w["m"] != grid or w["N"] != N for w in nw):
        raise C.Incomplete("budget grid or history length differs between windows")
    if grid[-1] != N:
        raise C.Incomplete("grid does not end at m = N")
    worst = max(w["sanity"] for w in nw)
    if worst > 1e-9:
        raise C.Incomplete(f"m = N is not exact (max rel {worst:.2e})")
    interp = [m for m in grid if m < N]                # S27 rule: m = N is not an interpolation point
    gi = [grid.index(m) for m in interp]
    for w in nw:
        w.setdefault("E_full", w["E"])
        w["E"] = {k: v[gi] for k, v in w["E_full"].items()}
    out = {}
    for sname, (items, tasks) in subsets.items():
        sub = [w for w in nw if w["seq"] in items and w["task"] in tasks]
        want = len(items) * len(tasks)
        if len({w["cluster"] for w in sub}) != want:
            raise C.Incomplete(f"subset {sname}: {len({w['cluster'] for w in sub})} clusters, expected {want}")
        res = analyse(sub, interp, N, targets, extra)
        res.update(m_grid=interp, N=N, windows=len(sub), clusters=want, items=sorted(items), tasks=sorted(tasks),
                   layers=len({w["layer"] for w in sub}),
                   n_qrows={t: sorted({w["n_qrows"] for w in sub if w["task"] == t}) for t in sorted(tasks)})
        res["at_m_eq_N_max_rel"] = max(w["sanity"] for w in sub)
        res["at_m_eq_N_mean_rel_q"] = {f"{sel}.{rem}": float(np.mean([w["E_full"][f"{sel}.{rem}.rel_q"][-1] for w in sub]))
                                      for sel in SELECTORS for rem in REMAINDERS}
        out[sname] = res
    return out


def parse_subsets(specs, items, tasks):
    """--subset name=i,j,...:t1,t2 (empty part = all items / all tasks of the collection)."""
    out = {"all": (tuple(items), tuple(tasks))}
    for spec in specs or ():
        name, _, rest = spec.partition("=")
        it, _, tk = rest.partition(":")
        its = tuple(int(x) for x in it.split(",") if x) or tuple(items)
        tks = tuple(x for x in tk.split(",") if x) or tuple(tasks)
        if not set(its) <= set(items) or not set(tks) <= set(tasks):
            raise C.Incomplete(f"subset {spec}: not inside the collection")
        out[name] = (its, tks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preset", choices=("archived",), help="archived captures: items 0-7 x fwe/niah/vt, S27 validation")
    ap.add_argument("--prereg", help="code/rebuttal/fresh_struct/prereg.json (items, tasks, expected counts)")
    ap.add_argument("--collection", help="with --prereg: setA | setB")
    ap.add_argument("--items", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--expect", default="", help="model=windows,... (required with --items/--tasks)")
    ap.add_argument("--subset", action="append", help="name=items:tasks, e.g. test=4,5,6,7: or fwe=:fwe")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--archived", default=str(C.S / "results/round1/S27"))
    args = ap.parse_args()
    C.assert_safe_out(args.out)
    models = [m for m in args.models.split(",") if m]
    if args.preset == "archived":
        spec = {m: dict(items=list(ARCHIVED["items"]), tasks=list(ARCHIVED["tasks"]), expected=ARCHIVED["expected"][m]) for m in models}
        extra_subsets = [f"{k}={','.join(map(str, v[0]))}:{','.join(v[1])}" for k, v in ARCHIVED["subsets"].items()]
    elif args.prereg:
        if not args.collection:
            raise SystemExit("--prereg needs --collection")
        spec = C.prereg_spec(args.prereg, "qrow_budget", args.collection, models)
        extra_subsets = []
    elif args.items and args.tasks and args.expect:
        exp = dict(kv.split("=") for kv in args.expect.split(","))
        spec = {m: dict(items=[int(x) for x in args.items.split(",")], tasks=args.tasks.split(","), expected=int(exp[m])) for m in models}
        extra_subsets = []
    else:
        raise SystemExit("give --preset archived, or --prereg/--collection, or --items/--tasks/--expect: item sets are never implied")
    agg = dict(targets=TARGETS, prereg_target=PRE_TARGET, prereg_target_note=(
        ".05 was fixed before the S27 sweep and chosen near the end-to-end question-row error at m = N/4 "
        "(results/round1/S27/prereg.json eps_grid.rationale); it is not independent of N/4"),
        mode=args.preset or ("prereg:" + args.collection if args.prereg else "explicit"),
        sources=dict(sweep=os.path.relpath(os.path.realpath(args.sweep), os.path.realpath(C.S))), spec=spec,
        archived={}, extended={}, completeness={}, validation={})
    arch_agg = arch_rows = None
    if args.preset == "archived":
        arch_agg = json.load(open(os.path.join(args.archived, "aggregate.json")))
        arch_rows = load_archived_windows(os.path.join(args.archived, "per_window.jsonl"))
        agg["sources"]["archived"] = os.path.relpath(args.archived, C.S)
    for model in models:
        sp = spec[model]
        subsets = parse_subsets(extra_subsets + (args.subset or []), sp["items"], sp["tasks"])
        extra = {}
        if arch_agg is not None:
            e2e_target = arch_agg["question"][model]["b_e2e_target"]["fixed_mean_1/4@a4"]["matched_mean"]
            extra = {"rel_q": (e2e_target,)}
            aw = [w for w in arch_rows if w["model"] == model]
            C.check_complete([dict(cluster=w["cluster"], layer=w["layer"], head=w["head_index"], window=w["window"]) for w in aw],
                             sp["items"], sp["tasks"], sp["expected"], label=f"S27 archived {model}")
            ms_a, N = aw[0]["m"], aw[0]["N"]
            agg["archived"][model] = {}
            for sname, (its, tks) in subsets.items():
                sub = [w for w in aw if w["seq"] in its and C.cluster_task(w["cluster"]) in tks]
                res = analyse(sub, ms_a, N, TARGETS, extra)
                res.update(m_grid=ms_a, N=N, windows=len(sub), clusters=len({w["cluster"] for w in sub}),
                           e2e_target_4anchor=e2e_target,
                           e2e_target_1anchor=arch_agg["question"][model]["b_e2e_target"]["fixed_mean_1/4"]["matched_mean"])
                agg["archived"][model][sname] = res
        nw, info = load_rows_checked(args.sweep, model, sp["items"], sp["tasks"], sp["expected"], label=f"qrow {model}")
        agg["completeness"][model] = info
        agg["extended"][model] = extended_block(nw, subsets, TARGETS, extra)
        if arch_agg is not None:
            for sname in subsets:
                for k in ("e2e_target_4anchor", "e2e_target_1anchor"):
                    agg["extended"][model][sname][k] = agg["archived"][model][sname][k]
            agg["validation"][model] = validate_archived(nw, aw, arch_agg["question"][model]["a_curves"],
                                                         agg["extended"][model]["all"], ms_a)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(sanitize(agg), fh, indent=1)
    print(json.dumps(dict(completeness=agg["completeness"], validation=agg["validation"]), indent=1))


def validate_archived(nw, aw, a_cur, ext_all, ms_a):
    """Per-window and a_curves comparison with S27; every new window must find its archived unit (no vacuous pass)."""
    grid = nw[0]["m"]
    interp = ext_all["m_grid"]
    ai = {(w["unit"], w["window"]): w for w in aw}
    worst_rel, worst_abs, n_cmp, n_win = 0.0, 0.0, 0, 0
    for w in nw:
        o = ai.get((w["unit"], "s16352.L32"))
        if o is None:
            raise C.Incomplete(f"archived S27 unit missing for {w['unit']}")
        n_win += 1
        idx = [grid.index(m) for m in o["m"]]
        for k, v in o["E"].items():
            x = w["E_full"][k][idx]
            worst_abs = max(worst_abs, float(np.abs(x - v).max()))
            worst_rel = max(worst_rel, float((np.abs(x - v) / np.maximum(np.abs(v), 1e-30)).max()))
            n_cmp += 1
    if n_win != len(aw) or n_cmp == 0:
        raise C.Incomplete(f"validation compared {n_win} of {len(aw)} archived windows")
    worst_curve = worst_ci = 0.0
    for k, v in a_cur.items():
        mine = np.asarray(ext_all["curves"][k]["mean"])[[interp.index(m) for m in ms_a]]
        worst_curve = max(worst_curve, float(np.abs(mine - np.asarray(v["mean"])).max()))
        for g, m in enumerate(ms_a):
            c = ext_all["curves"][k]["ci95"][interp.index(m)]
            worst_ci = max(worst_ci, abs(c[0] - v["ci95"][g][0]), abs(c[1] - v["ci95"][g][1]))
    return dict(windows_new=len(nw), windows_archived=len(aw), windows_compared=n_win,
                per_window_max_abs=worst_abs, per_window_max_rel=worst_rel, per_window_series_compared=n_cmp,
                a_curves_max_abs_diff_mean=worst_curve, a_curves_max_abs_diff_ci=worst_ci,
                archived_rounding="per_window.jsonl 7 significant digits; a_curves 6 significant digits",
                m_eq_N_max_rel=max(w["sanity"] for w in nw),
                passed=bool(worst_curve <= 1e-6 and worst_rel <= 1e-6))


if __name__ == "__main__":
    main()
