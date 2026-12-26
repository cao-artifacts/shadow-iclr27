"""S20: symmetric Table-1 aggregate on the TEST split (seqs 4-7) from the verbatim b0_sweep.py output.

Adds cluster=task:seq to every b0_sweep summary row, then uses the b4_aggregate.py statistics
(task-equal cluster means, cluster bootstrap within task, 2000 reps, seed 202609102) for:
  (a) levels: selector {anchor_mass, query_own_topk} x remainder {drop, anchor_only (zero-order),
      local8_exactexp (diagnostic), local8_p2} x six budgets: cluster mean, 95% CI, rows<=3%;
  (b) paired a-b at 1/128 and 1/16: anchor+zero - perquery+zero, anchor+drop - perquery+drop
      (plus two rows that re-derive numbers already in the paper);
  (c) budget matching: first budget at which anchor+zero is no higher than perquery+zero at 1/128;
  (R) regression vs results/b4_test (per-window err_mean on shared candidates + paper numbers).
Usage: python sym_aggregate.py --root results/round1/S20/b0_test --ref results/b4_test --out results/round1/S20/sym_aggregate
"""
from __future__ import annotations

import argparse, glob, json, os
from collections import defaultdict

import numpy as np

from b4_aggregate import FRACS, cluster_bootstrap, level_cluster_stat, paired_cluster_stat, table

SEL = ("anchor_mass", "query_own_topk")
APPROX = ("drop", "anchor_only", "local8_exactexp", "local8_p2")
TAG = {f: f"f{f:.6f}" for f in FRACS}
LAB = {f: f"1/{round(1 / f)}" for f in FRACS}
PAPER = {("gate.anchor_mass.f0.007812.anchor_only", "llama"): .0272, ("gate.anchor_mass.f0.007812.anchor_only", "qwen"): .0338,
         ("gate.anchor_mass.f0.007812.drop", "llama"): .0377, ("gate.anchor_mass.f0.007812.drop", "qwen"): .0450,
         ("gate.query_own_topk.f0.007812.drop", "llama"): .0239, ("gate.query_own_topk.f0.007812.drop", "qwen"): .0254}


def load(root, name="summary_shard*.jsonl"):
    rows = {}
    for path in sorted(glob.glob(os.path.join(root, "*", name))):
        for line in open(path):
            r = json.loads(line)
            r["cluster"] = f"{r['task']}:{r['seq_index']}"
            rows[(r["unit"], r["window"])] = r  # a resumed run never duplicates, but keep the last row if it did
    return list(rows.values())


def key(sel, approx, f):
    return f"gate.{sel}.{TAG[f]}.{approx}"


def ci(st):
    return f"[{st['ci95'][0]:+.4f},{st['ci95'][1]:+.4f}]" if st["ci95"] else "-"


def per_cluster_diff(rows, a, b, joint=False):
    """{cluster: mean over its windows of (a - b)}; joint: model-equal inside each cluster (b4_aggregate T2)."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per[r["cluster"]][r["model"] if joint else ""].append(r["err_mean"][a] - r["err_mean"][b])
    return {c: float(np.mean([np.mean(v) for _, v in sorted(d.items())])) for c, d in sorted(per.items())}


def paired_joint(rows, a, b):  # same as b4_aggregate T2 'joint': model-equal inside each cluster
    return cluster_bootstrap(per_cluster_diff(rows, a, b, joint=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(args.root)
    models = sorted({r["model"] for r in rows})
    by_m = {m: [r for r in rows if r["model"] == m] for m in models}
    rep = {"windows": len(rows), "per_model_windows": {m: len(v) for m, v in by_m.items()},
           "clusters": {m: len({r["cluster"] for r in v}) for m, v in by_m.items()}}
    md = [f"# S20 symmetric aggregate (test split, seqs 4-7)\n\nwindows {len(rows)} {rep['per_model_windows']}; "
          "cluster = task:seq, tasks weighted equally, 95% cluster bootstrap (b4_aggregate, 2000 reps, seed 202609102)"]

    # (a) levels
    lv, lines = {}, []
    for m in models:
        for s in SEL:
            for a in APPROX:
                for f in FRACS:
                    k = key(s, a, f)
                    st, le = level_cluster_stat(by_m[m], k), level_cluster_stat(by_m[m], k, "err_le03")
                    wm = float(np.mean([r["err_mean"][k] for r in by_m[m]]))
                    lv[f"{m}.{k}"] = dict(model=m, selector=s, remainder=a, budget=LAB[f], mean=st["estimate"], ci95=st["ci95"],
                                          le3=le["estimate"], window_mean=wm, clusters=st["clusters"])
                    lines.append([m, s, a, LAB[f], f"{st['estimate']:.4f}", ci(st), f"{le['estimate']:.3f}", f"{wm:.4f}"])
    rep["levels"] = lv
    md.append(table("(a) levels: cluster mean [95% CI], rows<=3% (cluster mean), plain window mean",
                    ["model", "selector", "remainder", "m/N", "mean", "ci95", "le3%", "window mean"], lines))

    # (b) paired differences
    pairs = []
    for f in (1 / 128, 1 / 16):
        pairs += [(key("anchor_mass", "anchor_only", f), key("query_own_topk", "anchor_only", f), f"{LAB[f]}: anchor+zero - perquery+zero"),
                  (key("anchor_mass", "drop", f), key("query_own_topk", "drop", f), f"{LAB[f]}: anchor+drop - perquery+drop")]
    pairs += [(key("anchor_mass", "anchor_only", 1 / 128), key("query_own_topk", "drop", 1 / 128), "1/128: anchor+zero - perquery+drop (paper +.0033/+.0084)"),
              (key("anchor_mass", "anchor_only", 1 / 128), key("anchor_mass", "drop", 1 / 128), "1/128: anchor+zero - anchor+drop (paper -.0105/-.0112)")]
    pd, lines = [], []
    for m in models + ["joint"]:
        for a, b, lab in pairs:
            st = paired_joint(rows, a, b) if m == "joint" else paired_cluster_stat(by_m[m], a, b)
            pc = per_cluster_diff(rows if m == "joint" else by_m[m], a, b, joint=m == "joint")
            n_pos, n_neg = sum(v > 0 for v in pc.values()), sum(v < 0 for v in pc.values())
            pd.append(dict(model=m, comparison=lab, a=a, b=b, estimate=st["estimate"], ci95=st["ci95"],
                           ci_excludes_zero=bool(st["ci95"] and (st["ci95"][0] > 0 or st["ci95"][1] < 0)),
                           n_clusters=len(pc), n_pos=int(n_pos), n_neg=int(n_neg), per_cluster=pc))
            lines.append([m, lab, f"{st['estimate']:+.4f}", ci(st), f"{n_pos}/{len(pc)}"])
    rep["paired"] = pd
    md.append(table("(b) paired a-b (cluster means of within-cluster window differences; negative = a better; "
                    "per-cluster values in the JSON)", ["model", "comparison", "estimate", "ci95", "items a>b"], lines))

    # (c) budget matching against perquery+zero at 1/128
    bm, lines = {}, []
    for m in models:
        ref_k = key("query_own_topk", "anchor_only", 1 / 128)
        target = lv[f"{m}.{ref_k}"]["mean"]
        steps, first_pt, first_ci = [], None, None
        for f in FRACS:
            k = key("anchor_mass", "anchor_only", f)
            st = paired_cluster_stat(by_m[m], k, ref_k)
            steps.append(dict(budget=LAB[f], anchor_zero_mean=lv[f"{m}.{k}"]["mean"], diff_vs_target=st["estimate"], ci95=st["ci95"]))
            if first_pt is None and lv[f"{m}.{k}"]["mean"] <= target:
                first_pt = LAB[f]
            if first_ci is None and st["ci95"] and st["ci95"][1] <= 0:
                first_ci = LAB[f]
            lines.append([m, LAB[f], f"{lv[f'{m}.{k}']['mean']:.4f}", f"{target:.4f}", f"{st['estimate']:+.4f}", ci(st)])
        bm[m] = dict(target_perquery_zero_1_128=target, first_budget_point_estimate=first_pt,
                     first_budget_ci_upper_le_0=first_ci, steps=steps)
    rep["budget_match"] = bm
    md.append(table("(c) budget matching: anchor+zero at m/N vs perquery+zero at 1/128 (target); diff = paired a-b",
                    ["model", "m/N", "anchor+zero", "target", "diff", "ci95"], lines))
    md.append("\nfirst budget where anchor+zero <= target (point estimate / paired CI upper <= 0): "
              + "; ".join(f"{m}: {v['first_budget_point_estimate']} / {v['first_budget_ci_upper_le_0']}" for m, v in bm.items()))

    # (R) regression vs results/b4_test (produced on GPU by b4_confirm.py with the same h2lab.py)
    ref = {(r["unit"], r["window"]): r for r in load(args.ref, "summary.jsonl")}
    shared = sorted(set(rows[0]["err_mean"]) & set(next(iter(ref.values()))["err_mean"]))
    per_win, worst, missing = [], [], 0
    for r in rows:
        q = ref.get((r["unit"], r["window"]))
        if q is None:
            missing += 1
            continue
        d = {k: abs(r["err_mean"][k] - q["err_mean"][k]) for k in shared}
        kmax = max(d, key=d.get)
        per_win.append(d[kmax])
        if d[kmax] > 1e-5:
            worst.append(dict(unit=r["unit"], window=r["window"], candidate=kmax, absdiff=d[kmax]))
    per_win = np.asarray(per_win)
    reg = dict(shared_candidates=shared, matched_windows=int(per_win.size), unmatched_windows=missing,
               ref_windows=len(ref), max_absdiff=float(per_win.max()), frac_windows_le_1e5=float(np.mean(per_win <= 1e-5)),
               windows_gt_1e5=sorted(worst, key=lambda x: -x["absdiff"])[:50], n_windows_gt_1e5=len(worst),
               n_windows_gt_1e4=int((per_win > 1e-4).sum()))
    reg["pass_window"] = bool(reg["max_absdiff"] <= 1e-4 and reg["frac_windows_le_1e5"] >= 0.99 and missing == 0 and len(ref) == len(rows))
    cm, lines = [], []
    for (k, m), paper in PAPER.items():
        est = level_cluster_stat(by_m[m], k)["estimate"]
        est_ref = level_cluster_stat([r for r in ref.values() if r["model"] == m], k)["estimate"]
        ok = f"{est:.4f}" == f"{paper:.4f}"
        cm.append(dict(model=m, candidate=k, test_b0=est, test_b4=est_ref, paper=paper, match_4dp=ok))
        lines.append([m, k, f"{est:.6f}", f"{est_ref:.6f}", f"{paper:.4f}", "yes" if ok else "NO"])
    reg["cluster_means"] = cm
    reg["pass_cluster"] = all(c["match_4dp"] for c in cm)
    rep["regression"] = reg
    md.append(table("(R) regression: cluster means vs results/b4_test and the paper (4 dp)",
                    ["model", "candidate", "this run", "b4_test", "paper", "4dp match"], lines))
    md.append(f"\nper-window err_mean, {len(shared)} shared candidates, {per_win.size} windows matched ({missing} unmatched): "
              f"max|diff| = {reg['max_absdiff']:.3e}; windows with max|diff|<=1e-5: {reg['frac_windows_le_1e5']:.4%}; "
              f">1e-4: {reg['n_windows_gt_1e4']}; PASS(window) = {reg['pass_window']}; PASS(cluster 4dp) = {reg['pass_cluster']}")
    with open(args.out + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
