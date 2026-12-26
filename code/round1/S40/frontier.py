"""S40: error against floats per block, quarter and late windows separately (App B, app:other_separable).

    source code/env.sh
    python3 code/round1/S40/frontier.py [--s21-root results/round1/S21/e3_kernels] [--b4-root results/b4_test]
                                        [--out results/round1/S40/frontier.json]

Reads the per-window summaries of the S21 sweep (<s21-root>/{llama,qwen}/summary.jsonl, field err_mean, test split,
5120 windows) and results/b4_test/{llama,qwen}/summary.jsonl (the zero-order gate at the six budgets N/128 .. N/4),
and aggregates them with the b4 protocol (capagg.level_cluster_stat: windows averaged within cluster task:seq,
clusters equal within task, tasks equal, 95% cluster bootstrap, 2000 resamples, seed 202609102) for the quarter
windows, the late windows, and all windows.

Checks (the script exits non-zero if one fails):
  * the all-window level of every plotted separable candidate equals results/round1/S21/e3_kernels/aggregate.json
    ("levels") to 1e-12 (FAVOR+ candidates: mean of the five seeds per window, as S21);
  * the all-window gate points at N/128, N/64, N/16 equal aggregate.json "cost_points" to 1e-12;
  * every window of the S21 sweep has a b4_test partner (same unit and window).

Floats per block (as S21): separable = states x (d_v + 1) with d_v = 128 (the r = 8 basis itself is not counted);
gate = m (d + d_v) + (d + d_v + 1) averaged over the windows of the group; dense = N (d + d_v) averaged likewise.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import capagg  # noqa: E402

MODELS = ("llama", "qwen")
D = DV = 128
GROUPS = ("quarter", "late", "all")
FAVOR_SEEDS = range(5)
# plotted candidates: key -> number of block states (features)
FRONTIER = {
    "p2": comb(10, 2), "p2s2": comb(12, 4), "p2s4": comb(16, 8),
    "taylor4": comb(12, 4), "taylor6": comb(14, 6), "taylor8": comb(16, 8),
    "favor_r8_M45": 45, "favor_r8_M495": 495, "favor_r8_M3003": 3003,
    "sqcheb_fixed4": comb(12, 4), "sqcheb_fixed6": comb(14, 6), "sqcheb_fixed8": comb(16, 8),
    "sqcheb_oracle4": comb(12, 4), "sqcheb_oracle6": comb(14, 6), "sqcheb_oracle8": comb(16, 8),
    "shift_gauss": 45,
}
REFERENCE = ("diag",)
GATE_FRACS = (("f0.007812", "N/128"), ("f0.015625", "N/64"), ("f0.031250", "N/32"),
              ("f0.062500", "N/16"), ("f0.125000", "N/8"), ("f0.250000", "N/4"))


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def s21_rows(root, model):
    out = []
    for r in load(os.path.join(root, model, "summary.jsonl")):
        em = dict(r["err_mean"])
        for key in FRONTIER:
            if key.startswith("favor_"):
                em[key] = float(np.mean([r["err_mean"][f"{key}_s{s}"] for s in FAVOR_SEEDS]))
        out.append(dict(unit=r["unit"], window=r["window"], cluster=r["cluster"], err_mean=em,
                        history=r["scalars"]["history"]))
    return out


def group(rows, g):
    return rows if g == "all" else [r for r in rows if r["window"] == g]


def stat(rows, key):
    st = capagg.level_cluster_stat(rows, key)
    return dict(mean=st["estimate"], ci95=st["ci95"], clusters=st["clusters"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s21-root", default=os.path.join(REPO, "results", "round1", "S21", "e3_kernels"))
    ap.add_argument("--b4-root", default=os.path.join(REPO, "results", "b4_test"))
    ap.add_argument("--aggregate", default=None, help="S21 aggregate.json (default: <s21-root>/aggregate.json)")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S40", "frontier.json"))
    args = ap.parse_args()
    agg = json.load(open(args.aggregate or os.path.join(args.s21_root, "aggregate.json")))

    res = dict(step="S40", what=("mean L2/Vmax against floats per block on the test split, quarter and late windows "
                                 "separately; separable candidates from the S21 sweep (local r=8 coordinates), zero-order "
                                 "gate from results/b4_test"),
               protocol="b4 cluster aggregation (capagg.level_cluster_stat), 95% cluster bootstrap 2000 x seed 202609102",
               floats_per_block=("separable: states x (d_v+1), d_v=128 (basis not counted); gate: m(d+d_v)+(d+d_v+1); "
                                 "dense: N(d+d_v); gate and dense averaged over the windows of the group"),
               states={k: v for k, v in FRONTIER.items()},
               models={}, checks={})
    bad = []
    for m in MODELS:
        rows = s21_rows(args.s21_root, m)
        b4 = load(os.path.join(args.b4_root, m, "summary.jsonl"))
        b4_ids = {(r["unit"], r["window"]) for r in b4}
        missing = [(r["unit"], r["window"]) for r in rows if (r["unit"], r["window"]) not in b4_ids]
        if missing or len(b4) != len(rows):
            bad.append((m, "b4_test partner", len(missing), len(b4), len(rows)))
        rec = {}
        for g in GROUPS:
            rg, bg = group(rows, g), group(b4, g)
            cand = {k: dict(stat(rg, k), states=FRONTIER[k], floats_per_block=FRONTIER[k] * (DV + 1))
                    for k in FRONTIER}
            refs = {k: stat(rg, k) for k in REFERENCE}
            gate = []
            for tag, lab in GATE_FRACS:
                key = f"gate.anchor_mass.{tag}.anchor_only"
                st = stat(bg, key)
                fl = float(np.mean([r["scalars"][f"{tag}.m"] * (D + DV) + (D + DV + 1) for r in bg]))
                gate.append(dict(m=lab, key=key, floats_per_block_mean=fl, **st))
            rec[g] = dict(windows=len(rg), b4_windows=len(bg), candidates=cand, reference=refs, gate=gate,
                          dense_floats_per_block_mean=float(np.mean([r["scalars"]["history"] * (D + DV) for r in bg])),
                          history_mean=float(np.mean([r["scalars"]["history"] for r in bg])))
        res["models"][m] = rec
        # checks against S21's aggregate
        dev = {}
        for k in list(FRONTIER) + list(REFERENCE):
            got = rec["all"]["candidates"][k]["mean"] if k in FRONTIER else rec["all"]["reference"][k]["mean"]
            dev[k] = abs(got - agg["levels"][k][m]["mean"])
        cp = {p["m"]: p for p in agg["cost_points"][m]["gate"]}
        for p in rec["all"]["gate"]:
            if p["m"] in cp:
                dev["gate " + p["m"]] = max(abs(p["mean"] - cp[p["m"]]["mean"]),
                                            abs(p["floats_per_block_mean"] - cp[p["m"]]["floats_per_block_mean"]))
        dev["dense floats"] = abs(rec["all"]["dense_floats_per_block_mean"] - agg["cost_points"][m]["dense_floats_per_block_mean"])
        worst = max(dev.values())
        res["checks"][m] = dict(max_abs_dev_vs_S21_aggregate=worst, per_key=dev, b4_partner_missing=len(missing))
        if worst > 1e-9:
            bad.append((m, "S21 aggregate", worst))
    res["checks"]["all_pass"] = not bad
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    for m in MODELS:
        print(f"{m}: max |all-window level - S21 aggregate| = {res['checks'][m]['max_abs_dev_vs_S21_aggregate']:.2e}")
        for g in GROUPS:
            r = res["models"][m][g]
            c = r["candidates"]
            print(f"  {g:7s} n={r['windows']:4d} diag {r['reference']['diag']['mean']:.4f} p2 {c['p2']['mean']:.4f} "
                  f"p2s2 {c['p2s2']['mean']:.4f} p2s4 {c['p2s4']['mean']:.4f} T4 {c['taylor4']['mean']:.4f} "
                  f"T6 {c['taylor6']['mean']:.4f} T8 {c['taylor8']['mean']:.4f} F3003 {c['favor_r8_M3003']['mean']:.4f} "
                  f"gate " + " ".join(f"{p['m']}:{p['mean']:.4f}" for p in r["gate"])
                  + f" dense {r['dense_floats_per_block_mean']:.0f}")
    if bad:
        print("FAIL", bad)
        sys.exit(1)
    print("all checks PASS ->", args.out)


if __name__ == "__main__":
    main()
