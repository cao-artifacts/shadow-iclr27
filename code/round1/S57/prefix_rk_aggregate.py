"""Aggregate the S57 prefix-fit ResKV-style sweep (results/round1/S57/prefix_rk) into
results/round1/S57/prefix_rk_aggregate.{json,md}.

Statistics as S47 / capagg: window means averaged within a cluster (task:seq), clusters equal within a task, tasks equal;
95% CI = cluster bootstrap within task, 2000 resamples, seed 202609102; paired differences per window, then the same.
Sections: windows / regimes per model; levels of every cell; paired differences (prefix fit - S47 scratch, each ResKV
cell - zero-order, S47 scratch - zero-order); the S57 implementation gate of S47 (gap to a4 zero-order at 1/4 smaller
than the CI width, or better) re-evaluated for the prefix-fit port; regression of the zo / rk16off cells against the
S47 sweep (results/round1/S47/b6_baselines/<model>/summary.jsonl, same windows).
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))
sys.path.insert(0, str(REPO / "code" / "tools"))
sys.path.insert(0, str(REPO / "code" / "round1" / "S72"))
sys.path.insert(0, str(REPO / "code" / "round1" / "S18"))
import capagg  # noqa: E402
import budget_map as bm  # noqa: E402
import cost_ledger as cl  # noqa: E402
import prereg_analysis as pa  # noqa: E402


def prefill_frac_reskv_prefix(N, frac, r, n_a=4, fit=2048, iters=4, block=32, d=128):
    """Whole-prefill key-pair fraction of the anchor_gate_r3b rk arm (offset 0): first block and a final partial block
    dense; gated block = budget_map.pairs_terms('reskv_prefix') with the per-block refit (iters r s / 2, no new-key
    assignment) for s <= F and the new-key assignment (block r / 2) for s > F."""
    from fractions import Fraction
    F = block * max(1, fit // block)
    nb, tail = divmod(N, block)
    c = Fraction(block * (block + 1), 2)
    if tail:
        c += Fraction(tail * nb * block) + Fraction(tail * (tail + 1), 2)
    for b in range(1, nb):
        s = b * block
        m = cl.m_for_frac(s, frac)
        t = bm.pairs_terms("reskv_prefix", s, m, n_a=n_a, r=r, d=d, dv=d, Lb=block)
        t["centroid_fit_amortized"] = Fraction(iters * r * s * d, 2 * d) if s <= F else Fraction(0)
        t["new_key_assignment"] = Fraction(0) if s <= F else Fraction(block * r * d, 2 * d)
        c += sum(t.values())
    return float(c / cl.exact_pairs(N))

ROOT = REPO / "results" / "round1" / "S57" / "prefix_rk"
S47 = REPO / "results" / "round1" / "S47" / "b6_baselines"
OUT = REPO / "results" / "round1" / "S57"
MODELS = ("llama", "qwen")
TAGS = {"f0.007812": "1/128", "f0.062500": "1/16", "f0.250000": "1/4"}
CELLS = ("zo", "rk16off", "rkp16off", "rkp16", "rkp4off")
LABEL = {"zo": "zero-order (ours)", "rk16off": "ResKV-style r=16, gate off, per-block k-means on O (S47)",
         "rkp16off": "ResKV-style r=16, gate off, prefix fit (S57 e2e port)",
         "rkp16": "ResKV-style r=16, gate on, prefix fit (S57 e2e port)",
         "rkp4off": "ResKV-style r=4, gate off, prefix fit (S57 e2e port)"}


def load(root, model):
    rows = []
    with open(root / model / "summary.jsonl") as fh:
        rows.extend(json.loads(x) for x in fh)
    return rows


def stat(s):
    return dict(estimate=s["estimate"], ci95=s["ci95"], clusters=s["clusters"])


def main(argv=None):
    import argparse
    global ROOT, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT), help="sweep root (default results/round1/S57/prefix_rk)")
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    ROOT, OUT = Path(args.root), Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(source="results/round1/S57/prefix_rk", windows={}, regimes={}, levels={}, paired={}, gate={}, regression={})
    for model in MODELS:
        rows = load(ROOT, model)
        res["windows"][model] = len(rows)
        res["regimes"][model] = dict(Counter("refit" if r["scalars"]["regime"] == 0 else "frozen" for r in rows))
        for tag in TAGS:
            for c in CELLS:
                res["levels"][f"{model}|a4.{tag}.{c}"] = stat(capagg.level_cluster_stat(rows, f"a4.{tag}.{c}"))
            for a, b in (("rkp16off", "rk16off"), ("rkp16", "rk16off"), ("rkp16off", "zo"), ("rkp16", "zo"),
                         ("rkp4off", "zo"), ("rk16off", "zo")):
                res["paired"][f"{model}|a4.{tag}.{a}-{b}"] = stat(
                    capagg.paired_cluster_stat(rows, f"a4.{tag}.{a}", f"a4.{tag}.{b}"))
        # S47's S57 gate on the prefix-fit port: a4, m = N/4, gap to zero-order vs the width of its paired CI
        for c in ("rkp16off", "rkp16", "rkp4off", "rk16off"):
            p = res["paired"][f"{model}|a4.f0.250000.{c}-zo"]
            lo, hi = p["ci95"]
            res["gate"][f"{model}|{c}"] = dict(gap=p["estimate"], ci95=p["ci95"], ci_width=hi - lo,
                                               gap_below_width_or_better=bool(p["estimate"] < hi - lo))
        # regression against S47 (same windows)
        ref = {(r["unit"], r["window"]): r for r in load(S47, model)}
        worst = {}
        n_match = 0
        for r in rows:
            q = ref.get((r["unit"], r["window"]))
            if q is None:
                continue
            n_match += 1
            for tag in TAGS:
                for c in ("zo", "rk16off"):
                    key = f"a4.{tag}.{c}"
                    dv = abs(r["err_mean"][key] - q["err_mean"][key])
                    worst[key] = max(worst.get(key, 0.0), dv)
        res["regression"][model] = dict(matched_windows=n_match, max_abs_window_mean_diff=worst)
    res["gate_all_models"] = {c: all(res["gate"][f"{m}|{c}"]["gap_below_width_or_better"] for m in MODELS)
                              for c in ("rkp16off", "rkp16", "rkp4off", "rk16off")}
    # what-if (NOT the registered trigger): 17b's s60_best_remainder_trigger evaluated on the e2e port's operator error
    # (this sweep) and the port's whole-prefill key-pair cost at N = 16384; the registered trigger uses S47's rows
    # (per-block k-means, cost 1.127) and stays false (results/round1/S47/aggregate.json -> judgments.s60_trigger).
    costs = {"rkp16off": prefill_frac_reskv_prefix(16384, 0.25, 16), "rkp16": prefill_frac_reskv_prefix(16384, 0.25, 16),
             "rkp4off": prefill_frac_reskv_prefix(16384, 0.25, 4)}
    cost_zo = float(bm.prefill_frac("ours", 16384, 0.25, n_a=4, remainder="mean"))
    rows = {}
    for c in ("rkp16off", "rkp16", "rkp4off"):
        rows[c] = {}
        for m in MODELS:
            p = res["paired"][f"{m}|a4.f0.250000.{c}-zo"]
            lev = res["levels"][f"{m}|a4.f0.250000.zo"]["estimate"]
            rows[c][m] = dict(ci95_diff=p["ci95"], rel_improvement=-p["estimate"] / lev, cost_frac=costs[c])
    res["s60_trigger_whatif_prefix_port"] = dict(
        note="what-if only: the registered S60 (3) trigger is S47's (per-block k-means rows) and is false",
        cost_zero_order_a4_quarter=cost_zo, inputs=rows, result=pa.s60_best_remainder_trigger(rows, cost_zo),
        prereg_analysis_sha256=hashlib.sha256((REPO / "code/round1/S18/prereg_analysis.py").read_bytes()).hexdigest())
    res["code_sha256"] = {p: hashlib.sha256((REPO / p).read_bytes()).hexdigest() for p in (
        "code/round1/S57/s57_prefix_rk.py", "code/round1/S57/prefix_rk_aggregate.py", "code/anchor/anchor_gate_r3b.py",
        "code/anchor/b6_baselines.py")}
    (OUT / "prefix_rk_aggregate.json").write_text(json.dumps(res, indent=1))
    # markdown
    L = ["# S57 prefix-fit ResKV-style port vs S47 (operator level, test split)", "",
         f"windows: {res['windows']}; regimes: {res['regimes']}", "",
         "window-mean L2/Vmax error, cluster mean [95% CI] (capagg); selector 4-anchor", "",
         "| model | budget | " + " | ".join(LABEL[c] for c in CELLS) + " |", "|---|---|" + "---|" * len(CELLS)]
    for model in MODELS:
        for tag, lab in TAGS.items():
            cells = []
            for c in CELLS:
                s = res["levels"][f"{model}|a4.{tag}.{c}"]
                cells.append(f"{s['estimate']:.4f} [{s['ci95'][0]:.4f},{s['ci95'][1]:.4f}]")
            L.append(f"| {model} | {lab} | " + " | ".join(cells) + " |")
    L += ["", "paired differences (a - b), cluster mean [95% CI]", "", "| model | budget | pair | diff |", "|---|---|---|---|"]
    for key, s in res["paired"].items():
        model, rest = key.split("|")
        parts = rest.split(".", 3)                                  # a4, f0, 250000, pair
        tag, pair = parts[1] + "." + parts[2], parts[3]
        L.append(f"| {model} | {TAGS[tag]} | {pair} | {s['estimate']:+.4f} [{s['ci95'][0]:+.4f},{s['ci95'][1]:+.4f}] |")
    L += ["", "S47's S57 gate (a4, 1/4: gap to zero-order < CI width, or better):", ""]
    for key, s in res["gate"].items():
        L.append(f"- {key}: gap {s['gap']:+.5f}, CI width {s['ci_width']:.5f}, pass={s['gap_below_width_or_better']}")
    L += ["", f"regression vs S47 (same windows): {json.dumps(res['regression'])}"]
    w = res["s60_trigger_whatif_prefix_port"]
    L += ["", "S60 (3) trigger rule of 17b evaluated on the e2e port (what-if, not the registered trigger): "
          + json.dumps(w["result"]) + f"; whole-prefill key-pair cost at N=16384: "
          + ", ".join(f"{c} {v['llama']['cost_frac']:.5f}" for c, v in w["inputs"].items())
          + f" vs zero-order {w['cost_zero_order_a4_quarter']:.5f}"]
    (OUT / "prefix_rk_aggregate.md").write_text("\n".join(L) + "\n")
    if not args.quiet:
        print("\n".join(L))


if __name__ == "__main__":
    main()
