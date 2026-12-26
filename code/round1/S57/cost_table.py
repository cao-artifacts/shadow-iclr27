"""Whole-prefill cost of the S57 arms of anchor_gate_r3b in both ledgers of S09 (key pairs = the cost_pairs the gate
reports; tight MACs), at N = 16384 and over the 400 end-to-end inputs (results/e2e_r2 exact units), for S60's cost column
and its <= 1% check (round-1 plan step S57).

Block structure as anchor_gate_r3b (offset 0): first block and a final partial block dense; gated block = the r3 ledger
(code/tools/cost_ledger.py) plus the S72 terms (code/round1/S72/budget_map.py): quoka_style overhead; momentkv_prefix;
reskv_prefix with the per-block refit (iters r s d MACs) for s <= F = 2048 and the new-key assignment (L r d) after.

    python3 code/round1/S57/cost_table.py --out results/round1/S57/cost_table.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S72"))
import budget_map as bm  # noqa: E402
import cost_ledger as cl  # noqa: E402

D = DV = 128
L = 32
FIT = 2048
ITERS = 4
ARMS = {   # arm -> (method, remainder, n_a, r)
    "fixed_mean_1/4@a4": ("ours", "mean", 4, None),
    "fixed_drop_1/4@a4": ("ours", "drop", 4, None),
    "quoka_mean_1/4": ("quoka_style", "mean", 4, None),
    "quoka_drop_1/4": ("quoka_style", "drop", 4, None),
    "fixed_rk16off_1/4@a4 (= fixed_rk16_1/4@a4)": ("reskv_prefix", None, 4, 16),
    "fixed_rk4off_1/4@a4": ("reskv_prefix", None, 4, 4),
    "fixed_m1u_1/4@a4": ("momentkv_prefix", None, 4, None),
}


def block_cost(method, remainder, n_a, r, s, m, ledger):
    F = L * max(1, FIT // L)
    if ledger == "pairs":
        kw = dict(n_a=n_a, d=D, dv=DV, Lb=L)
        if method in ("ours", "quoka_style"):
            return sum(bm.pairs_terms(method, s, m, remainder=remainder, **kw).values())
        if method == "momentkv_prefix":
            return sum(bm.pairs_terms(method, s, m, **kw).values())          # new keys = L on the offset-0 grid
        t = bm.pairs_terms(method, s, m, r=r, **kw)
        t["centroid_fit_amortized"] = Fraction(ITERS * r * s * D, 2 * D) if s <= F else Fraction(0)
        t["new_key_assignment"] = Fraction(0) if s <= F else Fraction(L * r * D, 2 * D)
        return sum(t.values())
    kw = dict(n_a=n_a, d=D, dv=DV, Lb=L)
    if method in ("ours", "quoka_style"):
        return sum(bm.mac_terms(method, s, m, remainder=remainder, **kw).values())
    if method == "momentkv_prefix":
        return sum(bm.mac_terms(method, s, m, **kw).values())
    t = bm.mac_terms(method, s, m, r=r, **kw)
    t["centroid_fit_amortized"] = ITERS * r * s * D if s <= F else 0
    t["new_key_assignment"] = 0 if s <= F else L * r * D
    return sum(t.values())


def prefill(arm, N, ledger, frac=0.25):
    method, remainder, n_a, r = ARMS[arm]
    nb, tail = divmod(N, L)
    L0 = min(L, N)
    if ledger == "pairs":
        tot = Fraction(L0 * (L0 + 1), 2)
        dense = Fraction(N * (N + 1), 2)
        if tail and nb:
            tot += Fraction(tail * nb * L) + Fraction(tail * (tail + 1), 2)
    else:
        tot = (L0 * (L0 + 1) // 2) * 2 * D
        _, dense = cl.prefill_tight_macs(N, 4, "mean", frac=frac)
        if tail and nb:
            tot += tail * 2 * D * nb * L + (tail * (tail + 1) // 2) * 2 * D
    for b in range(1, nb):
        s = b * L
        tot += block_cost(method, remainder, n_a, r, s, cl.m_for_frac(s, frac), ledger)
    return float(Fraction(tot) / Fraction(dense))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S57", "cost_table.json"))
    a = ap.parse_args(argv)
    lens = bm.e2e_lengths()
    out = dict(n16384={}, e2e={}, quoka_vs_a4={}, note=__doc__.split("\n\n")[1].replace("\n", " "))
    for ledger in ("pairs", "macs"):
        out["n16384"][ledger] = {arm: prefill(arm, 16384, ledger) for arm in ARMS}
        for run, ns in lens.items():
            cache = {n: {arm: prefill(arm, n, ledger) for arm in ARMS} for n in sorted(set(ns))}
            out["e2e"][f"{run}|{ledger}"] = {arm: sum(cache[n][arm] for n in ns) / len(ns) for arm in ARMS}
            rel_m = [cache[n]["quoka_mean_1/4"] / cache[n]["fixed_mean_1/4@a4"] - 1 for n in ns]
            rel_d = [cache[n]["quoka_drop_1/4"] / cache[n]["fixed_drop_1/4@a4"] - 1 for n in ns]
            out["quoka_vs_a4"][f"{run}|{ledger}"] = dict(
                n_inputs=len(ns), N_min=min(ns), N_max=max(ns),
                mean_rel_max=max(rel_m), mean_rel_min=min(rel_m), drop_rel_max=max(rel_d), drop_rel_min=min(rel_d),
                all_within_1pct=bool(max(map(abs, rel_m + rel_d)) <= 0.01))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out["n16384"].items():
        print(k, {a_: round(x, 5) for a_, x in v.items()})
    for k, v in out["e2e"].items():
        print(k, {a_: round(x, 5) for a_, x in v.items()})
    for k, v in out["quoka_vs_a4"].items():
        print(k, v)


if __name__ == "__main__":
    main()
