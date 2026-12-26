#!/usr/bin/env python3
"""S50: bracket [H_lo, H_hi] for the true threshold H*(n) of a uniform guarantee (degree_table.json).

H*(n) is the largest half-width at which some polynomial of degree n keeps |p(t)e^{-t} - 1| <= eps on the whole
interval [-H, H]. Upper side: pointwise_degree.py stores H_grid_hi with E_grid(H_grid_hi) > eps; the grid can only
understate the continuous error, so H*(n) < H_hi = H_grid_hi. Lower side: here we find H_lo(n) at which the
grid-optimal polynomial meets eps on the whole interval, certified through its endpoints and all its stationary
points (pointwise_degree.continuous_error, 70-digit arithmetic; a numerical certificate, not interval arithmetic),
so that polynomial witnesses H*(n) >= H_lo(n). Output: results/round1/S50/degree_bracket.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pointwise_degree as PD  # noqa: E402


def job(row):
    n, eps, Hg, Hh = row["n"], row["eps"], row["H_grid"], row["H_grid_hi"]
    if n == 0 or not math.isfinite(Hg):
        return dict(n=n, eps=eps, H_grid=Hg, H_hi=Hh, H_lo=Hg, note="closed form" if n == 0 else "censored")
    E1 = PD.minimax_rel(n, Hg - 0.01)[0]
    slope = (math.log(eps) - math.log(E1)) / 0.01
    gap = max(row.get("dense_gap", 0.0), 1e-9)
    dH = 2 * gap / max(slope, 1e-6)
    for _ in range(30):
        H1 = Hg - dH
        E, c, _ = PD.minimax_rel(n, H1)
        Ec = PD.continuous_error(c, H1)
        if Ec <= eps:
            return dict(n=n, eps=eps, H_grid=Hg, H_hi=Hh, H_lo=H1, E_grid_lo=E, E_cont_lo=Ec, slope_logE=slope)
        dH *= 2
    raise RuntimeError(f"no lower bracket for n={n}, eps={eps}")


def main():
    ap = argparse.ArgumentParser()
    root = os.environ.get("ICLR_RANK_ROOT", ".")
    ap.add_argument("--degree", default=os.path.join(root, "results/round1/S50/degree_table.json"))
    ap.add_argument("--out", default=os.path.join(root, "results/round1/S50/degree_bracket.json"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    deg = json.load(open(a.degree))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(job, sorted(deg["rows"], key=lambda r: -r["n"])))
    rows.sort(key=lambda r: (r["eps"], r["n"]))
    fin = [r for r in rows if r["n"] > 0 and math.isfinite(r["H_grid"])]
    out = dict(description=__doc__.strip().splitlines()[0], rows=rows,
               max_width_gap=max(2 * (r["H_hi"] - r["H_lo"]) for r in fin),
               degree_table_sha256=hashlib.sha256(open(a.degree, "rb").read()).hexdigest(),
               code_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), elapsed_s=time.time() - t0)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out}; largest width gap 2(H_hi - H_lo) = {out['max_width_gap']:.2e}")


if __name__ == "__main__":
    main()
