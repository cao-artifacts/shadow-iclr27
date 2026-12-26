"""Fixed Chebyshev interval for S21 (4): B = model-level p99 of the per-row local r=8 max|t| in results/b0.

results/b0 is the development split (seqs 0-3, float32 GPU run). Every per-window npz holds
vec.local.r8.t_absmax (one value per query row, max over history keys of |t_ij|); the rows of all windows of
a model are pooled and the 0.99 quantile (numpy default, linear) is B. Prints JSON; --check compares with the
value pinned in e3_kernels.FIXED_B.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def compute(root=os.path.join(REPO, "results", "b0")):
    out = {}
    for model in ("llama", "qwen"):
        files = sorted(glob.glob(os.path.join(root, model, "*.npz")))
        rows, wmax = [], []
        for f in files:
            a = np.load(f)["vec.local.r8.t_absmax"]
            rows.append(a)
            wmax.append(float(a.max()))
        r = np.concatenate(rows)
        out[model] = dict(B=float(np.quantile(r, 0.99)), windows=len(files), rows=int(r.size),
                          row_median=float(np.median(r)), window_max_median=float(np.median(wmax)),
                          window_max_p99=float(np.quantile(wmax, 0.99)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    res = compute()
    print(json.dumps(res, indent=1))
    if args.check:
        sys.path.insert(0, HERE)
        import e3_kernels
        ok = all(res[m]["B"] == e3_kernels.FIXED_B[m] for m in res)
        print("FIXED_B pinned value matches:", ok)
        sys.exit(0 if ok else 1)
