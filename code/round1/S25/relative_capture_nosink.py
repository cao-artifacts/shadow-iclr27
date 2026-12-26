"""S25 supplement for S62 (T3): per-query ratio of the history mass captured by the anchor's exact set to that
captured by the query's own top-m set, with and without the sink positions 0-3 (test split, L = 32, quarter +
late, first anchor, m = N/128 and N/64). Pooled medians and the share of queries with ratio >= .8.
Usage: source code/env.sh; python code/round1/S25/relative_capture_nosink.py --out results/round1/S25/b7_shared/relative_capture_test.json
"""
import argparse, glob, json, os
import numpy as np
import aggregate_b7 as ag
import b7_shared_set as b7

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()
root = os.path.join(b7.REPO, "results", "round1", "S25", "b7_shared", "test")
out = {}
for model in ag.MODELS:
    paths = sorted(glob.glob(os.path.join(root, model, "*.quarter.npz")) + glob.glob(os.path.join(root, model, "*.late.npz")))
    res = {}
    for t in (ag.T128, ag.T64):
        r_all, r_ns, a_ns, o_ns = [], [], [], []
        for p in paths:
            with np.load(p) as z:
                A = z[f"vec.rows.first.{t}"].astype(np.float64)
                O = z[f"vec.rows.own.{t}"].astype(np.float64)
            cap = 1 - A[ag.AF["pi_out"]]
            r_all.append(cap / np.maximum(O[ag.OF["pi_in"]], 1e-30))
            r_ns.append(A[ag.AF["pi_in_nosink"]] / np.maximum(O[ag.OF["pi_in_nosink"]], 1e-30))
            a_ns.append(A[ag.AF["pi_in_nosink"]]); o_ns.append(O[ag.OF["pi_in_nosink"]])
        r_all, r_ns, a_ns, o_ns = map(np.concatenate, (r_all, r_ns, a_ns, o_ns))
        res[ag.FLAB[t]] = dict(windows=len(paths), queries=int(r_all.size),
                               ratio_with_sink_median=float(np.median(r_all)), ratio_with_sink_ge_0_8=float(np.mean(r_all >= .8)),
                               ratio_nosink_median=float(np.median(r_ns)), ratio_nosink_ge_0_8=float(np.mean(r_ns >= .8)),
                               anchor_nosink_capture_median=float(np.median(a_ns)), own_nosink_capture_median=float(np.median(o_ns)),
                               ratio_of_nosink_means=float(a_ns.mean() / o_ns.mean()))
    out[model] = res
with open(args.out, "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
