"""S20: diagnose the test windows whose per-window err_mean differs from results/b4_test by more than 1e-5.

For each listed window and gate candidate (anchor_mass rule), recompute the anchor softmax weights wa exactly as
h2lab.analyze_window does (fp32 on CPU, the S20 setting) and in fp64, then report the budget m, the gap between
the m-th and (m+1)-th largest weight, and whether the fp32 and fp64 top-m sets differ. A set that changes
between precisions (or a near-zero gap) means the difference comes from a top-m tie, not from the implementation.
Usage: python tie_diag.py --captures data/captures --agg SYM_AGGREGATE.json --out FILE.json
"""
from __future__ import annotations

import argparse, json, os, re

import torch

import h2lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--agg", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    rows = json.load(open(args.agg))["regression"]["windows_gt_1e5"]
    rep = []
    for w in rows:
        model, rest = w["unit"].split(".", 1)
        task_seq, layer, head = re.fullmatch(r"(.+)\.L(\d+)\.h(\d+)", rest).groups()
        path = os.path.join(args.captures, model, f"{task_seq}.L{layer}.pt")
        frac = float(re.search(r"\.f([0-9.]+)\.", w["candidate"]).group(1))
        for head_index in (0, 1):
            q, k, v, scale, meta = h2lab.load_capture(path, head_index, "cpu", torch.float32)
            if meta["original_head_id"] == int(head):
                break
        start, length = dict((n, (s, L)) for n, s, L in h2lab.window_spec(q.shape[0]))[w["window"]]
        out = dict(w, start=start, history=start)
        tops = {}
        for name, dt in (("fp32", torch.float32), ("fp64", torch.float64)):
            a, kh = q[start].to(dt), k[:start].to(dt)
            wa = torch.softmax(scale * (kh @ a), dim=0)
            m = max(1, int(round(frac * start)))
            vals, idx = torch.sort(wa, descending=True)
            tops[name] = set(idx[:m].tolist())
            out[f"{name}.m"] = m
            out[f"{name}.w_m"] = float(vals[m - 1])
            out[f"{name}.w_m1"] = float(vals[m])
            out[f"{name}.rel_gap"] = float((vals[m - 1] - vals[m]) / vals[m - 1])
            # how many keys lie within a relative 1e-5 band around the m-th weight (fp32 resolution ~6e-8)
            out[f"{name}.n_within_1e-5_of_wm"] = int(((wa - vals[m - 1]).abs() <= 1e-5 * vals[m - 1]).sum())
        out["topm_sets_differ_fp32_vs_fp64"] = tops["fp32"] != tops["fp64"]
        out["n_keys_swapped"] = len(tops["fp32"] ^ tops["fp64"]) // 2
        rep.append(out)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
