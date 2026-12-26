"""S25 supplement: per-task breakdown of the pre-registered reading quantities (test split) and a check of how
many distinct filler texts the synthetic clusters hold at each position.

Why: at the quarter and pre-question positions the four test items of NIAH (and of VT) share the same filler
text (shift-invariant 8-gram overlap 1.0), so their clusters are near-replicates and the cluster intervals of
the synthetic-only pre-question position are conditional on very few distinct texts. This script reports, per
task, the task mean of each reading quantity and whether its sign agrees across tasks.
Quantities (first anchor unless noted, zero-order remainder):
  L=32  Q3/Q1 of the full error at N/64 (rule b), capture median at N/128 (rule a2), capture Q4/Q1 (a3),
        p_a-weighted top-2m persistence of non-sink ranks 1-32 at N/128 (a1), max4 late Q2-Q4 reduction at N/64;
  L=256 e^hist (rows 192-255) - (rows 1-31) and full (rows 192-255) - (rows 1-31) at N/64 (rule c'),
        (vi) rows 225-255 full error at D = 0/32/96/224 and D224 - D0 at N/64.
Filler check: shift-invariant 8-gram overlap of item 4's block with items 5-7 (+-512 tokens) per task and position.
Usage: source code/env.sh; python code/round1/S25/per_task_breakdown.py --out results/round1/S25/b7_shared/per_task_test.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

import aggregate_b7 as ag
import b7_shared_set as b7

T128, T64 = ag.T128, ag.T64


def filler_overlap(model):
    run = b7.RUNS[model]
    out = {}
    for task in b7.SYNTH:
        X = {i: np.load(os.path.join(b7.REPO, "data", "wl", run, f"{task}_{i}.npy")) for i in range(4, 8)}
        for pos, (lo, hi) in (("quarter", (4096, 4352)), ("preq", (16064, 16320)), ("late", (16128, 16384))):
            ga = set(tuple(X[4][i:i + 8]) for i in range(lo, hi - 8))
            fr = []
            for j in (5, 6, 7):
                b = X[j]
                gb = set(tuple(b[i:i + 8]) for i in range(max(0, lo - 512), min(len(b), hi + 512) - 8))
                fr.append(len(ga & gb) / len(ga))
            out[f"{task}.{pos}"] = [round(x, 3) for x in fr]
    return out


def per_task(metas, arrays):
    idx = defaultdict(list)
    for i, m in enumerate(metas):
        idx[(m["pos"], m["L"], m["task"])].append(i)
    tasks = sorted({m["task"] for m in metas})
    res = {}

    def tm(sel, fn):
        return float(np.mean([fn(arrays[i], metas[i]) for i in sel]))

    for task in tasks:
        r = {}
        for pos in ("quarter", "late", "preq"):
            s32, s256 = idx[(pos, 32, task)], idx[(pos, 256, task)]
            if not s32:
                continue
            q = np.mean([ag.quart(arrays[i][f"err.first.{T64}.zo"].astype(np.float64)) for i in s32], axis=0)
            e = dict(q_first_N64_zo=q.tolist(), q3_over_q1=float(q[2] / q[0]))
            cap = np.concatenate([ag.capture(arrays[i], "first", T128) for i in s32])
            cq = np.mean([ag.quart(ag.capture(arrays[i], "first", T128)) for i in s32], axis=0)
            e.update(capture_median_N128=float(np.median(cap)), capture_q4_over_q1=float(cq[3] / cq[0]))
            pidx = np.ravel_multi_index((1, 1, 1, 4), (2, 2, 2, len(b7.STRATA)))
            e["pers_nosink_top2m_w_1_32_N128"] = tm(s32, lambda a, m: a[f"vec.pers.first.{T128}"].reshape(-1)[pidx])
            if pos == "late":
                q4 = np.mean([ag.quart(arrays[i][f"err.max4.{T64}.zo"].astype(np.float64)) for i in s32], axis=0)
                e["max4_reduction_Q2_Q4_N64"] = float(1 - q4[1:].mean() / q[1:].mean())
            if s256:
                seg = lambda x: (np.asarray(x, np.float64)[192:256].mean() - np.asarray(x, np.float64)[1:32].mean())
                e["ehist_contrast_N64"] = tm(s256, lambda a, m: seg(ag.rowsA(a, "first", T64, "hist_zo")))
                e["full_contrast_N64"] = tm(s256, lambda a, m: seg(a[f"err.first.{T64}.zo"]))
                vi = np.mean([arrays[i]["vec.vi.R"][:, 0, ag.VF["full_zo"]].mean(axis=-1) for i in s256], axis=0)
                e["vi_full_zo_N64"] = dict(zip(b7.VI_R_ANCHORS, [float(x) for x in vi]))
                e["vi_D224_minus_D0"] = float(vi[3] - vi[0])
            e["windows_L32"] = len(s32)
            r[pos] = e
        res[task] = r
    signs = {}
    for pos in ("quarter", "late", "preq"):
        for key in ("q3_over_q1", "ehist_contrast_N64", "full_contrast_N64", "vi_D224_minus_D0"):
            vals = {t: res[t][pos][key] for t in tasks if pos in res[t] and key in res[t][pos]}
            if not vals:
                continue
            ref = 1.0 if key == "q3_over_q1" else 0.0
            signs[f"{pos}.{key}"] = dict(values=vals, all_above=all(v > ref for v in vals.values()),
                                         all_below=all(v < ref for v in vals.values()))
    return res, signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(b7.REPO, "results", "round1", "S25", "b7_shared", "test"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = {}
    for model in ag.MODELS:
        metas, arrays = ag.load_split(args.root, model, args.workers)
        res, signs = per_task(metas, arrays)
        out[model] = dict(per_task=res, sign_agreement=signs, filler_8gram_overlap_item4_vs_5_7=filler_overlap(model))
        del metas, arrays
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for model in ag.MODELS:
        print(model, json.dumps({k: (v["all_above"], v["all_below"]) for k, v in out[model]["sign_agreement"].items()}))


if __name__ == "__main__":
    main()
