"""S25 zero-cost prerequisite: in-block quartile summary of the existing 32-query windows (quarter and late).

Reads only archived per-window arrays (no captures):
  dev   results/b0/<model>/*.{quarter,late}.npz           (seqs 0-3; h2lab.analyze_window)
  test  results/pod_results/b4_test/<model>/*.{quarter,late}.npz   (seqs 4-7; b4_confirm.analyze)
Per model, window position and split: row-quartile means (rows 0-7, 8-15, 16-23, 24-31) of the block-first
anchor's zero-order ("anchor_only") and drop errors at m = N/128 and N/64, per-query top-m drop, and the
capture share (1 - history-conditional outside share; dev: outside_mass / ref_history_mass, test:
outside_share_true, N/64 only on test). Two means are given: the plain pooled mean over windows (the number
the plan quotes, e.g. test late Llama .0176/.0229/.0286/.0282) and the task-equal cluster mean
(cluster = task:seq, 2000 resamples within task, seed 202609102) with bootstrap and stratified-t 95%
intervals; plus Q3/Q1 and Q3-Q1 with intervals computed inside the same resamples. Late windows are also
split into synthetic (NIAH/VT/FWE: the late block holds the start of the question) and LongBench.
Usage: source code/env.sh; python code/round1/S25/b1_late.py --out results/round1/S25/b1_late
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from multiprocessing import Pool

import numpy as np

from b7_stage1 import Clusters, interval_reading

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODELS = ("llama", "qwen")
SYNTH = ("niah", "vt", "fwe")
RE = re.compile(r"^(llama|qwen)\.(.+)_(\d+)\.L(\d+)\.h(\d+)\.(quarter|late)\.npz$")
SOURCES = {
    "dev": dict(root="results/b0", keys={
        "zo_1/128": "err.gate.anchor_mass.f0.007812.anchor_only", "zo_1/64": "err.gate.anchor_mass.f0.015625.anchor_only",
        "drop_1/128": "err.gate.anchor_mass.f0.007812.drop", "drop_1/64": "err.gate.anchor_mass.f0.015625.drop",
        "own_drop_1/128": "err.gate.query_own_topk.f0.007812.drop", "own_drop_1/64": "err.gate.query_own_topk.f0.015625.drop"},
        share={"1/128": ("vec.gate.anchor_mass.f0.007812.outside_mass", "vec.ref_history_mass")}),
    "test": dict(root="results/pod_results/b4_test", keys={
        "zo_1/128": "err.gate.anchor_mass.f0.007812.anchor_only", "zo_1/64": "err.gate.anchor_mass.f0.015625.anchor_only",
        "drop_1/128": "err.gate.anchor_mass.f0.007812.drop", "drop_1/64": "err.gate.anchor_mass.f0.015625.drop",
        "own_drop_1/128": "err.gate.query_own_topk.f0.007812.drop", "own_drop_1/64": "err.gate.query_own_topk.f0.015625.drop"},
        share={"1/128": ("vec.f0.007812.outside_share_true", None), "1/64": ("vec.f0.015625.outside_share_true", None)}),
}
QUOTED = {"llama": [.0176, .0229, .0286, .0282], "qwen": [.0222, .0308, .0395, .0326]}   # test late, zo 1/64


def _load(args):
    path, keys, share = args
    with np.load(path) as z:
        out = {k: np.asarray(z[v], np.float64) for k, v in keys.items()}
        for lab, (num, den) in share.items():
            s = np.asarray(z[num], np.float64)
            if den is not None:
                s = s / np.asarray(z[den], np.float64)
            out[f"capture_{lab}"] = 1 - s
    return out


def quartiles(x):
    L = x.shape[1]
    return np.stack([x[:, i * L // 4:(i + 1) * L // 4].mean(axis=1) for i in range(4)], axis=1)


def summarize(metas, arrs, key):
    x = np.stack([a[key] for a in arrs])
    qx = quartiles(x)
    clusters = [m["cluster"] for m in metas]
    cl = Clusters(clusters)
    xm, _ = cl.cluster_means(clusters, qx)
    est, lo, hi, tlo, thi = cl.linear(xm)
    ratio = cl.stat(xm, lambda t: t[..., 2] / t[..., 0])
    diff = cl.stat(xm, lambda t: t[..., 2] - t[..., 0])
    ratio41 = cl.stat(xm, lambda t: t[..., 3] / t[..., 0])
    return dict(windows=len(metas), clusters=len(cl.names),
                plain_mean=[round(float(v), 6) for v in qx.mean(axis=0)],
                task_equal=[float(v) for v in est], ci95_boot=[[float(a), float(b)] for a, b in zip(lo, hi)],
                ci95_t=[[float(a), float(b)] for a, b in zip(tlo, thi)],
                q3_over_q1=ratio, q3_minus_q1=dict(diff, reading=interval_reading(diff)), q4_over_q1=ratio41,
                plain_q3_over_q1=float(qx[:, 2].mean() / qx[:, 0].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report, md = dict(sources={s: v["root"] for s, v in SOURCES.items()}), ["# S25 b1_late: in-block quartiles of the 32-query windows", ""]
    checks = {}
    with Pool(args.workers) as pool:
        for split, src in SOURCES.items():
            for model in MODELS:
                paths = sorted(glob.glob(os.path.join(REPO, src["root"], model, "*.npz")))
                metas = []
                for p in paths:
                    mt = RE.match(os.path.basename(p))
                    task, seq = mt.group(2), int(mt.group(3))
                    metas.append(dict(task=task, seq=seq, cluster=f"{task}:{seq}", window=mt.group(6),
                                      synth=task in SYNTH, path=p))
                arrs = pool.map(_load, [(m["path"], src["keys"], src["share"]) for m in metas], chunksize=16)
                keys = list(src["keys"]) + [f"capture_{lab}" for lab in src["share"]]
                for pos in ("quarter", "late", "late_synthetic", "late_longbench"):
                    if pos == "late_synthetic":
                        sel = [i for i, m in enumerate(metas) if m["window"] == "late" and m["synth"]]
                    elif pos == "late_longbench":
                        sel = [i for i, m in enumerate(metas) if m["window"] == "late" and not m["synth"]]
                    else:
                        sel = [i for i, m in enumerate(metas) if m["window"] == pos]
                    ms, ar = [metas[i] for i in sel], [arrs[i] for i in sel]
                    block = {k: summarize(ms, ar, k) for k in keys}
                    report.setdefault(split, {}).setdefault(model, {})[pos] = block
                    md.append(f"## {split} {model} {pos} ({len(ms)} windows)")
                    md.append("| series | Q1 | Q2 | Q3 | Q4 | Q3/Q1 [boot] | Q3-Q1 [boot] / [t] |")
                    md.append("|---|---|---|---|---|---|---|")
                    for k in keys:
                        b = block[k]
                        r, d = b["q3_over_q1"], b["q3_minus_q1"]
                        md.append(f"| {k} | " + " | ".join(f"{v:.4f}" for v in b["plain_mean"]) +
                                  f" | {r['estimate']:.3f} [{r['ci95_boot'][0]:.3f}, {r['ci95_boot'][1]:.3f}]"
                                  f" | {d['estimate']:+.4f} [{d['ci95_boot'][0]:+.4f}, {d['ci95_boot'][1]:+.4f}] / "
                                  f"[{d['ci95_t'][0]:+.4f}, {d['ci95_t'][1]:+.4f}] |")
                    md.append("")
            if split == "test":
                for model in MODELS:
                    got = [round(v, 4) for v in report["test"][model]["late"]["zo_1/64"]["plain_mean"]]
                    checks[f"test_late_zo_1/64_{model}"] = dict(got=got, quoted=QUOTED[model],
                                                                 match=[f"{a:.4f}" for a in got] == [f"{b:.4f}" for b in QUOTED[model]])
    report["checks"] = checks
    md.insert(2, "Plain means pooled over windows (the plan's numbers); intervals are task-equal cluster intervals.\n")
    md.append("## Checks")
    md += [f"- {k}: got {v['got']} quoted {v['quoted']} -> {'PASS' if v['match'] else 'FAIL'}" for k, v in checks.items()]
    with open(os.path.join(args.out, "b1_late.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(args.out, "b1_late.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md[-4:]))


if __name__ == "__main__":
    main()
