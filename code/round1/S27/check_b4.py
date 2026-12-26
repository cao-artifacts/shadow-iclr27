"""S27 regression against the archived b4 sweeps (results/b4_dev2 seqs 0-3, results/b4_test seqs 4-7).

For the synthetic tasks the S27 windows N = 4096 and N = 16352 are exactly the b4 'quarter' and 'late'
windows of a 16384-token input, and six S27 budgets are the b4 fractions. Three S27 candidates have a b4
counterpart (L2/Vmax window mean):
    first.zero.l2v  <-> gate.anchor_mass.f<frac>.anchor_only   (anchor gate + zero-order remainder)
    first.drop.l2v  <-> gate.anchor_mass.f<frac>.drop
    own.drop.l2v    <-> gate.query_own_topk.f<frac>.drop
b4 ran in float32 on a GPU, S27 in float64 on the CPU (S07: GPU float32 is within 2.8e-7 of float64 except
at exact top-m ties). Reports max |diff| and the share of window x candidate pairs within 1e-6 / 1e-5.
Usage: python3 code/round1/S27/check_b4.py --per-window results/round1/S27/per_window.jsonl --out results/round1/S27/check_b4.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
PAIRS = (("first.zero.l2v", "gate.anchor_mass.{tag}.anchor_only"),
         ("first.drop.l2v", "gate.anchor_mass.{tag}.drop"),
         ("own.drop.l2v", "gate.query_own_topk.{tag}.drop"))
WMAP = {4096: "quarter", 16352: "late"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-window", default=os.path.join(REPO, "results", "round1", "S27", "per_window.jsonl"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S27", "check_b4.json"))
    args = ap.parse_args()
    ref = {}
    for root in ("b4_dev2", "b4_test"):
        for model in ("llama", "qwen"):
            with open(os.path.join(REPO, "results", root, model, "summary.jsonl")) as fh:
                for line in fh:
                    r = json.loads(line)
                    ref[(r["unit"], r["window"])] = r
    diffs, worst, missing, qmis = [], [], 0, 0
    per_model = {}
    with open(args.per_window) as fh:
        for line in fh:
            w = json.loads(line)
            if w["kind"] not in ("filler", "question") or w["N"] not in WMAP:
                continue
            o = ref.get((w["unit"], WMAP[w["N"]]))
            if o is None:
                missing += 1
                continue
            if o["q_start"] != w["N"]:
                qmis += 1
                continue
            for frac in FRACS:
                m = max(1, int(round(frac * w["N"])))
                gi = w["m"].index(m)
                tag = f"f{frac:.6f}"
                for ours, theirs in PAIRS:
                    d = abs(w[f"err.{ours}"][gi] - o["err_mean"][theirs.format(tag=tag)])
                    diffs.append(d)
                    per_model.setdefault(w["model"], []).append(d)
                    worst.append((d, w["unit"], w["N"], ours, tag))
    diffs = np.asarray(diffs)
    worst.sort(reverse=True)
    rep = dict(pairs=int(len(diffs)), windows_missing_in_b4=missing, q_start_mismatch=qmis,
               max_abs=float(diffs.max()), share_le_1e6=float((diffs <= 1e-6).mean()),
               share_le_1e5=float((diffs <= 1e-5).mean()), share_le_1e4=float((diffs <= 1e-4).mean()),
               per_model={m: dict(pairs=len(v), max_abs=float(np.max(v)), share_le_1e6=float(np.mean(np.asarray(v) <= 1e-6)))
                          for m, v in sorted(per_model.items())},
               worst10=[dict(abs_diff=d, unit=u, N=n, key=k, frac=t) for d, u, n, k, t in worst[:10]],
               note="S27 values are float64 CPU and rounded to 7 significant digits in the summary rows; b4 is float32 GPU")
    rep["pass"] = bool(rep["share_le_1e5"] >= 0.999 and rep["max_abs"] <= 1e-4 and missing == 0 and qmis == 0)
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "worst10"}, indent=1))


if __name__ == "__main__":
    main()
