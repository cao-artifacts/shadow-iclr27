"""Pack the per-window npz files of the S23 capsweep run into one rows_<model>.npz per model.

Usage: python3 code/round1/S23/consolidate_rows.py --sweep SWEEP_DIR --out OUT_DIR
Reads SWEEP_DIR/<model>/summary.jsonl (window order = file order) and SWEEP_DIR/<model>/<unit>.<window>.npz.
Writes OUT_DIR/rows_<model>.npz with
  meta.*   one entry per window: unit, window, task, cluster, seq_index, layer, head, head_index,
           q_start, history, ess, tail.<tag> (float64 anchor tail mass), tail32.<tag> (b4's float32 T)
  err.*    (W, 32) per-row errors (L2 / V_max) of the analyzer's error candidates
  vec.*    (W, 32) per-row vectors of b6_theory_diag (float64; row 0 = anchor)
and copies summary.jsonl to OUT_DIR/<model>/summary.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

TAGS = ("f0.007812", "f0.015625", "f0.062500")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for model in args.models.split(","):
        src = os.path.join(args.sweep, model, "summary.jsonl")
        with open(src) as fh:
            rows = [json.loads(line) for line in fh]
        meta = {k: [] for k in ("unit", "window", "task", "cluster", "seq_index", "layer", "head", "head_index",
                                "q_start", "history", "ess")}
        for t in TAGS:
            meta[f"tail.{t}"], meta[f"tail32.{t}"], meta[f"m.{t}"] = [], [], []
        arrays = {}
        for r in rows:
            for k in ("unit", "window", "task", "cluster", "seq_index", "layer", "head", "head_index", "q_start"):
                meta[k].append(r[k])
            meta["history"].append(r["scalars"]["history"])
            meta["ess"].append(r["scalars"]["ess"])
            for t in TAGS:
                meta[f"tail.{t}"].append(r["scalars"][f"{t}.tail_mass"])
                meta[f"tail32.{t}"].append(r["scalars"][f"{t}.tail_mass_f32"])
                meta[f"m.{t}"].append(r["scalars"][f"{t}.m"])
            z = np.load(os.path.join(args.sweep, model, f"{r['unit']}.{r['window']}.npz"))
            for k in z.files:
                arrays.setdefault(k, []).append(z[k])
        out = {f"meta.{k}": np.asarray(v) for k, v in meta.items()}
        for k, v in arrays.items():
            if len(v) != len(rows):
                raise SystemExit(f"{model}: key {k} present in {len(v)} of {len(rows)} windows")
            out[k] = np.stack(v).astype(np.float64)
        path = os.path.join(args.out, f"rows_{model}.npz")
        np.savez_compressed(path + ".tmp.npz", **out)
        os.replace(path + ".tmp.npz", path)
        os.makedirs(os.path.join(args.out, model), exist_ok=True)
        shutil.copyfile(src, os.path.join(args.out, model, "summary.jsonl"))
        print(json.dumps(dict(model=model, windows=len(rows), keys=len(out), out=path)), flush=True)


if __name__ == "__main__":
    main()
