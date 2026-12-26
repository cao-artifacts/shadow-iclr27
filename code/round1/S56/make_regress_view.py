#!/usr/bin/env python3
"""S56 golden regression inputs: copy a few development inputs (data/wl/<run>) into BASE/wl/<run>/ with filtered
meta, so fd_anchor_run_r3f can rerun archived arms and compare with the archived units (compare_golden.py).

  python3 code/round1/S56/make_regress_view.py --out BASE

Inputs: the ten items of S33's r3 regression (the first item of every task in S19's smoke selection).
"""
import argparse
import hashlib
import json
import os
import shutil

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
ITEMS = {"fd_llama3b_16k": ["fwe_27", "niah_3", "vt_15", "lb_hotpotqa_37", "lb_2wikimqa_22"],
         "fd_qwen8b_16k": ["fwe_23", "niah_23", "vt_31", "lb_hotpotqa_17", "lb_2wikimqa_24"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec = {}
    for run, ids in ITEMS.items():
        src = os.path.join(REPO, "data", "wl", run)
        dst = os.path.join(a.out, "wl", run)
        os.makedirs(dst, exist_ok=True)
        keep = set(ids)
        for name in ("meta.json", "meta_lb.json"):
            rows = [r for r in json.load(open(os.path.join(src, name))) if r["seq_id"] in keep]
            json.dump(rows, open(os.path.join(dst, name), "w"), indent=1)
        shutil.copy2(os.path.join(src, "model_manifest.json"), os.path.join(dst, "model_manifest.json"))
        rec[run] = {}
        for s in ids:
            shutil.copy2(os.path.join(src, s + ".npy"), os.path.join(dst, s + ".npy"))
            rec[run][s] = hashlib.sha256(open(os.path.join(dst, s + ".npy"), "rb").read()).hexdigest()
    json.dump(dict(items=ITEMS, npy_sha256=rec), open(os.path.join(a.out, "regress_view.json"), "w"), indent=1)
    print("regress view:", {r: len(v) for r, v in ITEMS.items()})


if __name__ == "__main__":
    main()
