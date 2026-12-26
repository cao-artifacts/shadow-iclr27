#!/usr/bin/env python3
"""S56 execution parts: split each frozen confirm view (wl/<run>_confirm/, build_fresh.py view) into K part views
wl/<run>_p<k>/ (k = 0..K-1) so that every GPU slot runs all arms of its own inputs (pairs never cross GPUs).

  python3 code/round1/S56/make_parts.py --views DIR --runs R1,R2,R3 --parts K

Items of each task are dealt round-robin in the frozen confirm order, so every part holds ~1/K of every task of every
model (equal work per slot).  parts.json records seq_id -> part and the npy sha256 (identical to the confirm view).
"""
import argparse
import hashlib
import json
import os
import shutil


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--parts", type=int, required=True)
    a = ap.parse_args()
    rec = dict(parts=a.parts, runs={})
    for run in a.runs.split(","):
        src = os.path.join(a.views, "wl", run + "_confirm")
        view = json.load(open(os.path.join(src, "view.json")))
        assign = {}
        for task, ids in sorted(view["seq_ids"].items()):
            for i, s in enumerate(ids):
                assign[s] = i % a.parts
        metas = {}
        for name in ("meta.json", "meta_lb.json", "meta_newtask.json"):
            p = os.path.join(src, name)
            if os.path.exists(p):
                metas[name] = json.load(open(p))
        for k in range(a.parts):
            dst = os.path.join(a.views, "wl", f"{run}_p{k}")
            os.makedirs(dst, exist_ok=False)
            keep = {s for s, kk in assign.items() if kk == k}
            for s in sorted(keep):
                shutil.copy2(os.path.join(src, s + ".npy"), os.path.join(dst, s + ".npy"))
                if sha(os.path.join(dst, s + ".npy")) != view["npy_sha256"][s]:
                    raise SystemExit(f"sha mismatch {run} {s}")
            for name, rows in metas.items():
                json.dump([r for r in rows if r["seq_id"] in keep], open(os.path.join(dst, name), "w"), indent=1)
            shutil.copy2(os.path.join(src, "model_manifest.json"), os.path.join(dst, "model_manifest.json"))
        rec["runs"][run] = dict(assign=assign, n_per_part=[sum(1 for v in assign.values() if v == k)
                                                           for k in range(a.parts)])
    json.dump(rec, open(os.path.join(a.views, "parts.json"), "w"), indent=1)
    print(json.dumps({r: v["n_per_part"] for r, v in rec["runs"].items()}))


if __name__ == "__main__":
    main()
