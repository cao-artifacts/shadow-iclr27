"""B0 扫描：对捕获里的每个 head 单位、两个窗口跑 h2lab.analyze_window，逐窗口保存。

用法（pod 上）：
  python b0_sweep.py --captures /runpod-volume/h2/captures --geometry geometry_compact.npz \
      --out /runpod-volume/h2/results/b0 --models llama,qwen --seqs 0,1,2,3 --device cuda
可断点续跑：已有 .npz 的窗口跳过。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch

import h2lab


def load_geometry(path):
    z = np.load(path)
    groups = {}
    for name in z.files:
        key, field = name.rsplit(".", 1)
        groups.setdefault(key, {})[field] = z[name]
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--seqs", default="0,1,2,3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--layers", default="")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    geoms = load_geometry(args.geometry)
    seqs = {int(s) for s in args.seqs.split(",")}
    layers = {int(s) for s in args.layers.split(",")} if args.layers else None
    os.makedirs(args.out, exist_ok=True)
    files = []
    for model in args.models.split(","):
        for path in sorted(glob.glob(os.path.join(args.captures, model, "*.pt"))):
            m = re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(path))
            if not m or int(m.group(2)) not in seqs:
                continue
            if layers is not None and int(m.group(3)) not in layers:
                continue
            files.append((model, path, m.group(1), int(m.group(2)), int(m.group(3))))
    files = [f for i, f in enumerate(files) if i % args.shard_count == args.shard_index]
    if args.limit:
        files = files[: args.limit]
    summary_path = os.path.join(args.out, f"summary_shard{args.shard_index}.jsonl")
    done = 0
    t0 = time.time()
    with open(summary_path, "a") as summary:
        for model, path, task, seq_index, layer in files:
            for head_index in (0, 1):
                q, k, v, scale, meta = h2lab.load_capture(path, head_index, args.device, dtype)
                unit = f"{model}.{task}_{seq_index}.L{layer}.h{meta['original_head_id']}"
                # 主战役几何与随机基以张量 head 序号（0/1）为键，不是原始 head id
                identity = f"{model}.L{layer}.h{head_index}"
                geom = geoms[identity]
                for wname, start, length in h2lab.window_spec(q.shape[0]):
                    target = os.path.join(args.out, f"{unit}.{wname}.npz")
                    if os.path.exists(target):
                        continue
                    t1 = time.time()
                    res = h2lab.analyze_window(q, k, v, scale, start, length, geom, identity)
                    arrays = {f"err.{n}": a for n, a in res["errors"].items()}
                    arrays.update({f"vec.{n}": a for n, a in res["vectors"].items()})
                    np.savez_compressed(target + ".tmp.npz", **arrays)
                    os.replace(target + ".tmp.npz", target)
                    row = dict(unit=unit, model=model, task=task, seq_index=seq_index, layer=layer,
                               head=meta["original_head_id"], window=wname, q_start=start,
                               scalars=res["scalars"], wall=time.time() - t1,
                               err_mean={n: float(np.mean(a)) for n, a in res["errors"].items()},
                               err_median={n: float(np.median(a)) for n, a in res["errors"].items()},
                               err_le03={n: float(np.mean(a <= 0.03)) for n, a in res["errors"].items()})
                    summary.write(json.dumps(row) + "\n")
                    summary.flush()
                    done += 1
                del q, k, v
            if done and done % 20 == 0:
                print(json.dumps(dict(done_windows=done, files_total=len(files), elapsed=time.time() - t0)), flush=True)
    print(json.dumps(dict(finished=True, done_windows=done, elapsed=time.time() - t0)), flush=True)


if __name__ == "__main__":
    main()
