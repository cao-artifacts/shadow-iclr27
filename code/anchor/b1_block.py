"""B1：anchor 选中的 key 能覆盖多长的 query 块？anchor 该选谁？所需精算数能否从 anchor 分布预测？

对每个 head 单位，在 quarter 位置（n/4）取长度 L∈{32,64,128,256} 的连续 query 块，
anchor 取 first（块首 query）、prev（块前一个 query，严格因果）、prevmean（块前 32 个 query 的均值）。
对每种 anchor：按 anchor 的 softmax 质量取前 m 个历史 key 精算，其余用 anchor 零阶摘要或丢弃；
记录逐 query 误差（可看随离 anchor 距离的衰减）、anchor top-m 与各 query 自身 top-m 的重合度、
anchor 分布的尾质量。

用法：python b1_block.py --captures ... --out ... --models llama,qwen --seqs 0,1,2,3 --device cuda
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

LENGTHS = (32, 64, 128, 256)
FRACS = (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8)
ANCHORS = ("first", "prev", "prevmean")


def block_analysis(q, k, v, scale, start, length):
    device = q.device
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh = kh.shape[0]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    vnorm = torch.linalg.norm(v[:stop], dim=1)
    denom = torch.clamp(torch.cummax(vnorm, dim=0).values[start:stop], min=1e-30)

    def err(out):
        return (torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()

    anchors = {"first": qw[0], "prev": q[start - 1], "prevmean": q[start - 32:start].mean(dim=0)}
    errors, vectors, scalars = {}, {}, {"history": nh}
    p_hist = p_ref[:, :nh]
    # 每个 query 自身的 top-m（用于重合度与上界）
    own_masks = {frac: h2lab.topk_mask(lh, max(1, int(round(frac * nh)))) for frac in FRACS}
    for frac, mask in own_masks.items():
        for aname, alog in (("drop", torch.full_like(lh, float("-inf"))),):
            out, _ = h2lab.softmax_output(torch.where(mask, lh, alog), lc, vh, vc)
            errors[f"own.f{frac:.6f}.drop"] = err(out)
    for an in ANCHORS:
        a = anchors[an]
        sa = scale * (kh @ a)
        wa = torch.softmax(sa, dim=0)
        kbar = wa @ kh
        base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
        sorted_mass = torch.sort(wa, descending=True).values
        cum = torch.cumsum(sorted_mass, dim=0)
        scalars[f"{an}.ess"] = float(1 / (wa**2).sum())
        for frac in FRACS:
            m = max(1, int(round(frac * nh)))
            mask = h2lab.topk_mask(wa, m)
            scalars[f"{an}.f{frac:.6f}.anchor_tail_mass"] = float(1 - cum[m - 1])
            vectors[f"{an}.f{frac:.6f}.outside_mass"] = (p_hist * (~mask)[None, :]).sum(dim=1).double().cpu().numpy()
            overlap = (own_masks[frac] & mask[None, :]).sum(dim=1).double() / m
            vectors[f"{an}.f{frac:.6f}.overlap_with_own"] = overlap.cpu().numpy()
            for aname, alog in (("drop", torch.full_like(lh, float("-inf"))), ("anchor_only", base)):
                out, _ = h2lab.softmax_output(torch.where(mask[None, :], lh, alog), lc, vh, vc)
                errors[f"{an}.f{frac:.6f}.{aname}"] = err(out)
        errors[f"{an}.r0.anchor_only"] = err(h2lab.softmax_output(base, lc, vh, vc)[0])
    return dict(errors=errors, vectors=vectors, scalars=scalars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--seqs", default="0,1,2,3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    seqs = {int(s) for s in args.seqs.split(",")}
    os.makedirs(args.out, exist_ok=True)
    files = []
    for model in args.models.split(","):
        for path in sorted(glob.glob(os.path.join(args.captures, model, "*.pt"))):
            m = re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(path))
            if m and int(m.group(2)) in seqs:
                files.append((model, path, m.group(1), int(m.group(2)), int(m.group(3))))
    if args.limit:
        files = files[: args.limit]
    t0, done = time.time(), 0
    with open(os.path.join(args.out, "summary.jsonl"), "a") as summary:
        for model, path, task, seq_index, layer in files:
            for head_index in (0, 1):
                q, k, v, scale, meta = h2lab.load_capture(path, head_index, args.device, torch.float32)
                unit = f"{model}.{task}_{seq_index}.L{layer}.h{meta['original_head_id']}"
                n = q.shape[0]
                start = (n // 4 // 32) * 32
                for length in LENGTHS:
                    target = os.path.join(args.out, f"{unit}.L{length}.npz")
                    if os.path.exists(target):
                        continue
                    res = block_analysis(q, k, v, scale, start, length)
                    arrays = {f"err.{n_}": a for n_, a in res["errors"].items()}
                    arrays.update({f"vec.{n_}": a for n_, a in res["vectors"].items()})
                    np.savez_compressed(target + ".tmp.npz", **arrays)
                    os.replace(target + ".tmp.npz", target)
                    row = dict(unit=unit, model=model, task=task, seq_index=seq_index, layer=layer,
                               head=meta["original_head_id"], length=length, q_start=start, scalars=res["scalars"],
                               err_mean={n_: float(np.mean(a)) for n_, a in res["errors"].items()},
                               err_le03={n_: float(np.mean(a <= 0.03)) for n_, a in res["errors"].items()},
                               err_by_quarter={n_: [float(np.mean(a[i * length // 4:(i + 1) * length // 4])) for i in range(4)]
                                               for n_, a in res["errors"].items()},
                               overlap_mean={n_: float(np.mean(a)) for n_, a in res["vectors"].items() if "overlap" in n_})
                    summary.write(json.dumps(row) + "\n")
                    summary.flush()
                    done += 1
                del q, k, v
            if done % 40 == 0:
                print(json.dumps(dict(done=done, elapsed=time.time() - t0)), flush=True)
    print(json.dumps(dict(finished=True, done=done, elapsed=time.time() - t0)), flush=True)


if __name__ == "__main__":
    main()
