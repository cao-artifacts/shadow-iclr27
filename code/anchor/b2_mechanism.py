"""B2：直接检验机制"局部少方向 = 块内共享的少数高质量 key + 自平均的余项"。

每个窗口（同 B0 的 quarter/late，32 query，anchor=首 query）计算：
1. 受限基：只用 anchor 质量前 m 个 key 的倾斜协方差算 local 基，比较 r=8 精确指数误差与全历史 local 基、global 基。
2. 前 8 个 local 特征方向的能量有多少来自前 m 个 key（trace(B8ᵀ C_top B8)/trace(B8ᵀ C B8)）。
3. 余项误差拆分（H = anchor 前 m）：真实余项质量 × anchor 余项均值 / anchor 余项质量 × 真实余项均值 两个反事实。
4. 尾部放大：块内各 query 的真实 H 外质量 / anchor 的 H 外质量（尾质量）；以及 log-MGF 型上界
   log Σ_{j∉H} p_a(j) e^{u_i·v_j} − log Σ_{j∉H} p_a(j)。
5. 逐窗口配对：local r=8 精确指数误差 vs anchor 1/64+零阶摘要误差。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time

import numpy as np
import torch

import h2lab
from b0_sweep import load_geometry

FRACS = (1 / 128, 1 / 64, 1 / 16)


def analyze(q, k, v, scale, start, length, geom):
    device, dtype = q.device, q.dtype
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh, d = kh.shape
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    denom = torch.clamp(torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop], min=1e-30)

    def err(out):
        return (torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()

    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    root = torch.as_tensor(geom["root"], device=device, dtype=dtype)
    invroot = torch.as_tensor(geom["invroot"], device=device, dtype=dtype)
    vt = math.sqrt(scale) * kc_ @ root
    ut = math.sqrt(scale) * (qw - a) @ invroot
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    inter = ut @ vt.T
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    order = torch.argsort(evals, descending=True)
    b_full = evecs[:, order][:, :8].to(dtype)
    gbasis = torch.as_tensor(geom["global_basis"], device=device, dtype=dtype)[:, :8]
    errors, scalars, vectors = {}, {"history": nh, "ess": float(1 / (wa**2).sum())}, {}

    def exactexp_err(b):
        t = (ut @ b) @ (vt @ b).T
        return err(h2lab.softmax_output(base + t, lc, vh, vc)[0])

    errors["local8_full"] = exactexp_err(b_full)
    errors["global8"] = exactexp_err(gbasis)
    errors["anchor_only"] = err(h2lab.softmax_output(base, lc, vh, vc)[0])
    p_hist = p_ref[:, :nh]
    for frac in FRACS:
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa, m)
        tag = f"f{frac:.6f}"
        # 1/2 受限基
        wtop = wa * mask
        c_top = (kc_ * wtop[:, None]).T @ kc_
        j_top = scale**2 * root @ c_top @ root
        j_top = (j_top + j_top.T) / 2
        ev, evec = torch.linalg.eigh(j_top.double())
        b_top = evec[:, torch.argsort(ev, descending=True)][:, :8].to(dtype)
        errors[f"{tag}.local8_restricted"] = exactexp_err(b_top)
        num = torch.trace(b_full.T @ j_top @ b_full)
        den = torch.trace(b_full.T @ joint @ b_full)
        scalars[f"{tag}.top8_energy_from_topm"] = float(num / den)
        scalars[f"{tag}.m"] = m
        # 门控混合
        mixed = torch.where(mask[None, :], lh, base)
        out_mix, p_mix = h2lab.softmax_output(mixed, lc, vh, vc)
        errors[f"{tag}.gate_anchor_only"] = err(out_mix)
        errors[f"{tag}.gate_drop"] = err(h2lab.softmax_output(torch.where(mask[None, :], lh, torch.full_like(lh, float("-inf"))), lc, vh, vc)[0])
        # 3 余项拆分
        outside = (~mask)[None, :]
        p_out_true = (p_hist * outside).sum(dim=1, keepdim=True)
        p_out_hat = (p_mix[:, :nh] * outside).sum(dim=1, keepdim=True)
        mu_true = (p_hist * outside) @ vh / torch.clamp(p_out_true, min=1e-30)
        mu_hat = (p_mix[:, :nh] * outside) @ vh / torch.clamp(p_out_hat, min=1e-30)
        inside_true = (p_hist * (~outside)) @ vh + p_ref[:, nh:] @ vc
        inside_hat_unnorm = (p_mix[:, :nh] * (~outside)) @ vh + p_mix[:, nh:] @ vc
        inside_mass_hat = 1 - p_out_hat
        # A：真实 H 内 + 真实余项质量 × anchor 余项均值
        out_a = inside_true + p_out_true * mu_hat
        # B：anchor 的 H 内与质量 + 真实余项均值
        out_b = inside_hat_unnorm + p_out_hat * mu_true
        errors[f"{tag}.cf_true_mass_anchor_mean"] = err(out_a)
        errors[f"{tag}.cf_anchor_mass_true_mean"] = err(out_b)
        vectors[f"{tag}.p_out_true"] = p_out_true[:, 0].double().cpu().numpy()
        vectors[f"{tag}.p_out_hat"] = p_out_hat[:, 0].double().cpu().numpy()
        vectors[f"{tag}.mean_gap_norm"] = (torch.linalg.norm(mu_true - mu_hat, dim=1) / denom).double().cpu().numpy()
        # 4 尾部放大
        tail_anchor = float((wa * (~mask)).sum())
        scalars[f"{tag}.anchor_tail_mass"] = tail_anchor
        # 只看历史内部的相对质量：真实 p_i 在 H 外 / 在历史内
        hist_mass = p_hist.sum(dim=1)
        vectors[f"{tag}.outside_share_true"] = (p_out_true[:, 0] / torch.clamp(hist_mass, min=1e-30)).double().cpu().numpy()
        # log-MGF 放大：log Σ_{j∉H} p_a e^{u·v} − log Σ_j p_a e^{u·v}  与 log tail_anchor 之差
        lw = torch.log(torch.clamp(wa, min=1e-300))[None, :] + inter
        lse_all = torch.logsumexp(lw, dim=1)
        lse_out = torch.logsumexp(torch.where(outside, lw, torch.full_like(lw, float("-inf"))), dim=1)
        vectors[f"{tag}.log_amplification"] = (lse_out - lse_all - math.log(max(tail_anchor, 1e-300))).double().cpu().numpy()
    return dict(errors=errors, scalars=scalars, vectors=vectors)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", required=True)
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--seqs", default="0,1,2,3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    geoms = load_geometry(args.geometry)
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
                geom = geoms[f"{model}.L{layer}.h{head_index}"]
                for wname, start, length in h2lab.window_spec(q.shape[0]):
                    target = os.path.join(args.out, f"{unit}.{wname}.npz")
                    if os.path.exists(target):
                        continue
                    res = analyze(q, k, v, scale, start, length, geom)
                    arrays = {f"err.{n}": a for n, a in res["errors"].items()}
                    arrays.update({f"vec.{n}": a for n, a in res["vectors"].items()})
                    np.savez_compressed(target + ".tmp.npz", **arrays)
                    os.replace(target + ".tmp.npz", target)
                    row = dict(unit=unit, model=model, task=task, seq_index=seq_index, layer=layer, head=meta["original_head_id"],
                               window=wname, q_start=start, scalars=res["scalars"],
                               err_mean={n: float(np.mean(a)) for n, a in res["errors"].items()},
                               err_median={n: float(np.median(a)) for n, a in res["errors"].items()},
                               vec_mean={n: float(np.mean(a)) for n, a in res["vectors"].items()},
                               vec_max={n: float(np.max(a)) for n, a in res["vectors"].items()})
                    summary.write(json.dumps(row) + "\n")
                    summary.flush()
                    done += 1
                del q, k, v
            if done % 40 == 0:
                print(json.dumps(dict(done=done, elapsed=time.time() - t0)), flush=True)
    print(json.dumps(dict(finished=True, done=done, elapsed=time.time() - t0)), flush=True)


if __name__ == "__main__":
    main()
