"""B4：改进后 H2 的确认性扫描（可跑 dev 与 test）。每窗口同时给出：

误差候选：
  anchor_only.r0；local/global/random r=8 精确指数；local r=8 P₂（主战役实现）；
  gate.anchor_mass.f{frac}.{drop, anchor_only, local8_p2, local8_exactexp}；gate.query_own_topk.f{frac}.drop；
  restricted-basis local r=8 精确指数（只用 anchor 前 1/128 的 key 算基）。
便宜特征（摘要时可见，不含真实 p/输出）：
  history, ess, anchor_entropy, tail_mass[frac]，逐 query：query_whitened_norm, c_norm(r=8)，
  amp_hat[frac]（r=8 投影估计的块内放大：log Σ_{j∉H} w_a e^{c_i·z_j} − log Σ_j w_a e^{c_i·z_j} − log T），
  rem_value_dispersion[frac]（anchor 倾斜下余项 value 的离散度 / Vmax）。
真实诊断：outside_share_true[frac]，amp_true[frac]。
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

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def analyze(q, k, v, scale, start, length, geom, identity):
    device, dtype = q.device, q.dtype
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh, d = kh.shape
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop]
    denom = torch.clamp(vmax, min=1e-30)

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
    local_basis = evecs[:, order].to(dtype)
    bases = {"local": local_basis, "global": torch.as_tensor(geom["global_basis"], device=device, dtype=dtype),
             "random": torch.as_tensor(h2lab.random_basis(d, identity), device=device, dtype=dtype)}
    errors, scalars, vectors = {}, {}, {}
    scalars.update(history=nh, ess=float(1 / (wa**2).sum()),
                   anchor_entropy=float(-(wa * torch.log(wa.clamp_min(1e-300))).sum()))
    vectors["query_whitened_norm"] = torch.linalg.norm(ut, dim=1).double().cpu().numpy()
    errors["anchor_only.r0"] = err(h2lab.softmax_output(base, lc, vh, vc)[0])
    for name, basis in bases.items():
        b = basis[:, :8]
        z, c = vt @ b, ut @ b
        t = c @ z.T
        errors[f"{name}.r8.exactexp"] = err(h2lab.softmax_output(base + t, lc, vh, vc)[0])
        if name == "local":
            z8, c8, t8 = z, c, t
            p2_8 = torch.log1p(t + 0.5 * t * t)
            errors["local.r8.p2"] = err(h2lab.softmax_output(base + p2_8, lc, vh, vc)[0])
            vectors["local8_c_norm"] = torch.linalg.norm(c, dim=1).double().cpu().numpy()
    p_hist = p_ref[:, :nh]
    hist_mass = p_hist.sum(dim=1)
    lw_true = torch.log(torch.clamp(wa, min=1e-300))[None, :] + inter
    lw_hat = torch.log(torch.clamp(wa, min=1e-300))[None, :] + t8
    lse_true_all = torch.logsumexp(lw_true, dim=1)
    lse_hat_all = torch.logsumexp(lw_hat, dim=1)
    own_masks = {frac: h2lab.topk_mask(lh, max(1, int(round(frac * nh)))) for frac in FRACS}
    approx = {"drop": torch.full_like(lh, float("-inf")), "anchor_only": base, "local8_p2": base + p2_8, "local8_exactexp": base + t8}
    for frac in FRACS:
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa, m)
        tag = f"f{frac:.6f}"
        outside = (~mask)[None, :]
        for aname, alog in approx.items():
            errors[f"gate.anchor_mass.{tag}.{aname}"] = err(h2lab.softmax_output(torch.where(mask[None, :], lh, alog), lc, vh, vc)[0])
        errors[f"gate.query_own_topk.{tag}.drop"] = err(h2lab.softmax_output(torch.where(own_masks[frac], lh, approx["drop"]), lc, vh, vc)[0])
        tail = float((wa * (~mask)).sum())
        scalars[f"{tag}.m"] = m
        scalars[f"{tag}.tail_mass"] = tail
        # 余项 value 离散度（anchor 倾斜）/Vmax：便宜，N·d_v
        w_out = wa * (~mask)
        mu_out = (w_out @ vh) / max(float(w_out.sum()), 1e-30)
        disp = float(torch.sqrt((w_out * ((vh - mu_out) ** 2).sum(dim=1)).sum() / max(float(w_out.sum()), 1e-30)))
        scalars[f"{tag}.rem_value_dispersion"] = disp / float(vmax[0])
        ninf = torch.full_like(lw_true, float("-inf"))
        lse_true_out = torch.logsumexp(torch.where(outside, lw_true, ninf), dim=1)
        lse_hat_out = torch.logsumexp(torch.where(outside, lw_hat, ninf), dim=1)
        logt = math.log(max(tail, 1e-300))
        vectors[f"{tag}.amp_true"] = (lse_true_out - lse_true_all - logt).double().cpu().numpy()
        vectors[f"{tag}.amp_hat"] = (lse_hat_out - lse_hat_all - logt).double().cpu().numpy()
        # 高斯（二阶矩）近似的放大量：余项 v 在 anchor 倾斜下的均值/协方差，每块一次 N·d²，每 query d²
        p_out = w_out / max(float(w_out.sum()), 1e-30)
        m_out = p_out @ vt
        vt_c = vt - m_out
        cov_out = (vt_c * p_out[:, None]).T @ vt_c
        cov_all = (vt * wa[:, None]).T @ vt  # 全历史倾斜均值为 0
        amp_g = (ut @ m_out) + 0.5 * ((ut @ (cov_out - cov_all)) * ut).sum(dim=1)
        vectors[f"{tag}.amp_gauss"] = amp_g.double().cpu().numpy()
        # 一阶（只用均值位移）近似
        vectors[f"{tag}.amp_lin"] = (ut @ m_out).double().cpu().numpy()
        vectors[f"{tag}.outside_share_true"] = ((p_hist * outside).sum(dim=1) / torch.clamp(hist_mass, min=1e-30)).double().cpu().numpy()
        if frac == FRACS[0]:
            wtop = wa * mask
            c_top = (kc_ * wtop[:, None]).T @ kc_
            j_top = scale**2 * root @ c_top @ root
            ev, evec = torch.linalg.eigh(((j_top + j_top.T) / 2).double())
            b_top = evec[:, torch.argsort(ev, descending=True)][:, :8].to(dtype)
            errors["local.r8.exactexp.restricted_f128"] = err(h2lab.softmax_output(base + (ut @ b_top) @ (vt @ b_top).T, lc, vh, vc)[0])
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
            mt = re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(path))
            if mt and int(mt.group(2)) in seqs:
                files.append((model, path, mt.group(1), int(mt.group(2)), int(mt.group(3))))
    if args.limit:
        files = files[: args.limit]
    t0, done = time.time(), 0
    with open(os.path.join(args.out, "summary.jsonl"), "a") as summary:
        for model, path, task, seq_index, layer in files:
            for head_index in (0, 1):
                q, k, v, scale, meta = h2lab.load_capture(path, head_index, args.device, torch.float32)
                unit = f"{model}.{task}_{seq_index}.L{layer}.h{meta['original_head_id']}"
                identity = f"{model}.L{layer}.h{head_index}"
                for wname, start, length in h2lab.window_spec(q.shape[0]):
                    target = os.path.join(args.out, f"{unit}.{wname}.npz")
                    if os.path.exists(target):
                        continue
                    res = analyze(q, k, v, scale, start, length, geoms[identity], identity)
                    arrays = {f"err.{n}": a for n, a in res["errors"].items()}
                    arrays.update({f"vec.{n}": a for n, a in res["vectors"].items()})
                    np.savez_compressed(target + ".tmp.npz", **arrays)
                    os.replace(target + ".tmp.npz", target)
                    row = dict(unit=unit, model=model, task=task, seq_index=seq_index, cluster=f"{task}:{seq_index}", layer=layer,
                               head=meta["original_head_id"], window=wname, q_start=start, scalars=res["scalars"],
                               err_mean={n: float(np.mean(a)) for n, a in res["errors"].items()},
                               err_median={n: float(np.median(a)) for n, a in res["errors"].items()},
                               err_le03={n: float(np.mean(a <= 0.03)) for n, a in res["errors"].items()},
                               err_le01={n: float(np.mean(a <= 0.01)) for n, a in res["errors"].items()},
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
