"""b7_covariation_norms: capsweep analyzer for plan step S41 part 1b (error normalizations of the Sec 5.2 pairing).

Section 5.2 correlates, across test windows, two errors that are both divided by the same running value scale
max_{j<=i} ||v_j|| (the L2/Vmax error of b4_confirm). This analyzer recomputes, per window, the per-row output error
of the two paired approximations and of the reference approximations of S41 part 1 (c), under four normalizations:

    vmax   ||o_hat_i - o_i|| / max_{j<=i} ||v_j||              (the paper's L2/Vmax; reproduces results/b4_test err_mean)
    raw    ||o_hat_i - o_i||                                   (no divisor)
    rms    ||o_hat_i - o_i|| / sqrt(mean_{j<=i} ||v_j||^2)     (value RMS over the keys row i attends to)
    onorm  ||o_hat_i - o_i|| / ||o_i||                          (relative to the exact output)

Error keys are "<norm>.<approximation>" for the approximations (names and code as in b4_confirm.analyze):
    local.r8.exactexp                       the few-direction diagnostic (local r=8 basis, exact exponential)
    gate.anchor_mass.f0.015625.anchor_only  the gated representation at m = N/64 (anchor-mass set + rank-one remainder)
    anchor_only.r0, global.r8.exactexp, local.r8.p2, gate.query_own_topk.f0.015625.drop   (reference pairs)
Window scalars: vmax_mean (mean over rows of max_{j<=i}||v_j||), log_vmax_mean, vmax_first (the divisor of b4's
rem_value_dispersion), vrms_mean, onorm_mean (mean ||o_i||), history.

The approximation code is copied operation for operation from code/anchor/b4_confirm.analyze (archived, unchanged),
and the dense reference comes from capsweep's ctx.dense(), which is b4_confirm's; the vmax.* keys therefore reproduce
the archived err_mean up to the fp32/tie noise documented by S07 (results/round1/S07). Used as

    python3 code/anchor/capsweep.py sweep --analyzer norms=b7_covariation_norms:analyze --split test \
        --windows quarter,late --out results/round1/S41/norms_test
"""
from __future__ import annotations

import math

import torch

import h2lab

FRAC = 1 / 64
TAG = f"f{FRAC:.6f}"
NORMS = ("vmax", "raw", "rms", "onorm")
PAIR = ("local.r8.exactexp", f"gate.anchor_mass.{TAG}.anchor_only")
REFERENCE = ("anchor_only.r0", "global.r8.exactexp", "local.r8.p2", f"gate.query_own_topk.{TAG}.drop")
APPROX = PAIR + REFERENCE


def analyze(ctx):
    d = ctx.dense()
    q, k, v, scale, start, stop, length = ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.stop, ctx.length
    geom, device, dtype = ctx.geom, ctx.device, ctx.dtype
    if geom is None:
        raise ValueError("b7_covariation_norms needs the frozen geometry (root, invroot, global_basis)")
    qw, kh, vh, vc, lh, lc, ref = d["qw"], d["kh"], d["vh"], d["vc"], d["lh"], d["lc"], d["ref"]
    nh = kh.shape[0]

    # ---- approximations: b4_confirm.analyze, same operations in the same order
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
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    order = torch.argsort(evals, descending=True)
    local_basis = evecs[:, order].to(dtype)
    bases = {"local": local_basis, "global": torch.as_tensor(geom["global_basis"], device=device, dtype=dtype)}
    outs = {"anchor_only.r0": h2lab.softmax_output(base, lc, vh, vc)[0]}
    for name, basis in bases.items():
        b = basis[:, :8]
        z, c = vt @ b, ut @ b
        t = c @ z.T
        outs[f"{name}.r8.exactexp"] = h2lab.softmax_output(base + t, lc, vh, vc)[0]
        if name == "local":
            p2_8 = torch.log1p(t + 0.5 * t * t)
            outs["local.r8.p2"] = h2lab.softmax_output(base + p2_8, lc, vh, vc)[0]
    m = max(1, int(round(FRAC * nh)))
    own = h2lab.topk_mask(lh, m)
    mask = h2lab.topk_mask(wa, m)
    outs[f"gate.anchor_mass.{TAG}.anchor_only"] = h2lab.softmax_output(torch.where(mask[None, :], lh, base), lc, vh, vc)[0]
    drop = torch.full_like(lh, float("-inf"))
    outs[f"gate.query_own_topk.{TAG}.drop"] = h2lab.softmax_output(torch.where(own, lh, drop), lc, vh, vc)[0]

    # ---- divisors
    denom = d["denom"]                                            # clamp(max_{j<=i} ||v_j||), fp32, as in b4
    vn2 = torch.linalg.norm(v[:stop], dim=1).double() ** 2
    count = torch.arange(1, stop + 1, dtype=torch.float64, device=vn2.device)
    vrms = torch.sqrt(torch.cumsum(vn2, dim=0) / count)[start:stop]
    onorm = torch.linalg.norm(ref, dim=1).double()

    errors = {}
    for name in APPROX:
        dn = torch.linalg.norm(outs[name] - ref, dim=1)
        errors[f"vmax.{name}"] = (dn / denom).double().cpu().numpy()      # bitwise the b4 err(out)
        dn64 = dn.double()
        errors[f"raw.{name}"] = dn64.cpu().numpy()
        errors[f"rms.{name}"] = (dn64 / torch.clamp(vrms, min=1e-30)).cpu().numpy()
        errors[f"onorm.{name}"] = (dn64 / torch.clamp(onorm, min=1e-30)).cpu().numpy()
    vmax = d["vmax"].double()
    scalars = dict(history=nh, m=m, vmax_mean=float(vmax.mean()), log_vmax_mean=float(torch.log(vmax.mean())),
                   vmax_first=float(vmax[0]), vrms_mean=float(vrms.mean()), onorm_mean=float(onorm.mean()))
    return dict(errors=errors, scalars=scalars, vectors={})
