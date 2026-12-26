"""norms128: capsweep analyzer for YQb5 W5 -- the gate-vs-P2 and gate-vs-per-query rankings under four error measures.

Derived from code/anchor/b7_covariation_norms.py (S41, m = N/64 only; archived, unchanged) and the gate128_p2 arm of
code/round2/T6/t6a_projected.py. Every approximation is computed with the operations of code/anchor/b4_confirm.analyze
(same order), so in float32 the vmax.* keys reproduce results/b4_test and results/round1/S41/norms_test, and
gate.anchor_mass.f0.007812.local8_p2 (= t6a gate128_p2) reproduces results/round2/T6/t6a up to fp32-vs-fp64 noise.

Arms (history keys j < start; the legal in-block keys are exact in every arm):
  anchor_only.r0                                  zero-order tilt only (no direction, no exact keys)
  local.r8.exactexp / local.r8.p2                 local r = 8 basis, e^t / P2(t) on every key (P2 = standalone summary)
  global.r8.exactexp                              frozen global r = 8 basis, e^t
  gate.anchor_mass.<f>.anchor_only                top m = max(1, round(f N)) keys by the block-first anchor mass exact,
                                                  zero-order remainder (the gate of sec:gated), f in 1/128, 1/64, 1/16, 1/8
  gate.anchor_mass.<f>.drop                       same exact set, the rest dropped (f = 1/128, 1/64)
  gate.anchor_mass.<f>.local8_p2                  same exact set, P2(t) on the rest (f = 1/128: t6a gate128_p2; 1/64: gate64_p2)
  gate.query_own_topk.<f>.drop / .anchor_only     each query's own top m logits exact, rest dropped / zero-order (f = 1/128, 1/64)

Error measures per row i (keys "<measure>.<arm>"):
  vmax   ||o_hat_i - o_i|| / max_{j<=i} ||v_j||          (L2/Vmax, the paper's measure; capsweep ctx.err)
  onorm  ||o_hat_i - o_i|| / ||o_i||                      (output-relative)
  rms    ||o_hat_i - o_i|| / sqrt(mean_{j<=i} ||v_j||^2)  (causal value RMS)
  raw    ||o_hat_i - o_i||
capsweep stores the window mean and median of each. Window scalars added here (robust output-relative versions):
  fro.<arm>        ||O_hat - O||_F / ||O||_F over the window's rows (pooled relative error of the block)
  trim10.<arm>     10%-trimmed mean of the row onorm values (int(0.1 L) rows cut at each end)
  onorm_mean, onorm_median, onorm_min, vmax_mean, vrms_mean, history, m128, m64
Nothing here depends on the model, the item set or a metadata path.

    source code/env.sh
    PYTHONDONTWRITEBYTECODE=1 python3 code/anchor/capsweep.py sweep \
        --analyzer norms128=code/rebuttal/offline/norms128.py:analyze \
        --captures <root> --geometry <geometry.npz> --models llama,qwen --seqs 4,5,6,7 \
        --heads 0,1 --windows quarter,late --dtype float32 --out <new dir>
"""
from __future__ import annotations

import math

import torch

import h2lab

GATE_FRACS = (1 / 128, 1 / 64)              # gate drop / zero / P2 and own top-k (drop, zero)
EXTRA_GATE_FRACS = (1 / 16, 1 / 8)          # gate zero only (budget at which the gate matches per-query selection)
NORMS = ("vmax", "onorm", "rms", "raw")


def ftag(frac):
    return f"f{frac:.6f}"


def arm_names():
    names = ["anchor_only.r0", "local.r8.exactexp", "local.r8.p2", "global.r8.exactexp"]
    for frac in GATE_FRACS:
        t = ftag(frac)
        names += [f"gate.anchor_mass.{t}.anchor_only", f"gate.anchor_mass.{t}.drop", f"gate.anchor_mass.{t}.local8_p2",
                  f"gate.query_own_topk.{t}.drop", f"gate.query_own_topk.{t}.anchor_only"]
    names += [f"gate.anchor_mass.{ftag(f)}.anchor_only" for f in EXTRA_GATE_FRACS]
    return tuple(names)


ARMS = arm_names()


def analyze(ctx):
    d = ctx.dense()
    q, k, v, scale, start, stop = ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.stop
    geom, device, dtype = ctx.geom, ctx.device, ctx.dtype
    if geom is None:
        raise ValueError("norms128 needs the frozen geometry (root, invroot, global_basis): pass --geometry")
    qw, kh, vh, vc, lh, lc, ref = d["qw"], d["kh"], d["vh"], d["vc"], d["lh"], d["lc"], d["ref"]
    nh = kh.shape[0]

    # ---- b4_confirm.analyze: anchor decomposition and bases, same operations in the same order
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
    p2_8 = None
    for name, basis in bases.items():
        b = basis[:, :8]
        z, c = vt @ b, ut @ b
        t = c @ z.T
        outs[f"{name}.r8.exactexp"] = h2lab.softmax_output(base + t, lc, vh, vc)[0]
        if name == "local":
            p2_8 = torch.log1p(t + 0.5 * t * t)
            outs["local.r8.p2"] = h2lab.softmax_output(base + p2_8, lc, vh, vc)[0]
    drop = torch.full_like(lh, float("-inf"))
    approx = {"drop": drop, "anchor_only": base, "local8_p2": base + p2_8}
    ms = {}
    for frac in GATE_FRACS + EXTRA_GATE_FRACS:
        tag = ftag(frac)
        m = max(1, int(round(frac * nh)))
        ms[tag] = m
        mask = h2lab.topk_mask(wa, m)
        names = ("anchor_only", "drop", "local8_p2") if frac in GATE_FRACS else ("anchor_only",)
        for aname in names:
            outs[f"gate.anchor_mass.{tag}.{aname}"] = h2lab.softmax_output(
                torch.where(mask[None, :], lh, approx[aname]), lc, vh, vc)[0]
        if frac in GATE_FRACS:
            own = h2lab.topk_mask(lh, m)
            for aname in ("drop", "anchor_only"):
                outs[f"gate.query_own_topk.{tag}.{aname}"] = h2lab.softmax_output(
                    torch.where(own, lh, approx[aname]), lc, vh, vc)[0]
    assert set(outs) == set(ARMS), sorted(set(outs) ^ set(ARMS))

    # ---- divisors (b7_covariation_norms)
    denom = d["denom"]
    vn2 = torch.linalg.norm(v[:stop], dim=1).double() ** 2
    count = torch.arange(1, stop + 1, dtype=torch.float64, device=vn2.device)
    vrms = torch.sqrt(torch.cumsum(vn2, dim=0) / count)[start:stop]
    onorm = torch.linalg.norm(ref, dim=1).double()
    L = onorm.shape[0]
    cut = int(0.1 * L)

    errors, scalars = {}, {}
    for name in ARMS:
        dn = torch.linalg.norm(outs[name] - ref, dim=1)
        errors[f"vmax.{name}"] = (dn / denom).double().cpu().numpy()          # bitwise ctx.err(out)
        dn64 = dn.double()
        rel = dn64 / torch.clamp(onorm, min=1e-30)
        errors[f"onorm.{name}"] = rel.cpu().numpy()
        errors[f"rms.{name}"] = (dn64 / torch.clamp(vrms, min=1e-30)).cpu().numpy()
        errors[f"raw.{name}"] = dn64.cpu().numpy()
        scalars[f"fro.{name}"] = float(torch.sqrt((dn64 ** 2).sum() / torch.clamp((onorm ** 2).sum(), min=1e-300)))
        srt = torch.sort(rel).values
        scalars[f"trim10.{name}"] = float(srt[cut:L - cut].mean())
    vmax = d["vmax"].double()
    scalars.update(history=nh, m128=ms[ftag(1 / 128)], m64=ms[ftag(1 / 64)], vmax_mean=float(vmax.mean()),
                   vrms_mean=float(vrms.mean()), onorm_mean=float(onorm.mean()),
                   onorm_median=float(torch.quantile(onorm, 0.5)), onorm_min=float(onorm.min()))
    return dict(errors=errors, scalars=scalars, vectors={})
