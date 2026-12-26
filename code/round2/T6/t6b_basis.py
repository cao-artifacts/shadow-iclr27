"""t6b_basis: sink-excluded restricted basis (round-2 Task 6, T6b-2).

Derived from code/round1/S22/b6_subspace.py (sha256 0287da2caaeab52ecd0632b4eae28c01c9f539d543d5e7d4dfeed775c9fb6c7a):
the float32 diagnostic path, the float64 spectral path, the Batch arithmetic and the restricted basis are those of
b6_subspace, so the archived S22 values of local.r8, global.r8 and <tag>.restricted.r8 are reproduced; the S22 rank sweep,
self-centred basis, controls, random bases, TV and shuffle null are removed. capsweep analyzer:

    source code/env.sh
    OMP_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep --dtype float32 --split test --windows quarter,late \
        --analyzer t6b=code/round2/T6/t6b_basis.py:analyze --save-npz --workers 8 --threads 8 \
        --captures <archive>/data/captures \
        --geometry <archive>/data/geometry_compact.npz --out results/round2/T6/t6b

Notation (b6_subspace): anchor a = first query of the window, history keys k_j (j < start; history index j is
sequence position j), beta = attention scale, R = frozen root, p_a = softmax(beta k_j^T a), kbar = sum_j p_a(j) k_j,
w_j = sqrt(beta) R (k_j - kbar), J = sum_j p_a(j) w_j w_j^T, U_8 = leading 8 eigenvectors of J. S = positions 0..3.
Per budget f in {1/128 (primary), 1/64 (descriptive)}, m = max(1, round(f N)), sets chosen with the float32 anchor
weights as in b2/b4/S22 (h2lab.topk_mask):
  H         top-m keys by p_a; J_H = sum_{j in H} p_a(j) w_j w_j^T (S22 restricted basis)       -> <tag>.restricted.r8
  H'        top-m keys by p_a among positions >= 4; J_H' the same with H' (full-history centre kbar, weights
            not renormalised)                                                                     -> <tag>.hprime.r8
  H' (rc)   secondary, a different question: the same keys with the centre recomputed from the sink-excluded history,
            kbar_S' = sum_{j>=4} p_a(j) k_j / sum_{j>=4} p_a(j), w'_j = sqrt(beta) R (k_j - kbar_S')  -> <tag>.hprime_rc.r8
Budget-free, descriptive: notS = all keys at positions >= 4 with centre kbar (J minus the sink summands) -> notS.r8;
notS_rc = all keys at positions >= 4 with centre kbar_S' (the covariance J_S' of the sink-excluded population) -> notS_rc.r8.
Each basis B (d x 8) is evaluated with the same exact-exponential diagnostic: history logit s_a(j) + c_i + t_ij with
t = (u B)(w B)^T in the full-history decomposition (only the basis changes), float32, legal block exact; error keys
local.r8.exactexp, global.r8.exactexp, anchor_only.r0 (as S22) and the keys above (err = ctx.err, L2/Vmax).
Scalars (float64 spectra): history, ess, J_trace, J_eig (top 17), J_gap8_rel, identity_gap, mass_S (anchor mass of S);
per tag: m, M, T32, r8.cap, r8.E, r8.maxang, r8.sinF (S22 names, H), n_HandS; and for B in (hprime, hprime_rc):
<tag>.<B>.M (anchor mass of H'), .cap = tr(B^T J B) / sum_{l<=8} lambda_l(J), .E (energy share of H' in U_8(J), with
the kbar-centred w), .maxang, .sinF (principal angles to U_8(J)), .capS = tr(B^T J_S' B) / sum_{l<=8} lambda_l(J_S')
(capture of the sink-excluded population covariance), <tag>.n_HandHp; r8.capS (H); for notS, notS_rc: .cap, .capS,
.maxang, .sinF; capS.local (U_8(J) on J_S').
"""
from __future__ import annotations

import math

import torch

import h2lab

FRACS = (1 / 128, 1 / 64)
SINK = 4                                   # history positions 0..3 (S25: b7_shared_set.SINK)
N_EIG = 17
BATCH = 8
F64 = torch.float64


def ftag(frac):
    return f"f{frac:.6f}"


def eigh_desc(mat):
    """Symmetric eigendecomposition, eigenvalues descending (argsort as in b2_mechanism/b4_confirm)."""
    ev, evec = torch.linalg.eigh(mat)
    order = torch.argsort(ev, descending=True)
    return ev[order], evec[:, order]


def sym(mat):
    return (mat + mat.T) / 2


def angles(a, b):
    """Principal angles between span(a) and span(b) (orthonormal columns)."""
    s = torch.linalg.svdvals(a.T @ b).clamp(min=0.0, max=1.0)
    sin2 = (1 - s * s).clamp(min=0.0)
    th = torch.atan2(torch.sqrt(sin2), s)
    return dict(cos=[float(x) for x in s], sinF=float(torch.sqrt(sin2.sum())), sin2=float(torch.sqrt(sin2.max())),
                maxang=float(torch.rad2deg(th.max())))


class Batch:
    """Batched diagnostic outputs (float32, the b6_subspace arithmetic; the TV part is removed)."""

    def __init__(self, ctx, base, w, u):
        d = ctx.dense()
        self.ctx, self.base, self.w, self.u = ctx, base, w, u
        self.lc, self.vh, self.vc = d["lc"], d["vh"], d["vc"]
        self.mxc = self.lc.max(dim=1).values                        # (L,) max of the legal block logits
        self.pending, self.errors = [], {}

    def add(self, key, basis=None, zero=False):
        if zero:
            t = torch.zeros_like(self.base)
        else:
            b = basis.to(self.base.dtype)
            t = (self.u @ b) @ (self.w @ b).T
        self.pending.append((key, t))
        if len(self.pending) >= BATCH:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        items, self.pending = self.pending, []
        keys = []
        nq, nh = self.base.shape
        nb = len(items)
        lh = torch.empty((nb, nq, nh), dtype=self.base.dtype, device=self.base.device)
        for i, (key, t) in enumerate(items):
            torch.add(self.base, t, out=lh[i])
            keys.append(key if key == "anchor_only.r0" or not key.startswith(("local.", "global.", "random"))
                        else key + ".exactexp")
        mxh = lh.max(dim=2).values                                  # (nb, L)
        mx = torch.maximum(mxh, self.mxc[None, :])
        ph = torch.exp(lh - mxh[..., None])                         # history part, max 1 per row
        sh = ph.sum(dim=2)
        scale_h = torch.exp(mxh - mx)
        pc = torch.exp(self.lc[None] - mx[..., None])
        z = sh * scale_h + pc.sum(dim=2)
        num = (ph.reshape(nb * nq, nh) @ self.vh).reshape(nb, nq, -1) * scale_h[..., None] + pc @ self.vc
        out = num / z[..., None]
        for b, ekey in enumerate(keys):
            self.errors[ekey] = self.ctx.err(out[b])


def analyze(ctx):
    d = ctx.dense()
    qw, kh = d["qw"], d["kh"]
    nh, dim = kh.shape
    dt, dev = kh.dtype, kh.device
    beta = float(ctx.scale)
    sb = math.sqrt(beta)
    root32 = torch.as_tensor(ctx.geom["root"], device=dev, dtype=dt)
    invroot32 = torch.as_tensor(ctx.geom["invroot"], device=dev, dtype=dt)
    # ---- float32 diagnostic path, line by line as b4_confirm.analyze (b6_subspace lines 175-183)
    a = qw[0]
    sa = beta * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    vt = math.sqrt(beta) * (kh - kbar) @ root32
    ut = math.sqrt(beta) * (qw - a) @ invroot32
    base = sa[None, :] + beta * ((qw - a) @ kbar)[:, None]
    inter = ut @ vt.T
    # ---- float64 spectral path (b6_subspace lines 184-205)
    kh64, a64 = kh.to(F64), a.to(F64)
    root = torch.as_tensor(ctx.geom["root"], device=dev, dtype=F64)
    sa64 = beta * (kh64 @ a64)
    pa = torch.softmax(sa64, dim=0)
    kbar64 = pa @ kh64
    kr = sb * (kh64 @ root)
    w = kr - sb * (kbar64 @ root)[None, :]
    jmat = sym((w * pa[:, None]).T @ w)                           # J = beta R C R
    lam, vec = eigh_desc(jmat)
    trj = float(torch.trace(jmat))
    top8 = float(lam[:8].sum())
    u8 = vec[:, :8]
    zsq8 = (w @ u8) ** 2
    etot8 = float((pa * zsq8.sum(dim=1)).sum())
    nsink = min(SINK, nh)
    notS = torch.arange(nh, device=dev) >= nsink
    scal = dict(history=nh, ess=float(1 / (pa ** 2).sum()), J_trace=trj, J_eig=[float(x) for x in lam[:N_EIG]],
                J_gap8_rel=float((lam[7] - lam[8]) / lam[7]), identity_gap=float((d["lh"] - base - inter).abs().max()),
                sink_positions=nsink, mass_S=float(pa[~notS].sum()))
    # sink-excluded population: centre kbar_S' and covariance J_S' (weights p_a on positions >= 4)
    pa_ns = pa[notS]
    kbar_ns = (pa_ns @ kh64[notS]) / pa_ns.sum()
    wrc = kr - sb * (kbar_ns @ root)[None, :]
    jS = sym((wrc[notS] * pa_ns[:, None]).T @ wrc[notS])
    lamS, vecS = eigh_desc(jS)
    top8S = float(lamS[:8].sum())

    def cap(basis):
        return float(torch.trace(basis.T @ jmat @ basis)) / top8

    def capS(basis):
        return float(torch.trace(basis.T @ jS @ basis)) / top8S

    bt = Batch(ctx, base, vt, ut)
    # ---- full-history bases (the local basis alone in the first batch, as S22)
    bt.add("local.r8", u8)
    bt.flush()
    bt.add("anchor_only.r0", zero=True)
    gbasis = torch.as_tensor(ctx.geom["global_basis"], device=dev, dtype=dt)
    bt.add("global.r8", gbasis[:, :8])
    scal["capS.local"] = capS(u8)
    # ---- budget-free sink-excluded bases (descriptive)
    for key, wv in (("notS", w), ("notS_rc", wrc)):
        bk = eigh_desc(sym((wv[notS] * pa_ns[:, None]).T @ wv[notS]))[1][:, :8]
        ang = angles(u8, bk)
        scal[f"{key}.cap"] = cap(bk)
        scal[f"{key}.capS"] = capS(bk)
        scal[f"{key}.maxang"] = ang["maxang"]
        scal[f"{key}.sinF"] = ang["sinF"]
        bt.add(f"{key}.r8", bk)
    # ---- per budget
    for frac in FRACS:
        tag = ftag(frac)
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa, m)                             # float32 anchor weights, as b2/b4/S22
        maskp = torch.zeros(nh, dtype=torch.bool, device=dev)
        maskp[nsink:] = h2lab.topk_mask(wa[nsink:], m)            # H': top m among positions >= 4
        scal[f"{tag}.m"] = m
        scal[f"{tag}.M"] = float(pa[mask].sum())
        scal[f"{tag}.T32"] = float((wa * (~mask)).sum())
        scal[f"{tag}.n_HandS"] = int((mask & ~notS).sum())
        scal[f"{tag}.n_HandHp"] = int((mask & maskp).sum())
        # restricted basis on H (S22 keys)
        wh, pah = w[mask], pa[mask]
        vec_h = eigh_desc(sym((wh * pah[:, None]).T @ wh))[1][:, :8]
        ang = angles(u8, vec_h)
        scal[f"{tag}.r8.cap"] = cap(vec_h)
        scal[f"{tag}.r8.capS"] = capS(vec_h)
        scal[f"{tag}.r8.E"] = float((pah * zsq8[mask].sum(dim=1)).sum()) / etot8
        scal[f"{tag}.r8.maxang"] = ang["maxang"]
        scal[f"{tag}.r8.sinF"] = ang["sinF"]
        bt.add(f"{tag}.restricted.r8", vec_h)
        # sink-excluded support H', full-history centre (primary) and recomputed centre (secondary)
        pap = pa[maskp]
        for key, wv in (("hprime", w), ("hprime_rc", wrc)):
            whp = wv[maskp]
            bk = eigh_desc(sym((whp * pap[:, None]).T @ whp))[1][:, :8]
            ang = angles(u8, bk)
            scal[f"{tag}.{key}.M"] = float(pap.sum())
            scal[f"{tag}.{key}.cap"] = cap(bk)
            scal[f"{tag}.{key}.capS"] = capS(bk)
            scal[f"{tag}.{key}.maxang"] = ang["maxang"]
            scal[f"{tag}.{key}.sinF"] = ang["sinF"]
            bt.add(f"{tag}.{key}.r8", bk)
        scal[f"{tag}.hprime.E"] = float((pap * zsq8[maskp].sum(dim=1)).sum()) / etot8
    bt.flush()
    return dict(errors=bt.errors, scalars=scal, vectors={})
