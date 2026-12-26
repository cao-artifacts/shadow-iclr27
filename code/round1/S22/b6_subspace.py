"""b6_subspace: capsweep analyzer for plan step S22 (restricted-basis subspace analysis).

Registered with code/anchor/capsweep.py (plan step S07); see code/round1/S22/run_sweep.sh:

    source code/env.sh
    OMP_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep --dtype float32 --split test --windows quarter,late \
        --analyzer b6=code/round1/S22/b6_subspace.py:analyze --save-npz --workers 8 --threads 8 --out <dir>

Precision. The sweep runs in float32 so that ctx.dense() and the output/error path are exactly those of
b4_confirm/b2_mechanism (float32 attention, float32 bases). Every spectral quantity (J, J_H, J_O, all
eigendecompositions, energy shares, capture ratios, angles, bounds, the shuffle null) is computed in float64 from
the same float32 inputs; bases are cast to float32 only to evaluate the diagnostic, as b4 does
(`evecs[:, order].to(dtype)`). The selected sets use the float32 anchor weights as b2/b4 (h2lab.topk_mask).

Notation (tex/appendix.tex App A/C): anchor a = first query of the window, history keys k_j (j < start),
beta = attention scale, R = frozen root, p_a = softmax(beta k_j^T a), kbar = sum_j p_a(j) k_j,
w_j = sqrt(beta) R (k_j - kbar), u_i = sqrt(beta) R^{-1} (q_i - a), J = sum_j p_a(j) w_j w_j^T = beta R C R.
b2/b4 diagonalise beta*J; eigenvalues and traces here are those of J itself (review-2 (D)).
A basis U (d x r, orthonormal) gives t_ij = u_i^T U U^T w_j; the exact-exponential diagnostic uses the history logit
s_a(j) + c_i + t_ij with the legal block keys exact; the error is ||out - dense|| / Vmax per row (ctx.err).

Error keys (all 32 rows, as b4): anchor_only.r0; local.r{1,2,4,8,16}.exactexp; global.r8.exactexp;
random.r{1,8}.{exactexp,p2} (archived seed 20260910); on test windows random_s<seed>.r{1,8}.{exactexp,p2} for
seeds 20260911..20260915 (h2lab.random_basis seed argument); per budget tag f<frac:.6f>:
<tag>.restricted.r{1,2,4,8,16}, <tag>.self.r8, <tag>.c.<control>.r8 (all exact exponential).

Per budget f in {1/128, 1/64, 1/16}, m = max(1, round(f N)), H = top-m keys by p_a:
  restricted      J_H = sum_{j in H} p_a w_j w_j^T (centre kbar, weights not renormalised), J_O = J - J_H;
                  per r: ||sin Theta||_F, ||sin Theta||_2, max angle between U_r(J) and U_r(J_H), capture
                  tr(B_r^T J B_r)/sum_{i<=r} lambda_i(J), energy share E_r; r = 8 also the 8 cosines, ||P - P_H||_2 and
                  ||P - P_H||_F from the projectors, one-sided angle of B_8(J_H) into U_12(J), Ky Fan gap-free bound
                  sum_{i<=8} lambda_i(J_O)/sum_{i<=8} lambda_i(J) and its data-dependent version
                  1 - sum_{i<=8} lambda_i(J_H)/sum_{i<=8} lambda_i(J), eta = ||J_O||_2, ||J_O||_F, tr J_O,
                  tr(U_8^T J_O U_8), eigenvalues of J_H (top 17) and J_O (top 10).
  rank-m remark   max_{j in O} ||w_j||^2, T max_O ||w_j||^2, beta ||R||_2^2 T max_O ||k_j - kbar||^2 and, when m < d,
                  sum_{l>m} lambda_l(J) and span_resid = tr((I - P_span{w_j: j in H}) J).
  self-centred    (Q10) J_H^self centred at kbar_H: top-8 basis, energy share of H with kbar_H-centred deviations,
                  capture, angles, r8 error, and the identity J_H = J_H^self + M beta R dd^T R (d = kbar_H - kbar).
  controls (r=8)  centre kbar and J_S = sum_{j in S} p_a w_j w_j^T for every S: tail (B_8 of J_O), unif0-2 (uniform
                  m-subsets), next (ranks m+1..2m by p_a), pas0-2 (m keys drawn by p_a without replacement, Gumbel
                  top-m), lev (top-m by p_a ||U_8^T w_j||^2, the exact energy-share maximiser for fixed U_8), geo (top-m
                  by ||U_8^T w_j||^2), mm0-2 (keys drawn by p_a without replacement until the drawn mass reaches mass(H));
                  energy share, mass, size, overlap with H, capture, ||sin Theta||_F, max angle and r8 error.
  shuffle null    (g) p_a permuted over the history keys (3 seeds): kbar, J, U_8, the top-m set and E recomputed;
                  M is the sum of the same sorted top-m values and must equal the observed M bit for bit.
TV (A)            history-conditional distributions p_i(j) ∝ p_a(j) exp(t_ij) per basis (dense: exp(u_i^T w_j));
                  vectors tv.<basis>~<ref> hold rows 1..31 (row 0 has u = 0).

All random draws are seeded from sha256(unit, window, purpose, seed index); any window can be recomputed alone.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

import h2lab

FRACS = (1 / 128, 1 / 64, 1 / 16)
RANKS = (1, 2, 4, 8, 16)
N_EIG = 17
RANDOM_SEEDS_EXTRA = (20260911, 20260912, 20260913, 20260914, 20260915)
TEST_SEQS = (4, 5, 6, 7)
N_CTRL_SEEDS = 3
N_SHUFFLE = 3
CTRL_NAMES = ("tail", "unif0", "unif1", "unif2", "next", "pas0", "pas1", "pas2", "lev", "geo", "mm0", "mm1", "mm2")
BATCH = 8
F64 = torch.float64


def ftag(frac):
    return f"f{frac:.6f}"


def seed_of(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)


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


def gumbel(rng, n, dev):
    return torch.as_tensor(-np.log(-np.log(np.clip(rng.random(n), 1e-300, 1 - 1e-16))), device=dev, dtype=F64)


class Batch:
    """Batched diagnostic outputs (float32, same arithmetic as h2lab.softmax_output), errors and TVs."""

    def __init__(self, ctx, base, w, u, inter):
        d = ctx.dense()
        self.ctx, self.base, self.w, self.u = ctx, base, w, u
        self.lc, self.vh, self.vc = d["lc"], d["vh"], d["vc"]
        self.mxc = self.lc.max(dim=1).values                        # (L,) max of the legal block logits
        self.pending, self.errors, self.tv = [], {}, {}
        self.qref = {"dense": torch.softmax(base + inter, dim=1)}

    def add(self, key, basis=None, zero=False, p2=False, tv=("local.r8",), keep=False):
        if zero:
            t = torch.zeros_like(self.base)
        else:
            b = basis.to(self.base.dtype)
            t = (self.u @ b) @ (self.w @ b).T
        self.pending.append((key, t, p2, tuple(tv), keep))
        if len(self.pending) >= BATCH:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        items, self.pending = self.pending, []
        rows = []                                                   # (error key, tv refs, keep name)
        nq, nh = self.base.shape
        nb = sum(2 if p2 else 1 for _, _, p2, _, _ in items)
        lh = torch.empty((nb, nq, nh), dtype=self.base.dtype, device=self.base.device)
        i = 0
        for key, t, p2, tv, keep in items:
            torch.add(self.base, t, out=lh[i])
            rows.append((key if key == "anchor_only.r0" or not key.startswith(("local.", "global.", "random"))
                         else key + ".exactexp", tv, key if keep or tv else None, key))
            i += 1
            if p2:
                torch.add(self.base, torch.log1p(t + 0.5 * t * t), out=lh[i])
                rows.append((key + ".p2", (), None, None))
                i += 1
        mxh = lh.max(dim=2).values                                  # (nb, L)
        mx = torch.maximum(mxh, self.mxc[None, :])
        ph = torch.exp(lh - mxh[..., None])                         # history part, max 1 per row
        sh = ph.sum(dim=2)
        scale_h = torch.exp(mxh - mx)
        pc = torch.exp(self.lc[None] - mx[..., None])
        z = sh * scale_h + pc.sum(dim=2)
        num = (ph.reshape(nb * nq, nh) @ self.vh).reshape(nb, nq, -1) * scale_h[..., None] + pc @ self.vc
        out = num / z[..., None]
        for b, (ekey, tv, name, key) in enumerate(rows):
            self.errors[ekey] = self.ctx.err(out[b])
            if name is None:
                continue
            qh = ph[b] / sh[b][:, None]
            if key == "local.r8":
                self.qref["local.r8"] = qh
            for ref in tv:
                self.tv[f"tv.{key}~{ref}"] = (0.5 * (qh - self.qref[ref]).abs().sum(dim=1))[1:].double().cpu().numpy()


def analyze(ctx):
    d = ctx.dense()
    qw, kh = d["qw"], d["kh"]
    nh, dim = kh.shape
    dt, dev = kh.dtype, kh.device
    beta = float(ctx.scale)
    sb = math.sqrt(beta)
    is_test = int(ctx.seq_index) in TEST_SEQS
    unit, window, identity = ctx.unit, ctx.window, ctx.identity
    root32 = torch.as_tensor(ctx.geom["root"], device=dev, dtype=dt)
    invroot32 = torch.as_tensor(ctx.geom["invroot"], device=dev, dtype=dt)
    # ---- float32 diagnostic path, line by line as b4_confirm.analyze
    a = qw[0]
    sa = beta * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    vt = math.sqrt(beta) * (kh - kbar) @ root32
    ut = math.sqrt(beta) * (qw - a) @ invroot32
    base = sa[None, :] + beta * ((qw - a) @ kbar)[:, None]
    inter = ut @ vt.T
    # ---- float64 spectral path
    kh64, a64 = kh.to(F64), a.to(F64)
    root = torch.as_tensor(ctx.geom["root"], device=dev, dtype=F64)
    sa64 = beta * (kh64 @ a64)
    pa = torch.softmax(sa64, dim=0)
    logpa = torch.log_softmax(sa64, dim=0)
    kbar64 = pa @ kh64
    kr = sb * (kh64 @ root)                                       # reused by the shuffle null
    w = kr - sb * (kbar64 @ root)[None, :]
    jmat = sym((w * pa[:, None]).T @ w)                           # J = beta R C R
    lam, vec = eigh_desc(jmat)
    trj = float(torch.trace(jmat))
    topsum = {r: float(lam[:r].sum()) for r in RANKS}
    zall = w @ vec[:, :16]
    zsq = zall ** 2
    etot = {r: float((pa * zsq[:, :r].sum(dim=1)).sum()) for r in RANKS}
    g8 = zsq[:, :8].sum(dim=1)                                    # ||U_8^T w_j||^2
    e8 = pa * g8                                                  # energy of key j in U_8
    root_norm2 = float(torch.linalg.matrix_norm(root, 2)) ** 2
    scal = dict(history=nh, ess=float(1 / (pa ** 2).sum()), J_trace=trj, J_eig=[float(x) for x in lam[:N_EIG]],
                J_gap8_rel=float((lam[7] - lam[8]) / lam[7]), J_min_eig=float(lam[-1]),
                identity_gap=float((d["lh"] - base - inter).abs().max()))
    bt = Batch(ctx, base, vt, ut, inter)
    # ---- full-history bases
    bt.add("local.r8", vec[:, :8], tv=("dense",), keep=True)
    bt.flush()                                                    # local.r8 is the TV reference of later bases
    for r in RANKS:
        if r != 8:
            bt.add(f"local.r{r}", vec[:, :r], tv=())
    bt.add("anchor_only.r0", zero=True, tv=("local.r8", "dense"))
    gbasis = torch.as_tensor(ctx.geom["global_basis"], device=dev, dtype=dt)
    bt.add("global.r8", gbasis[:, :8], tv=("local.r8", "dense"))
    rb = torch.as_tensor(h2lab.random_basis(dim, identity), device=dev, dtype=dt)
    bt.add("random.r1", rb[:, :1], p2=True, tv=())
    bt.add("random.r8", rb[:, :8], p2=True, tv=("local.r8", "dense"))
    if is_test:
        for seed in RANDOM_SEEDS_EXTRA:
            rbs = torch.as_tensor(h2lab.random_basis(dim, identity, seed=seed), device=dev, dtype=dt)
            bt.add(f"random_s{seed}.r1", rbs[:, :1], p2=True, tv=())
            bt.add(f"random_s{seed}.r8", rbs[:, :8], p2=True, tv=())
    # ---- per budget
    for frac in FRACS:
        tag = ftag(frac)
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa, m)                             # float32 anchor weights, as b2/b4
        mass = float(pa[mask].sum())
        tail_t = float((pa * (~mask)).sum())
        scal[f"{tag}.m"] = m
        scal[f"{tag}.M"] = mass
        scal[f"{tag}.T"] = tail_t
        scal[f"{tag}.T32"] = float((wa * (~mask)).sum())         # b2 anchor_tail_mass / b4 tail_mass (float32)
        wh, pah = w[mask], pa[mask]
        jh = sym((wh * pah[:, None]).T @ wh)
        jo = sym(jmat - jh)
        lam_h, vec_h = eigh_desc(jh)
        lam_o, vec_o = eigh_desc(jo)
        u8 = vec[:, :8]
        scal[f"{tag}.JH_eig"] = [float(x) for x in lam_h[:N_EIG]]
        scal[f"{tag}.JO_eig"] = [float(x) for x in lam_o[:10]]
        scal[f"{tag}.JO_min_eig"] = float(lam_o[-1])
        scal[f"{tag}.eta"] = float(lam_o[0])
        scal[f"{tag}.JO_fro"] = float(torch.linalg.matrix_norm(jo, "fro"))
        scal[f"{tag}.JO_tr"] = float(torch.trace(jo))
        scal[f"{tag}.JO_in_U8"] = float(torch.trace(u8.T @ jo @ u8))
        scal[f"{tag}.kyfan8"] = float(lam_o[:8].sum()) / topsum[8]
        scal[f"{tag}.kyfan8_data"] = 1 - float(lam_h[:8].sum()) / topsum[8]
        for r in RANKS:
            bh = vec_h[:, :r]
            ang = angles(vec[:, :r], bh)
            if r == 8:
                scal[f"{tag}.r8.cos"] = ang["cos"]
            scal[f"{tag}.r{r}.sinF"] = ang["sinF"]
            scal[f"{tag}.r{r}.sin2"] = ang["sin2"]
            scal[f"{tag}.r{r}.maxang"] = ang["maxang"]
            scal[f"{tag}.r{r}.cap"] = float(torch.trace(bh.T @ jmat @ bh)) / topsum[r]
            scal[f"{tag}.r{r}.E"] = float((pah * zsq[mask, :r].sum(dim=1)).sum()) / etot[r]
            bt.add(f"{tag}.restricted.r{r}", bh, tv=(("local.r8", "dense") if r == 8 else ()))
        dp = sym(u8 @ u8.T - vec_h[:, :8] @ vec_h[:, :8].T)
        scal[f"{tag}.r8.PmPH_2"] = float(torch.linalg.eigvalsh(dp).abs().max())
        scal[f"{tag}.r8.PmPH_F"] = float(torch.linalg.matrix_norm(dp, "fro"))
        scal[f"{tag}.contain12.maxang"] = angles(vec[:, :12], vec_h[:, :8])["maxang"]
        # rank-m remark (S52)
        wo2 = (w[~mask] ** 2).sum(dim=1)
        scal[f"{tag}.maxO_w2"] = float(wo2.max())
        scal[f"{tag}.TBw2"] = tail_t * float(wo2.max())
        scal[f"{tag}.RB"] = beta * root_norm2 * tail_t * float(((kh64[~mask] - kbar64) ** 2).sum(dim=1).max())
        if m < dim:
            scal[f"{tag}.tailspec_m"] = float(lam[m:].sum())
            uh, sh, _ = torch.linalg.svd(wh.T, full_matrices=False)
            rk = int((sh > sh[0] * 1e-10).sum())
            span = uh[:, :rk]
            scal[f"{tag}.span_resid"] = trj - float(torch.trace(span.T @ jmat @ span))
            scal[f"{tag}.span_rank"] = rk
        # self-centred restricted covariance (Q10)
        kbar_h = (pah @ kh64[mask]) / pah.sum()
        ws = sb * (kh64[mask] - kbar_h) @ root
        jhs = sym((ws * pah[:, None]).T @ ws)
        dvec = sb * (kbar_h - kbar64) @ root
        ident = jh - jhs - float(pah.sum()) * torch.outer(dvec, dvec)
        scal[f"{tag}.self.identity_resid"] = float(ident.abs().max() / jh.abs().max())
        lam_s, vec_s = eigh_desc(jhs)
        ang = angles(u8, vec_s[:, :8])
        scal[f"{tag}.self.JHs_eig"] = [float(x) for x in lam_s[:10]]
        scal[f"{tag}.self.cos"] = ang["cos"]
        scal[f"{tag}.self.sinF"] = ang["sinF"]
        scal[f"{tag}.self.maxang"] = ang["maxang"]
        scal[f"{tag}.self.cap"] = float(torch.trace(vec_s[:, :8].T @ jmat @ vec_s[:, :8])) / topsum[8]
        scal[f"{tag}.self.E"] = float((pah * ((ws @ u8) ** 2).sum(dim=1)).sum()) / etot[8]
        bt.add(f"{tag}.self.r8", vec_s[:, :8], tv=("local.r8", "dense"))
        # controls at equal m (all centred at kbar)
        sets = {}
        for s in range(N_CTRL_SEEDS):
            rng = np.random.default_rng(seed_of("S22", unit, window, tag, "unif", s))
            sets[f"unif{s}"] = torch.as_tensor(rng.choice(nh, size=m, replace=False), device=dev)
        sets["next"] = torch.topk(wa, k=min(2 * m, nh)).indices[m:2 * m]
        for s in range(N_CTRL_SEEDS):
            rng = np.random.default_rng(seed_of("S22", unit, window, tag, "pas", s))
            sets[f"pas{s}"] = torch.topk(logpa + gumbel(rng, nh, dev), k=m).indices
        sets["lev"] = torch.topk(e8, k=m).indices
        sets["geo"] = torch.topk(g8, k=m).indices
        for s in range(N_CTRL_SEEDS):
            rng = np.random.default_rng(seed_of("S22", unit, window, tag, "mm", s))
            order = torch.argsort(logpa + gumbel(rng, nh, dev), descending=True)
            cum = torch.cumsum(pa[order], dim=0)
            size = int(torch.searchsorted(cum, torch.tensor([mass * (1 - 1e-12)], dtype=F64, device=dev)).item()) + 1
            sets[f"mm{s}"] = order[:min(size, nh)]
        e_top = float(e8[mask].sum()) / etot[8]
        others = [e_top]
        for name in CTRL_NAMES:
            if name == "tail":
                sel = ~mask
                basis = vec_o[:, :8]
            else:
                sel = torch.zeros(nh, dtype=torch.bool, device=dev)
                sel[sets[name]] = True
                wsel = w[sel]
                basis = eigh_desc(sym((wsel * pa[sel][:, None]).T @ wsel))[1][:, :8]
            key = f"{tag}.c.{name}"
            ang = angles(u8, basis)
            scal[key + ".E"] = float(e8[sel].sum()) / etot[8]
            scal[key + ".M"] = float(pa[sel].sum())
            scal[key + ".size"] = int(sel.sum())
            scal[key + ".overlap"] = int((sel & mask).sum())
            scal[key + ".cap"] = float(torch.trace(basis.T @ jmat @ basis)) / topsum[8]
            scal[key + ".sinF"] = ang["sinF"]
            scal[key + ".maxang"] = ang["maxang"]
            bt.add(f"{tag}.c.{name}.r8", basis, tv=("local.r8", "dense") if name == "tail" else ("local.r8",))
            if name in ("unif0", "unif1", "unif2", "next", "pas0", "pas1", "pas2", "geo"):
                others.append(scal[key + ".E"])
        scal[f"{tag}.lev_check_max_other"] = max(others)
        scal[f"{tag}.lev_check_ok"] = int(scal[f"{tag}.c.lev.E"] >= max(others) - 1e-12)
    # ---- (g) mass-geometry shuffle null (float64; observed value through the same function)
    def energy_mass(pw):
        wv = kr - sb * ((pw @ kh64) @ root)[None, :]
        _, vv = eigh_desc(sym((wv * pw[:, None]).T @ wv))
        ee = pw * ((wv @ vv[:, :8]) ** 2).sum(dim=1)
        tot = ee.sum()
        out = {}
        for frac in FRACS:
            vals, idx = torch.topk(pw, k=max(1, int(round(frac * nh))))
            out[ftag(frac)] = (float(ee[idx].sum() / tot), float(vals.sum()))
        return out

    obs = energy_mass(pa)
    for frac in FRACS:
        tag = ftag(frac)
        scal[f"{tag}.shuf.E_obs"], scal[f"{tag}.shuf.M_obs"] = obs[tag]
    for s in range(N_SHUFFLE):
        rng = np.random.default_rng(seed_of("S22", unit, window, "shuffle", s))
        res = energy_mass(pa[torch.as_tensor(rng.permutation(nh), device=dev)])
        for frac in FRACS:
            tag = ftag(frac)
            scal[f"{tag}.shuf.E{s}"], scal[f"{tag}.shuf.M{s}"] = res[tag]
            scal[f"{tag}.shuf.M_equal{s}"] = int(res[tag][1] == obs[tag][1])
    bt.flush()
    return dict(errors=bt.errors, scalars=scal, vectors=bt.tv)
