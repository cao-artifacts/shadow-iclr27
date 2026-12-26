"""t6a_projected: projected-only correction, sink controls and exact-set controls for Sec. 4.4 (round-2 Task 6:
T6a, T6b-1, the gate arm of T6b-2, and the supplementary exact-set controls T6c).

Derived from code/round1/S21/e3_kernels.py (sha256 438a30708fe3f142ba6f2e27461c8e0b533e895b699634abd76217fdf995f8a8).
The window, the anchor decomposition, the local r=8 basis and the arms p2, diag, gate128_zero, gate128_p2 and
gate128_exactexp are computed line for line as in e3_kernels, so the archived S21 values are reproduced; the other S21
realizations (scaled, Taylor, Chebyshev, WLS, FAVOR+, sign split) are removed. capsweep analyzer, run in float64:

    source code/env.sh
    python3 code/anchor/capsweep.py sweep --analyzer t6a=code/round2/T6/t6a_projected.py:analyze \
        --captures <archive>/data/captures \
        --geometry <archive>/data/geometry_compact.npz \
        --split test --heads 0,1 --windows quarter,late --device cpu --dtype float64 --threads 8 --workers 8 \
        --save-npz --resume --out results/round2/T6/t6a

Notation (as e3_kernels): base_ij = s_a(j) + c_i; x_ij = u_i^T w_j (full interaction; the dense logit lh = base + x up
to rounding); t_ij = (u_i B)(w_j B)^T with B the leading 8 eigenvectors of the tilted key covariance; P2(t) = 1 + t +
t^2/2. History index j is sequence position j (capsweep: kh = k[:start], and the captures hold the keys of the whole
sequence from its first token).
Key sets: H = top m keys by p_a with m = max(1, round(N/128)) (the S21 gate set, h2lab.topk_mask); S = positions 0..3;
H' = top m keys by p_a among positions >= 4; H64 and H'64 the same with m = max(1, round(N/64)).
An arm gives key j of row i the history logit lh_ij on its exact set E ("full logits"), or base_ij + t_ij on E
(suffix _projexact, e^t on E), and base_ij + log P2(t_ij) on every other key unless stated; the legal in-block keys are
exact in every arm.

Error keys (per row, L2/Vmax against dense = ctx.err):
  p2, diag, gate128_zero, gate128_p2, gate128_exactexp   as e3_kernels (P2 everywhere; e^t everywhere; lh on H and
                                                         base / P2 / e^t on the rest)
  gate128_p2_projexact                                   e^t on H, P2 elsewhere (T6a)
  sink_only_p2[_projexact]                               E = S (T6b-1)
  gate128_or_sink_p2[_projexact]                         E = H u S
  gate128_minus_sink_p2[_projexact]                      E = H minus S
  sink_only_exactexp                                     lh on S, e^t elsewhere (endpoint with S exact)
  hprime128_p2[_projexact], hprime128_exactexp           E = H' (T6b-2 gate arm; _exactexp: lh on H', e^t elsewhere)
  gate64_p2, hprime64_p2                                 E = H64, H'64 (descriptive)
  ctrl.<c>_p2[_projexact]                                T6c exact sets of size m = N/128: c in unif0-2, next, pas0-2,
                                                         mm0-2 (the S22 control sets of b6_subspace with the same
                                                         seeds) and oracle (per row, the top m keys by
                                                         p_a(j) |P2(t_ij) - e^t_ij|)
  vsdiag.<X>                                             ||o_X - o_diag|| / Vmax for every non-control arm X
Vectors (per row): h_dense, h_diag (history mass of the dense and of the diagnostic row); pi_S, pi_H, pi_Hp (dense
history-conditional mass of S, H, H'); for every non-control arm X, with g = exp(logit - base):
  wk.X.d  = Gamma_i / M_i against the dense interaction, Gamma_i = sum_j p_a(j)|g_ij - e^x_ij|, M_i = sum_j p_a(j) e^x_ij
  wk.X.p  = the same with t in place of x (against the diagnostic)
  wk.X.dH, wk.X.pH, wk.X.dS, wk.X.pS   the parts of wk.X.d / wk.X.p over the keys in H and in S.
Scalars: history, rows, ess, identity_gap, gate128.m; set sizes and anchor masses (m128, m64, mass_S, mass_H,
mass_HminusS, mass_HorS, mass_Hp, mass_H64, mass_Hp64, n_HandS, n_HandHp, n_H64andS, n_HorS, n_HminusS); per control:
ctrl.<c>.M (anchor mass; oracle: mean over rows), ctrl.<c>.size, ctrl.<c>.overlap (with H); weighted-bound checks of
prop:weighted, wkviol.dense (err > 2 h_dense Gamma/M) and wkviol.proj (vsdiag > 2 h_diag Gamma/M with t), both must be 0.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

import h2lab

SINK = 4                                    # history positions 0..3 (S25: b7_shared_set.SINK)
N_CTRL_SEEDS = 3                            # b6_subspace.N_CTRL_SEEDS
CTRL_NAMES = ("unif0", "unif1", "unif2", "next", "pas0", "pas1", "pas2", "mm0", "mm1", "mm2", "oracle")
F64 = torch.float64
EXISTING = ("p2", "diag", "gate128_zero", "gate128_p2", "gate128_exactexp")
NEW = ("gate128_p2_projexact",
       "sink_only_p2", "sink_only_p2_projexact", "sink_only_exactexp",
       "gate128_or_sink_p2", "gate128_or_sink_p2_projexact",
       "gate128_minus_sink_p2", "gate128_minus_sink_p2_projexact",
       "hprime128_p2", "hprime128_p2_projexact", "hprime128_exactexp",
       "gate64_p2", "hprime64_p2")
MAIN_ARMS = EXISTING + NEW
CTRL_ARMS = tuple(f"ctrl.{c}_p2{v}" for c in CTRL_NAMES for v in ("", "_projexact"))
WK_PARTS = ("d", "p", "dH", "pH", "dS", "pS")


def log_p2(x):
    return torch.log1p(x + 0.5 * x * x)            # exactly the b4 / h2lab expression


def seed_of(*parts):
    """b6_subspace.seed_of (the S22 control sets are drawn with these seeds)."""
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)


def gumbel(rng, n, dev):
    """b6_subspace.gumbel."""
    return torch.as_tensor(-np.log(-np.log(np.clip(rng.random(n), 1e-300, 1 - 1e-16))), device=dev, dtype=F64)


def ftag(frac):
    return f"f{frac:.6f}"


def topk_excluding_sink(score, m, sink=SINK):
    """Boolean mask of the top-m history keys by score among positions >= sink."""
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask[sink:] = h2lab.topk_mask(score[sink:], m)
    return mask


def control_sets(wa, pa, logpa, mask, m, unit, window, tag, dev):
    """Index sets of the S22 equal-m controls (b6_subspace lines 294-309, same seeds): unif0-2, next, pas0-2, mm0-2."""
    nh = wa.shape[0]
    mass = float(pa[mask].sum())
    sets = {}
    for s in range(N_CTRL_SEEDS):
        rng = np.random.default_rng(seed_of("S22", unit, window, tag, "unif", s))
        sets[f"unif{s}"] = torch.as_tensor(rng.choice(nh, size=m, replace=False), device=dev)
    sets["next"] = torch.topk(wa, k=min(2 * m, nh)).indices[m:2 * m]
    for s in range(N_CTRL_SEEDS):
        rng = np.random.default_rng(seed_of("S22", unit, window, tag, "pas", s))
        sets[f"pas{s}"] = torch.topk(logpa + gumbel(rng, nh, dev), k=m).indices
    for s in range(N_CTRL_SEEDS):
        rng = np.random.default_rng(seed_of("S22", unit, window, tag, "mm", s))
        order = torch.argsort(logpa + gumbel(rng, nh, dev), descending=True)
        cum = torch.cumsum(pa[order], dim=0)
        size = int(torch.searchsorted(cum, torch.tensor([mass * (1 - 1e-12)], dtype=F64, device=dev)).item()) + 1
        sets[f"mm{s}"] = order[:min(size, nh)]
    return sets


# ------------------------------------------------------------------ analyzer
def analyze(ctx):
    d = ctx.dense()
    qw, kh, vh, lh, lc, ref, p_ref, denom, nh = (d[k] for k in ("qw", "kh", "vh", "lh", "lc", "ref", "p_ref", "denom", "nh"))
    vc = d["vc"]
    scale, dtype, device = ctx.scale, ctx.dtype, ctx.device
    # ---- window decomposition and local r=8 basis: e3_kernels lines 183-201, unchanged
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    root = torch.as_tensor(ctx.geom["root"], device=device, dtype=dtype)
    invroot = torch.as_tensor(ctx.geom["invroot"], device=device, dtype=dtype)
    vt = math.sqrt(scale) * kc_ @ root
    ut = math.sqrt(scale) * (qw - a) @ invroot
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    inter = ut @ vt.T
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    order = torch.argsort(evals, descending=True)
    b8 = evecs[:, order].to(dtype)[:, :8]
    z, c = vt @ b8, ut @ b8
    t = c @ z.T
    L = t.shape[0]

    errors, scalars, vectors = {}, {}, {}
    outs = {}                                                    # main arm -> output (for vsdiag)
    logk = {}                                                    # main arm -> log g, g in units of exp(base)

    def run(name, logits, lg=None):
        out, p = h2lab.softmax_output(logits, lc, vh, vc)
        errors[name] = ctx.err(out)
        if lg is not None:
            outs[name] = out
            logk[name] = lg
        return p

    # ---- existing arms, exactly as e3_kernels (run_log for diag / p2, the gate loop for gate128_*)
    p_diag = run("diag", base + t, t)
    lp2 = log_p2(t)
    run("p2", base + lp2, lp2)
    m128 = max(1, int(round(nh / 128)))
    mask = h2lab.topk_mask(wa, m128)[None, :]
    scalars["gate128.m"] = m128
    for nm, alog in (("gate128_zero", base), ("gate128_p2", base + lp2), ("gate128_exactexp", base + t)):
        run(nm, torch.where(mask, lh, alog), torch.where(mask, lh - base, alog - base))

    # ---- key sets
    pos = torch.arange(nh, device=device)
    nsink = min(SINK, nh)
    sink = (pos < nsink)[None, :]
    hp = topk_excluding_sink(wa, m128, nsink)[None, :]
    m64 = max(1, int(round(nh / 64)))
    h64 = h2lab.topk_mask(wa, m64)[None, :]
    hp64 = topk_excluding_sink(wa, m64, nsink)[None, :]
    rem_p2 = base + lp2
    rem_t = base + t

    def full(E):
        return torch.where(E, lh, rem_p2)

    def proj(E):
        return torch.where(E, rem_t, rem_p2)

    # ---- new arms (T6a, T6b-1, T6b-2 gate arm, N/64 descriptive)
    new = (("gate128_p2_projexact", lambda: proj(mask)),
           ("sink_only_p2", lambda: full(sink)), ("sink_only_p2_projexact", lambda: proj(sink)),
           ("sink_only_exactexp", lambda: torch.where(sink, lh, rem_t)),
           ("gate128_or_sink_p2", lambda: full(mask | sink)), ("gate128_or_sink_p2_projexact", lambda: proj(mask | sink)),
           ("gate128_minus_sink_p2", lambda: full(mask & ~sink)),
           ("gate128_minus_sink_p2_projexact", lambda: proj(mask & ~sink)),
           ("hprime128_p2", lambda: full(hp)), ("hprime128_p2_projexact", lambda: proj(hp)),
           ("hprime128_exactexp", lambda: torch.where(hp, lh, rem_t)),
           ("gate64_p2", lambda: full(h64)), ("hprime64_p2", lambda: full(hp64)))
    for nm, make in new:
        logits = make()
        run(nm, logits, logits - base)
    assert tuple(outs) == ("diag", "p2") + EXISTING[2:] + NEW

    # ---- error against the diagnostic output
    for nm in MAIN_ARMS:
        errors[f"vsdiag.{nm}"] = (torch.linalg.norm(outs[nm] - outs["diag"], dim=1) / denom).double().cpu().numpy()

    # ---- anchor-weighted kernel error (prop:weighted), dense and projected versions, parts on H and on S
    wa_row = wa[None, :]
    sx = inter.max(dim=1, keepdim=True).values
    ex = torch.exp(inter - sx)
    Md = (wa_row * ex).sum(1)
    st = t.max(dim=1, keepdim=True).values
    et = torch.exp(t - st)
    Mp = (wa_row * et).sum(1)
    h_dense = p_ref[:, :nh].sum(1)
    h_diag = p_diag[:, :nh].sum(1)
    vectors["h_dense"] = h_dense.cpu().numpy()
    vectors["h_diag"] = h_diag.cpu().numpy()
    viol_d = viol_p = 0
    for X in MAIN_ARMS:
        lg = logk[X]
        dd = wa_row * (torch.exp(lg - sx) - ex).abs()
        dp = wa_row * (torch.exp(lg - st) - et).abs()
        wd, wp = dd.sum(1) / Md, dp.sum(1) / Mp
        vectors[f"wk.{X}.d"] = wd.cpu().numpy()
        vectors[f"wk.{X}.p"] = wp.cpu().numpy()
        vectors[f"wk.{X}.dH"] = ((dd * mask).sum(1) / Md).cpu().numpy()
        vectors[f"wk.{X}.pH"] = ((dp * mask).sum(1) / Mp).cpu().numpy()
        vectors[f"wk.{X}.dS"] = ((dd * sink).sum(1) / Md).cpu().numpy()
        vectors[f"wk.{X}.pS"] = ((dp * sink).sum(1) / Mp).cpu().numpy()
        bd = (2 * h_dense * wd).cpu().numpy()
        bp = (2 * h_diag * wp).cpu().numpy()
        viol_d += int((errors[X] > bd * (1 + 1e-9) + 1e-12).sum())
        viol_p += int((errors[f"vsdiag.{X}"] > bp * (1 + 1e-9) + 1e-12).sum())
    scalars["wkviol.dense"] = viol_d
    scalars["wkviol.proj"] = viol_p

    # ---- T6c: exact-set controls at m = N/128 (P2 elsewhere), full-logit and projected versions
    tag = ftag(1 / 128)
    logpa = torch.log_softmax(sa, dim=0)
    sets = control_sets(wa, wa, logpa, mask[0], m128, ctx.unit, ctx.window, tag, device)
    defect = wa_row * (torch.exp(lp2 - st) - et).abs()          # p_a(j)|P2(t_ij) - e^t_ij| e^{-st_i}; row scale only
    omask = h2lab.topk_mask(defect, m128)                        # (L, N): per-row oracle set
    for cname in CTRL_NAMES:
        if cname == "oracle":
            E = omask
            scalars["ctrl.oracle.M"] = float((omask * wa_row).sum(1)[1:].mean())
            scalars["ctrl.oracle.size"] = m128
            scalars["ctrl.oracle.overlap"] = float((omask & mask).sum(1)[1:].double().mean())
        else:
            e1 = torch.zeros(nh, dtype=torch.bool, device=device)
            e1[sets[cname]] = True
            E = e1[None, :]
            scalars[f"ctrl.{cname}.M"] = float(wa[e1].sum())
            scalars[f"ctrl.{cname}.size"] = int(e1.sum())
            scalars[f"ctrl.{cname}.overlap"] = int((e1 & mask[0]).sum())
        run(f"ctrl.{cname}_p2", full(E))
        run(f"ctrl.{cname}_p2_projexact", proj(E))

    # ---- set sizes and masses (T6b-1, T6b-2)
    H, Sv, Hp, H64, Hp64 = mask[0], sink[0], hp[0], h64[0], hp64[0]
    scalars.update(m128=m128, m64=m64, sink_positions=nsink,
                   mass_S=float(wa[Sv].sum()), mass_H=float(wa[H].sum()), mass_HminusS=float(wa[H & ~Sv].sum()),
                   mass_HorS=float(wa[H | Sv].sum()), mass_Hp=float(wa[Hp].sum()), mass_H64=float(wa[H64].sum()),
                   mass_Hp64=float(wa[Hp64].sum()), n_HandS=int((H & Sv).sum()), n_HorS=int((H | Sv).sum()),
                   n_HminusS=int((H & ~Sv).sum()), n_HandHp=int((H & Hp).sum()), n_Hp=int(Hp.sum()),
                   n_H64andS=int((H64 & Sv).sum()), HminusS_in_Hp=int(bool(((H & ~Sv) & ~Hp).sum() == 0)))
    p_hist = p_ref[:, :nh] / h_dense[:, None].clamp_min(1e-300)
    vectors["pi_S"] = p_hist[:, :nsink].sum(1).cpu().numpy()
    vectors["pi_H"] = (p_hist * mask).sum(1).cpu().numpy()
    vectors["pi_Hp"] = (p_hist * hp).sum(1).cpu().numpy()
    scalars.update(history=nh, identity_gap=float((lh - base - inter).abs().max()), rows=L,
                   ess=float(1 / (wa**2).sum()))
    return dict(errors=errors, scalars=scalars, vectors=vectors)
