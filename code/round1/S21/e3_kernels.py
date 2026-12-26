"""e3_kernels: other separable realizations on the local r=8 coordinates (plan step S21, review1 E3 + review2 (7)-(9)).

capsweep analyzer (run in float64):

    source code/env.sh
    python3 code/anchor/capsweep.py sweep --analyzer e3=code/round1/S21/e3_kernels.py:analyze \
        --split test --windows quarter,late --dtype float64 --save-npz --out results/round1/S21/e3_kernels

Every candidate uses the same window, the same anchor decomposition and the same local r=8 basis as
b4_confirm (t = (u B)(w B)^T with B the leading 8 eigenvectors of the tilted key covariance). A candidate
gives history key j of query i the unnormalized weight exp(base_ij) * g_ij, base_ij = s_a(j) + c_i, and
keeps the legal causal block exact; there is no truncation. Positive g are applied in the log domain with
h2lab.softmax_output (bitwise the b4 path for P2 and the diagnostic); signed g (raw Chebyshev, WLS) use the
direct mixture of e3_smoke.py and may give Z <= 0 rows, which are recorded.

Error keys (per row L2/Vmax against dense, as ctx.err):
  diag                      exact exponential of the projected interaction (b4 local.r8.exactexp)
  p2                        P2(t) = 1 + t + t^2/2 (b4 local.r8.p2), 45 features
  p2s2, p2s4                P2(t/s)^s, s = 2, 4 (p2s2 is the old h2lab/b0 key "p4"), 495 / 12870 features
  taylor4/6/8               T_n(t) = sum_{k<=n} t^k/k!, 495 / 3003 / 12870 features (positive for even n)
  shift_gauss               e^{s_i} P2(t - s_i), s_i = sum_j p_a(j) t_ij^2 (tilted mean of t under a Gaussian
                            approximation; computable from the 45 P2 states), 45 features
  shift_oracle              the same with s_i = mean of t under the diagnostic's history attention (oracle)
  cheb_{oracle,fixed}{4,6,8}    raw Chebyshev interpolant of e^t of degree n on the window's own [min t, max t]
                            (oracle) or on the fixed model-level interval [-B, B] (B = row-level p99 of the
                            local r=8 max|t| in results/b0, dev split), signed
  sqcheb_{oracle,fixed}{4,6,8}  q(t)^2 with q the degree-n/2 Chebyshev interpolant of e^{t/2}, positive
  wls_oracle{4,6,8}         degree-n polynomial fitted per window by least squares with the diagnostic's history
                            attention as weights and the kernel residual divided by M_i (oracle), signed
  p2_negexact, p2_posexact, p2s2_negexact, p2s2_posexact
                            sign-split oracle counterfactuals: e^t on t<0 (neg) or t>=0 (pos), P elsewhere
  gate128_{zero,p2,exactexp,p2_negexact,p2_posexact}
                            anchor gate m = round(N/128) (exact keys) + remainder: zero order (b4 anchor_only),
                            P2, exact exponential, and the two sign-split P2 remainders
  favor_{r8,full}_M{45,495,3003}_s{0..4}
                            FAVOR+ orthogonal positive random features for exp(c.z) on the r=8 coordinates
                            (r8) or for exp(u.w) on the full whitened coordinates (full; its reference is dense)

Vectors (per row unless noted): tmin, tmax (over history keys); cz2_q{50,90,99} and cz2_wa_q{50,90,99}:
quantiles of ||c_i + z_j||^2 under the dense history-conditional attention and under p_a; h_dense, h_diag
(history mass of the dense row and of the diagnostic row); for every positive realization X in WK_KEYS:
wk.X.dn / wk.X.dp = Gamma_i^{-/+} / M_i of the dense version (split by the sign of t), and for projected
ones wk.X.pn / wk.X.pp (projected version) and wk.X.errdiag = ||o_X - o_diag|| / Vmax; wk.p2.pn_top128 /
pp_top128 (the projected P2 defect restricted to the top N/128 keys by p_a); neg.X (fraction of history keys
with g < 0) and zbad.X (Z <= 0) for the signed candidates. Window-level vectors hist.{count,attn,anchor}:
histograms of t over 120 bins on [-15, 15] plus under/overflow (weights 1, dense attention p_i(j), p_a(j)).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

import h2lab

# Fixed Chebyshev interval: model-level p99 of the per-row local r=8 max|t| over all results/b0 windows
# (development split, float32 GPU), computed by code/round1/S21/fixed_interval.py (pinned here; the test
# recomputes it).
FIXED_B = {"llama": 16.46507522583008, "qwen": 21.859148902893086}
DEGREES = (4, 6, 8)
FAVOR_M = (45, 495, 3003)
FAVOR_SEEDS = (0, 1, 2, 3, 4)
FAVOR_SEED_BASE = 20260925
HIST_EDGES = np.linspace(-15.0, 15.0, 121)          # 120 bins; index 0 = underflow, 121 = overflow
KEY_CHUNK = 256

# realizations with g >= 0 that enter the weighted-kernel analysis (9); dense-only ones have no t-based g
WK_PROJ = ("p2", "p2s2", "p2s4", "taylor4", "taylor6", "taylor8", "shift_gauss",
           "sqcheb_oracle4", "sqcheb_oracle6", "sqcheb_oracle8", "sqcheb_fixed4", "sqcheb_fixed6", "sqcheb_fixed8",
           "favor_r8_M45_s0", "favor_r8_M495_s0", "favor_r8_M3003_s0")
WK_DENSE_ONLY = ("diag", "favor_full_M45_s0", "favor_full_M495_s0", "favor_full_M3003_s0", "gate128_zero", "gate128_p2")
WK_KEYS = WK_PROJ + WK_DENSE_ONLY
SIGNED = tuple(f"cheb_{iv}{n}" for iv in ("oracle", "fixed") for n in DEGREES) + tuple(f"wls_oracle{n}" for n in DEGREES)


# ------------------------------------------------------------------ kernels
def log_taylor(t, n):
    """log T_n(t), T_n(t) = sum_{k<=n} t^k / k!; returns (log T_n, min T_n)."""
    s = torch.ones_like(t)
    term = torch.ones_like(t)
    for k in range(1, n + 1):
        term = term * t / k
        s = s + term
    return torch.log(s), float(s.min())


def log_p2(x):
    return torch.log1p(x + 0.5 * x * x)            # exactly the b4 / h2lab expression


def cheb_coef(fun, lo, hi, n):
    """Chebyshev interpolant (first-kind points) of fun on [lo, hi], in the variable s in [-1, 1]."""
    return C.chebinterpolate(lambda s: fun((s * (hi - lo) + lo + hi) / 2), n)


def cheb_eval(t_np, lo, hi, coef):
    return C.chebval((2 * t_np - (lo + hi)) / (hi - lo), coef)


_W_CACHE = {}


def orf_matrix(dim, m, seed, space):
    """M x dim orthogonal random features (FAVOR+ ORF): blocks of dim orthonormal rows of a Haar matrix (QR with the
    sign of diag(R) fixed), each row scaled by an independent chi(dim) norm, so every row is marginally N(0, I)."""
    key = (dim, m, seed, space)
    if key not in _W_CACHE:
        ss = np.random.SeedSequence([FAVOR_SEED_BASE, seed, m, dim, 0 if space == "r8" else 1])
        rng = np.random.default_rng(ss)
        blocks, have = [], 0
        while have < m:
            qm, rr = np.linalg.qr(rng.standard_normal((dim, dim)))
            qm = qm * np.sign(np.diag(rr))                       # Haar-distributed Q (sign fix; unbiased rows)
            norms = np.sqrt(rng.chisquare(dim, size=dim))
            blocks.append(qm.T * norms[:, None])
            have += dim
        _W_CACHE[key] = np.concatenate(blocks, 0)[:m]
    return _W_CACHE[key]


def favor_log_kernel(x, y, W):
    """log of the FAVOR+ estimate of exp(x_i . y_j): (1/M) sum_m exp(w_m.x - |x|^2/2) exp(w_m.y - |y|^2/2).

    Computed stably in key chunks with per-feature shifts; the estimate is positive (log may be -inf on underflow).
    """
    W = torch.as_tensor(W, dtype=x.dtype, device=x.device)
    m = W.shape[0]
    lx = x @ W.T - 0.5 * (x * x).sum(1, keepdim=True)          # (L, M)
    y2h = 0.5 * (y * y).sum(1)
    out = torch.empty(x.shape[0], y.shape[0], dtype=x.dtype, device=x.device)
    for j0 in range(0, y.shape[0], KEY_CHUNK):
        ly = W @ y[j0:j0 + KEY_CHUNK].T                          # (M, n): w_m . y_j
        ly.sub_(y2h[None, j0:j0 + KEY_CHUNK])                    # - |y_j|^2 / 2
        a = ly.amax(dim=1)                                       # per-feature shift (M,)
        ly.sub_(a[:, None]).exp_()                               # exp(ly - a) in (0, 1]
        lxa = lx + a[None, :]
        r = lxa.amax(dim=1, keepdim=True)
        A = torch.exp(lxa - r)
        out[:, j0:j0 + KEY_CHUNK] = torch.log(A @ ly) + r
    return out - math.log(m)


def mix_signed(base, g, lc, vh, vc):
    """Weights exp(base) * g (g may be negative) on history, exact causal block; returns (out, Z sign-true)."""
    mx = torch.maximum(base.max(1, keepdim=True).values, lc.max(1, keepdim=True).values)
    wh = torch.exp(base - mx) * g
    wc = torch.exp(lc - mx)
    z = wh.sum(1, keepdim=True) + wc.sum(1, keepdim=True)
    out = (wh @ vh + wc @ vc) / z
    return out, z.squeeze(1)


def weighted_quantiles(vals, w, qs):
    """Row-wise weighted quantiles (w >= 0, rows normalized inside): first value whose cumulative weight >= q."""
    sv, idx = torch.sort(vals, dim=1)
    sw = torch.gather(w, 1, idx)
    cw = torch.cumsum(sw, dim=1)
    cw = cw / cw[:, -1:].clamp_min(1e-300)
    out = []
    for q in qs:
        k = torch.searchsorted(cw, torch.full((vals.shape[0], 1), q, dtype=cw.dtype, device=cw.device)).clamp(max=vals.shape[1] - 1)
        out.append(torch.gather(sv, 1, k).squeeze(1))
    return out


def hist_t(t, w):
    edges = torch.as_tensor(HIST_EDGES, dtype=t.dtype, device=t.device)
    idx = torch.bucketize(t.reshape(-1), edges, right=True)      # 0 = t < -15, 121 = t >= 15
    h = torch.zeros(len(HIST_EDGES) + 1, dtype=torch.float64, device=t.device)
    h.scatter_add_(0, idx, w.reshape(-1).to(torch.float64))
    return h.cpu().numpy()


# ------------------------------------------------------------------ analyzer
def analyze(ctx):
    d = ctx.dense()
    qw, kh, vh, lh, lc, ref, p_ref, denom, nh = (d[k] for k in ("qw", "kh", "vh", "lh", "lc", "ref", "p_ref", "denom", "nh"))
    vc = d["vc"]
    scale, dtype, device = ctx.scale, ctx.dtype, ctx.device
    model = ctx.model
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
    outs = {}                                                    # candidate -> output (for errdiag)
    logk = {}                                                    # candidate -> log g (positive realizations)

    def run_log(name, lg):
        out, p = h2lab.softmax_output(base + lg, lc, vh, vc)
        errors[name] = ctx.err(out)
        outs[name] = out
        logk[name] = lg
        return out, p

    def run_signed(name, g):
        out, zz = mix_signed(base, g, lc, vh, vc)
        e = ctx.err(out)
        bad = ~(zz > 0).cpu().numpy()
        nonfinite = ~np.isfinite(e)
        e = np.where(nonfinite, np.nan, e)
        errors[name] = e
        vectors[f"neg.{name}"] = (g < 0).double().mean(dim=1).cpu().numpy()
        vectors[f"zbad.{name}"] = (bad | nonfinite).astype(np.float64)
        scalars[f"{name}.zbad_rows"] = int((bad | nonfinite).sum())
        scalars[f"{name}.negfrac"] = float((g < 0).double().mean())

    # (1) sanity columns, (2) scaled family, (7) true Taylor
    _, p_diag = run_log("diag", t)
    lp2 = log_p2(t)
    run_log("p2", lp2)
    run_log("p2s2", 2 * torch.log1p(0.5 * t + 0.125 * t * t))   # = h2lab p4 = P2(t/2)^2
    x4 = t / 4
    run_log("p2s4", 4 * log_p2(x4))
    for n in DEGREES:
        lt, tmin_n = log_taylor(t, n)
        assert tmin_n > 0, f"T_{n} not positive on window {ctx.unit} {ctx.window}: min {tmin_n}"
        scalars[f"taylor{n}.min"] = tmin_n
        run_log(f"taylor{n}", lt)

    # (3) per-query shifted P2
    s_gauss = (wa[None, :] * t * t).sum(1, keepdim=True)
    run_log("shift_gauss", s_gauss + log_p2(t - s_gauss))
    pd = torch.softmax(torch.log(wa)[None, :] + t, dim=1)
    s_orc = (pd * t).sum(1, keepdim=True)
    run_log("shift_oracle", s_orc + log_p2(t - s_orc))
    scalars["shift_gauss.mean"] = float(s_gauss.mean())
    scalars["shift_oracle.mean"] = float(s_orc.mean())

    # (4) Chebyshev, raw (signed) and squared (positive), oracle and fixed intervals
    t_np = t.cpu().numpy()
    lo, hi = float(t.min()), float(t.max())
    if hi - lo < 1e-12:
        lo, hi = lo - 1.0, hi + 1.0
    B = FIXED_B[model]
    scalars.update(t_lo=lo, t_hi=hi, B_fixed=B, frac_abs_t_gt_B=float((t.abs() > B).double().mean()))
    for iv, (a_, b_) in (("oracle", (lo, hi)), ("fixed", (-B, B))):
        for n in DEGREES:
            g = torch.as_tensor(cheb_eval(t_np, a_, b_, cheb_coef(np.exp, a_, b_, n)), dtype=dtype, device=device)
            run_signed(f"cheb_{iv}{n}", g)
            q = torch.as_tensor(cheb_eval(t_np, a_, b_, cheb_coef(lambda s: np.exp(s / 2), a_, b_, n // 2)), dtype=dtype, device=device)
            run_log(f"sqcheb_{iv}{n}", 2 * torch.log(q.abs()))

    # (5) attention-weighted least squares fit (oracle): weights p_diag(i,j) on history, residual (q - e^t)/M_i
    tn = (2 * t - (lo + hi)) / (hi - lo)
    lwa = torch.log(wa)[None, :]
    logM = torch.logsumexp(lwa + t, dim=1, keepdim=True)          # log M_i (projected)
    # row weight for (q - e^t): sqrt(p_diag) / M_i = exp(0.5 (lwa + t - logM) - logM)
    rw = torch.exp(0.5 * (lwa + t - logM) - logM).reshape(-1, 1)
    target = (torch.exp(t) * rw.reshape(t.shape)).reshape(-1, 1)
    for n in DEGREES:
        Phi = torch.as_tensor(C.chebvander(tn.cpu().numpy().reshape(-1), n), dtype=dtype, device=device)
        coef = torch.linalg.lstsq(Phi * rw, target).solution.squeeze(1)
        g = (Phi @ coef).reshape(t.shape)
        run_signed(f"wls_oracle{n}", g)

    # (8) sign-split oracle counterfactuals (+ bitwise +-inf check)
    lp2s2 = logk["p2s2"]
    for nm, lp in (("p2", lp2), ("p2s2", lp2s2)):
        run_log(f"{nm}_negexact", torch.where(t < 0, t, lp))
        run_log(f"{nm}_posexact", torch.where(t >= 0, t, lp))
        o_m, _ = h2lab.softmax_output(base + torch.where(t < float("-inf"), t, lp), lc, vh, vc)
        o_p, _ = h2lab.softmax_output(base + torch.where(t < float("inf"), t, lp), lc, vh, vc)
        scalars[f"split_check.{nm}"] = int(torch.equal(o_m, outs[nm]) and torch.equal(o_p, outs["diag"]))

    # gated P2 remainder, split the same way (description only)
    m128 = max(1, int(round(nh / 128)))
    mask = h2lab.topk_mask(wa, m128)[None, :]
    scalars["gate128.m"] = m128
    for nm, alog in (("gate128_zero", base), ("gate128_p2", base + lp2), ("gate128_exactexp", base + t),
                     ("gate128_p2_negexact", base + torch.where(t < 0, t, lp2)),
                     ("gate128_p2_posexact", base + torch.where(t >= 0, t, lp2))):
        out, _ = h2lab.softmax_output(torch.where(mask, lh, alog), lc, vh, vc)
        errors[nm] = ctx.err(out)
        outs[nm] = out
        logk[nm] = torch.where(mask, lh - base, alog - base)      # kernel g in units of exp(base)

    # (6) FAVOR+ on r=8 coordinates and on the full whitened coordinates
    for space, (x, y) in (("r8", (c, z)), ("full", (ut, vt))):
        for M in FAVOR_M:
            for s in FAVOR_SEEDS:
                W = orf_matrix(x.shape[1], M, s, space)
                name = f"favor_{space}_M{M}_s{s}"
                lg = favor_log_kernel(x, y, W)
                if s == 0:
                    run_log(name, lg)
                else:
                    out, _ = h2lab.softmax_output(base + lg, lc, vh, vc)
                    errors[name] = ctx.err(out)

    # (9) weighted kernel error, dense and projected versions, split by the sign of t
    neg = (t < 0)
    posm = ~neg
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
    top128 = mask.expand_as(t)
    for X in WK_KEYS:
        lg = logk[X]
        dd = wa_row * (torch.exp(lg - sx) - ex).abs()
        vectors[f"wk.{X}.dn"] = ((dd * neg).sum(1) / Md).cpu().numpy()
        vectors[f"wk.{X}.dp"] = ((dd * posm).sum(1) / Md).cpu().numpy()
        if X in WK_PROJ:
            dp = wa_row * (torch.exp(lg - st) - et).abs()
            vectors[f"wk.{X}.pn"] = ((dp * neg).sum(1) / Mp).cpu().numpy()
            vectors[f"wk.{X}.pp"] = ((dp * posm).sum(1) / Mp).cpu().numpy()
            vectors[f"wk.{X}.errdiag"] = (torch.linalg.norm(outs[X] - outs["diag"], dim=1) / denom).cpu().numpy()
            if X == "p2":
                vectors["wk.p2.pn_top128"] = ((dp * (neg & top128)).sum(1) / Mp).cpu().numpy()
                vectors["wk.p2.pp_top128"] = ((dp * (posm & top128)).sum(1) / Mp).cpu().numpy()

    # per-row t range, ||c_i + z_j||^2 quantiles (for S50), histograms of t
    vectors["tmin"] = t.min(dim=1).values.cpu().numpy()
    vectors["tmax"] = t.max(dim=1).values.cpu().numpy()
    cz2 = (c * c).sum(1, keepdim=True) + (z * z).sum(1)[None, :] + 2 * t
    p_hist = p_ref[:, :nh] / h_dense[:, None].clamp_min(1e-300)
    for tag, w in (("cz2", p_hist), ("cz2_wa", wa_row.expand_as(t))):
        for q, v in zip((50, 90, 99), weighted_quantiles(cz2, w, (0.5, 0.9, 0.99))):
            vectors[f"{tag}_q{q}"] = v.cpu().numpy()
    vectors["hist.count"] = hist_t(t, torch.ones_like(t))
    vectors["hist.attn"] = hist_t(t, p_hist)
    vectors["hist.anchor"] = hist_t(t, wa_row.expand_as(t))
    scalars.update(history=nh, identity_gap=float((lh - base - inter).abs().max()), rows=L,
                   ess=float(1 / (wa**2).sum()))
    return dict(errors=errors, scalars=scalars, vectors=vectors)
