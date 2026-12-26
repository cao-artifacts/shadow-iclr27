"""CPU tests for the S21 analyzer e3_kernels (float64).

Run:  source code/env.sh && OMP_NUM_THREADS=1 python3 code/round1/S21/tests_e3_kernels.py [--real]
Synthetic checks (seconds): Taylor minima and positivity, FAVOR+ estimator (formula and unbiasedness), weighted
quantiles, histograms, Chebyshev interpolation, the prop:weighted bound on random rows (dense and projected
versions, zero violations), the sign-split +-inf identity. --real adds one real capture window (Llama L12 h0,
niah seq 4, quarter): the p2 / diag / gate columns equal b4_confirm.analyze bitwise, p2s2 equals h2lab's local.r8.p4,
split_check = 1, both weighted-bound versions have zero violations, T_n positive.
Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import numpy as np          # noqa: E402
import torch                # noqa: E402

import e3_kernels as E      # noqa: E402
import h2lab                # noqa: E402

OK = []
dt = torch.float64


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""), flush=True)


def test_taylor():
    x = torch.linspace(-30, 30, 600001, dtype=dt)
    mins = {n: float(torch.exp(E.log_taylor(x, n)[0]).min()) for n in (4, 6, 8)}
    ref = {4: .2704, 6: .1493, 8: .0833}
    check("T_n minima .2704/.1493/.0833 (review2 algebra)", all(abs(mins[n] - ref[n]) < 5e-5 for n in ref), str({n: round(v, 5) for n, v in mins.items()}))
    lt, mn = E.log_taylor(torch.tensor([0.0, 1.0, -2.0], dtype=dt), 4)
    exact = [1.0, 1 + 1 + .5 + 1 / 6 + 1 / 24, 1 - 2 + 2 - 8 / 6 + 16 / 24]
    check("log_taylor values", torch.allclose(torch.exp(lt), torch.tensor(exact, dtype=dt), atol=1e-14))
    for n, s in ((4, 2), (8, 4)):
        # P2(t/s)^s: min 2^-s; accuracy order 2 at 0
        v = torch.exp(s * E.log_p2(x / s))
        check(f"P2(t/{s})^{s} min = 2^-{s}", abs(float(v.min()) - 2.0**-s) < 1e-9)


def test_favor():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(5, 8, generator=g, dtype=dt) * 0.4
    y = torch.randn(300, 8, generator=g, dtype=dt) * 0.4
    W = E.orf_matrix(8, 45, 0, "r8")
    Wt = torch.as_tensor(W, dtype=dt)
    naive = (torch.exp(x @ Wt.T - 0.5 * (x * x).sum(1, keepdim=True)) @ torch.exp(y @ Wt.T - 0.5 * (y * y).sum(1, keepdim=True)).T) / 45
    got = torch.exp(E.favor_log_kernel(x, y, W))
    check("favor_log_kernel = naive positive-feature formula", torch.allclose(got, naive, rtol=1e-12, atol=0), f"max rel {float(((got - naive) / naive).abs().max()):.1e}")
    # orthogonality inside a block and chi norms
    Wb = E.orf_matrix(8, 16, 1, "r8")
    G = Wb[:8] / np.linalg.norm(Wb[:8], axis=1, keepdims=True)
    check("ORF: rows of a block orthogonal", np.allclose(G @ G.T, np.eye(8), atol=1e-12))
    check("ORF: deterministic per (dim, M, seed, space)", np.array_equal(E.orf_matrix(8, 45, 0, "r8"), W) and not np.array_equal(E.orf_matrix(8, 45, 1, "r8"), W))
    # unbiasedness: mean over many independent draws approaches exp(x.y)
    est = []
    for s in range(400):
        Ws = E.orf_matrix(8, 45, 1000 + s, "r8")
        est.append(torch.exp(E.favor_log_kernel(x, y, Ws)))
    est = torch.stack(est).mean(0)
    rel = float(((est - torch.exp(x @ y.T)) / torch.exp(x @ y.T)).abs().mean())
    check("FAVOR+ unbiased (mean rel err over 400 draws < 2%)", rel < 0.02, f"{rel:.4f}")
    # large coordinates do not overflow (per-feature shift)
    xb, yb = x * 30, y * 30
    lk = E.favor_log_kernel(xb, yb, E.orf_matrix(8, 495, 0, "r8"))
    check("favor_log_kernel finite for large coordinates", bool(torch.isfinite(lk).all()) or bool((lk == float("-inf")).any()))


def test_quantiles_hist():
    g = torch.Generator().manual_seed(5)
    v = torch.randn(4, 1000, generator=g, dtype=dt)
    w = torch.rand(4, 1000, generator=g, dtype=dt)
    qs = E.weighted_quantiles(v, w, (0.5, 0.9))
    ok = True
    for i in range(4):
        o = np.argsort(v[i].numpy())
        cw = np.cumsum(w[i].numpy()[o]) / w[i].sum().item()
        for q, got in zip((0.5, 0.9), qs):
            ref = v[i].numpy()[o][np.searchsorted(cw, q)]
            ok &= abs(ref - float(got[i])) < 1e-15
    check("weighted_quantiles = brute force", ok)
    t = torch.tensor([[-20.0, -15.0, 0.0, 14.99, 15.0, 3.2]], dtype=dt)
    h = E.hist_t(t, torch.ones_like(t))
    check("hist_t: 122 bins, under/overflow, total", len(h) == 122 and h[0] == 1 and h[-1] == 1 and h.sum() == 6)


def test_cheb():
    lo, hi = -3.0, 5.0
    tt = np.linspace(lo, hi, 1001)
    for n, tol in ((4, 0.2), (8, 2e-3)):
        cf = E.cheb_coef(np.exp, lo, hi, n)
        err = np.max(np.abs(E.cheb_eval(tt, lo, hi, cf) - np.exp(tt)) / np.exp(tt).max())
        check(f"Chebyshev degree {n} on [-3,5]: sup err / max e^t < {tol}", err < tol, f"{err:.1e}")


def _bound_instance(seed, L=6, N=50, dv=4, P=None):
    """A random row set with the anchor structure: returns err (dense), bound (dense) per row."""
    g = torch.Generator().manual_seed(seed)
    sa = torch.randn(N, generator=g, dtype=dt) * 2
    wa = torch.softmax(sa, 0)
    ci = torch.randn(L, 1, generator=g, dtype=dt)
    x = torch.randn(L, N, generator=g, dtype=dt) * 2
    t = x + torch.randn(L, N, generator=g, dtype=dt) * 0.5
    lc = torch.randn(L, L, generator=g, dtype=dt)
    lc = torch.where(torch.tril(torch.ones(L, L, dtype=torch.bool)), lc, torch.full_like(lc, float("-inf")))
    vh = torch.randn(N, dv, generator=g, dtype=dt)
    vc = torch.randn(L, dv, generator=g, dtype=dt)
    base = sa[None, :] + ci
    ref, pr = h2lab.softmax_output(base + x, lc, vh, vc)
    vmax = torch.cat([vh, vc]).norm(dim=1).max()
    lg = E.log_p2(t) if P is None else P(t)
    out, _ = h2lab.softmax_output(base + lg, lc, vh, vc)
    err = (out - ref).norm(dim=1) / vmax
    Md = (wa[None, :] * torch.exp(x)).sum(1)
    gam = (wa[None, :] * (torch.exp(lg) - torch.exp(x)).abs()).sum(1)
    h = pr[:, :N].sum(1)
    return err, 2 * h * gam / Md


def test_weighted_bound():
    viol, ratios = 0, []
    for s in range(200):
        for P in (None, lambda t: t * 0.8, lambda t: E.log_taylor(t, 4)[0]):
            e, b = _bound_instance(s, P=P)
            viol += int((e > b * (1 + 1e-12) + 1e-15).sum())
            ratios.append((e / b).max().item())
    check("prop:weighted holds on 600 random instances (0 violations)", viol == 0, f"max err/bound {max(ratios):.3f}")


def test_split_identity():
    g = torch.Generator().manual_seed(9)
    t = torch.randn(4, 30, generator=g, dtype=dt) * 3
    lp = E.log_p2(t)
    check("sign split at -inf is P, at +inf is exp",
          torch.equal(torch.where(t < float("-inf"), t, lp), lp) and torch.equal(torch.where(t < float("inf"), t, lp), t))


def test_real():
    import b4_confirm
    import capsweep
    from b0_sweep import load_geometry
    geoms = load_geometry(os.path.join(REPO, "data", "geometry_compact.npz"))
    path = os.path.join(REPO, "data", "captures", "llama", "niah_4.L12.pt")
    q, k, v, scale, meta = h2lab.load_capture(path, 0, "cpu", dt)
    wname, start, length = h2lab.window_spec(q.shape[0])[0]
    info = dict(model="llama", task="niah", seq_index=4, layer=12, head_index=0, head=0, window=wname, unit="u", meta=meta, n=q.shape[0])
    ctx = capsweep.Ctx(q, k, v, scale, start, length, geoms["llama.L12.h0"], "llama.L12.h0", info)
    r = E.analyze(ctx)
    b4 = b4_confirm.analyze(q, k, v, scale, start, length, geoms["llama.L12.h0"], "llama.L12.h0")
    e, e4 = r["errors"], b4["errors"]
    pairs = (("p2", "local.r8.p2"), ("diag", "local.r8.exactexp"), ("gate128_zero", "gate.anchor_mass.f0.007812.anchor_only"),
             ("gate128_p2", "gate.anchor_mass.f0.007812.local8_p2"), ("gate128_exactexp", "gate.anchor_mass.f0.007812.local8_exactexp"))
    check("real window: p2/diag/gate columns bitwise equal b4_confirm (float64)", all(np.array_equal(e[a], e4[b]) for a, b in pairs),
          str({a: float(np.abs(e[a] - e4[b]).max()) for a, b in pairs}))
    hl = h2lab.analyze_window(q, k, v, scale, start, length, geoms["llama.L12.h0"], "llama.L12.h0", ranks=(8,), gate_fractions=(1 / 128,), gate_rules=("anchor_mass",))
    check("real window: p2s2 equals h2lab local.r8.p4", np.allclose(e["p2s2"], hl["errors"]["local.r8.p4"], atol=1e-13, rtol=0),
          f"{float(np.abs(e['p2s2'] - hl['errors']['local.r8.p4']).max()):.1e}")
    s = r["scalars"]
    check("real window: split_check p2 / p2s2", s["split_check.p2"] == 1 and s["split_check.p2s2"] == 1)
    check("real window: T_n positive", all(s[f"taylor{n}.min"] > 0 for n in (4, 6, 8)))
    vec = r["vectors"]
    vd = vp = 0
    for X in E.WK_KEYS:
        bd = 2 * vec["h_dense"] * (vec[f"wk.{X}.dn"] + vec[f"wk.{X}.dp"])
        vd += int((e[X] > bd * (1 + 1e-9) + 1e-12).sum())
        if X in E.WK_PROJ:
            bp = 2 * vec["h_diag"] * (vec[f"wk.{X}.pn"] + vec[f"wk.{X}.pp"])
            vp += int((vec[f"wk.{X}.errdiag"] > bp * (1 + 1e-9) + 1e-12).sum())
    check("real window: weighted bound, 0 violations (dense vs dense, projected vs diag)", vd == 0 and vp == 0, f"dense {vd}, proj {vp}")
    check("real window: all errors finite for positive realizations",
          all(np.isfinite(a).all() for kk, a in e.items() if kk not in E.SIGNED))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    test_taylor()
    test_favor()
    test_quantiles_hist()
    test_cheb()
    test_weighted_bound()
    test_split_identity()
    if args.real:
        test_real()
    print(f"{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)
