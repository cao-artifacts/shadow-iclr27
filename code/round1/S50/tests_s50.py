#!/usr/bin/env python3
"""Float64/multiprecision checks of the four parts of rem:pointwise (App B, plan step S50).

(a) the kernel p(x^T y) on open sets has function rank sum_{k: c_k != 0} C(r+k-1, k)  (numerical rank of a
    sampled kernel matrix; 45 for P2 and 495 for P2(t/2)^2 and T4 at r = 8);
(b) the Chebyshev bound never exceeds the minimax degree, the grid-optimal polynomial meets eps at the threshold on
    a dense grid, relative error is shift invariant, and the Taylor error over [a, b] with a <= 0 <= b is attained at
    an endpoint;
(c) positive random features: relative variance (e^{|x+y|^2} - 1)/D (Monte Carlo) and |x+y|^2 >= 4 x^T y;
(d) relative error <= eps at every history key => ||P_hat - P||_1 <= 2 eps h and output error <= 2 eps h Vmax
    (prop:weighted with Gamma <= eps M).
Run: python3 code/round1/S50/tests_s50.py   (about a minute; exit 0 = all pass)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pointwise_degree as PD  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAIL.append(name)


def num_rank(Kmat, rtol=1e-10):
    """Numerical rank and the gap s[k-1]/s[k] at that rank (a clear rank has a gap of many orders)."""
    s = np.linalg.svd(Kmat, compute_uv=False)
    k = int((s > rtol * s[0]).sum())
    return k, (s[k - 1] / s[k] if k < len(s) else float("inf"))


def test_a():
    rng = np.random.default_rng(0)
    cases = [
        (3, [1, 1, 0.5], None),                       # P2, r = 3: 1 + 3 + 6
        (3, [0, 0, 1], None),                         # t^2 only: 6
        (3, [1, 0, 1], None),                         # 1 + t^2: 1 + 6
        (3, [0, 1, 0, 1], None),                      # t + t^3: 3 + 10
        (8, [1, 1, 0.5], 45),                         # P2 at r = 8
        (8, [1, 1, 0.5, 1 / 8, 1 / 64], 495),         # P2(t/2)^2 = 1 + t + t^2/2 + t^3/8 + t^4/64
        (8, [1, 1, 1 / 2, 1 / 6, 1 / 24], 495),       # T4
    ]
    for r, c, expect in cases:
        pred = sum(math.comb(r + k - 1, k) for k, ck in enumerate(c) if ck != 0)
        m = max(3 * pred, 60)
        # open sets: small balls around random centres (the lemma needs only open sets)
        X = 0.5 * rng.normal(size=r) + rng.normal(size=(m, r))
        Y = 0.5 * rng.normal(size=r) + rng.normal(size=(m, r))
        T = X @ Y.T
        Kmat = sum(ck * T ** k for k, ck in enumerate(c))
        rk, gap = num_rank(Kmat)
        check(f"(a) rank r={r} coeffs={[round(x, 4) for x in c]}", rk == pred and gap > 1e6 and (expect is None or pred == expect),
              f"rank {rk} (gap {gap:.1e}), formula {pred}")


def test_b():
    for eps in (0.5, 0.1, 0.01):
        for H in (0.5, 2.0, 4.1, 7.0, 12.0):
            ncheb = PD.n_cheb(H, eps)
            # smallest n whose grid minimax error is <= eps
            n = 0
            while PD.minimax_rel(n, H)[0] > eps if n > 0 else math.tanh(H) > eps:
                n += 1
            check(f"(b) Chebyshev bound <= minimax degree (eps={eps}, H={H})", ncheb <= n, f"bound {ncheb}, minimax {n}")
    # the grid-optimal polynomial meets eps on a dense grid (continuous check)
    for n, H in ((6, 4.0), (10, 7.0), (16, 12.0)):
        E, c, _ = PD.minimax_rel(n, H)
        Ed = PD.dense_error(c, H, n_pts=4001)
        # the 1001-point grid can only understate the continuous error; the gap is small (reported in degree_table.json)
        check(f"(b) dense check n={n} H={H}", E <= Ed <= E * (1 + 2e-3), f"E_grid {E:.6g}, E_dense {Ed:.6g}")
    # shift invariance: q(s) = e^{-c} p(s + c) has the same relative error on [a - c, b - c]
    rng = np.random.default_rng(1)
    p = np.polynomial.Polynomial(rng.normal(size=6))
    a, b, cshift = -3.0, 5.0, 1.0
    t = np.linspace(a, b, 2001)
    e1 = np.max(np.abs(p(t) * np.exp(-t) - 1))
    s = t - cshift
    e2 = np.max(np.abs(np.exp(-cshift) * p(s + cshift) * np.exp(-s) - 1))
    check("(b) shift invariance", abs(e1 - e2) <= 1e-9 * e1, f"{e1:.6g} vs {e2:.6g}")
    # Taylor: sup over [a, b] (a <= 0 <= b) at an endpoint
    ok = True
    for n in range(1, 11):
        for a, b in ((-3.0, 4.0), (-8.0, 2.5), (-0.5, 9.0)):
            tt = np.linspace(a, b, 20001)
            T = sum(tt ** k / math.factorial(k) for k in range(n + 1))
            sup = np.max(np.abs(T * np.exp(-tt) - 1))
            ends = float(PD.taylor_rel_err(n, a, b))
            ok &= abs(sup - ends) <= 1e-9 * max(1.0, ends)
    check("(b) Taylor relative error attained at an endpoint (n = 1..10)", ok)


def test_c():
    rng = np.random.default_rng(2)
    r = 8
    x = 0.25 * rng.normal(size=r)
    y = 0.25 * rng.normal(size=r)
    S = 400_000
    W = rng.normal(size=(S, r))
    phi = np.exp(W @ x - x @ x / 2) * np.exp(W @ y - y @ y / 2)
    rel = phi / np.exp(x @ y)
    var_mc = rel.var()
    var_th = math.exp(np.sum((x + y) ** 2)) - 1
    check("(c) unbiased", abs(rel.mean() - 1) < 5 * math.sqrt(var_th / S), f"mean {rel.mean():.5f}")
    check("(c) relative variance e^{|x+y|^2} - 1", abs(var_mc / var_th - 1) < 0.05, f"MC {var_mc:.4f}, formula {var_th:.4f}")
    ok = True
    for _ in range(10000):
        u, w = rng.normal(size=r) * rng.uniform(0.1, 3), rng.normal(size=r) * rng.uniform(0.1, 3)
        ok &= np.sum((u + w) ** 2) >= 4 * (u @ w) - 1e-12
    check("(c) |x+y|^2 >= 4 x^T y", ok)


def test_d():
    rng = np.random.default_rng(3)
    worst = 0.0
    for trial in range(2000):
        N, B = rng.integers(5, 200), rng.integers(1, 32)
        eps = rng.uniform(0.001, 0.5)
        sa = rng.normal(size=N) * 2          # anchor logits s_a(j) (+ c_i, common)
        t = rng.normal(size=N) * rng.uniform(0.1, 4)
        sb = rng.normal(size=B) * 2 + rng.normal() * 3   # legal block logits, exact in both rows
        g = np.exp(t) * (1 + eps * rng.uniform(-1, 1, size=N))
        V = rng.normal(size=(N + B, 4))
        Vmax = np.max(np.linalg.norm(V, axis=1))
        w_true = np.concatenate([np.exp(sa + t), np.exp(sb)])
        w_hat = np.concatenate([np.exp(sa) * g, np.exp(sb)])
        P, Ph = w_true / w_true.sum(), w_hat / w_hat.sum()
        h = P[:N].sum()
        l1 = np.abs(Ph - P).sum()
        out = np.linalg.norm((Ph - P) @ V)
        worst = max(worst, l1 / (2 * eps * h), out / (2 * eps * h * Vmax))
    check("(d) ||P_hat - P||_1 <= 2 eps h and output error <= 2 eps h Vmax", worst <= 1 + 1e-12, f"max ratio {worst:.4f}")


def test_thresholds_file():
    path = os.path.join(os.environ.get("ICLR_RANK_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "..")),
                        "results", "round1", "S50", "degree_table.json")
    if not os.path.exists(path):
        print("SKIP  degree_table.json not present")
        return
    import json
    d = json.load(open(path))
    for eps in sorted({r["eps"] for r in d["rows"]}):
        rows = sorted((r for r in d["rows"] if r["eps"] == eps), key=lambda r: r["n"])
        Hg = [r["H_grid"] for r in rows if math.isfinite(r["H_grid"])]
        check(f"thresholds increase with n (eps={eps})", all(b > a for a, b in zip(Hg, Hg[1:])))
        check(f"H_taylor <= H_grid < H_grid_hi <= H_cheb (eps={eps})",
              all(r["H_taylor"] <= r["H_grid"] * (1 + 1e-6) and r["H_grid"] <= r["H_grid_hi"] <= r["H_cheb"] * (1 + 1e-9)
                  for r in rows if math.isfinite(r["H_grid"])))
        gaps = [abs(r["dense_gap"]) for r in rows if r.get("dense_gap") is not None and r["n"] <= 16]
        gall = [abs(r["dense_gap"]) for r in rows if r.get("dense_gap") is not None]
        check(f"dense verification gap (eps={eps})", max(gaps) < 2e-3 and max(gall) < 2e-2,
              f"continuous error of the grid polynomial exceeds the grid error by at most {max(gaps):.2e} for n <= 16, "
              f"{max(gall):.2e} overall (degree_bracket.json brackets the threshold)")
    lp = [x for x in d["lp_crosscheck"] if x["comparable"]]
    check("LP (HiGHS, double) agrees with Remez where comparable", all(x["rel_diff"] < 1e-4 for x in lp),
          f"{len(lp)} cases, max rel diff {max(x['rel_diff'] for x in lp):.1e}")


def test_continuous():
    """Continuous error through endpoints + stationary points: closed form for degree 1, never below the grid."""
    for H in (0.2002252, 1.0, 1.574027, 3.0):
        R = math.sinh(H) / H * math.exp(H / math.tanh(H) - 1)      # degree-1 continuous minimax (alternation)
        E1 = (R - 1) / (R + 1)
        Eg, c, _ = PD.minimax_rel(1, H)
        Ec = PD.continuous_error(c, H)
        check(f"(b) degree-1 closed form between grid and certified continuous error, H={H}",
              Eg <= E1 * (1 + 1e-12) and E1 <= Ec * (1 + 1e-12), f"grid {Eg:.10f} <= closed {E1:.10f} <= cont {Ec:.10f}")
    for n, H in ((4, 3.0), (9, 7.13), (16, 12.0)):
        Eg, c, _ = PD.minimax_rel(n, H)
        Ec, Ed = PD.continuous_error(c, H), PD.dense_error(c, H, n_pts=4001)
        check(f"(b) stationary-point maximum >= dense grid >= discrete (n={n}, H={H})", Eg <= Ed * (1 + 1e-12) <= Ec * (1 + 2e-12),
              f"{Eg:.8f} <= {Ed:.8f} <= {Ec:.8f}")


def test_finite_vs_uniform():
    """Scope of (b): a guarantee only at finitely many values of t does not need the degree of the interval."""
    H = 8.0
    p = lambda t: math.cosh(H) + math.sinh(H) / H * t            # noqa: E731  exact at t = -H and t = H
    err_keys = max(abs(p(t) * math.exp(-t) - 1) for t in (-H, H))
    Eg = PD.minimax_rel(1, H)[0]
    check("scope: degree 1 is exact at two keys t = -H, H but fails a uniform guarantee on [-H, H]",
          err_keys < 1e-8 and Eg > 0.5, f"error at the keys {err_keys:.1e} (float64 rounding), uniform minimax {Eg:.3f}")


def test_direction():
    """n_needed from the infeasible side is a lower bound: just above H_hi(n) degree n fails on the grid."""
    path = os.path.join(os.environ.get("ICLR_RANK_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "..")),
                        "results", "round1", "S50", "degree_table.json")
    if not os.path.exists(path):
        print("SKIP  degree_table.json not present")
        return
    import json
    d = json.load(open(path))
    for n in (3, 6, 9):
        r = next(x for x in d["rows"] if x["n"] == n and x["eps"] == 0.1)
        ok = PD.minimax_rel(n, r["H_grid_hi"])[0] > 0.1 >= PD.minimax_rel(n, r["H_grid"])[0]
        check(f"threshold sides bracket the grid threshold (n={n}, eps=.1)", ok and r["H_grid"] < r["H_grid_hi"])


if __name__ == "__main__":
    test_a()
    test_b()
    test_c()
    test_d()
    test_continuous()
    test_finite_vs_uniform()
    test_direction()
    test_thresholds_file()
    print(f"{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
    sys.exit(1 if FAIL else 0)
