#!/usr/bin/env python3
"""S50: degree a polynomial needs to hold a pointwise relative-error guarantee for exp(t).

Quantity. For a polynomial p of degree <= n and an interval I, the pointwise relative error is
    rho(p, I) = sup_{t in I} |p(t) e^{-t} - 1|.
It is shift invariant: with c the midpoint of I = [a, b] and q(s) = e^{-c} p(s + c), which is again a
polynomial of degree <= n, rho(p, [a, b]) = rho(q, [-H, H]) with H = (b - a) / 2. Everything below is
therefore a function of the half-width H only.

Thresholds per degree n and tolerance eps (all half-widths). They concern a guarantee that holds uniformly on the
whole interval (a continuous problem), not only at finitely many values of t:
  H_cheb(n)   analytic upper bound from the Chebyshev extremal-growth argument of rem:pointwise (b):
              a degree-n polynomial with rho <= eps on [-H, H] needs
              (1 - eps) e^H <= (1 + eps) C_n(3),  i.e.  H <= log((1+eps)/(1-eps)) + log cosh(n arccosh 3)
              (C_n the Chebyshev polynomial; T_n is kept for the Taylor polynomial).
  H_grid(n)   the discrete minimax error on K Chebyshev extreme points of [-H, H]. This is the LP of the plan
              (min delta s.t. |p(t_i) e^{-t_i} - 1| <= delta), solved by the discrete Remez exchange in 70-digit
              arithmetic, because double precision cannot resolve p(-H) ~ e^{-H} against coefficients ~ e^{H}
              once H exceeds ~6. Bisection on H returns both sides: H_grid (feasible side, E_grid <= eps) and
              H_grid_hi (infeasible side, E_grid > eps, H_grid_hi - H_grid <= 1e-6 max(1, H)). Since
              E_grid <= E_cont, E_cont(H_grid_hi) > eps, so the true continuous threshold H*(n) < H_grid_hi and
              any interval of half-width >= H_grid_hi needs degree > n: degrees computed from H_grid_hi are lower
              bounds on the degree a uniform guarantee needs.
  H_taylor(n) largest H at which the Taylor polynomial T_n(t) = sum_{k<=n} t^k/k! holds rho <= eps on
              [-H, H] (not shift invariant; centred at t = 0 as in the paper).
Verification: the grid-optimal polynomial at H_grid(n) is evaluated on the whole interval through its endpoints and
all its stationary points (roots of q' - H q, q(x) = p(Hx), from the eigenvalues of the Chebyshev colleague matrix in
70-digit arithmetic): E_cont_of_grid_poly; dense_gap = E_cont_of_grid_poly / E_grid - 1. bracket.py uses the same
certification to find H_lo(n) <= H*(n).

Also: an LP cross-check with scipy/HiGHS in double precision where double precision suffices (H <= 4).

Output: results/round1/S50/degree_table.json. CPU only; uses at most --workers processes (default 8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import mpmath as mp

K_NODES = 1001          # Chebyshev extreme points on [-H, H] (grid of the discrete minimax problem)
DENSE = 20001           # dense verification grid
DPS = 70                # decimal digits; enough for H <= 40 (needs ~ 2H/ln10 + 20)
EPS_LIST = (0.5, 0.1, 0.01)
H_CAP = 32.0            # thresholds beyond this half-width are not needed (largest observed window half-width 27.9)


# ----------------------------------------------------------------------------------------------------------
# analytic pieces
# ----------------------------------------------------------------------------------------------------------
def h_cheb(n: int, eps: float) -> float:
    """Largest half-width allowed by (1-eps) e^H <= (1+eps) C_n(3), C_n the Chebyshev polynomial."""
    return math.log((1 + eps) / (1 - eps)) + math.log(math.cosh(n * math.acosh(3.0)))


def n_cheb(H: float, eps: float) -> int:
    """Smallest degree allowed by the analytic bound at half-width H."""
    v = (1 - eps) / (1 + eps) * math.exp(H)
    if v <= 1.0:
        return 0
    return int(math.ceil(math.acosh(v) / math.acosh(3.0) - 1e-12))


def n_cheb_split(H: float, eps: float, grid: int = 4000) -> int:
    """Stronger analytic bound: split [-H, H] at s, bound |p| <= (1+eps) e^s on [-H, s] and use the growth
    of T_n at the image 1 + 2(H - s)/(H + s) of t = H. s = 0 gives n_cheb. Returned for the record only."""
    best = n_cheb(H, eps)
    for i in range(1, grid):
        s = -H + 2 * H * i / grid
        x = 1 + 2 * (H - s) / (H + s)
        v = (1 - eps) / (1 + eps) * math.exp(H - s)
        if v <= 1.0 or x <= 1.0:
            continue
        best = max(best, int(math.ceil(math.acosh(v) / math.acosh(x) - 1e-12)))
    return best


def taylor_rel_err(n: int, a, b):
    """sup_{[a,b]} |T_n(t) e^{-t} - 1| for a <= 0 <= b (attained at an endpoint: d/dt T_n e^{-t} = -t^n/n! e^{-t})."""
    def r(t):
        t = mp.mpf(t)
        s = mp.mpf(0)
        term = mp.mpf(1)
        for k in range(n + 1):
            if k:
                term = term * t / k
            s += term
        return abs(s * mp.exp(-t) - 1)
    return max(r(a), r(b))


def h_taylor(n: int, eps: float) -> float:
    with mp.workdps(50):
        f = lambda H: float(taylor_rel_err(n, -H, H)) - eps   # noqa: E731
        lo, hi = 0.0, 1.0
        while f(hi) <= 0:
            lo, hi = hi, hi * 2
            if hi > 200:
                return float("inf")
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if f(mid) <= 0:
                lo = mid
            else:
                hi = mid
        return lo


# ----------------------------------------------------------------------------------------------------------
# discrete minimax (Remez exchange) in multiprecision
# ----------------------------------------------------------------------------------------------------------
_CACHE = {}


def _nodes_T(nmax: int):
    key = (nmax, K_NODES, DPS)
    if key not in _CACHE:
        with mp.workdps(DPS):
            xs = [mp.cos(mp.pi * (K_NODES - 1 - i) / (K_NODES - 1)) for i in range(K_NODES)]   # ascending
            xs[0], xs[-1] = mp.mpf(-1), mp.mpf(1)
            T = []
            for x in xs:
                row = [mp.mpf(1), x]
                for k in range(2, nmax + 1):
                    row.append(2 * x * row[-1] - row[-2])
                T.append(row[: nmax + 1])
        _CACHE[key] = (xs, T)
    return _CACHE[key]


def _cheb_eval(c, x):
    """Clenshaw evaluation of sum_k c_k T_k(x)."""
    b1 = b2 = mp.mpf(0)
    for ck in reversed(c[1:]):
        b1, b2 = 2 * x * b1 - b2 + ck, b1
    return x * b1 - b2 + c[0]


def minimax_rel(n: int, H: float, max_iter: int = 200, tol: float = 1e-12):
    """Discrete minimax of |p(t) e^{-t} - 1| over the K_NODES Chebyshev extreme points of [-H, H]
    for deg p <= n. Returns (E_grid, coefficients in the Chebyshev basis of [-H, H], iterations)."""
    xs, Tfull = _nodes_T(max(n, 1))
    with mp.workdps(DPS):
        Hm = mp.mpf(H)
        w = [mp.exp(-Hm * x) for x in xs]
        T = [row[: n + 1] for row in Tfull]
        K = len(xs)
        # initial reference: nodes closest to the extrema of T_{n+1}
        ref = sorted({min(range(K), key=lambda i: abs(xs[i] - mp.cos(mp.pi * (n + 1 - j) / (n + 1))))
                      for j in range(n + 2)})
        if len(ref) < n + 2:                       # K too small for n; should not happen for n << K
            raise RuntimeError("reference collapsed")
        E = None
        for it in range(1, max_iter + 1):
            A = mp.matrix(n + 2, n + 2)
            rhs = mp.matrix(n + 2, 1)
            for row, i in enumerate(ref):
                for k in range(n + 1):
                    A[row, k] = w[i] * T[i][k]
                A[row, n + 1] = -1 if row % 2 == 0 else 1          # w p - 1 = (-1)^row E
                rhs[row] = 1
            sol = mp.lu_solve(A, rhs)
            c = [sol[k] for k in range(n + 1)]
            E = abs(sol[n + 1])
            r = [w[i] * mp.fdot(c, T[i]) - 1 for i in range(K)]
            absr = [abs(v) for v in r]
            imax = max(range(K), key=lambda i: absr[i])
            if absr[imax] <= E * (1 + tol) + mp.mpf(10) ** (-DPS + 10):
                return float(E), c, it
            # new alternating reference: largest |r| in each maximal run of equal sign
            runs = []
            for i in range(K):
                if r[i] == 0:
                    continue
                sgn = 1 if r[i] > 0 else -1
                if runs and runs[-1][0] == sgn:
                    if absr[i] > absr[runs[-1][1]]:
                        runs[-1][1] = i
                else:
                    runs.append([sgn, i])
            idx = [ri for _, ri in runs]
            while len(idx) > n + 2:
                if idx[0] == imax:
                    idx.pop()
                elif idx[-1] == imax:
                    idx.pop(0)
                elif absr[idx[0]] < absr[idx[-1]]:
                    idx.pop(0)
                else:
                    idx.pop()
            if len(idx) < n + 2:
                raise RuntimeError(f"exchange lost alternation (n={n}, H={H})")
            ref = idx
        raise RuntimeError(f"Remez did not converge (n={n}, H={H})")


def dense_error(c, H: float, n_pts: int = DENSE) -> float:
    with mp.workdps(DPS):
        Hm = mp.mpf(H)
        m = mp.mpf(0)
        for j in range(n_pts):
            x = -1 + mp.mpf(2) * j / (n_pts - 1)
            v = abs(mp.exp(-Hm * x) * _cheb_eval(c, x) - 1)
            if v > m:
                m = v
        return float(m)


def _chebder(c):
    """Chebyshev coefficients of q' for q = sum c_k T_k (numpy.polynomial.chebyshev.chebder, in mpmath)."""
    c = list(c)
    n = len(c) - 1
    if n == 0:
        return [mp.mpf(0)]
    der = [mp.mpf(0)] * n
    for j in range(n, 2, -1):
        der[j - 1] = (2 * j) * c[j]
        c[j - 2] += (j * c[j]) / (j - 2)
    if n > 1:
        der[1] = 4 * c[2]
    der[0] = c[1]
    return der


def _cheb_real_roots(g):
    """Real roots in [-1, 1] of sum_k g_k T_k from the eigenvalues of the colleague matrix (numpy chebcompanion)."""
    while len(g) > 1 and g[-1] == 0:
        g = g[:-1]
    n = len(g) - 1
    if n < 1:
        return []
    if n == 1:
        return [-g[0] / g[1]] if abs(-g[0] / g[1]) <= 1 else []
    A = mp.matrix(n, n)
    h = mp.sqrt(mp.mpf(1) / 2)
    scl = [mp.mpf(1)] + [h] * (n - 1)
    for i in range(n - 1):
        v = h if i == 0 else mp.mpf(1) / 2
        A[i, i + 1] = v
        A[i + 1, i] = v
    for i in range(n):
        A[i, n - 1] -= (g[i] / g[n]) * (scl[i] / scl[n - 1]) * mp.mpf(1) / 2
    ev = mp.eig(A, left=False, right=False)
    tol = mp.mpf(10) ** (-(DPS // 2))
    return sorted(mp.re(z) for z in ev if abs(mp.im(z)) < tol and abs(mp.re(z)) <= 1 + tol)


def continuous_error(c, H: float) -> float:
    """sup over [-H, H] of |p(t) e^{-t} - 1| for p(t) = sum_k c_k T_k(t/H): endpoints and every stationary point,
    i.e. every real root in (-1, 1) of q'(x) - H q(x) with q(x) = p(Hx) (r'(x) = (q' - Hq) e^{-Hx})."""
    with mp.workdps(DPS):
        Hm = mp.mpf(H)
        d = _chebder(c) + [mp.mpf(0)]
        g = [d[k] - Hm * c[k] for k in range(len(c))]
        pts = [mp.mpf(-1), mp.mpf(1)] + [max(mp.mpf(-1), min(mp.mpf(1), x)) for x in _cheb_real_roots(g)]
        return float(max(abs(mp.exp(-Hm * x) * _cheb_eval(c, x) - 1) for x in pts))


def threshold(n: int, eps: float, h_lo: float, h_hi: float, xtol: float = 1e-6):
    """Largest H with E_grid(n, H) <= eps, by bisection on [h_lo, h_hi] (E_grid increasing in H). Returns the
    feasible side lo (E_grid(lo) <= eps), the infeasible side hi (E_grid(hi) > eps) and the verification of the
    grid-optimal polynomial at lo; (inf, inf, None) when degree n already holds eps beyond 1.25 * H_CAP."""
    f = lambda H: minimax_rel(n, H)[0] - eps   # noqa: E731
    cap = 1.25 * H_CAP
    lo, hi = h_lo, min(h_hi, cap)
    if f(lo) > 0:
        lo = 0.0
    if f(hi) <= 0:
        if hi >= cap:
            return float("inf"), float("inf"), None
        raise RuntimeError(f"analytic bound violated on the grid (n={n}, eps={eps}, H={hi})")
    while hi - lo > xtol * max(1.0, lo):
        mid = 0.5 * (lo + hi)
        if f(mid) <= 0:
            lo = mid
        else:
            hi = mid
    E, c, it = minimax_rel(n, lo)
    E_hi = minimax_rel(n, hi)[0]
    assert E <= eps < E_hi
    return lo, hi, dict(E_grid=E, E_grid_hi=E_hi, E_cont_of_grid_poly=continuous_error(c, lo),
                        E_dense=dense_error(c, lo), iterations=it)


def job(args):
    n, eps = args
    t0 = time.time()
    hc = h_cheb(n, eps)
    ht = h_taylor(n, eps)
    if n == 0:   # constant: best c = 1/cosh H, error tanh H (exact); no search needed
        hg = hg_hi = math.atanh(eps)
        info = dict(E_grid=eps, E_cont_of_grid_poly=eps, E_dense=eps, iterations=0, closed_form="atanh(eps)")
    else:
        hg, hg_hi, info = threshold(n, eps, h_lo=min(ht, hc), h_hi=hc)
    out = dict(n=n, eps=eps, H_cheb=hc, H_grid=hg, H_grid_hi=hg_hi, H_taylor=ht, verify=info, seconds=time.time() - t0)
    if info and info["E_grid"] > 0:
        out["dense_gap"] = info["E_cont_of_grid_poly"] / info["E_grid"] - 1
    return out


def lp_crosscheck():
    """Double-precision LP (the plan's formulation, HiGHS) against the Remez value where double precision and
    the solver tolerance (~1e-7) can resolve it (comparable = E_remez >= 1e-4)."""
    import numpy as np
    from numpy.polynomial import chebyshev as C
    from scipy.optimize import linprog
    rows = []
    for H in (0.5, 1.0, 2.0, 3.0, 4.0):
        for n in range(1, 9):
            t = np.cos(np.linspace(0, np.pi, K_NODES)) * H
            V = C.chebvander(t / H, n) * np.exp(-t)[:, None]
            m = n + 1
            A = np.vstack([np.hstack([V, -np.ones((K_NODES, 1))]), np.hstack([-V, -np.ones((K_NODES, 1))])])
            b = np.concatenate([np.ones(K_NODES), -np.ones(K_NODES)])
            cost = np.zeros(m + 1)
            cost[-1] = 1
            res = linprog(cost, A_ub=A, b_ub=b, bounds=[(None, None)] * m + [(0, None)], method="highs")
            e_lp = float(res.x[-1]) if res.success else float("nan")
            e_rz = minimax_rel(n, H)[0]
            rows.append(dict(H=H, n=n, E_lp=e_lp, E_remez=e_rz, comparable=bool(e_rz >= 1e-4),
                             rel_diff=abs(e_lp - e_rz) / e_rz))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("ICLR_RANK_ROOT", "."), "results/round1/S50/degree_table.json"))
    ap.add_argument("--nmax", type=int, default=44)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eps", type=float, nargs="*", default=list(EPS_LIST))
    a = ap.parse_args()
    t0 = time.time()
    tasks = [(n, e) for e in a.eps for n in range(a.nmax + 1)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(job, sorted(tasks, key=lambda x: -x[0])))
    rows.sort(key=lambda r: (r["eps"], r["n"]))
    src = open(__file__, "rb").read()
    out = dict(
        description="Half-width thresholds for a pointwise relative error <= eps of a degree-n polynomial "
                    "approximation of exp(t); relative error is shift invariant, so an interval of width W "
                    "needs the degree of [-W/2, W/2].",
        K_nodes=K_NODES, dense_points=DENSE, dps=DPS, H_cap=H_CAP,
        definitions=dict(H_cheb="analytic upper bound (1-eps)e^H <= (1+eps)C_n(3), C_n Chebyshev",
                         H_grid="feasible side of the bisection: discrete minimax error <= eps on K Chebyshev extreme points (Remez, 70 digits)",
                         H_grid_hi="infeasible side: E_grid > eps, hence E_cont > eps; the true continuous threshold is < H_grid_hi",
                         H_taylor="largest H at which T_n holds eps on [-H,H]",
                         dense_gap="E_cont_of_grid_poly/E_grid - 1: continuous error (endpoints + all stationary points) of the grid-optimal polynomial at H_grid"),
        rows=rows,
        lp_crosscheck=lp_crosscheck(),
        code_sha256=hashlib.sha256(src).hexdigest(),
        elapsed_s=time.time() - t0,
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {a.out} ({len(rows)} rows, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    sys.exit(main())
