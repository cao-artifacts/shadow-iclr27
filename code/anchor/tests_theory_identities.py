#!/usr/bin/env python3
"""tests_theory_identities.py - executable checks of the appendix identities, bounds and
implementation conventions (round-1 plan step S68; CPU, float64 unless stated).

Groups (tex labels in brackets; the coverage map is built from tex/appendix.tex at run time):
  1  hand counterexamples: review-2 D.5 three-key example and the review-1 two-key example
     [eq:amp-app, eq:amp-full]; D.2 scalar cancellation, realised as keys/values and run through
     h2lab.softmax_output [prop:decomp]; D.7 four-key example run through h2lab.analyze_window
     (App B "The diagnostic is not a lower bound"); App A.2 three-key covariance example.
  2  random finite instances (history N in {1, 2, 40}, d in {5, 8}; duplicate keys so that C is
     singular, all keys equal, keys in a 2-d subspace, all values equal, all values zero): every
     identity and inequality of App A (eq:anchor-id ... prop:bounded, the recentred remainder and
     the first-order value term), prop:weighted of App B, eq:amp-gauss with the lambda expansion
     of App E, eq:energy-share of App A.2, prop:restricted and the spectral-tail inequality rem:rankm (S52).
  3  geometry and implementation: structure_h2.whitening (floor, invertibility, second moment),
     h2lab joint = beta*J, h2lab / b2_mechanism / b4_confirm quantities against the tex formulas,
     V_max = 0 through h2lab.
  4  gate_layer boundaries (CPU fp32 against a float64 reference written here): N in
     {0, 1, 31, 33, 63, 65} incl. the cost ledger, equal values, zero values, tied duplicate keys,
     grouped-query attention, the budget rule of App H, a tail mass below float32 resolution.
  5  Spearman with ties (rankstats vs the archived aggregate scripts).
The implementation-facing checks call the code that produced the paper's numbers (h2lab,
b2_mechanism.analyze, b4_confirm.analyze, anchor_gate.gate_layer, structure_h2.whitening); nothing
is modified. Every test records its maximum deviation and tolerance; a failing test that documents
a known implementation defect is flagged known_defect (it does not fail the run; see known_defects).

Usage (from any cwd):
  source code/env.sh
  python3 code/anchor/tests_theory_identities.py --out /tmp/s68/unit_tests.json [--gate-module anchor_gate]
Exit status 0 iff every test passes or is a registered known defect. Writes only --out.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import platform
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.dirname(os.path.realpath(__file__))
for _p in (HERE,
           os.path.normpath(os.path.join(HERE, "..", "..", "code")),         # compat layout: <tree>/code
           os.path.normpath(os.path.join(REAL, "..", "main_campaign", "code"))):  # repository layout
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

import h2lab                                    # noqa: E402
import b2_mechanism                             # noqa: E402
import b4_confirm                               # noqa: E402
import structure_h2                             # noqa: E402

DT = torch.float64
SEED = 20260925


# ----------------------------------------------------------------------------- recorder
class Recorder:
    """Accumulates checks by test name. Identities: dev = |a-b|/max(1,|b|). Inequalities: excess =
    lhs - rhs - tol*max(1,|rhs|) must be <= 0 (violation otherwise)."""

    def __init__(self):
        self.tests = {}
        self.order = []
        self.known_defects = []

    def _get(self, name, labels, kind, tol, note):
        if name not in self.tests:
            self.tests[name] = dict(name=name, labels=list(labels), kind=kind, tol=tol, n_checked=0,
                                    max_dev=-math.inf if kind == "inequality" else 0.0, n_violations=0,
                                    note=note, known_defect=False, info={})
            self.order.append(name)
        return self.tests[name]

    def ident(self, name, labels, a, b, tol, note=""):
        t = self._get(name, labels, "identity", tol, note)
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        dev = np.abs(a - b) / np.maximum(1.0, np.abs(b))
        dev = np.where(np.isnan(dev), np.inf, dev)
        t["n_checked"] += int(dev.size)
        if dev.size:
            t["max_dev"] = max(t["max_dev"], float(dev.max()))
            t["n_violations"] += int((dev > tol).sum())

    def ineq(self, name, labels, lhs, rhs, tol=1e-12, note=""):
        """lhs <= rhs (elementwise)."""
        t = self._get(name, labels, "inequality", tol, note)
        lhs = np.asarray(lhs, dtype=float)
        rhs = np.asarray(rhs, dtype=float)
        exc = lhs - rhs - tol * np.maximum(1.0, np.abs(rhs))
        exc = np.where(np.isnan(exc), np.inf, exc)
        t["n_checked"] += int(exc.size)
        if exc.size:
            t["max_dev"] = max(t["max_dev"], float((lhs - rhs).max()))   # >0 means lhs above rhs
            t["n_violations"] += int((exc > 0).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(rhs > 1e-8, lhs / rhs, np.nan)          # tightness, only where rhs is not ~0
            if np.isfinite(r).any():
                t["info"]["max_ratio_lhs_over_rhs"] = max(t["info"].get("max_ratio_lhs_over_rhs", 0.0),
                                                          float(np.nanmax(r)))

    def flag(self, name, labels, ok, note="", kind="check", **info):
        t = self._get(name, labels, kind, None, note)
        t["n_checked"] += 1
        if not ok:
            t["n_violations"] += 1
        t["info"].update(info)

    def info(self, name, **kw):
        self.tests[name]["info"].update(kw)

    def known(self, name, defect):
        self.tests[name]["known_defect"] = True
        self.known_defects.append(defect)

    def results(self):
        out = []
        for n in self.order:
            t = dict(self.tests[n])
            if t["max_dev"] == -math.inf:
                t["max_dev"] = None
            t["pass"] = bool(t["n_violations"] == 0 and t["n_checked"] > 0)
            out.append(t)
        return out


REC = Recorder()


# ----------------------------------------------------------------------------- helpers
def tt(a):
    return torch.as_tensor(np.asarray(a, dtype=float), dtype=DT)


def lse(x, axis=None):
    x = np.asarray(x, dtype=float)
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    s = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return np.squeeze(s, axis=axis) if axis is not None else float(s.squeeze())


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    return np.log(p) - np.log1p(-p)


def softmax_output(lh, lc, vh, vc):
    """h2lab.softmax_output on float64 numpy inputs; returns numpy (out, p)."""
    o, p = h2lab.softmax_output(tt(lh), tt(lc), tt(vh), tt(vc))
    return o.numpy(), p.numpy()


def eig_desc(S):
    ev, U = np.linalg.eigh((S + S.T) / 2)
    idx = np.argsort(ev)[::-1]
    return ev[idx], U[:, idx]


def geom_identity(d):
    e = np.eye(d)
    return dict(root=e, invroot=e, global_basis=e)


# ----------------------------------------------------------------------------- group 1
def group1_counterexamples():
    L1 = ["eq:amp-app", "eq:amp-full"]
    # (a) review-2 D.5 three-key example (d = 1, q_a = q_i = 0): history keys (-1, 1) with values
    # (0, 1), one legal block key 0 with value 0, H = {first key}.
    K = np.array([[-1.0], [1.0]]); V = np.array([[0.0], [1.0]])
    KB = np.array([[0.0]]); VB = np.array([[0.0]])
    q = np.array([[0.0]])
    lh = q @ K.T; lc = q @ KB.T
    o, P = softmax_output(lh, lc, V, VB)
    pa = np.exp(K[:, 0] * 0.0); pa /= pa.sum()
    O = np.array([False, True])
    T = pa[O].sum()
    h = P[0, :2].sum()
    pi = P[0, :2][O].sum()
    pi_hist = pi / h
    M = 1.0                                               # u_i = 0 -> M_i = 1, delta_i = A_i = 0
    A = 0.0
    nu = (P[0, :2][~O] @ V[~O] + P[0, 2:] @ VB)[0] / (1 - pi)
    mu = (P[0, :2][O] @ V[O])[0] / pi
    o_with_hist = (1 - pi_hist) * nu + pi_hist * mu        # Prop. 1 with the history-conditional share
    # the gate itself (zero-order remainder, c_i = 0, S0 = e^0)
    og, pg = softmax_output(np.array([[lh[0, 0], 0.0]]), lc, np.array([[0.0], [(pa[O] @ V[O])[0] / T]]), VB)
    REC.ident("D5_three_key_example", L1 + ["prop:decomp"],
              [T, pi_hist, h, pi, o[0, 0], o_with_hist, og[0, 0], T * math.exp(A), h * T * math.exp(A) / M],
              [0.5, 0.5, 2 / 3, 1 / 3, 1 / 3, 0.5, 1 / 3, 0.5, 1 / 3], 1e-12,
              note="review2 D.5: T=1/2, pi_hist=1/2, h=2/3, pi=1/3, o=1/3; inserting pi_hist in Prop.1 gives 1/2")
    REC.info("D5_three_key_example", T=T, pi_hist=pi_hist, h=h, pi=pi, o=o[0, 0],
             prop1_with_pi_hist=o_with_hist, gate_output=og[0, 0])
    # (a') review-1 two-key example: one history key (all remainder), one legal block key, logits 0.
    o2, P2 = softmax_output(np.array([[0.0]]), np.array([[0.0]]), np.array([[1.0]]), np.array([[0.0]]))
    pi2 = P2[0, 0]; h2 = P2[0, 0]
    REC.ident("R1_two_key_example", L1, [pi2 / h2, pi2, h2 * 1.0 * math.exp(0.0), o2[0, 0]],
              [1.0, 0.5, 0.5, 0.5], 1e-12,
              note="review1: T=1, delta=A=0, h=1/2: history-conditional share 1, full mass 1/2")

    # (b) review-2 D.2 scalar cancellation, realised with keys (d = 1, beta = 1, q_a = 0, q_i = 1):
    # history keys log(8/81) [the exact key, value 0], log 3 [value 0], 0 [value 2]; two legal block
    # keys log(158/81) with value 0. Then nu = 0, mu = 1/2, mu_hat = 1, pi = 1/2, pi_hat = 1/4.
    K = np.array([[math.log(8 / 81)], [math.log(3.0)], [0.0]]); V = np.array([[0.0], [0.0], [2.0]])
    KB = np.full((2, 1), math.log(158 / 81)); VB = np.zeros((2, 1))
    Q = np.array([[0.0], [1.0]])
    lh = Q @ K.T
    lc = np.where(np.tril(np.ones((2, 2), bool)), Q @ KB.T, -np.inf)
    o, P = softmax_output(lh, lc, V, VB)
    Hm = np.array([True, False, False]); O = ~Hm
    sa = (K @ Q[0])                                        # anchor logits (all 0)
    pa = np.exp(sa - lse(sa))
    kbar = pa @ K
    c = float((Q[1] - Q[0]) @ kbar)
    logS0 = lse(sa[O]); mu_hat = (pa[O] @ V[O]) / pa[O].sum()
    og, pg = softmax_output(np.concatenate([lh[:, Hm], (logS0 + (Q - Q[0]) @ kbar)[:, None]], 1), lc,
                            np.concatenate([V[Hm], mu_hat[None]], 0), VB)
    i = 1
    pi = P[i, :3][O].sum(); pih = pg[i, 1]
    mu = (P[i, :3][O] @ V[O])[0] / pi
    nu = (P[i, :3][Hm] @ V[Hm] + P[i, 3:] @ VB)[0] / (1 - pi)
    a_term = pi * (mu_hat[0] - mu); b_term = (pih - pi) * (mu_hat[0] - nu)
    oracle_mass = (1 - pi) * nu + pi * mu_hat[0]
    REC.ident("D2_scalar_cancellation", ["prop:decomp"],
              [nu, mu, mu_hat[0], pi, pih, o[i, 0], og[i, 0], a_term, b_term, abs(oracle_mass - o[i, 0]), c],
              [0.0, 0.5, 1.0, 0.5, 0.25, 0.25, 0.25, 0.25, -0.25, 0.25, math.log(2 / 3)], 1e-12,
              note="review2 D.2 realised with keys through h2lab.softmax_output: o_hat = o = 1/4, terms +1/4 and -1/4, "
                   "supplying the true mass leaves error 1/4")

    # (c) review-2 D.7 four-key example through h2lab.analyze_window (d = 8 zero-padded, scale 1,
    # root = invroot = global_basis = I, float64). Window of 2 rows at position 4: anchor q = 0, row 2
    # beta*q = (1/2, 1); block keys 0 with value 2/3; values s + a*tau, a = 2/(3 tanh 1) - 1.
    d = 8
    a = 2 / (3 * math.tanh(1.0)) - 1
    K = np.zeros((6, d)); Q = np.zeros((6, d)); V = np.zeros((6, 1))
    j = 0
    for s in (-1, 1):
        for tau in (-1, 1):
            K[j, 0] = 2 * s; K[j, 1] = tau; V[j, 0] = s + a * tau; j += 1
    V[4, 0] = V[5, 0] = 2 / 3
    Q[5, 0], Q[5, 1] = 0.5, 1.0
    r = h2lab.analyze_window(tt(Q), tt(K), tt(V), 1.0, 4, 2, geom_identity(d), "S68-D7")
    e_p2 = r["errors"]["local.r1.p2"][1]; e_diag = r["errors"]["local.r1.exactexp"][1]
    vmax = np.abs(V[:6, 0]).max()
    diag_out = (4 * math.sinh(1) + 4 / 3) / (4 * math.cosh(1) + 2)
    REC.ident("D7_four_key_h2lab_p2_row_error", ["app:r_sweep D.7"], [e_p2], [0.0], 1e-12,
              note="h2lab local.r1.p2 error on row 2 of the D.7 example (C = diag(4,1) is singular in d = 8)")
    REC.ident("D7_four_key_h2lab_diag_row_error", ["app:r_sweep D.7"], [e_diag], [0.0637500], 1e-7,
              note="h2lab local.r1.exactexp error = |.7383627 - 2/3| / Vmax")
    REC.info("D7_four_key_h2lab_diag_row_error", h2lab_error=float(e_diag), vmax=float(vmax),
             spectrum_top3=[float(x) for x in r["vectors"]["local_spectrum_top32"][:3]])
    # formula level: without block keys the diagnostic returns tanh 1 (error .0949275), P2 2/3 exactly
    s_col = np.array([-1, -1, 1, 1.0]); tau_col = np.array([-1, 1, -1, 1.0])
    vv = (s_col + a * tau_col)[:, None]
    empty = np.zeros((1, 0))
    o_exact, _ = softmax_output((s_col + tau_col)[None], empty, vv, np.zeros((0, 1)))
    o_diag, _ = softmax_output(s_col[None], empty, vv, np.zeros((0, 1)))
    o_p2, _ = softmax_output(np.log(1 + s_col + s_col**2 / 2)[None], empty, vv, np.zeros((0, 1)))
    REC.ident("D7_four_key_formula", ["app:r_sweep D.7"],
              [o_exact[0, 0], o_p2[0, 0], o_diag[0, 0] - 2 / 3, diag_out],
              [2 / 3, 2 / 3, 0.0949275, 0.7383627], 1e-7,
              note="no block keys: exact 2/3, P2 2/3, diagnostic tanh 1 (error .0949275); with block keys .7383627")
    REC.info("D7_four_key_formula", diag_minus_exact=float(o_diag[0, 0] - 2 / 3), diag_with_block=diag_out)

    # (d) App A.2 three-key covariance example: keys (x,0), (0,y), (0,-y), masses 1-eps, eps/2, eps/2
    # realised by an anchor along the first axis; tilted covariance diag(eps(1-eps)x^2, eps y^2).
    eps, x, y = 0.01, 1.0, 20.0
    alpha = math.log(2 * (1 - eps) / eps) / x
    K = np.zeros((4, d)); K[0, 0] = x; K[1, 1] = y; K[2, 1] = -y
    Q = np.zeros((4, d)); Q[3, 0] = alpha
    r = h2lab.analyze_window(tt(Q), tt(K), tt(np.ones((4, 1))), 1.0, 3, 1, geom_identity(d), "S68-A2")
    spec = r["vectors"]["local_spectrum_top32"][:2]
    REC.ident("A2_three_key_covariance_h2lab", ["app:bases"], spec, [4.0, 0.0099], 1e-10,
              note="h2lab joint spectrum (scale 1, R = I) of the three-key example: leading direction is the "
                   "second axis although the first key holds 99% of the mass")
    # S52: in the same example with H = {first key} and r = 1, E_H = 0 while 1 - T = 0.99, and the last bound
    # of prop:restricted is also 0 (the chain 1 >= capture >= ... >= lb evaluated in closed form).
    pa3 = np.array([1 - eps, eps / 2, eps / 2])
    K3 = K[:3, :2]
    W3 = K3 - pa3 @ K3
    J3 = (W3 * pa3[:, None]).T @ W3
    JH3 = pa3[0] * np.outer(W3[0], W3[0])
    JO3 = J3 - JH3
    ev3, U3 = eig_desc(J3)
    evH3, UH3 = eig_desc(JH3)
    evO3 = eig_desc(JO3)[0]
    cap3 = float(UH3[:, 0] @ J3 @ UH3[:, 0]) / ev3[0]
    E3 = float(U3[:, 0] @ JH3 @ U3[:, 0]) / ev3[0]
    lb3 = 1 - min(evO3[0], np.trace(JO3)) / ev3[0]
    REC.ident("A2_three_key_energy_share_zero", ["app:bases", "prop:restricted"], [E3, 1 - pa3[1:].sum(), lb3],
              [0.0, 0.99, 0.0], 1e-12, note="E_H = 0 at r = 1 while 1 - T = 0.99; last bound of prop:restricted = 0")
    REC.ineq("A2_three_key_restricted_chain", ["prop:restricted"],
             [cap3, evH3[0] / ev3[0], E3, 1 - evO3[0] / ev3[0], lb3],
             [1.0, cap3, evH3[0] / ev3[0], E3, 1 - evO3[0] / ev3[0]], 1e-12)


# ----------------------------------------------------------------------------- group 2
KINDS = ("generic", "dupkeys", "allsame", "lowrank", "constv", "zerov")


def make_instance(rng, N, d, kind, L=5, dv=3):
    beta = 1 / math.sqrt(d)
    ks = float(rng.choice([0.5, 1.0, 2.0]))
    qs = float(rng.choice([0.3, 0.8, 1.5]))
    K = rng.normal(size=(N, d)) * ks
    if kind == "dupkeys" and N >= 2:
        base = K[:max(1, N // 3)]
        K = base[np.arange(N) % len(base)].copy()
    elif kind == "allsame":
        K = np.repeat(K[:1], N, axis=0)
    elif kind == "lowrank":
        K = rng.normal(size=(N, 2)) @ rng.normal(size=(2, d)) * ks / math.sqrt(2)
    Q = rng.normal(size=(L, d)) * qs
    KB = rng.normal(size=(L, d)) * ks
    V = rng.normal(size=(N, dv))
    VB = rng.normal(size=(L, dv))
    if kind == "constv":
        cvec = rng.normal(size=dv)
        V[:] = cvec
        VB[:] = cvec
    elif kind == "zerov":
        V[:] = 0.0
        VB[:] = 0.0
    # frozen geometry: structure_h2.whitening of a moderately anisotropic displacement second moment
    rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Sig = (rot * rng.uniform(0.3, 3.0, size=d)) @ rot.T
    R, Rinv, floor = structure_h2.whitening(Sig)
    return dict(N=N, d=d, L=L, beta=beta, K=K, Q=Q, KB=KB, V=V, VB=VB, R=R, Rinv=Rinv, kind=kind)


def base_quantities(I):
    beta, K, Q, KB, R, Rinv = I["beta"], I["K"], I["Q"], I["KB"], I["R"], I["Rinv"]
    L = I["L"]
    qa = Q[0]
    sa = beta * K @ qa
    log_pa = sa - lse(sa)
    pa = np.exp(log_pa)
    kbar = pa @ K
    kt = K - kbar
    C = (kt * pa[:, None]).T @ kt
    U = math.sqrt(beta) * (Q - qa) @ Rinv.T                  # rows u_i
    W = math.sqrt(beta) * kt @ R.T                           # rows w_j
    c = beta * (Q - qa) @ kbar
    X = U @ W.T                                              # x_ij = u_i . w_j
    LH = beta * Q @ K.T
    LC = np.where(np.tril(np.ones((L, L), bool)), beta * Q @ KB.T, -np.inf)
    J = (W * pa[:, None]).T @ W
    return dict(sa=sa, log_pa=log_pa, pa=pa, kbar=kbar, kt=kt, C=C, U=U, W=W, c=c, X=X, LH=LH, LC=LC, J=J)


def vmax_rows(I):
    vn = np.linalg.norm(I["V"], axis=1).max() if I["N"] else 0.0
    vb = np.maximum.accumulate(np.linalg.norm(I["VB"], axis=1))
    return np.maximum(vn, vb)


def check_instance(I, rng, stats, full=True):
    B = base_quantities(I)
    N, d, L, beta = I["N"], I["d"], I["L"], I["beta"]
    V, VB, Q, K = I["V"], I["VB"], I["Q"], I["K"]
    sa, log_pa, pa, X, c, LH, LC, J, W, U = (B[k] for k in ("sa", "log_pa", "pa", "X", "c", "LH", "LC", "J", "W", "U"))
    o, P = softmax_output(LH, LC, V, VB)
    PH, PB = P[:, :N], P[:, N:]
    h = PH.sum(1)
    Vmax = vmax_rows(I)

    # ---- eq:anchor-id and the history-conditional tilt
    REC.ident("anchor_id_exact", ["eq:anchor-id"], LH, sa[None, :] + c[:, None] + X, 1e-10)
    REC.ident("u_dot_w_is_R_invariant", ["eq:anchor-id"], X, beta * (Q - Q[0]) @ B["kt"].T, 1e-10,
              note="u_i^T w_j = beta (q_i - q_a)^T k~_j for the SPD R returned by structure_h2.whitening")
    REC.ident("tilted_mean_zero", ["eq:anchor-id", "eq:amp-gauss"], pa @ W, np.zeros(d), 1e-12,
              note="sum_j p_a(j) w_j = 0 (so J needs no centring)")
    logM = lse(log_pa[None, :] + X, axis=1)
    REC.ineq("jensen_logM_nonneg", ["eq:anchor-id"], -logM, np.zeros(L), 1e-12, note="log M_i >= 0")
    if N >= 1:
        REC.ident("history_conditional_tilt", ["eq:anchor-id", "eq:amp-full"], PH / h[:, None],
                  np.exp(log_pa[None, :] + X - logM[:, None]), 1e-10,
                  note="p_i(j) = P_i(j)/h_i = p_a(j) e^{u_i.w_j}/M_i")
    REC.flag("history_mass_below_one", ["eq:amp-full"], bool(np.all(PB.sum(1) > 0) and np.all(h < 1)),
             note="h_i < 1 because B_i holds the query's own key")
    REC.ident("J_equals_beta_RCR", ["app:bases"], J, beta * I["R"] @ B["C"] @ I["R"], 1e-10)
    lZa = lse(sa)
    lZB = lse(LC, axis=1)
    h_formula = sigmoid(c + lZa + logM - lZB)
    REC.ident("h_formula", ["eq:amp-full"], h, h_formula, 1e-10)

    # ---- energy share (two forms, non-zero denominator) and the J_H decomposition
    r8 = min(8, d)
    _, U8 = eig_desc(J)
    U8 = U8[:, :r8]
    den1 = np.trace(U8.T @ J @ U8)
    den2 = float((pa * ((W @ U8) ** 2).sum(1)).sum())
    REC.ident("energy_share_denominator_forms", ["eq:energy-share"], den1, den2, 1e-12)
    if np.ptp(K, axis=0).max() == 0:                         # all history keys coincide (incl. N = 1)
        REC.ineq("energy_share_zero_denominator_iff_keys_coincide", ["eq:energy-share"], abs(den1),
                 1e-24 * max(1.0, float((K ** 2).sum())), 0.0,
                 note="all history keys equal -> denominator 0 (share undefined)")
    else:
        REC.ineq("energy_share_zero_denominator_iff_keys_coincide", ["eq:energy-share"],
                 -den1, -1e-20 * max(1e-300, float((W ** 2).sum())), 0.0,
                 note="keys not all equal -> denominator > 0")

    ms = sorted({0, 1, N // 3, N - 1} & set(range(0, N)))
    order = np.argsort(-pa, kind="stable")
    for m in ms + [N]:
        Hm = np.zeros(N, bool)
        Hm[order[:m]] = True
        O = ~Hm
        if m >= 1:
            numH1 = np.trace(U8.T @ ((W[Hm] * pa[Hm, None]).T @ W[Hm]) @ U8)
            numH2 = float((pa[Hm] * ((W[Hm] @ U8) ** 2).sum(1)).sum())
            REC.ident("energy_share_numerator_forms", ["eq:energy-share"], numH1, numH2, 1e-12)
            alpha = pa[Hm].sum()
            kH = (pa[Hm] @ K[Hm]) / alpha
            dH = K[Hm] - kH
            CH = (dH * (pa[Hm] / alpha)[:, None]).T @ dH
            JH = (W[Hm] * pa[Hm, None]).T @ W[Hm]
            g = (kH - B["kbar"])[:, None]
            REC.ident("restricted_covariance_rank_one_term", ["app:bases"], JH,
                      alpha * beta * I["R"] @ (CH + g @ g.T) @ I["R"], 1e-10,
                      note="J_H = alpha beta R [C_H + (k_H - k)(k_H - k)^T] R")
            if full:
                # prop:restricted (S52): Ky Fan chain for the restricted basis and its self-centred variant
                JO_ = J - JH
                Ws = math.sqrt(beta) * dH @ I["R"].T
                JHs = (Ws * pa[Hm, None]).T @ Ws
                evJ_, UJ_ = eig_desc(J)
                scale_ = max(1.0, float(np.abs(evJ_).max()))
                REC.ineq("restricted_remainders_psd", ["prop:restricted"],
                         -np.concatenate([eig_desc(JO_)[0], eig_desc(J - JHs)[0]]) / scale_, np.zeros(2 * d), 1e-12,
                         note="J_O and alpha dd^T + J_O (self-centred remainder) are positive semidefinite")
                for JHx, name in ((JH, "restricted_variance_chain"), (JHs, "restricted_variance_chain_self_centred")):
                    evH_, UH_ = eig_desc(JHx)
                    evO_ = eig_desc(J - JHx)[0]
                    REC.ineq("restricted_weyl_interlacing", ["prop:restricted"],
                             np.concatenate([evH_, evJ_]) / scale_, np.concatenate([evJ_, evH_ + evO_[0]]) / scale_, 1e-12,
                             note="lambda_k(J_H) <= lambda_k(J) <= lambda_k(J_H) + ||J - J_H||_2")
                    for r in sorted({1, 2, d - 1}):
                        top = float(evJ_[:r].sum())
                        if top <= 1e-9 * scale_:
                            continue
                        B_, BH_ = UJ_[:, :r], UH_[:, :r]
                        cap = np.trace(BH_.T @ J @ BH_) / top
                        dat = evH_[:r].sum() / top
                        e_h = np.trace(B_.T @ JHx @ B_) / top
                        kfo = 1 - evO_[:r].sum() / top
                        lb = 1 - min(r * evO_[0], np.trace(J - JHx)) / top
                        REC.ineq(name, ["prop:restricted"], [cap, dat, e_h, kfo, lb], [1.0, cap, dat, e_h, kfo], 1e-10,
                                 note="1 >= capture >= sum_r lam(J_H)/sum_r lam >= E_H >= 1 - sum_r lam(J_O)/sum_r lam "
                                      ">= 1 - min(r ||J_O||_2, tr J_O)/sum_r lam, r in {1, 2, d-1}")
        if m == N:
            # empty remainder: S0 = 0, no ratio formed, representation is exact attention
            og, _ = softmax_output(np.concatenate([LH[:, order], np.full((L, 1), -np.inf)], 1), LC,
                                   np.concatenate([V[order], np.zeros((1, V.shape[1]))], 0), VB)
            REC.ident("empty_remainder_exact", ["prop:decomp", "app:derivations scope"], og, o, 1e-12,
                      note="H = whole history: virtual key log S0 = -inf, no ratio S1/S0 formed, output = dense")
            continue
        if full and m < d:
            # spectral tail: rem:rankm (App A, plan step S52)
            ev = np.clip(eig_desc(J)[0], 0, None)
            if m >= 1:
                u_, s_, _ = np.linalg.svd(W[Hm].T, full_matrices=False)
                rk = int((s_ > 1e-12 * max(1.0, s_.max())).sum())
                PHp = u_[:, :rk] @ u_[:, :rk].T
            else:
                PHp = np.zeros((d, d))
            Pc = np.eye(d) - PHp
            tr_res = float(np.trace(Pc @ J))
            tr_res2 = float((pa[O] * ((W[O] @ Pc) ** 2).sum(1)).sum())
            T_ = pa[O].sum()
            Bw2 = float((W[O] ** 2).sum(1).max())
            REC.ident("spectral_tail_residual_trace", ["rem:rankm"], tr_res, tr_res2, 1e-10)
            REC.ineq("spectral_tail_bound", ["rem:rankm"],
                     [ev[m:].sum(), tr_res], [tr_res, T_ * Bw2], 1e-12,
                     note="sum_{l>m} lambda_l(J) <= tr((I-P_H)J) <= T max_{j in O} ||w_j||^2")
            trJO = float((pa[O] * (W[O] ** 2).sum(1)).sum())
            Bk2 = beta * float(np.linalg.norm(I["R"], 2)) ** 2 * float((B["kt"][O] ** 2).sum(1).max())
            REC.ineq("spectral_tail_bound_steps", ["rem:rankm"],
                     [tr_res, trJO, Bw2], [trJO, T_ * Bw2, Bk2], 1e-12,
                     note="tr((I-P_H)J) <= tr J_O <= T B_w^2 and B_w^2 <= beta ||R||_2^2 max_O ||k_j - kbar||^2")

        # ---- remainder quantities
        T = pa[O].sum()
        log_qh = log_pa[O] - math.log(T)
        qh = np.exp(log_qh)
        XO = X[:, O]
        delta = lse(log_qh[None, :] + XO, axis=1)
        A = delta - logM
        logS0 = lse(sa[O])
        mu_hat = (qh @ V[O])
        # compact gate: exact H and block keys, one virtual key log S0 + c_i with value mu_hat
        og, pg = softmax_output(np.concatenate([LH[:, Hm], (logS0 + c)[:, None]], 1), LC,
                                np.concatenate([V[Hm], mu_hat[None]], 0), VB)
        pih = pg[:, m]
        pihE = pg[:, :m].sum(1) + pg[:, m + 1:].sum(1)          # 1 - pi_hat, summed directly
        pi = PH[:, O].sum(1)
        piE = PH[:, Hm].sum(1) + PB.sum(1)                      # 1 - pi, summed directly
        pi_hist = pi / h
        REC.ident("amp_app_hist_share", ["eq:amp-app"], pi_hist, T * np.exp(A), 1e-10)
        REC.ident("amp_app_via_delta", ["eq:amp-app"], pi_hist, T * np.exp(delta - logM), 1e-10)
        REC.ident("amp_full_mass", ["eq:amp-full"], pi, h_formula * T * np.exp(A), 1e-10)
        # pi_hat closed form
        lE = lse(np.concatenate([LH[:, Hm], LC], 1), axis=1)
        REC.ident("pi_hat_closed_form", ["prop:decomp", "eq:mass-err"], pih, sigmoid(c + logS0 - lE), 1e-10)
        # conditional means and the two mixtures
        mu = (PH[:, O] @ V[O]) / pi[:, None]
        nu = (PH[:, Hm] @ V[Hm] + PB @ VB) / piE[:, None]
        REC.ident("mixture_dense", ["prop:decomp"], piE[:, None] * nu + pi[:, None] * mu, o, 1e-10)
        REC.ident("mixture_gate", ["prop:decomp"], pihE[:, None] * nu + pih[:, None] * mu_hat[None], og, 1e-10)
        a_t = pi[:, None] * (mu_hat[None] - mu)
        b_t = (pih - pi)[:, None] * (mu_hat[None] - nu)
        REC.ident("prop1_decomposition_instances", ["prop:decomp"], og - o, a_t + b_t, 1e-12)
        ab = (a_t * b_t).sum(1)
        both = (np.linalg.norm(a_t, axis=1) > 1e-12) & (np.linalg.norm(b_t, axis=1) > 1e-12)
        stats["ab_pos"] += int((both & (ab > 0)).sum()); stats["ab_neg"] += int((both & (ab < 0)).sum())
        stats["ab_zero"] += int((~both).sum())
        # mass error, log-odds, tanh bound
        REC.ident("mass_err_identity", ["eq:mass-err"], pih - pi, pi * pihE * (np.exp(-delta) - 1), 1e-12)
        REC.ident("mass_logodds_shift", ["eq:mass-err"], (np.log(pih) - np.log(pihE)) - (np.log(pi) - np.log(piE)),
                  -delta, 1e-10)
        REC.ineq("mass_tanh_bound", ["eq:mass-tanh"], np.abs(pih - pi), np.tanh(np.abs(delta) / 4), 1e-12)
        REC.ineq("mass_tanh_linear", ["eq:mass-tanh"], np.tanh(np.abs(delta) / 4), np.abs(delta) / 4, 1e-12)
        # chi-square, likelihood ratio, CS
        Lr = np.exp(XO - delta[:, None])
        REC.ident("likelihood_ratio_mean_one", ["eq:cs-bound"], (qh[None] * Lr).sum(1), np.ones(L), 1e-12)
        REC.ident("tail_conditional_equals_qhat_L", ["eq:cs-bound"], PH[:, O] / pi[:, None], qh[None] * Lr, 1e-10)
        chi2 = (qh[None] * (Lr - 1) ** 2).sum(1)
        K2 = lse(log_qh[None, :] + 2 * XO, axis=1)
        REC.ident("chi2_log_mgf_form", ["eq:cs-bound"], chi2, np.exp(K2 - 2 * delta) - 1, 1e-10,
                  note="Var_q(L) = exp(K_O(2u) - 2K_O(u)) - 1")
        dv_ = V[O] - mu_hat[None]
        REC.ident("mean_shift_identity", ["eq:cs-bound"], mu - mu_hat[None],
                  np.einsum("ij,jk->ik", qh[None] * (Lr - 1), dv_), 1e-10)
        sig_v = math.sqrt(float(qh @ (dv_ ** 2).sum(1)))
        mean_err = np.linalg.norm(mu - mu_hat[None], axis=1)
        REC.ineq("cs_bound", ["eq:cs-bound"], mean_err, np.sqrt(chi2) * sig_v, 1e-12)
        err = np.linalg.norm(og - o, axis=1)
        sep = np.linalg.norm(mu_hat[None] - nu, axis=1)
        REC.ineq("normbound", ["prop:normbound"], err, pi * np.sqrt(chi2) * sig_v + np.abs(pih - pi) * sep, 1e-12)
        REC.ineq("means_within_2Vmax", ["eq:normbound-vmax"], sep, 2 * Vmax, 1e-12)
        pos = Vmax > 0
        if pos.any():
            REC.ineq("normbound_vmax", ["eq:normbound-vmax"], err[pos] / Vmax[pos],
                     (pi * np.sqrt(chi2) * sig_v)[pos] / Vmax[pos] + 2 * np.tanh(np.abs(delta[pos]) / 4), 1e-12)
        if not pos.any():
            REC.ident("vmax_zero_error_zero", ["eq:normbound-vmax"], err, np.zeros(L), 0.0,
                      note="V_max = 0: output error is 0 (the normalised bound is not formed)")
        # prop:bounded
        xbar = (qh[None] * XO).sum(1)
        kO = (qh @ K[O])
        REC.ident("xbar_is_beta_dq_kO_minus_kbar", ["prop:bounded", "eq:amp-gauss"], xbar,
                  beta * (Q - Q[0]) @ (kO - B["kbar"]), 1e-10)
        epsi = np.abs(XO - xbar[:, None]).max(1)
        rho = delta - xbar
        REC.ineq("bounded_a_L_range", ["prop:bounded"],
                 np.concatenate([np.exp(-2 * epsi)[:, None] - Lr, Lr - np.exp(epsi)[:, None]], 1).max(1),
                 np.zeros(L), 1e-12, note="e^{-2 eps} <= L <= e^{eps}")
        tv = 0.5 * (qh[None] * np.abs(Lr - 1)).sum(1)
        REC.ineq("bounded_a_tv", ["prop:bounded"], tv, 0.5 * (np.exp(2 * epsi) - 1), 1e-12)
        REC.ineq("bounded_a_mean", ["prop:bounded"], mean_err, (np.exp(2 * epsi) - 1) * sig_v, 1e-12)
        REC.ineq("bounded_b_rho_range", ["prop:bounded"],
                 np.concatenate([-rho[:, None], (rho - epsi ** 2 / 2)[:, None], (rho - epsi)[:, None]], 1).max(1),
                 np.zeros(L), 1e-12, note="0 <= rho <= eps^2/2 and rho <= eps")
        with np.errstate(over="ignore"):
            gb = np.exp(np.abs(xbar) + epsi ** 2 / 2) - 1           # may be inf for large eps (bound trivial)
        REC.ineq("bounded_b_mass", ["prop:bounded"], np.abs(pih - pi), pi * pihE * gb, 1e-12)
        REC.ineq("bounded_c_output", ["prop:bounded"], err, pi * ((np.exp(2 * epsi) - 1) * sig_v + gb * sep), 1e-12)
        # recentred remainder (App A "Centering the remainder")
        orc, prc = softmax_output(np.concatenate([LH[:, Hm], (logS0 + c + xbar)[:, None]], 1), LC,
                                  np.concatenate([V[Hm], mu_hat[None]], 0), VB)
        pir = prc[:, m]
        pirE = prc[:, :m].sum(1) + prc[:, m + 1:].sum(1)
        REC.ident("recentred_logit_is_logS0_plus_beta_dq_kO", ["prop:bounded"], logS0 + c + xbar,
                  logS0 + beta * (Q - Q[0]) @ kO, 1e-10)
        REC.ident("recentred_logodds_shift", ["prop:bounded"], (np.log(pir) - np.log(pirE)) - (np.log(pi) - np.log(piE)),
                  -rho, 1e-10)
        REC.ident("recentred_mass_identity", ["prop:bounded"], pi - pir, pi * pirE * (1 - np.exp(-rho)), 1e-12)
        REC.ineq("recentred_mass_bounds", ["prop:bounded"],
                 np.concatenate([(pir - pi)[:, None], (pi - pir - pi * (1 - np.exp(-epsi ** 2 / 2)))[:, None]], 1).max(1),
                 np.zeros(L), 1e-12, note="0 <= pi - pi_hat_rec <= pi (1 - e^{-eps^2/2}): never overestimates")
        if not full:
            continue
        # first-order value term: d/dlambda mu_O(lambda) at 0 = Cov_q(v, w) u
        hstep = 1e-4
        def muO(lam):
            e = qh[None] * np.exp(lam * XO)
            return (e @ V[O]) / e.sum(1, keepdims=True)
        der = (muO(hstep) - muO(-hstep)) / (2 * hstep)
        wbar = qh @ W[O]
        covu = np.einsum("j,jk,ij->ik", qh, dv_, XO - xbar[:, None])
        REC.ident("cov_first_order_value_term", ["prop:bounded"], der, covu, 1e-6,
                  note="central difference (h=1e-4) of mu_O(lambda) vs Cov_q(v,w)u; O(h^2) truncation")
        # eq:amp-gauss and the lambda expansion
        SO = ((W[O] - wbar) * qh[:, None]).T @ (W[O] - wbar)
        Ahat = U @ wbar + 0.5 * np.einsum("id,de,ie->i", U, SO - J, U)
        REC.ident("amp_gauss_linear_term_is_xbar", ["eq:amp-gauss"], U @ wbar, xbar, 1e-10)
        for i in range(L):
            if np.linalg.norm(U[i]) < 1e-12:
                continue
            xo, xa = XO[i], X[i]
            co, ca = xo - qh @ xo, xa - pa @ xa
            k3O, k3 = float(qh @ co ** 3), float(pa @ ca ** 3)
            k4O = float(qh @ co ** 4) - 3 * float(qh @ co ** 2) ** 2
            k4 = float(pa @ ca ** 4) - 3 * float(pa @ ca ** 2) ** 2
            dk, dk4 = k3O - k3, k4O - k4
            def Alam(lam):
                return lse(log_qh + lam * xo) - lse(log_pa + lam * xa)
            def Ahl(lam):
                return lam * float(U[i] @ wbar) + 0.5 * lam * lam * float(U[i] @ (SO - J) @ U[i])
            REC.ident("amp_gauss_second_order_limit", ["eq:amp-gauss"],
                      (Alam(1e-4) - Ahl(1e-4)) / (1e-4 ** 2 * max(1.0, abs(dk))), 0.0, 1e-3,
                      note="(A - A_hat)(lambda)/lambda^2 -> 0 (lambda = 1e-4): A_hat is the second-order expansion")
            if abs(dk) > 1e-3:
                r1, r2 = Alam(1e-2) - Ahl(1e-2), Alam(5e-3) - Ahl(5e-3)
                c1, c2 = r1 - 1e-2 ** 4 * dk4 / 24, r2 - 5e-3 ** 4 * dk4 / 24      # minus the lambda^4 cumulant term
                stats["r3"].append((r1 / r2, abs(r2 / 5e-3 ** 3 - dk / 6) / abs(dk / 6),
                                    abs(5e-3 * dk4 / (4 * dk)), c1 / c2, abs(c2 / 5e-3 ** 3 - dk / 6) / abs(dk / 6)))
        # prop:weighted with the dense target: g = P2(t), P2(t/2)^2, exp(t) (r = 1, 2) and zero order
        evJ, UJ = eig_desc(J)
        gs = {}
        for rr in (1, 2):
            Ur = UJ[:, :rr]
            t = (U @ Ur) @ (W @ Ur).T
            gs[f"p2_r{rr}"] = 1 + t + t * t / 2
            gs[f"p2half_sq_r{rr}"] = (1 + t / 2 + t * t / 8) ** 2
            gs[f"projexp_r{rr}"] = np.exp(t)
        gz = np.exp(X)
        gz[:, O] = 1.0
        gs["zero_order"] = gz
        M = np.exp(logM)
        for gname, g in gs.items():
            og2, pg2 = softmax_output(sa[None, :] + c[:, None] + np.log(g), LC, V, VB)
            Gam = (pa[None] * np.abs(g - np.exp(X))).sum(1)
            l1 = np.abs(pg2 - P).sum(1)
            REC.ineq("weighted_kernel_L1", ["prop:weighted"], l1, 2 * h * Gam / M, 1e-12)
            REC.ineq("weighted_kernel_output", ["prop:weighted"], np.linalg.norm(og2 - o, axis=1),
                     2 * h * Vmax * Gam / M, 1e-12)
            if gname == "zero_order":
                REC.ident("zero_order_per_key_equals_compact_gate", ["prop:weighted", "prop:decomp"], og2, og, 1e-10,
                          note="g = 1 on the remainder reproduces the compact virtual key log S0 + c_i, value S1/S0")


def tanh_equality_construction(I):
    """Choose the block normaliser so that logit(pi_i) = delta_i/2 (H empty), then |pi_hat-pi| = tanh(|delta|/4)."""
    B = base_quantities(I)
    N = I["N"]
    sa, log_pa, X, c, LH = B["sa"], B["log_pa"], B["X"], B["c"], B["LH"]
    delta = lse(log_pa[None, :] + X, axis=1)                 # H empty: q_hat = p_a, T = 1
    logWO = lse(LH, axis=1)                                   # true remainder weight
    lzb = logWO - delta / 2                                   # Z_B = W_O e^{-delta/2}
    dev, tgt = [], []
    for i in range(I["L"]):
        if abs(delta[i]) < 1e-3:
            continue
        _, P = softmax_output(LH[i:i + 1], np.array([[lzb[i]]]), I["V"], I["VB"][:1])
        _, pg = softmax_output(np.array([[lse(sa) + c[i]]]), np.array([[lzb[i]]]),
                               np.array([I["V"].mean(0)]), I["VB"][:1])
        pi, pih = P[0, :N].sum(), pg[0, 0]
        dev.append(abs(pih - pi)); tgt.append(math.tanh(abs(delta[i]) / 4))
        REC.ident("mass_tanh_logit_equality_row", ["eq:mass-tanh"], logit(pi), delta[i] / 2, 1e-10)
    if dev:
        REC.ident("mass_tanh_attained", ["eq:mass-tanh"], dev, tgt, 1e-12,
                  note="realised through h2lab.softmax_output with logit(pi) = delta/2")


def cs_equality_construction(I, rng):
    """v_j - mu_hat = a (L_i(j) - 1) xi on the remainder attains the Cauchy-Schwarz bound."""
    B = base_quantities(I)
    N = I["N"]
    order = np.argsort(-B["pa"], kind="stable")
    m = max(0, N // 3)
    O = np.ones(N, bool); O[order[:m]] = False
    if O.sum() < 2:
        return
    T = B["pa"][O].sum()
    qh = B["pa"][O] / T
    for i in range(1, I["L"]):
        xo = B["X"][i, O]
        delta = lse(np.log(qh) + xo)
        Lr = np.exp(xo - delta)
        chi2 = float(qh @ (Lr - 1) ** 2)
        if chi2 < 1e-8:
            continue
        a, xi, mu0 = rng.normal(), rng.normal(size=3), rng.normal(size=3)
        VO = mu0[None] + a * (Lr - 1)[:, None] * xi[None]
        mu_hat = qh @ VO
        mu = (qh * Lr) @ VO
        sig = math.sqrt(float(qh @ ((VO - mu_hat) ** 2).sum(1)))
        REC.ident("cs_equality_construction", ["eq:cs-bound"], np.linalg.norm(mu - mu_hat),
                  math.sqrt(chi2) * sig, 1e-10)


def group2_random(rng):
    stats = dict(ab_pos=0, ab_neg=0, ab_zero=0, r3=[], n_instances=0)
    t0 = time.time()
    # full battery on 12 instances per (N, d, kind); Prop.1 alone on >= 1000 instances in total
    for N in (1, 2, 40):
        for d in (5, 8):
            for kind in KINDS:
                for rep in range(12):
                    I = make_instance(rng, N, d, kind)
                    check_instance(I, rng, stats, full=True)
                    stats["n_instances"] += 1
                    if rep < 3:
                        tanh_equality_construction(I)
                        cs_equality_construction(I, rng)
    n_full = stats["n_instances"]
    while stats["n_instances"] < 1000 + n_full:
        N = int(rng.choice([1, 2, 40])); d = int(rng.choice([5, 8])); kind = str(rng.choice(KINDS))
        check_instance(make_instance(rng, N, d, kind), rng, stats, full=False)
        stats["n_instances"] += 1
    REC.info("prop1_decomposition_instances", n_instances=stats["n_instances"], n_full_battery=n_full,
             cross_term_sign={"positive": stats["ab_pos"], "negative": stats["ab_neg"],
                              "a_or_b_zero": stats["ab_zero"]})
    REC.flag("prop1_cross_term_takes_both_signs", ["prop:decomp"], stats["ab_pos"] > 0 and stats["ab_neg"] > 0,
             note="<a_i, b_i> is positive on some rows and negative on others (rows with both terms nonzero)",
             positive=stats["ab_pos"], negative=stats["ab_neg"])
    # formula level: max_z |sigma(z) - sigma(z - delta)| = tanh(|delta|/4) at z = delta/2
    zs = np.linspace(-30, 30, 600001)
    devs, tg = [], []
    for dl in (-6.0, -2.0, -0.3, 0.1, 1.0, 3.0, 8.0):
        diff = np.abs(sigmoid(zs) - sigmoid(zs - dl))
        devs.append(abs(sigmoid(dl / 2) - sigmoid(-dl / 2))); tg.append(math.tanh(abs(dl) / 4))
        REC.ineq("mass_tanh_grid_max", ["eq:mass-tanh"], diff.max(), math.tanh(abs(dl) / 4), 1e-12)
    REC.ident("mass_tanh_at_half_delta", ["eq:mass-tanh"], devs, tg, 1e-12)
    # R_3 (App E lambda expansion). Literal plan criterion: on rows with |kappa3_O - kappa3| > 1e-3,
    # R3(1e-2)/R3(5e-3) in [7, 9.5] and |R3(5e-3)/lambda^3 - dkappa3/6| <= 5% of |dkappa3/6|. At finite lambda
    # the O(lambda^4) term, lambda*dkappa4/(4*dkappa3) relative to the cubic term, can exceed 5% (large
    # interaction spread or small dkappa3), so the pass/fail test uses (i) rows where that predicted share is
    # <= 2% and (ii) all rows after subtracting the lambda^4 cumulant term dkappa4*lambda^4/24.
    R3 = np.array(stats["r3"]).reshape(-1, 5)
    lit = (R3[:, 0] >= 7) & (R3[:, 0] <= 9.5) & (R3[:, 1] <= 5e-2)
    reg = R3[:, 2] <= 2e-2
    REC.ineq("amp_gauss_R3_ratio_upper", ["eq:amp-gauss"], R3[reg, 0], np.full(reg.sum(), 9.5), 0.0,
             note="R3(1e-2)/R3(5e-3) <= 9.5 on rows with |dkappa3| > 1e-3 and predicted lambda^4 share <= 2%")
    REC.ineq("amp_gauss_R3_ratio_lower", ["eq:amp-gauss"], -R3[reg, 0], np.full(reg.sum(), -7.0), 0.0,
             note="R3(1e-2)/R3(5e-3) >= 7 (same rows)")
    REC.ineq("amp_gauss_R3_cubic_coefficient", ["eq:amp-gauss"], R3[reg, 1], np.full(reg.sum(), 5e-2), 0.0,
             note="|R3(5e-3)/lambda^3 - dkappa3/6| / |dkappa3/6| <= 5e-2 (same rows)")
    REC.ineq("amp_gauss_R3_fourth_order_corrected_ratio", ["eq:amp-gauss"],
             np.abs(R3[:, 3] - 8.0), np.full(len(R3), 1.5), 0.0,
             note="all rows with |dkappa3| > 1e-3: after subtracting dkappa4 lambda^4/24 the ratio lies in [6.5, 9.5]")
    REC.ineq("amp_gauss_R3_fourth_order_corrected_coefficient", ["eq:amp-gauss"], R3[:, 4],
             np.full(len(R3), 5e-2), 0.0, note="all rows with |dkappa3| > 1e-3, lambda^4 term subtracted: cubic "
                                               "coefficient within 5% of dkappa3/6")
    REC.info("amp_gauss_R3_cubic_coefficient", n_rows_all=int(len(R3)), n_rows_regime=int(reg.sum()),
             literal_criterion_pass_fraction_all_rows=float(lit.mean()) if len(R3) else None,
             literal_failures=int((~lit).sum()),
             min_predicted_lambda4_share_among_literal_failures=float(R3[~lit, 2].min()) if (~lit).any() else None,
             max_rel_regime=float(R3[reg, 1].max()) if reg.any() else None,
             ratio_range_regime=[float(R3[reg, 0].min()), float(R3[reg, 0].max())] if reg.any() else None)
    REC.info("amp_gauss_R3_fourth_order_corrected_coefficient",
             max_rel=float(R3[:, 4].max()) if len(R3) else None,
             ratio_range=[float(R3[:, 3].min()), float(R3[:, 3].max())] if len(R3) else None)
    return dict(seconds=round(time.time() - t0, 1), n_instances=stats["n_instances"], n_full_battery=n_full)


# ----------------------------------------------------------------------------- group 3
def group3_geometry(rng):
    # structure_h2.whitening(0): floor 1e-12, invertible root
    for d in (5, 8, 128):
        R, Ri, fl = structure_h2.whitening(np.zeros((d, d)))
        REC.ident("whitening_zero_matrix_invertible", ["eq:anchor-id", "app:protocol"],
                  [np.abs(R @ Ri - np.eye(d)).max(), fl, np.abs(R - 1e-6 * np.eye(d)).max()], [0.0, 1e-12, 0.0], 1e-10,
                  note="whitening(0): floor = 1e-12, R = 1e-6 I, R R^-1 = I")
    # random second moments, some eigenvalues below the relative floor
    for rep in range(6):
        d = (5, 8, 16)[rep % 3]
        rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
        lam = np.exp(rng.uniform(np.log(1e-10), np.log(5.0), size=d))
        if rep % 2 == 0:
            lam[: d // 2] = rng.uniform(0.5, 2.0, size=d // 2)
        S = (rot * lam) @ rot.T
        R, Ri, fl = structure_h2.whitening(S)
        lam0 = max(1e-6 * np.trace(S) / d, 1e-12)
        ev, Vv = np.linalg.eigh((S + S.T) / 2)
        Rf = (Vv * np.sqrt(np.maximum(ev, lam0))) @ Vv.T
        REC.ident("whitening_floor_formula", ["eq:anchor-id", "app:protocol"], [fl], [lam0], 1e-12,
                  note="lambda_0 = max(1e-6 tr(Sigma)/d, 1e-12)")
        REC.ident("whitening_root_formula", ["eq:anchor-id"], R, Rf, 1e-10,
                  note="R = V diag(sqrt(max(lambda, lambda_0))) V^T")
        REC.ident("whitening_inverse", ["eq:anchor-id"], R @ Ri, np.eye(d), 1e-10)
        beta = 1 / math.sqrt(d)
        m2 = beta * Ri @ S @ Ri
        REC.ident("whitening_second_moment", ["eq:anchor-id"], m2,
                  beta * (Vv * (ev / np.maximum(ev, lam0))) @ Vv.T, 1e-8,
                  note="E[u u^T] = beta V diag(lambda/max(lambda,lambda_0)) V^T (= beta I where the floor is inactive); "
                       "tol 1e-8 because cond(R)^2 reaches 1e6 at the floor")
    # h2lab / b2_mechanism / b4_confirm against the tex on random d = 8 windows (float64)
    d, N, L = 12, 40, 8                                     # d > 8 so that U_8 is a proper subspace
    for rep, kind in enumerate(("generic", "generic", "dupkeys", "lowrank", "generic")):
        beta = 1 / math.sqrt(d)
        ks = 1.0 + 0.5 * rep
        K = rng.normal(size=(N + L, d)) * ks
        if kind == "dupkeys":
            K[:N] = K[:N][np.arange(N) % 7]
        if kind == "lowrank":
            K[:N] = rng.normal(size=(N, 2)) @ rng.normal(size=(2, d)) * ks
        Q = rng.normal(size=(N + L, d)) * 0.9
        V = rng.normal(size=(N + L, 4))
        rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
        R, Ri, _ = structure_h2.whitening((rot * rng.uniform(0.3, 3.0, size=d)) @ rot.T)
        gb, _ = np.linalg.qr(rng.normal(size=(d, d)))
        geom = dict(root=R, invroot=Ri, global_basis=gb)
        r = h2lab.analyze_window(tt(Q), tt(K), tt(V), beta, N, L, geom, f"S68-h2-{rep}")
        I = dict(N=N, d=d, L=L, beta=beta, K=K[:N], Q=Q[N:], KB=K[N:], V=V[:N], VB=V[N:], R=R, Rinv=Ri, kind=kind)
        Bq = base_quantities(I)
        J = Bq["J"]
        evJ, UJ = eig_desc(J)
        REC.ident("h2lab_identity_gap", ["eq:anchor-id"], r["scalars"]["identity_gap"], 0.0, 1e-12,
                  note="h2lab max |logit - (s_a + c_i + u.w)| in float64")
        REC.ident("h2lab_joint_is_beta_J_spectrum", ["app:bases"], r["vectors"]["local_spectrum_top32"][:d],
                  beta * np.clip(evJ, 0, None), 1e-12)
        REC.ident("h2lab_joint_trace_ratio_beta", ["app:bases"],
                  r["scalars"]["joint_trace"] / float(np.trace(J)), beta, 1e-12)
        o, P = softmax_output(Bq["LH"], Bq["LC"], I["V"], I["VB"])
        Vmax = vmax_rows(I)
        for rr in (1, 2, 4):
            Ur = UJ[:, :rr]
            t = (Bq["U"] @ Ur) @ (Bq["W"] @ Ur).T
            oe, _ = softmax_output(Bq["sa"][None] + Bq["c"][:, None] + t, Bq["LC"], I["V"], I["VB"])
            REC.ident("h2lab_local_basis_is_eigvecs_of_J", ["app:bases"], r["errors"][f"local.r{rr}.exactexp"],
                      np.linalg.norm(oe - o, axis=1) / Vmax, 1e-10,
                      note="h2lab local exact-exponential errors reproduced with eigenvectors of J (not beta J)")
            op2, _ = softmax_output(Bq["sa"][None] + Bq["c"][:, None] + np.log(1 + t + t * t / 2),
                                    Bq["LC"], I["V"], I["VB"])
            REC.ident("h2lab_p2_logit_form", ["app:bases"], r["errors"][f"local.r{rr}.p2"],
                      np.linalg.norm(op2 - o, axis=1) / Vmax, 1e-10,
                      note="P2 summary = history logit s_a + c_i + log P2(t)")
        h = P[:, :N].sum(1)
        REC.ident("h2lab_ref_history_mass_is_h", ["eq:amp-full"], r["vectors"]["ref_history_mass"], h, 1e-12)
        logM = lse(Bq["log_pa"][None] + Bq["X"], axis=1)
        order = np.argsort(-Bq["pa"], kind="stable")
        # exact sets exactly as h2lab / b2 / b4 build them (torch.topk on the same float64 tensors), so that
        # exact ties (duplicate keys) are broken identically
        wa_t = torch.softmax(beta * (tt(K)[:N] @ tt(Q)[N:N + L][0]), dim=0)

        def hmask(m):
            return h2lab.topk_mask(wa_t, m).numpy()
        for frac in h2lab.GATE_FRACTIONS:
            m = max(1, int(round(frac * N)))
            gk = f"gate.anchor_mass.f{frac:.6f}"
            REC.ident("h2lab_operator_budget_rule", ["app:protocol"], r["scalars"][gk + ".m"], m, 0.0,
                      note="operator level: max(1, round(f N)) exact keys")
            Hm = hmask(m); O = ~Hm
            T = Bq["pa"][O].sum()
            qlog = Bq["log_pa"][O] - math.log(T)
            delta = lse(qlog[None] + Bq["X"][:, O], axis=1)
            A = delta - logM
            hform = sigmoid(Bq["c"] + lse(Bq["sa"]) + logM - lse(Bq["LC"], axis=1))
            REC.ident("h2lab_outside_mass_is_h_T_eA", ["eq:amp-full"], r["vectors"][gk + ".outside_mass"],
                      hform * T * np.exp(A), 1e-10)
            mu_hat = np.exp(qlog) @ I["V"][O]
            og, pg = softmax_output(np.concatenate([Bq["LH"][:, Hm], (lse(Bq["sa"][O]) + Bq["c"])[:, None]], 1),
                                    Bq["LC"], np.concatenate([I["V"][Hm], mu_hat[None]], 0), I["VB"])
            e_h2 = r["errors"][gk + ".anchor_only"]
            Hs = np.zeros(N, bool); Hs[order[:m]] = True
            if kind == "dupkeys" and (Hs != Hm).any():
                # tie-break effect: same m, the other members of a tied group (different values)
                Os = ~Hs
                qs_ = Bq["pa"][Os] / Bq["pa"][Os].sum()
                ogs, _ = softmax_output(np.concatenate([Bq["LH"][:, Hs], (lse(Bq["sa"][Os]) + Bq["c"])[:, None]], 1),
                                        Bq["LC"], np.concatenate([I["V"][Hs], (qs_ @ I["V"][Os])[None]], 0), I["VB"])
                eff = float(np.abs(np.linalg.norm(ogs - o, axis=1) / Vmax - e_h2).max())
                old_eff = REC.tests.get("h2lab_gate_anchor_only_is_zero_order_gate", {}).get("info", {}).get(
                    "tie_break_effect_duplicate_keys_max_abs", 0.0)
                tie_eff = max(old_eff, eff)
            else:
                tie_eff = None
            REC.ident("h2lab_gate_anchor_only_is_zero_order_gate", ["prop:decomp", "prop:weighted"], e_h2,
                      np.linalg.norm(og - o, axis=1) / Vmax, 1e-10,
                      note="h2lab gate with anchor-only logits outside H = compact zero-order remainder")
            if tie_eff is not None:
                REC.info("h2lab_gate_anchor_only_is_zero_order_gate", tie_break_effect_duplicate_keys_max_abs=tie_eff,
                         tie_break_reading="duplicate keys with different values: choosing other members of a tied "
                                           "group changes the row error by this much (App H: ties broken in an "
                                           "unspecified order)")
            pi = P[:, :N][:, O].sum(1); pih = pg[:, m]
            Lr = np.exp(Bq["X"][:, O] - delta[:, None])
            chi2 = (np.exp(qlog)[None] * (Lr - 1) ** 2).sum(1)
            sig = math.sqrt(float(np.exp(qlog) @ ((I["V"][O] - mu_hat) ** 2).sum(1)))
            REC.ineq("h2lab_gate_error_within_normbound_vmax", ["eq:normbound-vmax"], e_h2,
                     pi * np.sqrt(chi2) * sig / Vmax + 2 * np.tanh(np.abs(delta) / 4), 1e-12)
        # b2_mechanism.analyze (paper numbers of fig_layers(c), Sec 5.4, App E)
        rb = b2_mechanism.analyze(tt(Q), tt(K), tt(V), beta, N, L, geom)
        _, U8 = eig_desc(J)
        U8 = U8[:, :8]
        for frac in b2_mechanism.FRACS:
            tag = f"f{frac:.6f}"
            m = rb["scalars"][f"{tag}.m"]
            Hm = hmask(m); O = ~Hm
            es = float((Bq["pa"][Hm] * ((Bq["W"][Hm] @ U8) ** 2).sum(1)).sum()
                       / (Bq["pa"] * ((Bq["W"] @ U8) ** 2).sum(1)).sum())
            REC.ident("b2_energy_share_matches_tex", ["eq:energy-share"], rb["scalars"][f"{tag}.top8_energy_from_topm"], es, 1e-10)
            T = Bq["pa"][O].sum()
            qlog = Bq["log_pa"][O] - math.log(T)
            delta = lse(qlog[None] + Bq["X"][:, O], axis=1)
            A = delta - logM
            pi = P[:, :N][:, O].sum(1)
            mu_hat = np.exp(qlog) @ I["V"][O]
            og, pg = softmax_output(np.concatenate([Bq["LH"][:, Hm], (lse(Bq["sa"][O]) + Bq["c"])[:, None]], 1),
                                    Bq["LC"], np.concatenate([I["V"][Hm], mu_hat[None]], 0), I["VB"])
            pih = pg[:, m]
            mu = (P[:, :N][:, O] @ I["V"][O]) / pi[:, None]
            piE = P[:, :N][:, Hm].sum(1) + P[:, N:].sum(1)
            pihE = pg[:, :m].sum(1) + pg[:, m + 1:].sum(1)
            nu = (P[:, :N][:, Hm] @ I["V"][Hm] + P[:, N:] @ I["VB"]) / piE[:, None]
            REC.ident("b2_tail_mass_T", ["eq:amp-app"], rb["scalars"][f"{tag}.anchor_tail_mass"], T, 1e-12)
            REC.ident("b2_p_out_true_is_full_mass", ["eq:amp-full"], rb["vectors"][f"{tag}.p_out_true"],
                      h * T * np.exp(A), 1e-10)
            REC.ident("b2_p_out_hat_is_pi_hat", ["eq:mass-err"], rb["vectors"][f"{tag}.p_out_hat"],
                      pi + pi * pihE * (np.exp(-delta) - 1), 1e-10)
            REC.ident("b2_outside_share_is_T_eA", ["eq:amp-app"], rb["vectors"][f"{tag}.outside_share_true"],
                      T * np.exp(A), 1e-10)
            REC.ident("b2_log_amplification_is_A", ["eq:amp-app"], rb["vectors"][f"{tag}.log_amplification"], A, 1e-10)
            REC.ident("b2_oracle_mass_error_is_first_term", ["prop:decomp", "app:remainder_details"],
                      rb["errors"][f"{tag}.cf_true_mass_anchor_mean"],
                      np.linalg.norm(pi[:, None] * (mu_hat[None] - mu), axis=1) / Vmax, 1e-10,
                      note="App E: the oracle-mass column is ||pi_i (mu_hat - mu_i)|| / Vmax")
            REC.ident("b2_oracle_mean_error_leaves_mu_minus_nu", ["prop:decomp", "app:remainder_details"],
                      rb["errors"][f"{tag}.cf_anchor_mass_true_mean"],
                      np.linalg.norm((pih - pi)[:, None] * (mu - nu), axis=1) / Vmax, 1e-10,
                      note="App E: supplying the true mean leaves (pi_hat - pi)(mu - nu)")
            REC.ident("b2_gate_anchor_only", ["prop:decomp"], rb["errors"][f"{tag}.gate_anchor_only"],
                      np.linalg.norm(og - o, axis=1) / Vmax, 1e-10)
        # b4_confirm.analyze: Gaussian estimate, linear term, true amplification
        r4 = b4_confirm.analyze(tt(Q), tt(K), tt(V), beta, N, L, geom, f"S68-b4-{rep}")
        for frac in b4_confirm.FRACS:
            tag = f"f{frac:.6f}"
            m = r4["scalars"][f"{tag}.m"]
            Hm = hmask(m); O = ~Hm
            T = Bq["pa"][O].sum()
            qh = Bq["pa"][O] / T
            wbar = qh @ Bq["W"][O]
            SO = ((Bq["W"][O] - wbar) * qh[:, None]).T @ (Bq["W"][O] - wbar)
            Ahat = Bq["U"] @ wbar + 0.5 * np.einsum("id,de,ie->i", Bq["U"], SO - J, Bq["U"])
            delta = lse(np.log(qh)[None] + Bq["X"][:, O], axis=1)
            REC.ident("b4_amp_gauss_is_eq_amp_gauss", ["eq:amp-gauss"], r4["vectors"][f"{tag}.amp_gauss"], Ahat, 1e-10)
            REC.ident("b4_amp_lin_is_xbar", ["eq:amp-gauss", "prop:bounded"], r4["vectors"][f"{tag}.amp_lin"],
                      beta * (I["Q"] - I["Q"][0]) @ (qh @ I["K"][O] - Bq["kbar"]), 1e-10)
            REC.ident("b4_amp_true_is_A", ["eq:amp-app"], r4["vectors"][f"{tag}.amp_true"], delta - logM, 1e-10)
            REC.ident("b4_tail_mass_T", ["eq:amp-app"], r4["scalars"][f"{tag}.tail_mass"], T, 1e-12)
    # V_max = 0 through h2lab (d = 8, all values zero): error 0 and no NaN anywhere
    K = rng.normal(size=(48, 8)); Q = rng.normal(size=(48, 8))
    rz = h2lab.analyze_window(tt(Q), tt(K), tt(np.zeros((48, 8))), 1 / math.sqrt(8), 40, 8, geom_identity(8), "S68-vz")
    errs = np.concatenate([np.ravel(e) for e in rz["errors"].values()])
    finite = all(np.all(np.isfinite(np.asarray(x, float))) for x in list(rz["vectors"].values())
                 + [np.asarray(v, float) for v in rz["scalars"].values()])
    REC.ident("h2lab_vmax_zero_error_zero", ["eq:normbound-vmax", "app:derivations scope"], errs, np.zeros_like(errs), 0.0,
              note="all values 0: every h2lab error is exactly 0 (denominator clamped at 1e-30)")
    REC.flag("h2lab_vmax_zero_no_nan", ["eq:normbound-vmax"], finite and np.all(np.isfinite(errs)),
             note="no NaN/inf in any h2lab error, scalar or vector")


# ----------------------------------------------------------------------------- group 4
def dense64(q, k, v, scale):
    """[H,N,d] float64 exact causal attention."""
    Hq, N, _ = q.shape
    out = np.zeros_like(q)
    mask = np.triu(np.ones((N, N), bool), 1)
    for h in range(Hq):
        S = scale * q[h] @ k[h].T
        S[mask] = -np.inf
        S -= S.max(1, keepdims=True)
        w = np.exp(S)
        out[h] = (w @ v[h]) / w.sum(1, keepdims=True)
    return out


def ref_gate64(q, k, v, scale, block, frac, remainder="mean", order_override=None):
    """Float64 reference of the representation in the anchor_gate docstring / App H: first block and a
    final partial block dense; a full block at s>0 keeps min(s, max(1, round(f s))) exact keys by anchor
    mass, plus one virtual key log S0 + c_i with value S1/S0 (none if T = 0). Returns (out, sets, T)."""
    Hq, N, d = q.shape
    out = np.zeros_like(q)
    sets, tails = {}, {}
    for h in range(Hq):
        for s in range(0, N, block):
            Lb = min(block, N - s)
            qb = q[h, s:s + Lb]
            if s == 0 or Lb < block:
                S = scale * qb @ k[h, :s + Lb].T
                S[np.arange(Lb)[:, None] + s < np.arange(s + Lb)[None, :]] = -np.inf
                S -= S.max(1, keepdims=True)
                w = np.exp(S)
                out[h, s:s + Lb] = (w @ v[h, :s + Lb]) / w.sum(1, keepdims=True)
                continue
            m = min(s, max(1, int(round(frac * s))))
            sa = scale * k[h, :s] @ qb[0]
            ls = lse(sa)
            pa = np.exp(sa - ls)
            Hs = np.argsort(-pa, kind="stable")[:m]
            Hm = np.zeros(s, bool); Hm[Hs] = True
            T = float(pa[~Hm].sum()) if m < s else 0.0
            sets[(h, s)] = frozenset(Hs.tolist()); tails[(h, s)] = T
            kbar = pa @ k[h, :s]
            cc = scale * (qb - qb[0]) @ kbar
            lH = scale * qb @ k[h, :s][Hm].T
            lC = np.where(np.tril(np.ones((Lb, Lb), bool)), scale * qb @ k[h, s:s + Lb].T, -np.inf)
            parts, vals = [lH, lC], [v[h, :s][Hm], v[h, s:s + Lb]]
            if remainder == "mean" and T > 0:
                parts.append((ls + math.log(T) + cc)[:, None])
                vals.append(((pa[~Hm] @ v[h, :s][~Hm]) / T)[None])
            lg = np.concatenate(parts, 1)
            lg -= lg.max(1, keepdims=True)
            w = np.exp(lg)
            out[h, s:s + Lb] = (w @ np.concatenate(vals, 0)) / w.sum(1, keepdims=True)
    return out, sets, tails


def row_rel(a, b):
    num = np.linalg.norm(a - b, axis=-1)
    den = np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    return num / den


def expected_cost(N, Hq, d, block, frac, remainder="mean", n_anchor=1):
    """Cost ledger as documented in the anchor_gate docstring (every block counted once)."""
    summ = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    c, dense_blocks = 0.0, 0
    for s in range(0, N, block):
        Lb = min(block, N - s)
        if s == 0 or Lb < block:
            c += Lb * s + Lb * (Lb + 1) / 2.0
            dense_blocks += 1
        else:
            m = min(s, max(1, int(round(frac * s))))
            c += s * (n_anchor + summ) + block * m + block * (block + 1) / 2.0
    return Hq * c, Hq * dense_blocks


def group4_gate(G):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 4)
    Hq, d, block, frac = 2, 16, 32, 1 / 8
    scale = d ** -0.5

    def cfg(**kw):
        c = dict(G.CONFIG)
        c.update(block=block, selector="fixed", level=frac, remainder="mean", log_reference=False,
                 head_chunk=None, elem_budget=4.0e7, predictor=None, anchors=[0], report_rows=None)
        c.update(kw)
        return c

    def run(q, k, v, **kw):
        o, st = G.gate_layer(torch.as_tensor(q, dtype=torch.float32), torch.as_tensor(k, dtype=torch.float32),
                             torch.as_tensor(v, dtype=torch.float32), scale, cfg(**kw))
        return o.double().numpy(), st

    # N = 0: rejected
    try:
        G.gate_layer(torch.zeros(Hq, 0, d), torch.zeros(Hq, 0, d), torch.zeros(Hq, 0, d), scale, cfg())
        raised = False
    except ValueError:
        raised = True
    REC.flag("gate_N0_rejected", ["app:derivations scope", "app:protocol"], raised,
             note="gate_layer raises ValueError for an empty sequence")

    # N in {1, 31, 33, 63, 65}: outputs vs float64 reference, cost ledger
    defects = []
    for N in (1, 31, 33, 63, 65):
        q = rng.normal(size=(Hq, N, d)).astype(np.float32).astype(float)
        k = rng.normal(size=(Hq, N, d)).astype(np.float32).astype(float)
        v = rng.normal(size=(Hq, N, d)).astype(np.float32).astype(float)
        o32, st = run(q, k, v)
        ref, _, _ = ref_gate64(q, k, v, scale, block, frac)
        rel = row_rel(o32, ref)
        REC.ineq("gate_boundary_N_outputs_vs_float64", ["app:protocol"], rel.max(), 1e-5, 0.0,
                 note="per-row relative error of fp32 gate_layer vs the float64 reference representation")
        REC.info("gate_boundary_N_outputs_vs_float64", **{f"N{N}_max_rel": float(rel.max())})
        if N == 65:
            dz = row_rel(o32, dense64(q, k, v, scale))
            REC.info("gate_boundary_N_outputs_vs_float64", N65_gated_rows_vs_dense_max_rel=float(dz[:, 32:64].max()),
                     N65_dense_rows_vs_dense_max_rel=float(np.concatenate([dz[:, :32], dz[:, 64:]], 1).max()))
        ec, edb = expected_cost(N, Hq, d, block, frac)
        exact = Hq * N * (N + 1) / 2.0
        name = "gate_cost_ledger_N_lt_32" if N < 32 else "gate_cost_ledger_N_ge_32"
        ok = abs(st["cost_pairs"] - ec) < 1e-6 and st["forced_dense_blocks"] == edb \
            and abs(st["exact_pairs"] - exact) < 1e-9
        REC.flag(name, ["app:protocol", "app:cost_ledger key-pair account"], ok,
                 note="cost_pairs and forced_dense_blocks vs the documented ledger (each block counted once)",
                 **{f"N{N}": dict(cost_frac=st["cost_frac"], expected_cost_frac=round(ec / exact, 5),
                                  forced_dense_blocks=st["forced_dense_blocks"], expected_forced_dense_blocks=edb)})
        if not ok:
            defects.append(dict(N=N, cost_frac=st["cost_frac"], expected_cost_frac=round(ec / exact, 5),
                                forced_dense_blocks=st["forced_dense_blocks"], expected_forced_dense_blocks=edb))
    if defects and REC.tests["gate_cost_ledger_N_lt_32"]["n_violations"] and \
            not REC.tests["gate_cost_ledger_N_ge_32"]["n_violations"]:
        REC.known("gate_cost_ledger_N_lt_32", dict(
            id="gate_layer_N_lt_32_double_billing", test="gate_cost_ledger_N_lt_32",
            gate_module=G.__name__, where="anchor_gate.py:142-155",
            what="For N < block the single block is both the start-0 block and the final partial block; it is "
                 "computed twice (same output) and billed twice: cost_frac 2.0 and forced_dense_blocks 2*Hq.",
            observed=defects, impact="Outputs are correct. Paper numbers are unaffected: every end-to-end "
            "input has N >= 4194 tokens and every operator-level window is a full block.", fix_owner="S15"))

    # values all equal -> every row returns that value (mean and drop, fixed and tail selectors)
    N = 96
    q = rng.normal(size=(Hq, N, d)); k = rng.normal(size=(Hq, N, d))
    cv = rng.normal(size=d)
    v = np.broadcast_to(cv, (Hq, N, d)).copy()
    for kw in (dict(remainder="mean"), dict(remainder="drop"), dict(selector="tail", level=0.05)):
        o32, _ = run(q, k, v, **kw)
        REC.ineq("gate_equal_values_return_value", ["app:derivations scope"],
                 np.abs(o32 - cv).max(), 1e-6 * max(1.0, np.abs(cv).max()), 0.0)
    # values all zero -> output 0, eps_del 0, no NaN
    o32, st = run(q, k, np.zeros((Hq, N, d)), log_reference=True, deliver_dtype=torch.bfloat16)
    REC.flag("gate_zero_values_eps_del_zero", ["app:derivations scope", "eq:normbound-vmax"],
             bool(np.all(o32 == 0) and all(x == 0 for x in st["eps_del"]) and st["verify_rel"] == 0
                  and all(math.isfinite(x) for x in st["eps_del"])),
             note="V = 0: output 0, eps_del 0 for every head, verify_rel 0, no NaN",
             eps_del=st["eps_del"], verify_rel=st["verify_rel"])

    # tied duplicate keys: output does not depend on which tied key is chosen when the values agree
    Nt = 64
    e1 = np.zeros(d); e1[0] = 1.0
    kh = rng.normal(size=(32, d)) * 0.3
    kh[:, 0] = -np.abs(kh[:, 0]) - 0.2
    kA = e1 * 1.0 + np.r_[0.0, rng.normal(size=d - 1) * 0.1]
    kB = e1 * 0.6 + np.r_[0.0, rng.normal(size=d - 1) * 0.1]
    grpA, grpB = [3, 17], [5, 9, 26]
    kh[grpA] = kA; kh[grpB] = kB
    vh = rng.normal(size=(32, d))
    vh[grpA] = rng.normal(size=d); vh[grpB] = rng.normal(size=d)
    qx = rng.normal(size=(Nt, d)); qx[32] = 3.0 * e1
    kx = np.concatenate([kh, rng.normal(size=(32, d))], 0)
    vx = np.concatenate([vh, rng.normal(size=(32, d))], 0)
    perm = np.r_[np.arange(31, -1, -1), np.arange(32, 64)]
    variants = {}
    for tag, vv in (("equal_values", vx), ("different_values", None)):
        if vv is None:
            vv = vx.copy()
            vv[grpB] = rng.normal(size=(3, d))
        a, _ = run(qx[None], kx[None], vv[None])
        b, _ = run(qx[perm][None], kx[perm][None], vv[perm][None])
        variants[tag] = float(np.abs(a[0, 32:] - b[0, 32:]).max())
        if tag == "equal_values":
            ref, sets, _ = ref_gate64(qx[None], kx[None], vx[None], scale, block, frac)
            REC.ineq("gate_ties_order_invariance", ["app:protocol"], variants[tag], 1e-6, 0.0,
                     note="duplicate keys with equal values tied at the top-m boundary (2 of 3 tied keys "
                          "chosen): gated rows unchanged when the history order is reversed")
            REC.ineq("gate_ties_vs_float64", ["app:protocol"], row_rel(a[0, 32:], ref[0, 32:]).max(), 1e-5, 0.0)
            REC.info("gate_ties_order_invariance", exact_set_float64=sorted(sets[(0, 32)]),
                     tied_group=grpB, top_group=grpA, m=4)
    REC.info("gate_ties_order_invariance", max_diff_equal_values=variants["equal_values"],
             max_diff_when_tied_values_differ=variants["different_values"],
             reading="nonzero second number: the tie-break order changes the selected key; with equal values "
                     "it has no effect on the output")

    # grouped-query attention: two query heads of one KV group, frac = 1/8
    Ng = 128
    k1 = rng.normal(size=(1, Ng, d)); v1 = rng.normal(size=(1, Ng, d))
    kr = torch.as_tensor(k1).repeat_interleave(2, dim=0).numpy()
    vr = torch.as_tensor(v1).repeat_interleave(2, dim=0).numpy()
    qg = rng.normal(size=(2, Ng, d)) * 1.5
    both, _ = run(qg, kr, vr)
    dev = max(float(np.abs(both[h] - run(qg[h:h + 1], kr[h:h + 1], vr[h:h + 1])[0][0]).max()) for h in range(2))
    ref, sets, _ = ref_gate64(qg, kr, vr, scale, block, frac)
    differ = [s for s in range(block, Ng, block) if sets[(0, s)] != sets[(1, s)]]
    REC.ineq("gate_gqa_per_head_equals_single_head_call", ["app:protocol"], dev, 1e-6, 0.0,
             note="KV repeated with repeat_interleave; each query head equals a single-head gate_layer call")
    REC.flag("gate_gqa_heads_select_different_sets", ["app:protocol"], len(differ) > 0,
             note="top-m sets of the two heads (recomputed from p_a in float64) differ",
             blocks_with_different_sets=differ, n_gated_blocks=len(range(block, Ng, block)))
    REC.ineq("gate_gqa_vs_float64", ["app:protocol"], row_rel(both, ref).max(), 1e-5, 0.0)

    # App H budget rule min(s_b, max(1, round(f s_b))) and m >= s_b exact
    _, st = run(qg, kr, vr)
    ms = [min(s, max(1, int(round(frac * s)))) for s in range(block, Ng, block)]
    REC.ident("gate_budget_rule_m_mean", ["app:protocol"], st["m_mean"], float(np.mean(ms)), 1e-6,
              note="fixed selector: m_b = min(s_b, max(1, round(f s_b)))")
    o15, _ = run(qg, kr, vr, level=1.5)
    REC.ineq("gate_budget_above_history_is_exact", ["app:protocol", "app:derivations scope"],
             row_rel(o15, dense64(qg, kr, vr, scale)).max(), 1e-5, 0.0,
             note="off-grid f = 1.5: m = min(s_b, round(1.5 s_b)) = s_b, S0 = 0, exact attention")

    # tail mass below float32 resolution: tail_at clips T at 0 (record only)
    kt_ = rng.normal(size=(64, d)) * 0.5
    kt_[:32, 0] = rng.uniform(-0.1, 0.1, size=32)
    kt_[0] = 10.0 * e1
    qt_ = rng.normal(size=(64, d))
    qt_[32] = 10.0 * e1
    vt_ = rng.normal(size=(64, d))
    o32, st = run(qt_[None], kt_[None], vt_[None], selector="fixed", level=frac)
    ref, _, tails = ref_gate64(qt_[None], kt_[None], vt_[None], scale, block, frac)
    dz = dense64(qt_[None], kt_[None], vt_[None], scale)
    sa = scale * kt_[:32] @ qt_[32]
    pa = np.exp(sa - lse(sa))
    Hs = np.argsort(-pa, kind="stable")[:4]
    Om = np.ones(32, bool); Om[Hs] = False
    lh = scale * qt_[33:64] @ kt_[:32].T
    ph = np.exp(lh - lse(lh, axis=1)[:, None])
    pi_hist = ph[:, Om].sum(1)
    REC.flag("gate_tail_below_fp32_resolution_record", ["app:protocol"],
             bool(np.all(np.isfinite(o32))), kind="record",
             note="record only: fp32 T = 1 - prefix sum is clipped to 0 and the remainder is dropped",
             T_float64=tails[(0, 32)], T_fp32_tail_mean=st["tail_mean"],
             max_rel_diff_fp32_vs_float64_representation=float(row_rel(o32[0, 32:64], ref[0, 32:64]).max()),
             max_pi_hist_float64_rows=float(pi_hist.max()),
             max_rel_err_vs_dense=float(row_rel(o32[0, 32:64], dz[0, 32:64]).max()),
             reading="the truncation itself changes outputs by about T; the large error vs dense comes from the "
                     "remainder the representation cannot see (pi_hist), not from float32")


# ----------------------------------------------------------------------------- group 5
def group5_spearman():
    x, y = [0, 0, 1], [0, 1, 0]
    try:
        import rankstats
        REC.ident("spearman_rankstats_average_ranks", ["app:remainder_details"], rankstats.spearman(x, y), -0.5, 1e-12,
                  note="rankstats (S07) uses average ranks: rho((0,0,1),(0,1,0)) = -0.5")
    except ImportError:
        REC.flag("spearman_rankstats_average_ranks", ["app:remainder_details"], False, note="rankstats not found")
    obs = {}
    for mod in ("b0_aggregate", "b1_aggregate", "b2_aggregate", "b4_aggregate"):
        obs[mod] = importlib.import_module(mod).spearman(x, y)
    bad = {k: v for k, v in obs.items() if abs(v + 0.5) > 1e-12}
    REC.flag("spearman_archived_aggregates_ties", ["app:remainder_details"], not bad,
             note="archived b0/b1/b2/b4_aggregate.spearman on x=(0,0,1), y=(0,1,0); standard value -0.5",
             observed=obs)
    if bad:
        REC.known("spearman_archived_aggregates_ties", dict(
            id="archived_spearman_argsort_ties", test="spearman_archived_aggregates_ties",
            where="code/anchor/b{0,1,2,4}_aggregate.py spearman (argsort().argsort())",
            what="tied values get distinct order-dependent ranks: +0.5 instead of -0.5 on the probe",
            observed=obs, impact="S07 re-ran the aggregates with average ranks: the paper's cited correlations are "
            "unchanged; columns with many ties (b0 needed_table, b1 T4) move by up to .025",
            fix_owner="none (archived scripts stay frozen; new scripts import rankstats)"))


# ----------------------------------------------------------------------------- coverage
DELEGATED = {"eq:app_cost_ours": "delegated to S09: code/tools/cost_ledger.py + code/tools/tests_cost_ledger.py "
                                 "(results/round1/S09/cost_ledger.json); the key-pair ledger of gate_layer is "
                                 "checked here in gate_cost_ledger_*",
             "prop:cost": "delegated to S30/S46 (added by S52 to close the coverage gap left when S46 landed App G): "
                          "code/tools/tests_cost_propE.py (brute-force count == closed form, roofline JSON, draft "
                          "text) and code/round1/S46/check_app_g.py (landed App G text == results/efficiency/roofline.json)"}


def coverage(tex_path):
    labels = []
    if os.path.isfile(tex_path):
        labels = re.findall(r"\\label\{((?:eq|prop):[^}]*)\}", open(tex_path, encoding="utf-8").read())
    labels = list(dict.fromkeys(labels + ["prop:decomp"]))
    cov, missing = {}, []
    tests = REC.results()
    for lab in labels:
        names = [t["name"] for t in tests if lab in t["labels"]]
        if names:
            cov[lab] = names
        elif lab in DELEGATED:
            cov[lab] = DELEGATED[lab]
        else:
            missing.append(lab)
    return dict(tex=tex_path, labels=labels, map=cov, missing=missing, pending=[],
                remarks={"rem:rankm": [t["name"] for t in tests if "rem:rankm" in t["labels"]]})


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="unit_tests.json path (default: do not write)")
    ap.add_argument("--gate-module", default="anchor_gate")
    ap.add_argument("--tex", default=os.path.normpath(os.path.join(REAL, "..", "..", "tex", "appendix.tex")))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "2") or 2))
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    timing = {}
    t = time.time(); group1_counterexamples(); timing["group1"] = round(time.time() - t, 1)
    t = time.time(); g2 = group2_random(rng); timing["group2"] = round(time.time() - t, 1)
    t = time.time(); group3_geometry(np.random.default_rng(SEED + 3)); timing["group3"] = round(time.time() - t, 1)
    G = importlib.import_module(args.gate_module)
    t = time.time(); group4_gate(G); timing["group4"] = round(time.time() - t, 1)
    t = time.time(); group5_spearman(); timing["group5"] = round(time.time() - t, 1)
    cov = coverage(args.tex)
    if cov["missing"]:
        REC.flag("coverage_every_label_tested_or_delegated", ["coverage"], False, missing=cov["missing"])
    else:
        REC.flag("coverage_every_label_tested_or_delegated", ["coverage"], True, n_labels=len(cov["labels"]))
    tests = REC.results()
    n_fail = sum(1 for x in tests if not x["pass"] and not x["known_defect"])
    n_known = sum(1 for x in tests if not x["pass"] and x["known_defect"])
    summary = dict(n_tests=len(tests), n_pass=sum(1 for x in tests if x["pass"]), n_fail=n_fail,
                   n_known_defect=n_known, all_pass=n_fail == 0, seconds=round(time.time() - t0, 1),
                   group_seconds=timing, random_instances=g2)
    for x in tests:
        st = "PASS" if x["pass"] else ("KNOWN" if x["known_defect"] else "FAIL")
        tol = "-" if x["tol"] is None else f"{x['tol']:.0e}"
        md = "-" if x["max_dev"] is None else f"{x['max_dev']:.3e}"
        print(f"{st:5s} {x['name']:52s} n={x['n_checked']:<7d} max_dev={md} tol={tol}")
    print(f"\n{summary['n_pass']}/{summary['n_tests']} passed, {n_known} known defect(s), {n_fail} failure(s); "
          f"coverage missing: {cov['missing']}; {summary['seconds']} s")
    if args.out:
        rep = dict(step="S68", script="code/anchor/tests_theory_identities.py", gate_module=args.gate_module,
                   seed=SEED, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                   conventions=dict(identity_dev="|a-b| / max(1,|b|)",
                                    inequality="violation if lhs - rhs > tol * max(1,|rhs|); max_dev = max(lhs - rhs)",
                                    precision="float64 except group 4 (gate_layer is fp32-only; float64 reference written here)"),
                   summary=summary, known_defects=REC.known_defects, coverage=cov, tests=tests)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
            f.write("\n")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
