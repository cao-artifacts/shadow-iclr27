"""b6_center: operator-level remainder-centering ablation (round-1 plan step S24), a capsweep analyzer.

For every capture window (32 queries, anchor = first query of the window, history = all keys before it) and
every exact-set size m = max(1, round(f N)), f in {1/128, 1/64, 1/32, 1/16, 1/8, 1/4}, with H = the top-m keys of
the anchor weights p_a and O = the rest of the history, the analyzer evaluates:

  single anchor (prefix a1.f<frac>.)
    drop          (1)  H exact, O dropped                               [b4 gate.anchor_mass.*.drop]
    kbar          (2)  zero-order remainder, factor centred at the full-history tilted mean k-bar
                        [b4 gate.anchor_mass.*.anchor_only: the regression baseline]
    kbarO         (3)  zero-order remainder, factor centred at the remainder mean k-bar_O = sum_O q^(j) k_j
    kbarO_m1      (4)  (3) + first-order KV moment M1 = sum_O q^(j) (k_j - k-bar_O) v_j^T  (value mu1 = mu^ + beta dq^T M1)
    kbarO_g2      (5a) (3) + Gaussian mass factor 0.5 beta^2 dq^T Sigma_O dq in the remainder logit, zero-order value
    kbarO_m1_g2   (5b) (5a) with the first-order value mu1                           (diagnostic)
    c8r_m1, c8r_m1_g2  (6) compact: M1 and Sigma_O projected on 8 whitened directions, restricted basis
                        B8(J_H) of the paper (top 1/128 keys of p_a, full-history centre; = b4 restricted_f128 basis)
    c8g_m1, c8g_m1_g2  (6) same on the frozen global basis (data/geometry_compact.npz global_basis[:, :8])
    drop_kp       (1) at the key-pair equal-cost size  m_kp  = m + round(129 N / 8192)            (capped at N)
    drop_mac      (1) at the tight-MAC equal-cost size m_mac = m + round((257 N - 129 m + 8224) / 8192) (capped at N)
                        (eq:app_cost_ours minus the same-n_a drop arm: k-bar dN + states (d_v+1)(N-m) + tilt 32d
                         + merge 32(d_v+1) = 257N - 129m + 8224 MACs at d = d_v = 128; one exact key = 64d = 8192 MACs)
  four anchors (prefix a4.f<frac>., f in {1/16, 1/4}), selection as code/anchor/anchor_gate.py with anchors
  (0, 10, 21, 31): score = elementwise max of the four anchor softmaxes, H = top m of the score, the remainder
  tilt, k-bar, S0, S1 and k-bar_O always use the block-first anchor (position 0):
    drop, kbar, kbarO, kbarO_m1, drop_kp, drop_mac

Every variant is an L2/Vmax error array (errors). For drop, kbar, kbarO, drop_kp, drop_mac (both selectors) the
vectors also hold three more per-row measures: <key>.rel = ||o^-o|| / ||o||, <key>.vrms = ||o^-o|| /
sqrt(mean_{j<=i} ||v_j||^2) (unweighted over the legal prefix) and <key>.abs = ||o^-o||. Diagnostics per single-
anchor budget: a1.f*.xbar (mean omitted interaction beta dq^T (k-bar_O - k-bar)), a1.f*.rho (log-mass error of the
k-bar_O centre, rho_i = log E_q^ exp(x_ij - x-bar_i) >= 0 by Jensen), a1.f*.delta = rho + xbar (log-mass error of
the k-bar centre). Scalars include m, m_kp, m_mac, the tail mass T and, for the synthetic tasks' late windows, the
first question row (q_row0 = question_start - window start, from data/wl/<run>/meta.json).

All variants, (1) and (2) included, are evaluated in the aggregated form (exact part + one remainder key); the
regression of (1)/(2) against results/b4_test and results/b4_dev2 (b4 per-key form) validates it. The reference
implementation with direct per-budget formulas is b6_center_v1.py (tests_b6_center.py compares the two).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

import h2lab

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
FRACS_A4 = (1 / 16, 1 / 4)
ANCHORS4 = (0, 10, 21, 31)
REPO = Path(__file__).resolve().parents[3]
WL_RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
SYNTHETIC = ("niah", "vt", "fwe")
_META = {}


def m_keypair(m, n):
    """Exact-set size of a drop arm with the key-pair cost of the zero-order arm at m (anchor_gate.py:17-23,302-304)."""
    return int(min(n, m + round(129 * n / 8192)))


def m_mac(m, n):
    """Exact-set size of a drop arm with the eq:app_cost_ours MAC cost of the zero-order arm at m (same n_a)."""
    return int(min(n, m + round((257 * n - 129 * m + 8224) / 8192)))


def question_meta(model):
    if model not in _META:
        path = REPO / "data" / "wl" / WL_RUNS[model] / "meta.json"
        _META[model] = {r["seq_id"]: (int(r["question_start"]), int(r["seq_len"])) for r in json.load(open(path))}
    return _META[model]


def _combine(M, num, Z, extra=None, val=None):
    """Softmax over (exact part summarized by row max M, numerator num, normalizer Z) plus one extra key."""
    if extra is None:
        return num / Z[:, None]
    M2 = torch.maximum(M, extra)
    a, b = torch.exp(M - M2), torch.exp(extra - M2)
    return (num * a[:, None] + b[:, None] * val) / (Z * a + b)[:, None]


def _exact_part(lh, idxH, lc, vh, vc):
    logits = torch.cat([lh[:, idxH], lc], dim=1)
    vals = torch.cat([vh[idxH], vc], dim=0)
    M = logits.max(dim=1).values
    P = torch.exp(logits - M[:, None])
    return M, P @ vals, P.sum(dim=1)


def analyze(ctx):
    """One pass over the history sorted by anchor weight; see the module docstring for the variants.

    H_f is the first m_f keys of a stable descending sort of p_a (identical to torch.topk except, possibly, among
    exactly tied weights). The remainder sets are nested, O_{1/4} c O_{1/8} c ... c O_{1/128}, so the remainder sums
    (mass, key and value means, M1, Sigma_O and their 8-dim projections) are accumulated segment by segment from the
    tail, with keys centred at the full-history mean k-bar; the moments about k-bar_O follow from
    M1 = A/T - delta mu^T and Sigma_O = B/T - delta delta^T with delta = k-bar_O - k-bar. Every variant is evaluated in
    the aggregated form: the exact part over H_f and the in-block causal keys, plus one remainder key."""
    D = ctx.dense()
    qw, kh, vh, lh, lc, ref = (D[x] for x in ("qw", "kh", "vh", "lh", "lc", "ref"))
    vc = D["vc"]
    nh, L, dt, dev = D["nh"], ctx.length, ctx.dtype, ctx.device
    beta = ctx.scale
    a = qw[0]
    dq = qw - a
    sa = beta * (kh @ a)                     # as b4_confirm
    wa = torch.softmax(sa, dim=0)
    lse = torch.logsumexp(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    c_full = beta * (dq @ kbar)

    ref_norm = torch.linalg.norm(ref, dim=1).clamp_min(1e-30)
    vn2 = (ctx.v[: ctx.stop] ** 2).sum(dim=1)
    vrms_den = torch.sqrt(torch.cumsum(vn2, dim=0)[ctx.start: ctx.stop]
                          / torch.arange(ctx.start + 1, ctx.stop + 1, device=dev, dtype=dt)).clamp_min(1e-30)
    errors, vectors, scalars = {}, {}, {"history": nh}

    def record(key, out, full_metrics):
        diff = torch.linalg.norm(out - ref, dim=1)
        errors[key] = (diff / D["denom"]).double().cpu().numpy()
        if full_metrics:
            vectors[key + ".rel"] = (diff / ref_norm).double().cpu().numpy()
            vectors[key + ".vrms"] = (diff / vrms_den).double().cpu().numpy()
            vectors[key + ".abs"] = diff.double().cpu().numpy()

    def exact(idx):
        return _exact_part(lh, idx, lc, vh, vc)

    order = torch.argsort(wa, descending=True, stable=True)

    # compact bases (6): restricted basis of the paper (top 1/128 keys of p_a, full-history centre, = b4
    # restricted_f128) and the frozen global basis; whitened coordinates as in b4_confirm
    root = torch.as_tensor(ctx.geom["root"], device=dev, dtype=dt)
    invroot = torch.as_tensor(ctx.geom["invroot"], device=dev, dtype=dt)
    top = order[: max(1, int(round(nh / 128)))]
    kt = kc_[top]
    j_top = beta ** 2 * root @ ((kt * wa[top][:, None]).T @ kt) @ root
    ev, evec = torch.linalg.eigh(((j_top + j_top.T) / 2).double())
    b_restr = evec[:, torch.argsort(ev, descending=True)][:, :8].to(dt)
    b_glob = torch.as_tensor(ctx.geom["global_basis"], device=dev, dtype=dt)[:, :8]
    sb = math.sqrt(beta)
    proj = torch.cat([sb * (root @ b_restr), sb * (root @ b_glob)], dim=1)          # d x 16
    cq = {"c8r": sb * (dq @ invroot @ b_restr), "c8g": sb * (dq @ invroot @ b_glob)}  # 32 x 8 each

    def tail_sums(ordr, ms, full):
        """Cumulative remainder sums over ordr[m:] for every m in ms (keys centred at k-bar, weights p_a)."""
        out, acc, prev = {}, None, nh
        for m in sorted(set(ms), reverse=True):
            seg = ordr[m:prev]
            prev = m
            w = wa[seg]
            kcs, vs = kc_[seg], vh[seg]
            W = kcs * w[:, None]
            part = dict(T=w.sum(), Sk=W.sum(dim=0), Sv=w @ vs, A=W.T @ vs)
            if full:
                part["B"] = W.T @ kcs
                z = kcs @ proj
                wz = z * w[:, None]
                part["Zv"] = wz.T @ vs
                part["Zz"] = wz.T @ z
            acc = part if acc is None else {k: acc[k] + part[k] for k in acc}
            out[m] = acc
        return out

    def remainder(sums):
        T = sums["T"]
        delta = sums["Sk"] / T                    # k-bar_O - k-bar
        mu = sums["Sv"] / T
        return T, delta, mu, sums["A"] / T - torch.outer(delta, mu), lse + torch.log(T)

    # ---------------- single anchor
    ms = {f: max(1, int(round(f * nh))) for f in FRACS}
    tails = tail_sums(order, list(ms.values()), True)
    for frac in FRACS:
        tag = f"a1.f{frac:.6f}"
        m = ms[frac]
        mkp, mmac = m_keypair(m, nh), m_mac(m, nh)
        T, delta, mu_v, M1, logS0 = remainder(tails[m])
        mu = mu_v[None, :].expand(L, -1)
        xbar = beta * (dq @ delta)
        c_O = c_full + xbar
        M, num, Z = exact(order[:m])
        record(f"{tag}.drop", _combine(M, num, Z), True)
        record(f"{tag}.kbar", _combine(M, num, Z, logS0 + c_full, mu), True)
        record(f"{tag}.kbarO", _combine(M, num, Z, logS0 + c_O, mu), True)
        Sig = tails[m]["B"] / T - torch.outer(delta, delta)
        mu1 = mu_v[None, :] + beta * (dq @ M1)
        quad = 0.5 * beta ** 2 * ((dq @ Sig) * dq).sum(dim=1)
        record(f"{tag}.kbarO_m1", _combine(M, num, Z, logS0 + c_O, mu1), False)
        record(f"{tag}.kbarO_g2", _combine(M, num, Z, logS0 + c_O + quad, mu), False)
        record(f"{tag}.kbarO_m1_g2", _combine(M, num, Z, logS0 + c_O + quad, mu1), False)
        pz = delta @ proj
        Zv = tails[m]["Zv"] / T - torch.outer(pz, mu_v)
        Zz = tails[m]["Zz"] / T - torch.outer(pz, pz)
        for i, ctag in enumerate(("c8r", "c8g")):
            sl = slice(8 * i, 8 * i + 8)
            c8 = cq[ctag]
            mu1_8 = mu_v[None, :] + c8 @ Zv[sl]
            quad8 = 0.5 * ((c8 @ Zz[sl, sl]) * c8).sum(dim=1)
            record(f"{tag}.{ctag}_m1", _combine(M, num, Z, logS0 + c_O, mu1_8), False)
            record(f"{tag}.{ctag}_m1_g2", _combine(M, num, Z, logS0 + c_O + quad8, mu1_8), False)
        # diagnostics: rho_i = log E_q^ exp(x_ij - xbar_i) = log sum_O e^{l_ij} - log S0 - c_O_i  (>= 0, Jensen)
        Omask = torch.ones(nh, dtype=torch.bool, device=dev)
        Omask[order[:m]] = False
        rho = torch.logsumexp(torch.where(Omask[None, :], lh, torch.full_like(lh, float("-inf"))), dim=1) - logS0 - c_O
        vectors[f"{tag}.rho"] = rho.double().cpu().numpy()
        vectors[f"{tag}.xbar"] = xbar.double().cpu().numpy()
        vectors[f"{tag}.delta"] = (rho + xbar).double().cpu().numpy()
        # equal-cost drop arms
        record(f"{tag}.drop_kp", _combine(*exact(order[:mkp])), True)
        record(f"{tag}.drop_mac", _combine(*exact(order[:mmac])), True)
        scalars.update({f"{tag}.m": m, f"{tag}.m_kp": mkp, f"{tag}.m_mac": mmac, f"{tag}.tail_mass": float(T)})

    # ---------------- four anchors (anchor_gate.py selection), remainder tilted by the block-first anchor
    if L > max(ANCHORS4):
        score = wa.clone()
        for pos in ANCHORS4[1:]:
            score = torch.maximum(score, torch.softmax(lh[pos], dim=0))
        order4 = torch.argsort(score, descending=True, stable=True)
        ms4 = {f: max(1, int(round(f * nh))) for f in FRACS_A4}
        tails4 = tail_sums(order4, list(ms4.values()), False)
        rank1 = torch.empty(nh, dtype=torch.long, device=dev)
        rank1[order] = torch.arange(nh, device=dev)
        for frac in FRACS_A4:
            tag = f"a4.f{frac:.6f}"
            m = ms4[frac]
            mkp, mmac = m_keypair(m, nh), m_mac(m, nh)
            T, delta, mu_v, M1, logS0 = remainder(tails4[m])
            mu = mu_v[None, :].expand(L, -1)
            c_O = c_full + beta * (dq @ delta)
            M, num, Z = exact(order4[:m])
            record(f"{tag}.drop", _combine(M, num, Z), True)
            record(f"{tag}.kbar", _combine(M, num, Z, logS0 + c_full, mu), True)
            record(f"{tag}.kbarO", _combine(M, num, Z, logS0 + c_O, mu), True)
            record(f"{tag}.kbarO_m1", _combine(M, num, Z, logS0 + c_O, mu_v[None, :] + beta * (dq @ M1)), False)
            record(f"{tag}.drop_kp", _combine(*exact(order4[:mkp])), True)
            record(f"{tag}.drop_mac", _combine(*exact(order4[:mmac])), True)
            scalars.update({f"{tag}.m": m, f"{tag}.m_kp": mkp, f"{tag}.m_mac": mmac, f"{tag}.tail_mass": float(T),
                            f"{tag}.overlap_a1": float((rank1[order4[:m]] < m).sum()) / m})

    # question rows of the synthetic tasks (late window only)
    task, window = ctx.info["task"], ctx.info["window"]
    if task in SYNTHETIC and window == "late":
        qs, seq_len = question_meta(ctx.info["model"])[f"{task}_{ctx.info['seq_index']}"]
        if seq_len == ctx.info["n"]:
            scalars["q_row0"] = int(min(max(qs - ctx.start, 0), L))
        else:
            scalars["q_row0_mismatch"] = [qs, seq_len, ctx.info["n"]]
    return dict(errors=errors, scalars=scalars, vectors=vectors)
