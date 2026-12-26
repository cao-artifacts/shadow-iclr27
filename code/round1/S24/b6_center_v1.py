"""b6_center_v1: REFERENCE implementation (direct formulas, one gather per budget) kept for tests_b6_center.py;
the sweep uses b6_center.py (same quantities, one sorted pass over the history). Original docstring:

b6_center: operator-level remainder-centering ablation (round-1 plan step S24), a capsweep analyzer.

For every capture window (32 queries, anchor = first query of the window, history = all keys before it) and
every exact-set size m = max(1, round(f N)), f in {1/128, 1/64, 1/32, 1/16, 1/8, 1/4}, with H = the top-m keys of
the anchor weights p_a and O = the rest of the history, the analyzer evaluates:

  single anchor (prefix a1.f<frac>.)
    drop          (1)  H exact, O dropped                               [b4 gate.anchor_mass.*.drop, same code path]
    kbar          (2)  zero-order remainder, factor centred at the full-history tilted mean k-bar
                        [b4 gate.anchor_mass.*.anchor_only, per-key form, same code path: the regression baseline]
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

Consistency check carried in every row: a1.f*.kbar_agg_maxdiff = max |err(kbar per-key form) - err(kbar as one
aggregated remainder key)|, which validates the aggregated form used for (3)-(6).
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
    D = ctx.dense()
    qw, kh, vh, kc, vc, lh, lc, ref = (D[x] for x in ("qw", "kh", "vh", "kc", "vc", "lh", "lc", "ref"))
    nh, L, dt, dev = D["nh"], ctx.length, ctx.dtype, ctx.device
    beta = ctx.scale
    ninf = torch.full_like(lh, float("-inf"))
    a = qw[0]
    dq = qw - a
    sa = beta * (kh @ a)                     # as b4_confirm
    wa = torch.softmax(sa, dim=0)
    lse = torch.logsumexp(sa, dim=0)
    kbar = wa @ kh
    c_full = beta * (dq @ kbar)
    base = sa[None, :] + beta * ((qw - a) @ kbar)[:, None]       # b4's anchor_only logits, bit for bit

    # per-row denominators of the four measures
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

    def drop_at(score, m):
        mask = h2lab.topk_mask(score, m)
        return h2lab.softmax_output(torch.where(mask[None, :], lh, ninf), lc, vh, vc)[0]

    # bases for the compact variant (6), whitened coordinates as in b4_confirm
    root = torch.as_tensor(ctx.geom["root"], device=dev, dtype=dt)
    invroot = torch.as_tensor(ctx.geom["invroot"], device=dev, dtype=dt)
    kc_ = kh - kbar
    m128 = max(1, int(round(nh / 128)))
    mask128 = h2lab.topk_mask(wa, m128)
    wtop = wa * mask128
    c_top = (kc_ * wtop[:, None]).T @ kc_
    j_top = beta ** 2 * root @ c_top @ root
    ev, evec = torch.linalg.eigh(((j_top + j_top.T) / 2).double())
    b_restr = evec[:, torch.argsort(ev, descending=True)][:, :8].to(dt)
    b_glob = torch.as_tensor(ctx.geom["global_basis"], device=dev, dtype=dt)[:, :8]
    sb = math.sqrt(beta)
    compact = {tag: (sb * (root @ B), sb * (dq @ invroot @ B)) for tag, B in (("c8r", b_restr), ("c8g", b_glob))}
    del kc_, c_top

    def remainder_stats(mask):
        idxO = (~mask).nonzero(as_tuple=True)[0]
        saO = sa[idxO]
        pO = wa[idxO]
        T = pO.sum()
        qh = pO / T
        kO, vO = kh[idxO], vh[idxO]
        return dict(idxO=idxO, saO=saO, T=T, qh=qh, kO=kO, vO=vO, kbarO=qh @ kO, mu=qh @ vO,
                    logS0=lse + torch.log(T))

    # ---------------- single anchor
    for frac in FRACS:
        tag = f"a1.f{frac:.6f}"
        m = max(1, int(round(frac * nh)))
        mkp, mmac = m_keypair(m, nh), m_mac(m, nh)
        mask = h2lab.topk_mask(wa, m)
        # (1) and (2) exactly as b4_confirm
        record(f"{tag}.drop", h2lab.softmax_output(torch.where(mask[None, :], lh, ninf), lc, vh, vc)[0], True)
        record(f"{tag}.kbar", h2lab.softmax_output(torch.where(mask[None, :], lh, base), lc, vh, vc)[0], True)
        R = remainder_stats(mask)
        M, num, Z = _exact_part(lh, mask.nonzero(as_tuple=True)[0], lc, vh, vc)
        c_O = beta * (dq @ R["kbarO"])
        mu = R["mu"][None, :].expand(L, -1)
        out_agg = _combine(M, num, Z, R["logS0"] + c_full, mu)
        err_agg = (torch.linalg.norm(out_agg - ref, dim=1) / D["denom"]).double().cpu().numpy()
        scalars[f"{tag}.kbar_agg_maxdiff"] = float(np.max(np.abs(err_agg - errors[f"{tag}.kbar"])))
        record(f"{tag}.kbarO", _combine(M, num, Z, R["logS0"] + c_O, mu), True)
        kcO = R["kO"] - R["kbarO"]
        W = kcO * R["qh"][:, None]
        M1 = W.T @ R["vO"]                      # d x d_v
        Sig = W.T @ kcO                         # d x d
        mu1 = R["mu"][None, :] + beta * (dq @ M1)
        quad = 0.5 * beta ** 2 * ((dq @ Sig) * dq).sum(dim=1)
        record(f"{tag}.kbarO_m1", _combine(M, num, Z, R["logS0"] + c_O, mu1), False)
        record(f"{tag}.kbarO_g2", _combine(M, num, Z, R["logS0"] + c_O + quad, mu), False)
        record(f"{tag}.kbarO_m1_g2", _combine(M, num, Z, R["logS0"] + c_O + quad, mu1), False)
        for ctag, (proj, c8) in compact.items():
            z8 = kcO @ proj                      # |O| x 8  (sqrt(beta) (k - kbar_O) R B)
            w8 = z8 * R["qh"][:, None]
            m1_8 = w8.T @ R["vO"]               # 8 x d_v
            s8 = w8.T @ z8                      # 8 x 8
            mu1_8 = R["mu"][None, :] + c8 @ m1_8
            quad8 = 0.5 * ((c8 @ s8) * c8).sum(dim=1)
            record(f"{tag}.{ctag}_m1", _combine(M, num, Z, R["logS0"] + c_O, mu1_8), False)
            record(f"{tag}.{ctag}_m1_g2", _combine(M, num, Z, R["logS0"] + c_O + quad8, mu1_8), False)
        del kcO, W, M1, Sig
        # diagnostics: x_ij = beta dq_i^T (k_j - kbar_O) on O
        x = lh[:, R["idxO"]] - R["saO"][None, :] - c_O[:, None]
        lse_O = torch.logsumexp(R["saO"], dim=0)
        rho = torch.logsumexp(R["saO"][None, :] + x, dim=1) - lse_O
        xbar = beta * (dq @ (R["kbarO"] - kbar))
        vectors[f"{tag}.rho"] = rho.double().cpu().numpy()
        vectors[f"{tag}.xbar"] = xbar.double().cpu().numpy()
        vectors[f"{tag}.delta"] = (rho + xbar).double().cpu().numpy()
        del x
        # equal-cost drop arms
        record(f"{tag}.drop_kp", drop_at(wa, mkp), True)
        record(f"{tag}.drop_mac", drop_at(wa, mmac), True)
        scalars.update({f"{tag}.m": m, f"{tag}.m_kp": mkp, f"{tag}.m_mac": mmac, f"{tag}.tail_mass": float(R["T"])})

    # ---------------- four anchors (anchor_gate.py selection), remainder tilted by the block-first anchor
    if L > max(ANCHORS4):
        score = wa.clone()
        for pos in ANCHORS4[1:]:
            score = torch.maximum(score, torch.softmax(lh[pos], dim=0))
        for frac in FRACS_A4:
            tag = f"a4.f{frac:.6f}"
            m = max(1, int(round(frac * nh)))
            mkp, mmac = m_keypair(m, nh), m_mac(m, nh)
            mask = h2lab.topk_mask(score, m)
            record(f"{tag}.drop", h2lab.softmax_output(torch.where(mask[None, :], lh, ninf), lc, vh, vc)[0], True)
            R = remainder_stats(mask)
            M, num, Z = _exact_part(lh, mask.nonzero(as_tuple=True)[0], lc, vh, vc)
            c_O = beta * (dq @ R["kbarO"])
            mu = R["mu"][None, :].expand(L, -1)
            record(f"{tag}.kbar", _combine(M, num, Z, R["logS0"] + c_full, mu), True)
            record(f"{tag}.kbarO", _combine(M, num, Z, R["logS0"] + c_O, mu), True)
            kcO = R["kO"] - R["kbarO"]
            M1 = (kcO * R["qh"][:, None]).T @ R["vO"]
            record(f"{tag}.kbarO_m1", _combine(M, num, Z, R["logS0"] + c_O, R["mu"][None, :] + beta * (dq @ M1)), False)
            del kcO, M1
            record(f"{tag}.drop_kp", drop_at(score, mkp), True)
            record(f"{tag}.drop_mac", drop_at(score, mmac), True)
            scalars.update({f"{tag}.m": m, f"{tag}.m_kp": mkp, f"{tag}.m_mac": mmac,
                            f"{tag}.tail_mass": float(R["T"]),
                            f"{tag}.overlap_a1": float((mask & h2lab.topk_mask(wa, m)).sum()) / m})

    # question rows of the synthetic tasks (late window only)
    task, window = ctx.info["task"], ctx.info["window"]
    if task in SYNTHETIC and window == "late":
        qs, seq_len = question_meta(ctx.info["model"])[f"{task}_{ctx.info['seq_index']}"]
        if seq_len == ctx.info["n"]:
            scalars["q_row0"] = int(min(max(qs - ctx.start, 0), L))
        else:
            scalars["q_row0_mismatch"] = [qs, seq_len, ctx.info["n"]]
    return dict(errors=errors, scalars=scalars, vectors=vectors)
