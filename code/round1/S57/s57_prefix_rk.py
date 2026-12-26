"""s57_prefix_rk: operator-level check of the end-to-end ResKV-style port of S57 (prefix-fit clusters) against S47's
per-block ResKV-style rows, on the Q/K/V captures (capsweep analyzer; round-1 plan step S57).

Why: S47 measured the ResKV-style remainder with k-means refitted per block on O (S72 11.5, "scratch"); that
construction costs at least as much as exact attention, so the end-to-end arm of anchor_gate_r3b uses the prefix-fit
variant (S72 11.5 / 11.11): per head, blocks starting at or before F = 2048 refit on their own history, later blocks use
the centres of the fit on the first 2048 keys (keys >= 2048 assigned to the nearest centre), and the cluster
statistics of O are running sums minus the H members.  This analyzer measures what that change costs in operator error,
window by window, with the S47 setting (one 32-query window, history = the keys before it, beta = 1/sqrt(d), fp32).

Cells (selector 4-anchor, rows 0/10/21/31; m = max(1, round(f N)), f in {1/128, 1/16, 1/4}):
  a4.<tag>.zo         zero-order remainder (= S47 a4.<tag>.zo, regression)
  a4.<tag>.rk16off    ResKV-style scratch, r = 16, gate off (= S47 a4.<tag>.rk16off, regression)
  a4.<tag>.rkp16off   prefix fit (anchor_gate_r3b.cluster_fits / cluster_assign), r = 16, gate off
  a4.<tag>.rkp16      prefix fit, r = 16, gate on (tau = .25, alpha = 12)
  a4.<tag>.rkp4off    prefix fit, r = 4, gate off
The entries are evaluated with b6_baselines.reskv_logits / combine_multi (S47's code); only the clusters differ.
Scalars: history, regime (0 = refit on [0, N), 1 = frozen fit F), <tag>.rkp16.nonempty.

Usage (test split, both windows, as S47):
  python3 code/anchor/capsweep.py sweep --analyzer s57_prefix_rk=code/round1/S57/s57_prefix_rk.py:analyze \
      --split test --windows quarter,late --threads 8 --workers 4 --progress 40 --resume \
      --out results/round1/S57/prefix_rk
"""
from __future__ import annotations

import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "code", "round1", "S72"), os.path.join(REPO, "code", "tools"),
           os.path.join(REPO, "code", "main_campaign", "code"), os.path.join(REPO, "code", "anchor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import anchor_gate_r3b as g  # noqa: E402
import b6_baselines as bb  # noqa: E402

FRACS = (1 / 128, 1 / 16, 1 / 4)
FIT = 2048                   # anchor_gate_r3b CONFIG["cluster_fit"] default; the capture windows start at multiples of 32
ITERS = 4


def prefix_assign(kh, r):
    """Assignment of the history keys [0, N) under the prefix-fit rule (block grid offset 0, block 32)."""
    N = kh.shape[0]
    F = g.cluster_fit_F(0, 32, FIT)
    if N <= F:
        a, _ = g.cluster_fits(kh[None], [N], r, ITERS)
        return a[0, 0, :N], 0
    a, C = g.cluster_fits(kh[None], [F], r, ITERS)
    rest = g.cluster_assign(kh[None, F:], C[:, 0])[0]
    return torch.cat([a[0, 0, :F], rest]), 1


def cluster_entries(qw, kh, vh, assign_O, O, r, beta, Z, gate):
    """Entries of the clusters of O (float64 sums): (logits L x r, values r x d_v) via S47's reskv_logits."""
    dt = qw.dtype
    cnt = torch.bincount(assign_O, minlength=r)
    ks = torch.zeros(r, kh.shape[1], dtype=torch.float64).index_add_(0, assign_O, kh[O].double())
    vs = torch.zeros(r, vh.shape[1], dtype=torch.float64).index_add_(0, assign_O, vh[O].double())
    c = cnt.clamp_min(1).to(torch.float64).unsqueeze(-1)
    C, vbar = (ks / c).to(dt), (vs / c).to(dt)
    return bb.reskv_logits(qw, beta, C, cnt, Z, gate), vbar, int((cnt > 0).sum())


def analyze(ctx):
    Dn = ctx.dense()
    qw, kh, vh, lh, lc, vc = (Dn[x] for x in ("qw", "kh", "vh", "lh", "lc", "vc"))
    N, beta = Dn["nh"], ctx.scale
    t0 = bb._Tilt(qw[0], kh, qw, beta)
    score4 = t0.w.clone()
    for pos in bb.ANCHORS4[1:]:
        score4 = torch.maximum(score4, torch.softmax(lh[pos], dim=0))
    order = torch.argsort(score4, descending=True, stable=True)
    pa16, regime = prefix_assign(kh, 16)
    pa4, _ = prefix_assign(kh, 4)
    errors, scalars = {}, {"history": N, "regime": regime}
    for f in FRACS:
        tag = f"f{f:.6f}"
        m = max(1, int(round(f * N)))
        H, O = order[:m], order[m:]
        lg = torch.cat([lh[:, H], lc], dim=1)
        M = lg.max(dim=1).values
        E = torch.exp(lg - M[:, None])
        num = E @ torch.cat([vh[H], vc])
        Z = E.sum(dim=1)
        # zero-order (tilt at q_0)
        w = t0.w.double()
        T = float(w[O].sum())
        if T > 0:
            mu = ((t0.w[:, None] * vh).double()[O].sum(0) / T).to(qw.dtype)
            out = bb.combine(M, num, Z, t0.lse + math.log(T) + t0.c_full, mu[None, :].expand(qw.shape[0], -1))
        else:
            out = bb.combine(M, num, Z)
        errors[f"a4.{tag}.zo"] = ctx.err(out)
        if O.numel() == 0:
            for rem in ("rk16off", "rkp16off", "rkp16", "rkp4off"):
                errors[f"a4.{tag}.{rem}"] = ctx.err(bb.combine(M, num, Z))
            continue
        # S47 scratch (k-means on O, initial centres = the r top-score keys of O)
        Ko, Vo = kh[O], vh[O]
        C, counts, vbar = bb.reskv_clusters(Ko, Vo, Ko[:min(16, O.numel())])
        errors[f"a4.{tag}.rk16off"] = ctx.err(bb.combine_multi(M, num, Z, bb.reskv_logits(qw, beta, C, counts, Z, False), vbar))
        # prefix fit (anchor_gate_r3b rule)
        for rem, pa, r, gate in (("rkp16off", pa16, 16, False), ("rkp16", pa16, 16, True), ("rkp4off", pa4, 4, False)):
            lgE, vE, ne = cluster_entries(qw, kh, vh, pa[O], O, r, beta, Z, gate)
            errors[f"a4.{tag}.{rem}"] = ctx.err(bb.combine_multi(M, num, Z, lgE, vE))
            if rem == "rkp16off":
                scalars[f"{tag}.rkp16.nonempty"] = ne
    return dict(errors=errors, scalars=scalars, vectors={})
