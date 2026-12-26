"""b6_budget_scaling: capsweep analyzer for plan step S27 (exact budget needed for a fixed operator error).

Registered with code/anchor/capsweep.py:

    python3 code/anchor/capsweep.py sweep --analyzer b6=b6_budget_scaling:analyze --split all \
        --dtype float64 --windows start=1024,start=2048,start=4096,start=8192,start=12288,start=16320,start=16352 \
        --out results/round1/S27/sweep

For one (unit, 32-query block starting at history length N) it evaluates the gate only (no bases, no
eigendecompositions) on the budget grid of N:

  budgets    m in {16, 32, ..., 4096} U {round(f N): f = 1/128 ... 1/4}, restricted to m < N
  selectors  first  top-m by the block-first anchor's weight p_a        (b4 gate.anchor_mass)
             max4   top-m by max_a p_a over anchor rows {0,10,21,31}    (e2e @a4, anchor_gate.py)
             own    each query's own top-m logits                        (per-query top-k reference)
  remainders zero   zero-order tilted mean: logit s_a(j) + scale (q_i - q_a).kbar for every j outside H
                    (tilt from the block-first anchor; b4 'anchor_only' = e2e 'mean')
             drop   keys outside H are dropped
  metrics    l2v = ||o_hat_i - o_i|| / Vmax_i (b4), rel = ||o_hat_i - o_i|| / ||o_i||

Instead of one masked softmax per (selector, m) the outputs for all m of a selector come from one sorted
prefix pass: with E_ij = exp(l_ij - M_i) and A_j = exp(s_a(j) - s_max),
    o_hat_i(m) = [sum_{r<m} E_i,(r) v_(r) + g_i (sum_{r>=m} A_(r) v_(r)) + cur_num_i]
                 / [sum_{r<m} E_i,(r) + g_i sum_{r>=m} A_(r) + cur_den_i],   g_i = exp(s_max + c_i - M_i),
which is algebraically the masked softmax of h2lab/b4 (checked to 1e-12 in float64 by
tests_b6_budget_scaling.py). Run it with --dtype float64: the tail sums are total minus prefix.

Window rules (S27 spec): synthetic tasks use every scaling window (all filler: asserted to hold no
question row) and the question block [16352, 16384); LongBench windows need N <= N_item - 64.

Everything goes into the summary row's `scalars` (compact lists over the m grid); `errors` is empty so
that capsweep does not expand hundreds of keys into err_mean/err_median/... fields.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

try:
    import capsweep
    SkipWindow = capsweep.SkipWindow
except Exception:  # pragma: no cover - unit tests import without the driver
    class SkipWindow(Exception):
        pass

REPO = Path(__file__).resolve().parents[3]
N_GRID = (1024, 2048, 4096, 8192, 12288, 16320)
Q_BLOCK_START = 16352
M_ABS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
ANCHORS4 = (0, 10, 21, 31)
SELECTORS = ("first", "max4", "own")
REMAINDERS = ("zero", "drop")
LOG_GRID_POINTS = 64
SYNTH = ("fwe", "niah", "vt")
RUN_OF = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
SIG = 7  # significant digits kept in the summary rows


def m_grid(n_hist):
    """Budget grid of a block with n_hist history keys (sorted, m < n_hist)."""
    ms = set(M_ABS) | {max(1, int(round(f * n_hist))) for f in FRACS}
    return sorted(m for m in ms if m < n_hist)


def frac_m(n_hist, f):
    return max(1, int(round(f * n_hist)))


def log_grid(n_hist, points=LOG_GRID_POINTS):
    """64 ranks log-spaced from 1 to n_hist (rounded; duplicates kept so every window has 64)."""
    return np.clip(np.round(np.geomspace(1, n_hist, points)).astype(np.int64), 1, n_hist)


@lru_cache(maxsize=None)
def question_starts(model):
    path = REPO / "data" / "wl" / RUN_OF[model] / "meta.json"
    with open(path) as fh:
        return {r["seq_id"]: int(r["question_start"]) for r in json.load(fh)}


def _r(x):
    x = np.asarray(x, dtype=np.float64)
    return [float(f"{v:.{SIG}g}") for v in x.ravel()]


def classify_window(model, task, seq_index, n_seq, start, length):
    """-> (kind, question_start or None); raises SkipWindow for windows outside the S27 rules."""
    if task.startswith("lb_"):
        if start not in N_GRID:
            raise SkipWindow("lb_not_scaling_window")
        if start > n_seq - 64:
            raise SkipWindow("lb_N_gt_Nitem_minus_64")
        return "lb", None
    if task not in SYNTH:
        raise SkipWindow(f"unknown_task_{task}")
    qs = question_starts(model)[f"{task}_{seq_index}"]
    if start == Q_BLOCK_START:
        if not (start < qs < start + length == n_seq):
            raise AssertionError(f"question block {task}_{seq_index}: qs={qs}, start={start}, n={n_seq}")
        return "question", qs
    if start not in N_GRID:
        raise SkipWindow("not_scaling_window")
    if start + length > qs:
        raise AssertionError(f"filler window {task}_{seq_index} start={start} overlaps question rows (qs={qs})")
    return "filler", None


def _prefix_at(weights_sorted, vals_sorted, grid):
    """Shared order. weights_sorted [L, K] (or [K]), vals_sorted [K, d]; returns prefix sums at every grid
    point m (sum over the first m sorted keys): num [G, L, d] (or [G, d]), den [G, L] (or [G])."""
    nums, dens = [], []
    acc_n = None
    acc_d = None
    prev = 0
    for m in grid:
        w = weights_sorted[..., prev:m]
        n_chunk = w @ vals_sorted[prev:m]
        d_chunk = w.sum(dim=-1)
        acc_n = n_chunk if acc_n is None else acc_n + n_chunk
        acc_d = d_chunk if acc_d is None else acc_d + d_chunk
        nums.append(acc_n)
        dens.append(acc_d)
        prev = m
    return torch.stack(nums), torch.stack(dens)


def _prefix_rows(weights_sorted, vals_gathered, grid):
    """Per-row order. weights_sorted [L, K], vals_gathered [L, K, d] -> num [G, L, d], den [G, L]."""
    nums, dens = [], []
    acc_n = acc_d = None
    prev = 0
    for m in grid:
        w = weights_sorted[:, prev:m]
        n_chunk = torch.einsum("lk,lkd->ld", w, vals_gathered[:, prev:m])
        d_chunk = w.sum(dim=-1)
        acc_n = n_chunk if acc_n is None else acc_n + n_chunk
        acc_d = d_chunk if acc_d is None else acc_d + d_chunk
        nums.append(acc_n)
        dens.append(acc_d)
        prev = m
    return torch.stack(nums), torch.stack(dens)


def gate_outputs(qw, kh, vh, kc, vc, lh, lc, scale, grid, selectors=SELECTORS, anchors4=ANCHORS4):
    """All gate outputs on the grid. Returns dict (selector, remainder) -> o_hat [G, L, d], plus
    per-selector sorted orders and anchor quantities for the diagnostics."""
    L, d = qw.shape
    nh = kh.shape[0]
    a = qw[0]
    sa = scale * (kh @ a)                                   # [nh]
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    c = scale * ((qw - a) @ kbar)                           # [L]
    smax = sa.max()
    # shared per-row stabiliser: every exact logit and every zero-order logit is <= M_i
    M = torch.maximum(torch.maximum(lh.max(dim=1).values, lc.max(dim=1).values), smax + c)
    E = torch.exp(lh - M[:, None])                          # [L, nh]
    Ec = torch.exp(lc - M[:, None])                         # [L, L] (-inf -> 0)
    A = torch.exp(sa - smax)                                # [nh]
    g = torch.exp(smax + c - M)                             # [L]
    cur_num = Ec @ vc
    cur_den = Ec.sum(dim=1)
    totA_num = A @ vh                                       # [d]
    totA_den = A.sum()
    out, info = {}, dict(wa=wa, sa=sa, c=c, kbar=kbar)
    G = len(grid)
    mK = grid[-1] if grid else 0
    for sel in selectors:
        if sel == "own":
            order = torch.argsort(lh, dim=1, descending=True, stable=True)[:, :mK]     # [L, mK]
            Es = torch.gather(E, 1, order)
            As = A[order]                                                              # [L, mK]
            Vg = vh[order]                                                             # [L, mK, d]
            eN, eD = _prefix_rows(Es, Vg, grid)                                        # [G, L, d], [G, L]
            aN, aD = _prefix_rows(As, Vg, grid)
            remN = totA_num[None, None, :] - aN                                        # [G, L, d]
            remD = totA_den - aD                                                       # [G, L]
            info["order_own"] = order
        else:
            if sel == "first":
                score = wa
            elif sel == "max4":
                score = wa.clone()
                for ai in anchors4:
                    if ai == 0:
                        continue
                    score = torch.maximum(score, torch.softmax(scale * (kh @ qw[ai]), dim=0))
            else:
                raise ValueError(sel)
            order_full = torch.argsort(score, descending=True, stable=True)
            order = order_full[:mK]
            Es = E[:, order]                                                           # [L, mK]
            Vs = vh[order]                                                             # [mK, d]
            eN, eD = _prefix_at(Es, Vs, grid)                                          # [G, L, d], [G, L]
            aN, aD = _prefix_at(A[order], Vs, grid)                                    # [G, d], [G]
            remN = (totA_num[None, :] - aN)[:, None, :].expand(G, L, d)
            remD = (totA_den - aD)[:, None].expand(G, L)
            info[f"order_{sel}"] = order_full
        num_drop = eN + cur_num[None]
        den_drop = eD + cur_den[None]
        out[(sel, "drop")] = num_drop / den_drop[..., None]
        num_zero = num_drop + g[None, :, None] * remN
        den_zero = den_drop + g[None, :] * remD
        out[(sel, "zero")] = num_zero / den_zero[..., None]
    return out, info


def analyze(ctx):
    kind, qs = classify_window(ctx.model, ctx.task, ctx.seq_index, ctx.info["n"], ctx.start, ctx.length)
    dn = ctx.dense()
    qw, kh, vh, kc, vc, lh, lc = (dn[k] for k in ("qw", "kh", "vh", "kc", "vc", "lh", "lc"))
    ref, p_ref, denom = dn["ref"], dn["p_ref"], dn["denom"]
    nh = int(dn["nh"])
    if nh != ctx.start:
        raise AssertionError("history length != window start")
    grid = m_grid(nh)
    outs, info = gate_outputs(qw, kh, vh, kc, vc, lh, lc, ctx.scale, grid)
    onorm = torch.linalg.norm(ref, dim=1)
    L = qw.shape[0]
    qrows = None
    if kind == "question":
        qrows = torch.arange(qs - ctx.start, L)
    sc = dict(kind=kind, N=nh, n_seq=int(ctx.info["n"]), m=list(grid),
              vmax_mean=float(denom.mean()), onorm_mean=float(onorm.mean()),
              onorm_min=float(onorm.min()), ref_mass_history=float(p_ref[:, :nh].sum(dim=1).mean()))
    if qrows is not None:
        sc.update(question_start=int(qs), n_qrows=int(len(qrows)), onorm_q_mean=float(onorm[qrows].mean()),
                  vmax_q_mean=float(denom[qrows].mean()))
    for (sel, rem), o in outs.items():
        diff = torch.linalg.norm(o - ref[None], dim=2)                                  # [G, L]
        l2v = diff / denom[None]
        rel = diff / onorm.clamp_min(1e-30)[None]
        key = f"{sel}.{rem}"
        sc[f"err.{key}.l2v"] = _r(l2v.mean(dim=1).cpu().numpy())
        sc[f"err.{key}.rel"] = _r(rel.mean(dim=1).cpu().numpy())
        if qrows is not None:
            sc[f"err.{key}.l2v_q"] = _r(l2v[:, qrows].mean(dim=1).cpu().numpy())
            sc[f"err.{key}.rel_q"] = _r(rel[:, qrows].mean(dim=1).cpu().numpy())
    # anchor tail masses and true outside shares on the m grid
    wa = info["wa"]
    ph = p_ref[:, :nh]
    hist_mass = ph.sum(dim=1).clamp_min(1e-300)
    gidx = torch.as_tensor(grid, dtype=torch.long) - 1
    for sel in ("first", "max4"):
        order = info[f"order_{sel}"]
        cw = torch.cumsum(wa[order], dim=0)
        sc[f"T.{sel}"] = _r((1.0 - cw[gidx]).clamp_min(0).cpu().numpy())
        cp = torch.cumsum(ph[:, order], dim=1)                                          # [L, nh]
        share = (1.0 - cp[:, gidx] / hist_mass[:, None]).clamp_min(0)                   # [L, G]
        sc[f"share.{sel}"] = _r(share.mean(dim=0).cpu().numpy())
        if qrows is not None:
            sc[f"share_q.{sel}"] = _r(share[qrows].mean(dim=0).cpu().numpy())
    ps = torch.sort(ph, dim=1, descending=True).values
    cps = torch.cumsum(ps, dim=1)
    share_own = (1.0 - cps[:, gidx] / hist_mass[:, None]).clamp_min(0)
    sc["share.own"] = _r(share_own.mean(dim=0).cpu().numpy())
    if qrows is not None:
        sc["share_q.own"] = _r(share_own[qrows].mean(dim=0).cpu().numpy())
    # 64-point log grid of ranks for S44: T_N(r), p_(r), true outside share
    r = log_grid(nh)
    ridx = torch.as_tensor(r - 1, dtype=torch.long)
    order_f = info["order_first"]
    wsorted = wa[order_f]
    cw = torch.cumsum(wsorted, dim=0)
    cwu = torch.cumsum(wa[info["order_max4"]], dim=0)
    cpf = torch.cumsum(ph[:, order_f], dim=1)
    sc["lg.r"] = [int(x) for x in r]
    sc["lg.T_first"] = _r((1.0 - cw[ridx]).clamp_min(0).cpu().numpy())
    sc["lg.T_max4"] = _r((1.0 - cwu[ridx]).clamp_min(0).cpu().numpy())
    sc["lg.p_first"] = _r(wsorted[ridx].cpu().numpy())
    sc["lg.share_first"] = _r((1.0 - cpf[:, ridx] / hist_mass[:, None]).clamp_min(0).mean(dim=0).cpu().numpy())
    sc["ess"] = float(1.0 / (wa * wa).sum())
    return dict(errors={}, scalars=sc, vectors={})
