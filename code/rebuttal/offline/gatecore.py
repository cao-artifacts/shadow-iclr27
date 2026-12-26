"""gatecore: the sorted-prefix gate outputs of code/round1/S27/b6_budget_scaling.py (archived, unchanged), shared by
qrow_budget.py and fastcfg.py.

gate_outputs() is copied from b6_budget_scaling.gate_outputs line for line, with two changes that do not change the
mathematics: (1) the four anchor rows are an argument (anchor_rows), so blocks of any length can use the scaled rule
of common.anchor_rows; (2) the per-query ('own') selector gathers the sorted values chunk by chunk (at most
CHUNK keys at a time) instead of materialising an [L, m_max, d] tensor, so the grid can run up to m = N on 16K
(and 128K) histories. tests_offline.py checks both against the archived function and against the direct masked
softmax of h2lab (float64).

With E_ij = exp(l_ij - M_i) and A_j = exp(s_a(j) - s_max), for the m top keys of a selector,
    o_hat_i(m) = [sum_{r<m} E_i,(r) v_(r) + g_i (sum_{r>=m} A_(r) v_(r)) + cur_num_i]
                 / [sum_{r<m} E_i,(r) + g_i sum_{r>=m} A_(r) + cur_den_i],   g_i = exp(s_max + c_i - M_i)
(zero-order remainder; drop omits the g_i terms). Run in float64: the tail sums are total minus prefix.
"""
from __future__ import annotations

import torch

SELECTORS = ("first", "max4", "own")
CHUNK = 2048


def _prefix_at(weights_sorted, vals_sorted, grid):
    """b6_budget_scaling._prefix_at (shared order)."""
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


def _prefix_rows_chunked(weights_sorted, order, vals, grid, chunk=CHUNK):
    """b6_budget_scaling._prefix_rows with vals_gathered = vals[order] built chunk by chunk.
    weights_sorted [L, K], order [L, K] (history indices), vals [nh, d] -> num [G, L, d], den [G, L]."""
    nums, dens = [], []
    L, d = weights_sorted.shape[0], vals.shape[1]
    acc_n = torch.zeros(L, d, dtype=vals.dtype, device=vals.device)
    acc_d = torch.zeros(L, dtype=weights_sorted.dtype, device=weights_sorted.device)
    prev = 0
    for m in grid:
        lo = prev
        while lo < m:
            hi = min(m, lo + chunk)
            w = weights_sorted[:, lo:hi]
            acc_n = acc_n + torch.einsum("lk,lkd->ld", w, vals[order[:, lo:hi]])
            acc_d = acc_d + w.sum(dim=-1)
            lo = hi
        nums.append(acc_n)
        dens.append(acc_d)
        prev = m
    return torch.stack(nums), torch.stack(dens)


def selector_scores(qw, kh, scale, wa, sel, anchor_rows):
    if sel == "first":
        return wa
    if sel == "max4":
        score = wa.clone()
        for ai in anchor_rows:
            if ai == 0:
                continue
            score = torch.maximum(score, torch.softmax(scale * (kh @ qw[ai]), dim=0))
        return score
    raise ValueError(sel)


def gate_outputs(qw, kh, vh, kc, vc, lh, lc, scale, grid, selectors=SELECTORS, anchor_rows=(0, 10, 21, 31),
                 chunk=CHUNK):
    """All gate outputs on the grid (sorted budgets, each <= nh): dict (selector, remainder) -> o_hat [G, L, d],
    and info with the anchor quantities and the selectors' orders (as b6_budget_scaling.gate_outputs)."""
    L, d = qw.shape
    nh = kh.shape[0]
    grid = [int(m) for m in grid]
    if grid != sorted(grid) or (grid and (grid[0] < 1 or grid[-1] > nh)):
        raise ValueError("grid must be sorted with 1 <= m <= N")
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    c = scale * ((qw - a) @ kbar)
    smax = sa.max()
    M = torch.maximum(torch.maximum(lh.max(dim=1).values, lc.max(dim=1).values), smax + c)
    E = torch.exp(lh - M[:, None])
    Ec = torch.exp(lc - M[:, None])
    A = torch.exp(sa - smax)
    g = torch.exp(smax + c - M)
    cur_num = Ec @ vc
    cur_den = Ec.sum(dim=1)
    totA_num = A @ vh
    totA_den = A.sum()
    out, info = {}, dict(wa=wa, sa=sa, c=c, kbar=kbar)
    G = len(grid)
    mK = grid[-1] if grid else 0
    for sel in selectors:
        if sel == "own":
            order = torch.argsort(lh, dim=1, descending=True, stable=True)[:, :mK]
            Es = torch.gather(E, 1, order)
            As = A[order]
            eN, eD = _prefix_rows_chunked(Es, order, vh, grid, chunk)
            aN, aD = _prefix_rows_chunked(As, order, vh, grid, chunk)
            remN = totA_num[None, None, :] - aN
            remD = totA_den - aD
            info["order_own"] = order
        else:
            score = selector_scores(qw, kh, scale, wa, sel, anchor_rows)
            order_full = torch.argsort(score, descending=True, stable=True)
            order = order_full[:mK]
            Es = E[:, order]
            Vs = vh[order]
            eN, eD = _prefix_at(Es, Vs, grid)
            aN, aD = _prefix_at(A[order], Vs, grid)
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


def block_inputs(q, k, v, scale, start, length):
    """Dense quantities of one block exactly as capsweep Ctx.dense / b4_confirm (ref, Vmax denominator)."""
    import h2lab
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=q.device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop]
    return dict(qw=qw, kh=kh, vh=vh, kc=kc, vc=vc, lh=lh, lc=lc, ref=ref, p_ref=p_ref,
                vmax=vmax, denom=torch.clamp(vmax, min=1e-30), nh=kh.shape[0])
