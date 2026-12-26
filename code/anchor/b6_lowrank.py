"""b6_lowrank: a few-direction low-rank remainder next to the exact set, and resource-matched comparisons of the
standalone P2 summary and the anchor gate (round-1 plan step S75), a capsweep analyzer.

Setting (as b4_confirm / b6_center): one capture window of L = 32 queries, anchor a = first query of the window,
history = all N keys before the window, the in-block causal keys are always exact. p_a = softmax(beta K a) is the
anchor tilt, k-bar = sum_j p_a(j) k_j the full-history tilted mean. Whitened coordinates as in b4_confirm:
vt_j = sqrt(beta) (k_j - k-bar) R, ut_i = sqrt(beta) (q_i - a) R^{-1}, so beta q_i.k_j = s_a(j) + beta (q_i - a).k-bar
+ ut_i.vt_j. For an orthonormal basis B (d x r) the few-direction interaction is t_ij = (ut_i B).(vt_j B) and the
P2 factor is g_ij = 1 + t_ij + t_ij^2 / 2 (> 0 for every t), i.e. the logit base + log1p(t + t^2/2) of b4_confirm.

Selectors (prefix a1 / a4)
  a1  H = the top m keys of p_a (stable descending sort; = torch.topk up to exact ties)
  a4  H = the top m keys of the elementwise max of the four anchor softmaxes at window rows (0, 10, 21, 31), as
      code/anchor/anchor_gate.py (@a4) and b6_center; the remainder tilt, k-bar and the P2 expansion always use the
      block-first anchor (row 0).
Budgets (tag): m = max(1, round(f N)) for f in {1/128, 1/16, 1/4} (tags f0.007812, f0.062500, f0.250000) and the
  absolute sizes m in {8, 16, 32, 64} (tags m8 ... m64; capped at N).
Remainders at every (selector, budget), error keys <sel>.<tag>.<rem> (per-row L2/Vmax):
  drop            H exact, the rest dropped
  zo              zero-order remainder (block state k-bar, tilted value mean, mass: d + d_v + 1 numbers)
                  [= b4 gate.anchor_mass.*.anchor_only for a1 at the fractional budgets]
  p2H.r<r>        P2 on the r leading directions of the exact set, basis B_r(J_H): eigenvectors of
                  J_H = beta^2 R C_H R, C_H = sum_{j in H} p_a(j) (k_j - k-bar)(k_j - k-bar)^T (the restricted basis of
                  the paper, here built from the exact set of the cell itself; = b4 restricted_f128 for a1 at 1/128),
                  applied to the keys outside H only; r in {1, 2, 4, 8}
  p2G.r<r>        the same with the first r columns of the frozen global basis (data/geometry_compact.npz)
  p2L.r<r>        the same with the full-history local basis (eigenvectors of the full-history J): reference only
                  [p2L.r8 = b4 gate.anchor_mass.*.local8_p2 for a1 at the fractional budgets]
Standalone P2 (no exact set; every history key through the P2 factor), error keys solo.<basis>.r<r>, basis
  L (full-history local, [solo.L.r8 = b4 local.r8.p2]) or G (frozen global), r in {1, 2, 4, 8}.

Resource-matched zero-order arms (scalars, window-mean error): for every P2 cell c, and every axis
  B     block storage in numbers: exact KV (d + d_v) m + remainder states (see cost_* below)
  MAC   tight MACs per block (code/tools/cost_ledger.py: gate_terms / operator_terms, extended to P2_r)
  MAC3  MAC + 3 d^3 for a per-block basis (forming J = beta R C R, 2 d^3, plus the eigensolver at unit constant, d^3;
        the O(d^3) terms that S09 lists separately and leaves out of its totals); only for bases H and L
  KP    key-pair equivalent: the key-pair account of anchor_gate.py for the zero-order gate at the same m plus the
        extra tight MACs of the few-direction term at 2d MACs per key pair
the exact-set size m' of the zero-order gate of the same selector (same number of anchor rows) with equal cost is
solved in closed form (solve_m) and the zero-order arm at m' is actually computed; scalar key
  eq<AXIS>.<sel>.<tag>.<basis>.r<r>          (gate cells: the matched arm uses selector <sel>)
  eq<AXIS>.<sel>.solo.<basis>.r<r>           (standalone cells matched with the <sel> gate)
m' is capped to [1, N]; at m' = N the zero-order gate is exact attention (its cost exceeds dense), and
solve_m reports the uncapped value so the aggregation can count capped windows.

Implementation: the exact parts of every needed m are prefix sums along the selector's order with a running row
maximum (online softmax, float64 accumulation; each exact part is scaled by its own maximum), remainder mass / value
sums of the zero-order arm are float64 suffix sums along the same order; the P2 sums of the m-independent bases (G, L) are accumulated from
the tail, those of the restricted basis are computed per cell. All variants are evaluated in the aggregated form
(exact part + one remainder key). tests_b6_lowrank.py (code/round1/S75) checks every variant against a direct
per-key implementation in float64, the explicit M_r-state form, the r = d identity-basis case and the cost
functions against cost_ledger / results/cost/cost_ledger.json.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
_TOOLS = str(REPO / "code" / "tools")
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)
import cost_ledger as cl  # noqa: E402

D = cl.D            # 128
DV = cl.DV          # 128
LBLK = cl.L         # 32 queries per block
FRACS = (1 / 128, 1 / 16, 1 / 4)
ABS_M = (8, 16, 32, 64)
RANKS = (1, 2, 4, 8)
ANCHORS4 = (0, 10, 21, 31)
SELECTORS = ("a1", "a4")
GATE_BASES = ("H", "G", "L")
SOLO_BASES = ("L", "G")
AXES = ("B", "MAC", "MAC3", "KP")
D3_TERMS = 3 * D ** 3           # 2 d^3 (J = beta R C R) + 1 * d^3 (eigensolver, unit constant)
EXP_FLOOR = -87.0               # CPU fp32 exp takes a slow scalar path below about -87.3 (see S74)


# ============================================================== budgets and cost ledger (closed forms)
def budget_tags():
    return [f"f{f:.6f}" for f in FRACS] + [f"m{m}" for m in ABS_M]


TAG_FRAC = {f"f{f:.6f}": f for f in FRACS}      # exact fractions (the 6-digit tag of 1/128 is not exact)


def budget_m(tag, n):
    """m = max(1, round(f n)) (b4_confirm / anchor_gate) for a fractional tag, min(M, n) for an absolute one."""
    if tag.startswith("f"):
        return max(1, int(round(TAG_FRAC[tag] * n)))
    return min(int(tag[1:]), n)


def n_anchor(sel):
    return 1 if sel == "a1" else len(ANCHORS4)


def cost_zo(N, m, n_a):
    """Zero-order gate (App. G, eq:app_cost_ours; key-pair account of anchor_gate.py)."""
    return dict(B=(D + DV) * m + D + DV + 1, MAC=cl.gate_block_macs(N, m, n_a, "mean"),
                KP=float(cl.keypair_block_pairs(N, m, n_a, "mean")))


def cost_drop(N, m, n_a):
    return dict(B=(D + DV) * m, MAC=cl.gate_block_macs(N, m, n_a, "drop"),
                KP=float(cl.keypair_block_pairs(N, m, n_a, "drop")))


def p2_extra_terms(N, m, r, basis):
    """Tight MACs that P2_r on the remainder (keys outside the m exact keys) adds to the zero-order gate, per block.
    The constant P2 feature is the zero-order state, so only M_r - 1 feature states are new."""
    Mr = cl.m_r(r)
    build = {"H": D * (D + 1) // 2 * m, "G": 0, "L": D * (D + 1) // 2 * N}[basis]
    return dict(basis_covariance=build, basis_projection=r * D * (N - m),
                feature_states=(Mr - 1) * (DV + 1) * (N - m),
                query_contraction=LBLK * (r * D + (Mr - 1) * (DV + 1)))


def cost_gate_p2(N, m, n_a, r, basis):
    """Gate (n_a anchor rows, m exact keys) + P2_r remainder on basis H (exact set), G (frozen global) or L
    (full-history local).  Storage: exact KV + zero-order state + (M_r - 1)(d_v + 1) feature states + the r x d basis
    when it is per block (H, L; the frozen global basis is per head and is not charged per block)."""
    zo = cost_zo(N, m, n_a)
    extra = sum(p2_extra_terms(N, m, r, basis).values())
    Mr = cl.m_r(r)
    B = zo["B"] + (Mr - 1) * (DV + 1) + (r * D if basis in ("H", "L") else 0)
    mac = zo["MAC"] + extra
    return dict(B=B, MAC=mac, MAC3=mac + (D3_TERMS if basis in ("H", "L") else 0), KP=zo["KP"] + extra / (2 * D))


def cost_solo(N, r, basis):
    """Standalone P2_r summary on every history key: cost_ledger.operator_terms("local_r8_p2", r=r) (S09's tab:operator
    row); the global basis drops the tilted-covariance term and the per-block basis storage."""
    t, st, _kv, _idx, _nc, _extra = cl.operator_terms("local_r8_p2", N, r=r)
    mac = sum(t.values())
    if basis == "G":
        mac -= t["tilted_covariance"]
        st -= r * D
    zo0 = cost_zo(N, 0, 1)
    return dict(B=st, MAC=mac, MAC3=mac + (D3_TERMS if basis == "L" else 0), KP=zo0["KP"] + (mac - zo0["MAC"]) / (2 * D))


def solve_m(axis, target, N, n_a):
    """Exact-set size m' of the zero-order gate (n_a anchor rows) whose cost on `axis` equals `target`.
    Returns (m' rounded and capped to [1, N], uncapped real solution)."""
    if axis == "B":
        raw = (target - (D + DV + 1)) / (D + DV)
    elif axis in ("MAC", "MAC3"):
        raw = (target - cl.gate_block_macs(N, 0, n_a, "mean")) / (2 * D * LBLK - DV - 1)
    elif axis == "KP":
        raw = (target - float(cl.keypair_block_pairs(N, 0, n_a, "mean"))) / LBLK
    else:
        raise KeyError(axis)
    return min(max(1, int(round(raw))), N), float(raw)


def cell_axes(basis):
    return ("B", "MAC", "MAC3", "KP") if basis in ("H", "L") else ("B", "MAC", "KP")


def cell_cost(N, cell):
    """cell = (sel, tag, basis, r) for a gate cell or ("solo", basis, r)."""
    if cell[0] == "solo":
        return cost_solo(N, cell[2], cell[1])
    sel, tag, basis, r = cell
    return cost_gate_p2(N, budget_m(tag, N), n_anchor(sel), r, basis)


def matched_cells():
    """Every (scalar key, cell, axis, selector of the matched zero-order arm), in a fixed order."""
    out = []
    for sel in SELECTORS:
        for tag in budget_tags():
            for basis in GATE_BASES:
                for r in RANKS:
                    for axis in cell_axes(basis):
                        out.append((f"eq{axis}.{sel}.{tag}.{basis}.r{r}", (sel, tag, basis, r), axis, sel))
        for basis in SOLO_BASES:
            for r in RANKS:
                for axis in cell_axes(basis):
                    out.append((f"eq{axis}.{sel}.solo.{basis}.r{r}", ("solo", basis, r), axis, sel))
    return out


def matched_m(N):
    """{scalar key: (m', raw)} for one window with N history keys."""
    res, cache = {}, {}
    for key, cell, axis, sel in matched_cells():
        if cell not in cache:
            cache[cell] = cell_cost(N, cell)
        res[key] = solve_m(axis, cache[cell][axis], N, n_anchor(sel))
    return res


# ============================================================== numerics
def _exp(z):
    """exp without the slow CPU path below -87 (terms < 1.6e-38 relative to the row max are set to 0)."""
    return torch.exp(torch.clamp(z, min=EXP_FLOOR)) * (z > EXP_FLOOR)


def combine(M, num, Z, extra=None, val=None):
    """Softmax output from an exact part (row max M, numerator num, normalizer Z, all scaled by exp(-M)) plus one
    remainder key with logit `extra` (per row) and value `val` (per row)."""
    if extra is None:
        return num / Z[:, None]
    M2 = torch.maximum(M, extra)
    a = torch.exp(M - M2)
    b = torch.exp(extra - M2)
    return (num * a[:, None] + b[:, None] * val) / (Z * a + b)[:, None]


def p2_weights(c8, z8, w, ranks=RANKS):
    """(len(ranks) L) x n matrix of w_j (1 + t_ij + t_ij^2 / 2), t = c[:, :r] z[:, :r]^T, stacked over r."""
    blocks = []
    for r in ranks:
        t = c8[:, :r] @ z8[:, :r].T
        blocks.append(w[None, :] * (1.0 + t + 0.5 * t * t))
    return torch.cat(blocks, dim=0)


def sorted_eigvecs(j, dtype):
    j = (j + j.T) / 2
    ev, evec = torch.linalg.eigh(j.double())
    return evec[:, torch.argsort(ev, descending=True)].to(dtype)


def restricted_basis(kc_, wa, idx, root, beta, dtype):
    """B(J_H): eigenvectors (descending) of beta^2 R C_H R, C_H = sum_{j in idx} p_a(j) (k_j - k-bar)(k_j - k-bar)^T."""
    kt = kc_[idx]
    return sorted_eigvecs(beta ** 2 * root @ ((kt * wa[idx][:, None]).T @ kt) @ root, dtype)


# ============================================================== analyzer
def analyze(ctx):
    Dn = ctx.dense()
    qw, kh, vh, lh, lc, vc, ref, denom = (Dn[x] for x in ("qw", "kh", "vh", "lh", "lc", "vc", "ref", "denom"))
    nh, L, dt, dev = Dn["nh"], ctx.length, ctx.dtype, ctx.device
    dv = vh.shape[1]
    beta = ctx.scale
    a = qw[0]
    dq = qw - a
    sa = beta * (kh @ a)                                # as b4_confirm
    wa = torch.softmax(sa, dim=0)
    lse = torch.logsumexp(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    c_full = beta * (dq @ kbar)                         # per-query shift of the zero-order logit
    root = torch.as_tensor(ctx.geom["root"], device=dev, dtype=dt)
    invroot = torch.as_tensor(ctx.geom["invroot"], device=dev, dtype=dt)
    vt = math.sqrt(beta) * kc_ @ root                   # as b4_confirm
    ut = math.sqrt(beta) * dq @ invroot
    ck = (kc_ * wa[:, None]).T @ kc_
    B_L = sorted_eigvecs(beta ** 2 * root @ ck @ root, dt)[:, :8]
    B_G = torch.as_tensor(ctx.geom["global_basis"], device=dev, dtype=dt)[:, :8]

    errors, scalars = {}, {"history": nh}

    def record(key, out):
        errors[key] = (torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()

    # causal part (always exact), scaled by its own row maximum
    M_c = lc.max(dim=1).values
    Ec = _exp(lc - M_c[:, None])
    num_c = Ec @ vc
    Z_c = Ec.sum(dim=1)
    causal64 = torch.cat([num_c, Z_c[:, None]], dim=1).double()
    V1 = torch.cat([vh, torch.ones(nh, 1, device=dev, dtype=dt)], dim=1)       # N x (d_v + 1)
    wv64 = (wa[:, None] * vh).double()
    w64 = wa.double()

    def p2_remainder(S, ri):
        """(extra logit, value) of the P2 remainder of rank block ri from sums S = G @ V1 (len(RANKS) L x (d_v+1))."""
        blk = S[ri * L:(ri + 1) * L]
        mass = blk[:, -1]
        ok = mass > 0
        extra = torch.where(ok, lse + c_full + torch.log(torch.where(ok, mass, torch.ones_like(mass))),
                            torch.full_like(mass, float("-inf")))
        val = torch.where(ok[:, None], blk[:, :-1] / torch.where(ok, mass, torch.ones_like(mass))[:, None],
                          torch.zeros_like(blk[:, :-1]))
        return extra, val

    # selectors
    orders = {"a1": torch.argsort(wa, descending=True, stable=True)}
    if L > max(ANCHORS4):
        score = wa.clone()
        for pos in ANCHORS4[1:]:
            score = torch.maximum(score, torch.softmax(lh[pos], dim=0))
        orders["a4"] = torch.argsort(score, descending=True, stable=True)

    tags = budget_tags()
    mm = matched_m(nh)
    # m-independent P2 weights (global and full-history local basis), all history keys
    g_fixed = {"G": p2_weights(ut @ B_G, vt @ B_G, wa), "L": p2_weights(ut @ B_L, vt @ B_L, wa)}

    # standalone P2: every history key through the P2 factor; the causal block exact
    solo_sums = {b: g_fixed[b] @ V1 for b in SOLO_BASES}
    for b in SOLO_BASES:
        for ri, r in enumerate(RANKS):
            extra, val = p2_remainder(solo_sums[b], ri)
            record(f"solo.{b}.r{r}", combine(M_c, num_c, Z_c, extra, val))

    for sel, order in orders.items():
        n_a = n_anchor(sel)
        ms = {tag: budget_m(tag, nh) for tag in tags}
        # every exact-set size this selector needs: its budgets and the matched m' of its zero-order arms
        need = set(ms.values())
        for key, (mp, _raw) in mm.items():
            if key.split(".")[1] == sel:
                need.add(mp)
        need = sorted(need)
        # exact part (causal block + the first m keys of the order) for every needed m: prefix sums with a running
        # row maximum (online softmax), so every exact part is scaled by its own maximum; float64 accumulation
        lh_s = lh[:, order]
        V1_s = V1[order]
        pref, acc, Mrun, prev = {}, causal64, M_c, 0
        for m in need:
            if m > prev:
                seg = lh_s[:, prev:m]
                newM = torch.maximum(Mrun, seg.max(dim=1).values)
                acc = acc * torch.exp((Mrun - newM).double())[:, None] + (_exp(seg - newM[:, None]) @ V1_s[prev:m]).double()
                Mrun, prev = newM, m
            pref[m] = (Mrun, acc)
        # suffix sums of p_a and p_a v along the order (zero-order remainder of every m)
        w_s = w64[order]
        suf_T = torch.cat([torch.flip(torch.cumsum(torch.flip(w_s, [0]), 0), [0]), w_s.new_zeros(1)])
        wv_s = wv64[order]
        suf_V = torch.cat([torch.flip(torch.cumsum(torch.flip(wv_s, [0]), 0), [0]), wv_s.new_zeros(1, dv)])

        def exact_at(m):
            M, p = pref[m]
            p = p.to(dt)
            return M, p[:, :-1], p[:, -1]

        def zo_at(m):
            M, num, Z = exact_at(m)
            T = float(suf_T[m])
            if m >= nh or T <= 0.0:
                return combine(M, num, Z)
            mu = (suf_V[m] / suf_T[m]).to(dt)
            extra = lse + math.log(T) + c_full
            return combine(M, num, Z, extra, mu[None, :].expand(L, -1))

        # m-independent bases: P2 sums over the remainder of each budget, accumulated from the tail
        fixed_sums = {}
        for b in ("G", "L"):
            G_s = g_fixed[b][:, order]
            acc_b, prev_b, out_b = None, nh, {}
            for m in sorted(set(ms.values()), reverse=True):
                part = G_s[:, m:prev_b] @ V1_s[m:prev_b]
                acc_b = part if acc_b is None else acc_b + part
                prev_b = m
                out_b[m] = acc_b
            fixed_sums[b] = out_b

        for tag in tags:
            m = ms[tag]
            pre = f"{sel}.{tag}"
            M, num, Z = exact_at(m)
            record(f"{pre}.drop", combine(M, num, Z))
            record(f"{pre}.zo", zo_at(m))
            scalars[f"{pre}.m"] = m
            scalars[f"{pre}.tail_mass"] = float(suf_T[m])
            # restricted basis of this cell's exact set
            idxH = order[:m]
            B_H = restricted_basis(kc_, wa, idxH, root, beta, dt)[:, :8]
            G_H = p2_weights(ut @ B_H, vt @ B_H, wa)
            G_H[:, idxH] = 0.0
            sums = {"H": G_H @ V1, "G": fixed_sums["G"][m], "L": fixed_sums["L"][m]}
            for b in GATE_BASES:
                for ri, r in enumerate(RANKS):
                    extra, val = p2_remainder(sums[b], ri)
                    record(f"{pre}.p2{b}.r{r}", combine(M, num, Z, extra, val))
        # resource-matched zero-order arms of this selector
        zcache = {}
        for key, (mp, _raw) in mm.items():
            if key.split(".")[1] != sel:
                continue
            if mp not in zcache:
                out = zo_at(mp)
                zcache[mp] = float(np.mean((torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()))
            scalars[key] = zcache[mp]
    return dict(errors=errors, scalars=scalars, vectors={})
