"""b6_baselines: operator-level "selector x remainder" grid at equal budgets, with our reimplementations of the closest
methods (QuoKA-, MomentKV-, ResKV-, COBS-style, adapted to prefill blocks) and the equal-cost axis (round-1 plan step
S47), a capsweep analyzer.

Setting (as b4_confirm / b6_center / b6_lowrank): one capture window of L = 32 queries q_0..q_31, history = the N keys
before the window, the in-block causal keys always exact, beta = 1/sqrt(d).  For a tilt anchor a, s_a = beta K a,
p_a = softmax(s_a), k-bar_a = sum_j p_a(j) k_j.  m = max(1, round(f N)), f in {1/128, 1/64, 1/16, 1/4} (tags
f0.007812, f0.015625, f0.062500, f0.250000).  Every selector gives an order of the history keys (stable descending
sort of its score); H = the first m keys, O = the rest.  All variants are evaluated in the aggregated form (exact part
over H and the causal keys + remainder entries in the same softmax).  Specification: docs/planning/baseline_specs.md
section 11 (S72); names follow the rule "X-style, adapted to prefill blocks" (our reimplementations).

Selectors (error-key prefix)
  a1        anchor-1: score p_{q_0}                                                     [b4 gate.anchor_mass]
  a4        4-anchor: elementwise max of the softmaxes of rows (0, 10, 21, 31)          [anchor_gate @a4, S24]
  qa1, qa4  QuoKA-style, pure representative rows: the n_a in {1, 4} queries least similar (cosine) to the block
            mean query; key score = max over those rows of cos(q_r, k_j)                (S72 11.2 variant (a))
  qb1, qb4  QuoKA-style, block-first + (n_a - 1) rows: q_0 plus the n_a - 1 least similar of the other 31 rows,
            cosine scoring, max over rows                              (S72 11.2 variant (b); the S57/S60 rule)
  prev      causal: anchor = q_{start-1} (the query before the block)                  [b1_block "prev"]
  prevmean  causal: anchor = mean of the 32 queries before the block                    [b1_block "prevmean"]
  cobs1, cobs4  COBS-style block ranking: aligned 32-key history blocks, descriptor = key mean + the top-4 eigenpairs
            of the block key covariance, log-mass score beta q_a.k-bar_b + beta^2/2 q_a^T Sigma_b^(4) q_a per anchor row
            (rows {0} or {0, 10, 21, 31}), softmax over blocks per row, summed over rows; H = the keys of the first
            ceil(m/32) blocks (m rounded up to a multiple of 32)                          (S72 11.6, optional)
  cobsx1, cobsx4  diagnostic for COBS-style: the same 32-key blocks ranked by their exact anchor mass (sum of p_a over
            the block, summed over the rows {0} or {0, 10, 21, 31}); the quantity the COBS-style score estimates, so the
            gap cobs - cobsx is the estimator's and cobsx - a1/a4 the block granularity's (needs the full anchor rows)
  pq        per-query top-k oracle: each query its own top-m keys of its logits (full QK scoring)   [b4 / S20]
The remainder tilt of every selector is q_0 (a1, a4, qa*, qb*, cobs*, pq), except prev / prevmean whose zero-order
remainder is tilted by their own anchor (as b1_block).

Remainders (error-key suffix)
  drop      H exact, O dropped
  zo        zero-order remainder: one entry, logit lse(s_a) + log T_O + beta (q_i - a).k-bar_a, value the p_a-weighted
            mean of v over O (T_O = sum_O p_a)                                          [b4 anchor_only; ours]
  kbarO     zero-order centred at k-bar_O = sum_O p_a k / T_O (S24 variant (3))
  m1t       tilted first-order KV moment at k-bar_O (S24 variant (4); "first-order moment of the anchor-tilted
            remainder", our extension, NOT MomentKV): value mu + beta (q_i - a) M1, M1 = sum_O (p_a/T_O)(k - k-bar_O) v^T
  m1u       MomentKV-style first order (untilted, count-weighted; S72 11.4): n = |O|, k-bar^u, v-bar the plain means over
            O, S~ = sum_O (v - v-bar)(k - k-bar^u)^T; entry logit log n + beta q_i.k-bar^u, value v-bar + beta S~ q_i / n
  rk<r>     ResKV-style r cluster entries (S72 11.5): k-means on the keys of O (Euclidean, 4 Lloyd iterations, initial
            centres = the r keys of O with the highest selector score, deterministic), entry c: logit
            beta q_i.k-bar_c + log c_c + log g(q_i), value v-bar_c; gate g = max(0, sigmoid(12 (0.25 - p_max(q_i))))
            with p_max the largest softmax weight inside H and the causal keys; r in {16} for every block selector,
            r = 4 in addition for a1 and a4
  rk<r>off  the same with the gate off (g = 1)
Cells: {a1, a4, qa1, qb1, qa4, qb4} x {drop, zo, kbarO, m1u, m1t, rk16, rk16off} (+ rk4, rk4off for a1 and a4);
{prev, prevmean, cobs1, cobs4, cobsx1, cobsx4, pq} x {drop, zo}; every budget.

Equal total storage (scalars): for every cell, B = m_eff (d + d_v) + state (budget_map.state_numbers; COBS-style
counts its selection descriptors), and the zero-order gate with the same number of anchor rows (a1 for n_a = 1 cells and
pq, a4 for n_a = 4 cells) at m'_B = round((B - (d + d_v + 1)) / (d + d_v)) (capped to [1, N]) is actually computed:
eqB.<sel>.<tag>.<rem>.m and eqB.<sel>.<tag>.<rem>.err (window-mean L2/Vmax).
Equal cost (review2 (3); error keys eqc.<sel>.<tag>.<rem>.<ledger>): selectors {a1, a4}, budgets {1/128, 1/16}, the
key-pair and tight-MAC ledgers of S09 (budget_map.equal_cost_m_prime), remainder cells zo (= kbarO, same cost), m1u,
m1t, rk16 and rk4 (extra): the drop arm of the same selector at the equal-cost m' is computed unless m' reaches N
(scalar eqc.<...>.capped = 1: the cell costs at least as much as exact attention).

Implementation: exact parts of every needed m are prefix sums along each order with a running row maximum (online
softmax, float64 accumulation), zero-order masses and value sums are float64 suffix sums along the order, the moment
sums are accumulated segment by segment from the tail (float64).  tests_b6_baselines.py (code/round1/S47) checks every
key against a direct per-key implementation in float64 and the unit tests of the specification.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "code" / "tools", REPO / "code" / "round1" / "S72"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import budget_map as bm  # noqa: E402
import cost_ledger as cl  # noqa: E402

D, DV, LBLK = cl.D, cl.DV, cl.L
FRACS = (1 / 128, 1 / 64, 1 / 16, 1 / 4)
TAGS = tuple(f"f{f:.6f}" for f in FRACS)
TAG_FRAC = dict(zip(TAGS, FRACS))
ANCHORS4 = (0, 10, 21, 31)
BLOCK_SELECTORS = ("a1", "a4", "qa1", "qb1", "qa4", "qb4")
FULL_REMS = ("drop", "zo", "kbarO", "m1u", "m1t", "rk16", "rk16off")
RK4_SELECTORS = ("a1", "a4")
PAIR_SELECTORS = ("prev", "prevmean", "cobs1", "cobs4", "cobsx1", "cobsx4", "pq")
PAIR_REMS = ("drop", "zo")
N_ANCHOR = dict(a1=1, a4=4, qa1=1, qb1=1, qa4=4, qb4=4, prev=1, prevmean=1, cobs1=1, cobs4=4, cobsx1=1, cobsx4=4, pq=1)
TILTED = ("zo", "kbarO", "m1t")               # remainders that need the exact q_0 row (tilt at q_0)
RESKV_TAU, RESKV_ALPHA, RESKV_GMIN, RESKV_ITERS = 0.25, 12.0, 0.0, 4
COBS_LK, COBS_R = bm.LK, bm.COBS_R            # 32-key blocks, rank 4
EQC_SELECTORS = ("a1", "a4")
EQC_TAGS = (TAGS[0], TAGS[2])                 # 1/128, 1/16
EQC_LEDGERS = ("pairs", "macs")
EQC_REMS = ("zo", "m1u", "m1t", "rk16", "rk4")
ZO_STATE = D + DV + 1
EXP_FLOOR = -87.0                             # CPU fp32 exp takes a slow scalar path below about -87.3 (S74/S75)


# ============================================================== grid
def cells():
    """Every (selector, remainder) pair of the grid, in a fixed order."""
    out = [(s, r) for s in BLOCK_SELECTORS for r in FULL_REMS]
    out += [(s, r) for s in RK4_SELECTORS for r in ("rk4", "rk4off")]
    out += [(s, r) for s in PAIR_SELECTORS for r in PAIR_REMS]
    return out


def cell_key(sel, tag, rem):
    return f"{sel}.{tag}.{rem}"


def budget_m(tag, n):
    return max(1, int(round(TAG_FRAC[tag] * n)))


def m_eff(sel, m, n):
    """Exact-set size a selector actually keeps: COBS-style keeps whole 32-key blocks."""
    if sel.startswith("cobs"):
        return min(n, COBS_LK * math.ceil(m / COBS_LK))
    return m


def rk_r(rem):
    return int(rem[2:].replace("off", "")) if rem.startswith("rk") else None


# ============================================================== costs (budget_map / cost_ledger of S72 / S09)
def _method(sel, rem):
    """(budget_map method, remainder, kwargs) of a cell; selector-specific overheads are added in cell_terms."""
    if sel == "pq":
        return "per_query_topk", ("drop" if rem == "drop" else "own_mean"), {}
    if sel.startswith("cobsx"):          # diagnostic: exact block masses need the full anchor rows (our account)
        return "ours", ("drop" if rem == "drop" else "mean"), {"n_a": N_ANCHOR[sel]}
    if sel.startswith("cobs"):
        return "cobs_style", ("drop" if rem == "drop" else "mean"), {"n_a": N_ANCHOR[sel]}
    n_a = N_ANCHOR[sel]
    if rem == "drop":
        return "ours", "drop", {"n_a": n_a}
    if rem in ("zo", "kbarO"):
        return "ours", "mean", {"n_a": n_a}
    if rem == "m1u":
        return "momentkv_prefix", "moment1", {"n_a": n_a}
    if rem == "m1t":
        return "momentkv_tilted", "moment1", {"n_a": n_a}
    if rem.startswith("rk"):
        return "reskv_scratch", "clusters", {"n_a": n_a, "r": rk_r(rem)}
    raise KeyError((sel, rem))


def cell_terms(sel, rem, s, m, ledger="pairs", q0_in_reps=False):
    """Itemized block cost of a cell (key pairs or tight MACs) at history s and exact-set size m (before COBS rounding).
    k-bar_O centring (kbarO) is charged as the zero-order arm (S47 review2: same cost; computing sum_O p_a k directly
    costs d (s - m) MACs, not more than the d s of k-bar).  QuoKA-style adds its representative-query overhead (S72
    11.2: 48.5 + n_a/2 pairs); the pure-row variant (qa) adds the exact q_0 row (s pairs) for a remainder tilted at q_0
    unless q_0 is one of its representative rows."""
    method, remainder, kw = _method(sel, rem)
    fn = bm.pairs_terms if ledger == "pairs" else bm.mac_terms
    if sel.startswith("cobsx"):
        m = m_eff(sel, m, s)             # whole blocks (cobs_style rounds inside budget_map)
    t = dict(fn(method, s, m, remainder=remainder, **kw))
    if sel.startswith("q"):
        n_a = N_ANCHOR[sel]
        extra = fn("quoka_style", s, m, n_a=n_a, remainder="drop")
        for k in ("rep_query_subselection", "key_normalization_amortized", "rep_query_normalization"):
            t[k] = extra[k]
        if sel.startswith("qa") and rem in TILTED and not q0_in_reps:
            t["remainder_anchor_row"] = bm.F(s) if ledger == "pairs" else D * s
    return t


def cell_cost(sel, rem, s, m, ledger="pairs", q0_in_reps=False):
    return sum(cell_terms(sel, rem, s, m, ledger, q0_in_reps).values())


def dense_cost(s, ledger="pairs"):
    return bm.F(LBLK * s) + bm.tri() if ledger == "pairs" else cl.dense_block_macs(s)


def cell_state(sel, rem, s):
    method, remainder, kw = _method(sel, rem)
    return bm.state_numbers(method, remainder, kw.get("r", 16), s)


def eqb_m(sel, rem, s, m):
    """(m'_B, reference selector) of the zero-order gate with the same total storage B = m_eff (d + d_v) + state."""
    B = m_eff(sel, m, s) * (D + DV) + cell_state(sel, rem, s)
    mp = min(max(1, int(round((B - ZO_STATE) / (D + DV)))), s)
    return mp, ("a4" if N_ANCHOR[sel] == 4 else "a1")


def eqc_m(sel, rem, s, m, ledger):
    """Equal-cost drop arm m' (budget_map.equal_cost_m_prime; same n_a) -> (m' rounded and capped at s, exact, capped)."""
    rem_cost = "zo" if rem == "kbarO" else rem
    method, remainder, kw = _method(sel, rem_cost)
    mp, mr, capped = bm.equal_cost_m_prime(method, s, m, ledger, remainder=remainder, **kw)
    return max(1, mr), float(mp), bool(capped)


# ============================================================== numerics
def _exp(z):
    """exp without the slow CPU path below -87 (terms < 1.6e-38 relative to the row max are set to 0)."""
    return torch.exp(torch.clamp(z, min=EXP_FLOOR)) * (z > EXP_FLOOR)


def combine(M, num, Z, extra=None, val=None):
    """Softmax output from an exact part (row max M, numerator num, normalizer Z, scaled by exp(-M)) plus one remainder
    entry with logit `extra` (per row) and value `val` (per row)."""
    if extra is None:
        return num / Z[:, None]
    M2 = torch.maximum(M, extra)
    a = torch.exp(M - M2)
    b = torch.exp(extra - M2)
    return (num * a[:, None] + b[:, None] * val) / (Z * a + b)[:, None]


def combine_multi(M, num, Z, extra, vals):
    """Exact part plus r entries: extra (L x r) logits (-inf for an absent entry), vals (r x d_v) values."""
    M2 = torch.maximum(M, extra.max(dim=1).values)
    a = torch.exp(M - M2)
    b = torch.exp(extra - M2[:, None])
    return (num * a[:, None] + b @ vals) / (Z * a + b.sum(dim=1))[:, None]


def kmeans(keys, init, iters=RESKV_ITERS):
    """Lloyd k-means (Euclidean) from the given initial centres; returns (assignment, centres, counts) of the last
    iteration: every non-empty centre is the mean of its assigned keys; an empty cluster keeps its previous centre and
    has count 0."""
    C = init.clone()
    for _ in range(iters):
        d2 = (C * C).sum(dim=1)[None, :] - 2.0 * (keys @ C.T)
        assign = d2.argmin(dim=1)
        counts = torch.bincount(assign, minlength=C.shape[0])
        sums = torch.zeros_like(C).index_add_(0, assign, keys)
        ne = counts > 0
        C[ne] = sums[ne] / counts[ne].to(C.dtype)[:, None]
    return assign, C, counts


def reskv_clusters(keys, vals, init):
    """k-means on the remainder keys -> (centres, counts, value means); empty clusters have count 0."""
    assign, C, counts = kmeans(keys, init)
    r = C.shape[0]
    cnt = counts.to(keys.dtype)
    vbar = torch.zeros(r, vals.shape[1], dtype=vals.dtype, device=vals.device).index_add_(0, assign, vals)
    ok = counts > 0
    vbar = torch.where(ok[:, None], vbar / torch.where(ok, cnt, torch.ones_like(cnt))[:, None], torch.zeros_like(vbar))
    return C, counts, vbar


def reskv_logits(qw, beta, C, counts, Z, gate):
    """Entry logits (L x r): beta q_i.k-bar_c + log c_c (+ log g(q_i) with the gate on); -inf for an empty cluster."""
    cnt = counts.to(qw.dtype)
    ok = counts > 0
    logit = beta * (qw @ C.T) + torch.where(ok, torch.log(torch.where(ok, cnt, torch.ones_like(cnt))),
                                            torch.full_like(cnt, float("-inf")))[None, :]
    if gate:
        pmax = 1.0 / Z                                  # exact part is scaled by its own row maximum
        g = torch.clamp(torch.sigmoid(RESKV_ALPHA * (RESKV_TAU - pmax)), min=RESKV_GMIN)
        logit = logit + torch.log(g)[:, None]
    return logit


def reskv_entries(qw, beta, keys, vals, init, Z, gate):
    """ResKV-style cluster entries for every query: (L x r logits, r x d_v values)."""
    C, counts, vbar = reskv_clusters(keys, vals, init)
    return reskv_logits(qw, beta, C, counts, Z, gate), vbar


def quoka_reps(qw, n_a, pure):
    """Representative rows: pure = the n_a rows least similar (cosine) to the block mean query; otherwise row 0 plus
    the n_a - 1 least similar of the other rows (stable order on ties)."""
    mq = qw.mean(dim=0)
    cos = (qw @ mq) / (torch.linalg.norm(qw, dim=1) * torch.linalg.norm(mq)).clamp_min(1e-30)
    asc = torch.argsort(cos, stable=True)
    if pure:
        return asc[:n_a]
    rest = asc[asc != 0]
    return torch.cat([torch.zeros(1, dtype=asc.dtype, device=asc.device), rest[: n_a - 1]])


def quoka_score(qw, kh, lh, reps, score="cos", kn=None):
    if score == "cos":
        qn = qw[reps] / torch.linalg.norm(qw[reps], dim=1, keepdim=True).clamp_min(1e-30)
        if kn is None:
            kn = kh / torch.linalg.norm(kh, dim=1, keepdim=True).clamp_min(1e-30)
        return (qn @ kn.T).max(dim=0).values
    return lh[reps].max(dim=0).values                   # "dot" (degeneracy tests only)


def block_mass_order(row_logits, lk=COBS_LK):
    """Diagnostic: blocks ranked by their exact mass share (softmax over keys summed within a block), summed over rows."""
    n_a, n = row_logits.shape
    assert n % lk == 0, "history must be a whole number of key blocks"
    score = torch.softmax(row_logits, dim=1).view(n_a, n // lk, lk).sum(dim=2).sum(dim=0)
    blk = torch.argsort(score, descending=True, stable=True)
    return (blk[:, None] * lk + torch.arange(lk, device=row_logits.device)[None, :]).reshape(-1)


def cobs_block_order(kh, rows_q, beta, lk=COBS_LK, rank=COBS_R):
    """COBS-style block ranking.  Returns the key order (keys of the best block first, natural order inside a block).
    Sigma_b^(rank) q quadratic form via the lk x lk Gram matrix of the centred block keys: with G = Kc Kc^T / lk = W Lam
    W^T, lambda_i (u_i.q)^2 = (w_i^T Kc q)^2 / lk for the top eigenpairs."""
    n, d = kh.shape
    assert n % lk == 0, "history must be a whole number of key blocks"
    nb = n // lk
    Kb = kh.view(nb, lk, d)
    kbar_b = Kb.mean(dim=1)
    s = beta * (rows_q @ kbar_b.T)                                    # n_a x nb
    if rank > 0 and lk > 1:
        Kc = Kb - kbar_b[:, None, :]
        G = (Kc @ Kc.transpose(1, 2)).double() / lk
        _ev, W = torch.linalg.eigh(G)                                 # ascending
        Wt = W[:, :, -rank:]                                          # nb x lk x rank
        proj = (Kc @ rows_q.T).double()                               # nb x lk x n_a (centred q.k)
        quad = ((Wt.transpose(1, 2) @ proj) ** 2).sum(dim=1) / lk     # nb x n_a
        s = s + (0.5 * beta ** 2 * quad.T).to(s.dtype)
    score = torch.softmax(s, dim=1).sum(dim=0)
    blk = torch.argsort(score, descending=True, stable=True)
    return (blk[:, None] * lk + torch.arange(lk, device=kh.device)[None, :]).reshape(-1)


# ============================================================== analyzer
class _Tilt:
    def __init__(self, a, kh, qw, beta):
        self.a = a
        self.sa = beta * (kh @ a)
        self.w = torch.softmax(self.sa, dim=0)
        self.lse = torch.logsumexp(self.sa, dim=0)
        self.kbar = self.w @ kh
        self.kc = kh - self.kbar
        self.dq = qw - a
        self.c_full = beta * (self.dq @ self.kbar)


def analyze(ctx, fracs=None, quoka_score_mode="cos", cobs_lk=COBS_LK, cobs_rank=COBS_R):
    tags = TAGS if fracs is None else tuple(f"f{f:.6f}" for f in fracs)
    tagfrac = dict(TAG_FRAC)
    if fracs is not None:
        tagfrac.update({f"f{f:.6f}": f for f in fracs})
    Dn = ctx.dense()
    qw, kh, vh, lh, lc, vc, ref, denom = (Dn[x] for x in ("qw", "kh", "vh", "lh", "lc", "vc", "ref", "denom"))
    N, L, dt, dev = Dn["nh"], ctx.length, ctx.dtype, ctx.device
    dv = vh.shape[1]
    beta = ctx.scale
    errors, scalars = {}, {"history": N}

    def err_of(out):
        return (torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()

    def record(key, out):
        errors[key] = err_of(out)

    ms = {tag: max(1, int(round(tagfrac[tag] * N))) for tag in tags}

    # causal part (always exact), scaled by its own row maximum
    M_c = lc.max(dim=1).values
    Ec = _exp(lc - M_c[:, None])
    causal64 = torch.cat([Ec @ vc, Ec.sum(dim=1)[:, None]], dim=1).double()
    V1 = torch.cat([vh, torch.ones(N, 1, device=dev, dtype=dt)], dim=1)

    # tilts and selectors
    start = ctx.start
    t0 = _Tilt(qw[0], kh, qw, beta)
    tilts = {"q0": t0}
    sel_order, sel_tilt = {}, {}
    sel_order["a1"] = torch.argsort(t0.w, descending=True, stable=True)
    if L > max(ANCHORS4):
        score4 = t0.w.clone()
        for pos in ANCHORS4[1:]:
            score4 = torch.maximum(score4, torch.softmax(lh[pos], dim=0))
        sel_order["a4"] = torch.argsort(score4, descending=True, stable=True)
    q0_in = {}
    kn = kh / torch.linalg.norm(kh, dim=1, keepdim=True).clamp_min(1e-30)
    for name, n_a, pure in (("qa1", 1, True), ("qb1", 1, False), ("qa4", 4, True), ("qb4", 4, False)):
        if n_a > L:
            continue
        reps = quoka_reps(qw, n_a, pure)
        sel_order[name] = torch.argsort(quoka_score(qw, kh, lh, reps, quoka_score_mode, kn), descending=True, stable=True)
        q0_in[name] = bool((reps == 0).any())
        scalars[f"{name}.reps"] = [int(x) for x in reps.tolist()]
    if start >= 1:
        tilts["prev"] = _Tilt(ctx.q[start - 1], kh, qw, beta)
        sel_order["prev"] = torch.argsort(tilts["prev"].w, descending=True, stable=True)
    if start >= 32:
        tilts["prevmean"] = _Tilt(ctx.q[start - 32:start].mean(dim=0), kh, qw, beta)
        sel_order["prevmean"] = torch.argsort(tilts["prevmean"].w, descending=True, stable=True)
    if N % cobs_lk == 0:
        sel_order["cobs1"] = cobs_block_order(kh, qw[:1], beta, cobs_lk, cobs_rank)
        sel_order["cobsx1"] = block_mass_order(lh[:1], cobs_lk)
        if L > max(ANCHORS4):
            sel_order["cobs4"] = cobs_block_order(kh, qw[list(ANCHORS4)], beta, cobs_lk, cobs_rank)
            sel_order["cobsx4"] = block_mass_order(lh[list(ANCHORS4)], cobs_lk)
    for s in sel_order:
        sel_tilt[s] = "prev" if s == "prev" else "prevmean" if s == "prevmean" else "q0"
    for name, v in q0_in.items():
        scalars[f"{name}.q0_in_reps"] = int(v)

    # every exact-set size each order needs: budgets, equal-storage and equal-cost arms
    need = {s: set() for s in sel_order}
    grid = [(s, r) for s, r in cells() if s in sel_order or (s == "pq")]
    for s, r in grid:
        for tag in tags:
            if s != "pq":
                need[s].add(m_eff(s, ms[tag], N))
    eqb = {}
    for s, r in grid:
        for tag in tags:
            mp, refsel = eqb_m(s, r, N, ms[tag])
            if refsel in sel_order:
                eqb[cell_key(s, tag, r)] = (mp, refsel)
                need[refsel].add(mp)
    eqc = {}
    for s in EQC_SELECTORS:
        if s not in sel_order:
            continue
        for tag in EQC_TAGS:
            if tag not in ms:
                continue
            for rem in EQC_REMS:
                for ledger in EQC_LEDGERS:
                    mp, raw, capped = eqc_m(s, rem, N, ms[tag], ledger)
                    key = f"eqc.{s}.{tag}.{rem}.{ledger}"
                    eqc[key] = (s, mp, raw, capped)
                    scalars[key + ".m"] = int(mp)
                    scalars[key + ".m_exact"] = raw
                    scalars[key + ".capped"] = int(capped)
                    if not capped:
                        need[s].add(mp)

    # untilted centring for the MomentKV-style sums
    kmean_all, vmean_all = kh.mean(dim=0), vh.mean(dim=0)
    kcu, vcu = kh - kmean_all, vh - vmean_all

    zo_err_cache = {}
    for s, order in sel_order.items():
        tl = tilts[sel_tilt[s]]
        # ---- exact parts for every needed m (prefix sums, running max, float64 accumulation)
        lh_s = lh[:, order]
        V1_s = V1[order]
        pref, acc, Mrun, prev = {}, causal64, M_c, 0
        for m in sorted(need[s]):
            if m > prev:
                seg = lh_s[:, prev:m]
                newM = torch.maximum(Mrun, seg.max(dim=1).values)
                acc = acc * torch.exp((Mrun - newM).double())[:, None] + (_exp(seg - newM[:, None]) @ V1_s[prev:m]).double()
                Mrun, prev = newM, m
            pref[m] = (Mrun, acc)

        def exact_at(m):
            M, p = pref[m]
            p = p.to(dt)
            return M, p[:, :-1], p[:, -1]

        # ---- zero-order suffix sums along the order (tilt of this selector)
        w_s = tl.w.double()[order]
        suf_T = torch.cat([torch.flip(torch.cumsum(torch.flip(w_s, [0]), 0), [0]), w_s.new_zeros(1)])
        wv_s = (tl.w[:, None] * vh).double()[order]
        suf_V = torch.cat([torch.flip(torch.cumsum(torch.flip(wv_s, [0]), 0), [0]), wv_s.new_zeros(1, dv)])

        def zo_parts(m):
            T = float(suf_T[m])
            if m >= N or T <= 0.0:
                return None
            return T, (suf_V[m] / suf_T[m]).to(dt)

        def zo_out(m):
            M, num, Z = exact_at(m)
            zp = zo_parts(m)
            if zp is None:
                return combine(M, num, Z)
            T, mu = zp
            return combine(M, num, Z, tl.lse + math.log(T) + tl.c_full, mu[None, :].expand(L, -1))

        is_block = s in BLOCK_SELECTORS
        budget_ms = sorted({m_eff(s, ms[tag], N) for tag in tags}, reverse=True)
        # ---- tilted (k-bar-centred) and untilted tail sums at the budget sizes (only for the full-crossing selectors)
        tails = {}
        if is_block:
            accT = None
            prevb = N
            for m in budget_ms:
                seg = order[m:prevb]
                prevb = m
                w = tl.w[seg]
                kcs, vs = tl.kc[seg], vh[seg]
                W = kcs * w[:, None]
                part = dict(Sk=W.sum(dim=0).double(), A=(W.T @ vs).double(),
                            Uk=kcu[seg].sum(dim=0).double(), Uv=vcu[seg].sum(dim=0).double(),
                            UA=(kcu[seg].T @ vcu[seg]).double())
                accT = part if accT is None else {k: accT[k] + part[k] for k in accT}
                tails[m] = accT

        for tag in tags:
            m0 = ms[tag]
            m = m_eff(s, m0, N)
            pre = f"{s}.{tag}"
            scalars[f"{pre}.m"] = int(m)
            M, num, Z = exact_at(m)
            record(f"{pre}.drop", combine(M, num, Z))
            zp = zo_parts(m)
            if zp is None:
                out_zo = combine(M, num, Z)
                T, mu = 0.0, None
            else:
                T, mu = zp
                out_zo = combine(M, num, Z, tl.lse + math.log(T) + tl.c_full, mu[None, :].expand(L, -1))
            record(f"{pre}.zo", out_zo)
            scalars[f"{pre}.tail_mass"] = float(T)
            if not is_block:
                continue
            nO = N - m
            if zp is None or nO <= 0:
                for rem in FULL_REMS[2:] + (("rk4", "rk4off") if s in RK4_SELECTORS else ()):
                    record(f"{pre}.{rem}", combine(M, num, Z))
                continue
            tt = tails[m]
            muL = mu[None, :].expand(L, -1)
            # k-bar_O centring and the tilted first-order moment (S24 (3), (4))
            delta = (tt["Sk"] / T).to(dt)                      # k-bar_O - k-bar
            c_O = tl.c_full + beta * (tl.dq @ delta)
            logS0 = tl.lse + math.log(T)
            record(f"{pre}.kbarO", combine(M, num, Z, logS0 + c_O, muL))
            M1 = (tt["A"] / T).to(dt) - torch.outer(delta, mu)
            record(f"{pre}.m1t", combine(M, num, Z, logS0 + c_O, mu[None, :] + beta * (tl.dq @ M1)))
            # MomentKV-style untilted first order
            kbu = kmean_all + (tt["Uk"] / nO).to(dt)
            vbu = vmean_all + (tt["Uv"] / nO).to(dt)
            Ckv = (tt["UA"] / nO - torch.outer(tt["Uk"] / nO, tt["Uv"] / nO)).to(dt)   # d x d_v
            record(f"{pre}.m1u", combine(M, num, Z, math.log(nO) + beta * (qw @ kbu), vbu[None, :] + beta * (qw @ Ckv)))
            # ResKV-style cluster entries
            Ko, Vo = kh[order[m:]], vh[order[m:]]
            for r in ((16, 4) if s in RK4_SELECTORS else (16,)):
                C, counts, vbar = reskv_clusters(Ko, Vo, Ko[:min(r, nO)])
                for gate, suf in ((True, ""), (False, "off")):
                    record(f"{pre}.rk{r}{suf}", combine_multi(M, num, Z, reskv_logits(qw, beta, C, counts, Z, gate), vbar))

        # ---- equal-storage zero-order arms of this reference selector
        if s in ("a1", "a4"):
            for ck, (mp, refsel) in eqb.items():
                if refsel != s:
                    continue
                if mp not in zo_err_cache.get(s, {}):
                    zo_err_cache.setdefault(s, {})[mp] = float(np.mean(err_of(zo_out(mp))))
                scalars[f"eqB.{ck}.m"] = int(mp)
                scalars[f"eqB.{ck}.err"] = zo_err_cache[s][mp]
            for key, (es, mp, raw, capped) in eqc.items():
                if es != s or capped:
                    continue
                record(key, combine(*exact_at(mp)))

    # ---- per-query top-k oracle (full QK scoring), remainder tilted at q_0 (b4 / b0 query_own_topk)
    w064 = t0.w.double()
    wv064 = (t0.w[:, None] * vh).double()
    for tag in tags:
        m = ms[tag]
        idx = torch.topk(lh, k=min(m, N), dim=1).indices
        mask = torch.zeros_like(lh, dtype=torch.bool).scatter_(1, idx, True)
        lsel = torch.where(mask, lh, torch.full_like(lh, float("-inf")))
        Mr = torch.maximum(lsel.max(dim=1).values, M_c)
        P = _exp(lsel - Mr[:, None])
        Pc = _exp(lc - Mr[:, None])
        num = P @ vh + Pc @ vc
        Z = P.sum(dim=1) + Pc.sum(dim=1)
        pre = f"pq.{tag}"
        record(f"{pre}.drop", combine(Mr, num, Z))
        outside = (~mask).double()
        T = outside @ w064                                   # L
        Sv = outside @ wv064                                 # L x d_v
        ok = T > 0
        Tsafe = torch.where(ok, T, torch.ones_like(T))
        extra = torch.where(ok, t0.lse + torch.log(Tsafe).to(dt) + t0.c_full, torch.full_like(t0.c_full, float("-inf")))
        record(f"{pre}.zo", combine(Mr, num, Z, extra, (Sv / Tsafe[:, None]).to(dt)))
        scalars[f"{pre}.m"] = int(m)
        scalars[f"{pre}.union"] = int(mask.any(dim=0).sum())

    # ---- overlap diagnostics of the QuoKA-style sets with the anchor sets
    rank = {}
    for s in ("a1", "a4"):
        if s in sel_order:
            rk = torch.empty(N, dtype=torch.long, device=dev)
            rk[sel_order[s]] = torch.arange(N, device=dev)
            rank[s] = rk
    for s in ("qa1", "qb1", "qa4", "qb4", "prev", "prevmean", "cobs1", "cobs4", "cobsx1", "cobsx4"):
        refsel = "a4" if N_ANCHOR[s] == 4 else "a1"
        if s not in sel_order or refsel not in rank:
            continue
        for tag in tags:
            m = m_eff(s, ms[tag], N)
            mr = ms[tag]
            scalars[f"{s}.{tag}.overlap_{refsel}"] = float((rank[refsel][sel_order[s][:m]] < mr).sum()) / m
    return dict(errors=errors, scalars=scalars, vectors={})
