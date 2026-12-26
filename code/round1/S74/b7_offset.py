"""b7_offset: question-aligned block offsets at the operator level (round-1 plan step S74).

A capsweep analyzer (code/anchor/capsweep.py, plan step S07).  It is registered on the ``late`` carrier
window (the 32-query block [n - 32, n) of a 16,384-token synthetic input, i.e. the gated block that holds the
question on the current block grid) and evaluates, for every question offset o, a *shifted* block

    block_o = [s, s + L_b),   s = qs - o,   L_b = min(32, n - s),   history N = s,

where qs is the question start (data/wl/<run>/meta.json).  The evaluated rows are fixed: the first 12
question tokens qs .. qs + 11 (they sit in block_o for every o <= 20).  The dense reference of those rows does
not depend on o; only the split of their keys into history (< s) and in-block keys (s .. row) does.

Offsets
  main   o in {0, 2, ..., 20} (the spec grid) plus o_cur = qs mod 32 (the current grid: fwe 5, vt 12/8,
         niah 18) plus o = 9 (a row S71 uses); rows qs .. qs + 11 (R = 12).
  ext    o in {22, 24, 25} (supplementary, for S71's row 25): only rows qs .. qs + 6 fit (R = 7).

Selectors (all choose the exact set H = top-m history keys of a score; m = max(1, round(frac * N))):
  first        block-first row p_{s} (the paper's 1-anchor selector; causal)
  prev         the row before the block, p_{s-1} (strictly causal; anchor_gate_r3 anchors [-1])
  max4         max of p_a over the rows s + {0, floor(L_b/3), floor(2 L_b/3), L_b - 1} (P1 definition with the
               actual block length; = 0/10/21/31 for a full block, the e2e 4-anchor arm; looks ahead)
  progressive  row at block position t uses max over the max4 anchors a <= t only (anchor_gate_r3
               progressive=True; strictly causal)
Remainders: zero (zero-order tilted summary, tilt always from the block-first row, as anchor_gate:
  outside keys get logit s_0(j) + scale (q_i - q_s) . kbar, kbar = sum_j p_s(j) k_j) and drop.
Policy P1 = the block is gated even when truncated (L_b < 32).  Policy P2 (the existing anchor_gate
convention: a final partial block is computed exactly) is derived by the aggregator: rows of a truncated
block are exact (error 0), a full block is P1.

Per row (L2 / Vmax is the paper's error: Vmax_i = max_{j <= i} ||v_j||):
  l2     ||o_hat_i - o_i|| / Vmax_i
  rel    ||o_hat_i - o_i|| / ||o_i||
  ehist  history-conditional error ||o_hat_i^hist - o_i^hist|| / Vmax_i: reference and representation both
         normalised over history keys only (H exact + remainder summary, or H alone for drop)
  omh    1 - h_i, h_i = history mass of the reference row (depends on o only)
  outshare  history-normalised reference mass outside H (depends on selector, o, frac)
  tailT     block-first anchor mass outside H (the zero-order remainder's T)

Returned to capsweep: ``errors`` is empty; ``vectors`` hold packed per-row arrays (saved in the per-window npz
with --save-npz; index order documented by PACK_ORDER); ``scalars`` hold metadata and self-checks.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import h2lab
from capsweep import SkipWindow

REPO = Path(__file__).resolve().parents[3]
WL_META = {"llama": REPO / "data" / "wl" / "fd_llama3b_16k" / "meta.json",
           "qwen": REPO / "data" / "wl" / "fd_qwen8b_16k" / "meta.json"}
SYN_TASKS = ("niah", "fwe", "vt")
BLOCK = 32
R_MAIN, R_EXT = 12, 7
O_GRID = tuple(range(0, 21, 2))
O_EXTRA = (9,)
O_EXT = (22, 24, 25)
FRACS = (1 / 128, 1 / 16, 1 / 4)
SELECTORS = ("first", "prev", "max4", "progressive")
REMS = ("zero", "drop")
METRICS = ("l2", "rel", "ehist")
PACK_ORDER = {
    "l2/rel/ehist": "[o, selector, frac, rem, row]  (main: R=12 rows; ext.*: R=7 rows)",
    "outshare/tailT": "[o, selector, frac, row]",
    "omh": "[o, row]",
    "m": "[o, frac]",
    "ogrid/lb/nhist": "[o]",
}


@lru_cache(maxsize=None)
def question_meta(model):
    rows = json.loads(Path(WL_META[model]).read_text())
    return {r["seq_id"]: dict(qs=int(r["question_start"]), qlen=int(r["question_token_count"]), n=int(r["N"]))
            for r in rows}


def offsets_for(qs):
    o_cur = qs % BLOCK
    return sorted(set(O_GRID) | set(O_EXTRA) | {o_cur}), list(O_EXT), o_cur


EXP_FLOOR = -87.0   # exp(-87) = 1.6e-38, the smallest normal fp32 range; see _exp_guarded


def _exp_guarded(z):
    """exp(z) for z <= 0 with exp(z) := 0 below EXP_FLOOR.

    The CPU exp kernel of this torch build falls into a scalar slow path (10-100x slower) for fp32 inputs
    below about -87.3 and for -inf; below the floor the true value is < 1.6e-38 relative to the row maximum,
    so setting it to 0 changes no fp32 output (a row sums at most ~16K such terms, < 3e-34 of the maximum)."""
    return torch.where(z > EXP_FLOOR, torch.exp(torch.clamp(z, min=EXP_FLOOR)), torch.zeros((), dtype=z.dtype))


def softmax_rows(x):
    """torch.softmax(x, dim=-1) with the guarded exp (shared row maximum, as h2lab.softmax_output)."""
    w = _exp_guarded(x - x.max(dim=-1, keepdim=True).values)
    return w / w.sum(dim=-1, keepdim=True)


def softmax_output(lh, lc, vh, vc):
    """h2lab.softmax_output with the guarded exp: history logits lh (R,N) and in-block logits lc (R,L')."""
    logits = torch.cat([lh, lc], dim=1)
    p = _exp_guarded(logits - logits.max(dim=1, keepdim=True).values)
    z = p.sum(dim=1, keepdim=True)
    return (p @ torch.cat([vh, vc], dim=0)) / z, p / z


def m_for(frac, s):
    return int(min(max(1, round(frac * s)), s))


def max4_positions(lb):
    return [0, lb // 3, (2 * lb) // 3, lb - 1]


def prepare(q, k, v, scale, qs, R):
    """Dense reference of rows qs .. qs + R - 1: causal logits, reference output, L2/Vmax and ||o|| denominators,
    cumulative reference mass over keys (1 - h at offset o is 1 - p_cum[:, qs - o - 1])."""
    stop = qs + R
    Lfull = scale * q[qs:stop] @ k[:stop].T
    cols = torch.arange(stop, device=q.device)[None, :]
    rows = torch.arange(qs, stop, device=q.device)[:, None]
    Lfull = Lfull.masked_fill(cols > rows, float("-inf"))
    p_ref = softmax_rows(Lfull)
    ref = p_ref @ v[:stop]
    p_cum = torch.cumsum(p_ref, dim=1)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[qs:stop]
    denom = torch.clamp(vmax, min=1e-30)
    refnorm = torch.clamp(torch.linalg.norm(ref, dim=1), min=1e-30)
    return Lfull, ref, denom, refnorm, p_cum


def evaluate_offset(q, k, v, scale, qs, o, R, Lfull, ref, denom, refnorm, p_ref_hist_cum, n):
    """All selectors / fracs / remainders for block_o on rows qs .. qs + R - 1.

    Lfull: [R_MAIN, qs + R_MAIN] causal logits of the question rows (future columns -inf); ref [R_MAIN, d];
    p_ref_hist_cum: [R_MAIN, qs + R_MAIN] cumulative sum over keys of the reference softmax (for h)."""
    s = qs - o
    lb = min(BLOCK, n - s)
    if s < 1 or qs + R > s + lb:
        raise ValueError(f"offset {o}: rows qs..qs+{R - 1} do not fit in block [{s},{s + lb})")
    lh = Lfull[:R, :s]
    lc = Lfull[:R, s:qs + R]
    vh, vc = v[:s], v[s:qs + R]
    ref_r, den_r, rn_r = ref[:R], denom[:R], refnorm[:R]
    # history-conditional reference
    ph = softmax_rows(lh)
    ohist = ph @ vh
    omh = 1.0 - p_ref_hist_cum[:R, s - 1]
    # anchors (probabilities over history keys j < s)
    pos4 = max4_positions(lb)
    arow = {a: None for a in [s - 1] + [s + p for p in pos4]}
    kh = k[:s]
    for a in arow:
        arow[a] = softmax_rows(scale * (kh @ q[a]))
    p0 = arow[s]
    sa0 = scale * (kh @ q[s])
    kbar = p0 @ kh
    base = sa0[None, :] + scale * ((q[qs:qs + R] - q[s]) @ kbar)[:, None]
    # progressive: cumulative max over max4 anchors in position order; row t uses anchors <= t
    prefix_scores, run = [], None
    for p in pos4:
        run = arow[s + p] if run is None else torch.maximum(run, arow[s + p])
        prefix_scores.append(run)
    tpos = torch.arange(o, o + R)
    prog_idx = [max(j for j, p in enumerate(pos4) if p <= int(t)) for t in tpos]
    shared = {"first": p0, "prev": arow[s - 1], "max4": prefix_scores[-1]}
    nS, nF, nR = len(SELECTORS), len(FRACS), len(REMS)
    ms, mask_list = [], []                                   # masks in (frac, selector) order, each [R, s]
    for frac in FRACS:
        m = m_for(frac, s)
        ms.append(m)
        masks = {name: h2lab.topk_mask(sc, m)[None, :].expand(R, s) for name, sc in shared.items()}
        pm = {j: (masks["first"][0] if j == 0 else masks["max4"][0] if j == len(pos4) - 1
                  else h2lab.topk_mask(prefix_scores[j], m)) for j in sorted(set(prog_idx))}
        masks["progressive"] = torch.stack([pm[j] for j in prog_idx])
        mask_list.extend(masks[sel] for sel in SELECTORS)
    M = torch.stack(mask_list).view(nF, nS, R, s)            # [F, S, R, s]
    outshare = (ph[None, None] * (~M)).sum(dim=-1)           # [F, S, R]
    tailT = (p0[None, None, None, :] * (~M)).sum(dim=-1)      # [F, S, R]
    # all (frac, selector, remainder) combinations at once; history and in-block parts are merged by
    # their row maxima (log-sum-exp merge), which equals one softmax over [history, in-block] keys
    alt = torch.stack([base, torch.full_like(lh, float("-inf"))])                 # [2, R, s]
    X = torch.where(M[:, :, None], lh[None, None, None], alt[None, None])          # [F, S, 2, R, s]
    Mh = X.max(dim=-1, keepdim=True).values
    Wh = _exp_guarded(X - Mh)
    Zh = Wh.sum(dim=-1)                                                            # [F, S, 2, R]
    Ah = (Wh.reshape(-1, s) @ vh).reshape(nF, nS, nR, R, -1)                        # [F, S, 2, R, dv]
    Mc = lc.max(dim=-1, keepdim=True).values                                       # [R, 1]
    Wc = _exp_guarded(lc - Mc)
    Zc, Ac = Wc.sum(dim=-1), Wc @ vc                                               # [R], [R, dv]
    Mh = Mh[..., 0]
    Mall = torch.maximum(Mh, Mc[:, 0])
    a, b = torch.exp(Mh - Mall), torch.exp(Mc[:, 0] - Mall)                        # <= 1, one of them = 1
    o_hat = (a[..., None] * Ah + b[..., None] * Ac) / (a * Zh + b * Zc)[..., None]
    diff = torch.linalg.norm(o_hat - ref_r, dim=-1)
    ehist = torch.linalg.norm(Ah / Zh[..., None] - ohist, dim=-1) / den_r
    perm = (1, 0, 2, 3)                                                            # -> [S, F, 2, R]
    out = {"l2": (diff / den_r).permute(*perm).double().cpu().numpy(),
           "rel": (diff / rn_r).permute(*perm).double().cpu().numpy(),
           "ehist": ehist.permute(*perm).double().cpu().numpy()}
    outshare = outshare.permute(1, 0, 2).double().cpu().numpy()
    tailT = tailT.permute(1, 0, 2).double().cpu().numpy()
    return dict(s=s, lb=lb, out=out, outshare=outshare, tailT=tailT, omh=omh.double().cpu().numpy(), m=ms)


def analyze(ctx):
    if ctx.task not in SYN_TASKS:
        raise SkipWindow("not a synthetic task")
    meta = question_meta(ctx.model).get(f"{ctx.task}_{ctx.seq_index}")
    if meta is None:
        raise SkipWindow("no question meta")
    q, k, v, scale = ctx.q, ctx.k, ctx.v, ctx.scale
    n = q.shape[0]
    qs, qlen = meta["qs"], meta["qlen"]
    if n != meta["n"] or ctx.meta["input_tokens"] != n:
        raise ValueError(f"{ctx.unit}: capture length {n} != meta N {meta['n']}")
    if qlen < R_MAIN:
        raise ValueError(f"{ctx.unit}: question has {qlen} < {R_MAIN} tokens")
    o_main, o_ext, o_cur = offsets_for(qs)
    if ctx.window != "late" or ctx.start != qs - o_cur or ctx.length != BLOCK:
        raise SkipWindow("b7_offset runs on the 'late' carrier window only")
    Lfull, ref, denom, refnorm, p_cum = prepare(q, k, v, scale, qs, R_MAIN)
    # self-check: the reference equals capsweep's dense reference of the carrier window (= block at o_cur)
    d = ctx.dense()
    ref_check = float((torch.linalg.norm(d["ref"][o_cur:o_cur + R_MAIN] - ref, dim=1) / denom).max())
    res_main = [evaluate_offset(q, k, v, scale, qs, o, R_MAIN, Lfull, ref, denom, refnorm, p_cum, n) for o in o_main]
    res_ext = [evaluate_offset(q, k, v, scale, qs, o, R_EXT, Lfull, ref, denom, refnorm, p_cum, n) for o in o_ext]

    def pack(results, key):
        return np.stack([r["out"][key] for r in results]).reshape(-1)

    vectors = {}
    for mname in METRICS:
        vectors[mname] = pack(res_main, mname)
        vectors["ext." + mname] = pack(res_ext, mname)
    vectors["outshare"] = np.stack([r["outshare"] for r in res_main]).reshape(-1)
    vectors["tailT"] = np.stack([r["tailT"] for r in res_main]).reshape(-1)
    vectors["omh"] = np.stack([r["omh"] for r in res_main]).reshape(-1)
    vectors["ext.omh"] = np.stack([r["omh"] for r in res_ext]).reshape(-1)
    vectors["m"] = np.asarray([r["m"] for r in res_main], dtype=np.float64).reshape(-1)
    vectors["ogrid"] = np.asarray(o_main, dtype=np.float64)
    vectors["lb"] = np.asarray([r["lb"] for r in res_main], dtype=np.float64)
    vectors["nhist"] = np.asarray([r["s"] for r in res_main], dtype=np.float64)
    vectors["ext.ogrid"] = np.asarray(o_ext, dtype=np.float64)
    vectors["ext.lb"] = np.asarray([r["lb"] for r in res_ext], dtype=np.float64)
    # self-checks recorded per window
    i0, ic = o_main.index(0), o_main.index(o_cur)
    r0 = res_main[i0]
    s_first = SELECTORS.index("first")
    anchor_row = dict(
        # o = 0: row qs is the block-first anchor row: its history-normalised outside mass equals T, and the
        # zero-order remainder is exact on it (c_i = 0), so l2 and ehist vanish up to rounding
        outshare_minus_T=float(np.max(np.abs(r0["outshare"][s_first, :, 0] - r0["tailT"][s_first, :, 0]))),
        zero_l2_row0=float(np.max(r0["out"]["l2"][s_first, :, 0, 0])),
        zero_ehist_row0=float(np.max(r0["out"]["ehist"][s_first, :, 0, 0])),
    )
    rc = res_main[ic]
    scalars = dict(qs=qs, qlen=qlen, o_cur=o_cur, n=n, n_main=len(o_main), n_ext=len(o_ext),
                   ref_check=ref_check, **{f"check.{a}": b for a, b in anchor_row.items()})
    f4 = FRACS.index(1 / 4)
    for sel in ("first", "max4"):
        si = SELECTORS.index(sel)
        scalars[f"head.l2.o0.{sel}.f0.25.zero"] = float(r0["out"]["l2"][si, f4, 0].mean())
        scalars[f"head.l2.ocur.{sel}.f0.25.zero"] = float(rc["out"]["l2"][si, f4, 0].mean())
    return dict(errors={}, scalars=scalars, vectors=vectors)


def unpack(npz, prefix=""):
    """Per-window npz (capsweep --save-npz) -> dict of arrays in their PACK_ORDER shapes."""
    og = npz[f"vec.{prefix}ogrid"].astype(int)
    nO, nS, nF, nR = len(og), len(SELECTORS), len(FRACS), len(REMS)
    R = R_MAIN if prefix == "" else R_EXT
    out = {"ogrid": og, "lb": npz[f"vec.{prefix}lb"].astype(int)}
    for mname in METRICS:
        out[mname] = npz[f"vec.{prefix}{mname}"].reshape(nO, nS, nF, nR, R)
    out["omh"] = npz[f"vec.{prefix}omh"].reshape(nO, R)
    if prefix == "":
        out["outshare"] = npz["vec.outshare"].reshape(nO, nS, nF, R)
        out["tailT"] = npz["vec.tailT"].reshape(nO, nS, nF, R)
        out["m"] = npz["vec.m"].reshape(nO, nF).astype(int)
        out["nhist"] = npz["vec.nhist"].astype(int)
    return out
