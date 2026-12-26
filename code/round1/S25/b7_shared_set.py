"""b7_shared_set: the shared-set analyzer of round-1 plan step S25 (capsweep analyzer, CPU).

Plugs into code/anchor/capsweep.py (``--analyzer b7=b7_shared_set:analyze``). One call handles one
(unit, window) of the capture grid. Windows (capsweep window specs):
  quarter:L                 block of L queries at floor(N/4/32)*32                    (b1 position)
  late:L                    block of L queries ending at floor(N/32)*32               (last full block)
  start=E-L:L               "pre-question" block, synthetic tasks only, ending at E = floor(qs/32)*32 - 32
                            with qs = question_start from data/wl/<run>/meta.json (E = 16320 for every
                            captured item); the analyzer checks E and raises SkipWindow elsewhere.
  L in {32, 64, 128, 256} on dev, {32, 256} on test.

Definitions (row i of the block, history = keys j < start, N = history length, m = max(1, round(f N))):
  p_ij        dense causal softmax of row i over history + in-block keys (the b1/b4 reference);
  h_i         = sum_{j<start} p_ij, history mass of row i;
  pi_ij       = p_ij / h_i, the history-conditional distribution (softmax of the history logits only);
  o_i         dense output; o_i^hist = sum_j pi_ij v_j;
  Vmax_i      cummax of ||v|| over the legal prefix of row i (the b1/b4 denominator);
  anchors     first = block row 0; prev = query start-1 (strictly causal); max4 = per-key maximum of the
              four anchor distributions at block rows 0, floor(L/3), floor(2L/3), L-1, then top-m (the e2e
              ``@a4`` selector of fd_anchor_run.ANCHOR_SETS[4] for L = 32); prevmean (overlap replication only);
  H_A         anchor exact set: top-m history keys of the anchor score (h2lab.topk_mask);
  remainders  zo = zero-order tilted summary (logits of keys outside H replaced by s_a(j) + c_i with
              c_i = scale (q_i - a).kbar_a, a = the anchor for first/prev and the block-first query for max4,
              as in anchor_gate); drop = keys outside H removed;
  own         H_i = row i's own top-m history keys; own drop = per-query top-m, rest dropped;
  e_i         = ||o_hat_i - o_i|| / Vmax_i (full error);
  e_i^hist    = ||o_hat_i^hist - o_i^hist|| / Vmax_i, o_hat^hist normalised over history only (exact H plus the
              e^{c_i}-scaled S_0/S_1 of the remainder for zo; H only for drop / own drop);
  pi_out_i    = sum_{j notin H} pi_ij (history-conditional outside share; = anchor tail mass T on the anchor row);
  capture_i   = 1 - pi_out_i; sink = history positions 0-3.

Statistics per (anchor, m): (i) per-key persistence of the anchor's top-m keys in each row's own top-m and
top-2m, stratified by anchor rank 1 / 2-8 / 9-32 / 33-m (and 1-32), unweighted and p_a-weighted, with sink and
with the sink positions removed from the anchor ranking; histograms of persistence; (ii) |cap H_i|/m and
|cup H_i|/m over the block rows, and per row the history mass from the intersection, H_A and H_i (with and
without sink); (iii) ||sum_{H_A} p_ij v_j - sum_{H_i} p_ij v_j|| / Vmax_i; (iv) h_i and e_i^hist; (v) zo and
drop errors and overlap_with_own. Plus (vi), on L = 256 blocks only: fixed-row anchor-distance sweep, rows
R = 225..255 with the anchor at block row 224 - D, D in {0, 32, 96, 224}, and prev; rows R' = 33..63 with the
anchor at block row 32, row 0 and prev; m in {N/128, N/64}; zo and drop. (vi) is computed on its own code path
(sub-batch logits, h2lab.softmax_output) so that D = 224 vs the first anchor is a real check.

Packed per-row arrays (vectors of the capsweep result; field order in the constants below):
  rows.base                  (3, L)       BASE_FIELDS
  rows.own.<tag>             (5, L)       OWN_FIELDS
  rows.<anchor>.<tag>        (7, L)       ANCHOR_FIELDS
  pers.<anchor>.<tag>        (2, 2, 2, 5) [sink kept / sink removed][own top-m / top-2m][unweighted / p_a-weighted][STRATA]
  persq.<anchor>.<tag>       (2, 4)       p_a-weighted top-2m persistence of ranks 1-32 by block quartile [sink kept / removed]
  phist.<anchor>.<tag>       (2, 2, 5, 20) key counts of persistence in 20 bins of [0, 1] (last bin closed)
  b1ov (quarter only)        (3, 6, L)    overlap_with_own for B1_ANCHORS x B1_FRACS (b1 overlap_table replication)
  vi.R                       (5, 2, 6, L_R)  VI_R_ANCHORS x VI_FRACS x VI_FIELDS, rows 225..255 (L = 256 only)
  vi.R2                      (3, 2, 6, L_R)  VI_R2_ANCHORS x VI_FRACS x VI_FIELDS, rows 33..63
  vi.arow                    (5, 2, 3)    in-block anchors VI_AROW x VI_FRACS x [|pi_out - T|, e^hist zo, e zo] on the anchor row
Errors (for the capsweep summary): <anchor>.<tag>.zo, <anchor>.<tag>.drop, own.<tag>.drop (full error).
All arrays are returned as float32 (the npz stays small); summary statistics are computed by capsweep.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

import h2lab

try:
    from capsweep import SkipWindow
except Exception:  # pragma: no cover
    class SkipWindow(Exception):
        pass

REPO = Path(__file__).resolve().parents[3]
RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
SYNTH = ("niah", "vt", "fwe")
SINK = 4                                   # history positions 0..3
FRACS_MAIN = (1 / 128, 1 / 64)
FRAC_Q = 1 / 4
ANCHOR_FRACS = {"first": FRACS_MAIN + (FRAC_Q,), "prev": FRACS_MAIN, "max4": FRACS_MAIN + (FRAC_Q,)}
ANCHORS = ("first", "prev", "max4")
B1_ANCHORS = ("first", "prev", "prevmean")
B1_FRACS = (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8)
STRATA = ((0, 1), (1, 8), (8, 32), (32, None), (0, 32))          # rank ranges [lo, hi), None = m
STRATA_NAMES = ("1", "2-8", "9-32", "33-m", "1-32")
NBINS = 20
BASE_FIELDS = ("h", "pi_sink", "qrow")
OWN_FIELDS = ("hist_drop", "pi_in", "pi_in_nosink", "pi_inter", "pi_inter_nosink")
ANCHOR_FIELDS = ("hist_zo", "hist_drop", "pi_out", "pi_in_nosink", "p_out", "overlap", "contrib")
VI_FRACS = FRACS_MAIN
VI_FIELDS = ("full_zo", "full_drop", "hist_zo", "hist_drop", "pi_out", "overlap")
VI_R = (225, 256)
VI_R_ANCHORS = ("D0", "D32", "D96", "D224", "prev")            # anchor rows 224, 192, 128, 0, prev
VI_R_ROWS = {"D0": 224, "D32": 192, "D96": 128, "D224": 0, "prev": None}
VI_R2 = (33, 64)
VI_R2_ANCHORS = ("row32", "row0", "prev")
VI_R2_ROWS = {"row32": 32, "row0": 0, "prev": None}
VI_AROW = (224, 192, 128, 32, 0)


def tag(frac):
    return f"f{frac:.6f}"


def mcount(frac, nh):
    return max(1, int(round(frac * nh)))


def max4_rows(L):
    return (0, L // 3, (2 * L) // 3, L - 1)


@lru_cache(maxsize=None)
def question_starts(model):
    with open(REPO / "data" / "wl" / RUNS[model] / "meta.json") as fh:
        return {r["seq_id"]: int(r["question_start"]) for r in json.load(fh)}


def prequestion_end(qs):
    return (qs // 32) * 32 - 32


def position_of(ctx):
    """'quarter' | 'late' | 'preq' (raises SkipWindow for a custom window that is not the pre-question block)."""
    w = ctx.window
    if w.startswith("quarter"):
        return "quarter"
    if w.startswith("late"):
        return "late"
    if ctx.task not in SYNTH:
        raise SkipWindow("preq_not_synthetic")
    qs = question_starts(ctx.model)[f"{ctx.task}_{ctx.seq_index}"]
    if ctx.stop != prequestion_end(qs):
        raise SkipWindow("preq_end_mismatch")
    return "preq"


def anchor_stats(kh, a, scale):
    sa = scale * (kh @ a)
    lse = torch.logsumexp(sa, dim=0)
    wa = torch.exp(sa - lse)
    kbar = wa @ kh
    return sa, wa, kbar, lse


def f32(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def own_thresholds(lh, ks):
    """k-th largest history logit of every row for each k in ks (dict k -> (L,)). Small k from one sorted topk,
    large k (> N/8) from kthvalue."""
    nh = lh.shape[1]
    ks = sorted(set(min(int(k), nh) for k in ks))
    small = [k for k in ks if k <= max(1, nh // 8)]
    out = {}
    if small:
        vals = torch.topk(lh, k=max(small), dim=1, sorted=True).values
        for k in small:
            out[k] = vals[:, k - 1]
    for k in ks:
        if k not in out:
            out[k] = torch.kthvalue(lh, nh - k + 1, dim=1).values
    return out


def persistence(score, idx, own_m, own_2m, L):
    """idx: anchor's top-m keys in descending score order (m,). Returns
    pers (2 k, 2 weights, 5 strata), persq (4,) weighted top-2m persistence of ranks 1-32 by block quartile,
    hist (2 k, 5 strata, NBINS) counts."""
    m = idx.shape[0]
    w = score[idx].double()
    pm = own_m[:, idx].double()             # (L, m)
    p2 = own_2m[:, idx].double()
    per = torch.stack([pm.mean(dim=0), p2.mean(dim=0)])        # (2, m)
    pers = np.full((2, 2, len(STRATA)), np.nan)
    hist = np.zeros((2, len(STRATA), NBINS))
    edges = np.linspace(0, 1, NBINS + 1)
    for s, (lo, hi) in enumerate(STRATA):
        hi = m if hi is None else min(hi, m)
        if hi <= lo:
            continue
        for k in range(2):
            x = per[k, lo:hi]
            ww = w[lo:hi]
            pers[k, 0, s] = float(x.mean())
            pers[k, 1, s] = float((x * ww).sum() / ww.sum()) if float(ww.sum()) > 0 else float(x.mean())
            xs = x.cpu().numpy()
            b = np.clip(np.searchsorted(edges, xs, side="right") - 1, 0, NBINS - 1)
            hist[k, s] = np.bincount(b, minlength=NBINS)
    persq = np.full(4, np.nan)
    hi = min(32, m)
    ww = w[:hi]
    for qi in range(4):
        r0, r1 = qi * L // 4, (qi + 1) * L // 4
        x = p2[r0:r1, :hi].mean(dim=0)
        persq[qi] = float((x * ww).sum() / ww.sum()) if float(ww.sum()) > 0 else float(x.mean())
    return pers, persq, hist


def analyze(ctx):
    pos = position_of(ctx)
    d = ctx.dense()
    q, scale = ctx.q, ctx.scale
    start, L, stop = ctx.start, ctx.length, ctx.stop
    qw, kh, vh, vc, lh, lc = d["qw"], d["kh"], d["vh"], d["vc"], d["lh"], d["lc"]
    nh, denom, p_ref = d["nh"], d["denom"], d["p_ref"]
    zero = torch.zeros((), dtype=lh.dtype)
    h = p_ref[:, :nh].sum(dim=1)
    rowmax = lh.max(dim=1).values
    E = torch.exp(lh - rowmax[:, None])                        # history part, shift = row max
    Es = E.sum(dim=1)
    o_hist = (E @ vh) / Es[:, None]
    mc = lc.max(dim=1).values
    ec = torch.exp(lc - mc[:, None])
    Nc, Zc = ec @ vc, ec.sum(dim=1)

    def combine(mh, num, den):
        """full output from a history part (num, den) taken with shift mh and the exact in-block part."""
        x = torch.maximum(mh, mc)
        ah, ac = torch.exp(mh - x), torch.exp(mc - x)
        return (ah[:, None] * num + ac[:, None] * Nc) / (ah * den + ac * Zc)[:, None]

    def herr(o):
        return torch.linalg.norm(o - o_hist, dim=1) / denom

    qrow = torch.zeros(L, dtype=lh.dtype)
    if ctx.task in SYNTH:
        qs = question_starts(ctx.model)[f"{ctx.task}_{ctx.seq_index}"]
        qrow = (torch.arange(start, stop) >= qs).to(lh.dtype)
    ns = min(SINK, nh)
    pi_sink = E[:, :ns].sum(dim=1) / Es
    errors, vectors = {}, {}
    scalars = dict(history=nh, position=pos, L=L, sink=SINK)
    vectors["rows.base"] = f32(torch.stack([h, pi_sink, qrow]))

    # own (per-query) sets from row thresholds
    fr_all = sorted(set(f for a in ANCHORS for f in ANCHOR_FRACS[a]))
    ks = {mcount(f, nh) for f in fr_all} | {2 * mcount(f, nh) for f in fr_all}
    if pos == "quarter":
        ks |= {mcount(f, nh) for f in B1_FRACS}
    thr = own_thresholds(lh, ks)
    masks = {}

    def own_mask(k):
        k = min(k, nh)
        if k not in masks:
            mk = lh >= thr[k][:, None]
            masks[k] = mk
            scalars.setdefault("own_tie_rows", 0)
            scalars["own_tie_rows"] += int((mk.sum(dim=1) != k).sum())
        return masks[k]

    own = {}
    for frac in fr_all:
        t = tag(frac)
        m = mcount(frac, nh)
        om, o2 = own_mask(m), own_mask(2 * m)
        Em = torch.where(om, E, zero)
        num, den = Em @ vh, Em.sum(dim=1)
        errors[f"own.{t}.drop"] = f32(ctx.err(combine(rowmax, num, den)))
        inter, union = om.all(dim=0), om.any(dim=0)
        ii = torch.nonzero(inter).flatten()
        ii_ns = ii[ii >= SINK]
        vectors[f"rows.own.{t}"] = f32(torch.stack([
            herr(num / den[:, None]), den / Es, (den - Em[:, :ns].sum(dim=1)) / Es,
            E[:, ii].sum(dim=1) / Es, E[:, ii_ns].sum(dim=1) / Es]))
        own[frac] = (om, o2, m, num / Es[:, None])
        scalars[f"{t}.m"] = m
        scalars[f"own.{t}.inter_frac"] = float(inter.sum()) / m
        scalars[f"own.{t}.union_frac"] = float(union.sum()) / m
        scalars[f"own.{t}.inter_frac_nosink"] = float(ii_ns.numel()) / m
        scalars[f"own.{t}.union_frac_nosink"] = float(union[SINK:].sum()) / m

    # anchors: selection score, tilt anchor (remainder) statistics
    sa0, wa0, kbar0, lse0 = anchor_stats(kh, qw[0], scale)
    ap = q[start - 1]
    sap, wap, kbarp, lsep = anchor_stats(kh, ap, scale)
    c0 = scale * ((qw - qw[0]) @ kbar0)
    cp = scale * ((qw - ap) @ kbarp)
    m4 = wa0.clone()
    for r in max4_rows(L)[1:]:
        m4 = torch.maximum(m4, anchor_stats(kh, qw[r], scale)[1])
    specs = {"first": (wa0, wa0, c0, lse0), "prev": (wap, wap, cp, lsep), "max4": (m4, wa0, c0, lse0)}
    main = {}
    for an in ANCHORS:
        score, wt, c, lse = specs[an]
        for frac in ANCHOR_FRACS[an]:
            t = tag(frac)
            om, o2, m, own_pi_v = own[frac]
            idx = torch.topk(score, k=min(m, nh)).indices
            H = torch.zeros(nh, dtype=torch.bool)
            H[idx] = True
            notH = ~H
            lhH, vH = lh[:, idx], vh[idx]
            mH = lhH.max(dim=1).values
            T = torch.where(notH, wt, zero).sum()
            S1 = torch.where(notH, wt, zero) @ vh
            # zero-order: remainder = e^{c_i + lse} (T, S1); log weight B
            B = c + lse + torch.log(torch.clamp(T, min=1e-38))
            Mz = torch.maximum(mH, B)
            EH = torch.exp(lhH - Mz[:, None])
            r = torch.exp(B - Mz)
            num_z = EH @ vH + r[:, None] * (S1 / torch.clamp(T, min=1e-38))[None, :]
            den_z = EH.sum(dim=1) + r
            ED = torch.exp(lhH - mH[:, None])
            num_d, den_d = ED @ vH, ED.sum(dim=1)
            e_zo = ctx.err(combine(Mz, num_z, den_z))
            e_dr = ctx.err(combine(mH, num_d, den_d))
            errors[f"{an}.{t}.zo"] = f32(e_zo)
            errors[f"{an}.{t}.drop"] = f32(e_dr)
            EHr = torch.exp(lhH - rowmax[:, None])                 # = E[:, idx]
            pi_in = EHr.sum(dim=1) / Es
            pi_out = 1 - pi_in
            keep_ns = idx >= SINK
            contrib = h * torch.linalg.norm((EHr @ vH) / Es[:, None] - own_pi_v, dim=1) / denom
            rows = torch.stack([herr(num_z / den_z[:, None]), herr(num_d / den_d[:, None]), pi_out,
                                EHr[:, keep_ns].sum(dim=1) / Es, h * pi_out,
                                om[:, idx].sum(dim=1).to(lh.dtype) / m, contrib])
            vectors[f"rows.{an}.{t}"] = f32(rows)
            main[(an, frac)] = dict(e_zo=np.asarray(e_zo), e_dr=np.asarray(e_dr), rows=rows.double().cpu().numpy())
            scalars[f"{an}.{t}.tail"] = float(T)
            # (i) persistence, with sink and with the sink positions removed from the anchor ranking
            sc_ns = score.clone()
            sc_ns[:ns] = float("-inf")
            idx_ns = torch.topk(sc_ns, k=min(m, nh - ns)).indices
            p_a, pq_a, hs_a = persistence(score, idx, om, o2, L)
            p_b, pq_b, hs_b = persistence(score, idx_ns, om, o2, L)
            vectors[f"pers.{an}.{t}"] = f32(np.stack([p_a, p_b]))
            vectors[f"persq.{an}.{t}"] = f32(np.stack([pq_a, pq_b]))
            vectors[f"phist.{an}.{t}"] = f32(np.stack([hs_a, hs_b]))
            scalars[f"{an}.{t}.sink_in_H"] = int(H[:ns].sum())
    t0 = tag(FRACS_MAIN[0])
    scalars["anchor_row0_identity"] = float(abs(main[("first", FRACS_MAIN[0])]["rows"][2, 0] - scalars[f"first.{t0}.tail"]))
    scalars["anchor_row0_ehist_zo"] = float(main[("first", FRACS_MAIN[0])]["rows"][0, 0])
    scalars["anchor_row0_efull_zo"] = float(main[("first", FRACS_MAIN[0])]["e_zo"][0])

    # b1 overlap_table replication (quarter blocks only)
    if pos == "quarter":
        a_pm = q[start - 32:start].mean(dim=0)
        ws = {"first": wa0, "prev": wap, "prevmean": anchor_stats(kh, a_pm, scale)[1]}
        b1 = np.zeros((len(B1_ANCHORS), len(B1_FRACS), L), dtype=np.float32)
        for fi, frac in enumerate(B1_FRACS):
            m = mcount(frac, nh)
            om = own_mask(m)
            for ai, an in enumerate(B1_ANCHORS):
                idx = torch.topk(ws[an], k=min(m, nh)).indices
                b1[ai, fi] = f32(om[:, idx].sum(dim=1).double() / m)
        vectors["b1ov"] = b1

    # (vi) fixed-row anchor-distance sweep on L = 256 blocks
    if L == 256:
        vr, vr2, arow, chk = fixed_rows(ctx, d, main)
        vectors["vi.R"], vectors["vi.R2"], vectors["vi.arow"] = vr, vr2, arow
        scalars.update(chk)
    return dict(errors=errors, scalars=scalars, vectors=vectors)


def fixed_rows(ctx, d, main):
    """(vi) on its own code path (b1_block style): sub-batch logits, explicit mixed logits and
    h2lab.softmax_output for the full output, torch.softmax for the history-normalised one."""
    q, scale, start = ctx.q, ctx.scale, ctx.start
    qw, kh, vh, kc, vc, denom = d["qw"], d["kh"], d["vh"], d["kc"], d["vc"], d["denom"]
    L, nh = qw.shape[0], kh.shape[0]
    legal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    ref_all = d["ref"]

    def b1_anchor(a):
        sa = scale * (kh @ a)
        wa = torch.softmax(sa, dim=0)
        return sa, wa, wa @ kh

    def rowset(r0, r1, anchors):
        rs = torch.arange(r0, r1)
        qr = qw[rs]
        lhr = scale * qr @ kh.T
        lcr = scale * qr @ kc.T
        lcr = torch.where(legal[rs], lcr, torch.full_like(lcr, float("-inf")))
        ref = ref_all[rs]
        pir = torch.softmax(lhr, dim=1)
        o_hist = pir @ vh
        den = denom[rs]
        ninf = torch.full_like(lhr, float("-inf"))
        owns = {frac: h2lab.topk_mask(lhr, mcount(frac, nh)) for frac in VI_FRACS}
        out = np.zeros((len(anchors), len(VI_FRACS), len(VI_FIELDS), r1 - r0), dtype=np.float32)
        for ai, (aname, arow_) in enumerate(anchors):
            a = q[start - 1] if arow_ is None else qw[arow_]
            sa, wa, kbar = b1_anchor(a)
            base = sa[None, :] + scale * ((qr - a) @ kbar)[:, None]
            for fi, frac in enumerate(VI_FRACS):
                m = mcount(frac, nh)
                H = h2lab.topk_mask(wa, m)[None, :]
                vals = []
                mixed = [torch.where(H, lhr, base), torch.where(H, lhr, ninf)]
                for mx in mixed:
                    full, _ = h2lab.softmax_output(mx, lcr, vh, vc)
                    vals.append(torch.linalg.norm(full - ref, dim=1) / den)
                for mx in mixed:
                    oh = torch.softmax(mx, dim=1) @ vh
                    vals.append(torch.linalg.norm(oh - o_hist, dim=1) / den)
                vals.append((pir * (~H)).sum(dim=1))
                vals.append((owns[frac] & H).sum(dim=1).double() / m)
                out[ai, fi] = f32(torch.stack([x.to(torch.float64) for x in vals]))
        return out

    vr = rowset(*VI_R, [(a, VI_R_ROWS[a]) for a in VI_R_ANCHORS])
    vr2 = rowset(*VI_R2, [(a, VI_R2_ROWS[a]) for a in VI_R2_ANCHORS])
    # anchor-row identities for every in-block anchor: pi_out(anchor row) = T and e^hist_zo = e_zo = 0
    arow = np.zeros((len(VI_AROW), len(VI_FRACS), 3), dtype=np.float32)
    for ai, r in enumerate(VI_AROW):
        a = qw[r]
        sa, wa, kbar = b1_anchor(a)
        lhr = scale * qw[r:r + 1] @ kh.T
        lcr = torch.where(legal[r:r + 1], scale * qw[r:r + 1] @ kc.T, torch.tensor(float("-inf")))
        base = sa[None, :] + scale * ((qw[r:r + 1] - a) @ kbar)[:, None]
        for fi, frac in enumerate(VI_FRACS):
            m = mcount(frac, nh)
            H = h2lab.topk_mask(wa, m)[None, :]
            T = float(1 - (wa * H[0]).sum())
            pio = float((torch.softmax(lhr, dim=1) * (~H)).sum())
            mixed = torch.where(H, lhr, base)
            oh = torch.softmax(mixed, dim=1) @ vh
            ehist = float(torch.linalg.norm(oh - torch.softmax(lhr, dim=1) @ vh) / denom[r])
            full, _ = h2lab.softmax_output(mixed, lcr, vh, vc)
            efull = float(torch.linalg.norm(full[0] - ref_all[r]) / denom[r])
            arow[ai, fi] = (abs(pio - T), ehist, efull)
    # D = 224 (anchor = block row 0) and prev on rows R must equal the main first / prev arrays row by row
    chk = {}
    r0, r1 = VI_R
    for aname, main_an in (("D224", "first"), ("prev", "prev")):
        ai = VI_R_ANCHORS.index(aname)
        md = 0.0
        for fi, frac in enumerate(VI_FRACS):
            mm = main[(main_an, frac)]
            ref = np.stack([mm["e_zo"][r0:r1], mm["e_dr"][r0:r1], mm["rows"][0, r0:r1], mm["rows"][1, r0:r1],
                            mm["rows"][2, r0:r1], mm["rows"][5, r0:r1]])
            md = max(md, float(np.abs(vr[ai, fi].astype(np.float64) - ref).max()))
        chk[f"vi_check_{aname}_vs_{main_an}_maxabs"] = md
    r0, r1 = VI_R2
    for aname, main_an in (("row0", "first"), ("prev", "prev")):
        ai = VI_R2_ANCHORS.index(aname)
        md = 0.0
        for fi, frac in enumerate(VI_FRACS):
            mm = main[(main_an, frac)]
            ref = np.stack([mm["e_zo"][r0:r1], mm["e_dr"][r0:r1], mm["rows"][0, r0:r1], mm["rows"][1, r0:r1],
                            mm["rows"][2, r0:r1], mm["rows"][5, r0:r1]])
            md = max(md, float(np.abs(vr2[ai, fi].astype(np.float64) - ref).max()))
        chk[f"vi_check_R2_{aname}_vs_{main_an}_maxabs"] = md
    chk["vi_arow_max_pi_minus_T"] = float(arow[..., 0].max())
    chk["vi_arow_max_ehist_zo"] = float(arow[..., 1].max())
    chk["vi_arow_max_efull_zo"] = float(arow[..., 2].max())
    return vr, vr2, arow, chk
