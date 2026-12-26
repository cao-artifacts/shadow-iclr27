#!/usr/bin/env python3
"""propE_bruteforce.py - per-operation simulation of the two-pass fused anchor-gated prefill that
code/tools/cost_propE.py models in closed form (Proposition E).

It *executes* the design on small tensors (float64 arithmetic, storage sizes as in the model: K/V/Q/O
at B bytes per element, scores and states fp32, indices int32) and increments a counter at every
multiply-accumulate, HBM read/write, exponential, row normalization and temporary HBM allocation as it
happens.  The output is the attention output of the operator, so the design can be checked against
code/anchor/anchor_gate.gate_layer, and the counters against the closed forms.  Nothing here imports
cost_propE: the two are independent.

Design (see cost_propE.py): pass 1 streams the history of a group of G blocks once for the g query heads
of one KV head (anchor rows with online logsumexp; block-first anchor accumulates k-bar and [S0, S1] over
all keys; raw scores written); selection (combining pass if n_a > 1, then a radix select that reads the
fp32 scores P times, the last read emitting the indices); pass 2 per block gathers the union of the g
heads' exact sets once, reads the in-block K/V, and runs each row's softmax over [exact set, causal
keys, remainder key]; the remainder is the pass-1 state minus the block-first row's exact-set
accumulator, which starts its running maximum at the pass-1 maximum so that both are on one scale.
Counting conventions = cost_propE.py (App. G MAC conventions; online-softmax
rescalings, the O(1) per-block log/reciprocal and selection compares are not counted).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np


class Counter:
    def __init__(self):
        self.mac = defaultdict(int)
        self.byt = defaultdict(int)
        self.exp = defaultdict(int)
        self.live = 0
        self.group_peaks = []
        self.sel_passes = []
        self.unions = {}           # block start -> gathered union size

    def alloc(self, nbytes):
        self.live += nbytes
        return nbytes

    def free(self, nbytes):
        self.live -= nbytes


def _okey(x):
    """scores -> uint32 keys with the order of their fp32 values (IEEE-754 sign/magnitude flip), as a
    radix select over the stored fp32 scores sees them."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32)
    neg = (b >> np.uint32(31)) == 1
    return np.where(neg, ~b, b | np.uint32(1 << 31))


def radix_topm(vals, m, P, ctr):
    """Top-m (largest; ties at the threshold broken by index) of the fp32 scores vals by an MSD radix
    select with P - 1 histogram passes (digit width ceil(32/(P-1)) bits: 32, 16, 11 for P = 2, 3, 4) and
    one emission pass; every pass reads all len(vals) fp32 scores once.  The histogram is a dict here:
    its size (2^width counters, recorded in ctr.hist_bits) is an on-chip matter the traffic count does
    not model -- P = 4 is a plain 11-bit radix select (2,048 counters), P = 2 an idealized select whose
    boundary bucket after one pass fits on chip.  Returns the selected indices (writes m int32)."""
    n = len(vals)
    keys = [int(x) for x in _okey(vals)]
    npass = P - 1
    w = -(-32 // npass)
    ctr.hist_bits = max(getattr(ctr, "hist_bits", 0), w)
    prefix, pbits, need = 0, 0, m
    for p in range(npass):
        ctr.byt["sel_pass_read"] += 4 * n
        shift = max(32 - (p + 1) * w, 0)
        width = 32 - shift - pbits
        hist = {}
        for kk in keys:
            if pbits and (kk >> (32 - pbits)) != prefix:
                continue
            dig = (kk >> shift) & ((1 << width) - 1)
            hist[dig] = hist.get(dig, 0) + 1
        cum = 0
        for dig in sorted(hist, reverse=True):
            if cum + hist[dig] >= need:
                need -= cum
                prefix = (prefix << width) | dig
                pbits += width
                break
            cum += hist[dig]
    assert pbits == 32
    thr = prefix
    ctr.byt["sel_pass_read"] += 4 * n                         # emission pass
    out = [i for i in range(n) if keys[i] > thr]
    out += [i for i in range(n) if keys[i] == thr][:need]
    assert len(out) == m
    ctr.byt["index_write"] += 4 * m
    return out


def _dense_tile(q, k, v, s, rows, beta, B, ctr, out):
    g, _, d = q.shape
    dv = v.shape[1]
    ctr.byt["dense_q"] += g * rows * B * d
    ctr.byt["dense_kv"] += (s + rows) * B * (d + dv)
    for h in range(g):
        for i in range(rows):
            qi = q[h, s + i]
            lg = []
            for j in range(s + i + 1):
                lg.append(beta * float(qi @ k[j]))
                ctr.mac["dense_qk"] += d
            M = max(lg)
            acc = np.zeros(dv)
            lsum = 0.0
            for j, x in enumerate(lg):
                wgt = math.exp(x - M)
                ctr.exp["dense_exp"] += 1
                acc += wgt * v[j]
                ctr.mac["dense_av"] += dv
                lsum += wgt
            out[h, s + i] = acc / lsum
            ctr.exp["dense_row_normalization"] += 1
    ctr.byt["dense_o"] += g * rows * B * dv


def _blocks(n, L, frac, m_abs):
    nb, tail = divmod(n, L)
    dense, gated = [(0, min(L, n))], []
    for b in range(1, nb):
        s = b * L
        if m_abs is not None:
            if s <= m_abs:
                dense.append((s, L))
            else:
                gated.append((s, m_abs))
        else:
            m = int(round(float(s) * float(frac)))
            gated.append((s, min(max(1, m), s)))
    if tail and nb > 0:
        dense.append((nb * L, tail))
    return dense, gated


def simulate(q, k, v, *, L, anchors, frac=None, m_abs=None, remainder="mean", G=1, P=2, B=2, reuse=False,
             beta=None):
    """q [g, n, d], k [n, d], v [n, d_v]: one KV head with g query heads.  anchors: positions in the
    block (0 must be one of them: the block-first row gives the tilt and the remainder).
    Returns (out [g, n, d_v], Counter)."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    g, n, d = q.shape
    dv = v.shape[1]
    anchors = list(anchors)
    assert anchors[0] == 0 and len(set(anchors)) == len(anchors) and max(anchors) < L
    n_a = len(anchors)
    multi = n_a > 1
    mean = remainder == "mean"
    beta = d ** -0.5 if beta is None else beta
    ctr = Counter()
    out = np.zeros((g, n, dv))
    dense, gated = _blocks(n, L, frac, m_abs)
    for s, rows in dense:
        _dense_tile(q, k, v, s, rows, beta, B, ctr, out)
    st_w = (d + dv + 2 if mean else 0) + (n_a if multi else 0)
    st_r = d + dv + 2 if mean else 0
    for gi in range(0, len(gated), G):
        grp = gated[gi:gi + G]
        # ---------------- pass 1: one stream of the history for the g heads and the G blocks
        tmp = 0
        S = {}          # (h, bi) -> dict(scores [n_a, s], M [n_a], Z [n_a], S0, S1, kacc)
        for h in range(g):
            for bi, (s, m) in enumerate(grp):
                ctr.byt["q_anchor"] += n_a * B * d
                tmp += ctr.alloc(4 * n_a * s)
                S[(h, bi)] = dict(sc=np.zeros((n_a, s)), M=[-math.inf] * n_a, Z=[0.0] * n_a,
                                  S0=0.0, S1=np.zeros(dv), kacc=np.zeros(d))
        n_last = max(s for s, _ in grp)
        for j in range(n_last):
            ctr.byt["kv_stream"] += B * (d + dv)
            kj, vj = k[j], v[j]
            for h in range(g):
                for bi, (s, m) in enumerate(grp):
                    if j >= s:
                        continue
                    st = S[(h, bi)]
                    for ai, a in enumerate(anchors):
                        x = beta * float(q[h, s + a] @ kj)
                        ctr.mac["anchor_qk"] += d
                        st["sc"][ai, j] = x
                        ctr.byt["scores_write"] += 4
                        if x > st["M"][ai]:                      # online rescale: not counted
                            r = math.exp(st["M"][ai] - x) if st["M"][ai] > -math.inf else 0.0
                            st["Z"][ai] *= r
                            if ai == 0:
                                st["S0"] *= r
                                st["S1"] *= r
                                st["kacc"] *= r
                            st["M"][ai] = x
                        wgt = math.exp(x - st["M"][ai])
                        ctr.exp["anchor_exp"] += 1
                        if ai == 0 and mean:
                            st["kacc"] += wgt * kj
                            ctr.mac["kbar"] += d
                            st["S1"] += wgt * vj
                            st["S0"] += wgt
                            ctr.mac["states_all_keys"] += dv + 1
                            st["Z"][ai] = st["S0"]             # the block-first running sum is S0
                        else:
                            st["Z"][ai] += wgt                  # running denominator: not a MAC
        for h in range(g):
            for bi, (s, m) in enumerate(grp):
                ctr.byt["state_write"] += 4 * st_w
                tmp += ctr.alloc(4 * st_w)
        # ---------------- selection, per head and block
        sel = {}
        for h in range(g):
            for bi, (s, m) in enumerate(grp):
                st = S[(h, bi)]
                lse = [st["M"][ai] + math.log(st["Z"][ai]) for ai in range(n_a)]
                if multi:
                    ctr.byt["sel_combine_read"] += 4 * n_a                       # the n_a logsumexps
                    t = np.empty(s)
                    for j in range(s):
                        ctr.byt["sel_combine_read"] += 4 * n_a
                        t[j] = max(st["sc"][ai, j] - lse[ai] for ai in range(n_a))
                        ctr.byt["sel_combine_write"] += 4
                    tmp += ctr.alloc(4 * s)
                else:
                    t = st["sc"][0]
                idx = radix_topm(t, m, P, ctr)
                tmp += ctr.alloc(4 * m)
                ctr.sel_passes.append((1 if multi else 0) + P)
                sel[(h, bi)] = idx
                st["lse"] = lse
        ctr.group_peaks.append(ctr.live)
        # ---------------- pass 2, per block
        for bi, (s, m) in enumerate(grp):
            U = sorted(set().union(*[set(sel[(h, bi)]) for h in range(g)]))
            ctr.unions[s] = len(U)
            ctr.byt["kv_gather"] += len(U) * B * (d + dv)
            ctr.byt["kv_inblock"] += L * B * (d + dv)
            for h in range(g):
                st = S[(h, bi)]
                H = sel[(h, bi)]
                ctr.byt["q_block"] += L * B * d
                ctr.byt["index_read"] += 4 * m
                ctr.byt["state_read"] += 4 * st_r
                if reuse:
                    ctr.byt["reuse_score_read"] += 4 * n_a * m
                rowM, rowl, rowacc = [], [], []
                for i in range(L):
                    qi = q[h, s + i]
                    M, lsum, acc = -math.inf, 0.0, np.zeros(dv)
                    if i == 0 and mean:
                        M = st["M"][0]        # start at the pass-1 maximum: exact-set sums on the scale of (S0, S1)
                    for j in H:
                        if reuse and i in anchors:
                            x = st["sc"][anchors.index(i), j]              # stored pass-1 logit
                        else:
                            x = beta * float(qi @ k[j])
                            ctr.mac["exact_qk"] += d
                        if x > M:
                            r = math.exp(M - x) if M > -math.inf else 0.0
                            lsum *= r
                            acc *= r
                            M = x
                        wgt = math.exp(x - M)
                        ctr.exp["block_exp"] += 1
                        acc += wgt * v[j]
                        ctr.mac["exact_av"] += dv
                        lsum += wgt
                    rowM.append(M)
                    rowl.append(lsum)
                    rowacc.append(acc)
                if mean:
                    # exact-set part of [S0, S1] = block-first row's accumulator; it started at the pass-1 max
                    # and its logits (the anchor logits) never exceed it, so no rescaling is needed
                    assert rowM[0] == st["M"][0]
                    S0o = st["S0"] - rowl[0]
                    S1o = st["S1"] - rowacc[0]
                    T_forced0 = m >= s
                    kbar = st["kacc"] / st["S0"]
                    qa_kbar = float(q[h, s] @ kbar)
                for i in range(L):
                    qi = q[h, s + i]
                    M, lsum, acc = rowM[i], rowl[i], rowacc[i]
                    for jj in range(s, s + i + 1):
                        x = beta * float(qi @ k[jj])
                        ctr.mac["causal_qk"] += d
                        if x > M:
                            r = math.exp(M - x) if M > -math.inf else 0.0
                            lsum *= r
                            acc = acc * r
                            M = x
                        wgt = math.exp(x - M)
                        ctr.exp["block_exp"] += 1
                        acc = acc + wgt * v[jj]
                        ctr.mac["causal_av"] += dv
                        lsum += wgt
                    if mean:
                        ci = beta * (float(qi @ kbar) - qa_kbar)
                        ctr.mac["per_query_tilt"] += d
                        if T_forced0 or S0o <= 0.0:
                            wgt, mu = 0.0, np.zeros(dv)
                            ctr.exp["block_exp"] += 1
                        else:
                            lam = math.log(S0o) + st["M"][0] + ci      # log S0 (absolute) + c_i
                            mu = S1o / S0o
                            if lam > M:
                                r = math.exp(M - lam)
                                lsum *= r
                                acc = acc * r
                                M = lam
                            wgt = math.exp(lam - M)
                            ctr.exp["block_exp"] += 1
                        acc = acc + wgt * mu
                        lsum += wgt
                        ctr.mac["remainder_merge"] += dv + 1
                    out[h, s + i] = acc / lsum
                    ctr.exp["row_normalization"] += 1
                ctr.byt["o_write"] += L * B * dv
        ctr.free(tmp)
        assert ctr.live == 0
    return out, ctr
