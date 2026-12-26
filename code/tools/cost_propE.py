#!/usr/bin/env python3
"""cost_propE.py - Proposition E: closed-form cost of a two-pass fused implementation of the
anchor-gated block (paper App. G), and H100 roofline bounds of a whole prefill.

Extension of code/tools/cost_ledger.py (S09).  The MAC ledger (eq:app_cost_ours, tab:app_cost)
is imported from cost_ledger unchanged; this module adds, for one fused *design*,
  * HBM bytes per block (and per group of G blocks, per KV head of g query heads),
  * temporary HBM memory live between the passes,
  * read/write volume and number of passes of the top-m selection,
  * exponential and row-normalization counts,
  * the GQA gather interval,
and evaluates roofline time bounds for whole prefills under two L2 assumptions, against a nominal
FlashAttention-style dense kernel.  It never touches results/cost/cost_ledger.json (S09 keeps that
file byte-identical).

THE DESIGN (one query head, block of L queries, history of N keys, exact set of m keys)
  pass 1  stream the history K and V once: the n_a anchor rows score every key (online
          logsumexp), the block-first anchor accumulates k-bar and the full-history zero-order
          states [S0, S1] = sum_j e^{s_a(j)} [1, v_j]; the raw anchor scores are written to HBM (fp32).
  select  n_a > 1: one combining pass t(j) = max_a (s_a(j) - lse_a) (same order as max_a p_a(j));
          then P >= 2 radix/histogram passes over the fp32 scores, the last one writing the m
          selected indices (int32).  n_a = 1 selects on the raw scores (no combining pass).
  pass 2  gather the m selected keys/values, read the L in-block keys/values, run the block
          softmax over [exact set, causal in-block keys, one virtual remainder key].  The
          remainder is the full-history state minus its part on the exact set; that part is a
          by-product of the block-first query's exact-set softmax (its logits on the exact set
          are the anchor logits), so it costs no MACs.
  GQA     the g query heads of one KV head are processed together: pass 1 streams the history
          once for the g heads; each head selects its own set (anchor_gate.py:436-449 expands
          GQA and selects per head), so pass 2 gathers the union of the g sets, u rows with
          m <= u <= min(N, g*m).
  G       per_block_selection: G consecutive blocks share one pass-1 stream (each block keeps its
          anchor rows, selection, gather and remainder: the operator of the paper);
          shared_selection: one selection, gather and remainder state serve the G*L queries,
          i.e. the operator at block size G*L (not the operator we measured unless G*L = 32).

LEDGERS (never mixed; every item says which one it belongs to and which bound it enters)
  MAC     multiply-accumulates of the products, App. G conventions (dot products and weighted
          vector accumulations; the scalar weight sums of S0 and of the remainder merge are
          counted as in eq:app_cost_ours, running softmax denominators are not).  FLOPs = 2 MAC.
          `mac_ledger` = eq:app_cost_ours (Table 8, bit-exact); `mac_two_pass` = the design
          (+ (d_v+1) m: the states are accumulated over all N keys); `reuse` variants take the
          anchor rows' exact-set logits from the stored scores (- n_a d m MACs, + 4 n_a m bytes).
  bytes   HBM bytes; K/V/Q/O at B bytes per element, scores/states fp32, indices int32.
  exp     exponentials that enter a softmax numerator (anchor rows: one per history key; block
          rows: one per exact, causal and remainder key) plus one reciprocal per row
          normalization; bound by the special-function (MUFU) throughput.
  not counted: online-softmax rescalings (as for dense), selection comparisons and histogram
          updates (integer ops), O(1)-per-block log S0 and 1/Z of k-bar, index arithmetic,
          causal masking, on-chip histogram buffers.

Usage (from the repository root):
  python3 code/tools/cost_propE.py --out results/efficiency/roofline.json [--md FILE] [--tex FILE]
  python3 code/tools/cost_propE.py --summary          # print the headline table
Tests: python3 code/tools/tests_cost_propE.py (brute-force per-operation counter, Table 8, e2e cost).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from dataclasses import dataclass, replace
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cost_ledger as cl  # noqa: E402

REPO = cl.REPO
FP32 = 4          # bytes of one fp32 score / state entry
IDX = 4           # bytes of one int32 index
BR_DENSE = 128    # query rows per tile of the nominal FlashAttention-style dense kernel

# ------------------------------------------------------------------ hardware assumptions
_SM, _TC_FLOP_PER_CLK_SM, _MUFU_PER_CLK_SM = 132, 4096, 16
_PEAK = 989.4e12
_CLK = _PEAK / (_SM * _TC_FLOP_PER_CLK_SM)
HARDWARE = dict(
    name="NVIDIA H100 SXM5 80 GB",
    peak_flops_per_s=_PEAK,
    peak_flops_note=("dense BF16 tensor-core peak with FP32 accumulate (NVIDIA H100 datasheet: 989 TFLOPS dense, "
                     "1,979 with sparsity). Assumption: every counted MAC runs at this peak. Skinny products "
                     "(n_a anchor rows, one-row k-bar and state accumulations, L = 32-row exact sets below the "
                     "64-row wgmma tile) reach it only if batched across blocks or heads, so the compute bound "
                     "is optimistic for the gated design."),
    hbm_bytes_per_s=3.35e12,
    hbm_note="HBM3 bandwidth, NVIDIA H100 SXM5 datasheet (3.35 TB/s); assumed attainable.",
    ridge_flop_per_byte=_PEAK / 3.35e12,
    l2_bytes=50 * 2 ** 20,
    l2_note=("50 MB L2 (datasheet); used only for the feasibility flag of the L2-resident scenario. No L2 "
             "bandwidth is assumed: that scenario reports the L2 bandwidth it would need instead."),
    sm_count=_SM,
    implied_clock_hz=_CLK,
    implied_clock_note="clock at which 132 SMs x 4096 dense BF16 FLOP/clk/SM give 989.4 TFLOPS",
    mufu_per_s=_SM * _MUFU_PER_CLK_SM * _CLK,
    mufu_note=("explicit assumption for the third bound: 16 special-function results (ex2, rcp) per clock per "
               "SM (CUDA C++ Programming Guide throughput table, compute capability 9.0) x 132 SMs x the implied "
               "clock = 3.87e12 /s, consistent with the ~3.9 TFLOPS of special functions usually quoted for "
               "H100 SXM5; one exp = one MUFU.EX2 (the scaling by log2 e is an FMA and not counted)."),
)


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class Cfg:
    d: int = cl.D           # key dimension
    dv: int = cl.DV         # value dimension
    L: int = cl.L           # queries per block (selection unit)
    n_a: int = 1            # anchor rows per block (block-first row included)
    g: int = 1              # query heads per KV head processed together (GQA)
    P: int = 2              # read passes of the radix/histogram select over the fp32 scores (>= 2)
    B: int = 2              # bytes per K/V/Q/O element (bf16)
    remainder: str = "mean"  # "mean" (zero-order remainder) or "drop"
    reuse: bool = False     # anchor rows' exact-set logits taken from the stored pass-1 scores


def state_len_write(c: Cfg) -> int:
    """fp32 numbers written per head per block after pass 1: k-bar (d), S1 (d_v), S0 and the pass-1
    reference max (2) for the zero-order remainder, plus the n_a logsumexps when n_a > 1."""
    return (c.d + c.dv + 2 if c.remainder == "mean" else 0) + (c.n_a if c.n_a > 1 else 0)


def state_len_read2(c: Cfg) -> int:
    """fp32 numbers pass 2 reads per head per block: k-bar, S1, S0 and the reference max."""
    return c.d + c.dv + 2 if c.remainder == "mean" else 0


WRITE_ITEMS = ("scores_write", "state_write", "sel_combine_write", "index_write", "o_write", "dense_o")


def split_rw(bytes_items: dict):
    """(read bytes, write bytes) of a dict of byte items (every item not in WRITE_ITEMS is a read)."""
    w = sum(v for k, v in bytes_items.items() if k in WRITE_ITEMS)
    return sum(bytes_items.values()) - w, w


def union_bounds(N: int, m: int, g: int):
    """Rows gathered for one KV head: the union of the g per-head exact sets."""
    return m, min(N, g * m)


# ------------------------------------------------------------------ one group of gated blocks
def group_terms(Ns, ms, us, c: Cfg):
    """Closed-form counts of one KV head (g query heads) for a group of G = len(Ns) consecutive gated
    blocks with histories Ns[k], exact-set sizes ms[k] and gathered-union sizes us[k] that share one
    pass-1 stream.  Returns dict(mac=..., bytes_kv=..., bytes_other=..., exp=..., temp_hbm=...,
    selection=...), every item summed over the g heads of the KV head."""
    d, dv, L, n_a, g, P, B = c.d, c.dv, c.L, c.n_a, c.g, c.P, c.B
    G = len(Ns)
    mean = c.remainder == "mean"
    multi = n_a > 1
    sN, sm, su = sum(Ns), sum(ms), sum(us)
    tri = L * (L + 1) // 2
    mac = dict(anchor_qk=g * n_a * d * sN,
               kbar=g * d * sN if mean else 0,
               states_all_keys=g * (dv + 1) * sN if mean else 0,
               exact_qk=g * L * d * sm,
               exact_av=g * L * dv * sm,
               per_query_tilt=g * G * L * d if mean else 0,
               remainder_merge=g * G * L * (dv + 1) if mean else 0,
               causal_qk=g * G * tri * d,
               causal_av=g * G * tri * dv,
               reuse_saving=-(g * n_a * d * sm) if c.reuse else 0)
    bytes_kv = dict(kv_stream=B * (d + dv) * max(Ns),
                    kv_gather=B * (d + dv) * su,
                    kv_inblock=B * (d + dv) * G * L)
    bytes_other = dict(q_anchor=g * G * n_a * B * d,
                       scores_write=g * FP32 * n_a * sN,
                       state_write=g * G * FP32 * state_len_write(c),
                       sel_combine_read=g * FP32 * (n_a * sN + G * n_a) if multi else 0,
                       sel_combine_write=g * FP32 * sN if multi else 0,
                       sel_pass_read=g * FP32 * P * sN,
                       index_write=g * IDX * sm,
                       q_block=g * G * L * B * d,
                       index_read=g * IDX * sm,
                       state_read=g * G * FP32 * state_len_read2(c),
                       reuse_score_read=g * FP32 * n_a * sm if c.reuse else 0,
                       o_write=g * G * L * B * dv)
    exp = dict(anchor_exp=g * n_a * sN,
               block_exp=g * (L * sm + G * tri + (G * L if mean else 0)),
               row_normalization=g * G * L)
    temp = g * (FP32 * n_a * sN + (FP32 * sN if multi else 0) + IDX * sm + G * FP32 * state_len_write(c))
    sel = dict(passes=(1 if multi else 0) + P,
               read_bytes=bytes_other["sel_combine_read"] + bytes_other["sel_pass_read"],
               write_bytes=bytes_other["sel_combine_write"] + bytes_other["index_write"])
    return dict(mac=mac, bytes_kv=bytes_kv, bytes_other=bytes_other, exp=exp, temp_hbm=temp, selection=sel)


def mac_ledger_total(mac: dict, ms_sum_g: int, c: Cfg) -> int:
    """eq:app_cost_ours items from the two-pass items: the ledger charges the states over N - m keys
    and does not reuse the anchor logits."""
    t = sum(v for k, v in mac.items() if k != "reuse_saving")
    return t - ((c.dv + 1) * ms_sum_g if c.remainder == "mean" else 0)


def dense_tile(s: int, rows: int, c: Cfg):
    """Dense causal tile of `rows` queries at history s, one KV head of g heads (FlashAttention-style:
    K/V of the history and the tile read once, Q read once, O written once)."""
    d, dv, g, B = c.d, c.dv, c.g, c.B
    tri = rows * (rows + 1) // 2
    return dict(mac=dict(dense_qk=g * (rows * s + tri) * d, dense_av=g * (rows * s + tri) * dv),
                bytes_kv=dict(dense_kv=B * (d + dv) * (s + rows)),
                bytes_other=dict(dense_q=g * rows * B * d, dense_o=g * rows * B * dv),
                exp=dict(dense_exp=g * (rows * s + tri), dense_row_normalization=g * rows),
                temp_hbm=0)


# ------------------------------------------------------------------ Proposition E, one block (as printed)
def propE_block(N, m, c: Cfg, u=None):
    """Per-block closed forms exactly as written in the Proposition E draft (G = 1, one KV head of g
    query heads, gathered union u, default u = m).  Used by the tests to check the printed formulas
    against group_terms and the brute-force counter."""
    d, dv, L, n_a, g, P, B = c.d, c.dv, c.L, c.n_a, c.g, c.P, c.B
    u = m if u is None else u
    one = 1 if n_a > 1 else 0
    mean = c.remainder == "mean"
    # ledger in general form (App. G list with exact set L(d+d_v)m and triangle L(L+1)/2 (d+d_v));
    # at L = 32 and d = d_v it is eq:app_cost_ours as printed (checked in block_checks / tests)
    eq = (((n_a + 1) * d + dv + 1) * N + (L * (d + dv) - dv - 1) * m + L * (L + 1) // 2 * (d + dv)
          + L * (d + dv + 1)) if mean else None
    mac_two_pass = (eq + (dv + 1) * m) if mean else (n_a * d * N + L * (d + dv) * m + L * (L + 1) // 2 * (d + dv))
    mac_reuse = mac_two_pass - n_a * d * m
    s1 = (d + dv + 2) if mean else 0
    bytes_ = (B * (d + dv) * (N + u + L) + g * (B * d * (L + n_a) + B * dv * L)
              + g * 4 * ((n_a + one * (n_a + 1) + P) * N + 2 * m)
              + g * 4 * (2 * s1 + 2 * one * n_a))
    exps = n_a * N + L * m + L * (L + 1) // 2 + (L if mean else 0)
    temp = 4 * ((n_a + one) * N + m + s1 + one * n_a)
    sel_read = 4 * (one * n_a + P) * N + 4 * one * n_a
    sel_write = 4 * one * N + 4 * m
    # writes: O, raw scores, combined scores, indices, pass-1 states and logsumexps; everything else is read
    bytes_write = g * (B * dv * L + 4 * ((n_a + one) * N + m + s1 + one * n_a))
    return dict(mac_ledger=eq if mean else mac_two_pass, mac_two_pass=mac_two_pass, mac_two_pass_reuse=mac_reuse,
                bytes_per_kv_head=bytes_ + (g * 4 * n_a * m if c.reuse else 0),
                bytes_write_per_kv_head=bytes_write,
                bytes_read_per_kv_head=bytes_ + (g * 4 * n_a * m if c.reuse else 0) - bytes_write,
                exp_per_head=exps, row_normalizations_per_head=L,
                temp_hbm_per_head=temp, selection_passes=one + P,
                selection_read_per_head=sel_read, selection_write_per_head=sel_write)


def keypair_from_mac(N, m, n_a, d=cl.D, dv=cl.DV, L=cl.L):
    """Key-pair account of one block (anchor_gate.py) from the MAC ledger (d = d_v):
    2d * pairs = eq:app_cost_ours + (n_a - 1) d N + (d_v + 1) m - L (d + d_v + 1)."""
    return Fraction(cl.eq_app_cost_ours(N, m, n_a, d=d, dv=dv, L=L) + (n_a - 1) * d * N + (dv + 1) * m
                    - L * (d + dv + 1), 2 * d)


# ------------------------------------------------------------------ whole prefill
def _acc(tot, part):
    for sec in ("mac", "bytes_kv", "bytes_other", "exp"):
        for k, v in part[sec].items():
            tot[sec][k] = tot[sec].get(k, 0) + v


def prefill_blocks(n, L, frac=None, m_abs=None):
    """Block structure of an n-token prefill (as anchor_gate.gate_layer / cost_ledger): returns
    (dense tiles [(s, rows)], gated blocks [(s, m)])."""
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
            gated.append((s, cl.m_for_frac(s, frac)))
    if tail and nb > 0:
        dense.append((nb * L, tail))
    return dense, gated


def prefill_counts(n, c: Cfg, frac=None, m_abs=None, G=1, union="lo"):
    """Closed-form totals of one KV head (g query heads) over an n-token prefill, per_block_selection
    with G blocks per pass-1 stream.  union: "lo" (u = m), "hi" (u = min(N, g m)), or a dict
    {block start s: u} (brute-force comparisons).  Returns totals with per-item dicts."""
    dense, gated = prefill_blocks(n, c.L, frac, m_abs)
    tot = dict(mac={}, bytes_kv={}, bytes_other={}, exp={}, temp_hbm_groups=[], mac_ledger=0,
               n_dense_tiles=len(dense), n_gated_blocks=len(gated), n_groups=0, selection_passes=None)
    for s, rows in dense:
        _acc(tot, dense_tile(s, rows, c))
    for i in range(0, len(gated), G):
        grp = gated[i:i + G]
        Ns = [s for s, _ in grp]
        ms = [m for _, m in grp]
        if isinstance(union, dict):
            us = [union[s] for s in Ns]
        else:
            us = [union_bounds(N, m, c.g)[0 if union == "lo" else 1] for N, m in grp]
        t = group_terms(Ns, ms, us, c)
        _acc(tot, t)
        tot["mac_ledger"] += mac_ledger_total(t["mac"], c.g * sum(ms), c)
        tot["temp_hbm_groups"].append(t["temp_hbm"])
        tot["n_groups"] += 1
        tot["selection_passes"] = t["selection"]["passes"]
    for s, rows in dense:   # dense tiles enter the ledger total as dense attention
        dt = dense_tile(s, rows, c)
        tot["mac_ledger"] += sum(dt["mac"].values())
    return tot


def dense_reference(n, c: Cfg, br=BR_DENSE):
    """Nominal FlashAttention-style dense prefill: tiles of br query rows, K/V of the history read once
    per tile (per KV head, GQA packed like the gated design), exact causal softmax."""
    tot = dict(mac={}, bytes_kv={}, bytes_other={}, exp={})
    for s in range(0, n, br):
        _acc(tot, dense_tile(s, min(br, n - s), c))
    return tot


def roofline(tot, n, c: Cfg, hw=HARDWARE):
    """Time bounds (seconds, one KV head, one layer) under the two L2 assumptions."""
    F = 2 * sum(tot["mac"].values())
    E = sum(tot["exp"].values())
    q_kv = sum(tot["bytes_kv"].values())
    q_other = sum(tot["bytes_other"].values())
    compulsory = c.B * (c.d + c.dv) * n
    out = dict(flops=F, special_function_ops=E, bytes_kv=q_kv, bytes_other=q_other,
               compulsory_kv_bytes=compulsory)
    for scen, q in (("no_l2_reuse", q_kv + q_other), ("kv_l2_resident", compulsory + q_other)):
        tc, tm, te = F / hw["peak_flops_per_s"], q / hw["hbm_bytes_per_s"], E / hw["mufu_per_s"]
        t = max(tc, tm, te)
        out[scen] = dict(hbm_bytes=q, arithmetic_intensity=F / q, t_compute=tc, t_memory=tm, t_mufu=te,
                         t_bound=t, binding=("compute", "memory", "mufu")[(tc, tm, te).index(t)])
        if scen == "kv_l2_resident":
            out[scen]["l2_kv_bytes"] = q_kv
            out[scen]["required_l2_bytes_per_s"] = q_kv / t
    return out


# ------------------------------------------------------------------ grid
GRID = dict(N=(16384, 65536, 131072), m=("N/4", "N/8", "1024"), L=(32, 128), G=(1, 4, 16), n_a=(1, 4),
            g=(1, 3, 4), mode=("per_block_selection", "shared_selection"), P=(2, 4), union=("lo", "hi"))
M_SPECS = {"N/4": dict(frac=0.25), "N/8": dict(frac=0.125), "1024": dict(m_abs=1024)}
GQA_MODELS = {"Llama-3.2-3B": dict(num_attention_heads=24, num_key_value_heads=8, g=3),
              "Qwen3-8B-Base": dict(num_attention_heads=32, num_key_value_heads=8, g=4)}


def _ratio_block(gate, dense):
    r = {}
    for scen in ("no_l2_reuse", "kv_l2_resident"):
        r[scen] = dict(time_ratio=gate[scen]["t_bound"] / dense[scen]["t_bound"],
                       bytes_ratio=gate[scen]["hbm_bytes"] / dense[scen]["hbm_bytes"],
                       gate_binding=gate[scen]["binding"], dense_binding=dense[scen]["binding"],
                       gate_ai=gate[scen]["arithmetic_intensity"], dense_ai=dense[scen]["arithmetic_intensity"])
    r["kv_l2_resident"]["required_l2_bw_ratio"] = (gate["kv_l2_resident"]["required_l2_bytes_per_s"]
                                                  / dense["kv_l2_resident"]["required_l2_bytes_per_s"])
    r["flops_ratio"] = gate["flops"] / dense["flops"]
    return r


def grid_rows(hw=HARDWARE):
    rows = []
    dense_cache = {}
    for N in GRID["N"]:
        for g in GRID["g"]:
            cd = Cfg(g=g)
            dense_cache[(N, g)] = roofline(dense_reference(N, cd), N, cd, hw)
    for N in GRID["N"]:
        for mspec in GRID["m"]:
            for L in GRID["L"]:
                for mode in GRID["mode"]:
                    for G in GRID["G"]:
                        if mode == "shared_selection" and G == 1:
                            continue
                        for n_a in GRID["n_a"]:
                            for g in GRID["g"]:
                                row = dict(N=N, m=mspec, L=L, G=G, mode=mode, n_a=n_a, g=g,
                                           queries_per_selection=L * G if mode == "shared_selection" else L,
                                           queries_per_history_stream=L * G)
                                dense = dense_cache[(N, g)]
                                row["dense"] = dict(flops=dense["flops"], hbm_bytes_no_l2=dense["no_l2_reuse"]["hbm_bytes"],
                                                    t_no_l2=dense["no_l2_reuse"]["t_bound"],
                                                    t_l2=dense["kv_l2_resident"]["t_bound"])
                                ends = {}
                                for reuse, P, un in ((False, 2, "lo"), (False, 4, "hi"), (True, 2, "lo"), (True, 4, "hi"),
                                                     (False, 4, "lo"), (False, 2, "hi")):
                                        Lb, Gb = (L * G, 1) if mode == "shared_selection" else (L, G)
                                        c = Cfg(L=Lb, n_a=n_a, g=g, P=P, reuse=reuse)
                                        tot = prefill_counts(N, c, G=Gb, union=un, **M_SPECS[mspec])
                                        rl = roofline(tot, N, c, hw)
                                        key = ("reuse_" if reuse else "") + {(2, "lo"): "best", (4, "hi"): "worst",
                                                                             (4, "lo"): "P4_union_m",
                                                                             (2, "hi"): "P2_union_max"}[(P, un)]
                                        ends[key] = dict(
                                            P=P, gather=("u=m" if un == "lo" else "u=min(N,g m)"),
                                            flops=rl["flops"], mac_ledger=tot["mac_ledger"],
                                            special_function_ops=rl["special_function_ops"],
                                            hbm_bytes_no_l2=rl["no_l2_reuse"]["hbm_bytes"],
                                            hbm_bytes_l2=rl["kv_l2_resident"]["hbm_bytes"],
                                            temp_hbm_per_group_max=max(tot["temp_hbm_groups"]) if tot["temp_hbm_groups"] else 0,
                                            selection_passes=tot["selection_passes"],
                                            no_l2_reuse=rl["no_l2_reuse"], kv_l2_resident=rl["kv_l2_resident"],
                                            vs_dense=_ratio_block(rl, dense))
                                row["ends"] = ends
                                row["kv_head_fits_l2"] = cl_bytes_kv_head(N) <= hw["l2_bytes"]
                                rows.append(row)
    return rows


def cl_bytes_kv_head(N, d=cl.D, dv=cl.DV, B=2):
    return B * (d + dv) * N


# ------------------------------------------------------------------ asymptotic conditions (N -> inf, m = f N)
def asymptotic(f, L, G, n_a, g, P, rho, mode, B=2, d=cl.D, dv=cl.DV, hw=HARDWARE, br=BR_DENSE):
    """Per query head, per query and per history key, large N, m = f N, mean remainder, no L2 reuse.
    rho in [1/g, 1]: gathered union per head u/(g m).  Returns FLOPs, bytes, AI and the ratios to the
    nominal dense kernel."""
    Lq = L * G if mode == "shared_selection" else L          # queries per selection
    Gs = 1 if mode == "shared_selection" else G               # blocks per stream beyond the selection
    one = 1 if n_a > 1 else 0
    c_sel = n_a + one * (n_a + 1) + P
    flops = 2 * ((n_a + 1) * d + dv + 1) / Lq + 2 * (d + dv) * f
    byts = B * (d + dv) * (1 / (g * Gs * Lq) + rho * f / Lq) + (4 * c_sel + 8 * f) / Lq
    dflops, dbytes = 2 * (d + dv), B * (d + dv) / (g * br)
    t_g = max(flops / hw["peak_flops_per_s"], byts / hw["hbm_bytes_per_s"])
    t_d = max(dflops / hw["peak_flops_per_s"], dbytes / hw["hbm_bytes_per_s"])
    return dict(flops_per_query_per_key=flops, bytes_per_query_per_key=byts, ai=flops / byts,
                dense_ai=dflops / dbytes, bytes_ratio=byts / dbytes, time_ratio=t_g / t_d, flops_ratio=flops / dflops)


def lg_for_ridge(f, n_a, g, P, rho, B=2, d=cl.D, dv=cl.DV, hw=HARDWARE):
    """shared_selection: smallest L*G with AI >= ridge (no L2 reuse, N -> inf, m = f N):
    LG >= [ridge (B(d+d_v)(1/g + rho f) + 4 c_sel + 8 f) - 2((n_a+1)d + d_v + 1)] / (2 (d+d_v) f)."""
    one = 1 if n_a > 1 else 0
    c_sel = n_a + one * (n_a + 1) + P
    r = hw["ridge_flop_per_byte"]
    return (r * (B * (d + dv) * (1 / g + rho * f) + 4 * c_sel + 8 * f) - 2 * ((n_a + 1) * d + dv + 1)) / (2 * (d + dv) * f)


def conditions(hw=HARDWARE):
    out = dict(convention=("per query head, per query and per history key, N -> infinity with m = f N, mean "
                           "remainder, no L2 reuse, bf16 K/V; rho = u/(g m) in [1/g, min(1, 1/(g f))] (= [1/g, 1] for "
                           "f <= 1/g); dense = nominal FlashAttention-style kernel with 128-row tiles and the same GQA "
                           "packing"))
    ast = {}
    for f, ftag in ((0.25, "m=N/4"), (0.125, "m=N/8")):
        for L in (32, 128):
            for mode, Gs in (("per_block_selection", (1, 4, 16, 10 ** 9)), ("shared_selection", (4, 16))):
                for G in Gs:
                    for n_a in (1, 4):
                        for g, rhos in ((1, (1.0,)), (3, (1 / 3, 1.0)), (4, (0.25, 1.0))):
                            for P in (2, 4):
                                for rho in rhos:
                                    key = f"{ftag},L={L},{mode},G={'inf' if G == 10 ** 9 else G},n_a={n_a},g={g},P={P},rho={rho:.4g}"
                                    ast[key] = asymptotic(f, L, G, n_a, g, P, rho, mode, hw=hw)
    out["asymptotic"] = ast
    lg = {}
    for f, ftag in ((0.25, "m=N/4"), (0.125, "m=N/8")):
        for n_a in (1, 4):
            for P in (2, 4):
                for g, rhos in ((1, (1.0,)), (4, (0.25, 1.0))):
                    for rho in rhos:
                        lg[f"{ftag},n_a={n_a},P={P},g={g},rho={rho:.4g}"] = lg_for_ridge(f, n_a, g, P, rho, hw=hw)
    out["shared_selection_LG_for_ridge"] = lg
    out["per_block_selection_ai_limit_note"] = (
        "with per-block selection the gathered set costs B(d+d_v) rho f/L bytes per query and key whatever G is, "
        "so AI <= [2((n_a+1)d+d_v+1) + 2(d+d_v) f L] / [B(d+d_v) rho f + 4 c_sel + 8 f] (the G = inf rows)")
    return out


# ------------------------------------------------------------------ block-level checks (Table 8, reuse row, pairs)
def block_checks():
    out = {}
    N, m = 16384, 4096
    for n_a in (1, 4):
        c = Cfg(n_a=n_a)
        pe = propE_block(N, m, c)
        out[f"N=16384,m=N/4,n_a={n_a}"] = dict(
            mac_ledger_eq_app_cost_ours=pe["mac_ledger"], mac_two_pass=pe["mac_two_pass"],
            mac_two_pass_reuse=pe["mac_two_pass_reuse"],
            mac_ledger_reuse=pe["mac_ledger"] - n_a * cl.D * m,
            dense_macs=cl.dense_block_macs(N),
            exps=pe["exp_per_head"], dense_exps=cl.L * N + cl.L * (cl.L + 1) // 2,
            bytes_P2=propE_block(N, m, replace(c, P=2))["bytes_per_kv_head"],
            bytes_P4=propE_block(N, m, replace(c, P=4))["bytes_per_kv_head"],
            dense_bytes_per_32_queries_nominal=2 * (cl.D + cl.DV) * N * 32 // BR_DENSE,
            bytes_read_P2=propE_block(N, m, replace(c, P=2))["bytes_read_per_kv_head"],
            bytes_write=pe["bytes_write_per_kv_head"],
            temp_hbm=pe["temp_hbm_per_head"], selection_passes_P2=pe["selection_passes"],
            keypair_pairs=str(keypair_from_mac(N, m, n_a)),
            keypair_pairs_from_code=str(cl.keypair_block_pairs(N, m, n_a)))
    rows = []
    for N in cl.TAB_APP_COST_NS:
        m = N // 4
        rows.append(dict(N=N, m=m, ledger_1=propE_block(N, m, Cfg(n_a=1))["mac_ledger"],
                         ledger_4=propE_block(N, m, Cfg(n_a=4))["mac_ledger"],
                         reuse_1=propE_block(N, m, Cfg(n_a=1))["mac_ledger"] - cl.D * m,
                         reuse_4=propE_block(N, m, Cfg(n_a=4))["mac_ledger"] - 4 * cl.D * m,
                         two_pass_1=propE_block(N, m, Cfg(n_a=1))["mac_two_pass"],
                         two_pass_4=propE_block(N, m, Cfg(n_a=4))["mac_two_pass"]))
    out["tab_app_cost_rows"] = rows
    out["tab_app_cost_latex_from_cost_ledger"] = cl.tab_app_cost()["latex_rows"]
    return out


def e2e_keypair(repo=REPO):
    """Acceptance (3): the key-pair conversion of the Prop E MAC ledger, summed over the blocks of every
    input of the two end-to-end runs, reproduces the cost column (.300 one anchor row, .393 four)."""
    out = {}
    for run, model in cl.E2E_RUNS.items():
        Ns = [int(json.load(open(f))["N"]) for f in
              sorted(glob.glob(os.path.join(repo, "results", "e2e_r2", run, "*.fixed_mean_1-4_a4.json")))]
        row = dict(model=model, n_inputs=len(Ns))
        for n_a, arm in ((1, "fixed_mean_1/4"), (4, "fixed_mean_1/4@a4")):
            fr = []
            exact = True
            for N in Ns:
                pairs = _prefill_pairs_via_mac(N, 0.25, n_a)
                exact &= pairs == cl.keypair_prefill_pairs(N, 0.25, n_a, "mean")
                fr.append(pairs / cl.exact_pairs(N))
            mean = float(sum(fr) / len(fr))
            tag = arm.replace("/", "-").replace("@", "_")
            js = [float(json.load(open(f))["cost_frac"]) for f in
                  sorted(glob.glob(os.path.join(repo, "results", "e2e_r2", run, f"*.{tag}.json")))]
            row[arm] = dict(mean_cost_frac=mean, display=cl._f3(mean), bit_exact_vs_cost_ledger=bool(exact),
                            n_unit_json=len(js), mean_cost_frac_unit_json=sum(js) / len(js),
                            max_abs_diff_mean_vs_unit_json=abs(mean - sum(js) / len(js)))
        out[run] = row
    return out


def _prefill_pairs_via_mac(N, frac, n_a, L=cl.L, d=cl.D):
    """Whole-prefill key pairs from the MAC ledger per gated block (keypair_from_mac) plus the dense first
    and final partial blocks, as anchor_gate.gate_layer counts them (N >= L)."""
    nb, tail = divmod(N, L)
    tot = Fraction(L * (L + 1), 2)
    for b in range(1, nb):
        s = b * L
        tot += keypair_from_mac(s, cl.m_for_frac(s, frac), n_a, d=d, dv=d, L=L)
    if tail:
        s_t = nb * L
        tot += tail * s_t + Fraction(tail * (tail + 1), 2)
    return tot


# ------------------------------------------------------------------ item catalogue (acceptance 4, 8)
ITEMS = [
    # id, ledger, bound, formula (per head per block unless said), note
    ("anchor_qk", "MAC", "compute", "n_a d N", "pass 1; anchor rows over the history"),
    ("kbar", "MAC", "compute", "d N", "pass 1; block-first anchor, online"),
    ("states_all_keys", "MAC", "compute", "(d_v+1) N", "pass 1; [S0,S1] over all N keys (two-pass design). eq:app_cost_ours charges (d_v+1)(N-m): mac_two_pass = eq:app_cost_ours + (d_v+1) m"),
    ("exact_qk", "MAC", "compute", "L d m", "pass 2"),
    ("exact_av", "MAC", "compute", "L d_v m", "pass 2"),
    ("per_query_tilt", "MAC", "compute", "L d", "pass 2; c_i = beta (q_i - q_a)^T k-bar"),
    ("remainder_merge", "MAC", "compute", "L (d_v+1)", "pass 2; 32(d_v+1) of eq:app_cost_ours, counted once (S09), not repeated"),
    ("causal_qk", "MAC", "compute", "L(L+1)/2 d", "pass 2"),
    ("causal_av", "MAC", "compute", "L(L+1)/2 d_v", "pass 2"),
    ("reuse_saving", "MAC", "compute", "-n_a d m (reuse variant only)", "anchor rows' exact-set logits taken from the stored scores; separate variant row, eq:app_cost_ours and Table 8 unchanged"),
    ("remainder_minus_exact_part", "not_counted", "none", "0 MACs; (d_v+1) subtractions and one rescale per block", "the exact-set part of [S0,S1] is the block-first query's exact-set softmax accumulator"),
    ("kv_stream", "bytes", "memory (HBM in no_l2_reuse; L2 in kv_l2_resident)", "B (d+d_v) N per KV head (per group of G blocks: history of its last block)", "pass 1; shared by the g heads and the G blocks"),
    ("kv_gather", "bytes", "memory (HBM in no_l2_reuse; L2 in kv_l2_resident)", "B (d+d_v) u per KV head, m <= u <= min(N, g m)", "pass 2; union of the g per-head exact sets"),
    ("kv_inblock", "bytes", "memory (HBM in no_l2_reuse; L2 in kv_l2_resident)", "B (d+d_v) L per KV head", "pass 2"),
    ("q_anchor", "bytes", "memory", "B d n_a", "pass 1"),
    ("scores_write", "bytes", "memory", "4 n_a N", "pass 1; fp32 raw anchor scores"),
    ("state_write", "bytes", "memory", "4 (d + d_v + 2 + [n_a>1] n_a)", "pass 1; k-bar, S1, S0, reference max, logsumexps"),
    ("sel_combine_read", "bytes", "memory", "[n_a>1] 4 (n_a N + n_a)", "selection; combining pass"),
    ("sel_combine_write", "bytes", "memory", "[n_a>1] 4 N", "selection; combining pass"),
    ("sel_pass_read", "bytes", "memory", "4 P N", "selection; P = 2..4 radix/histogram passes"),
    ("index_write", "bytes", "memory", "4 m", "selection; last pass"),
    ("q_block", "bytes", "memory", "B d L", "pass 2"),
    ("index_read", "bytes", "memory", "4 m", "pass 2"),
    ("state_read", "bytes", "memory", "4 (d + d_v + 2)", "pass 2"),
    ("reuse_score_read", "bytes", "memory", "4 n_a m (reuse variant only)", "pass 2"),
    ("o_write", "bytes", "memory", "B d_v L", "pass 2"),
    ("anchor_exp", "exp", "MUFU", "n_a N", "pass 1"),
    ("block_exp", "exp", "MUFU", "L m + L(L+1)/2 + L (remainder key)", "pass 2; 32(m+1)+528 at L = 32; dense: 32N+528"),
    ("row_normalization", "exp", "MUFU", "L reciprocals", "pass 2; as dense"),
    ("temp_hbm", "temp_memory", "none (capacity)", "4 ((n_a + [n_a>1]) N + m + d + d_v + 2 + [n_a>1] n_a) per head per block", "live from pass 1 to pass 2; times g G per group and times the groups in flight"),
    ("online_softmax_rescale", "not_counted", "none", "one exp and one vector scale per row per key tile", "as for dense attention"),
    ("selection_compare_histogram", "not_counted", "none", "integer compares and histogram updates", "on-chip histogram buffers not HBM"),
    ("log_S0_and_kbar_reciprocal", "not_counted", "none", "O(1) per block", ""),
    ("dense_qk", "MAC", "compute", "rows (s + (rows+1)/2) d per dense tile", "first block, final partial block, fixed-m blocks with history <= m, and every tile of the dense reference"),
    ("dense_av", "MAC", "compute", "rows (s + (rows+1)/2) d_v per dense tile", "as dense_qk"),
    ("dense_kv", "bytes", "memory (HBM in no_l2_reuse; L2 in kv_l2_resident)", "B (d+d_v)(s + rows) per KV head per tile", "history and tile K/V read once per tile"),
    ("dense_q", "bytes", "memory", "B d rows per head per tile", ""),
    ("dense_o", "bytes", "memory", "B d_v rows per head per tile", ""),
    ("dense_exp", "exp", "MUFU", "rows s + rows(rows+1)/2 per head per tile", "one exp per logit"),
    ("dense_row_normalization", "exp", "MUFU", "rows reciprocals per head per tile", ""),
]


def build(repo=REPO, with_e2e=True, hw=HARDWARE):
    out = dict(
        schema="propE_roofline/1",
        generated_by="code/tools/cost_propE.py",
        extends="code/tools/cost_ledger.py (S09): MAC ledger imported unchanged; results/cost/cost_ledger.json untouched",
        hardware=hw,
        constants=dict(d=cl.D, d_v=cl.DV, L_paper=cl.L, B_bf16=2, fp32_bytes=FP32, int32_bytes=IDX,
                       dense_tile_rows_Br=BR_DENSE),
        design=dict(
            pass1="stream history K,V once per group: n_a anchor rows (online logsumexp), k-bar and full-history [S0,S1] of the block-first anchor; write fp32 anchor scores",
            selection=("n_a > 1: combining pass t(j) = max_a(s_a(j) - lse_a); then P in [2,4] read passes over the fp32 "
                       "scores, the last one writing m int32 indices. P = 4 is a plain MSD radix select with 11-bit digits "
                       "(3 histogram passes of 2,048 counters + emission); P = 3 needs 16-bit digits (65,536 counters); "
                       "P = 2 presumes a data-dependent select whose boundary bucket after one pass fits on chip (idealized). "
                       "An 8-bit radix would need P = 5 (not in the grid; +4N bytes per block and head)."),
            pass2=("gather the exact set (union over the g heads of a KV head; each head computes only on its own m keys), "
                   "read in-block K,V, block softmax over exact + causal + one remainder key; remainder = full-history "
                   "state minus the exact-set part read off the block-first query's softmax, whose running maximum starts "
                   "at the pass-1 maximum so both sums share one scale (no rescaling; its logits never exceed that max)"),
            precision=("the remainder is a difference of two fp32 sums, as in anchor_gate.py (tot - bmm(p*mask, KV)); it "
                       "cancels when the remainder mass is below ~1e-7 of the total anchor mass, in the design and in the "
                       "reference alike"),
            traffic=("logical HBM traffic: each stored element read or written once per pass; not hardware transactions; "
                     "on-chip buffers (accumulators, histograms, union membership) assumed not to spill"),
            per_block_selection="G blocks share one pass-1 stream; per-block anchors, selection, gather and remainder (the operator of the paper when L = 32)",
            shared_selection="one selection, gather and remainder state serve G*L queries = the operator at block size G*L (its error is not measured in the paper unless G*L = 32)",
            dense_reference="nominal FlashAttention-style kernel: 128-row query tiles, K/V of the history read once per tile, same GQA packing g as the gated design, exact causal softmax (one exp per logit)",
            gqa=("g query heads per KV head processed together; anchor_gate.py:436-449 expands GQA (repeat_interleave) "
                 "and gate_layer selects per head, so the gathered union u is only known to lie in [m, min(N, g m)]; "
                 "not measured (the captures hold two query heads per layer from different KV groups)"),
        ),
        scenarios=dict(
            no_l2_reuse="every K/V read (stream, gather, in-block, dense tiles) goes to HBM; all other traffic too",
            kv_l2_resident=("K/V reads after the first read of each key are L2 hits (HBM K/V traffic = compulsory B(d+d_v) n "
                            "per KV head); scores, states, indices, Q and O still go to HBM; L2 bandwidth unbounded, the "
                            "required L2 bandwidth is reported; feasible only while the K/V of the heads in flight fit in "
                            "the 50 MB L2 (kv_head_fits_l2)"),
            bounds=("t_bound = max(FLOPs / peak, HBM bytes / HBM bandwidth, special-function ops / MUFU rate): the time of "
                    "an implementation that attains the roofline (a lower bound on time). Ratios compare bounds, not "
                    "attained times: if the dense kernel runs at its bound, a gated kernel can be faster only where the "
                    "ratio is below 1; the reverse does not follow"),
        ),
        gqa_g_values=dict(GQA_MODELS, grid_g=list(GRID["g"]),
                          note="g = 1 means no GQA sharing (as the unfused reference, which expands GQA)"),
        items=[dict(id=i, ledger=lg, bound=bd, formula=fm, note=nt,
                    **({"direction": "write" if i in WRITE_ITEMS else "read"} if lg == "bytes" else {}))
               for i, lg, bd, fm, nt in ITEMS],
        grid_axes=dict(GRID, m_semantics={"N/4": "m_b = max(1, round(s_b/4)) per block (as the runs)",
                                          "N/8": "m_b = max(1, round(s_b/8)) per block",
                                          "1024": "fixed m = 1024; blocks with history <= 1024 dense"},
                       P_and_union_ends=("best = P 2 and u = m; worst = P 4 and u = min(N, g m); P4_union_m and P2_union_max are "
                              "the mixed corners (no reuse); reuse_best / reuse_worst = reuse variant"),
                       units="whole prefill of N tokens, one KV head (g query heads), one layer; seconds"),
        block_checks=block_checks(),
    )
    if with_e2e:
        out["e2e_keypair_check"] = e2e_keypair(repo)
    out["conditions"] = conditions(hw)
    out["grid"] = grid_rows(hw)
    out["headline"] = headline(out)
    return out


def _find(rows, **kw):
    for r in rows:
        if all(r[k] == v for k, v in kw.items()):
            return r
    raise KeyError(kw)


def headline(led):
    """Numbers quoted in the Proposition E draft (all from this JSON)."""
    ast = led["conditions"]["asymptotic"]
    h = {}
    for n_a in (1, 4):
        for P in (2, 4):
            a = ast[f"m=N/4,L=32,per_block_selection,G=1,n_a={n_a},g=1,P={P},rho=1"]
            ainf = ast[f"m=N/4,L=32,per_block_selection,G=inf,n_a={n_a},g=1,P={P},rho=1"]
            h[f"asym_L32_G1_n_a{n_a}_P{P}"] = dict(ai=a["ai"], bytes_ratio=a["bytes_ratio"], time_ratio=a["time_ratio"],
                                                  flops_per_q=a["flops_per_query_per_key"], bytes_per_q=a["bytes_per_query_per_key"])
            h[f"asym_L32_Ginf_n_a{n_a}_P{P}"] = dict(ai=ainf["ai"], bytes_ratio=ainf["bytes_ratio"], time_ratio=ainf["time_ratio"])
    h["dense_ai_g1"] = ast["m=N/4,L=32,per_block_selection,G=1,n_a=1,g=1,P=2,rho=1"]["dense_ai"]
    h["asym_L32_G1_g1_m_over_N_to_0_bytes_ratio"] = {
        f"n_a={n_a},P={P}": asymptotic(0.0, 32, 1, n_a, 1, P, 1.0, "per_block_selection", hw=led["hardware"])["bytes_ratio"]
        for n_a in (1, 4) for P in (2, 4)}
    h["ridge"] = led["hardware"]["ridge_flop_per_byte"]
    h["LG_for_ridge_m=N/4_g1"] = {k: v for k, v in led["conditions"]["shared_selection_LG_for_ridge"].items()
                                  if k.startswith("m=N/4") and ",g=1," in k}
    rows = led["grid"]
    for N in (16384, 131072):
        for n_a in (1, 4):
            r = _find(rows, N=N, m="N/4", L=32, G=1, mode="per_block_selection", n_a=n_a, g=1)
            b, w = r["ends"]["best"]["vs_dense"], r["ends"]["worst"]["vs_dense"]
            h[f"prefill_N{N}_L32_G1_n_a{n_a}_g1_m=N/4"] = dict(
                time_ratio_no_l2=[b["no_l2_reuse"]["time_ratio"], w["no_l2_reuse"]["time_ratio"]],
                bytes_ratio_no_l2=[b["no_l2_reuse"]["bytes_ratio"], w["no_l2_reuse"]["bytes_ratio"]],
                gate_ai_no_l2=[b["no_l2_reuse"]["gate_ai"], w["no_l2_reuse"]["gate_ai"]],
                time_ratio_l2=[b["kv_l2_resident"]["time_ratio"], w["kv_l2_resident"]["time_ratio"]],
                gate_binding_l2=[b["kv_l2_resident"]["gate_binding"], w["kv_l2_resident"]["gate_binding"]],
                required_l2_bw_ratio=[b["kv_l2_resident"]["required_l2_bw_ratio"], w["kv_l2_resident"]["required_l2_bw_ratio"]],
                flops_ratio=b["flops_ratio"], kv_head_fits_l2=r["kv_head_fits_l2"])
    # GQA interval at the paper's operating point, per model g
    for model, gm in GQA_MODELS.items():
        g = gm["g"]
        for n_a in (1, 4):
            r = _find(rows, N=16384, m="N/4", L=32, G=1, mode="per_block_selection", n_a=n_a, g=g)
            e = r["ends"]
            h[f"prefill_N16384_L32_G1_n_a{n_a}_g{g}_m=N/4"] = dict(
                model=model,
                bytes_ratio_no_l2=[e["best"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"],
                                   e["worst"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"]],
                time_ratio_no_l2=[e["best"]["vs_dense"]["no_l2_reuse"]["time_ratio"],
                                  e["worst"]["vs_dense"]["no_l2_reuse"]["time_ratio"]],
                bytes_ratio_no_l2_identical_sets_P2_P4=[e["best"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"],
                                                        e["P4_union_m"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"]],
                bytes_ratio_no_l2_disjoint_sets_P2_P4=[e["P2_union_max"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"],
                                                       e["worst"]["vs_dense"]["no_l2_reuse"]["bytes_ratio"]])
    # best case over the grid for the measured operator (per-block selection, L = 32)
    best = None
    for r in rows:
        if r["mode"] != "per_block_selection" or r["L"] != 32:
            continue
        t = r["ends"]["best"]["vs_dense"]["no_l2_reuse"]["time_ratio"]
        if best is None or t < best[0]:
            best = (t, dict(N=r["N"], m=r["m"], G=r["G"], n_a=r["n_a"], g=r["g"]))
    h["min_time_ratio_no_l2_L32_per_block"] = dict(time_ratio=best[0], at=best[1])
    below = sorted({(r["N"], r["m"], r["G"], r["n_a"], r["g"]) for r in rows
                    if r["mode"] == "per_block_selection" and r["L"] == 32
                    and r["ends"]["best"]["vs_dense"]["no_l2_reuse"]["time_ratio"] < 1}, key=str)
    h["L32_per_block_points_with_time_ratio_below_1_no_l2_best_end"] = [dict(N=a, m=b, G=c, n_a=d_, g=e) for a, b, c, d_, e in below]
    below_g1 = sorted({(r["m"], r["G"], r["n_a"]) for r in rows
                       if r["mode"] == "per_block_selection" and r["L"] == 32 and r["g"] == 1
                       and r["ends"]["best"]["vs_dense"]["no_l2_reuse"]["time_ratio"] < 1}, key=str)
    h["L32_per_block_g1_(m,G,n_a)_below_1_no_l2_any_N"] = [list(x) for x in below_g1]
    for end in ("best", "worst"):
        pts = sorted({(r["N"], r["m"], r["G"], r["n_a"], r["g"]) for r in rows
                      if r["mode"] == "per_block_selection" and r["L"] == 32
                      and r["ends"][end]["vs_dense"]["no_l2_reuse"]["time_ratio"] < 1}, key=str)
        h[f"L32_per_block_(N,m,G,n_a,g)_below_1_no_l2_{end}_end"] = [list(x) for x in pts]
    h["g4_exceptions_breakeven_union_over_m"] = {
        f"N={N},m={ms},G={G},n_a=1,g=4,P={P}": breakeven_union_factor(N, ms, G, 1, 4, P, hw=led["hardware"])
        for N in (65536, 131072) for ms, G in (("N/4", 16), ("1024", 4)) for P in (2, 4)}
    h["draft_strings"] = draft_strings(h, led)
    mufu = [r for r in rows for e in r["ends"].values() for s in ("no_l2_reuse", "kv_l2_resident") if e[s]["binding"] == "mufu"]
    h["mufu_binding_rows"] = len(mufu)
    h["mufu_max_share_of_bound"] = max(e[s]["t_mufu"] / e[s]["t_bound"] for r in rows for e in r["ends"].values()
                                       for s in ("no_l2_reuse", "kv_l2_resident"))
    return h


def _time_ratio_union(N, mspec, G, n_a, g, P, k, L=32, hw=HARDWARE):
    """no-L2 time ratio vs dense when every block gathers u_b = min(s_b, max(m_b, round(k m_b))) rows."""
    c = Cfg(L=L, n_a=n_a, g=g, P=P)
    kw = M_SPECS[mspec]
    _, gated = prefill_blocks(N, L, **kw)
    un = {s: min(s, max(m, int(round(k * m)))) for s, m in gated}
    rl = roofline(prefill_counts(N, c, G=G, union=un, **kw), N, c, hw)
    d = roofline(dense_reference(N, c), N, c, hw)
    return rl["no_l2_reuse"]["t_bound"] / d["no_l2_reuse"]["t_bound"]


def breakeven_union_factor(N, mspec, G, n_a, g, P, L=32, hw=HARDWARE, steps=24):
    """Largest k in [1, g] (union u = k m per block) with time ratio < 1 (no L2 reuse); None if even
    identical sets (k = 1) do not reach 1; g if every union in the interval does."""
    if _time_ratio_union(N, mspec, G, n_a, g, P, 1.0, L, hw) >= 1:
        return None
    if _time_ratio_union(N, mspec, G, n_a, g, P, float(g), L, hw) < 1:
        return float(g)
    lo, hi = 1.0, float(g)
    for _ in range(steps):
        mid = (lo + hi) / 2
        if _time_ratio_union(N, mspec, G, n_a, g, P, mid, L, hw) < 1:
            lo = mid
        else:
            hi = mid
    return lo


def _rng(vals, fmt):
    return fmt.format(min(vals)), fmt.format(max(vals))


def draft_strings(h, led):
    """Display strings quoted in results/round1/S30/propE_draft.tex (tests check they appear there)."""
    a = {(n_a, P): h[f"asym_L32_G1_n_a{n_a}_P{P}"] for n_a in (1, 4) for P in (2, 4)}
    ai = {(n_a, P): h[f"asym_L32_Ginf_n_a{n_a}_P{P}"] for n_a in (1, 4) for P in (2, 4)}
    p16 = [h[f"prefill_N16384_L32_G1_n_a{n_a}_g1_m=N/4"] for n_a in (1, 4)]
    p128 = [h[f"prefill_N131072_L32_G1_n_a{n_a}_g1_m=N/4"] for n_a in (1, 4)]
    lg = list(h["LG_for_ridge_m=N/4_g1"].values())
    gq_lo, gq_hi = [], []
    for g in (3, 4):
        for n_a in (1, 4):
            r = h[f"prefill_N16384_L32_G1_n_a{n_a}_g{g}_m=N/4"]
            gq_lo += r["bytes_ratio_no_l2_identical_sets_P2_P4"]
            gq_hi += r["bytes_ratio_no_l2_disjoint_sets_P2_P4"]
    be = h["g4_exceptions_breakeven_union_over_m"]
    be_n4 = [be[f"N={N},m=N/4,G=16,n_a=1,g=4,P=2"] for N in (65536, 131072)]
    d = dict(
        flops_q_1=f"{a[(1, 2)]['flops_per_q']:.0f}", flops_q_4=f"{a[(4, 2)]['flops_per_q']:.0f}",
        bytes_q=_rng([x["bytes_per_q"] for x in a.values()], "{:.1f}"),
        ai=_rng([x["ai"] for x in a.values()], "{:.1f}"),
        dense_ai=f"{h['dense_ai_g1']:.0f}", ridge=f"{h['ridge']:.0f}",
        bytes_ratio=_rng([x["bytes_ratio"] for x in a.values()], "{:.1f}"),
        bytes_ratio_G_inf=_rng([x["bytes_ratio"] for x in ai.values()], "{:.2f}"),
        prefill16_time_no_l2=_rng([v for x in p16 for v in x["time_ratio_no_l2"]], "{:.1f}"),
        prefill128_time_no_l2=_rng([v for x in p128 for v in x["time_ratio_no_l2"]], "{:.1f}"),
        LG_ridge=(f"{100 * math.floor(min(lg) / 100):,}", f"{100 * math.ceil(max(lg) / 100):,}"),
        gqa_identical_sets=_rng(gq_lo, "{:.1f}"), gqa_disjoint_sets=_rng(gq_hi, "{:.1f}"),
        l2_time_1=_rng(p16[0]["time_ratio_l2"], "{:.2f}"), l2_time_4=_rng(p16[1]["time_ratio_l2"], "{:.2f}"),
        l2_bw=(f"{min(v for x in p16 for v in x['required_l2_bw_ratio']):.1f}",
               f"{max(v for x in p16 for v in x['required_l2_bw_ratio']):.0f}"),
        kv_head_128k_mib=f"{cl_bytes_kv_head(131072) / 2 ** 20:.0f}",
        breakeven_N4=f"{math.ceil(max(be_n4) * 100) / 100:.2f}",
        f0_bytes_ratio=f"{min(h['asym_L32_G1_g1_m_over_N_to_0_bytes_ratio'].values()):.2f}",
        breakeven_1024_64k=f"{math.floor(be['N=65536,m=1024,G=4,n_a=1,g=4,P=2'] * 10) / 10:.1f}",
        peak_tflops=f"{led['hardware']['peak_flops_per_s'] / 1e12:.0f}",
        hbm_tbs=f"{led['hardware']['hbm_bytes_per_s'] / 1e12:.2f}",
        mufu=f"{led['hardware']['mufu_per_s'] / 1e12:.1f}",
    )
    return d


# ------------------------------------------------------------------ printing
def summary_md(led):
    rows = led["grid"]
    lines = ["| N | m | L | G | mode | n_a | g | FLOPs/dense | bytes/dense (no L2) | time/dense (no L2) | AI (no L2) | time/dense (L2) | L2 BW need / dense |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r["g"] not in (1,) or r["n_a"] not in (1, 4):
            continue
        b, w = r["ends"]["best"]["vs_dense"], r["ends"]["worst"]["vs_dense"]
        def iv(x, y, fmt="{:.2f}"):
            return fmt.format(x) if abs(x - y) < 5e-3 else (fmt + "-" + fmt).format(min(x, y), max(x, y))
        lines.append(f"| {r['N']} | {r['m']} | {r['L']} | {r['G']} | {'shared' if r['mode'] == 'shared_selection' else 'per-block'} | "
                     f"{r['n_a']} | {r['g']} | {b['flops_ratio']:.3f} | "
                     f"{iv(b['no_l2_reuse']['bytes_ratio'], w['no_l2_reuse']['bytes_ratio'])} | "
                     f"{iv(b['no_l2_reuse']['time_ratio'], w['no_l2_reuse']['time_ratio'])} | "
                     f"{iv(r['ends']['best']['no_l2_reuse']['arithmetic_intensity'], r['ends']['worst']['no_l2_reuse']['arithmetic_intensity'], '{:.1f}')} | "
                     f"{iv(b['kv_l2_resident']['time_ratio'], w['kv_l2_resident']['time_ratio'])} | "
                     f"{iv(b['kv_l2_resident']['required_l2_bw_ratio'], w['kv_l2_resident']['required_l2_bw_ratio'], '{:.1f}')} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", help="write roofline JSON here (canonical: results/efficiency/roofline.json)")
    ap.add_argument("--md", help="write the g = 1 grid summary (markdown) here")
    ap.add_argument("--no-e2e", action="store_true", help="skip the e2e key-pair check (reads results/e2e_r2)")
    ap.add_argument("--summary", action="store_true", help="print the headline numbers")
    a = ap.parse_args(argv)
    led = build(a.repo, not a.no_e2e)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(led, f, indent=1)
            f.write("\n")
    if a.md:
        with open(a.md, "w") as f:
            f.write(summary_md(led) + "\n")
    if a.summary or not (a.out or a.md):
        print(json.dumps(led["headline"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
