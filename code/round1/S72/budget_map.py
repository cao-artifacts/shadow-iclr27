#!/usr/bin/env python3
"""budget_map.py - S72 equal-budget conversion of the external baselines into the two cost
ledgers of S09 (code/tools/cost_ledger.py), for S47 (operator level), S57/S60 (end to end) and
S35 (official FlexPrefill / MInference).

Two ledgers, as in cost_ledger.py, never mixed:
  * key-pair ledger ("pairs"): the account anchor_gate.py evaluates in every run.  One pair is the
    QK+AV of one query-key pair (2d = 256 MACs at d = 128).  For the components that exist in our
    representation the charge is exactly anchor_gate's (selector rows 1 pair per history key and
    row; zero-order summary (d_v+1)/(2d) per history key; exact set L*m; causal triangle
    L(L+1)/2; k-bar, the per-query tilt and the remainder merge are NOT charged there).  Every
    component that only a baseline has is charged at MACs / (2d).
  * tight MAC ledger ("macs"): multiply-accumulates itemized as in App. G (cost_ledger.gate_terms,
    eq:app_cost_ours); each baseline adds its own itemized terms.
Both ledgers count multiply-accumulates only: unweighted additions (running sums, cluster sums,
means), exponentials, normalizations, sorting/top-k, k-means assignment argmins, O(L^3) or
O(d^3) eigensolvers and memory traffic are listed under ``not_counted`` and never summed.

All quantities are per query head and per block of L = 32 queries whose history has s keys (the
operator-level window has s = N history keys; end to end s = s_b, the block start).

Methods (names used in the JSON; "X-style" = our port to prefill blocks, see baseline_specs.md
section 11 for the rules):
  ours              anchor gate (n_a rows, max of the tilted distributions), drop or zero-order
  quoka_style       QuoKA representative-query selector (n_a rows = the queries least similar to the
                    block mean, cosine scoring, max over rows), drop or zero-order remainder
  per_query_topk    each query its own top-m (full QK scoring), drop or own zero-order remainder
  momentkv_prefix   MomentKV first-order estimator, untilted (count-weighted) moments of the
                    unselected history kept as running prefix sums minus the exact set
  momentkv_tilted   first-order KV moment on the anchor-tilted remainder rebuilt per block
                    (= S24 variant (4); our estimator extended, not MomentKV's)
  reskv_scratch     ResKV r cluster entries of the unselected history, k-means per block
  reskv_prefix      ResKV r clusters fitted once per head, running per-cluster sums minus H
  cobs_style        COBS second-order block scores (mean key + rank-r covariance per 32-key block)
Official methods with data-dependent patterns (no closed form per block):
  flexprefill       selector pairs in closed form; kept pairs measured by S35
  minference_vs     selector pairs in closed form; kept pairs bounded, measured by S35
  snapkv            prefill exact (cost 1.0); its saving is decode-time KV memory

Usage:
  python3 code/round1/S72/budget_map.py --out results/round1/S72/budget_map.json \
      --md results/round1/S72/budget_map.md
  python3 code/round1/S72/budget_map.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import cost_ledger as cl  # noqa: E402

D, DV, L = cl.D, cl.DV, cl.L
LK = 32            # COBS key-block size (v1 section 7.1: blocks of 32 keys)
COBS_R = 4         # COBS covariance rank (v1: r = 4)
RESKV_ITERS = 4    # ResKV: four Lloyd iterations (v1 App. B.3)
FLEX_BLOCK = 128   # FlexPrefill block_size / last-query block (v1 section 4.1; code a24b27bf5)
MINF_LAST_Q = 64   # MInference vertical-slash estimation rows (v2 Alg. 2; code d76b76e8)

NOT_COUNTED = ["unweighted additions (running/cluster/prefix sums, means)", "exponentials and normalizations",
               "top-k / sort / argmin selection", "O(L^3), O(d^3) eigensolvers", "memory traffic"]


def F(x):
    return Fraction(x)


def tri(Lb=L):
    return Fraction(Lb * (Lb + 1), 2)


# ================================================================== per-block, key-pair ledger
def pairs_terms(method, s, m, n_a=1, remainder="mean", r=16, G=1, n_fit_amortized=0, d=D, dv=DV, Lb=L):
    """Itemized key pairs of one block (history s, exact set m, n_a selector rows)."""
    two_d = 2 * d
    sp = cl.summary_pairs_per_key(remainder if remainder in ("mean", "drop") else "drop", d, dv)
    t = {}
    if method == "ours":
        t["selector_rows"] = F(n_a * s)
        if remainder == "mean":
            t["zero_order_summary"] = s * sp
    elif method == "quoka_style":
        t["selector_rows"] = F(n_a * s) / G                      # G > 1: GQA pre-aggregation (faithful)
        t["rep_query_subselection"] = Fraction((2 * Lb + 1) * d, two_d)
        t["key_normalization_amortized"] = Fraction(Lb * d, two_d)
        t["rep_query_normalization"] = Fraction(n_a * d, two_d)
        if remainder == "mean":
            t["zero_order_summary"] = s * sp
    elif method == "per_query_topk":
        t["full_scoring"] = F(Lb * s)
        if remainder == "own_mean":                              # each query its own zero-order state
            t["own_zero_order_summary"] = Lb * s * cl.summary_pairs_per_key("mean", d, dv)
    elif method == "momentkv_prefix":
        t["selector_rows"] = F(n_a * s)
        t["moment_maintenance"] = Fraction((Lb + m) * d * dv, two_d)      # add L new keys, subtract H members
        t["covariance_rank1_correction"] = Fraction(d * dv, two_d)
        t["per_query_eval"] = Fraction(Lb * (d * dv + d), two_d)          # S~ q and q.k-bar
    elif method == "momentkv_tilted":
        t["selector_rows"] = F(n_a * s)
        t["zero_order_summary"] = s * cl.summary_pairs_per_key("mean", d, dv)
        t["m1_build"] = Fraction((s - m) * d * dv, two_d)
        t["per_query_eval"] = Fraction(Lb * d * dv, two_d)
    elif method == "reskv_scratch":
        t["selector_rows"] = F(n_a * s)
        t["kmeans_distances"] = Fraction(RESKV_ITERS * r * (s - m) * d, two_d)
        t["entry_eval"] = F(Lb * r)
    elif method == "reskv_prefix":
        t["selector_rows"] = F(n_a * s)
        t["centroid_fit_amortized"] = Fraction(RESKV_ITERS * r * n_fit_amortized * d, two_d)
        t["new_key_assignment"] = Fraction(Lb * r * d, two_d)
        t["entry_eval"] = F(Lb * r)
    elif method == "cobs_style":
        nblk = math.ceil(s / LK)
        t["key_block_descriptors_amortized"] = Fraction(LK * LK * d + COBS_R * LK * d, two_d)
        t["block_scoring"] = Fraction(n_a * nblk * (1 + COBS_R) * d, two_d)
        if remainder == "mean":                                  # our remainder needs one exact anchor row
            t["remainder_anchor_row"] = F(s)
            t["zero_order_summary"] = s * sp
    else:
        raise KeyError(method)
    mm = m
    if method == "cobs_style":
        mm = min(s, LK * math.ceil(m / LK))                      # whole key blocks
    t["exact_set"] = F(Lb * mm)
    t["causal_triangle"] = tri(Lb)
    return t


def block_pairs(method, s, m, **kw):
    return sum(pairs_terms(method, s, m, **kw).values())


# ================================================================== per-block, tight MAC ledger
def mac_terms(method, s, m, n_a=1, remainder="mean", r=16, G=1, n_fit_amortized=0, d=D, dv=DV, Lb=L):
    t = {}
    if method in ("ours", "quoka_style"):
        t.update(cl.gate_terms(s, m, n_a, "mean" if remainder == "mean" else "drop", d, dv, Lb))
        if method == "quoka_style":
            t["anchor_qk"] = Fraction(n_a * d * s, G)
            t["rep_query_subselection"] = (2 * Lb + 1) * d
            t["key_normalization_amortized"] = Lb * d
            t["rep_query_normalization"] = n_a * d
        return t
    if method == "per_query_topk":
        t["full_scoring"] = Lb * d * s
        t["exact_set_av"] = Lb * d * m            # QK of the exact keys reused from the scoring pass (S09)
        if remainder == "own_mean":
            t["own_kbar"] = Lb * d * s
            t["own_remainder_states"] = Lb * (dv + 1) * (s - m)
            t["remainder_merge"] = Lb * (dv + 1)
        t["causal_triangle"] = (Lb * (Lb + 1) // 2) * 2 * d
        return t
    t["anchor_qk"] = n_a * d * s
    if method == "momentkv_prefix":
        t["moment_maintenance"] = (Lb + m) * d * dv
        t["covariance_rank1_correction"] = d * dv
        t["per_query_eval"] = Lb * (d * dv + d)
        t["remainder_merge"] = Lb * (dv + 1)
    elif method == "momentkv_tilted":
        t["kbar_O"] = d * (s - m)
        t["remainder_states"] = (dv + 1) * (s - m)
        t["m1_build"] = d * dv * (s - m)
        t["per_query_tilt"] = Lb * d
        t["per_query_eval"] = Lb * d * dv
        t["remainder_merge"] = Lb * (dv + 1)
    elif method == "reskv_scratch":
        t["kmeans_distances"] = RESKV_ITERS * r * (s - m) * d
        t["entry_eval"] = Lb * 2 * d * r
    elif method == "reskv_prefix":
        t["centroid_fit_amortized"] = RESKV_ITERS * r * n_fit_amortized * d
        t["new_key_assignment"] = Lb * r * d
        t["entry_eval"] = Lb * 2 * d * r
    elif method == "cobs_style":
        del t["anchor_qk"]
        nblk = math.ceil(s / LK)
        t["key_block_descriptors_amortized"] = LK * LK * d + COBS_R * LK * d
        t["block_scoring"] = n_a * nblk * (1 + COBS_R) * d
        m = min(s, LK * math.ceil(m / LK))
        if remainder == "mean":
            t["remainder_anchor_row"] = d * s
            t["kbar"] = d * s
            t["remainder_states"] = (dv + 1) * (s - m)
            t["per_query_tilt"] = Lb * d
            t["remainder_merge"] = Lb * (dv + 1)
    else:
        raise KeyError(method)
    t["exact_set"] = Lb * 2 * d * m
    t["causal_triangle"] = (Lb * (Lb + 1) // 2) * 2 * d
    return t


def block_macs(method, s, m, **kw):
    return sum(mac_terms(method, s, m, **kw).values())


# ================================================================== state per block (B axis of S47)
def state_numbers(method, remainder="mean", r=16, s=None, d=D, dv=DV, Lb=L):
    if method in ("ours", "quoka_style"):
        return d + dv + 1 if remainder == "mean" else 0
    if method == "per_query_topk":
        return Lb * (d + dv + 1) if remainder == "own_mean" else 0
    if method == "momentkv_prefix":
        return 1 + d + dv + d * dv
    if method == "momentkv_tilted":
        return d + dv + 1 + d * dv
    if method in ("reskv_scratch", "reskv_prefix"):
        return r * (d + dv + 1)
    if method == "cobs_style":
        base = (d + COBS_R * d) * math.ceil(s / LK)             # selection descriptors of the whole history
        return base + (d + dv + 1 if remainder == "mean" else 0)
    raise KeyError(method)


# ================================================================== equal cost: drop arm m'
def equal_cost_m_prime(method, s, m, ledger="pairs", **kw):
    """Exact-set size m' of our drop arm (same n_a rows) whose block cost equals the method's.
    Returns (m' as Fraction before rounding, rounded int capped at s, capped flag)."""
    n_a = kw.get("n_a", 1)
    if ledger == "pairs":
        c = block_pairs(method, s, m, **kw)
        base = F(n_a * s) + tri()
        per_key = F(L)
    else:
        c = block_macs(method, s, m, **kw)
        base = F(n_a * D * s + (L * (L + 1) // 2) * 2 * D)
        per_key = F(L * 2 * D)
    mp = (c - base) / per_key
    mr = int(round(mp))
    return mp, min(mr, s), mr >= s


# ================================================================== whole prefill (key-pair fraction)
def prefill_pairs(method, N, frac, **kw):
    """Whole prefill of N tokens per head: first block and a final partial block dense (as
    anchor_gate), gated blocks at m_b = max(1, round(frac*s_b)) capped at s_b."""
    nb, tail = divmod(N, L)
    L0 = min(L, N)
    cost = Fraction(L0 * (L0 + 1), 2)
    if tail and nb > 0:
        s_t = nb * L
        cost += F(tail * s_t) + Fraction(tail * (tail + 1), 2)
    for b in range(1, nb):
        s = b * L
        cost += block_pairs(method, s, cl.m_for_frac(s, frac), **kw)
    return cost


def prefill_frac(method, N, frac, **kw):
    return prefill_pairs(method, N, frac, **kw) / cl.exact_pairs(N)


# ================================================================== official data-dependent methods
def flexprefill_selector_pairs(N, query_aware_heads_fraction=0.0, block=FLEX_BLOCK):
    """Per query head: the last-block QK (block x N, masked future entries included, as
    real_method_audit.selection_cost counts einsum outputs), the pooled-query row against the N/block
    pooled keys, and for query-aware heads the (N/block)^2 pooled-query x pooled-key scores."""
    nb = math.ceil(N / block)
    return F(min(block, N) * N) + F(nb) + F(query_aware_heads_fraction) * nb * nb


def flexprefill_cost_frac(N, kept_pair_fraction, query_aware_heads_fraction=0.0):
    return F(kept_pair_fraction) + flexprefill_selector_pairs(N, query_aware_heads_fraction) / cl.exact_pairs(N)


def flexprefill_kept_floor(N, min_budget=1024, block=FLEX_BLOCK):
    """Kept-pair fraction forced by min_budget alone (per head): every query block row keeps at least
    n_min = ceil(min_budget/block) vertical and n_min slash blocks (code a24b27bf5: num_*_blocks are
    clamped to >= min_budget blocks; the first vertical and the diagonal slash block are always kept).
    Returns (low, high): low if the two sets coincide (n_min blocks per row), high if disjoint
    (2 n_min), counting whole causal blocks (the diagonal block counted as a full block; an
    approximation at the block level)."""
    nb = math.ceil(N / block)
    nmin = math.ceil(min_budget / block)
    tot = nb * (nb + 1) // 2
    low = sum(min(r + 1, nmin) for r in range(nb))
    high = sum(min(r + 1, 2 * nmin) for r in range(nb))
    return low / tot, high / tot


def minference_vs_selector_pairs(N, last_q=MINF_LAST_Q):
    return F(min(last_q, N) * N)


def minference_vs_kept_upper(N, v, s_):
    """Upper bound on kept causal pairs per head: vertical columns (at least 30) and slash
    diagonals (at least 50) each cover at most N pairs (MInference v2 code: max(v, 30), max(s, 50))."""
    return F((min(N, max(v, 30)) + min(N, max(s_, 50))) * N)


def minference_vs_cost_frac_upper(N, v, s_):
    return (minference_vs_kept_upper(N, v, s_) + minference_vs_selector_pairs(N)) / cl.exact_pairs(N)


def minference_vs_budget_for_target(N, target_frac):
    """v + s such that the upper bound equals target_frac (a lower bound on the v + s needed)."""
    return float(target_frac * cl.exact_pairs(N) / N - MINF_LAST_Q)


def e2e_lengths():
    """Prompt lengths N of the 200 end-to-end inputs per model (exact-arm unit JSONs of results/e2e_r2)."""
    import glob
    out = {}
    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        fs = sorted(glob.glob(os.path.join(REPO, "results", "e2e_r2", run, "*.exact.json")))
        out[run] = [int(json.load(open(f))["N"]) for f in fs]
    return out


# ================================================================== build tables
METHOD_CELLS = [
    # (method, remainder, extra kwargs, label)
    ("ours", "drop", {}, "ours + drop"),
    ("ours", "mean", {}, "ours + zero-order"),
    ("quoka_style", "drop", {}, "QuoKA-style + drop"),
    ("quoka_style", "mean", {}, "QuoKA-style + zero-order"),
    ("per_query_topk", "drop", {}, "per-query top-k + drop"),
    ("per_query_topk", "own_mean", {}, "per-query top-k + own zero-order"),
    ("momentkv_prefix", "moment1", {}, "MomentKV-style first order (untilted, prefix sums)"),
    ("momentkv_tilted", "moment1", {}, "tilted first-order moment (S24 (4))"),
    ("reskv_scratch", "clusters", {"r": 16}, "ResKV-style r=16 (k-means per block)"),
    ("reskv_scratch", "clusters", {"r": 4}, "ResKV-style r=4 (k-means per block)"),
    ("cobs_style", "drop", {}, "COBS-style + drop"),
    ("cobs_style", "mean", {}, "COBS-style + zero-order"),
]


def cell_record(method, remainder, extra, s, m, n_a):
    kw = dict(n_a=n_a, remainder=remainder, **extra)
    pt = pairs_terms(method, s, m, **kw)
    mt = mac_terms(method, s, m, **kw)
    dense_pairs = F(L * s) + tri()
    dense_macs = cl.dense_block_macs(s)
    mp_p, mr_p, cap_p = equal_cost_m_prime(method, s, m, "pairs", **kw)
    mp_m, mr_m, cap_m = equal_cost_m_prime(method, s, m, "macs", **kw)
    return dict(
        method=method, remainder=remainder, **extra, s=s, m=m, n_a=n_a,
        pairs_terms={k: float(v) for k, v in pt.items()}, pairs_total=float(sum(pt.values())),
        pairs_over_dense=float(sum(pt.values()) / dense_pairs),
        macs_terms={k: float(v) for k, v in mt.items()}, macs_total=float(sum(mt.values())),
        macs_over_dense=float(sum(mt.values()) / dense_macs),
        state_numbers=state_numbers(method, remainder, extra.get("r", 16), s),
        equal_cost_drop_m_prime=dict(pairs=dict(exact=float(mp_p), rounded=mr_p, capped_at_dense=cap_p),
                                     macs=dict(exact=float(mp_m), rounded=mr_m, capped_at_dense=cap_m)))


def build():
    out = dict(step="S72", ledgers="key-pair (anchor_gate account, 1 pair = 2d MACs) and tight MAC (App. G)",
               constants=dict(d=D, d_v=DV, L=L, cobs_key_block=LK, cobs_rank=COBS_R, reskv_lloyd_iters=RESKV_ITERS,
                              flexprefill_block=FLEX_BLOCK, minference_last_q=MINF_LAST_Q),
               not_counted=NOT_COUNTED, blocks={}, prefill={}, official={})
    for N in (4096, 16352):
        for n_a in (1, 4):
            for tag, fr in (("1/128", 1 / 128), ("1/64", 1 / 64), ("1/16", 1 / 16), ("1/4", 1 / 4)):
                m = cl.m_for_frac(N, fr)
                key = f"N={N},n_a={n_a},f={tag}"
                out["blocks"][key] = [cell_record(meth, rem, ex, N, m, n_a) for meth, rem, ex, _ in METHOD_CELLS]
    # whole-prefill key-pair fraction at the end-to-end budgets (N = 16384, the synthetic inputs)
    for n_a in (1, 4):
        for tag, fr in (("1/4", 0.25), ("1/8", 0.125)):
            rows = {}
            for meth, rem in (("ours", "mean"), ("ours", "drop"), ("quoka_style", "mean"), ("quoka_style", "drop")):
                rows[f"{meth}/{rem}"] = float(prefill_frac(meth, 16384, fr, n_a=n_a, remainder=rem))
            out["prefill"][f"N=16384,n_a={n_a},f={tag}"] = rows
    ref = float(cl.keypair_prefill_frac(16384, 0.25, 4, "mean"))
    q = out["prefill"]["N=16384,n_a=4,f=1/4"]["quoka_style/mean"]
    out["prefill"]["quoka_vs_fixed_mean_1/4@a4"] = dict(ours_cost_ledger=ref, quoka_style=q,
                                                       relative_difference=(q - ref) / ref)
    # official methods
    fp = {}
    for N in (4194, 8192, 14182, 16384):
        fp[str(N)] = dict(selector_pairs_no_query_aware=float(flexprefill_selector_pairs(N, 0.0)),
                          selector_share_of_dense=float(flexprefill_selector_pairs(N, 0.0) / cl.exact_pairs(N)),
                          selector_share_all_query_aware=float(flexprefill_selector_pairs(N, 1.0) / cl.exact_pairs(N)))
    ns = e2e_lengths()
    floors = {}
    for mb in (512, 1024):
        rec = {}
        for N in (4194, 8192, 16384):
            lo, hi = flexprefill_kept_floor(N, mb)
            rec[str(N)] = dict(kept_floor_low=lo, kept_floor_high=hi,
                               cost_floor_high=hi + float(flexprefill_selector_pairs(N) / cl.exact_pairs(N)))
        for run, lst in ns.items():
            his = [flexprefill_kept_floor(N, mb)[1] + float(flexprefill_selector_pairs(N) / cl.exact_pairs(N)) for N in lst]
            los = [flexprefill_kept_floor(N, mb)[0] + float(flexprefill_selector_pairs(N) / cl.exact_pairs(N)) for N in lst]
            rec[f"mean_over_{run}_inputs"] = dict(n_units=len(lst), cost_floor_low=sum(los) / len(los),
                                                  cost_floor_high=sum(his) / len(his))
        floors[f"min_budget={mb}"] = rec
    fp["cost_floor_from_min_budget"] = floors
    mi = {}
    for N in (4194, 16384):
        mi[str(N)] = dict(selector_share_of_dense=float(minference_vs_selector_pairs(N) / cl.exact_pairs(N)),
                          v_plus_s_for_cost_393_upper_bound=minference_vs_budget_for_target(N, Fraction(393, 1000)),
                          cost_upper_bound={f"{v}/{s_}": float(minference_vs_cost_frac_upper(N, v, s_))
                                            for v, s_ in ((128, 512), (512, 2048), (1000, 6096), (1000, 2155))})
    out["official"] = dict(flexprefill=fp, minference_vs=mi,
                           snapkv=dict(prefill_cost_frac=1.0, note="prefill is exact; compression acts on the decode cache"))
    return out


def to_md(res):
    lines = ["# S72 budget map (generated by code/round1/S72/budget_map.py; do not edit)", ""]
    lines.append("Per block of L = 32 queries over N history keys, per query head. pairs = key-pair ledger "
                 "(anchor_gate account); MACs = tight ledger (App. G). m' = exact-set size of our drop arm "
                 "(same n_a) with the same block cost; 'dense' = m' reaches N; a negative m' means our drop arm "
                 "with the same n_a rows costs more even at m' = 0. State for COBS-style = selection descriptors of "
                 "the whole history ((1+r)d per 32 keys, a cache addition) plus the remainder state.")
    for key in ("N=16352,n_a=1,f=1/128", "N=16352,n_a=1,f=1/16", "N=16352,n_a=4,f=1/4", "N=4096,n_a=1,f=1/128"):
        lines += ["", f"## {key}", "",
                  "| cell | pairs / dense | MACs / dense | state per block | m' (pairs) | m' (MACs) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for rec, (_, _, _, label) in zip(res["blocks"][key], METHOD_CELLS):
            ep, em = rec["equal_cost_drop_m_prime"]["pairs"], rec["equal_cost_drop_m_prime"]["macs"]
            fmt = lambda e: "dense" if e["capped_at_dense"] else str(e["rounded"])
            lines.append(f"| {label} | {rec['pairs_over_dense']:.4f} | {rec['macs_over_dense']:.4f} | "
                         f"{rec['state_numbers']} | {fmt(ep)} | {fmt(em)} |")
    lines += ["", "## Whole prefill, key-pair fraction (N = 16384)", ""]
    for k, v in res["prefill"].items():
        lines.append(f"- {k}: {json.dumps(v)}")
    lines += ["", "## Official methods (closed-form parts)", "", "```json",
              json.dumps(res["official"], indent=1), "```", ""]
    return "\n".join(lines)


# ================================================================== self-test
def selftest():
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    for s, m, n_a, rem in ((4096, 32, 1, "mean"), (16352, 128, 4, "drop"), (8192, 2048, 4, "mean"), (64, 1, 1, "mean")):
        check(f"ours pairs == cost_ledger.keypair_block_pairs s={s} m={m} n_a={n_a} {rem}",
              block_pairs("ours", s, m, n_a=n_a, remainder=rem) == cl.keypair_block_pairs(s, m, n_a, rem))
        check(f"ours macs == cost_ledger.gate_block_macs s={s} m={m} n_a={n_a} {rem}",
              block_macs("ours", s, m, n_a=n_a, remainder=rem) == cl.gate_block_macs(s, m, n_a, rem))
    check("whole prefill ours == cost_ledger.keypair_prefill_pairs (16384, 1/4, a4, mean)",
          prefill_pairs("ours", 16384, 0.25, n_a=4, remainder="mean") == cl.keypair_prefill_pairs(16384, 0.25, 4, "mean"))
    check("whole prefill ours == cost_ledger (14183, 1/8, a4, drop)",
          prefill_pairs("ours", 14183, 0.125, n_a=4, remainder="drop") == cl.keypair_prefill_pairs(14183, 0.125, 4, "drop"))
    d_q = block_pairs("quoka_style", 8192, 2048, n_a=4, remainder="mean") - block_pairs("ours", 8192, 2048, n_a=4, remainder="mean")
    check(f"QuoKA-style overhead per block = 48.5 + n_a/2 pairs (got {float(d_q)})", d_q == Fraction(97, 2) + Fraction(4, 2))
    ref = cl.keypair_prefill_frac(16384, 0.25, 4, "mean")
    q = prefill_frac("quoka_style", 16384, 0.25, n_a=4, remainder="mean")
    check(f"QuoKA-style 1/4 @ 4 rows within 1% of fixed_mean_1/4@a4 ({float(q):.5f} vs {float(ref):.5f})",
          abs(q - ref) / ref < Fraction(1, 100))
    t, *_ = cl.operator_terms("per_query_topk_1_128_drop", 16352, 128)
    check("per-query top-k drop MACs == S09 operator row (67,637,248 at N=16352, m=128)",
          block_macs("per_query_topk", 16352, 128, remainder="drop") == sum(t.values()) == 67637248)
    # equal cost reproduces S09's key-pair m' for the zero-order arm: m' = m + N(d_v+1)/(2dL)
    mp, _, _ = equal_cost_m_prime("ours", 8192, 2048, "pairs", n_a=1, remainder="mean")
    check("equal-cost m' (pairs) of ours+zero-order == m + 129N/8192", mp == 2048 + Fraction(129 * 8192, 8192))
    mp, _, _ = equal_cost_m_prime("ours", 16384, 4096, "macs", n_a=4, remainder="mean")
    exp = 4096 + Fraction(D * 16384 + (DV + 1) * (16384 - 4096) + L * D + L * (DV + 1), 2 * D * L)
    check("equal-cost m' (MACs) of ours+zero-order == S09 tight formula", mp == exp)
    # tilted first-order moment: drop arm at the same cost is always dense
    check("tilted M1 equal-cost m' is capped at dense for every budget",
          all(equal_cost_m_prime("momentkv_tilted", 16352, cl.m_for_frac(16352, f), "pairs", remainder="moment1")[2]
              for f in (1 / 128, 1 / 64, 1 / 16, 1 / 4)))
    # ResKV construction near dense at r = 16 (S47 review2 statement)
    rt = block_pairs("reskv_scratch", 16352, 128, remainder="clusters", r=16) / (F(L * 16352) + tri())
    check(f"ResKV-style r=16 block cost within [0.9, 1.3] x dense ({float(rt):.3f})", Fraction(9, 10) <= rt <= Fraction(13, 10))
    # COBS-style scoring is cheaper than one exact anchor row by (1+r)/(2*LK)
    sc = pairs_terms("cobs_style", 16352, 128, n_a=1, remainder="drop")["block_scoring"]
    check("COBS-style scoring = n_a * ceil(s/32) * (1+r)/2 pairs", sc == Fraction(math.ceil(16352 / 32) * 5, 2))
    # FlexPrefill selector share at N = 16384 is 256/(N+1) + tiny
    fs = flexprefill_selector_pairs(16384) / cl.exact_pairs(16384)
    check(f"FlexPrefill selector share at 16384 ~ 256/N ({float(fs):.5f})", abs(fs - Fraction(256, 16385)) < Fraction(1, 10 ** 5))
    print("ALL PASS" if fails == 0 else f"{fails} FAIL")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--md")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return 1 if selftest() else 0
    res = build()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
            f.write("\n")
    if a.md:
        with open(a.md, "w") as f:
            f.write(to_md(res))
    if not (a.out or a.md):
        print(to_md(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
