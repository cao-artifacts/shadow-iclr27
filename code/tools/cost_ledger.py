#!/usr/bin/env python3
"""cost_ledger.py - executable cost ledger of the anchor-gated representation (paper App. G).

One file produces every cost number of Appendix G (eq:app_cost_ours, tab:app_cost), the
cost column of the end-to-end tables, and the resource rows of the operator table, so the
formulas, the table and the runs cannot drift apart.

TWO LEDGERS, NEVER MIXED
  * tight MAC ledger (keys ``*_macs``): multiply-accumulates of the matrix products per block of
    L queries over N history keys, itemized as in App. G (eq:app_cost_ours = anchor QK rows +
    tilted mean k-bar + zero-order states over the N-m unselected keys + exact set + per-query
    tilt + remainder merge + in-block causal triangle).  Exponentials, normalizations, the top-m
    selection and memory traffic are not counted.
  * key-pair ledger (keys ``*_key_pairs`` / ``*_frac``): the account that
    code/anchor/anchor_gate.py evaluates for every block of every run (lines 17-23, 132-153,
    302-307): anchor rows s_b pairs each, summary s_b*(d_v+1)/(2d) (0 when remainder="drop"),
    exact set L_b*m_b, causal triangle L_b(L_b+1)/2; the first block and a final partial block
    are dense; m_b = max(1, round(frac*s_b)) capped at s_b.  One key pair is the QK+AV of one
    query-key pair, 2d = 256 multiply-accumulates at d = 128.  Converted at that rate the unit is
    called **dense-equivalent MACs** (keys ``*_dense_equiv_macs``); it is never called "MACs".

Sections of the output JSON (``--out``):
  tab_app_cost          rows of tab:app_cost (LaTeX rows verbatim) and the eq:app_cost_ours check
  keypair_account       per-query / per-block coefficients of the key-pair account
  e2e_fixed_arms        closed-form cost_frac of every fixed-selector unit of results/e2e_r2
                        against the value stored in the unit JSON (tail arms have a dense
                        fallback that is data dependent and cannot be rebuilt in closed form)
  operator_rows         resources of the 8 original rows of tab:operator (N = 4096, 16352); the two rows
                        that step S43 added (tab_operator_rows) are printed by --operator-rows only
  fixed_m_share         N-dependent share at a fixed m, and whole-prefill MAC ratios
  prefill_share         attention share of whole-prefill MACs per model (from model_manifest)
  equal_cost            exact-set size m' of a drop arm with the cost of the mean arm
  text_claims           numbers quoted in the App. G / setup / gated prose, recomputed

Usage (from the repository root; writes only where --out/--units-csv point):
  python3 code/tools/cost_ledger.py                       # print the tab:app_cost LaTeX rows
  python3 code/tools/cost_ledger.py --out results/cost/cost_ledger.json
  python3 code/tools/cost_ledger.py --operator-rows --prefill-share --equal-cost --fixed-m
  python3 code/tools/cost_ledger.py --no-e2e ...          # skip the 2000 unit JSONs
Tests: python3 code/tools/tests_cost_ledger.py (needs torch + code/env.sh for the gate_layer test).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from fractions import Fraction
from functools import lru_cache

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

# ------------------------------------------------------------------ constants of the paper
D = 128          # key dimension d
DV = 128         # value dimension d_v
L = 32           # block size (queries per block)
R_DIR = 8        # few-direction summary: r
FRACS_E2E = {    # arm name (unit JSON "arm") -> (selector, frac, remainder, n_anchor_rows)
    "fixed_mean_1/4": ("fixed", 0.25, "mean", 1),
    "fixed_mean_1/4@a4": ("fixed", 0.25, "mean", 4),
    "fixed_mean_1/8@a4": ("fixed", 0.125, "mean", 4),
    "fixed_mean_1/32@a4": ("fixed", 1 / 32, "mean", 4),
    "fixed_drop_1/8@a4": ("fixed", 0.125, "drop", 4),
}
E2E_RUNS = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
PREFILL_NS = (4096, 8192, 16384, 32768, 65536, 131072)
TAB_APP_COST_NS = (4096, 16384, 32768, 65536, 131072)


def m_r(r: int) -> int:
    """Number of block states of the separable P2 summary on r directions: 1 + r + r(r+1)/2."""
    return 1 + r + r * (r + 1) // 2


def m_for_frac(s: int, frac: float) -> int:
    """anchor_gate._m_for_frac / h2lab: m = max(1, round(frac*s)) capped at s (round half to even,
    as torch.round and Python round do on the same float64 product)."""
    m = int(round(float(s) * float(frac)))
    return min(max(1, m), s)


# ================================================================== tight MAC ledger
def dense_block_macs(N, d=D, L=L):
    """Dense attention for a block of L queries over N history keys: L*2d*N + L(L+1)/2*2d
    (= 64dN + 1056d at L = 32)."""
    return L * 2 * d * N + (L * (L + 1) // 2) * 2 * d


def gate_terms(N, m, n_a, remainder="mean", d=D, dv=DV, L=L, tilt=True, merge=True):
    """Itemized MACs of one gated block (App. G list, eq:app_cost_ours).  remainder="drop" keeps
    only the anchor QK rows, the exact set and the causal triangle."""
    t = {"anchor_qk": n_a * d * N}
    if remainder == "mean":
        t["kbar"] = d * N
        t["remainder_states"] = (dv + 1) * (N - m)
    t["exact_set"] = L * 2 * d * m
    if remainder == "mean":
        if tilt:
            t["per_query_tilt"] = L * d
        if merge:
            t["remainder_merge"] = L * (dv + 1)
    t["causal_triangle"] = (L * (L + 1) // 2) * 2 * d
    return t


def gate_block_macs(N, m, n_a, remainder="mean", **kw):
    return sum(gate_terms(N, m, n_a, remainder, **kw).values())


def eq_app_cost_ours(N, m, n_a, d=D, dv=DV, L=L):
    """eq:app_cost_ours as printed (L = 32): ((n_a+1)d + d_v + 1)N + (64d - d_v - 1)m + 1088d
    + 32(d_v + 1); written for general L as (2dL - d_v - 1)m + (L(L+1) + L)d + L(d_v + 1)."""
    return ((n_a + 1) * d + dv + 1) * N + (2 * d * L - dv - 1) * m + (L * (L + 1) + L) * d + L * (dv + 1)


def prefill_tight_macs(N, n_a, remainder, frac=None, m_abs=None, d=D, dv=DV, L=L):
    """Whole-prefill MACs of the tight ledger over N tokens (per head), block structure as in
    anchor_gate.gate_layer: first block and a final partial block dense.  With ``frac`` the exact
    set is m_b = max(1, round(frac*s_b)) capped at s_b (the runs); with ``m_abs`` it is a fixed
    m, and a block whose history s_b <= m is computed densely (its exact set would be the whole
    history).  Returns (ours, dense)."""
    nb, tail = divmod(N, L)
    ours = dense = 0
    L0 = min(L, N)
    first = (L0 * (L0 + 1) // 2) * 2 * d
    ours += first
    dense += first
    for b in range(1, nb):
        s = b * L
        db = dense_block_macs(s, d, L)
        dense += db
        if m_abs is not None:
            ours += db if s <= m_abs else gate_block_macs(s, m_abs, n_a, remainder, d=d, dv=dv, L=L)
        else:
            ours += gate_block_macs(s, m_for_frac(s, frac), n_a, remainder, d=d, dv=dv, L=L)
    if tail and nb > 0:
        s_t = nb * L
        dt = tail * 2 * d * s_t + (tail * (tail + 1) // 2) * 2 * d
        ours += dt
        dense += dt
    return ours, dense


# ================================================================== key-pair ledger
def summary_pairs_per_key(remainder, d=D, dv=DV):
    """Key pairs charged per history key for the zero-order summary: (d_v+1)/(2d); 0 for drop.
    anchor_gate.py writes (d+1)/(2d) with d = d_v (q, k, v share one head dimension)."""
    return Fraction(dv + 1, 2 * d) if remainder == "mean" else Fraction(0)


def keypair_block_pairs(s, m, n_a, remainder="mean", d=D, dv=DV, L=L):
    """Key pairs of one gated block with history s (anchor_gate.py lines 302-307)."""
    return s * (n_a + summary_pairs_per_key(remainder, d, dv)) + L * m + Fraction(L * (L + 1), 2)


@lru_cache(maxsize=None)
def keypair_prefill_pairs(N, frac, n_a, remainder="mean", d=D, dv=DV, L=L):
    """Key pairs of a whole prefill of N tokens per head, as anchor_gate.gate_layer counts them
    for selector="fixed" (lines 145-153 and 302-307).  Exact: integer arithmetic in units of
    1/(4d) key pair, returned as a Fraction.
    Note: for N < L the code charges the first block *and* the partial block over the same
    rows (cost N(N+1)); this function reproduces that bookkeeping (no run has N < L)."""
    S = 4 * d                                   # scale: summary (d_v+1)/(2d) and L(L+1)/2 become integers
    per_key = S * n_a + (2 * (dv + 1) if remainder == "mean" else 0)
    nb, tail = divmod(N, L)
    L0 = min(L, N)
    cost = 2 * d * L0 * (L0 + 1)
    if tail > 0:
        s_t = nb * L
        cost += S * tail * s_t + 2 * d * tail * (tail + 1)
    tri = 2 * d * L * (L + 1)
    for b in range(1, nb):
        s = b * L
        cost += s * per_key + S * L * m_for_frac(s, frac) + tri
    return Fraction(cost, S)


def exact_pairs(N):
    return Fraction(N * (N + 1), 2)


def keypair_prefill_frac(N, frac, n_a, remainder="mean", **kw):
    return keypair_prefill_pairs(N, frac, n_a, remainder, **kw) / exact_pairs(N)


# ================================================================== tab:app_cost
def tab_app_cost(ns=TAB_APP_COST_NS, frac=0.25):
    rows, latex = [], []
    for N in ns:
        m = int(N * frac)
        de = dense_block_macs(N)
        o1 = eq_app_cost_ours(N, m, 1)
        o4 = eq_app_cost_ours(N, m, 4)
        assert o1 == gate_block_macs(N, m, 1) and o4 == gate_block_macs(N, m, 4)
        k1 = float(keypair_prefill_frac(N, frac, 1))
        k4 = float(keypair_prefill_frac(N, frac, 4))
        r1, r4 = o1 / de, o4 / de
        line = (f"{N:<7,} & {de / 1e6:6.1f} M & {o1 / 1e6:5.1f} M & {o4 / 1e6:5.1f} M & "
                f"{_f3(r1)} / {_f3(r4)} & {_f3(k1)} / {_f3(k4)} \\\\")
        latex.append(line)
        rows.append(dict(N=N, m=m, dense_macs=de, gate_macs_1_anchor_row=o1, gate_macs_4_anchor_rows=o4,
                         mac_ratio_1_anchor_row=r1, mac_ratio_4_anchor_rows=r4,
                         keypair_prefill_frac_1_anchor_row=k1, keypair_prefill_frac_4_anchor_rows=k4,
                         latex=line))
    N, m = 16384, 4096
    eqc = dict(N=N, m=m, n_a=4, macs=eq_app_cost_ours(N, m, 4),
               macs_without_tilt_and_merge=gate_block_macs(N, m, 4, tilt=False, merge=False),
               terms_macs=gate_terms(N, m, 4),
               display=f"{eq_app_cost_ours(N, m, 4) / 1e6:.1f} M")
    return dict(caption_convention="Mega-MACs per block of L=32 queries with N history keys (d=d_v=128, m=N/4), "
                                   "eq:app_cost_ours for 1 and 4 anchor rows; MAC ratio = gate/dense (tight ledger); "
                                   "key-pair ratio = anchor_gate.py account for a whole prefill of N tokens (frac=1/4)",
                rows=rows, latex_rows=latex, eq_app_cost_ours_check=eqc)


def _f3(x):
    """.296 style (three decimals, no leading zero)."""
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


# ================================================================== key-pair account coefficients
def keypair_account():
    out = {}
    for n_a in (1, 4):
        sp = summary_pairs_per_key("mean")
        per_query_N = (n_a + sp) / L                      # key pairs per query per history key
        out[f"n_a={n_a}"] = dict(
            per_query_key_pairs_coef_N=float(per_query_N), per_query_key_pairs_coef_m=1.0,
            per_query_dense_equiv_macs_coef_N=float(per_query_N * 2 * D),
            per_query_dense_equiv_macs_coef_m=float(2 * D),
            asymptotic_block_frac_m_N_over_4=float((n_a + sp + Fraction(L, 4)) / L),
        )
    out["dense_equiv_macs_per_key_pair"] = 2 * D
    out["summary_key_pairs_per_history_key"] = float(summary_pairs_per_key("mean"))
    out["scope"] = ("anchor_gate.py cost_pairs: causal key pairs and summary construction only; the top-m "
                    "selection (sort / prefix sums of the anchor rows) is not charged; not a measured speedup")
    return out


# ================================================================== e2e fixed arms (acceptance a)
def e2e_fixed_arms(repo=REPO, units_rows=None):
    base = os.path.join(repo, "results", "e2e_r2")
    out = {}
    for run in E2E_RUNS:
        manifest = json.load(open(os.path.join(repo, "data", "wl", run, "model_manifest.json")))
        cfg = manifest["config"]
        Hq, n_layers = int(cfg["num_attention_heads"]), int(cfg["num_hidden_layers"])
        per_arm = {}
        files = sorted(glob.glob(os.path.join(base, run, "*.json")))
        for f in files:
            if os.path.basename(f) in ("summary.json",):
                continue
            u = json.load(open(f))
            arm = u.get("arm")
            if arm not in FRACS_E2E:
                continue
            sel, frac, rem, n_a = FRACS_E2E[arm]
            assert (u["selector"], float(u["level"]), u["remainder"], len(u["anchors"]), int(u["block"])) == \
                (sel, frac, rem, n_a, L), f"arm fields mismatch in {f}"
            N = int(u["N"])
            pairs = keypair_prefill_pairs(N, frac, n_a, rem)
            cf = float(pairs / exact_pairs(N))
            d_cf = abs(cf - float(u["cost_frac"]))
            cp_ok = (Fraction(u["cost_pairs"]) == pairs * n_layers * Hq and
                     Fraction(u["exact_pairs"]) == exact_pairs(N) * n_layers * Hq and
                     int(u["n_layers_logged"]) == n_layers)
            a = per_arm.setdefault(arm, dict(n=0, sum_closed=0.0, sum_json=0.0, max_abs_diff=0.0,
                                             n_cost_pairs_exact=0, N_min=N, N_max=N))
            a["n"] += 1
            a["sum_closed"] += cf
            a["sum_json"] += float(u["cost_frac"])
            a["max_abs_diff"] = max(a["max_abs_diff"], d_cf)
            a["n_cost_pairs_exact"] += int(cp_ok)
            a["N_min"], a["N_max"] = min(a["N_min"], N), max(a["N_max"], N)
            if units_rows is not None:
                units_rows.append((run, u["seq_id"], arm, N, repr(float(u["cost_frac"])), repr(cf), repr(d_cf),
                                   int(cp_ok)))
        res = {}
        for arm in FRACS_E2E:
            a = per_arm.get(arm)
            if not a:
                continue
            res[arm] = dict(n_units=a["n"], mean_cost_frac_closed_form=a["sum_closed"] / a["n"],
                            mean_cost_frac_unit_json=a["sum_json"] / a["n"], max_abs_diff=a["max_abs_diff"],
                            n_cost_pairs_bit_exact=a["n_cost_pairs_exact"], N_min=a["N_min"], N_max=a["N_max"])
        out[run] = dict(model=E2E_RUNS[run], Hq=Hq, n_layers=n_layers, arms=res)
    out["note"] = ("fixed-selector arms only; tail arms fall back to dense per block depending on the data, so "
                   "their cost cannot be rebuilt in closed form. cost_frac = cost_pairs/exact_pairs summed over "
                   "layers and query heads (identical per head for a fixed selector).")
    return out


# ================================================================== operator rows (tab:operator)
OPERATOR_ROW_SPECS = [
    # id, label in tab:operator, kind, frac (None = no exact set)
    ("anchor_only_r0", "anchor only ($r=0$)", "operator", None),
    ("local_r8_p2", "local $r=8$, $P_2$ summary", "operator", None),
    ("local_r8_exactexp", "local $r=8$, exact exponential (diagnostic)", "diagnostic", None),
    ("gate_1_128_drop", "gate $1/128$ $+$ drop", "operator", 1 / 128),
    ("gate_1_128_zero_order", "gate $1/128$ $+$ zero-order remainder", "operator", 1 / 128),
    ("gate_1_128_local_r8_exact", "gate $1/128$ $+$ local $r=8$ exact remainder (diagnostic)", "diagnostic", 1 / 128),
    ("gate_1_16_zero_order", "gate $1/16$ $+$ zero-order remainder", "operator", 1 / 16),
    ("per_query_topk_1_128_drop", "per-query own top-$k$ at $1/128$ $+$ drop (needs full scoring)", "operator", 1 / 128),
]
NOT_COUNTED_COMMON = ["exponentials and normalizations", "memory traffic"]


def operator_terms(row_id, N, m=None, n_a=1, d=D, dv=DV, L=L, r=R_DIR):
    """(terms_macs, state_numbers_per_block, exact_history_kv_per_block, index_entries_per_block,
    not_counted, extra) for one operator row; per block of L queries over N history keys."""
    Mr = m_r(r)
    tri = (L * (L + 1) // 2) * 2 * d
    if row_id == "anchor_only_r0":
        t = dict(anchor_qk=d * N, kbar=d * N, remainder_states=(dv + 1) * N, per_query_tilt=L * d,
                 remainder_merge=L * (dv + 1), causal_triangle=tri)
        return t, d + dv + 1, 0, 0, list(NOT_COUNTED_COMMON), {}
    if row_id == "local_r8_p2":
        t = dict(anchor_qk=d * N, kbar=d * N, tilted_covariance=d * (d + 1) * N // 2, basis_projection=r * d * N,
                 feature_states=Mr * (dv + 1) * N, query_contraction=L * (r * d + Mr * (dv + 1)),
                 causal_triangle=tri)
        extra = dict(
            build_terms=["tilted_covariance", "basis_projection", "feature_states"],
            not_counted_O_d3=dict(
                form_J_RCR_macs=2 * d ** 3,
                eigensolver_macs_at_unit_constant=d ** 3,
                convention=("O(d^3) per block, independent of N, listed separately and NOT included in total_macs: "
                            "forming J = beta*R*C*R is two dense d x d products (2 d^3 MACs); the dense symmetric "
                            "eigensolver is reported as c*d^3 with the constant c set to 1 (the true constant "
                            "depends on the LAPACK routine and is not modeled)")),
            M_r=Mr, r=r)
        return t, Mr * (dv + 1) + r * d + d, 0, 0, list(NOT_COUNTED_COMMON) + ["eigendecomposition (see not_counted_O_d3)"], extra
    if row_id in ("gate_1_128_drop",):
        t = gate_terms(N, m, n_a, "drop", d, dv, L)
        return t, 0, m, m, ["top-m selection over the N anchor scores"] + NOT_COUNTED_COMMON, {}
    if row_id in ("gate_1_128_zero_order", "gate_1_16_zero_order"):
        t = gate_terms(N, m, n_a, "mean", d, dv, L)
        return t, d + dv + 1, m, m, ["top-m selection over the N anchor scores"] + NOT_COUNTED_COMMON, {}
    if row_id == "per_query_topk_1_128_drop":
        t = dict(full_scoring=L * d * N, exact_set_av=L * d * m, causal_triangle=tri)
        return t, 0, L * m, L * m, (["per-query top-k selection (L selections over N scores per block)"]
                                    + NOT_COUNTED_COMMON), dict(
            note="QK of the exact keys is reused from the full scoring pass; each query reads its own m "
                 "keys and values, so the block reads L*m exact entries (at most min(L*m, N) distinct keys)")
    # ---- rows added to tab:operator by round-1 step S43 (see OPERATOR_ROW_SPECS_S43)
    if row_id == "gate_1_128_zero_order_kbarO":
        # the per-query factor is centered at the remainder mean k-bar_O = sum_{j in O} p_a(j) k_j / T,
        # computed over the N - m unselected keys; it replaces k-bar, so the state keeps its size
        t = {}
        for k, v in gate_terms(N, m, n_a, "mean", d, dv, L).items():
            if k == "kbar":
                t["kbar_O"] = d * (N - m)
            else:
                t[k] = v
        return t, d + dv + 1, m, m, ["top-m selection over the N anchor scores"] + NOT_COUNTED_COMMON, dict(
            note="k-bar_O replaces k-bar (d numbers): state size d + d_v + 1 as for the full-history center")
    if row_id == "per_query_topk_1_128_zero_order":
        # h2lab.py: every query keeps its own top-m keys and gives the rest the anchor-tilted logit
        # s_a(j) + beta (q_i - a)^T k-bar, so each query needs its own remainder sums S_0,i, S_1,i =
        # (sums over the whole history) - (sums over its own m keys)
        t = dict(full_scoring=L * d * N, kbar=d * N, remainder_states=(dv + 1) * N,
                 per_query_exclusion=L * m * (dv + 1), exact_set_av=L * d * m, per_query_tilt=L * d,
                 remainder_merge=L * (dv + 1), causal_triangle=tri)
        return t, d + L * (dv + 1), L * m, L * m, (["per-query top-k selection (L selections over N scores per block)"]
                                                   + NOT_COUNTED_COMMON), dict(
            note="state: k-bar plus one (S_0, S_1) pair of d_v + 1 numbers per query; the anchor logits are "
                 "part of the full scoring pass; each query reads its own m keys and values (L*m per block)")
    raise KeyError(row_id)


def operator_rows(N, n_a=1):
    rows = []
    de = dense_block_macs(N)
    for rid, label, kind, frac in OPERATOR_ROW_SPECS:
        row = dict(id=rid, label=label, kind=kind)
        if frac is not None:
            row["frac"] = frac
            row["m"] = m_for_frac(N, frac)
        if kind == "diagnostic":
            row["note"] = "diagnostic, not an operator: no cost is given"
            rows.append(row)
            continue
        t, st, kv, idx, nc, extra = operator_terms(rid, N, row.get("m"), n_a)
        row.update(state_numbers_per_block=st, exact_history_kv_per_block=kv, index_entries_per_block=idx,
                   terms_macs=t, total_macs=sum(t.values()), ratio_to_dense=sum(t.values()) / de,
                   reads_whole_history=True, not_counted=nc)
        row.update(extra)
        rows.append(row)
    return dict(N=N, n_anchor_rows=n_a, dense_macs=de, rows=rows)


# Rows that round-1 step S43 added to tab:operator (the symmetric per-query row of S20 and the k-bar_O
# row of S24). They are printed by --operator-rows (tab:operator order) and checked by the tests, but they
# are NOT stored in the ledger JSON, so results/cost/cost_ledger.json and its S09 archive copy stay
# byte-identical.
OPERATOR_ROW_SPECS_S43 = [
    ("gate_1_128_zero_order_kbarO", "gate $1/128$ $+$ zero-order remainder centered at $\\bar{k}_{\\mathcal{O}}$",
     "operator", 1 / 128),
    ("per_query_topk_1_128_zero_order",
     "per-query own top-$k$ at $1/128$ $+$ zero-order remainder (needs full scoring and a per-query remainder)",
     "operator", 1 / 128),
]
TAB_OPERATOR_ORDER = ["anchor_only_r0", "local_r8_p2", "local_r8_exactexp", "gate_1_128_drop",
                      "gate_1_128_zero_order", "gate_1_128_zero_order_kbarO", "gate_1_128_local_r8_exact",
                      "gate_1_16_zero_order", "per_query_topk_1_128_drop", "per_query_topk_1_128_zero_order"]


def tab_operator_rows(N, n_a=1):
    """All rows of tab:operator in table order: the 8 ledger rows of operator_rows() (unchanged) plus the
    S43 rows, built the same way."""
    base = operator_rows(N, n_a)
    by = {r["id"]: r for r in base["rows"]}
    de = base["dense_macs"]
    for rid, label, kind, frac in OPERATOR_ROW_SPECS_S43:
        row = dict(id=rid, label=label, kind=kind, frac=frac, m=m_for_frac(N, frac))
        t, st, kv, idx, nc, extra = operator_terms(rid, N, row["m"], n_a)
        row.update(state_numbers_per_block=st, exact_history_kv_per_block=kv, index_entries_per_block=idx,
                   terms_macs=t, total_macs=sum(t.values()), ratio_to_dense=sum(t.values()) / de,
                   reads_whole_history=True, not_counted=nc)
        row.update(extra)
        by[rid] = row
    return dict(N=N, n_anchor_rows=n_a, dense_macs=de, rows=[by[i] for i in TAB_OPERATOR_ORDER])


def operator_budget_sweep(N, n_a=1):
    out = {}
    for frac, tag in ((1 / 128, "N/128"), (1 / 16, "N/16")):
        m = m_for_frac(N, frac)
        rows = {}
        for rid, rem in (("gate_drop", "drop"), ("gate_zero_order", "mean")):
            t = gate_terms(N, m, n_a, rem)
            rows[rid] = dict(terms_macs=t, total_macs=sum(t.values()))
        t, *_ = operator_terms("per_query_topk_1_128_drop", N, m, n_a)
        rows["per_query_topk_drop"] = dict(terms_macs=t, total_macs=sum(t.values()))
        out[f"m={tag}"] = dict(m=m, rows=rows)
    return out


# ================================================================== fixed-m share
def fixed_m_share():
    out = {}
    for n_a in (1, 4):
        num = (n_a + 1) * D + DV + 1
        den = 64 * D
        out[f"n_a={n_a}"] = dict(numerator=num, denominator=den, value=num / den,
                                 formula="((n_a+1)d + d_v + 1)/(64d)")
    table = {}
    for n_a in (1, 4):
        for m in (256, 1024):
            key = f"n_a={n_a},m={m}"
            table[key] = {}
            for n in PREFILL_NS:
                ours, dense = prefill_tight_macs(n, n_a, "mean", m_abs=m)
                table[key][str(n)] = ours / dense
    out["whole_prefill_mac_ratio"] = table
    out["whole_prefill_convention"] = ("tight MAC ledger summed over all blocks of an n-token prompt (per head): "
                                       "first block dense; a block whose history s_b <= m is computed densely; "
                                       "every other block pays eq:app_cost_ours with the fixed m")
    return out


# ================================================================== prefill share (per model)
def prefill_share(repo=REPO, ns=PREFILL_NS):
    out = {}
    for run, name in E2E_RUNS.items():
        cfg = json.load(open(os.path.join(repo, "data", "wl", run, "model_manifest.json")))["config"]
        h, Hq, Hkv = int(cfg["hidden_size"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"])
        hd = int(cfg.get("head_dim") or h // Hq)
        inter, nl = int(cfg["intermediate_size"]), int(cfg["num_hidden_layers"])
        lin_tok_layer = h * Hq * hd + 2 * h * Hkv * hd + Hq * hd * h + 3 * h * inter
        per_n = {}
        for n in ns:
            attn = nl * Hq * hd * 2 * Fraction(n * n, 2)          # QK + AV, causal n^2/2, query heads
            lin = nl * n * lin_tok_layer
            per_n[str(n)] = dict(attention_macs=int(attn), linear_macs=lin, share=float(attn / (attn + lin)))
        out[run] = dict(model=name, config=dict(hidden_size=h, num_attention_heads=Hq, num_key_value_heads=Hkv,
                                                head_dim=hd, intermediate_size=inter, num_hidden_layers=nl),
                        linear_macs_per_token_per_layer=lin_tok_layer, per_n=per_n)
    out["convention"] = ("MAC share, not a time share: attention = QK+AV over query heads with causal n^2/2 pairs; "
                         "linear = q/k/v/o projections + 3 MLP matrices; embeddings, LM head, norms and "
                         "activations excluded; source data/wl/<run>/model_manifest.json config")
    return out


# ================================================================== equal cost (drop arm m')
def _nearest(x, den):
    k = round(x * den)
    return f"{k}/{den}"


def equal_cost(repo=REPO, with_e2e=True):
    """m' such that a drop arm (no k-bar, no states, no tilt/merge) costs as much as the mean arm
    at exact-set size m.  The anchor rows cancel, so m' does not depend on n_a."""
    out = {"key_pair": {}, "tight_mac": {}}
    sp = summary_pairs_per_key("mean")
    for tag, fr in (("m=N/4", Fraction(1, 4)), ("m=N/8", Fraction(1, 8)), ("m=N/128", Fraction(1, 128))):
        # key-pair: L*m' = L*m + N*sp  ->  m'/N = fr + sp/L (exact for every N)
        kp = fr + sp / L
        out["key_pair"][tag] = dict(m_prime_over_N=float(kp), m_prime_over_N_exact=str(kp),
                                    m_prime_over_m=float(kp / fr),
                                    nearest_k_over_64=_nearest(float(kp), 64),
                                    nearest_k_over_256=_nearest(float(kp), 256))
        # tight MAC: 64d m' = 64d m + dN + (d_v+1)(N-m) + 32d + 32(d_v+1)
        asym = fr + (D + (DV + 1) * (1 - fr)) / Fraction(2 * D * L)
        at = {}
        for N in (4096, 16384, 131072):
            m = fr * N
            mp = m + (D * N + (DV + 1) * (N - m) + L * D + L * (DV + 1)) / Fraction(2 * D * L)
            at[str(N)] = dict(m=float(m), m_prime=float(mp), m_prime_over_N=float(mp / N), m_prime_over_m=float(mp / m))
        out["tight_mac"][tag] = dict(m_prime_over_N_asymptotic=float(asym), m_prime_over_m_asymptotic=float(asym / fr),
                                     nearest_k_over_64=_nearest(float(asym), 64),
                                     nearest_k_over_256=_nearest(float(asym), 256), at_N=at)
    out["key_pair"]["summary_as_exact_keys_per_block"] = dict(
        over_N=float(sp / L), note="summary construction costs as much as this many extra exact keys per block, times N")
    if with_e2e:
        out["e2e_prefill_check"] = _equal_cost_e2e(repo)
    out["convention"] = ("drop arm: anchor rows + exact set + causal triangle; mean arm adds k-bar, the zero-order "
                         "states and (tight ledger) the per-query tilt and remainder merge. key_pair uses the code's "
                         "account (summary over all N keys); tight_mac uses eq:app_cost_ours")
    return out


def _equal_cost_e2e(repo):
    """Whole-prefill cost of candidate equal-cost drop arms over the input lengths of the runs."""
    res = {}
    cands = [("fixed_mean_1/4@a4", 0.25, "mean"), ("drop_1/4@a4", 0.25, "drop"),
             ("drop_17/64@a4", 17 / 64, "drop"), ("drop_71/256@a4", 71 / 256, "drop"),
             ("fixed_mean_1/8@a4", 0.125, "mean"), ("drop_1/8@a4", 0.125, "drop")]
    for run in E2E_RUNS:
        Ns = []
        for f in sorted(glob.glob(os.path.join(repo, "results", "e2e_r2", run, "*.fixed_mean_1-4_a4.json"))):
            Ns.append(int(json.load(open(f))["N"]))
        row = {"n_units": len(Ns)}
        for name, fr, rem in cands:
            kp = sum(float(keypair_prefill_frac(N, fr, 4, rem)) for N in Ns) / len(Ns)
            tm = 0.0
            for N in Ns:
                o, de = prefill_tight_macs(N, 4, rem, frac=fr)
                tm += o / de
            row[name] = dict(mean_keypair_cost_frac=kp, mean_tight_mac_ratio=tm / len(Ns))
        res[run] = row
    return res


# ================================================================== prose numbers
def text_claims():
    c = {}
    for n_a in (1, 4):
        coefN = ((n_a + 1) * D + DV + 1) / L
        coef_m = (2 * D * L - DV - 1) / L
        c[f"eq_app_cost_ours_n_a={n_a}"] = dict(
            coef_N_per_block=(n_a + 1) * D + DV + 1, coef_N_per_query=coefN, coef_m_per_query=coef_m,
            per_query_at_m_N_over_4=coefN + coef_m / 4, share_of_dense_256N=(coefN + coef_m / 4) / (2 * D))
    sp = summary_pairs_per_key("mean")
    c["setup_per_query_key_pairs"] = {f"n_a={n_a}": dict(coef_N=float((n_a + sp) / L), approx="(n_a/32 + 1/64)N + m",
                                                         dense_equiv_macs_coef_N=float((n_a + sp) / L * 2 * D))
                                      for n_a in (1, 4)}
    c["keypair_minus_tight_per_query_extra_anchor_rows"] = "(n_a-1)d/L = 4(n_a-1) dense-equivalent MACs per key"
    c["p2_covariance_vs_dense"] = dict(covariance_macs_per_N=D * (D + 1) // 2, dense_macs_per_N=64 * D,
                                       ratio=(D * (D + 1) / 2) / (64 * D))
    c["gated_summary_as_exact_keys"] = dict(over_N=float(sp / L), times_exact_set_at_N_over_128=float((sp / L) * 128))
    c["exact_set_at_N_over_128_longest"] = m_for_frac(16352, 1 / 128)
    return c


# ================================================================== driver
def build(repo=REPO, with_e2e=True, units_rows=None):
    out = dict(
        schema="cost_ledger/1",
        generated_by="code/tools/cost_ledger.py",
        constants=dict(d=D, d_v=DV, L=L, r=R_DIR, M_r=m_r(R_DIR), dense_equiv_macs_per_key_pair=2 * D),
        ledgers=dict(
            tight_mac=("multiply-accumulates of the matrix products per block (App. G list, eq:app_cost_ours); "
                       "keys *_macs"),
            key_pair=("anchor_gate.py account in key pairs (QK+AV of one query-key pair); times 2d = 256 it is "
                      "'dense-equivalent MACs' (keys *_dense_equiv_macs), never 'MACs'; keys *_key_pairs / *_frac")),
        tab_app_cost=tab_app_cost(),
        keypair_account=keypair_account(),
    )
    if with_e2e:
        out["e2e_fixed_arms"] = e2e_fixed_arms(repo, units_rows)
    out["operator_rows"] = {f"N={N}": operator_rows(N) for N in (4096, 16352)}
    out["operator_rows_budget_sweep"] = {f"N={N}": operator_budget_sweep(N) for N in (4096, 16352)}
    out["fixed_m_share"] = fixed_m_share()
    out["prefill_share"] = prefill_share(repo)
    out["equal_cost"] = equal_cost(repo, with_e2e)
    out["text_claims"] = text_claims()
    return out


def _print_operator_rows(led):
    for key, blk in led["operator_rows"].items():
        print(f"\n### operator rows, {key} (n_a=1, dense {blk['dense_macs']:,} MACs per block)")
        print("| row | m | states/block | exact KV/block | total MACs | / dense | terms |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for r in blk["rows"]:
            if r["kind"] == "diagnostic":
                print(f"| {r['label']} | {r.get('m', '')} | - | - | - | - | diagnostic, not an operator |")
                continue
            terms = ", ".join(f"{k} {v:,}" for k, v in r["terms_macs"].items())
            print(f"| {r['label']} | {r.get('m', '')} | {r['state_numbers_per_block']:,} | "
                  f"{r['exact_history_kv_per_block']:,} | {r['total_macs']:,} | {r['ratio_to_dense']:.4f} | {terms} |")
    # all rows of tab:operator in table order, including the two rows added by S43 (not in the JSON)
    for N in (4096, 16352):
        blk = tab_operator_rows(N)
        print(f"\n### tab:operator in table order incl. the S43 rows, N={N} (n_a=1, dense {blk['dense_macs']:,} MACs per block)")
        print("| row | m | states/block | exact KV/block | exact KV/query | total MACs | / dense | terms |")
        print("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in blk["rows"]:
            if r["kind"] == "diagnostic":
                print(f"| {r['label']} | {r.get('m', '')} | - | - | - | - | - | diagnostic, not an operator |")
                continue
            per_q = r["exact_history_kv_per_block"] // L if r["id"].startswith("per_query") else r["exact_history_kv_per_block"]
            terms = ", ".join(f"{k} {v:,}" for k, v in r["terms_macs"].items())
            print(f"| {r['label']} | {r.get('m', '')} | {r['state_numbers_per_block']:,} | "
                  f"{r['exact_history_kv_per_block']:,} | {per_q:,} | {r['total_macs']:,} | {r['ratio_to_dense']:.4f} | {terms} |")


def prefill_saving_bound(ps, N=16384, frac=0.25, n_a=4, remainder="mean"):
    """Upper bound on the saving of a whole N-token prefill (plan step S46, App. G sentence):
    attention share of the prefill MACs x (1 - cost fraction of the gated attention).  The cost
    fraction is taken on both ledgers: the key-pair account of the runs (keypair_prefill_frac, the
    last column of tab:app_cost) and the tight MAC ledger summed over the same prefill
    (prefill_tight_macs).  Selection, exponentials and memory traffic are in neither ledger, so the
    real saving is smaller.  ``ps`` is the prefill_share section of the ledger.  Not part of build(),
    so results/cost/cost_ledger.json is unchanged; the S46 numbers file stores its output."""
    kp = float(keypair_prefill_frac(N, frac, n_a, remainder))
    ours, dense = prefill_tight_macs(N, n_a, remainder, frac=frac)
    tm = ours / dense
    out = dict(N=N, frac=frac, n_a=n_a, remainder=remainder, keypair_frac=kp, tight_mac_frac=tm, models={})
    for run in E2E_RUNS:
        share = ps[run]["per_n"][str(N)]["share"]
        out["models"][run] = dict(model=ps[run]["model"], attention_mac_share=share,
                                  saving_bound_keypair=share * (1 - kp), saving_bound_tight_mac=share * (1 - tm))
    return out


def _print_prefill_share(led):
    ps = led["prefill_share"]
    print("\n### attention share of prefill MACs (MAC share, not time share)")
    print("| model | " + " | ".join(str(n) for n in PREFILL_NS) + " |")
    print("|---|" + "---:|" * len(PREFILL_NS))
    for run in E2E_RUNS:
        print(f"| {ps[run]['model']} | " + " | ".join(f"{ps[run]['per_n'][str(n)]['share']:.4f}" for n in PREFILL_NS) + " |")
    sb = prefill_saving_bound(ps)
    print(f"\n### saving bound on the whole prefill = share x (1 - cost fraction), N={sb['N']}, "
          f"n_a={sb['n_a']}, m=N/4, {sb['remainder']} (key-pair fraction {sb['keypair_frac']:.4f}, "
          f"tight MAC fraction {sb['tight_mac_frac']:.4f})")
    for row in sb["models"].values():
        print(f"{row['model']}: share {row['attention_mac_share']:.4f}, bound {row['saving_bound_keypair']:.4f} "
              f"(key-pair account), {row['saving_bound_tight_mac']:.4f} (tight MAC ledger)")


def _print_equal_cost(led):
    ec = led["equal_cost"]
    print("\n### equal-cost drop arm m'")
    for tag in ("m=N/4", "m=N/8", "m=N/128"):
        kp, tm = ec["key_pair"][tag], ec["tight_mac"][tag]
        print(f"{tag}: key-pair m'/N={kp['m_prime_over_N']:.4f} ({kp['m_prime_over_N_exact']}, ~{kp['nearest_k_over_64']}, "
              f"~{kp['nearest_k_over_256']}), m'/m={kp['m_prime_over_m']:.3f} | tight MAC m'/N={tm['m_prime_over_N_asymptotic']:.4f} "
              f"(~{tm['nearest_k_over_256']}), m'/m={tm['m_prime_over_m_asymptotic']:.3f}")
    if "e2e_prefill_check" in ec:
        for run, row in ec["e2e_prefill_check"].items():
            print(f"  {run} ({row['n_units']} inputs): " + "; ".join(
                f"{k} kp {v['mean_keypair_cost_frac']:.4f} / MAC {v['mean_tight_mac_ratio']:.4f}"
                for k, v in row.items() if isinstance(v, dict)))


def _print_fixed_m(led):
    fm = led["fixed_m_share"]
    print("\n### fixed-m share of the N-dependent terms: " +
          ", ".join(f"{k} {v['numerator']}/{v['denominator']} = {v['value']:.4f}" for k, v in fm.items() if k.startswith("n_a")))
    print("| n_a, m | " + " | ".join(str(n) for n in PREFILL_NS) + " |")
    print("|---|" + "---:|" * len(PREFILL_NS))
    for key, row in fm["whole_prefill_mac_ratio"].items():
        print(f"| {key} | " + " | ".join(f"{row[str(n)]:.4f}" for n in PREFILL_NS) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO, help="repository root (default: this file's ../..)")
    ap.add_argument("--out", help="write the ledger JSON here (e.g. results/cost/cost_ledger.json)")
    ap.add_argument("--units-csv", help="write the per-unit e2e comparison (2000 rows) as CSV here")
    ap.add_argument("--no-e2e", action="store_true", help="skip reading results/e2e_r2 (e2e_fixed_arms, e2e_prefill_check)")
    ap.add_argument("--latex", action="store_true", help="print the tab:app_cost LaTeX rows (default when no other print flag)")
    ap.add_argument("--operator-rows", action="store_true", help="print the tab:operator resource rows")
    ap.add_argument("--prefill-share", action="store_true", help="print the attention share of prefill MACs per model")
    ap.add_argument("--equal-cost", action="store_true", help="print the equal-cost m' of the drop arm")
    ap.add_argument("--fixed-m", action="store_true", help="print the fixed-m share and whole-prefill MAC ratios")
    a = ap.parse_args(argv)
    units = [] if a.units_csv else None
    led = build(a.repo, not a.no_e2e, units)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(led, f, indent=1)
            f.write("\n")
    if a.units_csv and units is not None:
        with open(a.units_csv, "w") as f:
            f.write("run,seq_id,arm,N,cost_frac_unit_json,cost_frac_closed_form,abs_diff,cost_pairs_bit_exact\n")
            for r in units:
                f.write(",".join(str(x) for x in r) + "\n")
    any_print = a.operator_rows or a.prefill_share or a.equal_cost or a.fixed_m
    if a.latex or not any_print:
        print("\n".join(led["tab_app_cost"]["latex_rows"]))
    if a.operator_rows:
        _print_operator_rows(led)
    if a.fixed_m:
        _print_fixed_m(led)
    if a.prefill_share:
        _print_prefill_share(led)
    if a.equal_cost:
        _print_equal_cost(led)
    return 0


if __name__ == "__main__":
    sys.exit(main())
