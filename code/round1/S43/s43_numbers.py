#!/usr/bin/env python3
"""S43 (round-1 plan): numbers, generated LaTeX and manuscript checks for

  * Sec. 6 (tex/gated.tex): tab:operator with the symmetric per-query row (S20), the k-bar_O row (S24)
    and the resource columns (code/tools/cost_ledger.py), the per-query / centering / resource
    paragraphs and the first reading of fig:gating(a) with the equal-cost comparison (S24 (2));
  * tex/setup.tex: the statistics sentence that points to the item-sensitivity subsection;
  * tex/appendix.tex: the last sentence of the 'Centering the remainder' paragraph after prop:bounded,
    the App. E subsection with tab:app_centering, tab:app_metrics and tab:app_equal_cost, and the
    App. H subsection 'Sensitivity to the 20 test items' (tab:app_item_sensitivity, fig:app_item_dots).

Every generated block sits between '% S43:BEGIN <name>' and '% S43:END <name>' lines in the tex file.
  default        write results/round1/S43/{s43_numbers.json, item_dots.json, tex/<name>.tex}
  --apply-tex    also replace the text between the markers by the generated blocks
  --check-tex    per marked block in tex/: identical -> PASS; reworded by a later step but every number in it is
                 one the generator produces -> WARN; any other number -> FAIL (markers removed -> WARN). Also
                 the holdout #7 check (S43 spec (g)) and the retired sentences of gated.tex (FAIL if present).

Inputs (read only): results/b4_test/aggregate.json, results/round1/S20/sym_aggregate.json,
results/round1/S24/b6_center/aggregate.json, results/round1/S03/s03_numbers.json,
results/round1/S14/cluster_sensitivity.json, results/round1/S20/cluster_sensitivity_sym.json,
results/round1/S43/cluster_sensitivity_{b6,b6_metrics,sec45}.json (code/anchor/b4_cluster_sensitivity.py with
code/round1/S43/pairs_*.json), code/tools/cost_ledger.py (tab_operator_rows).
Run from anywhere:  python3 code/round1/S43/s43_numbers.py [--out DIR] [--apply-tex | --check-tex]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import cost_ledger as cl  # noqa: E402

MODELS = ("llama", "qwen")
FR = {"128": "0.007812", "64": "0.015625", "32": "0.031250", "16": "0.062500", "8": "0.125000", "4": "0.250000"}
BUDGETS = ["128", "64", "32", "16", "8", "4"]
N_OP = 16352  # longest operator-level history (tab:operator resources)


def J(rel):
    with open(os.path.join(REPO, rel)) as f:
        return json.load(f)


# ---------------------------------------------------------------- formatting
def f4(x):
    """unsigned 4-decimal value without the leading zero: .0272"""
    s = f"{abs(x):.4f}"
    return s[1:] if s.startswith("0") else s


def s4(x):
    """signed 4-decimal value: +.0115 / -.0011 (math mode)"""
    return ("-" if x < 0 else "+") + f4(x)


def ci4(ci):
    return f"[{s4(ci[0])},{s4(ci[1])}]"


def f3(x):
    """unsigned 3-decimal value, leading zero dropped below 1: .233 / 9.982"""
    s = f"{abs(x):.3f}"
    return s[1:] if s.startswith("0") else s


def s3(x):
    return ("-" if x < 0 else "+") + f3(x)


def num(n):
    """integer with LaTeX thousands separator"""
    return f"{n:,}".replace(",", "{,}")


def ratio(x):
    return f"{x:.2f}" if x >= 1 else f"{x:.3f}"[1:]


def pflip(p):
    if abs(p - 2.0 ** -19) < 1e-12:
        return "$2^{-19}$"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times 10^{{{int(e)}}}$"
    return f"{p:.3f}"[1:] if p < 1 else "1"


def pct(x):
    return f"{round(100 * x)}"


# ---------------------------------------------------------------- inputs
class Src:
    def __init__(self):
        self.b4 = J("results/b4_test/aggregate.json")
        self.b4lev = {(m, k): float(v) for m, k, v, _ci, _le in self.b4["levels"]}
        self.s20 = J("results/round1/S20/sym_aggregate.json")
        s24 = J("results/round1/S24/b6_center/aggregate.json")
        self.s24 = s24["splits"]["test"]
        self.s24_cost_states = s24["cost_states"]
        self.s03 = J("results/round1/S03/s03_numbers.json")
        self.sens = {}
        for tag, rel in (("s14", "results/round1/S14/cluster_sensitivity.json"),
                         ("s20", "results/round1/S20/cluster_sensitivity_sym.json"),
                         ("b6", "results/round1/S43/cluster_sensitivity_b6.json"),
                         ("b6m", "results/round1/S43/cluster_sensitivity_b6_metrics.json"),
                         ("sec45", "results/round1/S43/cluster_sensitivity_sec45.json")):
            rep = J(rel)
            for r in rep["results"]:
                self.sens[(tag, r["model"], r["id"])] = r
        self.ops = cl.tab_operator_rows(N_OP)

    def S(self, tag, model, pid):
        return self.sens[(tag, model, pid)]

    def lev24(self, model, key):
        return self.s24["levels"][f"{model}|{key}"]["mean"]

    def lev20(self, model, key):
        return self.s20["levels"][f"{model}.{key}"]["mean"]


# ---------------------------------------------------------------- tab:operator
TAB_LEVEL_SRC = {
    "anchor_only_r0": ("b4", "anchor_only.r0"),
    "local_r8_p2": ("b4", "local.r8.p2"),
    "local_r8_exactexp": ("b4", "local.r8.exactexp"),
    "gate_1_128_drop": ("b4", "gate.anchor_mass.f0.007812.drop"),
    "gate_1_128_zero_order": ("b4", "gate.anchor_mass.f0.007812.anchor_only"),
    "gate_1_128_zero_order_kbarO": ("s24", "a1.f0.007812.kbarO"),
    "gate_1_128_local_r8_exact": ("b4", "gate.anchor_mass.f0.007812.local8_exactexp"),
    "gate_1_16_zero_order": ("b4", "gate.anchor_mass.f0.062500.anchor_only"),
    "per_query_topk_1_128_drop": ("b4", "gate.query_own_topk.f0.007812.drop"),
    "per_query_topk_1_128_zero_order": ("s20", "gate.query_own_topk.f0.007812.anchor_only"),
}
MIDRULE_AFTER = {"local_r8_exactexp", "gate_1_16_zero_order"}


def level(src, rid, model):
    kind, key = TAB_LEVEL_SRC[rid]
    if kind == "b4":
        return src.b4lev[(model, key)]
    if kind == "s24":
        return src.lev24(model, key)
    return src.lev20(model, key)


def tab_operator(src, nums):
    rows = src.ops["rows"]
    out = [r"\begin{table}[t]", r"\centering",
           r"\caption{Operator-level error (L2/Vmax) on the test split, cluster means with tasks weighted "
           r"equally, and the resources of each row for one block of 32 queries at the longest history, "
           rf"$N = {num(N_OP)}$: the numbers the block keeps besides the indices of its exact set (state), the "
           r"history keys and values evaluated exactly (exact KV; a per-query row reads its own $m$ keys for "
           r"each of the 32 queries), and the multiply-accumulates of the matrix products relative to dense "
           r"attention (MACs; \cref{app:cost_ledger}, without the top-$m$ selection and, for $P_2$, without "
           r"the $O(d^3)$ eigendecomposition). Every row also reads the whole history once per block for its "
           r"anchor row, summary or scoring. A row marked \emph{diagnostic} takes the exponential exactly on "
           r"the retained directions and reads every key: it isolates the error due to the omitted "
           r"directions, but it is neither a lower bound on the error nor a deployable operator.}",
           r"\label{tab:operator}", r"\small", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{@{}p{7.4cm}rrrrr@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{per block, $N = " + num(N_OP) + r"$} & \multicolumn{2}{c}{L2/Vmax} \\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
           r"Representation & state & exact KV & MACs & Llama & Qwen \\", r"\midrule"]
    tab = []
    for r in rows:
        lv = [level(src, r["id"], m) for m in MODELS]
        if r["kind"] == "diagnostic":
            res = r"\multicolumn{3}{c}{diagnostic, reads every key}"
            cells = dict(state=None, kv=None, macs=None)
        else:
            per_query = r["id"].startswith("per_query")
            kv = (rf"$32 \times {r['m']}$" if per_query else num(r["exact_history_kv_per_block"]))
            if per_query:
                assert r["exact_history_kv_per_block"] == 32 * r["m"]
            res = f"{num(r['state_numbers_per_block'])} & {kv} & {ratio(r['ratio_to_dense'])}"
            cells = dict(state=r["state_numbers_per_block"], kv=r["exact_history_kv_per_block"],
                         macs=r["ratio_to_dense"], m=r.get("m"))
        out.append(f"{r['label']} & {res} & {f4(lv[0])} & {f4(lv[1])} \\\\")
        if r["id"] in MIDRULE_AFTER:
            out.append(r"\midrule")
        tab.append(dict(id=r["id"], label=r["label"], kind=r["kind"], level_llama=lv[0], level_qwen=lv[1],
                        level_source=TAB_LEVEL_SRC[r["id"]], **cells))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    nums["tab_operator"] = dict(N=N_OP, rows=tab, dense_macs_per_block=src.ops["dense_macs"])
    # cross-checks: shared levels agree between the three sweeps (4 decimals)
    chk = {}
    for m in MODELS:
        chk[f"{m}.s24_kbar_eq_b4"] = f4(src.lev24(m, "a1.f0.007812.kbar")) == f4(src.b4lev[(m, "gate.anchor_mass.f0.007812.anchor_only")])
        chk[f"{m}.s24_drop_eq_b4"] = f4(src.lev24(m, "a1.f0.007812.drop")) == f4(src.b4lev[(m, "gate.anchor_mass.f0.007812.drop")])
        chk[f"{m}.s20_owndrop_eq_b4"] = f4(src.lev20(m, "gate.query_own_topk.f0.007812.drop")) == f4(src.b4lev[(m, "gate.query_own_topk.f0.007812.drop")])
        chk[f"{m}.s20_gate_eq_b4"] = f4(src.lev20(m, "gate.anchor_mass.f0.007812.anchor_only")) == f4(src.b4lev[(m, "gate.anchor_mass.f0.007812.anchor_only")])
    nums["tab_operator"]["cross_checks"] = chk
    assert all(chk.values()), chk
    return "\n".join(out)


# ---------------------------------------------------------------- Sec. 6 prose
def same_sign_all(src, tag, pid, n=20):
    return all(src.S(tag, m, pid)["n_consistent"] == n for m in MODELS)


def claim(src, tag, pid):
    return all(src.S(tag, m, pid)["may_call_difference"] for m in MODELS)


def sec6_perquery(src, nums):
    L, Q = MODELS
    own_d = [src.b4lev[(m, "gate.query_own_topk.f0.007812.drop")] for m in MODELS]
    anc_d = [src.b4lev[(m, "gate.anchor_mass.f0.007812.drop")] for m in MODELS]
    own_z = [src.lev20(m, "gate.query_own_topk.f0.007812.anchor_only") for m in MODELS]
    gate_z = [src.b4lev[(m, "gate.anchor_mass.f0.007812.anchor_only")] for m in MODELS]
    sym = [src.S("s20", m, "sym_zero_128") for m in MODELS]
    agg = {p["model"]: p for p in src.s20["paired"] if p["comparison"].startswith("1/128: anchor+zero - perquery+zero")}
    for m, s in zip(MODELS, sym):  # bootstrap interval of the S20 aggregate = the one in the sensitivity file
        assert f4(agg[m]["estimate"]) == f4(s["estimate"]) and ci4(agg[m]["ci95"]) == ci4(s["boot_ci95"])
    bm = src.s20["budget_match"]
    for m in MODELS:
        steps = {st["budget"]: st for st in bm[m]["steps"]}
        assert bm[m]["first_budget_point_estimate"] == "1/8" and bm[m]["first_budget_ci_upper_le_0"] == "1/8"
        assert steps["1/16"]["diff_vs_target"] > 0 and steps["1/8"]["diff_vs_target"] < 0
    ozd = [src.S("s20", m, "own_zero_vs_drop_128") for m in MODELS]
    m16 = [src.S("s20", m, "match_zero_16_vs_ownzero_128") for m in MODELS]
    m8 = [src.S("s20", m, "match_zero_8_vs_ownzero_128") for m in MODELS]
    assert all(r["may_call_difference"] and r["estimate"] > 0 for r in m16)
    assert all(r["may_call_difference"] and r["estimate"] < 0 for r in m8)
    mt16 = [r["n_consistent"] for r in m16]
    mt8 = [r["n_consistent"] for r in m8]
    assert same_sign_all(src, "s20", "sym_zero_128") and same_sign_all(src, "s20", "own_zero_vs_drop_128")
    assert same_sign_all(src, "s14", "anchorset_vs_ownset_drop_128")
    same_own = f4(own_z[0]) == f4(own_z[1])
    ko = [src.S("b6", m, "kbarO_vs_kbar_a1_128") for m in MODELS]
    ko4 = [src.S("b6", m, "kbarO_vs_kbar_a1_4") for m in MODELS]
    for m in MODELS:  # bootstrap intervals of the S24 aggregate = sensitivity file
        p = src.s24["paired"][f"{m}|a1.f0.007812|kbarO-kbar"]
        s = src.S("b6", m, "kbarO_vs_kbar_a1_128")
        assert f4(p["diff"]) == f4(s["estimate"]) and ci4(p["ci"]) == ci4(s["boot_ci95"])
    # every budget, single anchor and four anchors: CI < 0 and the S43 rule holds
    ids = [f"kbarO_vs_kbar_a1_{b}" for b in BUDGETS] + ["kbarO_vs_kbar_a4_16", "kbarO_vs_kbar_a4_4"]
    all_better = all(src.S("b6", m, i)["may_call_difference"] and src.S("b6", m, i)["estimate"] < 0
                     and src.S("b6", m, i)["boot_ci95"][1] < 0 for m in MODELS for i in ids)
    assert all_better
    kb4 = [src.lev24(m, "a1.f0.250000.kbar") for m in MODELS]
    kO4 = [src.lev24(m, "a1.f0.250000.kbarO") for m in MODELS]
    kb = [src.lev24(m, "a1.f0.007812.kbar") for m in MODELS]
    kO = [src.lev24(m, "a1.f0.007812.kbarO") for m in MODELS]
    n_ko = [s["n_consistent"] for s in ko]
    txt = (
        "The last two rows are the reference we care about most: selecting each query's own top-$k$ keys, "
        "which requires scoring every key against every query. With the unselected keys dropped on both "
        f"sides, per-query selection reaches ${f4(own_d[0])}$ and ${f4(own_d[1])}$ at the same exact-set size "
        f"and the anchor's set ${f4(anc_d[0])}$ and ${f4(anc_d[1])}$, so one anchor row chooses a clearly worse "
        "set than per-query scoring. With the same zero-order remainder on both sides, each query's own "
        f"top-$k$ set reaches ${f4(own_z[0])}$ on both models at $m=N/128$, below the ${f4(gate_z[0])}$ and "
        f"${f4(gate_z[1])}$ of the anchor gate (paired difference ${s4(sym[0]['estimate'])}$ "
        f"${ci4(sym[0]['boot_ci95'])}$ and ${s4(sym[1]['estimate'])}$ ${ci4(sym[1]['boot_ci95'])}$, the same "
        "sign in all 20 test items), and the anchor gate needs $m$ between $N/16$ and $N/8$ to match it (at "
        f"$m = N/16$ it is still worse in {mt16[0]} and {mt16[1]} of the 20 items, at $m = N/8$ better in "
        f"{mt8[0]} and {mt8[1]}). The "
        f"remainder lowers the error of the per-query set as well, by ${f4(ozd[0]['estimate'])}$ and "
        f"${f4(ozd[1]['estimate'])}$ at the same exact-set size, so it does not close the gap between the two "
        "selectors: one anchor row does not find the per-query set. Per-query selection scores every key "
        "against every query and needs a separate remainder sum for each query, so we report it as an "
        "accuracy reference rather than a competing operator.\n"
        "Centering the remainder at its own anchor-weighted key mean $\\bar{k}_{\\mathcal{O}}$ instead of "
        "$\\bar{k}$ (\\cref{app:bounds}) keeps the block state at $d + d_v + 1$ numbers and lowers the error at "
        f"$m=N/128$ from ${f4(kb[0])}$ to ${f4(kO[0])}$ on Llama and from ${f4(kb[1])}$ to ${f4(kO[1])}$ on Qwen "
        f"(paired ${s4(ko[0]['estimate'])}$ ${ci4(ko[0]['boot_ci95'])}$ and ${s4(ko[1]['estimate'])}$ "
        f"${ci4(ko[1]['boot_ci95'])}$, in {n_ko[0]} and {n_ko[1]} of the 20 test items), and at $m=N/4$ from "
        f"${f4(kb4[0])}$ to ${f4(kO4[0])}$ and from ${f4(kb4[1])}$ to ${f4(kO4[1])}$; it lowers the error at "
        "every budget and with four anchor rows as well (\\cref{tab:app_centering}). The rest of the paper "
        "keeps the full-history center."
    )
    assert same_own
    nums["sec6_perquery"] = dict(
        own_drop=own_d, anchor_drop=anc_d, own_zero=own_z, gate_zero=gate_z,
        sym_zero_128={m: dict(est=s["estimate"], boot=s["boot_ci95"], t=s["t_ci95"], n=s["n_consistent"]) for m, s in zip(MODELS, sym)},
        own_zero_vs_drop_128={m: dict(est=s["estimate"], n=s["n_consistent"]) for m, s in zip(MODELS, ozd)},
        budget_match={m: bm[m] for m in MODELS},
        kbarO_1_128={m: dict(kbar=a, kbarO=b, est=s["estimate"], boot=s["boot_ci95"], n=s["n_consistent"])
                     for m, a, b, s in zip(MODELS, kb, kO, ko)},
        kbarO_1_4={m: dict(kbar=a, kbarO=b, est=s["estimate"], n=s["n_consistent"]) for m, a, b, s in zip(MODELS, kb4, kO4, ko4)},
        kbarO_every_budget_and_a4=all_better,
        sources=["results/b4_test/aggregate.json", "results/round1/S20/sym_aggregate.json",
                 "results/round1/S20/cluster_sensitivity_sym.json", "results/round1/S24/b6_center/aggregate.json",
                 "results/round1/S43/cluster_sensitivity_b6.json"])
    return txt


def sec6_resources(src, nums):
    by = {r["id"]: r for r in src.ops["rows"]}
    p2, gz, pqz, pqd = by["local_r8_p2"], by["gate_1_128_zero_order"], by["per_query_topk_1_128_zero_order"], by["per_query_topk_1_128_drop"]
    de = src.ops["dense_macs"]
    basis = p2["terms_macs"]["tilted_covariance"] / de
    scoring = pqd["terms_macs"]["full_scoring"] / de
    assert 0.95 < basis < 1.05 and 0.45 < scoring < 0.55
    assert cl.m_r(8) == 45 and gz["state_numbers_per_block"] == cl.D + cl.DV + 1 == 257 and gz["m"] == 128
    txt = (
        "The rows of \\cref{tab:operator} do not spend the same resources, so we compare them as operators and "
        "not at a common budget of stored numbers, exact keys or multiply-accumulates; the table lists what each row keeps and evaluates exactly for one block of 32 "
        "queries at the longest history. The few-direction summary at $r=8$ keeps $45$ states of $d_v + 1$ "
        f"numbers per block, ${num(p2['state_numbers_per_block'])}$ numbers with its eight directions and "
        "$\\bar{k}$, and evaluates no history key exactly; forming its local basis alone costs about as much "
        f"arithmetic as dense attention, and the whole row ${ratio(p2['ratio_to_dense'])}$ times as much "
        "(\\cref{app:cost_ledger}). The gate keeps $d + d_v + 1 = 257$ numbers per block and evaluates its $m$ "
        f"exact keys against every query of the block, ${gz['m']}$ keys and values at $m = N/128$ for the "
        f"longest histories, at ${ratio(gz['ratio_to_dense'])}$ of the arithmetic of dense attention. "
        "Per-query selection scores every key against every query, which alone costs half as much as dense "
        "attention, and each query reads its own $m$ keys; with the zero-order remainder each query also "
        f"keeps its own remainder sums, ${num(pqz['state_numbers_per_block'])}$ numbers per block."
    )
    nums["sec6_resources"] = dict(p2_state=p2["state_numbers_per_block"], p2_ratio=p2["ratio_to_dense"],
                                  p2_basis_ratio=basis, gate_state=gz["state_numbers_per_block"],
                                  gate_m=gz["m"], gate_ratio=gz["ratio_to_dense"], full_scoring_ratio=scoring,
                                  per_query_zero_state=pqz["state_numbers_per_block"],
                                  source="code/tools/cost_ledger.py tab_operator_rows(16352) (--operator-rows)")
    return txt


def eq(src, m, sel, b, acct):
    return src.S("b6", m, f"eqcost_{acct}_{sel}_{b}")


def rule_ok(r):
    return r["may_call_difference"]


def sec6_reading1(src, nums):
    zd = {b: [src.S("s14", m, f"zo_vs_drop_{b}") for m in MODELS] for b in BUDGETS}
    for b in BUDGETS:  # all six test budgets, both models, 20/20 and the S43 rule
        assert all(r["n_consistent"] == 20 and r["may_call_difference"] and r["estimate"] < 0 for r in zd[b])
        for m in MODELS:  # b6_center reproduces the S14 (b4_test) difference
            assert f4(src.S("b6", m, f"zo_vs_drop_a1_{b}")["estimate"]) == f4(src.S("s14", m, f"zo_vs_drop_{b}")["estimate"])
    # multi-metric: zero-order below drop under all four measures, every budget, a1 and a4, incl. question rows
    mt = src.s24["metrics"]
    all_metrics = all(v["paired_kbar-drop"]["ci"][1] < 0 and v["paired_kbar-drop"]["question_rows"]["ci"][1] < 0
                      for v in mt.values())
    assert all_metrics and len(mt) == 2 * 8 * 4
    mids = [f"zo_vs_drop_{meas}_{sel}_{b}" for meas in ("rel", "vrms", "abs")
            for sel, bs in (("a1", BUDGETS), ("a4", ["16", "4"])) for b in bs]
    all_metrics_items = all(src.S("b6m", m, i)["n_consistent"] == 20 and src.S("b6m", m, i)["may_call_difference"]
                            and src.S("b6m", m, i)["estimate"] < 0 for m in MODELS for i in mids)
    assert all_metrics_items
    # equal cost at N/128
    lev = {(m, a): src.lev24(m, f"a1.f0.007812.{a}") for m in MODELS for a in ("kbar", "drop_kp", "drop_mac")}
    kp = [eq(src, m, "a1", "128", "kp") for m in MODELS]
    mac = [eq(src, m, "a1", "128", "mac") for m in MODELS]
    for m, r1, r2 in zip(MODELS, kp, mac):  # = S24 aggregate equal_cost (4 decimals)
        p = src.s24["equal_cost"]["pairs"][f"{m}|a1.f0.007812"]
        assert f4(p["kbar-drop_kp"]["diff"]) == f4(r1["estimate"]) and ci4(p["kbar-drop_kp"]["ci"]) == ci4(r1["boot_ci95"])
        assert f4(p["kbar-drop_mac"]["diff"]) == f4(r2["estimate"]) and ci4(p["kbar-drop_mac"]["ci"]) == ci4(r2["boot_ci95"])
    ratios = src.s24["equal_cost"]["pairs"]["llama|a1.f0.007812"]
    assert round(ratios["m_kp_over_m"]) == 3 and round(ratios["m_mac_over_m"]) == 5
    passed = [(m, a) for m, r in zip(MODELS, kp) for a in ["kp"] if rule_ok(r)] + \
             [(m, a) for m, r in zip(MODELS, mac) for a in ["mac"] if rule_ok(r)]
    assert passed == [("llama", "kp"), ("qwen", "mac")], passed
    assert kp[0]["n_consistent"] == 14 and mac[1]["n_consistent"] == 16

    def wins(m, acct, sel="a1", bs=BUDGETS):
        return [b for b in bs if rule_ok(eq(src, m, sel, b, acct)) and eq(src, m, sel, b, acct)["estimate"] < 0]

    def loses(m, acct, sel="a1", bs=BUDGETS):
        return [b for b in bs if rule_ok(eq(src, m, sel, b, acct)) and eq(src, m, sel, b, acct)["estimate"] > 0]

    w = {(m, a): wins(m, a) for m in MODELS for a in ("kp", "mac")}
    lo = {(m, a): loses(m, a) for m in MODELS for a in ("kp", "mac")}
    assert w[("llama", "kp")] == BUDGETS
    assert w[("qwen", "kp")] == ["32", "16", "8", "4"] and eq(src, "qwen", "a1", "32", "kp")["n_consistent"] == 11
    assert w[("llama", "mac")] == ["16", "8", "4"] and lo[("llama", "mac")] == []
    assert w[("qwen", "mac")] == [] and lo[("qwen", "mac")] == ["128", "64"]
    a4 = {(m, a, b): eq(src, m, "a4", b, a) for m in MODELS for a in ("kp", "mac") for b in ("16", "4")}
    a4_ok = [k for k, r in a4.items() if rule_ok(r) and r["estimate"] < 0 and r["n_consistent"] == 20]
    assert sorted(set(a4) - set(a4_ok)) == [("qwen", "mac", "16")] and not rule_ok(a4[("qwen", "mac", "16")])
    # FWE carries much of the equal-cost advantage: leaving FWE out moves every a1/a4 equal-cost estimate
    # toward dropping
    cells = [(m, sel, b, a) for m in MODELS for a in ("kp", "mac") for sel, bs in (("a1", BUDGETS), ("a4", ["16", "4"])) for b in bs]
    fwe_shift = {f"{m}|{sel}|{b}|{a}": (eq(src, m, sel, b, a)["estimate"], eq(src, m, sel, b, a)["loto"]["fwe"]) for m, sel, b, a in cells}
    assert all(v[1] > v[0] for v in fwe_shift.values())
    flips = sorted(k for k, v in fwe_shift.items() if v[0] < 0 <= v[1])
    txt = (
        "First, at the same exact-set size $m$, the zero-order remainder beats discarding the unselected keys at "
        "every budget we measured, six on each split, and on the test split in all 20 items on both models; "
        f"the paired difference is ${s4(zd['128'][0]['estimate'])}$ ${ci4(zd['128'][0]['boot_ci95'])}$ and "
        f"${s4(zd['128'][1]['estimate'])}$ ${ci4(zd['128'][1]['boot_ci95'])}$ at $m=N/128$, "
        f"${s4(zd['16'][0]['estimate'])}$ and ${s4(zd['16'][1]['estimate'])}$ at $m=N/16$, and "
        f"${s4(zd['4'][0]['estimate'])}$ and ${s4(zd['4'][1]['estimate'])}$ at $m=N/4$. The advantage holds under "
        "three other error measures as well, the relative L2 error, the error in units of the root-mean-square "
        "value norm and the absolute error, and on the question rows (\\cref{tab:app_metrics}). The mass outside "
        "\\Hset{} is not negligible, and one state that carries its tilted mass and mean recovers part of what "
        "dropping it loses; what remains is the gap between that state and each query's own remainder mass and "
        "mean (\\cref{prop:decomp}). These comparisons hold $m$ fixed, and the remainder is not free: in the "
        "key-pair account its construction costs as much as about $0.016N$ more exact keys per block, twice the "
        "exact set at $m=N/128$, so a drop arm of equal cost could keep about three times as many exact keys "
        "there (about five times under the tighter count of \\cref{app:cost_ledger}, which also charges the "
        "computation of $\\bar{k}$). At equal cost the comparison at $m = N/128$ is mixed and on balance does not "
        "favor the remainder. "
        "Spending its cost on about three times as many exact keys and dropping the rest gives "
        f"${f4(lev[('llama', 'drop_kp')])}$ and ${f4(lev[('qwen', 'drop_kp')])}$, against "
        f"${f4(lev[('llama', 'kbar')])}$ and ${f4(lev[('qwen', 'kbar')])}$ with the remainder; five times as many "
        f"exact keys, the tighter count, give ${f4(lev[('llama', 'drop_mac')])}$ and "
        f"${f4(lev[('qwen', 'drop_mac')])}$. Only two of these four paired differences (remainder minus drop) "
        f"meet the criterion of \\cref{{sec:setup}}: ${s4(kp[0]['estimate'])}$ ${ci4(kp[0]['boot_ci95'])}$ on "
        f"Llama in the key-pair account, in {kp[0]['n_consistent']} of the 20 test items, and "
        f"${s4(mac[1]['estimate'])}$ ${ci4(mac[1]['boot_ci95'])}$ on Qwen under the tighter count, in "
        f"{mac[1]['n_consistent']} of the 20. Over all budgets, the remainder is the better use of the same work "
        "in the key-pair account at every budget on Llama and from $m = N/32$ upward on Qwen (at $N/32$ in "
        f"{eq(src, 'qwen', 'a1', '32', 'kp')['n_consistent']} of the 20 items), and under the tighter count from "
        "$m = N/16$ upward on Llama; on Qwen under the tighter count dropping is also better at $m = N/64$, and "
        "neither is better from $m = N/32$ to $N/4$. With four anchor rows at $m = N/16$ and $N/4$ the remainder is "
        "better under both counts on both models, in all 20 items, except on Qwen at $m = N/16$ under the "
        "tighter count, where neither is better. FWE items carry much of the equal-cost advantage of the "
        "remainder (\\cref{tab:app_equal_cost}). The remainder therefore lowers the error at a fixed exact-set "
        "size at every budget we measured, but with a single anchor row at small budgets it is not the cheaper "
        "way to lower it."
    )
    nums["sec6_reading1"] = dict(
        zo_vs_drop={b: {m: dict(est=r["estimate"], boot=r["boot_ci95"], n=r["n_consistent"]) for m, r in zip(MODELS, zd[b])} for b in BUDGETS},
        all_metrics_zero_order_below_drop=all_metrics, all_metrics_all_20_items_and_rule=all_metrics_items,
        equal_cost_1_128=dict(levels={f"{m}|{a}": v for (m, a), v in lev.items()},
                              kp={m: dict(est=r["estimate"], boot=r["boot_ci95"], t=r["t_ci95"], n=r["n_consistent"],
                                          flip_p=r["signflip_p"], rule=r["may_call_difference"]) for m, r in zip(MODELS, kp)},
                              mac={m: dict(est=r["estimate"], boot=r["boot_ci95"], t=r["t_ci95"], n=r["n_consistent"],
                                           flip_p=r["signflip_p"], rule=r["may_call_difference"]) for m, r in zip(MODELS, mac)},
                              m_kp_over_m=ratios["m_kp_over_m"], m_mac_over_m=ratios["m_mac_over_m"]),
        equal_cost_rule_wins={f"{m}|{a}": v for (m, a), v in w.items()},
        equal_cost_rule_losses={f"{m}|{a}": v for (m, a), v in lo.items()},
        equal_cost_a4_all20_rule=[list(k) for k in sorted(a4_ok)],
        equal_cost_estimate_and_without_fwe=fwe_shift, equal_cost_sign_flips_without_fwe=flips,
        rule="S43: a difference only if the task-stratified t interval excludes 0 and the sign-flip p < .05",
        sources=["results/round1/S14/cluster_sensitivity.json", "results/round1/S24/b6_center/aggregate.json",
                 "results/round1/S43/cluster_sensitivity_b6.json"])
    return txt


def setup_stats(src, nums):
    return ("With four items per task the within-task bootstrap uses the plug-in variance, which is $3/4$ of "
            "the unbiased one, so for every paired comparison of \\cref{sec:gated} we also give a task-stratified "
            "$t$ interval, an exact sign-flip test over the 20 items and the number of items on the side of the "
            "estimate, and we call a paired difference a difference only when the $t$ interval excludes zero and "
            "the sign-flip test gives $p < .05$ (\\cref{app:item_sensitivity}).")


def centering_last(src, nums):
    return ("All results in this paper use the full-history center $\\bar{k}$ except the recentered rows of "
            "\\cref{tab:operator,tab:app_centering}, where centering at $\\bar{k}_{\\mathcal{O}}$ lowers the "
            "test error at every exact-set size $m$, for both models and both selectors.")


# ---------------------------------------------------------------- App. E tables
def app_e_ablations(src, nums):
    L = []
    diag = src.s24["diagnostics"]
    rho = [diag[f"{m}|a1.f0.007812"]["rho"]["mean"] for m in MODELS]
    xbar = [diag[f"{m}|a1.f0.007812"]["xbar"]["mean"] for m in MODELS]
    cs = {r["variant"]: r for r in src.s24_cost_states["rows"]}
    m1_ratio = cs["(4) + first-order KV moment M1 (d x d_v)"]["ratio_to_dense"]
    sig_ratio = cs["(5) + Gaussian mass factor Sigma_O (d(d+1)/2)"]["ratio_to_dense"]
    c8 = cs["(6) compact: M1_8 (8 x d_v) + Sigma_8 (36), 8 whitened directions"]
    assert round(m1_ratio) == 2 and round(sig_ratio) == 1 and abs(c8["ratio_to_dense"] - 0.25) < 0.01
    ko = {(m, b): src.S("b6", m, f"kbarO_vs_kbar_a1_{b}") for m in MODELS for b in BUDGETS}
    L.append("\\subsection{Remainder ablations on the test split}\\label{app:remainder_ablations}")
    L.append(
        "\\Cref{tab:app_centering,tab:app_metrics,tab:app_equal_cost} evaluate the zero-order remainder of "
        "\\cref{sec:gated} on all 5120 test windows, with the same selector and exact set as \\cref{tab:operator} "
        "and the statistics of \\cref{sec:setup}; the column $n$ gives the number of the 20 test items whose "
        "difference has the sign of the estimate (\\cref{app:item_sensitivity}). \\Cref{tab:app_centering} "
        "replaces the full-history center $\\bar{k}$ of the per-query factor by the remainder mean "
        "$\\bar{k}_{\\mathcal{O}}$ of \\cref{app:bounds}, which keeps the state at $d + d_v + 1$ numbers, and adds "
        "two diagnostics: the first-order moment $M_1 = \\sum_{j \\in \\mathcal{O}} \\hat{q}(j)(k_j - "
        "\\bar{k}_{\\mathcal{O}}) v_j^\\top$, which corrects the value term $\\mathrm{Cov}_{\\hat{q}}(v_j, w_j) u_i$ of "
        "\\cref{app:bounds} while the new center corrects the mass term, and the Gaussian mass factor of "
        "\\cref{eq:amp-gauss}. Centering at $\\bar{k}_{\\mathcal{O}}$ lowers the error at every exact-set size $m$ and with "
        "four anchor rows, on both models, in at least 19 of the 20 items. With this center the zero-order "
        "factor is a lower bound on the remainder mass by Jensen's inequality ($\\rho_i \\ge 0$); the mean "
        f"log-mass gap that remains at $m = N/128$ is ${rho[0]:.2f}$ and ${rho[1]:.2f}$ nats, against a mean "
        f"omitted interaction $\\bar{{x}}_i$ of ${xbar[0]:+.2f}$ and ${xbar[1]:+.2f}$, so most of the remaining mass "
        "error comes from the spread of the remainder logits rather than from their mean. The first-order moment "
        "and the Gaussian factor lower the error further but cost more than dense attention to build; an "
        "eight-direction compact version of the moment recovers about half of its gain at about a quarter of "
        "the dense cost.")
    assert all(ko[(m, b)]["n_consistent"] >= 19 for m in MODELS for b in BUDGETS)
    assert all(src.S("b6", m, f"kbarO_vs_kbar_a4_{b}")["n_consistent"] >= 19 for m in MODELS for b in ("16", "4"))
    # compact M1_8 recovers about half of the M1 gain at 1/128
    frac_c8 = [(src.lev24(m, "a1.f0.007812.kbarO") - src.lev24(m, "a1.f0.007812.c8r_m1"))
               / (src.lev24(m, "a1.f0.007812.kbarO") - src.lev24(m, "a1.f0.007812.kbarO_m1")) for m in MODELS]
    assert all(0.4 < x < 0.65 for x in frac_c8), frac_c8
    # ---- tab:app_centering
    T = [r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Centering the remainder (test split).} Mean L2/Vmax error of the zero-order remainder "
         r"centered at the full-history mean $\bar{k}$ and at the remainder mean $\bar{k}_{\mathcal{O}}$, the paired "
         r"difference with its 95\% cluster-bootstrap interval and the number $n$ of the 20 items on its side, and "
         r"three diagnostics on top of $\bar{k}_{\mathcal{O}}$: the first-order moment $M_1$ ($d \times d_v$ numbers "
         rf"per block, about {m1_ratio:.0f} times the arithmetic of dense attention to build), its projection on the "
         rf"eight restricted directions of \cref{{sec:mechanism}} ({num(c8['extra_states'])} numbers, about a quarter "
         r"of dense), and $M_1$ with the Gaussian mass factor (another $d(d+1)/2$ numbers, about the dense cost). "
         r"Four anchors: the selector of \cref{sec:e2e}. Only the two centers are operators of the size of "
         r"\cref{tab:operator}.}",
         r"\label{tab:app_centering}", r"\small", r"\resizebox{\linewidth}{!}{%",
         r"\begin{tabular}{llrrlrrlrr}", r"\toprule",
         r"Model & $m/N$ & $\bar{k}$ & $\bar{k}_{\mathcal{O}}$ & $\bar{k}_{\mathcal{O}} - \bar{k}$ [95\% CI] & $n$ & "
         r"$+M_1$ & $M_1$ effect [95\% CI] & compact $M_1$ & $M_1$ + Gauss. \\", r"\midrule"]
    rows_c = []
    for mi, m in enumerate(MODELS):
        name = "Llama-3.2-3B" if m == "llama" else "Qwen3-8B-Base"
        for sel, bs in (("a1", BUDGETS), ("a4", ["16", "4"])):
            for b in bs:
                k = f"{sel}.f{FR[b]}"
                s = src.S("b6", m, f"kbarO_vs_kbar_{sel}_{b}")
                s1 = src.S("b6", m, f"m1_vs_kbarO_{sel}_{b}")
                p = src.s24["paired"][f"{m}|{sel}.f{FR[b]}|kbarO-kbar"]
                assert f4(p["diff"]) == f4(s["estimate"]) and ci4(p["ci"]) == ci4(s["boot_ci95"])
                lab = f"1/{b}" + (" (4 anchors)" if sel == "a4" else "")
                c8v = f4(src.lev24(m, f"{k}.c8r_m1")) if sel == "a1" else "--"
                g2v = f4(src.lev24(m, f"{k}.kbarO_m1_g2")) if sel == "a1" else "--"
                first = name if (sel == "a1" and b == "128") else ""
                T.append(f"{first} & {lab} & {f4(src.lev24(m, k + '.kbar'))} & {f4(src.lev24(m, k + '.kbarO'))} & "
                         f"${s4(s['estimate'])}$ ${ci4(s['boot_ci95'])}$ & {s['n_consistent']} & "
                         f"{f4(src.lev24(m, k + '.kbarO_m1'))} & ${s4(s1['estimate'])}$ ${ci4(s1['boot_ci95'])}$ & "
                         f"{c8v} & {g2v} \\\\")
                rows_c.append(dict(model=m, sel=sel, budget=b, kbar=src.lev24(m, k + ".kbar"), kbarO=src.lev24(m, k + ".kbarO"),
                                   diff=s["estimate"], ci=s["boot_ci95"], n=s["n_consistent"]))
        if mi == 0:
            T.append(r"\midrule")
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    # ---- tab:app_metrics (m = N/128, single anchor)
    mt = src.s24["metrics"]
    names = [("l2vmax", "L2/Vmax"), ("rel", "relative L2"), ("vrms", "value-RMS"), ("abs", "absolute")]
    M = [r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{The remainder against dropping under four error measures} (test split, $m = N/128$, "
         r"same exact set). L2/Vmax is the measure of the paper; relative L2 divides by $\lVert o_i \rVert_2$, "
         r"value-RMS by the root-mean-square value norm on the prefix, absolute is $\lVert \hat{o}_i - o_i \rVert_2$. "
         r"Means are cluster means; the column $\bar{k}_{\mathcal{O}}$ is the recentered remainder of "
         r"\cref{tab:app_centering}, lower than the zero-order remainder under every measure; q90 and q99 are row "
         r"quantiles (drop / zero-order); the last column restricts "
         r"the paired difference to the question rows of the late windows of the synthetic tasks (12 items). The "
         r"relative error is large on rows with a small $\lVert o_i \rVert_2$; $n$ is the number of the 20 items on the "
         r"side of the estimate. At every budget from $N/128$ to $N/4$ and with four anchor rows the zero-order "
         r"remainder is below dropping under all four measures, in all 20 items, and also on the question rows. Only the drop and zero-order rows (and the $\bar{k}_{\mathcal{O}}$ row) of "
         r"\cref{tab:operator} were recomputed under these measures (the equal-cost drop arms of \cref{tab:app_equal_cost} "
         r"were recorded per window but are not aggregated here); the other rows were stored in L2/Vmax only, so "
         r"the orderings of the gate against $P_2$ and against per-query selection are checked in L2/Vmax only.}",
         r"\label{tab:app_metrics}", r"\small", r"\resizebox{\linewidth}{!}{%",
         r"\begin{tabular}{llrrlrrlll}", r"\toprule",
         r"Model & Measure & drop & zero-order & difference [95\% CI] & $n$ & $\bar{k}_{\mathcal{O}}$ & q90 & q99 & question rows [95\% CI] \\", r"\midrule"]
    rows_m = []
    assert all(mt[f"{m}|{sel}.f{FR[b]}|{k}"]["paired_kbarO-kbar"]["ci"][1] < 0 for m in MODELS for k, _ in names
               for sel, bs in (("a1", BUDGETS), ("a4", ["16", "4"])) for b in bs)
    for mi, m in enumerate(MODELS):
        name = "Llama-3.2-3B" if m == "llama" else "Qwen3-8B-Base"
        for ni, (key, lab) in enumerate(names):
            v = mt[f"{m}|a1.f0.007812|{key}"]
            fmt = f3 if key == "abs" else f4
            sfmt = s3 if key == "abs" else s4
            cfmt = (lambda c: f"[{s3(c[0])},{s3(c[1])}]") if key == "abs" else ci4
            pr = v["paired_kbar-drop"]
            q90 = f"{fmt(v['drop']['row_quantiles']['q90']['est'])} / {fmt(v['kbar']['row_quantiles']['q90']['est'])}"
            q99 = f"{fmt(v['drop']['row_quantiles']['q99']['est'])} / {fmt(v['kbar']['row_quantiles']['q99']['est'])}"
            nn = (src.S("s14", m, "zo_vs_drop_128") if key == "l2vmax" else src.S("b6m", m, f"zo_vs_drop_{key}_a1_128"))
            assert f4(nn["estimate"]) == f4(pr["diff"]) if key != "abs" else f3(nn["estimate"]) == f3(pr["diff"])
            M.append(f"{name if ni == 0 else ''} & {lab} & {fmt(v['drop']['cluster_mean'])} & {fmt(v['kbar']['cluster_mean'])} & "
                     f"${sfmt(pr['diff'])}$ ${cfmt(pr['ci'])}$ & {nn['n_consistent']} & {fmt(v['kbarO']['cluster_mean'])} & {q90} & {q99} & "
                     f"${sfmt(pr['question_rows']['diff'])}$ ${cfmt(pr['question_rows']['ci'])}$ \\\\")
            rows_m.append(dict(model=m, measure=key, drop=v["drop"]["cluster_mean"], zero_order=v["kbar"]["cluster_mean"],
                               diff=pr["diff"], ci=pr["ci"], q_rows=pr["question_rows"]))
        if mi == 0:
            M.append(r"\midrule")
    M += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    # ---- tab:app_equal_cost (one row per selector, budget and account)
    E = [r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{The remainder against dropping at equal cost} (test split). Each cell is the paired "
         r"difference, zero-order remainder at $m$ minus drop at $m'$, with its 95\% cluster-bootstrap interval "
         r"and the number $n$ of the 20 items on its side; $m'$ spends the construction cost of the remainder on "
         r"more exact keys, in the key-pair account of \cref{sec:setup} (kp) or in the MAC count of "
         r"\cref{eq:app_cost_ours} (MAC), and $m'/m$ is its mean over the Llama windows (within .01 on Qwen). The drop arm uses the same "
         r"selection scores. $^\dagger$: fails the criterion of \cref{sec:setup} ($t$ interval excludes zero and "
         r"sign-flip $p < .05$). Last two columns: the estimate with FWE left out.}",
         r"\label{tab:app_equal_cost}", r"\small", r"\resizebox{\linewidth}{!}{%",
         r"\begin{tabular}{lllrlrlrrr}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{Llama} & \multicolumn{2}{c}{Qwen} & \multicolumn{2}{c}{without FWE} \\",
         r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"Selector & $m/N$ & count & $m'/m$ & difference [95\% CI] & $n$ & difference [95\% CI] & $n$ & Llama & Qwen \\",
         r"\midrule"]
    rows_e = []
    for sel, bs in (("a1", BUDGETS), ("a4", ["16", "4"])):
        for bi, b in enumerate(bs):
            pr = src.s24["equal_cost"]["pairs"][f"llama|{sel}.f{FR[b]}"]
            for ai, (acct, key, alab) in enumerate((("kp", "m_kp_over_m", "kp"), ("mac", "m_mac_over_m", "MAC"))):
                cells = [f"{pr[key]:.2f}"]
                nofwe = []
                for m in MODELS:
                    r = eq(src, m, sel, b, acct)
                    p = src.s24["equal_cost"]["pairs"][f"{m}|{sel}.f{FR[b]}"][f"kbar-drop_{acct}"]
                    assert f4(p["diff"]) == f4(r["estimate"]) and ci4(p["ci"]) == ci4(r["boot_ci95"])
                    dag = "" if rule_ok(r) else r"$^\dagger$"
                    cells.append(f"${s4(r['estimate'])}$ ${ci4(r['boot_ci95'])}$")
                    cells.append(f"{r['n_consistent']}{dag}")
                    nofwe.append(f"${s4(r['loto']['fwe'])}$")
                    rows_e.append(dict(model=m, sel=sel, budget=b, acct=acct, diff=r["estimate"], ci=r["boot_ci95"],
                                       n=r["n_consistent"], rule=rule_ok(r), without_fwe=r["loto"]["fwe"]))
                first = ("1 anchor" if sel == "a1" else "4 anchors") if (bi == 0 and ai == 0) else ""
                blab = f"1/{b}" if ai == 0 else ""
                E.append(f"{first} & {blab} & {alab} & " + " & ".join(cells + nofwe) + " \\\\")
        if sel == "a1":
            E.append(r"\midrule")
    E += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    assert all(r["without_fwe"] > r["diff"] for r in rows_e)
    assert all(r["without_fwe"] > 0 for r in rows_e if r["model"] == "qwen" and r["acct"] == "mac" and r["sel"] == "a1")
    L.append("")
    L.append(
        "\\Cref{tab:app_metrics} repeats the comparison of the zero-order remainder with dropping under three "
        "further error measures and on the question rows; the ordering does not change under any of them, and "
        "under each measure it holds in all 20 items at every exact-set size $m$ and with four anchor rows. "
        "\\Cref{tab:app_equal_cost} gives the equal-cost comparison of \\cref{sec:gated} at every exact-set size $m$. FWE "
        "items carry a large part of the advantage of the remainder there: leaving FWE out moves every estimate "
        "toward dropping, and under the MAC count on Qwen the estimate then favors dropping at every budget of "
        "the single-anchor selector.")
    nums["app_e"] = dict(rho_1_128=rho, xbar_1_128=xbar, compact_share_of_M1_gain=frac_c8,
                         m1_ratio_dense=m1_ratio, sigma_ratio_dense=sig_ratio, compact=c8,
                         tab_app_centering=rows_c, tab_app_metrics=rows_m, tab_app_equal_cost=rows_e)
    return "\n".join(L + ["", "\n".join(T), "", "\n".join(M), "", "\n".join(E)])


# ---------------------------------------------------------------- App. H item sensitivity
ITEM_ROWS = [
    # (group, source, pair id, label)
    ("sel", "s14", "gate_vs_p2", r"gate $+$ zero-order $-$ local $r{=}8$ $P_2$"),
    ("sel", "s14", "anchorset_vs_ownset_drop_128", r"drop: anchor's set $-$ per-query set"),
    ("sel", "s20", "sym_zero_128", r"zero-order: anchor's set $-$ per-query set"),
    ("sel", "s20", "match_zero_16_vs_ownzero_128", r"zero-order: anchor's set at $N/16$ $-$ per-query set"),
    ("sel", "s20", "match_zero_8_vs_ownzero_128", r"zero-order: anchor's set at $N/8$ $-$ per-query set"),
    ("sel", "s20", "own_zero_vs_drop_128", r"per-query set: zero-order $-$ drop"),
    ("sel", "s14", "zo_vs_exactrem_128", r"gate: zero-order $-$ exact-exp.\ remainder (diagnostic)"),
    ("rem", "s14", "zo_vs_drop_128", r"gate: zero-order $-$ drop, same $m$, $N/128$"),
    ("rem", "s14", "zo_vs_drop_64", r"\quad same, $N/64$"),
    ("rem", "s14", "zo_vs_drop_32", r"\quad same, $N/32$"),
    ("rem", "s14", "zo_vs_drop_16", r"\quad same, $N/16$"),
    ("rem", "s14", "zo_vs_drop_8", r"\quad same, $N/8$"),
    ("rem", "s14", "zo_vs_drop_4", r"\quad same, $N/4$"),
    ("rem", "b6m", "zo_vs_drop_rel_a1_128", r"\quad same, $N/128$, relative L2 error"),
    ("rem", "b6m", "zo_vs_drop_vrms_a1_128", r"\quad same, $N/128$, value-RMS error"),
    ("rem", "b6m", "zo_vs_drop_abs_a1_128", r"\quad same, $N/128$, absolute error"),
    ("rem", "b6", "kbarO_vs_kbar_a1_128", r"center $\bar{k}_{\mathcal{O}}$ $-$ center $\bar{k}$, $N/128$"),
    ("rem", "b6", "kbarO_vs_kbar_a1_4", r"\quad same, $N/4$"),
    ("rem", "b6", "eqcost_kp_a1_128", r"zero-order $-$ drop, equal key-pair cost, $N/128$"),
    ("rem", "b6", "eqcost_mac_a1_128", r"zero-order $-$ drop, equal MAC count, $N/128$"),
    ("pre", "s14", "gate_vs_ownk", r"gate $+$ zero-order $-$ per-query set $+$ drop"),
]
GROUP_TITLE = {"sel": r"Selectors and summaries, $m = N/128$ unless stated",
               "rem": r"The remainder",
               "pre": r"Pre-registered, mixes two remainder treatments, not quoted in \cref{sec:gated}"}
DOT_PANELS = [
    ("s14", "gate_vs_p2", "gate + zero-order\nvs local $r{=}8$ $P_2$"),
    ("s14", "anchorset_vs_ownset_drop_128", "drop: anchor's set\nvs per-query set"),
    ("s20", "sym_zero_128", "zero-order: anchor's\nset vs per-query set"),
    ("s20", "own_zero_vs_drop_128", "per-query set:\nzero-order vs drop"),
    ("s14", "zo_vs_exactrem_128", "zero-order vs exact-exp.\nremainder (diagnostic)"),
    ("s14", "zo_vs_drop_128", "zero-order vs drop,\nsame $m$, $N/128$"),
    ("s14", "zo_vs_drop_4", "zero-order vs drop,\nsame $m$, $N/4$"),
    ("b6", "kbarO_vs_kbar_a1_128", "center $\\bar{k}_{\\mathcal{O}}$ vs $\\bar{k}$,\n$N/128$"),
    ("b6", "eqcost_kp_a1_128", "equal key-pair cost,\n$N/128$"),
    ("b6", "eqcost_mac_a1_128", "equal MAC count,\n$N/128$"),
]


def item_sensitivity(src, nums):
    rows, widths = [], []
    T = [r"\begin{table}[t]", r"\centering",
         r"\caption{\textbf{Paired comparisons of \cref{sec:gated} on the 20 test items.} Estimate (a $-$ b, "
         r"L2/Vmax, task-weighted cluster mean), 95\% cluster-bootstrap and task-stratified $t$ intervals "
         r"(15 degrees of freedom), the number of items on the side of the estimate, the exact two-sided "
         r"sign-flip $p$ over all $2^{20}$ sign patterns ($2^{-19}$ is its smallest value) and the range of the "
         r"estimate when one task is left out. The equal-cost comparisons at the other budgets and the centering "
         r"at the other budgets are in \cref{tab:app_equal_cost,tab:app_centering}.}",
         r"\label{tab:app_item_sensitivity}", r"\footnotesize", r"\resizebox{\linewidth}{!}{%",
         r"\begin{tabular}{llrllrrl}", r"\toprule",
         r"Comparison & Model & estimate & bootstrap 95\% & $t$ 95\% & items & sign-flip $p$ & leave one task out \\",
         r"\midrule"]
    group = None
    for g, tag, pid, lab in ITEM_ROWS:
        if g != group:
            if group is not None:
                T.append(r"\midrule")
            T.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{GROUP_TITLE[g]}}}}} \\")
            group = g
        for mi, m in enumerate(MODELS):
            r = src.S(tag, m, pid)
            widths.append(r["width_ratio_t_over_boot"])
            T.append(f"{lab if mi == 0 else ''} & {'Llama' if m == 'llama' else 'Qwen'} & ${s4(r['estimate'])}$ & "
                     f"${ci4(r['boot_ci95'])}$ & ${ci4(r['t_ci95'])}$ & {r['n_consistent']}/20 & {pflip(r['signflip_p'])} & "
                     f"$[{s4(r['loto_min'])},{s4(r['loto_max'])}]$ \\\\")
            rows.append(dict(group=g, source=tag, id=pid, model=m, estimate=r["estimate"], boot=r["boot_ci95"],
                             t=r["t_ci95"], n=r["n_consistent"], flip_p=r["signflip_p"], loto=[r["loto_min"], r["loto_max"]],
                             loto_same_sign=r["loto_same_sign"], rule=r["may_call_difference"]))
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    # facts used in the prose (asserted)
    quoted = [r for r in rows if r["group"] != "pre"]
    strong_ids = ["gate_vs_p2", "anchorset_vs_ownset_drop_128", "sym_zero_128", "own_zero_vs_drop_128",
                  "zo_vs_exactrem_128", "zo_vs_drop_128", "zo_vs_drop_64", "zo_vs_drop_32", "zo_vs_drop_16",
                  "zo_vs_drop_8", "zo_vs_drop_4", "kbarO_vs_kbar_a1_128", "kbarO_vs_kbar_a1_4",
                  "zo_vs_drop_rel_a1_128", "zo_vs_drop_vrms_a1_128", "zo_vs_drop_abs_a1_128"]
    strong = [r for r in quoted if r["id"] in strong_ids]
    assert all(r["n"] >= 19 and r["rule"] and r["loto_same_sign"] for r in strong)
    n19 = sorted({(r["id"], r["model"]) for r in strong if r["n"] == 19})
    assert n19 == [("kbarO_vs_kbar_a1_128", "llama")], n19
    match = [r for r in quoted if r["id"].startswith("match_")]
    assert sorted(r["n"] for r in match) == [14, 14, 18, 18] and all(r["rule"] for r in match)
    pre = [r for r in rows if r["group"] == "pre"]
    assert [r["n"] for r in pre] == [16, 17]
    loto_flip = sorted({(r["id"], r["model"]) for r in quoted if not r["loto_same_sign"]})
    assert loto_flip == [], loto_flip
    wlo, whi = min(widths), max(widths)
    sign15 = 2 * sum(math.comb(20, i) for i in range(15, 21)) / 2 ** 20
    sign14 = 2 * sum(math.comb(20, i) for i in range(14, 21)) / 2 ** 20
    assert sign15 < .05 < sign14
    txt = (
        "\\subsection{Sensitivity to the 20 test items}\\label{app:item_sensitivity}\n"
        "Every operator-level comparison averages the windows, layers and heads of an item first, so each model "
        "contributes 20 per-item differences, four per task. With so few items per task the percentile bootstrap "
        "of \\cref{sec:setup} uses the plug-in variance, which is $3/4$ of the unbiased one. "
        "\\Cref{tab:app_item_sensitivity} therefore lists, for every paired comparison of \\cref{sec:gated}, the "
        "bootstrap interval together with a task-stratified $t$ interval (15 degrees of freedom), the number of "
        "items on the side of the estimate, an exact sign-flip test of the task-weighted mean over all $2^{20}$ "
        "sign patterns and the range of the estimate when one task is left out; \\cref{fig:app_item_dots} shows "
        f"the per-item differences. The $t$ intervals are {pct(wlo - 1)} to {pct(whi - 1)}\\% wider than the "
        "bootstrap intervals, close to the factor of about $1.26$ that the plug-in variance and the $t$ quantile "
        "predict. We call a paired difference a difference only when the $t$ interval excludes zero and the "
        "sign-flip test gives $p < .05$, and we give the number of items whenever fewer than 15 of the 20 are "
        f"on the side of the estimate; 15 of 20 is the smallest count at which a two-sided sign test gives "
        f"$p < .05$ (${f3(sign15)}$).\n\n"
        "The comparisons with the few-direction summary, between the two selectors at the same budget and with the "
        "same treatment of the remainder, of the remainder against dropping at the same exact-set size at all six budgets and under all four "
        "error measures, of the two centers, and of the zero-order against the exact-exponential remainder have the sign of the estimate "
        "in all 20 items on both models, except the centering at $m = N/128$ on Llama (19 of 20), and no left-out "
        "task changes their sign. Two kinds of comparison are weaker. The anchor gate at $m = N/16$ and $N/8$ "
        "against per-query selection at $N/128$, both with the zero-order remainder, has the side of the "
        "estimate in 14 to 18 items, so the budget at which the anchor gate matches per-query selection lies "
        "between $N/16$ and $N/8$ but is not sharper than that. The equal-cost comparisons are the most fragile: "
        "at small budgets several of them fail the criterion, and FWE items carry much of the advantage of the "
        "remainder (\\cref{tab:app_equal_cost}). The pre-registered comparison of the anchor-gated representation "
        "with per-query selection that drops the rest mixes two treatments of the remainder, and "
        "\\cref{sec:gated} no longer quotes it: per-query selection with drop is better in 16 and 17 of the 20 "
        "items, and every exception is an FWE item. All these intervals and tests describe the 20 items we have; "
        "they do not cover variation across tasks, models or heads.")
    F = [r"\begin{figure*}[t]", r"\centering",
         r"\includegraphics[width=\linewidth]{figures/fig_app_item_dots.pdf}",
         r"\caption{\textbf{Per-item differences behind the paired comparisons of \cref{sec:gated}} (test split, "
         r"L2/Vmax, a $-$ b; negative favors a). Each dot is one of the 20 items, colored by task; the black bar is "
         r"the 95\% cluster-bootstrap interval around the estimate (open circle), the grey line the task-stratified "
         r"$t$ interval, and the number above each model the items on the side of the estimate. (a)--(e) selectors "
         r"and summaries at $m = N/128$; (f)--(g) the remainder against dropping at the same exact-set size; (h) "
         r"the two centers; (i)--(j) the remainder against dropping at equal cost, $m = N/128$.}",
         r"\label{fig:app_item_dots}", r"\end{figure*}"]
    nums["item_sensitivity"] = dict(rows=rows, width_ratio_range=[wlo, whi], n19=n19, loto_sign_changes=loto_flip)
    dots = []
    for tag, pid, title in DOT_PANELS:
        dots.append(dict(source=tag, id=pid, title=title, models={
            m: dict(estimate=src.S(tag, m, pid)["estimate"], boot_ci95=src.S(tag, m, pid)["boot_ci95"],
                    t_ci95=src.S(tag, m, pid)["t_ci95"], n_consistent=src.S(tag, m, pid)["n_consistent"],
                    clusters=[dict(cluster=c["cluster"], diff=c["diff"]) for c in src.S(tag, m, pid)["clusters"]])
            for m in MODELS}))
    nums["item_dots_panels"] = [d["id"] for d in dots]
    return txt + "\n\n" + "\n".join(T) + "\n\n" + "\n".join(F), dots


# ---------------------------------------------------------------- holdout #7 (spec (g)) and claims
def holdout7(src, nums):
    rows = {r[0]: r for r in src.b4["budget_predictor"] if r[1] == "all_cheap"}
    E = src.s03["E_holdout7_budget_rule"]
    want = {  # text in gated.tex -> value at 3 decimals (or as percent)
        "18\\% and 17\\% of the test windows fall back": (float(rows["llama"][10]), float(rows["qwen"][10]), 2),
        "96.0\\% and 93.1\\%": (E["llama"]["eps0.03"]["attain_nondense"], E["qwen"]["eps0.03"]["attain_nondense"], 3),
        "$.232$ and $.235$ of the history": (float(rows["llama"][9]), float(rows["qwen"][9]), 3),
        "$.097$ and $.104$ for the smallest budget": (float(rows["llama"][12]), float(rows["qwen"][12]), 3),
        "6.7\\% and 6.9\\% of the windows": (float(rows["llama"][13]), float(rows["qwen"][13]), 3),
        "53\\% and 51\\% of the windows fall back": (float(rows["llama"][5]), float(rows["qwen"][5]), 2),
    }
    res = {}
    for k, (a, b, nd) in want.items():
        vals = (a, b)
        if "\\%" in k:
            got = re.findall(r"(\d+(?:\.\d)?)\\%", k)
            ok = all(abs(float(g) / 100 - v) < 0.5 * 10 ** -nd + 1e-12 for g, v in zip(got, vals))
        else:
            got = re.findall(r"\$(\.\d+)\$", k)
            ok = all(f"{v:.3f}"[1:] == g for g, v in zip(got, vals))
        res[k] = dict(values=list(vals), ok=bool(ok))
    # oracle dense share .067/.069 also against the S03 recomputation
    res["oracle_dense_s03"] = dict(values=[E["llama"]["eps0.03"]["oracle_dense_share"], E["qwen"]["eps0.03"]["oracle_dense_share"]],
                                   ok=f"{E['llama']['eps0.03']['oracle_dense_share']:.3f}" == "0.067"
                                   and f"{E['qwen']['eps0.03']['oracle_dense_share']:.3f}" == "0.069")
    nums["holdout7"] = res
    return res


BLOCKS = [  # (file, name, generator)
    ("tex/gated.tex", "tab_operator", tab_operator),
    ("tex/gated.tex", "sec6_perquery", sec6_perquery),
    ("tex/gated.tex", "sec6_resources", sec6_resources),
    ("tex/gated.tex", "sec6_reading1", sec6_reading1),
    ("tex/setup.tex", "setup_stats", setup_stats),
    ("tex/appendix.tex", "centering_last", centering_last),
    ("tex/appendix.tex", "app_e_ablations", app_e_ablations),
    ("tex/appendix.tex", "item_sensitivity", None),
]
FORBIDDEN_IN_GATED = ["We have not run that equal-cost comparison", "on the development split, window means",
                      "$+.0033$", "$+.0084$", "six on the development\nsplit and two on the test split"]


NUM_RX = re.compile(r"(?<![A-Za-z_\\])[-+]?(?:\d+(?:\{,\}\d{3})*(?:\.\d+)?|\.\d+)")


def numbers_not_generated(tex_block, generated):
    """numbers (as written) in the tex block that the generated block does not contain (multiset)"""
    from collections import Counter
    gen = Counter(x.lstrip("+-") for x in NUM_RX.findall(generated))
    out = []
    for x in NUM_RX.findall(tex_block):
        k = x.lstrip("+-")
        if gen[k] > 0:
            gen[k] -= 1
        else:
            out.append(x)
    return out


def marker_re(name):
    return re.compile(r"(^% S43:BEGIN " + re.escape(name) + r"[^\n]*\n)(.*?)(^% S43:END " + re.escape(name) + r"\b)",
                      re.S | re.M)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S43"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply-tex", action="store_true")
    g.add_argument("--check-tex", action="store_true")
    a = ap.parse_args()
    src = Src()
    nums = dict(step="S43", generator="code/round1/S43/s43_numbers.py")
    blocks = {}
    dots = None
    for fn, name, gen in BLOCKS:
        if name == "item_sensitivity":
            blocks[(fn, name)], dots = item_sensitivity(src, nums)
        else:
            blocks[(fn, name)] = gen(src, nums)
    h7 = holdout7(src, nums)
    os.makedirs(os.path.join(a.out, "tex"), exist_ok=True)
    for (fn, name), txt in blocks.items():
        with open(os.path.join(a.out, "tex", name + ".tex"), "w") as f:
            f.write(txt + "\n")
    with open(os.path.join(a.out, "item_dots.json"), "w") as f:
        json.dump(dict(generator=nums["generator"], panels=dots), f, indent=1)
        f.write("\n")

    def rnd(o):
        if isinstance(o, float):
            return float(f"{o:.8g}") if math.isfinite(o) else None
        if isinstance(o, dict):
            return {str(k): rnd(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        return o

    with open(os.path.join(a.out, "s43_numbers.json"), "w") as f:
        json.dump(rnd(nums), f, indent=1, ensure_ascii=False)
        f.write("\n")
    rc = 0
    if not all(v["ok"] for v in h7.values()):
        print("holdout #7 numbers: FAIL", {k: v for k, v in h7.items() if not v["ok"]})
        rc = 1
    else:
        print(f"holdout #7 numbers vs b4_test/aggregate.json + S03 E: {len(h7)} checks PASS")
    if a.apply_tex or a.check_tex:
        by_file = {}
        for (fn, name), txt in blocks.items():
            by_file.setdefault(fn, []).append((name, txt))
        for fn, items in by_file.items():
            path = os.path.join(REPO, fn)
            s = open(path).read()
            for name, txt in items:
                rx = marker_re(name)
                mt = rx.search(s)
                if not mt:
                    # a later writing step may restructure the text; the S43 numbers can then not be checked here
                    print(f"{fn}: markers for {name} not found -> {'FAIL' if a.apply_tex else 'WARN'}")
                    rc |= 1 if a.apply_tex else 0
                    continue
                if a.apply_tex:
                    s = s[:mt.start(2)] + txt + "\n" + s[mt.end(2):]
                else:
                    if mt.group(2) == txt + "\n":
                        print(f"{fn}: block {name} identical -> PASS")
                        continue
                    # reworded by a later step: allowed if it introduces no number that the generator does not give
                    extra = numbers_not_generated(mt.group(2), txt)
                    if extra:
                        print(f"{fn}: block {name} has numbers not produced by s43_numbers.py: {extra[:12]} -> FAIL")
                        rc = 1
                    else:
                        print(f"{fn}: block {name} reworded, every number is a generated one -> WARN")
            if a.apply_tex:
                with open(path, "w") as f:
                    f.write(s)
                print(f"{fn}: applied {len(items)} block(s)")
        g = open(os.path.join(REPO, "tex", "gated.tex")).read()
        for bad in FORBIDDEN_IN_GATED:
            hit = bad in g
            print(f"tex/gated.tex: no '{bad[:48]}' -> {'FAIL' if hit else 'PASS'}")
            rc |= 1 if hit else 0
        if a.check_tex:
            print("S43 tex check:", "ALL PASS" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
