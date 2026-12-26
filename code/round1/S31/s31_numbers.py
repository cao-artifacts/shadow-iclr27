#!/usr/bin/env python3
"""S31: every number that the S31 edits put into the paper, with its source, plus the two App F tables.

Plan step S31 (reviews/round1_steps.md) writes the end-to-end non-inferiority and disclosure text into
tex/e2e.tex, tex/conclusion.tex, tex/gated.tex and App F of tex/appendix.tex. This script collects
every number it uses from files produced by scripts under code/:

  results/round1/S08/{pertask_stats,remainder_vs_drop,failures,qrows}.json   (code/anchor/fd_anchor_pertask.py)
  results/e2e_r2/fd_{llama3b,qwen8b}_16k/summary.json                        (code/anchor/fd_anchor_stats.py)
  results/round1/S03/s03_numbers.json  sections E (holdout #7) and G (round-1 arms)
                                                                  (code/round1/S03/s03_disclosure_numbers.py)
  results/b4_test/aggregate.json  budget_predictor rows          (code/anchor/b4_aggregate.py)
  results/e2e_r2 unit JSONs (per-input rel_question_mean; supporting pairs recomputed with
                             fd_anchor_pertask.pair, the S08 tool)

and writes
  results/round1/S31/s31_numbers.json   values, formatted strings, sources, sha256 of every input
  results/round1/S31/s31_numbers.md     the same, readable
  results/round1/S31/tab_app_e2e_breakdown.tex, tab_app_e2e_same_m.tex   the App F tables
  results/round1/S31/claims.json        (file, exact substring) pairs that must occur in the tex

Formatting rules (one rule for the whole paper): score differences are written in points
(100 x score, one decimal) in prose and in score units (three decimals) in tables, as tab:e2e already
does; scores and costs have three decimals. The one-sided lower bound that the text quotes is the
one-sided 97.5% bound, i.e. the lower end of the two-sided 95% interval (S18, decisions_round1.md 5.2
item 6: one kind of bound for the whole paper); the one-sided 95% bounds are recorded here as well.

Usage:
  python3 code/round1/S31/s31_numbers.py [--repo REPO] [--out DIR]
      [--apply-tex]   replace the block between the S31 table markers in tex/appendix.tex
      [--check-tex]   verify every claim in claims.json against the tex files (exit 1 on a miss)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DEFAULT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

MODELS = (("llama", "fd_llama3b_16k", "Llama-3.2-3B"), ("qwen", "fd_qwen8b_16k", "Qwen3-8B-Base"))
TASKS = ("niah", "fwe", "lb_hotpotqa", "lb_2wikimqa", "vt")  # column order of tab:app_e2e_breakdown
R2_ARMS = (  # (arm, label, m label) in table order
    ("exact", "Exact attention", "--"),
    ("fixed_mean_1/4", "1 anchor", "$N/4$"),
    ("fixed_mean_1/4@a4", "4 anchors", "$N/4$"),
    ("fixed_mean_1/8@a4", "4 anchors", "$N/8$"),
    ("fixed_drop_1/8@a4", "4 anchors, drop", "$N/8$"),
    ("fixed_mean_1/32@a4", "4 anchors", "$N/32$"),
    ("tail_mean_0.05@a4", "4 anchors, tail $\\tau{=}.05$", "adaptive"),
    ("tail_mean_0.1@a4", "4 anchors, tail $\\tau{=}.1$", "adaptive"),
)
DELTA_ROWS = ("fixed_mean_1/4", "fixed_mean_1/4@a4")  # arms that get per-task paired-difference rows
TABLE_BEGIN = "% S31:TABLES:BEGIN"
TABLE_END = "% S31:TABLES:END"


# ---------------------------------------------------------------- formatting
def d3(x, sign=False, lead0=False):
    """Three decimals, no leading zero unless lead0 (e2e.tex prose); sign='+' forces a plus sign."""
    s = f"{x:+.3f}" if sign else f"{x:.3f}"
    if s in ("-0.000", "+0.000"):
        s = "0.000"  # a zero difference is printed without a sign
    if not lead0:
        s = s.replace("0.", ".", 1)
    return s


def m3(x, sign=True):
    """Math-mode three decimals for tables: $-.123$ / $+.020$."""
    return f"${d3(x, sign=sign)}$"


def pts(x):
    """Points (100 x score), one decimal, with sign: '-6.2' / '+0.7'."""
    v = 100.0 * x
    s = f"{v:+.1f}"
    return "+0.0" if s == "-0.0" else s


def pts_ci(d, lo, hi):
    """'$-6.2$ [$-12.3$, $-0.5$]' (points)."""
    return f"${pts(d)}$ [${pts(lo)}$, ${pts(hi)}$]"


def dec_ci(d, lo, hi):
    """'$-.123$ [$-.180$, $-.068$]' (score units)."""
    return f"{m3(d)} [{m3(lo)}, {m3(hi)}]"


def pct0(x):
    return f"{100.0 * x:.0f}"


def pct1(x):
    return f"{100.0 * x:.1f}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- collection
class Collector:
    def __init__(self, repo):
        self.repo = repo
        self.sources = {}
        self.values = {}
        self.claims = []

    def load(self, rel):
        path = os.path.join(self.repo, rel)
        self.sources[rel] = sha256(path)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, key, value, text, source):
        if key in self.values:
            raise KeyError(key)
        self.values[key] = dict(value=value, text=text, source=source)
        return text

    def claim(self, cid, tex_file, snippet, keys):
        self.claims.append(dict(id=cid, file=tex_file, snippet=snippet, keys=list(keys)))


def collect(repo):
    sys.path.insert(0, os.path.join(repo, "code", "anchor"))
    import fd_anchor_pertask as P  # noqa: E402  (S08 tool)

    C = Collector(repo)
    pts8 = C.load("results/round1/S08/pertask_stats.json")
    rvd = C.load("results/round1/S08/remainder_vs_drop.json")
    fails = C.load("results/round1/S08/failures.json")
    qr = C.load("results/round1/S08/qrows.json")
    s03 = C.load("results/round1/S03/s03_numbers.json")
    agg = C.load("results/b4_test/aggregate.json")
    summ = {k: C.load(f"results/e2e_r2/{run}/summary.json") for k, run, _ in MODELS}

    src_pt = "results/round1/S08/pertask_stats.json"
    src_sum = "results/e2e_r2/{run}/summary.json"
    V = {}

    # ---- r2 arms: totals, per task, cost, fallback, rel_q (summary.json) and paired intervals (S08)
    for k, run, _ in MODELS:
        rows = {r["arm"]: r for r in summ[k]}
        A = pts8[run]["arms"]
        for arm, _, _ in R2_ARMS:
            r = rows[arm]
            base = f"{k}.{arm}"
            V[base + ".total"] = r["total"]
            V[base + ".cost"] = r["cost_frac"]
            V[base + ".fallback"] = r["fallback_frac"]
            V[base + ".rel_q"] = r["rel_q"]
            V[base + ".rel_all"] = r["rel_all"]
            for t in TASKS:
                V[f"{base}.task.{t}"] = r["per_task"][t]
            if arm == "exact":
                continue
            tot = A[arm]["total"]
            # S08 reproduces summary.json bitwise; assert it here as well
            assert abs(tot["diff"] - r["diff"]) < 1e-12 and abs(tot["lo"] - r["lo"]) < 1e-12 \
                and abs(tot["hi"] - r["hi"]) < 1e-12, (k, arm)
            for f in ("diff", "lo", "hi", "lb_one_sided_95", "lb_one_sided_97_5"):
                V[f"{base}.d_total.{f}"] = tot[f]
            for t in TASKS:
                pt = A[arm]["per_task"][t]
                for f in ("diff", "lo", "hi", "excludes_zero", "p_boot_holm"):
                    V[f"{base}.d_task.{t}.{f}"] = pt[f]
            fs = A[arm]["floor_sensitivity"]
            assert fs["dropped"] == ["vt"], fs["dropped"]
            for f in ("diff", "lo", "hi", "lb_one_sided_95", "lb_one_sided_97_5", "excludes_zero"):
                V[f"{base}.d_novt.{f}"] = fs[f]
            if "mcnemar" in A[arm]:
                V[f"{base}.mcnemar"] = A[arm]["mcnemar"]

    # ---- same-m remainder minus drop (S08 remainder_vs_drop.json)
    for g in rvd["groups"]:
        k = "llama" if g["run"] == "fd_llama3b_16k" else "qwen"
        key = f"rvd.{g['round']}.{g['m']}.{k}"
        V[key] = dict(diff=g["total"]["diff"], lo=g["total"]["lo"], hi=g["total"]["hi"],
                      lb95=g["total"]["lb_one_sided_95"], excludes_zero=g["total"]["excludes_zero"],
                      cost_a=g["cost_frac_a"], cost_b=g["cost_frac_b"], same=g["same_gen_text"],
                      rel_q=g["rel_q"], seed_share_excl0=g["seed_spread"]["share_excludes_zero"],
                      per_task={t: g["per_task"][t]["diff"] for t in g["per_task"]})
    V["rvd.exact_cross_round"] = rvd["exact_cross_round"]

    # ---- failures and question rows (S08)
    fq = fails["fd_qwen8b_16k"]["arms"]["fixed_mean_1/4@a4"]["niah"]
    V["fail.qwen.niah.counts"] = fq["class_counts"]["all_failures"]
    V["fail.qwen.niah.n_fail"] = fq["n_fail"]
    V["fail.qwen.niah.n_success"] = fq["n_success"]
    V["fail.qwen.niah.rel_q_fail"] = fq["rel_q"]["fail_mean"]
    V["fail.qwen.niah.rel_q_success"] = fq["rel_q"]["success_mean"]
    V["fail.qwen.niah.decoy_in_input"] = fq["decoy_in_any_failed_input"]
    for k, run, _ in MODELS:
        a = qr[run]["arms"]["fixed_mean_1/4@a4"]
        V[f"q.{k}.lh_p50"] = a["lh_mean"]["p50"]
        V[f"q.{k}.lh_p90"] = a["lh_mean"]["p90"]
        V[f"q.{k}.n_above_1"] = a["input_rel_q_max"]["n_above_1"]
        V[f"q.{k}.n_inputs"] = a["input_rel_q_max"]["n"]
        V[f"q.{k}.input_max_min"] = a["input_rel_q_max"]["min"]
        lb = a["groups"]["longbench"]
        V[f"q.{k}.lb_exact_rows_mean"] = lb["exact_rows_mean"]
        V[f"q.{k}.lb_inputs_with_exact_rows"] = lb["n_inputs_with_exact_rows"]
        V[f"q.{k}.lb_n_inputs"] = lb["n_inputs"]
        rt = qr[run]["ratio_one_vs_four_anchor_quarter"]["all"]
        V[f"q.{k}.ratio_all_rows"] = rt["rel_q_all_rows"]
        V[f"q.{k}.ratio_gated_upper"] = rt["rel_q_gated_upper"]
        V[f"q.{k}.ratio_gated_proxy"] = rt["rel_q_gated_proxy"]
        # every gated arm: does every input have a question row with relative error > 1?
        V[f"q.{k}.every_arm_every_input_above_1"] = all(
            x["input_rel_q_max"]["n_above_1"] == x["input_rel_q_max"]["n"]
            for x in qr[run]["arms"].values())

    # ---- per-input rel_q at m = N/8: remainder below drop on every input? + supporting pairs
    for k, run, _ in MODELS:
        units = P.load_units(os.path.join(repo, "results", "e2e_r2", run),
                             arms={"fixed_mean_1/8@a4", "fixed_drop_1/8@a4", "fixed_mean_1/4@a4",
                                   "tail_mean_0.05@a4"})
        a, b = units["fixed_mean_1/8@a4"], units["fixed_drop_1/8@a4"]
        ids = sorted(a)
        assert set(ids) == set(b) and len(ids) == 200
        lower = sum(1 for s in ids if a[s]["rel_q"] < b[s]["rel_q"])
        V[f"n8.{k}.relq_lower_count"] = lower
        V[f"n8.{k}.n"] = len(ids)
        for lab, (x, y) in {"n8_minus_n4": ("fixed_mean_1/8@a4", "fixed_mean_1/4@a4"),
                            "tau05_minus_n4": ("tail_mean_0.05@a4", "fixed_mean_1/4@a4")}.items():
            r = P.pair(units[x], units[y], x, y)
            V[f"pair.{k}.{lab}"] = dict(diff=r["total"]["diff"], lo=r["total"]["lo"], hi=r["total"]["hi"])
            # cross-check against S03 F (same bootstrap convention, other script)
            f3 = s03["F_supporting_pairs"][f"{k}.{x}-{y}"]
            assert abs(f3["diff"] - r["total"]["diff"]) < 1e-12, (k, lab)
            assert abs(f3["lo"] - r["total"]["lo"]) < 5e-4 and abs(f3["hi"] - r["total"]["hi"]) < 5e-4, (k, lab, f3, r["total"])
            V[f"pair.{k}.{lab}"]["s03_lo_hi"] = [f3["lo"], f3["hi"]]

    # ---- round-1 arms (S03 section G, re-derived from the archived unit JSONs)
    G = s03["G_round1_all_arms"]
    for k, _, _ in MODELS:
        rows = {r["arm"]: r for r in G[k]}
        V[f"r1.{k}.arms"] = {arm: dict(total=r["total"], diff=r["diff"], cost=r["cost_frac"],
                                        fallback=r["fallback_frac"]) for arm, r in rows.items()}

    # ---- holdout #7 (b4_test aggregate.json all_cheap rows + S03 CPU recomputation)
    E = s03["E_holdout7_budget_rule"]
    for k, _, _ in MODELS:
        row = [r for r in agg["budget_predictor"] if r[0] == k and r[1] == "all_cheap"][0]
        assert E[k]["aggregate_json_row"] == row and E[k]["matches_aggregate_json"]
        V[f"h7.{k}"] = dict(
            dense3=E[k]["eps0.03"]["dense_share"], attain_nd3=E[k]["eps0.03"]["attain_nondense"],
            frac3=E[k]["eps0.03"]["mean_frac_all"], oracle3=E[k]["eps0.03"]["oracle_mean_frac"],
            oracle_dense3=E[k]["eps0.03"]["oracle_dense_share"], dense1=E[k]["eps0.01"]["dense_share"],
            ratio3=E[k]["eps0.03"]["ratio_rule_to_oracle"], margin=E[k]["margin_q90_in_sample"],
            agg_row=row)
        # the aggregate.json strings agree with the recomputation at the printed precision
        assert f"{V[f'h7.{k}']['frac3']:.4f}" == row[9] and f"{V[f'h7.{k}']['dense3']:.3f}" == row[10]
        assert f"{V[f'h7.{k}']['oracle3']:.4f}" == row[12] and f"{V[f'h7.{k}']['oracle_dense3']:.3f}" == row[13]
        assert f"{V[f'h7.{k}']['dense1']:.3f}" == row[5]
    return C, V


# ---------------------------------------------------------------- texts and claims
def build_texts(C, V):
    L, Q = "llama", "qwen"
    a4, a1 = "fixed_mean_1/4@a4", "fixed_mean_1/4"
    n8, n8d, n32 = "fixed_mean_1/8@a4", "fixed_drop_1/8@a4", "fixed_mean_1/32@a4"
    t05, t10 = "tail_mean_0.05@a4", "tail_mean_0.1@a4"
    E2E, CON, GAT, APP = "tex/e2e.tex", "tex/conclusion.tex", "tex/gated.tex", "tex/appendix.tex"
    S = "results/round1/S08/pertask_stats.json"
    SUM = "results/e2e_r2/fd_*_16k/summary.json"
    RVD = "results/round1/S08/remainder_vs_drop.json"
    QR = "results/round1/S08/qrows.json"
    T = {}

    def put(key, text, value, source, claims=()):
        T[key] = C.put(key, value, text, source)
        for f in claims:
            C.claim(key, f, text, [key])
        return text

    def g(k, arm, f):
        return V[f"{k}.{arm}.{f}"]

    # headline gap (points) and one-sided 97.5% bounds
    put("gap.a4", f"{-100 * g(L, a4, 'd_total.diff'):.1f} points on Llama-3.2-3B and "
        f"{-100 * g(Q, a4, 'd_total.diff'):.1f} points", [g(L, a4, "d_total.diff"), g(Q, a4, "d_total.diff")], S, [E2E])
    put("gap.a1", f"{-100 * g(L, a1, 'd_total.diff'):.1f} points below the exact reference on Llama-3.2-3B and "
        f"{-100 * g(Q, a1, 'd_total.diff'):.1f} points", [g(L, a1, "d_total.diff"), g(Q, a1, "d_total.diff")], S, [E2E])
    put("lb975.a4", f"${pts(g(L, a4, 'd_total.lb_one_sided_97_5'))}$ points on Llama-3.2-3B and "
        f"${pts(g(Q, a4, 'd_total.lb_one_sided_97_5'))}$ points on Qwen3-8B-Base",
        [g(L, a4, "d_total.lb_one_sided_97_5"), g(Q, a4, "d_total.lb_one_sided_97_5")], S, [E2E])
    put("margin975.a4", f"margins above {-100 * g(L, a4, 'd_total.lb_one_sided_97_5'):.1f} and "
        f"{-100 * g(Q, a4, 'd_total.lb_one_sided_97_5'):.1f} points",
        [g(L, a4, "d_total.lb_one_sided_97_5"), g(Q, a4, "d_total.lb_one_sided_97_5")], S, [E2E, APP])
    put("margin975.a4.novt", f"{-100 * g(L, a4, 'd_novt.lb_one_sided_97_5'):.1f} and "
        f"{-100 * g(Q, a4, 'd_novt.lb_one_sided_97_5'):.1f} points without VT",
        [g(L, a4, "d_novt.lb_one_sided_97_5"), g(Q, a4, "d_novt.lb_one_sided_97_5")], S, [APP])
    # the one-sided 95% bounds (5.1 / 5.9 points) are recorded but not written: the paper uses one kind of bound
    put("lb95.a4", f"{-100 * g(L, a4, 'd_total.lb_one_sided_95'):.1f} and {-100 * g(Q, a4, 'd_total.lb_one_sided_95'):.1f} points",
        [g(L, a4, "d_total.lb_one_sided_95"), g(Q, a4, "d_total.lb_one_sided_95")], S, [])
    # per task: only Qwen NIAH excludes zero under the four-anchor arm
    excl = [(k, t) for k in (L, Q) for t in TASKS if V[f"{k}.{a4}.d_task.{t}.excludes_zero"]]
    assert excl == [(Q, "niah")], excl
    put("niah.q.a4", pts_ci(g(Q, a4, "d_task.niah.diff"), g(Q, a4, "d_task.niah.lo"), g(Q, a4, "d_task.niah.hi")) + " points",
        [g(Q, a4, "d_task.niah.diff"), g(Q, a4, "d_task.niah.lo"), g(Q, a4, "d_task.niah.hi")], S, [E2E])
    mc = V[f"{Q}.{a4}.mcnemar"]["niah"]
    assert (mc["b_ref_only"], mc["c_arm_only"]) == (6, 0)
    put("niah.q.sign_p", f"$p = {d3(mc['p_exact'])}$", mc["p_exact"], S + " (mcnemar.niah.p_exact)", [E2E, APP])
    put("niah.q.sign_p_holm3", f"${d3(mc['p_exact_holm_binary'])}$", mc["p_exact_holm_binary"],
        S + " (mcnemar.niah.p_exact_holm_binary)", [APP])
    put("niah.q.boot_p_holm5", f"${d3(g(Q, a4, 'd_task.niah.p_boot_holm'))}$", g(Q, a4, "d_task.niah.p_boot_holm"), S, [APP])
    # without VT
    for k in (L, Q):
        put(f"novt.{k}", pts_ci(g(k, a4, "d_novt.diff"), g(k, a4, "d_novt.lo"), g(k, a4, "d_novt.hi")) + " points",
            [g(k, a4, "d_novt.diff"), g(k, a4, "d_novt.lo"), g(k, a4, "d_novt.hi")], S + " (floor_sensitivity)", [E2E])
    assert not V[f"{L}.{a4}.d_novt.excludes_zero"] and V[f"{Q}.{a4}.d_novt.excludes_zero"]
    # A1 budget sentence
    put("n8.totals", f"{d3(g(L, n8, 'total'), lead0=True)} on Llama-3.2-3B and {d3(g(Q, n8, 'total'), lead0=True)} on Qwen3-8B-Base",
        [g(L, n8, "total"), g(Q, n8, "total")], SUM, [E2E])
    for k in (L, Q):
        put(f"n8.d.{k}", pts_ci(g(k, n8, "d_total.diff"), g(k, n8, "d_total.lo"), g(k, n8, "d_total.hi")),
            [g(k, n8, "d_total.diff"), g(k, n8, "d_total.lo"), g(k, n8, "d_total.hi")], S, [E2E])
    put("n8.cost", f"key-pair cost {d3(g(L, n8, 'cost'), lead0=True)} and {d3(g(Q, n8, 'cost'), lead0=True)}",
        [g(L, n8, "cost"), g(Q, n8, "cost")], SUM, [E2E])
    assert d3(g(L, n32, "cost")) == d3(g(Q, n32, "cost"))
    put("n32.totals", f"{d3(g(L, n32, 'total'), lead0=True)} and {d3(g(Q, n32, 'total'), lead0=True)} at cost {d3(g(L, n32, 'cost'), lead0=True)}",
        [g(L, n32, "total"), g(Q, n32, "total"), g(L, n32, "cost")], SUM, [E2E])
    # A2 drop sentence
    put("n8d.totals", f"{d3(g(L, n8d, 'total'), lead0=True)} and {d3(g(Q, n8d, 'total'), lead0=True)}, against "
        f"{d3(g(L, n8, 'total'), lead0=True)} and {d3(g(Q, n8, 'total'), lead0=True)}",
        [g(L, n8d, "total"), g(Q, n8d, "total")], SUM, [E2E])
    for k in (L, Q):
        r = V[f"rvd.e2e_r2.1/8@a4.{k}"]
        put(f"rvd.n8.{k}", pts_ci(r["diff"], r["lo"], r["hi"]) + " points", [r["diff"], r["lo"], r["hi"]], RVD, [E2E])
    assert d3(g(L, n8d, "cost")) == d3(g(Q, n8d, "cost"))
    put("n8d.cost", f"key-pair cost {d3(g(L, n8d, 'cost'), lead0=True)} against {d3(g(L, n8, 'cost'), lead0=True)} and "
        f"{d3(g(Q, n8, 'cost'), lead0=True)}", [g(L, n8d, "cost"), g(L, n8, "cost"), g(Q, n8, "cost")], SUM, [E2E])
    put("n8.relq", f"from {d3(g(L, n8d, 'rel_q'), lead0=True)} to {d3(g(L, n8, 'rel_q'), lead0=True)} and from "
        f"{d3(g(Q, n8d, 'rel_q'), lead0=True)} to {d3(g(Q, n8, 'rel_q'), lead0=True)}",
        [g(L, n8d, "rel_q"), g(L, n8, "rel_q"), g(Q, n8d, "rel_q"), g(Q, n8, "rel_q")], SUM, [E2E])
    assert V["n8.llama.relq_lower_count"] == V["n8.llama.n"] == 200 and V["n8.qwen.relq_lower_count"] == V["n8.qwen.n"] == 200
    put("n8.relq_every", "on every one of the 200 inputs of each model",
        [V["n8.llama.relq_lower_count"], V["n8.qwen.relq_lower_count"]], "results/e2e_r2 unit JSONs (rel_question_mean)", [E2E])
    # question rows: exact tail rows on LongBench, gated-row ratio
    put("q.exact_rows", f"{V['q.llama.lb_exact_rows_mean']:.1f} and {V['q.qwen.lb_exact_rows_mean']:.1f} of the 48",
        [V["q.llama.lb_exact_rows_mean"], V["q.qwen.lb_exact_rows_mean"]], QR, [E2E, APP])
    put("q.ratio_gated", f"{V['q.llama.ratio_gated_upper']:.2f} and {V['q.qwen.ratio_gated_upper']:.2f}",
        [V["q.llama.ratio_gated_upper"], V["q.qwen.ratio_gated_upper"]], QR, [E2E, APP])
    put("q.ratio_all", f"{V['q.llama.ratio_all_rows']:.2f} and {V['q.qwen.ratio_all_rows']:.2f}",
        [V["q.llama.ratio_all_rows"], V["q.qwen.ratio_all_rows"]], QR, [E2E, APP])
    put("q.ratio_proxy", f"{V['q.llama.ratio_gated_proxy']:.2f} and {V['q.qwen.ratio_gated_proxy']:.2f}",
        [V["q.llama.ratio_gated_proxy"], V["q.qwen.ratio_gated_proxy"]], QR, [APP])
    put("q.lb_inputs", f"{V['q.llama.lb_inputs_with_exact_rows']} and {V['q.qwen.lb_inputs_with_exact_rows']} of the "
        f"{V['q.llama.lb_n_inputs']}", [V["q.llama.lb_inputs_with_exact_rows"], V["q.qwen.lb_inputs_with_exact_rows"]], QR, [APP])
    put("q.lh", f"its median is ${d3(V['q.llama.lh_p50'])}$ and its 90th percentile ${d3(V['q.llama.lh_p90'])}$ on Llama-3.2-3B "
        f"(${d3(V['q.qwen.lh_p50'])}$ and ${d3(V['q.qwen.lh_p90'])}$ on Qwen3-8B-Base)",
        [V["q.llama.lh_p50"], V["q.llama.lh_p90"], V["q.qwen.lh_p50"], V["q.qwen.lh_p90"]], QR, [APP])
    assert V["q.llama.n_above_1"] == V["q.llama.n_inputs"] == 200 and V["q.qwen.n_above_1"] == V["q.qwen.n_inputs"] == 200
    assert V["q.llama.every_arm_every_input_above_1"] and V["q.qwen.every_arm_every_input_above_1"]
    # A3 preregistration and conclusion A4
    put("a3.n8gap", f"{-100 * g(L, n8, 'd_total.diff'):.1f} and {-100 * g(Q, n8, 'd_total.diff'):.1f} points",
        [g(L, n8, "d_total.diff"), g(Q, n8, "d_total.diff")], S, [E2E, CON])
    put("a3.qwen.niah", f"NIAH falls {-100 * g(Q, a4, 'd_task.niah.diff'):.0f} points and HotpotQA "
        f"{-100 * g(Q, a4, 'd_task.lb_hotpotqa.diff'):.1f} points",
        [g(Q, a4, "d_task.niah.diff"), g(Q, a4, "d_task.lb_hotpotqa.diff")], S, [E2E])
    # P2 held on Llama at N/4: every task within 3 points
    assert all(abs(g(L, a4, f"d_task.{t}.diff")) <= 0.03 for t in TASKS)
    # P3: remainder not better than drop on FWE on either model
    for k in (L, Q):
        assert V[f"rvd.e2e_r2.1/8@a4.{k}"]["per_task"]["fwe"] < 0
    # App F: failures
    cnt = V["fail.qwen.niah.counts"]
    assert cnt == {"other_needle": 4, "1234567": 2, "other": 0} and V["fail.qwen.niah.n_fail"] == 6
    put("fail.relq", f"${d3(V['fail.qwen.niah.rel_q_fail'])}$", [V["fail.qwen.niah.rel_q_fail"], V["fail.qwen.niah.rel_q_success"]],
        "results/round1/S08/failures.json", [APP])
    assert d3(V["fail.qwen.niah.rel_q_fail"]) == d3(V["fail.qwen.niah.rel_q_success"])
    # App F: N/8 against N/4 directly, FWE under drop, tail arms
    for k in (L, Q):
        p = V[f"pair.{k}.n8_minus_n4"]
        put(f"pair.n8n4.{k}", pts_ci(p["diff"], p["lo"], p["hi"]), [p["diff"], p["lo"], p["hi"]],
            "fd_anchor_pertask.pair on results/e2e_r2 units", [APP])
        p = V[f"pair.{k}.tau05_minus_n4"]
        put(f"pair.t05n4.{k}", pts_ci(p["diff"], p["lo"], p["hi"]), [p["diff"], p["lo"], p["hi"]],
            "fd_anchor_pertask.pair on results/e2e_r2 units", [APP])
    put("fwe.n8", f"${d3(g(L, n8, 'task.fwe'))}$ against ${d3(g(L, n8d, 'task.fwe'))}$ and ${d3(g(Q, n8, 'task.fwe'))}$ against "
        f"${d3(g(Q, n8d, 'task.fwe'))}$", [g(L, n8, "task.fwe"), g(L, n8d, "task.fwe"), g(Q, n8, "task.fwe"), g(Q, n8d, "task.fwe")], SUM, [APP])
    put("t05", f"${d3(g(L, t05, 'total'))}$ and ${d3(g(Q, t05, 'total'))}$ at cost ${d3(g(L, t05, 'cost'))}$ and ${d3(g(Q, t05, 'cost'))}$",
        [g(L, t05, "total"), g(Q, t05, "total"), g(L, t05, "cost"), g(Q, t05, "cost")], SUM, [APP])
    put("t05.fallback", f"{pct0(g(L, t05, 'fallback'))}\\% and {pct0(g(Q, t05, 'fallback'))}\\%",
        [g(L, t05, "fallback"), g(Q, t05, "fallback")], SUM, [APP])
    put("t10", f"${d3(g(L, t10, 'total'))}$ and ${d3(g(Q, t10, 'total'))}$ at cost ${d3(g(L, t10, 'cost'))}$ and ${d3(g(Q, t10, 'cost'))}$",
        [g(L, t10, "total"), g(Q, t10, "total"), g(L, t10, "cost"), g(Q, t10, "cost")], SUM, [APP])
    put("forced_dense", f"{pct1(g(L, a4, 'fallback'))}\\%", [g(L, a4, "fallback"), g(Q, a4, "fallback")], SUM, [APP])
    assert pct1(g(L, a4, "fallback")) == pct1(g(Q, a4, "fallback"))
    # App F: round 1 (single anchor, earlier code)
    for m_, lab in (("1/128", "r1.n128"), ("1/32", "r1.n32")):
        for k in (L, Q):
            r = V[f"rvd.e2e_round1.{m_}.{k}"]
            put(f"{lab}.{k}", pts_ci(r["diff"], r["lo"], r["hi"]), [r["diff"], r["lo"], r["hi"]], RVD, [APP])
    rl = V["rvd.e2e_round1.1/128.llama"]
    rl32 = V["rvd.e2e_round1.1/32.llama"]
    put("r1.cost", f"${d3(rl['cost_a'])}$ and ${d3(rl32['cost_a'])}$ against ${d3(rl['cost_b'])}$ and ${d3(rl32['cost_b'])}$",
        [rl["cost_a"], rl32["cost_a"], rl["cost_b"], rl32["cost_b"]], RVD, [APP])
    r1 = {k: V[f"r1.{k}.arms"] for k in (L, Q)}
    same_m = ("fixed_mean_1/128", "fixed_drop_1/128", "fixed_mean_1/32", "fixed_drop_1/32")
    worst = max(r1[k][a]["diff"] for k in (L, Q) for a in same_m)
    assert worst < -0.23, worst
    put("r1.more_than", "more than 23 points", worst, "results/round1/S03/s03_numbers.json (G)", [APP])
    others = [a for a in r1[L] if a not in ("exact", "pred_eps0.01") + same_m]
    best_other = max(r1[k][a]["diff"] for k in (L, Q) for a in others)
    assert best_other <= -0.15, best_other
    put("r1.at_least", "at least 15 points", best_other, "results/round1/S03/s03_numbers.json (G)", [APP])
    pe = {k: r1[k]["pred_eps0.01"] for k in (L, Q)}
    put("r1.pred", f"${d3(pe[L]['total'])}$ and ${d3(pe[Q]['total'])}$ against ${d3(r1[L]['exact']['total'])}$ and "
        f"${d3(r1[Q]['exact']['total'])}$", [pe[L]["total"], pe[Q]["total"], r1[L]["exact"]["total"], r1[Q]["exact"]["total"]],
        "results/round1/S03/s03_numbers.json (G)", [APP])
    put("r1.pred.dense", f"{pct0(pe[L]['fallback'])}\\% and {pct0(pe[Q]['fallback'])}\\%", [pe[L]["fallback"], pe[Q]["fallback"]],
        "results/round1/S03/s03_numbers.json (G)", [APP])
    put("r1.pred.cost", f"${d3(pe[L]['cost'])}$ and ${d3(pe[Q]['cost'])}$", [pe[L]["cost"], pe[Q]["cost"]],
        "results/round1/S03/s03_numbers.json (G)", [APP])
    xr = V["rvd.exact_cross_round"]
    assert xr["fd_llama3b_16k"]["gen_text_differs"] == 2 and xr["fd_llama3b_16k"]["score_differs"] == 1
    assert xr["fd_qwen8b_16k"]["gen_text_differs"] == 0 and xr["fd_qwen8b_16k"]["score_differs"] == 0
    # gated.tex: holdout #7
    h = {k: V[f"h7.{k}"] for k in (L, Q)}
    put("h7.dense3", f"{pct0(h[L]['dense3'])}\\% and {pct0(h[Q]['dense3'])}\\% of the test windows",
        [h[L]["dense3"], h[Q]["dense3"]], "results/b4_test/aggregate.json (budget_predictor all_cheap)", [GAT])
    put("h7.attain", f"{pct1(h[L]['attain_nd3'])}\\% and {pct1(h[Q]['attain_nd3'])}\\% of the other windows",
        [h[L]["attain_nd3"], h[Q]["attain_nd3"]], "results/round1/S03/s03_numbers.json (E)", [GAT])
    put("h7.frac", f"${d3(h[L]['frac3'])}$ and ${d3(h[Q]['frac3'])}$", [h[L]["frac3"], h[Q]["frac3"]],
        "results/b4_test/aggregate.json", [GAT])
    put("h7.oracle", f"${d3(h[L]['oracle3'])}$ and ${d3(h[Q]['oracle3'])}$", [h[L]["oracle3"], h[Q]["oracle3"]],
        "results/b4_test/aggregate.json", [GAT])
    put("h7.oracle_dense", f"{pct1(h[L]['oracle_dense3'])}\\% and {pct1(h[Q]['oracle_dense3'])}\\%",
        [h[L]["oracle_dense3"], h[Q]["oracle_dense3"]], "results/b4_test/aggregate.json", [GAT])
    put("h7.dense1", f"{pct0(h[L]['dense1'])}\\% and {pct0(h[Q]['dense1'])}\\% of the windows",
        [h[L]["dense1"], h[Q]["dense1"]], "results/b4_test/aggregate.json", [GAT])
    assert min(h[L]["ratio3"], h[Q]["ratio3"]) > 2.0
    put("h7.twice", "more than twice", [h[L]["ratio3"], h[Q]["ratio3"]], "results/b4_test/aggregate.json", [GAT])
    return T


# ---------------------------------------------------------------- tables
def table_breakdown(V):
    L = []
    L.append("\\begin{table}[p]")
    L.append("\\centering")
    L.append("\\caption{\\textbf{All eight arms of the reported run, on inputs of up to 16K tokens.} (a) Cost is the key-pair "
             "account of \\cref{sec:setup} as a fraction of dense attention; Fallb.\\ is the share of blocks computed densely, "
             "counting every block, including the first block of each input and any final partial block, which every arm computes "
             "densely (0.4\\% of blocks); $\\mathrm{rel}_q$ is the relative error on the question rows; Total is the equal-weight mean "
             "of the five task scores. $\\Delta$ is the paired difference against exact attention on the same inputs, with a 95\\% "
             "interval from 2000 bootstrap resamples of the inputs within each task; the lower end of each interval is the one-sided "
             "97.5\\% lower bound, the smallest non-inferiority margin that the data would pass at that level. Tail arms choose the "
             "budget per block (\\cref{app:e2e_details}); drop discards the keys outside the exact set. (b) Scores are accuracy for "
             "NIAH, FWE and VT and F1 for HotpotQA and 2WikiMQA. For the two arms of \\cref{tab:e2e} the rows below the scores give "
             "the per-task paired differences and their 95\\% intervals, which are not adjusted for the five tasks.}")
    L.append("\\label{tab:app_e2e_breakdown}")
    L.append("\\vspace{1mm}")
    # (a) summary per arm
    L.append("{\\small")
    L.append("\\begin{tabular}{llcccccc}")
    L.append("\\multicolumn{8}{@{}l}{(a) Cost, fallback, question-row error and total score} \\\\")
    L.append("\\toprule")
    L.append("Arm & $m$ & Cost & Fallb. & $\\mathrm{rel}_q$ & Total & $\\Delta$ Total [95\\% CI] \\\\".replace(
        "Arm & $m$", "Arm & $m$", 1))
    L[-1] = "Arm & $m$ & Cost & Fallb. & $\\mathrm{rel}_q$ & Total & \\multicolumn{2}{c}{$\\Delta$ Total [95\\% CI]} \\\\"
    for k, run, name in MODELS:
        L.append("\\midrule")
        L.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{name}}}}} \\\\")
        for arm, lab, mlab in R2_ARMS:
            b = f"{k}.{arm}"
            relq = "--" if V[b + ".rel_q"] is None else f"${d3(V[b + '.rel_q'])}$"
            if arm == "exact":
                dt = "--"
            else:
                dt = dec_ci(V[b + ".d_total.diff"], V[b + ".d_total.lo"], V[b + ".d_total.hi"])
            L.append(f"{lab} & {mlab} & ${d3(V[b + '.cost'])}$ & ${d3(V[b + '.fallback'])}$ & {relq} & "
                     f"${d3(V[b + '.total'])}$ & \\multicolumn{{2}}{{c}}{{{dt}}} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}}")
    L.append("")
    L.append("\\vspace{3mm}")
    # (b) per task
    L.append("\\resizebox{\\linewidth}{!}{%")
    L.append("\\begin{tabular}{llccccc}")
    L.append("\\multicolumn{7}{@{}l}{(b) Per-task scores} \\\\")
    L.append("\\toprule")
    L.append("Arm & $m$ & NIAH & FWE & HotpotQA & 2WikiMQA & VT \\\\")
    for k, run, name in MODELS:
        L.append("\\midrule")
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{name}}}}} \\\\")
        for arm, lab, mlab in R2_ARMS:
            b = f"{k}.{arm}"
            tasks = " & ".join(f"${d3(V[f'{b}.task.{t}'])}$" for t in TASKS)
            L.append(f"{lab} & {mlab} & {tasks} \\\\")
            if arm in DELTA_ROWS:
                dd = " & ".join(m3(V[f"{b}.d_task.{t}.diff"]) for t in TASKS)
                ci = " & ".join(f"[{m3(V[f'{b}.d_task.{t}.lo'])}, {m3(V[f'{b}.d_task.{t}.hi'])}]" for t in TASKS)
                L.append(f"\\quad $\\Delta$ vs exact & & {dd} \\\\")
                L.append(f"\\quad 95\\% CI & & {ci} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}%")
    L.append("}")
    L.append("\\end{table}")
    return "\n".join(L) + "\n"


def table_same_m(V):
    L = []
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append("\\caption{\\textbf{Same exact-set size, zero-order remainder minus drop.} Each row pairs the arm that keeps the "
             "zero-order remainder with the arm that drops the keys outside the same exact set, on the same 200 inputs. "
             "$\\Delta$ is the paired difference in the total score with a 95\\% interval (2000 bootstrap resamples within "
             "task); Cost gives both arms (remainder / drop); Same is the share of inputs on which the two arms generate identical "
             "text. The earlier run used a single block-first anchor row and an earlier version of the gate code that is not part of "
             "the released code; its statistics are recomputed from the archived outputs, and it did not log question-row errors.}")
    L.append("\\label{tab:app_e2e_same_m}")
    L.append("\\vspace{1mm}")
    L.append("\\small")
    L.append("\\begin{tabular}{llcccc}")
    L.append("\\toprule")
    L.append("$m$ & Model & $\\Delta$ Total [95\\% CI] & Cost & Same & $\\mathrm{rel}_q$ \\\\")
    groups = (("e2e_round1", "1/128", "Earlier run, single block-first anchor row (earlier gate code)", "$N/128$"),
              ("e2e_round1", "1/32", None, "$N/32$"),
              ("e2e_r2", "1/8@a4", "Run of \\cref{tab:e2e}, four anchor rows", "$N/8$"))
    for rnd, m_, head, mlab in groups:
        if head:
            L.append("\\midrule")
            L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{head}}}}} \\\\")
        else:
            L.append("\\addlinespace")
        for j, (k, _, name) in enumerate(MODELS):
            r = V[f"rvd.{rnd}.{m_}.{k}"]
            rq = "not logged" if r["rel_q"] is None else f"${d3(r['rel_q']['a_mean'])}$ / ${d3(r['rel_q']['b_mean'])}$"
            L.append(f"{mlab if j == 0 else ''} & {name} & {dec_ci(r['diff'], r['lo'], r['hi'])} & "
                     f"${d3(r['cost_a'])}$ / ${d3(r['cost_b'])}$ & ${d3(r['same'])}$ & {rq} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\end{table}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- output
def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_md(path, C):
    L = ["# S31 numbers (generated by code/round1/S31/s31_numbers.py)", "",
         "Every number that the S31 edits write into the paper, with its source. Differences in points = 100 x score.", "",
         "| key | text in the paper | value | source |", "|---|---|---|---|"]
    for key, v in C.values.items():
        val = v["value"]
        if isinstance(val, list):
            val = ", ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in val)
        elif isinstance(val, float):
            val = f"{val:.6g}"
        L.append(f"| `{key}` | {v['text'].replace('|', '/')} | {val} | `{v['source']}` |")
    L += ["", "## Inputs (sha256)", ""]
    L += [f"- `{k}` {h}" for k, h in sorted(C.sources.items())]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def apply_tex(repo, tables):
    path = os.path.join(repo, "tex", "appendix.tex")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    i, j = text.find(TABLE_BEGIN), text.find(TABLE_END)
    if i < 0 or j < 0 or j < i:
        raise SystemExit(f"markers {TABLE_BEGIN} / {TABLE_END} not found in {path}")
    i_end = text.index("\n", i) + 1
    new = text[:i_end] + tables + text[j:]
    if new != text:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(new)
        print(f"updated {path}")
    else:
        print(f"{path} already up to date")


def check_tex(repo, claims, tables):
    cache, miss = {}, []
    for c in claims:
        if c["file"] not in cache:
            with open(os.path.join(repo, c["file"]), encoding="utf-8") as fh:
                cache[c["file"]] = " ".join(fh.read().split())
        if " ".join(c["snippet"].split()) not in cache[c["file"]]:
            miss.append(c)
    app = cache.get("tex/appendix.tex")
    if app is None:
        with open(os.path.join(repo, "tex", "appendix.tex"), encoding="utf-8") as fh:
            app = " ".join(fh.read().split())
    tab_ok = " ".join(tables.split()) in app
    for c in miss:
        print(f"MISSING in {c['file']}: [{c['id']}] {c['snippet']}")
    print(f"claims: {len(claims) - len(miss)}/{len(claims)} found; App F tables identical to the generated ones: {tab_ok}")
    return not miss and tab_ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--out", default=None, help="default: <repo>/results/round1/S31")
    ap.add_argument("--apply-tex", action="store_true")
    ap.add_argument("--check-tex", action="store_true")
    a = ap.parse_args(argv)
    repo = os.path.abspath(a.repo)
    out = a.out or os.path.join(repo, "results", "round1", "S31")
    os.makedirs(out, exist_ok=True)
    C, V = collect(repo)
    build_texts(C, V)
    t1, t2 = table_breakdown(V), table_same_m(V)
    tables = t1 + "\n" + t2
    doc = dict(generator="code/round1/S31/s31_numbers.py", inputs_sha256=dict(sorted(C.sources.items())),
               conventions=dict(points="100 x score, one decimal (prose)", tables="score units, three decimals",
                                lower_bound="one-sided 97.5% = lower end of the two-sided 95% percentile interval "
                                            "(S18 / decisions_round1.md 5.2 item 6); one-sided 95% recorded as lb_one_sided_95",
                                bootstrap="fd_anchor_pertask / fd_anchor_stats: seed 20260726, 2000 resamples within task, "
                                          "tasks in sorted order"),
               texts=C.values, raw=to_jsonable(V))
    with open(os.path.join(out, "s31_numbers.json"), "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(doc), fh, indent=1, sort_keys=False)
        fh.write("\n")
    with open(os.path.join(out, "claims.json"), "w", encoding="utf-8") as fh:
        json.dump(C.claims, fh, indent=1)
        fh.write("\n")
    write_md(os.path.join(out, "s31_numbers.md"), C)
    with open(os.path.join(out, "tab_app_e2e_breakdown.tex"), "w", encoding="utf-8") as fh:
        fh.write(t1)
    with open(os.path.join(out, "tab_app_e2e_same_m.tex"), "w", encoding="utf-8") as fh:
        fh.write(t2)
    print(f"wrote {out}/s31_numbers.{{json,md}}, claims.json, tab_app_e2e_breakdown.tex, tab_app_e2e_same_m.tex "
          f"({len(C.values)} numbers, {len(C.claims)} claims)")
    if a.apply_tex:
        apply_tex(repo, tables)
    if a.check_tex:
        return 0 if check_tex(repo, C.claims, tables) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
