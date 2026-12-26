#!/usr/bin/env python3
"""Plan step S38: every number that S38 writes into Sec. 5.1, the fig. 3 caption, App. C and App. H,
computed from the result files of S11, S12 and S22, plus the two App. C tables.

Inputs (read only):
  results/round1/S11/null_energy_mass.json   (code/anchor/b2_null.py; dev, energy vs mass)
  results/round1/S12/aggregate.json          (code/anchor/mech_head_breakdown.py; 128 head-layer pairs)
  results/round1/S22/aggregate.json          (code/round1/S22/aggregate.py; subspace analysis, dev + test)

Outputs (under --out, default results/round1/S38):
  s38_numbers.json / s38_numbers.md          every claim: id, tex file, exact tex snippet, value(s), source key
  tab_app_restricted_controls.tex            App. C table (equal-m controls, test, m = N/128)
  tab_app_head_pairs.tex                     App. C table (head-layer pairs beyond .005 / worse than global)

--check-tex REPO additionally verifies, against REPO/tex: every snippet occurs in its file; the two tables
occur verbatim between their "% S38:BEGIN <name>" / "% S38:END <name>" markers; the regression greps of the
S38 acceptance (retired phrases absent; 'reproduces the full-history subspace' absent because S22 rule (2)
failed); and the decision conditions that select the written branches. Exit status 1 on any failure.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
S11 = "results/round1/S11/null_energy_mass.json"
S12 = "results/round1/S12/aggregate.json"
S22 = "results/round1/S22/aggregate.json"


# ------------------------------------------------------------------ formatting (paper conventions)
def _nz(s):
    """drop the leading zero: 0.0223 -> .0223, -0.0208 -> -.0208"""
    return re.sub(r"^(-?)0\.", r"\1.", s)


def f(x, d):
    return _nz("%.*f" % (d, x))


def fs(x, d):
    s = f(x, d)
    return s if s.startswith("-") else "+" + s


def ci(c, d):
    return "[%s,%s]" % (fs(c[0], d), fs(c[1], d))


def pct(x, d=0):
    return "%.*f\\%%" % (d, 100.0 * x)


def deg(x):
    return "%.1f^\\circ" % x


def load(repo, rel):
    with open(os.path.join(repo, rel)) as fh:
        return json.load(fh)


# ------------------------------------------------------------------ claims
def build(repo):
    s11, s12, s22 = load(repo, S11), load(repo, S12), load(repo, S22)
    claims = []
    decisions = {}

    def add(cid, tex, snippet, values, source):
        claims.append(dict(id=cid, tex=tex, snippet=snippet, values=values, source=source))

    M, A = "tex/mechanism.tex", "tex/appendix.tex"
    t = {m: s22["controls"]["test.%s.1/128" % m] for m in MODELS}
    ang = {m: s22["angles"]["test.%s.1/128" % m] for m in MODELS}

    # ---- Sec. 5.1: self-centred variant (S22 R5, 'numbers only')
    sf = {m: s22["self"]["test.%s.1/128" % m] for m in MODELS}
    add("sec51.self", M,
        "raises the error to $%s$ and $%s$, paired $%s$ $%s$ and $%s$ $%s$, and still improves on the global basis by $%s$ and $%s$"
        % (f(sf["llama"]["self"]["est"], 4), f(sf["qwen"]["self"]["est"], 4),
           fs(sf["llama"]["self_minus_restricted"]["est"], 4), ci(sf["llama"]["self_minus_restricted"]["ci"], 4),
           fs(sf["qwen"]["self_minus_restricted"]["est"], 4), ci(sf["qwen"]["self_minus_restricted"]["ci"], 4),
           f(sf["llama"]["global_minus_self"]["est"], 4), f(sf["qwen"]["global_minus_self"]["est"], 4)),
        {m: {k: sf[m][k] for k in ("self", "self_minus_restricted", "global_minus_self")} for m in MODELS},
        S22 + " -> self.test.<model>.1/128.{self,self_minus_restricted,global_minus_self}")

    # ---- Sec. 5.1: S12 head-pair sentence. Replaced on 2026-09-25 by plan step S53 with the all-head sentence
    # (all 1,824 head-layer pairs, S36); its numbers are generated and checked by code/round1/S53/s53_allhead.py.
    # The claims sec51.heads, sec51.heads_rho and sec51.heads_rel were removed here; App. C.2 keeps the
    # fixed-head paragraph, figure and table (appc.heads_*, table_heads).
    po = s12["pooled"]
    decisions["S12_diffuse_clause_allowed"] = dict(rule="rho(d_rf, log ESS) > .3 in both models",
                                                   value=po["rho_d_rf_log_ess_by_model"],
                                                   holds=bool(po["diffuse_layer_clause_allowed"]))

    # ---- Sec. 5.1: energy against mass (S11, dev)
    su = {m: s11["models"][m]["summary"] for m in MODELS}
    add("sec51.mass_energy", M,
        "carry a median $%s$ (Llama) and $%s$ (Qwen) of $p_a$" % (pct(su["llama"]["1/128"]["median_M"]),
                                                                 pct(su["qwen"]["1/128"]["median_M"])),
        {m: su[m]["1/128"]["median_M"] for m in MODELS}, S11 + " -> models.<model>.summary.1/128.median_M")
    add("sec51.tail_mass", M,
        "(anchor tail mass $%s$ and $%s$" % (f(1 - su["llama"]["1/128"]["median_M"], 3),
                                             f(1 - su["qwen"]["1/128"]["median_M"], 3)),
        {m: 1 - su[m]["1/128"]["median_M"] for m in MODELS}, S11 + " -> 1 - models.<model>.summary.1/128.median_M")
    add("sec51.energy", M,
        "but only $%s$ and $%s$ of the energy" % (pct(su["llama"]["1/128"]["median_E"]),
                                                  pct(su["qwen"]["1/128"]["median_E"])),
        {m: su[m]["1/128"]["median_E"] for m in MODELS}, S11 + " -> models.<model>.summary.1/128.median_E")
    add("sec51.ratio", M,
        "(median ratio $%s$ and $%s$)" % (f(su["llama"]["1/128"]["median_E_over_M"], 2),
                                           f(su["qwen"]["1/128"]["median_E_over_M"], 2)),
        {m: su[m]["1/128"]["median_E_over_M"] for m in MODELS}, S11 + " -> models.<model>.summary.1/128.median_E_over_M")
    add("sec51.E_gt_M", M,
        "exceeds the mass share in only $%s$ and $%s$ of development windows ($%s$ and $%s$ at $m=N/16$)"
        % (pct(su["llama"]["1/128"]["frac_E_gt_M"]), pct(su["qwen"]["1/128"]["frac_E_gt_M"]),
           pct(su["llama"]["1/16"]["frac_E_gt_M"]), pct(su["qwen"]["1/16"]["frac_E_gt_M"])),
        {m: {k: su[m][k]["frac_E_gt_M"] for k in ("1/128", "1/16")} for m in MODELS},
        S11 + " -> models.<model>.summary.{1/128,1/16}.frac_E_gt_M")

    # ---- shuffle null (S22 (g); test decides, dev confirms)
    g = s22["decisions"]["G_shuffle"]
    sh = {m: s22["shuffle_null"]["test.%s.1/128" % m] for m in MODELS}
    add("sec51.shuffle", M,
        "On Llama the observed ratio exceeds this shuffled reference by $%s$ $%s$" % (
            fs(sh["llama"]["delta"]["est"], 3), ci(sh["llama"]["delta"]["ci"], 3)),
        sh["llama"]["delta"], S22 + " -> shuffle_null.test.llama.1/128.delta")
    add("sec51.shuffle_q", M,
        "on Qwen it falls below the reference by $%s$ $%s$" % (
            fs(sh["qwen"]["delta"]["est"], 3), ci(sh["qwen"]["delta"]["ci"], 3)),
        sh["qwen"]["delta"], S22 + " -> shuffle_null.test.qwen.1/128.delta")
    decisions["G_shuffle_cases"] = {k: v["case"] for k, v in g.items() if isinstance(v, dict) and "case" in v}

    # ---- subspace fallback sentence (S22 rule (2) fails)
    add("sec51.capture", M,
        "captures a median $%s$ (Llama) and $%s$ (Qwen) of the tilted variance" % (
            pct(ang["llama"]["capture"]["q50"], 1), pct(ang["qwen"]["capture"]["q50"], 1)),
        {m: ang[m]["capture"]["q50"] for m in MODELS}, S22 + " -> angles.test.<model>.1/128.capture.q50")
    cos = {m: ang[m]["median_cos_by_index"] for m in MODELS}
    add("sec51.cos", M,
        "(median cosines of at least $%s$ and $%s$), but the eighth is not (median cosine $%s$ and $%s$)" % (
            f(min(cos["llama"][:7]), 2), f(min(cos["qwen"][:7]), 2), f(cos["llama"][7], 2), f(cos["qwen"][7], 2)),
        cos, S22 + " -> angles.test.<model>.1/128.median_cos_by_index")
    gl, gq = ang["llama"]["gap8_rel"]["q50"], ang["qwen"]["gap8_rel"]["q50"]
    assert pct(gl) == pct(gq)
    add("sec51.gap", M, "a median $%s$ of $\\lambda_8$ in both models" % pct(gl),
        dict(llama=gl, qwen=gq), S22 + " -> angles.test.<model>.1/128.gap8_rel.q50")
    eg = {m: s22["dk"]["test.%s.1/128" % m]["eta_over_gap"]["q50"] for m in MODELS}
    add("sec51.eta", M, "whose spectral norm is a median $%.0f$ and $%.0f$ times that gap" % (eg["llama"], eg["qwen"]),
        eg, S22 + " -> dk.test.<model>.1/128.eta_over_gap.q50")
    add("sec51.lt30", M,
        "below $30^\\circ$ in only $%s$ and $%s$ of test windows" % (pct(ang["llama"]["frac_maxang_lt30"]),
                                                                   pct(ang["qwen"]["frac_maxang_lt30"])),
        {m: ang[m]["frac_maxang_lt30"] for m in MODELS}, S22 + " -> angles.test.<model>.1/128.frac_maxang_lt30")
    add("sec51.sin", M,
        "of $%s$ and $%s$, and $\\lVert \\sin\\Theta \\rVert_F$ of $%s$ and $%s$" % (
            f(ang["llama"]["sin2"]["q50"], 2), f(ang["qwen"]["sin2"]["q50"], 2),
            f(ang["llama"]["sinF"]["q50"], 2), f(ang["qwen"]["sinF"]["q50"], 2)),
        {m: dict(sin2=ang[m]["sin2"]["q50"], sinF=ang[m]["sinF"]["q50"], PmPH_2=ang[m]["PmPH_2"]["q50"]) for m in MODELS},
        S22 + " -> angles.test.<model>.1/128.{sin2,sinF,PmPH_2}.q50")
    assert all(abs(ang[m]["sin2"]["q50"] - ang[m]["PmPH_2"]["q50"]) < 1e-9 for m in MODELS)
    add("sec51.err_change", M,
        "the diagnostic error changes by only $%s$ and $%s$" % (
            fs(-t["llama"]["paired_minus_restricted"]["local"]["est"], 4),
            fs(-t["qwen"]["paired_minus_restricted"]["local"]["est"], 4)),
        {m: -t[m]["paired_minus_restricted"]["local"]["est"] for m in MODELS},
        S22 + " -> -controls.test.<model>.1/128.paired_minus_restricted.local")
    r1 = {m: s22["r_sweep"]["test.%s" % m]["1/128.r1"]["maxang"]["q50"] for m in MODELS}
    add("sec51.r1", M, "median $%s$ and $%s$ (\\cref{fig:app_restricted})" % (deg(r1["llama"]), deg(r1["qwen"])),
        r1, S22 + " -> r_sweep.test.<model>.1/128.r1.maxang.q50")
    decisions["R2_subspace"] = dict(rule="max principal angle < 30 deg in >= 50% of test windows at m=N/128, both models",
                                    value={m: ang[m]["frac_maxang_lt30"] for m in MODELS},
                                    holds=all(ang[m]["frac_maxang_lt30"] >= 0.5 for m in MODELS))

    # ---- key identity (S38 fallback: rule (2) fails and mm/lev within .003 of top-m)
    pr = {m: t[m]["paired_minus_restricted"] for m in MODELS}
    mmsz = {m: s22["mass_matched"]["test.%s.1/128" % m]["size_over_m"]["q50"] for m in MODELS}
    assert fs(pr["llama"]["mm"]["est"], 4) == fs(pr["qwen"]["mm"]["est"], 4)
    add("sec51.pas", M, "keys drawn in proportion to $p_a$ change the diagnostic error by $%s$ and $%s$" % (
        fs(pr["llama"]["pas"]["est"], 4), fs(pr["qwen"]["pas"]["est"], 4)),
        {m: pr[m]["pas"] for m in MODELS}, S22 + " -> controls.test.<model>.1/128.paired_minus_restricted.pas")
    add("sec51.lev", M, "by $%s$ and $%s$, and random draws" % (
        fs(pr["llama"]["lev"]["est"], 4), fs(pr["qwen"]["lev"]["est"], 4)),
        {m: pr[m]["lev"] for m in MODELS}, S22 + " -> controls.test.<model>.1/128.paired_minus_restricted.lev")
    add("sec51.mm", M, "with $%.1f$ and $%.1f$ times as many keys, by $%s$ in both models" % (
        mmsz["llama"], mmsz["qwen"], fs(pr["llama"]["mm"]["est"], 4)),
        {m: dict(err=pr[m]["mm"], size_over_m=mmsz[m]) for m in MODELS},
        S22 + " -> controls.test.<model>.1/128.paired_minus_restricted.mm; mass_matched.test.<model>.1/128.size_over_m.q50")
    lv = {m: s22["leverage"]["test.%s.1/128" % m]["E_top_over_E_lev_cluster"]["est"] for m in MODELS}
    add("sec51.levratio", M, "hold on average $%s$ and $%s$ of the energy" % (pct(lv["llama"]), pct(lv["qwen"], 1)),
        lv, S22 + " -> leverage.test.<model>.1/128.E_top_over_E_lev_cluster")
    lvl = {m: t[m]["levels"] for m in MODELS}
    low = [lvl[m][k]["est"] for m in MODELS for k in ("unif", "next", "geo")]
    add("sec51.lowmass", M, "give errors of $%s$ to $%s$, and a basis built from all keys outside $\\Hset$ gives $%s$ and $%s$" % (
        f(min(low), 3), f(max(low), 3), f(lvl["llama"]["tail"]["est"], 3), f(lvl["qwen"]["tail"]["est"], 3)),
        dict(low=low, tail={m: lvl[m]["tail"]["est"] for m in MODELS}),
        S22 + " -> controls.test.<model>.1/128.levels.{unif,next,geo,tail}")
    fb = {m: max(abs(pr[m]["mm"]["est"]), abs(pr[m]["lev"]["est"])) for m in MODELS}
    decisions["S38_key_identity_fallback"] = dict(
        rule="S22 rule (2) fails and (mass-matched or leverage) - top-m error: CI contains 0 or |diff| <= .003",
        value={m: dict(mm=pr[m]["mm"], lev=pr[m]["lev"]) for m in MODELS},
        holds=(not decisions["R2_subspace"]["holds"]) and all(fb[m] <= 0.003 for m in MODELS))
    decisions["A_tv"] = dict(rule="median TV <= .05 and p90 <= .15 in both models (restricted vs full-history, rows 1-31)",
                             value=s22["decisions"]["A_tv"]["restricted_vs_local"],
                             holds=bool(s22["decisions"]["A_tv"]["holds"]))
    decisions["C_lev"] = dict(rule="E_top/E_lev >= .9", value=lv, holds=all(v >= 0.9 for v in lv.values()))

    # ---- fig. 3 caption: nothing new numerically; App. C
    pw = {m: s11["models"][m]["per_window"] for m in MODELS}
    add("appc.spearman", A, "(Spearman $\\rho$ of $%s$ and $%s$ at $m=N/128$)" % (
        f(pw["llama"]["1/128"]["spearman_E_M"], 2), f(pw["qwen"]["1/128"]["spearman_E_M"], 2)),
        {m: pw[m]["1/128"]["spearman_E_M"] for m in MODELS}, S11 + " -> models.<model>.per_window.1/128.spearman_E_M")
    bins = s11["interpretation"]["bins_E_gt_M"]
    assert bins["llama"]["1/16"] == 0 and bins["qwen"]["1/16"] == 0
    assert all(pw[m]["1/128"]["bins_E_gt_M_list"] in ([], [1]) for m in MODELS)
    add("appc.deciles", A, "stays below it in all but the lowest-mass decile", bins,
        S11 + " -> interpretation.bins_E_gt_M; models.<model>.per_window.1/128.bins_E_gt_M_list")
    add("appc.decile_n", A, "(%d and %d windows per decile)" % (pw["llama"]["1/128"]["deciles"][0]["n"],
                                                               pw["qwen"]["1/128"]["deciles"][0]["n"]),
        {m: [d["n"] for d in pw[m]["1/128"]["deciles"]] for m in MODELS},
        S11 + " -> models.<model>.per_window.1/128.deciles[].n")
    add("appc.EmM", A, "is $%s$ $%s$ and $%s$ $%s$" % (
        fs(su["llama"]["1/128"]["mean_E_minus_M_cluster"]["estimate"], 3), ci(su["llama"]["1/128"]["mean_E_minus_M_cluster"]["ci95"], 3),
        fs(su["qwen"]["1/128"]["mean_E_minus_M_cluster"]["estimate"], 3), ci(su["qwen"]["1/128"]["mean_E_minus_M_cluster"]["ci95"], 3)),
        {m: su[m]["1/128"]["mean_E_minus_M_cluster"] for m in MODELS},
        S11 + " -> models.<model>.summary.1/128.mean_E_minus_M_cluster")
    add("appc.shuf_levels", A, "is $%s$ $%s$ on Llama and $%s$ $%s$ on Qwen under the shuffle, both below one, against $%s$ and $%s$ observed" % (
        f(sh["llama"]["ratio_shuf"]["est"], 3), ci(sh["llama"]["ratio_shuf"]["ci"], 3).replace("+", ""),
        f(sh["qwen"]["ratio_shuf"]["est"], 3), ci(sh["qwen"]["ratio_shuf"]["ci"], 3).replace("+", ""),
        f(sh["llama"]["ratio_obs"]["est"], 3), f(sh["qwen"]["ratio_obs"]["est"], 3)),
        {m: dict(obs=sh[m]["ratio_obs"], shuf=sh[m]["ratio_shuf"]) for m in MODELS},
        S22 + " -> shuffle_null.test.<model>.1/128.{ratio_shuf,ratio_obs}")
    add("appc.shuf_delta", A, "is $%s$ $%s$ on Llama and $%s$ $%s$ on Qwen" % (
        fs(sh["llama"]["delta"]["est"], 3), ci(sh["llama"]["delta"]["ci"], 3),
        fs(sh["qwen"]["delta"]["est"], 3), ci(sh["qwen"]["delta"]["ci"], 3)),
        {m: sh[m]["delta"] for m in MODELS}, S22 + " -> shuffle_null.test.<model>.1/128.delta")
    shd = {m: s22["shuffle_null"]["dev.%s.1/128" % m]["delta"]["est"] for m in MODELS}
    add("appc.shuf_dev", A, "on the development split ($%s$ and $%s$)" % (fs(shd["llama"], 3), fs(shd["qwen"], 3)),
        shd, S22 + " -> shuffle_null.dev.<model>.1/128.delta.est")
    signs = {}
    for sp in ("dev", "test"):
        for m in MODELS:
            for fr in ("1/128", "1/64", "1/16"):
                d = s22["shuffle_null"]["%s.%s.%s" % (sp, m, fr)]["delta"]
                signs["%s.%s.%s" % (sp, m, fr)] = (d["est"] > 0, d["ci"][0] > 0, d["ci"][1] < 0)
    same = all(signs["%s.llama.%s" % (sp, fr)][1] for sp in ("dev", "test") for fr in ("1/128", "1/64", "1/16")) and \
        all(signs["%s.qwen.%s" % (sp, fr)][2] for sp in ("dev", "test") for fr in ("1/128", "1/64", "1/16"))
    assert same, signs
    add("appc.shuf_frac", A, "and at $m=N/64$ and $N/16$", dict(all_budgets_same_sign_ci_excludes_0=same),
        S22 + " -> shuffle_null.{dev,test}.<model>.{1/128,1/64,1/16}.delta (sign and CI)")
    # r sweep
    rs = {m: s22["r_sweep"]["test.%s" % m] for m in MODELS}
    fr_ = ("1/128", "1/64", "1/16")
    r1max = max(rs[m]["%s.r1" % fr]["maxang"]["q50"] for m in MODELS for fr in fr_)
    add("appc.r1", A, "(median angle at most $%s$ at $r=1$)" % deg(r1max), r1max,
        S22 + " -> max over models and budgets of r_sweep.test.<model>.<frac>.r1.maxang.q50")
    add("appc.rgrow", A, "rises from $%s$ and $%s$ at $r=1$ to $%s$ and $%s$ at $r=8$ and $%s$ and $%s$ at $r=16$" % tuple(
        deg(rs[m]["1/128.r%d" % r]["maxang"]["q50"]) for r in (1, 8, 16) for m in MODELS),
        {m: {r: rs[m]["1/128.r%d" % r]["maxang"]["q50"] for r in (1, 8, 16)} for m in MODELS},
        S22 + " -> r_sweep.test.<model>.1/128.r{1,8,16}.maxang.q50")
    capmin = min(rs[m]["%s.r%d" % (fr, r)]["capture"]["q50"] for m in MODELS for fr in fr_ for r in (1, 2, 4, 8, 16))
    dmin = min(rs[m]["%s.r%d" % (fr, r)]["minus_local"]["est"] for m in MODELS for fr in fr_ for r in (1, 2, 4, 8, 16))
    dmax = max(rs[m]["%s.r%d" % (fr, r)]["minus_local"]["est"] for m in MODELS for fr in fr_ for r in (1, 2, 4, 8, 16))
    add("appc.rcap", A, "captures a median of at least $%s$ of the top-$r$ variance at every $r$ and budget, and its error exceeds that of the full-history basis at the same $r$ by $%s$ to $%s$" % (
        pct(capmin, 1), fs(dmin, 4), fs(dmax, 4)), dict(capture_min=capmin, dmin=dmin, dmax=dmax),
        S22 + " -> r_sweep.test.<model>.<frac>.r<r>.{capture.q50,minus_local.est} (min/max over all)")
    a16 = {m: s22["angles"]["test.%s.1/16" % m]["frac_maxang_lt30"] for m in MODELS}
    add("appc.m16", A, "the largest angle is below $30^\\circ$ in $%s$ and $%s$ of test windows" % (
        pct(a16["llama"]), pct(a16["qwen"])), a16, S22 + " -> angles.test.<model>.1/16.frac_maxang_lt30")
    c12 = {m: ang[m]["contain12_maxang"]["q50"] for m in MODELS}
    c12f = {m: ang[m]["frac_contain12_lt30"] for m in MODELS}
    add("appc.contain12", A, "has median $%s$ and $%s$ and is below $30^\\circ$ in $%s$ and $%s$ of test windows" % (
        deg(c12["llama"]), deg(c12["qwen"]), pct(c12f["llama"]), pct(c12f["qwen"])),
        dict(q50=c12, frac_lt30=c12f), S22 + " -> angles.test.<model>.1/128.{contain12_maxang.q50,frac_contain12_lt30}")
    ex = {m: rs[m]["1/128.r16"]["excluded_m_lt_16"] for m in MODELS}
    nw = {m: s22["angles"]["test.%s.1/128" % m]["windows"] for m in MODELS}
    add("appc.r16excl", A, "(%d of %s and %d of %s)" % (ex["llama"], "{:,}".format(nw["llama"]).replace(",", "{,}"),
                                                        ex["qwen"], "{:,}".format(nw["qwen"]).replace(",", "{,}")),
        dict(excluded=ex, windows=nw), S22 + " -> r_sweep.test.<model>.1/128.r16.excluded_m_lt_16; angles.test.<model>.1/128.windows")
    # TV
    tv = {m: s22["tv"]["test.%s" % m] for m in MODELS}
    add("appc.tv", A, "is $%s$ on Llama and $%s$ on Qwen (90th percentiles $%s$ and $%s$), against $%s$ and $%s$" % (
        f(tv["llama"]["tv.f0.007812.restricted.r8~local.r8"]["median"], 3), f(tv["qwen"]["tv.f0.007812.restricted.r8~local.r8"]["median"], 3),
        f(tv["llama"]["tv.f0.007812.restricted.r8~local.r8"]["p90"], 3), f(tv["qwen"]["tv.f0.007812.restricted.r8~local.r8"]["p90"], 3),
        f(tv["llama"]["tv.local.r8~dense"]["median"], 3), f(tv["qwen"]["tv.local.r8~dense"]["median"], 3)),
        {m: {k: tv[m][k] for k in ("tv.f0.007812.restricted.r8~local.r8", "tv.local.r8~dense")} for m in MODELS},
        S22 + " -> tv.test.<model>.{tv.f0.007812.restricted.r8~local.r8, tv.local.r8~dense}.{median,p90}")
    thr = s22["prereg"]["thresholds"]
    add("appc.tv_thr", A, "a median of at most $%s$ and a 90th percentile of at most $%s$ in both models" % (
        f(thr["tv_median"], 2), f(thr["tv_p90"], 2)), dict(tv_median=thr["tv_median"], tv_p90=thr["tv_p90"],
                                                           written_utc=s22["prereg_registration"]["written_utc"]),
        S22 + " -> prereg.thresholds.{tv_median,tv_p90}; prereg_registration.written_utc")
    add("appc.shuf_thr", A, "the margin of $%s$ that we fixed in advance" % f(thr["shuffle_delta"], 2),
        thr["shuffle_delta"], S22 + " -> prereg.thresholds.shuffle_delta")
    assert all(abs(sh[m]["delta"]["est"]) > thr["shuffle_delta"] for m in MODELS)
    # controls carrying the mass vs not (App. C sentence)
    mx_mass = max(abs(t[m]["paired_minus_restricted"][k]["est"]) for m in MODELS for k in ("lev", "pas", "mm"))
    assert mx_mass < 0.001
    add("appc.mass_sets", A, "(leverage, drawn in proportion to $p_a$, mass-matched) stay within $.001$ of the restricted basis",
        mx_mass, S22 + " -> max |controls.test.<model>.1/128.paired_minus_restricted.{lev,pas,mm}|")
    for m in MODELS:
        lv_ = t[m]["levels"]
        assert all(lv_["global"]["est"] < lv_[k]["est"] < lv_["anchor_only"]["est"] for k in ("unif", "next", "geo"))
        assert lv_["tail"]["est"] < lv_["global"]["est"]
    gtail = {m: t[m]["geometry_medians"]["tail"] for m in MODELS}
    add("appc.tail", A, "which carries a median $%s$ and $%s$ of the mass but $%s$ and $%s$ of the energy, has an error only slightly below that of the global basis" % (
        pct(gtail["llama"]["M"]), pct(gtail["qwen"]["M"]), pct(gtail["llama"]["E"]), pct(gtail["qwen"]["E"])),
        dict(tail={m: dict(M=gtail[m]["M"], E=gtail[m]["E"], err=t[m]["levels"]["tail"]["est"]) for m in MODELS},
             glob={m: t[m]["levels"]["global"]["est"] for m in MODELS}),
        S22 + " -> controls.test.<model>.1/128.{geometry_medians.tail.{M,E}, levels.{tail,global,unif,next,geo,anchor_only}}")
    add("appc.self_lead", A, "keeps most of the lead over the global basis ($%s$ and $%s$ of $%s$ and $%s$)" % (
        f(sf["llama"]["global_minus_self"]["est"], 4), f(sf["qwen"]["global_minus_self"]["est"], 4),
        f(sf["llama"]["global_minus_restricted"]["est"], 4), f(sf["qwen"]["global_minus_restricted"]["est"], 4)),
        {m: dict(gms=sf[m]["global_minus_self"], gmr=sf[m]["global_minus_restricted"]) for m in MODELS},
        S22 + " -> self.test.<model>.1/128.{global_minus_self,global_minus_restricted}")
    # self-centred at other budgets
    s16 = {m: s22["self"]["test.%s.1/16" % m]["self_minus_restricted"]["est"] for m in MODELS}
    add("appc.self", A, "by $%s$ and $%s$ at $m=N/128$ and by $%s$ and $%s$ at $m=N/16$" % (
        fs(sf["llama"]["self_minus_restricted"]["est"], 4), fs(sf["qwen"]["self_minus_restricted"]["est"], 4),
        fs(s16["llama"], 4), fs(s16["qwen"], 4)), dict(f128={m: sf[m]["self_minus_restricted"]["est"] for m in MODELS}, f16=s16),
        S22 + " -> self.test.<model>.{1/128,1/16}.self_minus_restricted")
    sml = {m: sf[m]["self_minus_local"]["est"] for m in MODELS}
    assert fs(sml["llama"], 4) == fs(sml["qwen"], 4)
    add("appc.self_local", A, "exceeds that of the full-history basis by $%s$ in both models" % fs(sml["llama"], 4), sml,
        S22 + " -> self.test.<model>.1/128.self_minus_local")
    # dev signs of the control differences
    sgn_ok = all((s22["controls"]["dev.%s.1/128" % m]["paired_minus_restricted"][k]["est"] > 0) ==
                 (t[m]["paired_minus_restricted"][k]["est"] > 0)
                 for m in MODELS for k in t[m]["paired_minus_restricted"])
    assert sgn_ok
    add("appc.devsign", A, "the development split gives paired differences of the same sign", dict(same_sign=sgn_ok),
        S22 + " -> controls.dev.<model>.1/128.paired_minus_restricted vs controls.test...")
    # heads (App. C)
    rt = {m: s12["summary"][m]["rho_test_dev_d_rf_1_128"] for m in MODELS}
    add("appc.heads_rho", A, "(Spearman $\\rho$ of $%s$ and $%s$ between the development and test gaps" % (
        f(rt["llama"], 2), f(rt["qwen"], 2)), rt, S12 + " -> summary.<model>.rho_test_dev_d_rf_1_128")
    gt = [p for p in s12["pairs"] if p["test"]["d_rf"] > 0.005]
    both = [p for p in gt if p["dev"]["d_rf_1/128"] > 0.005]
    add("appc.heads_dev", A, "%d of the %d test pairs beyond $.005$ also exceed it on the development split" % (len(both), len(gt)),
        dict(test_gt=len(gt), both=len(both)), S12 + " -> pairs[].test.d_rf, pairs[].dev.d_rf_1/128")
    hl = {}
    for m in MODELS:
        L = {}
        for p in s12["pairs"]:
            if p["model"] == m:
                L.setdefault(p["layer"], {})[p["head_role"]] = p["test"]["d_rf"]
        hl[m] = (sum(1 for v in L.values() if v["0"] > v["Hq/2"]), len(L))
    add("appc.heads_role", A, "head 0 has the larger gap in %d of %d and %d of %d layers" % (
        hl["llama"][0], hl["llama"][1], hl["qwen"][0], hl["qwen"][1]), hl,
        S12 + " -> pairs[].test.d_rf by layer and head_role")
    # App. H random basis (S22 (E))
    rsd = s22["random_seeds"]["ranges"]
    mx = max(rsd["%s.r8.exactexp" % m]["max_abs_dev_from_archived"] for m in MODELS)
    add("apph.random", A, "Five further random draws change the random-basis diagnostic error on the test split by at most $%s$" % f(mx, 4),
        {m: rsd["%s.r8.exactexp" % m] for m in MODELS}, S22 + " -> random_seeds.ranges.<model>.r8.exactexp.max_abs_dev_from_archived")
    decisions["E_random_seeds"] = s22["decisions"]["E_random_seeds"]
    decisions["T2_for_S62"] = s22["decisions"]["T2_for_S62"]
    decisions["tv_thresholds"] = thr
    return claims, decisions, s11, s12, s22


# ------------------------------------------------------------------ tables
CTRL_ROWS = [
    ("local", "Full history", None),
    ("restricted", "Top $m$ by $p_a$ (restricted)", "1"),
    ("self", "Restricted, centered at $\\bar{k}_{\\Hset}$", "1"),
    ("lev", "Top $m$ by energy (leverage)", "1"),
    ("pas", "$m$ drawn $\\propto p_a$", "1"),
    ("mm", "Mass-matched, drawn $\\propto p_a$", "mm"),
    ("tail", "All keys outside $\\Hset$", "127"),
    ("next", "Ranks $m{+}1$ to $2m$ by $p_a$", "1"),
    ("unif", "$m$ drawn uniformly", "1"),
    ("geo", "Top $m$ by $\\lVert U_8^\\top w_j\\rVert_2$", "1"),
    ("global", "Global basis", None),
    ("anchor_only", "Anchor only ($r=0$)", None),
]


def table_controls(s22):
    t = {m: s22["controls"]["test.%s.1/128" % m] for m in MODELS}
    sf = {m: s22["self"]["test.%s.1/128" % m] for m in MODELS}
    mm = {m: s22["mass_matched"]["test.%s.1/128" % m]["size_over_m"]["q50"] for m in MODELS}
    tl = {m: t[m]["geometry_medians"]["tail"]["size_over_m"] for m in MODELS}
    assert tl["llama"] == tl["qwen"] == 127.0
    L = []
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append("\\caption{\\textbf{Restricted basis and equal-$m$ controls} (test split, $m=N/128$, $r=8$). Every basis is built like the restricted basis from the key set in the first column (center $\\bar{k}$, weights $p_a$, no renormalization) except the self-centered row. Error: exact-exponential diagnostic, cluster mean; $\\Delta$: paired difference from the restricted basis with 95\\% cluster-bootstrap interval; $M$, $E$: median mass and energy share of the set; angle: median largest principal angle to the full-history basis $U_8$, in degrees. Size is the median number of keys over $m$. Leverage ranks keys by their energy $p_a(j)\\lVert U_8^\\top w_j\\rVert_2^2$; mass-matched sets are drawn in proportion to $p_a$ until they reach the mass $M$ of $\\Hset$ (\\cref{app:restricted}). Random sets are averaged over three seeds within each window.}")
    L.append("\\label{tab:app_restricted_controls}")
    L.append("\\vspace{2mm}")
    L.append("\\small")
    L.append("\\setlength{\\tabcolsep}{4pt}")
    L.append("\\begin{tabular}{lcccccc}")
    L.append("\\toprule")
    L.append("Key set & Size & Error & $\\Delta$ & $M$ & $E$ & Angle \\\\")
    for m in MODELS:
        L.append("\\midrule")
        L.append("\\multicolumn{7}{l}{\\emph{%s}} \\\\" % NAME[m])
        for key, label, size in CTRL_ROWS:
            if size is None:
                sz = "--"
            elif size == "mm":
                sz = "%.1f" % mm[m]
            else:
                sz = size
            lv = t[m]["levels"][key]["est"]
            if key == "restricted":
                d = "--"
            elif key == "self":
                v = sf[m]["self_minus_restricted"]
                d = "$%s$ $%s$" % (fs(v["est"], 4), ci(v["ci"], 4))
            elif key in t[m]["paired_minus_restricted"]:
                v = t[m]["paired_minus_restricted"][key]
                d = "$%s$ $%s$" % (fs(v["est"], 4), ci(v["ci"], 4))
            else:
                d = "--"
            if key == "self":
                geo = (f(t[m]["geometry_medians"]["restricted"]["M"], 3), "--", "%.1f" % sf[m]["maxang_self"]["q50"])
            elif key in t[m]["geometry_medians"]:
                g = t[m]["geometry_medians"][key]
                geo = (f(g["M"], 3), f(g["E"], 3), "%.1f" % g["maxang"])
            elif key == "local":
                geo = ("1", "1", "0")
            else:
                geo = ("--", "--", "--")
            cells = [label, sz, "$%s$" % f(lv, 4), d] + [("$%s$" % x if x != "--" else x) for x in geo]
            L.append(" & ".join(cells) + " \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("\\end{table}")
    return "\n".join(L) + "\n"


def table_heads(s12):
    gt = sorted([p for p in s12["pairs"] if p["test"]["d_rf"] > 0.005],
                key=lambda p: (MODELS.index(p["model"]), -p["test"]["d_rf"]))
    wg = sorted([p for p in s12["pairs"] if p["test"]["d_rg"] > 0],
                key=lambda p: (MODELS.index(p["model"]), -p["test"]["d_rg"]))
    L = ["\\begin{table}[t]", "\\centering",
         "\\caption{\\textbf{Head-layer pairs where the restricted basis loses most} (test split, $m=N/128$, $r=8$; per-pair error averaged as in \\cref{fig:layers}(b)). Top: the pairs whose restricted-basis error exceeds the full-history error by more than $.005$. Bottom: the pairs whose restricted basis is worse than the global basis. $\\ess$ is the median over the pair's 40 test windows; kv is the key-value head the query head reads.}",
         "\\label{tab:app_head_pairs}", "\\vspace{2mm}", "\\small",
         "\\begin{tabular}{lrrrcrr}", "\\toprule",
         "Model & Layer & Head & kv & $\\ess$ & Restricted $-$ full & Restricted $-$ global \\\\", "\\midrule",
         "\\multicolumn{7}{l}{\\emph{Restricted $-$ full-history $> .005$}} \\\\"]
    for p in gt:
        L.append("%s & %d & %d & %d & %.1f & $%s$ & $%s$ \\\\" % (NAME[p["model"]], p["layer"], p["q_head"], p["kv_head"],
                                                                p["test"]["ess"], fs(p["test"]["d_rf"], 4), fs(p["test"]["d_rg"], 4)))
    L.append("\\midrule")
    L.append("\\multicolumn{7}{l}{\\emph{Restricted worse than global}} \\\\")
    for p in wg:
        L.append("%s & %d & %d & %d & %.1f & $%s$ & $%s$ \\\\" % (NAME[p["model"]], p["layer"], p["q_head"], p["kv_head"],
                                                                p["test"]["ess"], fs(p["test"]["d_rf"], 4), fs(p["test"]["d_rg"], 4)))
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n", len(gt), len(wg)


# ------------------------------------------------------------------ checks
RETIRED = ["largely determined", "fixed by them", "deviation directions of those", "almost entirely",
           "simply the geometric shadow", "just 32"]


def between(text, name):
    b, e = "% S38:BEGIN " + name + "\n", "% S38:END " + name
    if b not in text or e not in text:
        return None
    return text[text.index(b) + len(b):text.index(e)]


def check_tex(repo, claims, tables, decisions):
    fails, rows = [], []
    texts = {}
    for c in claims:
        p = os.path.join(repo, c["tex"])
        if p not in texts:
            with open(p) as fh:
                texts[p] = fh.read()
        norm = re.sub(r"\s+", " ", texts[p])
        ok = c["snippet"] in norm
        rows.append((c["id"], ok))
        if not ok:
            fails.append("snippet missing in %s: %s | %s" % (c["tex"], c["id"], c["snippet"]))
    with open(os.path.join(repo, "tex/appendix.tex")) as fh:
        app = fh.read()
    for name, body in tables.items():
        got = between(app, name)
        if got != body:
            fails.append("table %s not found verbatim between S38 markers" % name)
    alltex = ""
    for fn in sorted(os.listdir(os.path.join(repo, "tex"))):
        if fn.endswith(".tex"):
            with open(os.path.join(repo, "tex", fn)) as fh:
                alltex += re.sub(r"\s+", " ", fh.read()) + "\n"
    for w in RETIRED:
        if w in alltex:
            fails.append("retired phrase present: %r" % w)
    if not decisions["R2_subspace"]["holds"] and "reproduces the full-history subspace" in alltex:
        fails.append("'reproduces the full-history subspace' present although S22 rule (2) failed")
    for mo in re.finditer(r"not a property of the softmax kernel", alltex):
        fails.append("unqualified 'not a property of the softmax kernel' present")
    if "nearly the same attention distribution" in alltex:
        fails.append("TV rule failed but 'nearly the same attention distribution' present")
    if decisions["S38_key_identity_fallback"]["holds"] and \
            "property of the concentrated tilted distribution" not in alltex:
        fails.append("key-identity fallback holds but its sentence is missing")
    return fails, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=None)
    ap.add_argument("--check-tex", action="store_true")
    ap.add_argument("--apply-tables", action="store_true",
                    help="replace the two table blocks between the S38 markers in REPO/tex/appendix.tex")
    a = ap.parse_args()
    out = a.out or os.path.join(a.repo, "results", "round1", "S38")
    os.makedirs(out, exist_ok=True)
    claims, decisions, s11, s12, s22 = build(a.repo)
    tctrl = table_controls(s22)
    thead, n_gt, n_wg = table_heads(s12)
    tables = {"tab_app_restricted_controls": tctrl, "tab_app_head_pairs": thead}
    for name, body in tables.items():
        with open(os.path.join(out, name + ".tex"), "w") as fh:
            fh.write(body)
    if a.apply_tables:
        ap_path = os.path.join(a.repo, "tex", "appendix.tex")
        with open(ap_path) as fh:
            app = fh.read()
        for name, body in tables.items():
            old = between(app, name)
            assert old is not None, name
            app = app.replace("% S38:BEGIN " + name + "\n" + old, "% S38:BEGIN " + name + "\n" + body, 1)
        with open(ap_path, "w") as fh:
            fh.write(app)
        print("tables written into", ap_path)
    res = dict(step="S38", script="code/round1/S38/s38_numbers.py", inputs=[S11, S12, S22],
               decisions=decisions, claims=claims, tables=sorted(tables))
    with open(os.path.join(out, "s38_numbers.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=False)
        fh.write("\n")
    md = ["# S38 numbers (generated by code/round1/S38/s38_numbers.py; do not edit)", "",
          "Inputs: " + ", ".join("`%s`" % x for x in (S11, S12, S22)), "", "## Decisions", ""]
    for k, v in decisions.items():
        md.append("- **%s**: %s" % (k, json.dumps(v, sort_keys=True)[:600]))
    md += ["", "## Claims (tex snippet -> source)", "", "| id | file | snippet | source |", "|---|---|---|---|"]
    for c in claims:
        md.append("| %s | %s | %s | %s |" % (c["id"], c["tex"], c["snippet"].replace("|", "\\|"), c["source"]))
    with open(os.path.join(out, "s38_numbers.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("claims: %d; tables: %s" % (len(claims), ", ".join(sorted(tables))))
    if a.check_tex:
        fails, rows = check_tex(a.repo, claims, tables, decisions)
        for cid, ok in rows:
            print("%-20s %s" % (cid, "ok" if ok else "MISSING"))
        if fails:
            print("\n".join("FAIL: " + x for x in fails))
            print("-> FAIL")
            sys.exit(1)
        print("all %d snippets present, 2 tables verbatim, regression greps clean -> PASS" % len(claims))


if __name__ == "__main__":
    main()
