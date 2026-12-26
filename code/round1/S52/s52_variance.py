#!/usr/bin/env python3
"""s52_variance.py - plan step S52: the variance-capture proposition, the Davis-Kahan note and the rank-m remark.

Reads the per-window scalars of the S22 sweep (results/round1/S22/b6_subspace/{dev,test}/{llama,qwen}/summary.jsonl;
all spectral quantities there are float64 eigen-decompositions of J = beta R C R, see code/round1/S22/b6_subspace.py)
and, per window and budget m in {N/128, N/64, N/16} (r = 8 unless stated):

  proposition (tex prop:restricted, App A "Variance captured by the restricted basis")
     1 >= cap := tr(B_H^T J B_H)/sum_{k<=r} lam_k(J)          (Ky Fan for J)
       >= dat := sum_{k<=r} lam_k(J_H)/sum_{k<=r} lam_k(J)    (J_O psd)
       >= E_H := tr(B^T J_H B)/tr(B^T J B)                   (Ky Fan for J_H)
       >= kfo := 1 - sum_{k<=r} lam_k(J_O)/sum_{k<=r} lam_k(J) (Ky Fan for J_O)
       >= lb  := 1 - min(r ||J_O||_2, tr J_O)/sum_{k<=r} lam_k(J)
     checked at r = 8 in every window (and cap >= E_H at r = 1, 2, 4, 16), plus the identity
     E_H = 1 - tr(U_8^T J_O U_8)/sum_{k<=8} lam_k, Weyl lam_k(J_H) <= lam_k(J) <= lam_k(J_H) + ||J_O||_2 (k <= 17),
     J_O >= 0, and the self-centred variant 1 >= cap_self >= sum_{k<=8} lam_k(J_H^self)/sum lam_k >= E_self (the two
     remaining steps need the spectrum of alpha dd^T + J_O, which S22 does not store; they are unit-tested in
     code/anchor/tests_theory_identities.py, restricted_variance_chain_self_centred);
  Davis-Kahan note: the Yu-Wang-Samworth bound 2 min(sqrt(8) ||J_O||_2, ||J_O||_F)/gamma_8 against its trivial value
     sqrt(8), ||J_O||_2/gamma_8, and the measured principal angles;
  rank-m remark (tex rem:rankm), on windows with m < d:
     sum_{l>m} lam_l(J) <= tr((I - P_H) J) <= tr J_O <= T max_O ||w_j||^2 <= beta ||R||_2^2 T max_O ||k_j - kbar||^2.
Every inequality uses the relative tolerance 1e-9 (float64; ratios are compared directly, the rank-m chain relative
to tr J); a violation is an implementation bug and makes the script exit non-zero.

Pilot check (acceptance (2)): the 112 test windows of the review audit pilots rankm_pilot.py / dk_pilot.py
(copies in code/round1/S52/pilot_ref/, their outputs in results/round1/S52/pilot_ref/) are re-identified from the
pilots' own random.seed(1) file draw and their medians recomputed from the S22 scalars (tolerance +-.01).

Outputs (--out, default results/round1/S52): s52_variance.json, s52_variance.md, tab_app_variance_capture.tex.
--apply-tex rewrites the table block between "% S52:BEGIN tab_app_variance_capture" and "% S52:END ..." in
tex/appendix.tex; --check-tex verifies that every number sentence in CLAIMS appears verbatim in the tex files.
Deterministic: two runs give byte-identical JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
MODELS = ("llama", "qwen")
SPLITS = ("dev", "test")
BUDGETS = (("1/128", "f0.007812"), ("1/64", "f0.015625"), ("1/16", "f0.062500"))
RANKS = (1, 2, 4, 8, 16)
TOL = 1e-9
D = 128
SQ8 = math.sqrt(8.0)


def rnd(x, n=6):
    return None if x is None else float(round(float(x), n))


def qs(vals, probs=(0.1, 0.5, 0.9)):
    v = np.asarray(vals, dtype=float)
    if v.size == 0:
        return None
    return {f"q{int(round(p * 100))}": rnd(np.quantile(v, p)) for p in probs}


def frac(vals, pred):
    v = list(vals)
    return rnd(sum(1 for x in v if pred(x)) / len(v)) if v else None


class Checks:
    """Counts inequality checks and violations (lhs <= rhs + tol)."""

    def __init__(self):
        self.c = {}

    def le(self, name, lhs, rhs, tol=TOL):
        d = self.c.setdefault(name, dict(n=0, violations=0, max_excess=-math.inf))
        d["n"] += 1
        exc = float(lhs) - float(rhs)
        d["max_excess"] = max(d["max_excess"], exc)
        if exc > tol:
            d["violations"] += 1

    def out(self):
        return {k: dict(n=v["n"], violations=v["violations"], max_excess=float(f"{v['max_excess']:.3e}"))
                for k, v in sorted(self.c.items())}


def window_quantities(s, tag, chk):
    lam = np.asarray(s["J_eig"], dtype=float)
    top8 = float(lam[:8].sum())
    trj = float(s["J_trace"])
    lam_h = np.asarray(s[f"{tag}.JH_eig"], dtype=float)
    lam_o = np.asarray(s[f"{tag}.JO_eig"], dtype=float)
    eta = float(s[f"{tag}.eta"])
    jo_tr = float(s[f"{tag}.JO_tr"])
    cap = float(s[f"{tag}.r8.cap"])
    e_h = float(s[f"{tag}.r8.E"])
    dat = float(lam_h[:8].sum()) / top8
    kfo = 1.0 - float(lam_o[:8].sum()) / top8
    lb = 1.0 - min(8.0 * eta, jo_tr) / top8
    # proposition chain (ratios)
    chk.le("prop.cap_le_1", cap, 1.0)
    chk.le("prop.dat_le_cap", dat, cap)
    chk.le("prop.E_le_dat", e_h, dat)
    chk.le("prop.kfo_le_E", kfo, e_h)
    chk.le("prop.lb_le_kfo", lb, kfo)
    chk.le("prop.E_identity_abs", abs(e_h - (1.0 - float(s[f"{tag}.JO_in_U8"]) / top8)), 0.0)
    for r in RANKS:
        chk.le(f"prop.E_le_cap.r{r}", float(s[f"{tag}.r{r}.E"]), float(s[f"{tag}.r{r}.cap"]))
    scale = float(lam[0])
    for k in range(min(len(lam), len(lam_h))):
        chk.le("weyl.lamH_le_lam", lam_h[k] / scale, lam[k] / scale)
        chk.le("weyl.lam_le_lamH_plus_eta", lam[k] / scale, (lam_h[k] + eta) / scale)
    chk.le("JO_psd.neg_min_eig", -float(s[f"{tag}.JO_min_eig"]) / scale, 0.0)
    # self-centred variant: remainder J_O + alpha dd^T is psd, same chain
    s_cap = float(s[f"{tag}.self.cap"])
    s_dat = float(np.sum(s[f"{tag}.self.JHs_eig"][:8])) / top8
    s_e = float(s[f"{tag}.self.E"])
    chk.le("self.cap_le_1", s_cap, 1.0)
    chk.le("self.dat_le_cap", s_dat, s_cap)
    chk.le("self.E_le_dat", s_e, s_dat)
    # Davis-Kahan (Yu-Wang-Samworth) at r = 8
    gap = float(lam[7] - lam[8])
    yws = 2.0 * min(SQ8 * eta, float(s[f"{tag}.JO_fro"])) / gap if gap > 0 else math.inf
    eta_gap = eta / gap if gap > 0 else math.inf
    # rank-m chain
    tbw2 = float(s[f"{tag}.TBw2"])
    rb = float(s[f"{tag}.RB"])
    chk.le("rankm.trJO_le_TBw2", jo_tr / trj, tbw2 / trj)
    chk.le("rankm.TBw2_le_RB", tbw2 / trj, rb / trj)
    q = dict(cap=cap, dat=dat, E=e_h, kfo=kfo, lb=lb, lb_tr=1.0 - jo_tr / top8, lb_eta=1.0 - 8.0 * eta / top8,
             lb_TB=1.0 - tbw2 / top8, deficit=1.0 - cap, slack_cap_minus_E=cap - e_h,
             yws=yws, eta_gap=eta_gap, gap_rel=gap / float(lam[7]),
             maxang=float(s[f"{tag}.r8.maxang"]), sin2=float(s[f"{tag}.r8.sin2"]), sinF=float(s[f"{tag}.r8.sinF"]),
             self_cap=s_cap, self_E=s_e, m=int(s[f"{tag}.m"]), T=float(s[f"{tag}.T"]),
             trO_trJ=jo_tr / trj, TB_trJ=tbw2 / trj, RB_trJ=rb / trj, m_lt_d=f"{tag}.tailspec_m" in s)
    if q["m_lt_d"]:
        tail = float(s[f"{tag}.tailspec_m"]) / trj
        span = float(s[f"{tag}.span_resid"]) / trj
        chk.le("rankm.tail_le_span", tail, span)
        chk.le("rankm.span_le_trJO", span, jo_tr / trj)
        q.update(tail_trJ=tail, span_trJ=span)
    return q


def load_rows(root, split, model):
    path = os.path.join(root, split, model, "summary.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def aggregate(Q):
    """Q: list of per-window dicts for one (split, model, budget)."""
    g = lambda k: [x[k] for x in Q]
    ml = [x for x in Q if x["m_lt_d"]]
    return dict(
        windows=len(Q),
        capture=qs(g("cap")), capture_deficit=qs(g("deficit")), kyfan_data=qs(g("dat")), energy_share=qs(g("E")),
        kyfan_JO=qs(g("kfo")), prop_lower_bound=qs(g("lb")), prop_lb_trJO_form=qs(g("lb_tr")),
        prop_lb_eta_form=qs(g("lb_eta")), prop_lb_TBw2_form=qs(g("lb_TB")), slack_cap_minus_E=qs(g("slack_cap_minus_E")),
        slack_steps=dict(one_minus_cap=qs([1 - x["cap"] for x in Q]), cap_minus_dat=qs([x["cap"] - x["dat"] for x in Q]),
                         dat_minus_E=qs([x["dat"] - x["E"] for x in Q]), E_minus_kfo=qs([x["E"] - x["kfo"] for x in Q]),
                         kfo_minus_lb=qs([x["kfo"] - x["lb"] for x in Q]),
                         frac_cap_minus_dat_largest=frac(Q, lambda x: x["cap"] - x["dat"] >= max(
                             x["dat"] - x["E"], x["E"] - x["kfo"], x["kfo"] - x["lb"]))),
        frac_prop_lb_positive=frac(g("lb"), lambda x: x > 0), frac_lb_trJO_positive=frac(g("lb_tr"), lambda x: x > 0),
        frac_lb_eta_positive=frac(g("lb_eta"), lambda x: x > 0), frac_lb_TBw2_positive=frac(g("lb_TB"), lambda x: x > 0),
        frac_E_ge_half=frac(g("E"), lambda x: x >= 0.5),
        self_capture=qs(g("self_cap")), self_energy_share=qs(g("self_E")),
        yws_bound=qs(g("yws")), frac_yws_nonvacuous=frac(g("yws"), lambda x: x < SQ8),
        eta_over_gap=qs(g("eta_gap")), frac_eta_over_gap_lt1=frac(g("eta_gap"), lambda x: x < 1),
        frac_2eta_over_gap_lt1=frac(g("eta_gap"), lambda x: 2 * x < 1), gap8_rel=qs(g("gap_rel")),
        max_angle_deg=qs(g("maxang")), sin_theta_2=qs(g("sin2")), sin_theta_F=qs(g("sinF")),
        frac_max_angle_lt30=frac(g("maxang"), lambda x: x < 30),
        rankm=dict(
            windows_m_lt_d=len(ml),
            tail_over_trJ=qs([x["tail_trJ"] for x in ml]), span_resid_over_trJ=qs([x["span_trJ"] for x in ml]),
            trJO_over_trJ=qs([x["trO_trJ"] for x in ml]), TBw2_over_trJ=qs([x["TB_trJ"] for x in ml]),
            RB_over_trJ=qs([x["RB_trJ"] for x in ml]),
            frac_TBw2_lt_trJ=frac([x["TB_trJ"] for x in ml], lambda x: x < 1),
            frac_lb_trJO_positive=frac([x["lb_tr"] for x in ml], lambda x: x > 0),
            frac_lb_TBw2_positive=frac([x["lb_TB"] for x in ml], lambda x: x > 0),
            all_windows_TBw2_over_trJ=qs(g("TB_trJ")),
            all_windows_frac_TBw2_lt_trJ=frac(g("TB_trJ"), lambda x: x < 1)))


# ----------------------------------------------------------------------------- pilot reproduction
def pilot_windows(model):
    """Replay the pilots' file draw (random.seed(1), 14 test captures per model, drawn for llama then qwen)."""
    fs = [f for f in sorted(glob.glob(os.path.join(REPO, "data", "captures", model, "*.pt")))
          if int(re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(f)).group(2)) >= 4]
    return fs


def pilot_check(test_rows, pilot_dir):
    def qq(x, p):  # the pilots' quantile (lower order statistic)
        x = sorted(x)
        return x[int(p * (len(x) - 1))]

    random.seed(1)
    draws = {}
    for model in MODELS:
        draws[model] = [os.path.basename(f) for f in random.sample(pilot_windows(model), 14)]
    order = []
    for model in MODELS:
        for fn in draws[model]:
            mm = re.fullmatch(r"(.+)\.L(\d+)\.pt", fn)
            for hi in (0, 1):
                for w in ("quarter", "late"):
                    order.append((model, mm.group(1), int(mm.group(2)), hi, w))
    idx = {}
    for model in MODELS:
        for r in test_rows[model]:
            idx[(model, r["unit"].split(".")[1], r["layer"], r["head_index"], r["window"])] = r
    out = {}
    # rank-m pilot: rows ordered by window, then frac in (128, 64, 16)
    rk = json.load(open(os.path.join(pilot_dir, "rankm_pilot.json")))
    dk = json.load(open(os.path.join(pilot_dir, "dk_pilot.json")))
    assert len(dk) == len(order) == 112 and len(rk) == 3 * len(order)
    fr2tag = {128: "f0.007812", 64: "f0.015625", 16: "f0.062500"}
    ours_rk, ours_dk, meta_bad = [], [], 0
    for i, key in enumerate(order):
        s = idx[key]["scalars"]
        dkr = dk[i]
        if (dkr["model"], dkr["layer"], dkr["head"], dkr["window"], dkr["N"]) != (key[0], key[2], key[3], key[4], s["history"]):
            meta_bad += 1
        tag = fr2tag[128]
        lam = np.asarray(s["J_eig"])
        top8 = float(lam[:8].sum())
        gap = float(lam[7] - lam[8])
        eta = s[f"{tag}.eta"]
        ours_dk.append(dict(model=key[0], EH=s[f"{tag}.r8.E"], captured=s[f"{tag}.r8.cap"], sinF=s[f"{tag}.r8.sinF"],
                            yws=2 * min(SQ8 * eta, s[f"{tag}.JO_fro"]) / gap, JO2_over_gap=eta / gap,
                            ivbound=1 - min(8 * eta, s[f"{tag}.JO_tr"]) / top8, trO_over_topE=s[f"{tag}.JO_tr"] / top8))
        for j, fr in enumerate((128, 64, 16)):
            pr = rk[3 * i + j]
            tag = fr2tag[fr]
            if (pr["model"], pr["layer"], pr["head"], pr["window"], pr["N"], pr["m"]) != (key[0], key[2], key[3], key[4], s["history"], s[f"{tag}.m"]):
                meta_bad += 1
            trj = s["J_trace"]
            row = dict(model=key[0], frac=fr, m=s[f"{tag}.m"], trO_over_trJ=s[f"{tag}.JO_tr"] / trj,
                       Tmax_over_trJ=s[f"{tag}.TBw2"] / trj, RB_over_trJ=s[f"{tag}.RB"] / trj,
                       Tmax_over_top8=s[f"{tag}.TBw2"] / top8, trO_over_top8=s[f"{tag}.JO_tr"] / top8)
            if f"{tag}.tailspec_m" in s:
                row.update(tail_over_trJ=s[f"{tag}.tailspec_m"] / trj, trIP_over_trJ=s[f"{tag}.span_resid"] / trj)
            else:
                row.update(tail_over_trJ=0.0, trIP_over_trJ=None)
            ours_rk.append(row)
    cmp_rows, worst = [], 0.0
    for model in MODELS:
        for fr in (128, 64, 16):
            P = [r for r in rk if r["model"] == model and r["frac"] == fr]
            O = [r for r in ours_rk if r["model"] == model and r["frac"] == fr]
            for k in ("tail_over_trJ", "trIP_over_trJ", "trO_over_trJ", "Tmax_over_trJ", "RB_over_trJ", "Tmax_over_top8", "trO_over_top8"):
                sub = (lambda R: [r for r in R if r["m"] < D]) if k in ("tail_over_trJ", "trIP_over_trJ") else (lambda R: R)
                a, b = qq([r[k] for r in sub(P)], .5), qq([r[k] for r in sub(O)], .5)
                worst = max(worst, abs(a - b))
                cmp_rows.append(dict(pilot="rankm", model=model, frac=f"1/{fr}", stat=k, pilot_median=rnd(a), s22_median=rnd(b),
                                     abs_diff=rnd(abs(a - b), 8)))
        P = [r for r in dk if r["model"] == model]
        O = [r for r in ours_dk if r["model"] == model]
        for k in ("EH", "captured", "sinF", "yws", "JO2_over_gap", "ivbound", "trO_over_topE"):
            a, b = qq([r[k] for r in P], .5), qq([r[k] for r in O], .5)
            if k not in ("yws", "JO2_over_gap"):
                worst = max(worst, abs(a - b))
            cmp_rows.append(dict(pilot="dk", model=model, frac="1/128", stat=k, pilot_median=rnd(a), s22_median=rnd(b),
                                 abs_diff=rnd(abs(a - b), 8)))
    # per-window agreement (all pilot values that the S22 scalars reproduce)
    per_window = 0.0
    for p, o in zip(rk, ours_rk):
        for k in ("trO_over_trJ", "Tmax_over_trJ", "RB_over_trJ"):
            per_window = max(per_window, abs(p[k] - o[k]) / max(1.0, abs(p[k])))
        if o["trIP_over_trJ"] is not None:
            per_window = max(per_window, abs(p["trIP_over_trJ"] - o["trIP_over_trJ"]), abs(p["tail_over_trJ"] - o["tail_over_trJ"]))
    for p, o in zip(dk, ours_dk):
        for k in ("EH", "captured", "sinF", "ivbound"):
            per_window = max(per_window, abs(p[k] - o[k]))
    return dict(windows=len(order), metadata_mismatches=meta_bad, max_abs_median_diff=rnd(worst, 8),
                max_per_window_diff=rnd(per_window, 8), pass_tol_01=bool(meta_bad == 0 and worst <= 0.01),
                note="ratios compared on the pilots' own statistic (lower-order-statistic median; tail and span over "
                     "m < d windows, other rank-m ratios over all windows); yws and ||J_O||_2/gamma_8 medians are "
                     "in the 10s-100s and are compared but excluded from the +-.01 test",
                comparisons=cmp_rows)


# ----------------------------------------------------------------------------- tex
def fmt_q(d, nd=3, pct=False):
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.{nd}f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{nd}f}")
    return f"${f(d['q50'])}$ \\,[${f(d['q10'])}$, ${f(d['q90'])}$]"


def fmt_pct(x):
    return f"${100 * x:.1f}\\%$" if x >= 0.01 else f"${100 * x:.2f}\\%$"


def pair(a, b, unit=""):
    """'$a$ and $b$', or '$a$ in both models' when the printed values coincide."""
    return f"${a}{unit}$ in both models" if a == b else f"${a}{unit}$ and ${b}{unit}$"


def table_tex(A):
    t = {m: A["test"][m]["1/128"] for m in MODELS}
    rows = [
        ("Captured share $\\mathrm{tr}(B_{\\Hset}^\\top J B_{\\Hset})/\\sum_{k \\le 8} \\lambda_k$", lambda a: fmt_q(a["capture"])),
        ("$\\sum_{k \\le 8} \\lambda_k(J_{\\Hset})/\\sum_{k \\le 8} \\lambda_k$", lambda a: fmt_q(a["kyfan_data"])),
        ("Energy share $E_{\\Hset}$", lambda a: fmt_q(a["energy_share"])),
        ("$1 - \\sum_{k \\le 8} \\lambda_k(J_{\\mathcal{O}})/\\sum_{k \\le 8} \\lambda_k$", lambda a: fmt_q(a["kyfan_JO"])),
        ("$1 - \\min\\{8 \\lVert J_{\\mathcal{O}} \\rVert_2, \\mathrm{tr}\\, J_{\\mathcal{O}}\\}/\\sum_{k \\le 8} \\lambda_k$", lambda a: fmt_q(a["prop_lower_bound"])),
        ("\\quad windows where it is positive", lambda a: fmt_pct(a["frac_prop_lb_positive"])),
        ("$\\lVert J_{\\mathcal{O}} \\rVert_2/\\gamma_8$", lambda a: fmt_q(a["eta_over_gap"], nd=1)),
        ("\\quad windows where the sin-theta bound is below $\\sqrt{8}$", lambda a: fmt_pct(a["frac_yws_nonvacuous"])),
        ("Largest principal angle (degrees)", lambda a: fmt_q(a["max_angle_deg"], nd=1)),
        ("$\\lVert \\sin\\Theta \\rVert_F$", lambda a: fmt_q(a["sin_theta_F"], nd=2)),
    ]
    L = ["% S52:BEGIN tab_app_variance_capture (generated by code/round1/S52/s52_variance.py --apply-tex; edit the script, not this block)",
         "\\begin{table}[t]", "\\centering",
         "\\caption{\\textbf{\\Cref{prop:restricted} on the test split} at $m = N/128$ and $r = 8$: median [10th, 90th percentile] over "
         + f"{t['llama']['windows']:,} (Llama) and {t['qwen']['windows']:,} (Qwen) windows. ".replace(",", "{,}")
         + "The first five rows are the chain of \\cref{prop:restricted}, in order; it holds in every window.}",
         "\\label{tab:app_variance_capture}", "\\small", "\\begin{tabular}{lcc}", "\\toprule",
         "Quantity & Llama-3.2-3B & Qwen3-8B-Base \\\\", "\\midrule"]
    for name, f in rows:
        L.append(f"{name} & {f(t['llama'])} & {f(t['qwen'])} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "% S52:END tab_app_variance_capture"]
    return "\n".join(L) + "\n"


def pc(x, nd=1):
    return f"{100 * x:.{nd}f}"


def d3(x):
    return f"{x:.3f}".replace("0.", ".", 1)


def claims(A, S42):
    """Number-bearing snippets written into the tex, each computed from the JSON (checked by --check-tex)."""
    t = {m: A["test"][m]["1/128"] for m in MODELS}
    rl, rq = t["llama"]["rankm"], t["qwen"]["rankm"]
    n_all = sum(A[s][m][b]["windows"] for s in SPLITS for m in MODELS for b, _ in BUDGETS)
    pa = {m: S42["panel_a"][m] for m in MODELS}
    C = {
        "sec51.pointer_E": f"test medians ${d3(t['llama']['energy_share']['q50'])}$ and ${d3(t['qwen']['energy_share']['q50'])}$",
        "sec51.pointer_dk": f"only ${pc(t['llama']['frac_yws_nonvacuous'], 2)}\\%$ and ${pc(t['qwen']['frac_yws_nonvacuous'], 2)}\\%$ of test windows",
        "appA.windows": f"all {n_all:,} window-budget pairs".replace(",", "{,}"),
        "appA.capture": f"captured share of ${d3(t['llama']['capture']['q50'])}$ and ${d3(t['qwen']['capture']['q50'])}$",
        "appA.E": f"energy share of ${d3(t['llama']['energy_share']['q50'])}$ and ${d3(t['qwen']['energy_share']['q50'])}$",
        "appA.lb": f"last bound of ${d3(t['llama']['prop_lower_bound']['q50'])}$ and ${d3(t['qwen']['prop_lower_bound']['q50'])}$",
        "appA.slack2": f"second inequality (median ${d3(t['llama']['slack_steps']['cap_minus_dat']['q50'])}$ and ${d3(t['qwen']['slack_steps']['cap_minus_dat']['q50'])}$)",
        "appA.lb_pos": f"positive in ${pc(t['llama']['frac_prop_lb_positive'])}\\%$ and ${pc(t['qwen']['frac_prop_lb_positive'])}\\%$ of windows",
        "appA.dk_frac": f"in ${pc(t['llama']['frac_yws_nonvacuous'], 2)}\\%$ and ${pc(t['qwen']['frac_yws_nonvacuous'], 2)}\\%$ of test windows",
        "appA.dk_ratio": f"median ${t['llama']['eta_over_gap']['q50']:.0f}$ and ${t['qwen']['eta_over_gap']['q50']:.0f}$",
        "appA.gap": f"a median {pair(pc(t['llama']['gap8_rel']['q50'], 0), pc(t['qwen']['gap8_rel']['q50'], 0), chr(92) + '%')} of $\\lambda_8$".replace("$ in both models of $\\lambda_8$", "$ of $\\lambda_8$ in both models"),
        "appA.angles": f"median largest principal angle of ${t['llama']['max_angle_deg']['q50']:.1f}^\\circ$ and ${t['qwen']['max_angle_deg']['q50']:.1f}^\\circ$",
        "appA.sinF": f"$\\lVert \\sin\\Theta \\rVert_F$ of ${t['llama']['sin_theta_F']['q50']:.2f}$ and ${t['qwen']['sin_theta_F']['q50']:.2f}$",
        "appA.rankm_n": f"({rl['windows_m_lt_d']:,} of {t['llama']['windows']:,} and {rq['windows_m_lt_d']:,} of {t['qwen']['windows']:,} test windows)".replace(",", "{,}"),
        "appA.rankm_span": f"a median ${pc(rl['span_resid_over_trJ']['q50'])}\\%$ (Llama) and ${pc(rq['span_resid_over_trJ']['q50'])}\\%$ (Qwen) of $\\operatorname{{tr}} J$",
        "appA.rankm_tail": f"against ${pc(rl['tail_over_trJ']['q50'])}\\%$ and ${pc(rq['tail_over_trJ']['q50'])}\\%$ for the optimal rank-$m$ tail",
        "appA.rankm_TB": f"(median ratio {pair(f"{rl['TBw2_over_trJ']['q50']:.2f}", f"{rq['TBw2_over_trJ']['q50']:.2f}")}; below $\\operatorname{{tr}} J$ in only ${pc(rl['frac_TBw2_lt_trJ'], 0)}\\%$ and ${pc(rq['frac_TBw2_lt_trJ'], 0)}\\%$ of these windows)",
        "appA.rankm_trJO": f"$\\operatorname{{tr}} J_{{\\mathcal{{O}}}}$ is a median ${pc(rl['trJO_over_trJ']['q50'], 0)}\\%$ and ${pc(rq['trJO_over_trJ']['q50'], 0)}\\%$ of $\\operatorname{{tr}} J$",
        "appE.panel_a": (f"exceeds one in ${pc(1 - pa['llama']['eta_over_gap8']['frac_lt_1'], 0)}\\%$ (Llama) and "
                         f"${pc(1 - pa['qwen']['eta_over_gap8']['frac_lt_1'], 1)}\\%$ (Qwen) of test windows"),
        "appE.panel_a_rho": f"(Spearman $\\rho$ of ${d3(pa['llama']['spearman_y2_x']['rho'])[:3]}$ and ${d3(pa['qwen']['spearman_y2_x']['rho'])[:3]}$)",
    }
    return C


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--s22", default=os.path.join(REPO, "results/round1/S22/b6_subspace"))
    ap.add_argument("--s42", default=os.path.join(REPO, "results/round1/S42/theory_links/aggregate.json"))
    ap.add_argument("--pilot-dir", default=os.path.join(REPO, "results/round1/S52/pilot_ref"))
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S52"))
    ap.add_argument("--tex-dir", default=os.path.join(REPO, "tex"))
    ap.add_argument("--apply-tex", action="store_true")
    ap.add_argument("--check-tex", action="store_true")
    args = ap.parse_args()

    chk = Checks()
    A, test_rows = {}, {}
    for split in SPLITS:
        A[split] = {}
        for model in MODELS:
            rows = load_rows(args.s22, split, model)
            if split == "test":
                test_rows[model] = rows
            A[split][model] = {}
            for bname, tag in BUDGETS:
                Q = [window_quantities(r["scalars"], tag, chk) for r in rows]
                A[split][model][bname] = aggregate(Q)
    checks = chk.out()
    n_viol = sum(v["violations"] for v in checks.values())
    pilot = pilot_check(test_rows, args.pilot_dir)
    S42 = json.load(open(args.s42))
    C = claims(A, S42)
    res = dict(step="S52", script="code/round1/S52/s52_variance.py",
               inputs=dict(s22="results/round1/S22/b6_subspace/{dev,test}/{llama,qwen}/summary.jsonl",
                           s42="results/round1/S42/theory_links/aggregate.json (panel_a, cited in App E)",
                           pilots="results/round1/S52/pilot_ref/{rankm_pilot,dk_pilot}.json"),
               conventions=dict(r=8, d=D, tolerance=f"relative {TOL} (float64 scalars of S22)",
                                quantiles="numpy linear; q10/q50/q90 over windows",
                                rankm="ratios over windows with m < d unless prefixed all_windows_",
                                yws="2 min(sqrt(8)||J_O||_2, ||J_O||_F)/(lambda_8 - lambda_9); non-vacuous if < sqrt(8)"),
               checks=checks, n_violations=n_viol, pilot_check=pilot, aggregate=A, claims=C)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "s52_variance.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=False)
        f.write("\n")
    tab = table_tex(A)
    with open(os.path.join(args.out, "tab_app_variance_capture.tex"), "w", encoding="utf-8") as f:
        f.write(tab)
    write_md(res, os.path.join(args.out, "s52_variance.md"))
    print(f"checks: {sum(v['n'] for v in checks.values())} comparisons, {n_viol} violations")
    print(f"pilot: {pilot['windows']} windows, metadata mismatches {pilot['metadata_mismatches']}, "
          f"max |median diff| {pilot['max_abs_median_diff']}, max per-window diff {pilot['max_per_window_diff']} -> "
          f"{'PASS' if pilot['pass_tol_01'] else 'FAIL'}")
    rc = 0 if (n_viol == 0 and pilot["pass_tol_01"]) else 1
    if args.apply_tex:
        p = os.path.join(args.tex_dir, "appendix.tex")
        src = open(p, encoding="utf-8").read()
        pat = re.compile(r"% S52:BEGIN tab_app_variance_capture.*?% S52:END tab_app_variance_capture\n", re.S)
        if not pat.search(src):
            print("apply-tex: block markers not found in tex/appendix.tex"); return 1
        new = pat.sub(lambda _: tab, src)
        if new != src:
            open(p, "w", encoding="utf-8").write(new)
            print("apply-tex: table block rewritten")
        else:
            print("apply-tex: table block unchanged")
    if args.check_tex:
        texts = "".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(args.tex_dir, "*.tex"))))
        flat = re.sub(r"\s+", " ", texts)
        miss = [k for k, v in C.items() if re.sub(r"\s+", " ", v) not in flat]
        if tab not in open(os.path.join(args.tex_dir, "appendix.tex"), encoding="utf-8").read():
            miss.append("tab_app_variance_capture (block differs from generated table)")
        print(f"check-tex: {len(C) - len([m for m in miss if m in C])}/{len(C)} claims found" + (f"; missing {miss}" if miss else ""))
        if miss:
            rc = 1
    return rc


def write_md(res, path):
    A = res["aggregate"]
    L = ["# S52 variance-capture proposition: numbers", "",
         f"Generated by `{res['script']}` from `{res['inputs']['s22']}`. Tolerance {res['conventions']['tolerance']}.", "",
         "## Inequality checks (all windows, all budgets)", "", "| check | n | violations | max excess |", "|---|---|---|---|"]
    for k, v in res["checks"].items():
        L.append(f"| {k} | {v['n']} | {v['violations']} | {v['max_excess']:.3e} |")
    p = res["pilot_check"]
    L += ["", f"## Pilot reproduction ({p['windows']} windows)", "",
          f"metadata mismatches {p['metadata_mismatches']}; max |median diff| {p['max_abs_median_diff']}; "
          f"max per-window diff {p['max_per_window_diff']}; pass (+-.01): {p['pass_tol_01']}", "",
          "| pilot | model | budget | stat | pilot median | S22 median | abs diff |", "|---|---|---|---|---|---|---|"]
    for c in p["comparisons"]:
        L.append(f"| {c['pilot']} | {c['model']} | {c['frac']} | {c['stat']} | {c['pilot_median']} | {c['s22_median']} | {c['abs_diff']} |")
    keys = [("capture", "capture"), ("kyfan_data", "sum lam(J_H)/sum lam(J)"), ("energy_share", "E_H"),
            ("kyfan_JO", "1 - sum lam(J_O)/sum lam(J)"), ("prop_lower_bound", "1 - min(8 eta, trJ_O)/sum lam"),
            ("prop_lb_TBw2_form", "1 - T B_w^2/sum lam"), ("slack_cap_minus_E", "capture - E_H"),
            ("self_capture", "self-centred capture"), ("self_energy_share", "self-centred E"),
            ("eta_over_gap", "||J_O||_2/gamma_8"), ("yws_bound", "YWS bound"), ("gap8_rel", "gamma_8/lambda_8"),
            ("max_angle_deg", "max angle (deg)"), ("sin_theta_2", "||sin Theta||_2"), ("sin_theta_F", "||sin Theta||_F")]
    fracs = ["frac_prop_lb_positive", "frac_lb_trJO_positive", "frac_lb_eta_positive", "frac_lb_TBw2_positive",
             "frac_E_ge_half", "frac_yws_nonvacuous", "frac_eta_over_gap_lt1", "frac_2eta_over_gap_lt1", "frac_max_angle_lt30"]
    for split in SPLITS:
        L += ["", f"## Proposition, Davis-Kahan and angles: {split} (q10 / q50 / q90)", "",
              "| quantity | " + " | ".join(f"{m} {b}" for m in MODELS for b, _ in BUDGETS) + " |",
              "|---|" + "---|" * (len(MODELS) * len(BUDGETS))]
        for k, name in keys:
            cells = []
            for m in MODELS:
                for b, _ in BUDGETS:
                    q = A[split][m][b][k]
                    cells.append(f"{q['q10']:.4g} / {q['q50']:.4g} / {q['q90']:.4g}")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        for k in ("one_minus_cap", "cap_minus_dat", "dat_minus_E", "E_minus_kfo", "kfo_minus_lb"):
            L.append(f"| slack {k} | " + " | ".join(
                "{q10:.4g} / {q50:.4g} / {q90:.4g}".format(**A[split][m][b]["slack_steps"][k]) for m in MODELS for b, _ in BUDGETS) + " |")
        L.append("| frac_cap_minus_dat_largest | " + " | ".join(str(A[split][m][b]["slack_steps"]["frac_cap_minus_dat_largest"]) for m in MODELS for b, _ in BUDGETS) + " |")
        for k in fracs + ["windows"]:
            L.append(f"| {k} | " + " | ".join(str(A[split][m][b][k]) for m in MODELS for b, _ in BUDGETS) + " |")
        L += ["", f"### Rank-m remark: {split} (windows with m < d; q10 / q50 / q90)", "",
              "| quantity | " + " | ".join(f"{m} {b}" for m in MODELS for b, _ in BUDGETS) + " |",
              "|---|" + "---|" * (len(MODELS) * len(BUDGETS))]
        for k in ("tail_over_trJ", "span_resid_over_trJ", "trJO_over_trJ", "TBw2_over_trJ", "RB_over_trJ", "all_windows_TBw2_over_trJ"):
            cells = []
            for m in MODELS:
                for b, _ in BUDGETS:
                    q = A[split][m][b]["rankm"][k]
                    cells.append("-" if q is None else f"{q['q10']:.4g} / {q['q50']:.4g} / {q['q90']:.4g}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        for k in ("windows_m_lt_d", "frac_TBw2_lt_trJ", "frac_lb_trJO_positive", "frac_lb_TBw2_positive", "all_windows_frac_TBw2_lt_trJ"):
            L.append(f"| {k} | " + " | ".join(str(A[split][m][b]["rankm"][k]) for m in MODELS for b, _ in BUDGETS) + " |")
    L += ["", "## Claims written into the tex", ""]
    for k, v in res["claims"].items():
        L.append(f"- `{k}`: {v}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
