#!/usr/bin/env python3
"""S59 (round-1 plan): numbers, wording rules and generated LaTeX for the theory appendix.

Lands the results of S10 (development split: full-mass correlations, the two terms of Prop. 1),
S23 (test split: bound tightness, full-mass correlations, Prop. 1 terms, calibration of the Gaussian
amplification estimate, lambda rate) and S42 (fig_app_theory_links, panels (b) and (c)) in tex/appendix.tex:

  app_bounds_tightness  end of app:bounds (after the S43 'centering_last' block): tightness of
                        eq:cs-bound, prop:normbound, eq:normbound-vmax, eq:mass-tanh; prop:bounded non-vacuous share
  app_e1_terms          App. E.1, after '...raise the error of an individual row.': ||a_i||, ||b_i||, their cosine
                        (dev, S10 direct float64 values) and the test values (S23)
  app_e2_fullmass       App. E.2, after the dev correlations: the same correlations with the full causal mass
  app_e2_calibration    App. E.2, after '...measures ranking, not calibration.': calibration, tertiles, lambda rate
  app_theory_links      new App. E subsection with fig_app_theory_links and the text for panels (b) and (c)
                        (panel (a) text belongs to plan step S52)

Every wording choice follows the thresholds of the S59 specification (reviews/round1_steps.md, S59 with its
review2 amendments) and is decided in code from the numbers, so a change in an upstream JSON changes the text.
The mechanism.tex rule (S59 method 4) is only checked: the sentence changes only if the window-level
Spearman(A, A_hat) is below .5 in both models.

Every generated block sits between '% S59:BEGIN <name>' and '% S59:END <name>' lines in tex/appendix.tex.
  default        write results/round1/S59/{s59_numbers.json, tex/<name>.tex}
  --apply-tex    also replace the text between the markers by the generated blocks
  --check-tex    per block: identical -> PASS; reworded by a later step but every number in it is one that the
                 generator produces -> WARN; any other number -> FAIL; markers missing -> WARN. Also checks the
                 mechanism.tex sentence against the S59 method-4 rule.

Inputs (read only): results/round1/S10/{fullmass_corr_dev,prop1_terms_dev}.json,
results/round1/S23/theory_diag/{aggregate,lambda_rate}.json, results/round1/S42/theory_links/{aggregate,figdata}.json.
Run from anywhere:  python3 code/round1/S59/s59_numbers.py [--out DIR] [--apply-tex | --check-tex]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MODELS = ("llama", "qwen")
SRC = {
    "S10_fm": "results/round1/S10/fullmass_corr_dev.json",
    "S10_p1": "results/round1/S10/prop1_terms_dev.json",
    "S23": "results/round1/S23/theory_diag/aggregate.json",
    "S23_lam": "results/round1/S23/theory_diag/lambda_rate.json",
    "S42": "results/round1/S42/theory_links/aggregate.json",
    "S42_fig": "results/round1/S42/theory_links/figdata.json",
}
F128, F64, F16 = "f0.007812", "f0.015625", "f0.062500"


# ----------------------------------------------------------------------------- formatting
def _strip0(s):
    return s.replace("-0.", "-.").replace("+0.", "+.") if s.startswith(("-", "+")) else (s[1:] if s.startswith("0.") else s)


def f2(x):
    return _strip0(f"{x:.2f}")


def f3(x):
    return _strip0(f"{x:.3f}")


def f4(x):
    return _strip0(f"{x:.4f}")


def r1(x):
    return f"{x:.1f}"


def r0(x):
    return f"{x:.0f}"


def pct1(frac):
    return f"{100 * frac:.1f}"


def pct2(frac):
    return f"{100 * frac:.2f}"


def intc(n):
    s = f"{int(n):,}"
    return s.replace(",", "{,}")


def g1(x):
    """values of mixed size: 3 decimals below 1 (leading zero dropped), 2 decimals from 1 on"""
    return f3(x) if abs(x) < 1 else f"{x:.2f}"


# ----------------------------------------------------------------------------- sources
class Src:
    def __init__(self):
        self.d = {}
        for k, rel in SRC.items():
            with open(os.path.join(REPO, rel)) as f:
                self.d[k] = json.load(f)
        self.nums = {}

    def get(self, src, path):
        o = self.d[src]
        for p in path:
            o = o[p]
        return o

    def V(self, key, src, path, fmt, transform=None):
        """register one number: value from SRC[src] at path (list), optional transform, formatted text"""
        raw = self.get(src, path)
        val = transform(raw) if transform else raw
        txt = fmt(val)
        if key in self.nums and self.nums[key]["text"] != txt:
            raise SystemExit(f"number {key} registered twice with different text")
        self.nums[key] = dict(value=val, text=txt, source=SRC[src], path="/".join(str(p) for p in path))
        return txt


def pair(a, b):
    return f"${a}$ and ${b}$"


# ----------------------------------------------------------------------------- decisions (spec thresholds)
def tier(median_ratios):
    """S59 method 1: <=3, 3-10, >=10 by the median ratio; both models must fall in the same tier"""
    t = ["le3" if r <= 3 else ("ge10" if r >= 10 else "3to10") for r in median_ratios]
    if len(set(t)) != 1:
        raise SystemExit(f"models fall in different tiers {t}; the spec gives no rule for that case")
    return t[0]


# ----------------------------------------------------------------------------- blocks
def app_bounds_tightness(s, dec):
    B = lambda m, f: ["bounds", m, f]  # noqa: E731
    ratio = lambda m, f, k, q: B(m, f) + ["ratio_bound_over_actual", k, q]  # noqa: E731
    nb = "prop:normbound[kbar]"
    nv = "eq:normbound-vmax[kbar]"
    cs = "eq:cs-bound"
    mt = "eq:mass-tanh[kbar]"
    pc = "prop:bounded(c)[kbar]"
    med = {m: s.get("S23", ratio(m, F128, nb, "q50")) for m in MODELS}
    t_nb = tier([med[m] for m in MODELS])
    t_nv = tier([s.get("S23", ratio(m, F128, nv, "q50")) for m in MODELS])
    dec["prop_normbound_tier"] = t_nb
    dec["eq_normbound_vmax_tier"] = t_nv
    # zero violations of every bound, both centres, three budgets (S23 acceptance (2)/(6))
    nviol = 0
    for m in MODELS:
        for f in (F128, F64, F16):
            for k, v in s.get("S23", B(m, f) + ["violations"]).items():
                nviol += int(v.get("n_violations", v.get("n_gt_tol", 0)))
    dec["bound_violations_total"] = nviol
    if nviol:
        raise SystemExit("S23 reports bound violations; the appendix text assumes none (spec: implementation error)")

    def iqr(m, f, k, tag):
        return "$[%s, %s]$" % (s.V(f"{tag}.{m}.{f}.q25", "S23", ratio(m, f, k, "q25"), r1),
                               s.V(f"{tag}.{m}.{f}.q75", "S23", ratio(m, f, k, "q75"), r1))

    nb128 = [s.V(f"normbound.{m}.{F128}.q50", "S23", ratio(m, F128, nb, "q50"), r1) for m in MODELS]
    nb16 = [s.V(f"normbound.{m}.{F16}.q50", "S23", ratio(m, F16, nb, "q50"), r1) for m in MODELS]
    iq128 = [iqr(m, F128, nb, "normbound") for m in MODELS]
    iq16 = [iqr(m, F16, nb, "normbound") for m in MODELS]
    rho_nb = [s.V(f"normbound.{m}.{F128}.spearman", "S23", B(m, F128) + ["spearman_bound_actual", nb], f2) for m in MODELS]
    lead = (f"On the test split the bound of \\cref{{prop:normbound}} exceeds the actual error by a median factor of "
            f"${nb128[0]}$ on Llama and ${nb128[1]}$ on Qwen at $m = N/128$ (interquartile ranges {iq128[0]} and "
            f"{iq128[1]}) and of {pair(*nb16)} at $m = N/16$ ({iq16[0]} and {iq16[1]}).")
    if t_nb == "ge10":
        nb_sent = ("The bound is loose on our data; it identifies the remainder mass as the scale of the error "
                   "rather than its size. It still orders rows by error (Spearman $\\rho$ of "
                   f"{pair(*rho_nb)} at $m = N/128$), and its ratio to the error grows with "
                   "$\\chi^2(P_{i,\\mathcal{O}} \\,\\Vert\\, \\hat{q})$ (\\cref{app:theory_links}).")
    elif t_nb == "3to10":
        nb_sent = (f"It ranks rows by error (Spearman $\\rho = {rho_nb[0]}$ and ${rho_nb[1]}$) but overstates the "
                   "error itself.")
    else:
        nb_sent = "The bound is thus within a small factor of the actual error for the median row."
    cs_ = [s.V(f"csbound.{m}.{F128}.q50", "S23", ratio(m, F128, cs, "q50"), r1) for m in MODELS]
    cs_sent = (f"\\Cref{{eq:cs-bound}} alone exceeds $\\lVert \\mu_i - \\hat{{\\mu}} \\rVert_2$ by a median factor of "
               f"{pair(*cs_)} at $m = N/128$.")
    nv128 = [s.V(f"normbound_vmax.{m}.{F128}.q50", "S23", ratio(m, F128, nv, "q50"), r1) for m in MODELS]
    nv16 = [s.V(f"normbound_vmax.{m}.{F16}.q50", "S23", ratio(m, F16, nv, "q50"), r1) for m in MODELS]
    if t_nv == "ge10":
        nv_sent = (f"\\Cref{{eq:normbound-vmax}} is loose on our data as well (median ratio {pair(*nv128)} at "
                   f"$m = N/128$, {pair(*nv16)} at $m = N/16$): its mass term "
                   "$2\\tanh(\\lvert \\delta_i \\rvert/4)$ takes the worst case over $\\pi_i$, so, like "
                   "\\cref{prop:normbound}, it identifies the scale of the error rather than its size.")
    elif t_nv == "3to10":
        nv_sent = (f"\\Cref{{eq:normbound-vmax}} exceeds the actual error by a median factor of {pair(*nv128)} at "
                   "$m = N/128$; it ranks rows by error but overstates the error itself.")
    else:
        nv_sent = (f"\\Cref{{eq:normbound-vmax}} is within a factor of {pair(*nv128)} of the actual error for the "
                   "median row at $m = N/128$.")
    mt128 = [s.V(f"mass_tanh.{m}.{F128}.q50", "S23", ratio(m, F128, mt, "q50"), r1) for m in MODELS]
    mt16 = [s.V(f"mass_tanh.{m}.{F16}.q50", "S23", ratio(m, F16, mt, "q50"), r1) for m in MODELS]
    mt_sent = (f"\\Cref{{eq:mass-tanh}} exceeds $\\lvert \\hat{{\\pi}}_i - \\pi_i \\rvert$ by a median factor of "
               f"{pair(*mt128)} at $m = N/128$ and {pair(*mt16)} at $m = N/16$ (over the rows with "
               "$\\lvert \\hat{\\pi}_i - \\pi_i \\rvert > 10^{-6}$) and is attained only where "
               "$\\mathrm{logit}(\\pi_i) = \\delta_i/2$.")
    # prop:bounded non-vacuous share (bound of (c) below ||o_i||)
    cnt = {}
    for m in MODELS:
        for f in (F128, F16):
            rows = s.get("S23", B(m, f) + ["rows"])
            fr = s.get("S23", B(m, f) + ["nonvacuous_fraction", pc, "lt_onorm"])
            n = fr * rows
            if abs(n - round(n)) > 1e-6:
                raise SystemExit("non-vacuous row count is not an integer")
            cnt[(m, f)] = int(round(n))
            s.nums[f"bounded_c.{m}.{f}.nonvacuous_rows"] = dict(
                value=cnt[(m, f)], text=str(cnt[(m, f)]), source=SRC["S23"],
                path="/".join(B(m, f) + ["nonvacuous_fraction", pc, "lt_onorm"]) + " * rows")
            s.nums[f"bounded_c.{m}.{f}.rows"] = dict(value=rows, text=intc(rows), source=SRC["S23"],
                                                     path="/".join(B(m, f) + ["rows"]))
    frac_max = max(s.get("S23", B(m, F128) + ["nonvacuous_fraction", pc, "lt_onorm"]) for m in MODELS)
    dec["prop_bounded_nonvacuous_max_frac_1_128"] = frac_max
    dec["prop_bounded_qualitative"] = frac_max < 0.10
    eps = [s.V(f"eps.{m}.{F128}.q50", "S23", B(m, F128) + ["eps", "q50"], r1) for m in MODELS]

    def rows_txt(m, f):
        c = cnt[(m, f)]
        return "none" if c == 0 else f"${intc(c)}$"

    pc_sent = ("\\Cref{prop:bounded} is non-vacuous, that is, the bound of its part (c) is below "
               f"$\\lVert o_i \\rVert_2$, on {rows_txt('llama', F128)} of the "
               f"${intc(s.get('S23', B('llama', F128) + ['rows']))}$ Llama rows and on "
               f"{rows_txt('qwen', F128)} of the ${intc(s.get('S23', B('qwen', F128) + ['rows']))}$ Qwen rows at "
               f"$m = N/128$ (${cnt[('llama', F16)]}$ and ${cnt[('qwen', F16)]}$ rows at $m = N/16$); the median "
               f"$\\varepsilon_i$ is {pair(*eps)} because $\\varepsilon_i$ is a worst case over the whole remainder.")
    if dec["prop_bounded_qualitative"]:
        pc_sent += (" We therefore read \\cref{prop:bounded} only as a sufficient condition: it names the quantities "
                    "that control each term but does not account for the accuracy that the zero-order remainder "
                    "reaches on our data.")
    head = ("\\paragraph{How tight the bounds are.} We evaluated the bounds of this appendix in float64 on all 5120 "
            "test windows, on the rows after the first of each block, with the full-history center and at "
            "$m = N/128$, $N/64$ and $N/16$; none is violated on any row (tolerance $10^{-6}$).")
    return " ".join([head, lead, nb_sent, cs_sent, nv_sent, mt_sent, pc_sent])


def app_e1_terms(s, dec):
    P = lambda m, f: ["results", f"{m}.{f}"]  # noqa: E731
    T = lambda m: ["prop1_terms", m, F128]  # noqa: E731
    a_d = [s.V(f"dev.mean_a.{m}", "S10_p1", P(m, F128) + ["table_means", "a_direct64_all"], f4) for m in MODELS]
    b_d = [s.V(f"dev.mean_b.{m}", "S10_p1", P(m, F128) + ["table_means", "b_direct64_all"], f4) for m in MODELS]
    tab = [s.get("S10_p1", P(m, F128) + ["table_means", "table_oracle_mass"]) for m in MODELS]
    dec["dev_mean_a_equals_tab_oracle_mass_4dp"] = all(f4(float(t)) == a for t, a in zip(tab, a_d))
    c_d = [s.V(f"dev.cos_median.{m}", "S10_p1", P(m, F128) + ["cos_direct64_all_rows", "median_cos"], f3)
           for m in MODELS]
    n_d = [s.V(f"dev.cos_neg.{m}", "S10_p1", P(m, F128) + ["cos_direct64_all_rows", "frac_cos_neg"], pct1)
           for m in MODELS]
    o_d = [s.V(f"dev.oracle_mass_raises.{m}", "S10_p1", P(m, F128) + ["oracle_mass_raises_error_direct64"], pct1)
           for m in MODELS]
    a_t = [s.V(f"test.mean_a.{m}", "S23", T(m) + ["mean_a_table"], f4) for m in MODELS]
    b_t = [s.V(f"test.mean_b.{m}", "S23", T(m) + ["kbar", "mean_b_table"], f4) for m in MODELS]
    c_t = [s.V(f"test.cos_median.{m}", "S23", T(m) + ["kbar", "cos", "median"], f3) for m in MODELS]
    n_t = [s.V(f"test.cos_neg.{m}", "S23", T(m) + ["kbar", "cos", "frac_neg"], pct1) for m in MODELS]
    o_t = [s.V(f"test.oracle_mass_raises.{m}", "S23", T(m) + ["kbar", "oracle_mass_raises_error"], pct1)
           for m in MODELS]
    # the zero-order and oracle-mass errors, to check 'lowers the mean error' on both splits
    dev_lowers = all(s.get("S10_p1", P(m, F128) + ["table_means", "a_direct64_all"])
                     < s.get("S10_p1", P(m, F128) + ["table_means", "e"]) for m in MODELS)
    test_lowers = all(s.get("S23", T(m) + ["mean_oracle_mass_table"]) < s.get("S23", T(m) + ["kbar", "mean_err_table"])
                      for m in MODELS)
    dec["oracle_mass_lowers_mean_error_dev_test"] = dev_lowers and test_lowers
    ident = max(s.get("S23", T(m) + ["identity_oracle_mass", "max_abs"]) for m in MODELS)
    dec["test_oracle_mass_err_equals_norm_a_maxdiff"] = ident
    cos_dev = [s.get("S10_p1", P(m, F128) + ["cos_direct64_all_rows", "median_cos"]) for m in MODELS]
    cos_test = [s.get("S23", T(m) + ["kbar", "cos", "median"]) for m in MODELS]
    same_sign = all((x < 0) == (y < 0) for x, y in zip(cos_dev, cos_test))
    dec["cos_same_sign_dev_test"] = same_sign
    raise_dev = [s.get("S10_p1", P(m, F128) + ["oracle_mass_raises_error_direct64"]) for m in MODELS]
    if all(c > 0 for c in cos_dev):
        direction = "and mostly reinforce each other"
    else:
        direction = "and often point in partly opposite directions"
    raises = (f", so supplying the true mass raises the error on ${o_d[0]}\\%$ and ${o_d[1]}\\%$ of rows even though "
              "it lowers the mean error") if min(raise_dev) >= 0.05 and dev_lowers else ""
    dev_part = (f"On the development split at $m = N/128$ the two terms are of similar size, with mean "
                f"$\\lVert a_i \\rVert_2/V_{{\\max}}$ of ${a_d[0]}$ (Llama) and ${a_d[1]}$ (Qwen), which is the "
                "oracle-mass column of \\cref{tab:app_counterfactuals}, against mean "
                f"$\\lVert b_i \\rVert_2/V_{{\\max}}$ of {pair(*b_d)}, {direction}: over the rows after the first of "
                f"each block their cosine has median {pair(*c_d)} and is negative on ${n_d[0]}\\%$ and "
                f"${n_d[1]}\\%$ of rows{raises}")
    test_vals = (f"${a_t[0]}$ and ${a_t[1]}$ against ${b_t[0]}$ and ${b_t[1]}$, with median cosine {pair(*c_t)}, "
                 f"negative on ${n_t[0]}\\%$ and ${n_t[1]}\\%$ of rows, and the true mass raises the error on "
                 f"${o_t[0]}\\%$ and ${o_t[1]}\\%$ of rows")
    if same_sign:
        txt = dev_part + "; on the test split the corresponding values are " + test_vals + "."
    else:
        dev_part = dev_part.replace(", " + direction, "")
        txt = dev_part + ". On the test split the corresponding values are " + test_vals + "."
    txt += " Both terms are computed directly in float64 from the captured queries, keys and values."
    return txt


def app_e2_fullmass(s, dec):
    R = lambda m, f: ["results", f"{m}.{f}"]  # noqa: E731
    Q = lambda m, f: ["fullmass_corr_test", m, f]  # noqa: E731
    dev_full128 = [s.V(f"dev.rho_full.{m}.{F128}", "S10_fm", R(m, F128) + ["rho_full"], f3) for m in MODELS]
    dev_full16 = [s.V(f"dev.rho_full.{m}.{F16}", "S10_fm", R(m, F16) + ["rho_full"], f3) for m in MODELS]
    t_h128 = [s.V(f"test.rho_hist.{m}.{F128}", "S23", Q(m, F128) + ["rho_hist_b4"], f3) for m in MODELS]
    t_h16 = [s.V(f"test.rho_hist.{m}.{F16}", "S23", Q(m, F16) + ["rho_hist_b4"], f3) for m in MODELS]
    t_f128 = [s.V(f"test.rho_full.{m}.{F128}", "S23", Q(m, F128) + ["rho_full"], f3) for m in MODELS]
    t_f16 = [s.V(f"test.rho_full.{m}.{F16}", "S23", Q(m, F16) + ["rho_full"], f3) for m in MODELS]
    # the history-conditional dev values already in the text (.867/.736, .892/.779) must be S10's rho_hist
    dev_h = {(m, f): s.get("S10_fm", R(m, f) + ["rho_hist_b2"]) for m in MODELS for f in (F128, F64, F16)}
    dec["dev_hist_in_text"] = {f"{m}.{f}": f3(v) for (m, f), v in dev_h.items()}
    diffs = [abs(s.get("S10_fm", R(m, f) + ["rho_hist_b2"]) - s.get("S10_fm", R(m, f) + ["rho_full"]))
             for m in MODELS for f in (F128, F64, F16)]
    diffs += [abs(s.get("S23", Q(m, f) + ["rho_hist_b4"]) - s.get("S23", Q(m, f) + ["rho_full"]))
              for m in MODELS for f in (F128, F64, F16)]
    dec["fullmass_max_abs_diff"] = max(diffs)
    close = max(diffs) <= 0.03
    dec["fullmass_within_03"] = close
    txt = ("Ranking windows instead by the mean over the rows of $\\log \\pi_i$, with the full causal mass "
           "$\\pi_i = h_i\\, \\pi_i^{\\mathrm{hist}}$ of \\cref{eq:amp-full} in place of the history-conditional "
           f"share, gives {pair(*dev_full128)} at $m=N/128$ and {pair(*dev_full16)} at $m=N/16$; on the test split "
           f"the history-conditional share gives {pair(*t_h128)} at $m=N/128$ (\\cref{{sec:mechanism}}) and "
           f"{pair(*t_h16)} at $m=N/16$, and the full mass {pair(*t_f128)} and {pair(*t_f16)}.")
    if not close:
        hi_hist = sum(diffs) > 0
        txt += (" The ordering of window errors follows the "
                + ("history-conditional share" if hi_hist else "full mass") + " more closely.")
    return txt


def app_e2_calibration(s, dec):
    G = lambda m: ["gauss_calibration", m, F128]  # noqa: E731
    slope = [s.V(f"calib.row_slope.{m}", "S23", G(m) + ["ols_row", "slope"], f3) for m in MODELS]
    ci = ["$[%s, %s]$" % (s.V(f"calib.row_slope_lo.{m}", "S23", G(m) + ["ols_row", "slope_ci95", 0], f3),
                          s.V(f"calib.row_slope_hi.{m}", "S23", G(m) + ["ols_row", "slope_ci95", 1], f3))
          for m in MODELS]
    d = [s.V(f"calib.abs_err_median.{m}", "S23", G(m) + ["row", "abs_err", "median"], f3) for m in MODELS]
    y = [s.V(f"calib.abs_A_median.{m}", "S23", G(m) + ["row", "abs_A", "median"], f3) for m in MODELS]
    p = [s.V(f"calib.frac_err_gt_absA.{m}", "S23", G(m) + ["row", "frac_err_gt_absA"], pct1) for m in MODELS]
    ci_has1 = [s.get("S23", G(m) + ["ols_row", "slope_ci_contains_1"]) for m in MODELS]
    pfrac = [s.get("S23", G(m) + ["row", "frac_err_gt_absA"]) for m in MODELS]
    calibrated = all(ci_has1) and max(pfrac) < 0.10
    dec["gauss_roughly_calibrated"] = calibrated
    if calibrated:
        first = f"The estimate is roughly calibrated (slope {pair(*slope)})."
    else:
        first = "The estimate is not calibrated."
    second = (f"Over test rows at $m = N/128$, excluding the block-first row, the least-squares slope of $A_i$ on "
              f"$\\hat{{A}}_i$ is {pair(*slope)} (95\\% intervals {ci[0]} and {ci[1]}), where a calibrated estimate "
              f"would give 1; the median of $\\lvert A_i - \\hat{{A}}_i \\rvert$ is {pair(*d)} against a median "
              f"$\\lvert A_i \\rvert$ of {pair(*y)}, and the error exceeds $\\lvert A_i \\rvert$ itself on "
              f"${p[0]}\\%$ and ${p[1]}\\%$ of rows.")
    # tertile bins: monotone in both models? strongest = largest min over models of Spearman(variable, error)
    names = {"abs_dkappa3": "the gap between the third cumulants",
             "maxabs_x": "the largest omitted interaction",
             "unorm": "the query displacement"}
    sym = {"abs_dkappa3": "$\\lvert \\kappa_{3,\\mathcal{O}} - \\kappa_3 \\rvert$",
           "maxabs_x": "$\\max_{j \\in \\mathcal{O}} \\lvert x_{ij} \\rvert$",
           "unorm": "$\\lVert u_i \\rVert_2$"}
    mono = {k: all(s.get("S23", G(m) + ["bins", k, "monotone_increasing"]) for m in MODELS) for k in names}
    dec["tertile_monotone_both_models"] = mono
    strength = {k: min(s.get("S23", G(m) + ["bins", k, "spearman_var_err"]) for m in MODELS) for k in names}
    dec["tertile_strength_min_spearman"] = strength
    cands = [k for k in names if mono[k]]
    if not cands:
        third = ("The error does not grow monotonically with $\\lVert u_i \\rVert_2$, "
                 "$\\max_{j \\in \\mathcal{O}} \\lvert x_{ij} \\rvert$ or the third-cumulant gap.")
        foot = ""
        dec["tertile_reported"] = None
    else:
        best = max(cands, key=lambda k: strength[k])
        dec["tertile_reported"] = best
        lo = [s.V(f"calib.tertile.{best}.low.{m}", "S23", G(m) + ["bins", best, "median_err", 0], g1) for m in MODELS]
        hi = [s.V(f"calib.tertile.{best}.high.{m}", "S23", G(m) + ["bins", best, "median_err", 2], g1) for m in MODELS]
        third = (f"The error grows with {names[best]}: its median is {pair(*lo)} in the lowest and {pair(*hi)} in "
                 f"the highest tertile of {sym[best]}.")
        parts = []
        for k in names:
            if k == best:
                continue
            vals = {m: [s.V(f"calib.tertile.{k}.t{t}.{m}", "S23", G(m) + ["bins", k, "median_err", t], g1)
                        for t in range(3)] for m in MODELS}
            mk = {m: s.get("S23", G(m) + ["bins", k, "monotone_increasing"]) for m in MODELS}
            if all(mk.values()):
                parts.append(f"across the tertiles of {sym[k]} the median error rises from "
                             f"{pair(vals['llama'][0], vals['qwen'][0])} to {pair(vals['llama'][2], vals['qwen'][2])}")
            else:
                up = [m for m in MODELS if mk[m]]
                dn = [m for m in MODELS if not mk[m]]
                nm = {"llama": "Llama", "qwen": "Qwen"}
                seg = f"across those of {sym[k]} it "
                if up:
                    seg += "rises from " + " and ".join(f"${vals[m][0]}$ to ${vals[m][2]}$ on {nm[m]}" for m in up)
                    seg += " but "
                seg += "is not monotone on " + " and ".join(
                    f"{nm[m]} (${vals[m][0]}$, ${vals[m][1]}$, ${vals[m][2]}$)" for m in dn)
                parts.append(seg)
        foot = "\\footnote{" + "; ".join(parts)[0].upper() + "; ".join(parts)[1:] + ".}"
    # lambda rate (S23 (iv)); the sentence is dropped if s < 2.7 (spec)
    Lm = lambda m: ["budgets", F128, m]  # noqa: E731
    sl = [s.get("S23_lam", Lm(m) + ["slope_A", "median"]) for m in MODELS]
    dec["lambda_slope_ge_2p7"] = min(sl) >= 2.7
    per_model = s.get("S23_lam", ["per_model"])
    lam = ""
    if dec["lambda_slope_ge_2p7"]:
        st = [s.V(f"lambda.slope_A.{m}", "S23_lam", Lm(m) + ["slope_A", "median"], f2) for m in MODELS]
        s.nums["lambda.windows_per_model"] = dict(value=per_model, text=str(per_model), source=SRC["S23_lam"],
                                                  path="per_model")
        lam = (f"For displacements scaled by $\\lambda \\le 1/4$ it falls as $\\lambda^{{s}}$ with $s = {st[0]}$ and "
               f"${st[1]}$, as the cumulant expansion predicts (median over the rows of ${per_model}$ test windows "
               "per model, stratified by layer and effective sample size).")
    # negative branch of S23 (8): Y < .5 or Z > .5 -> not in the asymptotic range
    Z_sample = [s.get("S23_lam", ["acceptance_8", m, "Z"]) for m in MODELS]
    Y_share = [s.get("S23_lam", ["acceptance_8", m, "Y"]) for m in MODELS]
    neg = any(z > 0.5 for z in Z_sample) or any(yv < 0.5 for yv in Y_share)
    dec["lambda_negative_branch"] = neg
    if neg:
        rA_txt = s.V("lambda.r_A_median.llama", "S23_lam", Lm("llama") + ["r_A", "median"], f2)
        rA_txt_q = s.V("lambda.r_A_median.qwen", "S23_lam", Lm("qwen") + ["r_A", "median"], f2)
        ra = (f"${rA_txt}$ in both models" if rA_txt == rA_txt_q else f"${rA_txt}$ and ${rA_txt_q}$")
        res = [s.V(f"lambda.resid_after_k3.{m}", "S23_lam", Lm(m) + ["residual_after_third_order", "median"], f2)
               for m in MODELS]
        worse = [s.V(f"lambda.k3_enlarges.{m}", "S23_lam", Lm(m) + ["residual_after_third_order", "frac_below_1"],
                     pct1, transform=lambda v: 1.0 - v) for m in MODELS]
        zz = [s.V(f"calib.r_mu_all_rows.{m}", "S23", G(m) + ["value_first_order", "r_mu_all_rows", "q50"], f2)
              for m in MODELS]
        lam += (" At the displacements that occur in our data, however, the expansion is not in its asymptotic "
                "range: the third-cumulant term $(\\kappa_{3,\\mathcal{O}} - \\kappa_3)/6$ is of the size of the "
                f"error (median ratio of the error to it {ra}), but adding it to $\\hat{{A}}_i$ leaves a median "
                f"{pair(*res)} of the error and enlarges it on ${worse[0]}\\%$ and ${worse[1]}\\%$ of the same rows; "
                "and over all test rows the first-order value term $\\mathrm{Cov}_{\\hat{q}}(v_j, w_j)\\, u_i$ of "
                f"\\cref{{app:bounds}} leaves a median fraction {pair(*zz)} of "
                "$\\lVert \\mu_i - \\hat{\\mu} \\rVert_2$ unexplained. The Gaussian estimate should therefore be read "
                "as a ranking device rather than an approximation with a controlled error.")
    tail = " \\Cref{fig:app_theory_links}(c) shows $A_i$ against $\\hat{A}_i$."
    return " ".join([first, second, third + foot, lam]).replace("  ", " ") + tail


CAPTION = (
    "\\caption{\\textbf{Bounds and estimates against measured values (test split, rows after the first of each "
    "block).} (a) Davis--Kahan ratio $\\lVert J - J_{\\Hset} \\rVert_2/\\gamma_8$ at $m = N/128$ against "
    "$\\lVert \\sin\\Theta \\rVert_2$ between the top-8 subspaces of $J$ and $J_{\\Hset}$ (dashed: the sin-theta "
    "reference $\\min(1, \\cdot)$), and against the extra diagnostic error of the restricted basis over the "
    "full-history basis; one point per window, colored by relative layer depth. (b) Actual error of the zero-order "
    "remainder against the bound of \\cref{prop:normbound}, per row, at $m = N/128$ and $N/16$; color is the median "
    "percentile of $\\chi^2(P_{i,\\mathcal{O}} \\,\\Vert\\, \\hat{q})$ in each hexagon; dotted: equality; "
    "dash-dotted: the median ratio. (c) Left: log-odds distortion $\\delta_i$ against its Gaussian estimate "
    "$\\hat{\\delta}_i$ per row, with decile medians for the Gaussian (solid) and the linear (dashed) estimate. "
    "Right: amplification $A_i$ against its Gaussian estimate $\\hat{A}_i$ per row, with decile medians over windows "
    "(solid) and rows (dashed) and the least-squares line over windows. The axes of (b) omit at most $%s\\%%$ and "
    "those of (c) at most $%s\\%%$ of the rows; all statistics use every row.}")


def app_theory_links(s, dec):
    S = lambda m: ["panel_b", m]  # noqa: E731
    D = lambda m: ["panel_c_delta", m]  # noqa: E731
    A = lambda m: ["amp_calibration", m, "1/128"]  # noqa: E731
    # clipped rows of the hexbin axes (figdata)
    fig = s.d["S42_fig"]
    out_b = max(fig["b"][m][b]["n_out"] / (fig["b"][m][b]["n_in"] + fig["b"][m][b]["n_out"])
                for m in MODELS for b in ("1/128", "1/16"))
    out_c = max(fig[k][m]["hex"]["n_out"] / (fig[k][m]["hex"]["n_in"] + fig[k][m]["hex"]["n_out"])
                for k in ("c_delta", "c_amp") for m in MODELS)
    tb, tc = pct2(out_b), pct1(out_c)
    s.nums["fig.axes_b_max_omitted_pct"] = dict(value=100 * out_b, text=tb, source=SRC["S42_fig"],
                                                path="b/<model>/<budget>/n_out / (n_in + n_out), max")
    s.nums["fig.axes_c_max_omitted_pct"] = dict(value=100 * out_c, text=tc, source=SRC["S42_fig"],
                                                path="c_delta|c_amp/<model>/hex/n_out / (n_in + n_out), max")
    rows_b = sum(s.get("S42", S(m) + [b, "rows"]) for m in MODELS for b in ("1/128", "1/16"))
    viol_b = sum(s.get("S42", S(m) + [b, "violations_rel_1e9"]) for m in MODELS for b in ("1/128", "1/16"))
    dec["panel_b_violations"] = viol_b
    s.nums["panel_b.rows_total"] = dict(value=rows_b, text=intc(rows_b), source=SRC["S42"],
                                        path="panel_b/<model>/<budget>/rows, sum")
    q90_128 = [s.V(f"panel_b.slack_q90.{m}.1/128", "S42", S(m) + ["1/128", "slack", "q90"], r0) for m in MODELS]
    q90_16 = [s.V(f"panel_b.slack_q90.{m}.1/16", "S42", S(m) + ["1/16", "slack", "q90"], r0) for m in MODELS]
    rchi = [s.V(f"panel_b.spearman_chi2_slack.{m}", "S42", S(m) + ["1/128", "spearman_chi2_slack"], f2)
            for m in MODELS]
    tlo = [s.V(f"panel_b.slack_chi2_tertile_low.{m}", "S42", S(m) + ["1/128", "slack_median_by_chi2_tertile", 0], r1)
           for m in MODELS]
    thi = [s.V(f"panel_b.slack_chi2_tertile_high.{m}", "S42", S(m) + ["1/128", "slack_median_by_chi2_tertile", 2],
               r1) for m in MODELS]
    viol_txt = "the bound is never violated" if viol_b == 0 else f"the bound is violated on {viol_b} rows"
    pb = (f"Panel (b) sets the bound of \\cref{{prop:normbound}} against the actual error. Over the "
          f"${intc(rows_b)}$ rows of both models at $m = N/128$ and $N/16$ {viol_txt}; its ratio to the actual error "
          f"has 90th percentiles of {pair(*q90_128)} at $m = N/128$ and {pair(*q90_16)} at $m = N/16$ (medians in "
          "\\cref{app:bounds}), and it grows with $\\chi^2(P_{i,\\mathcal{O}} \\,\\Vert\\, \\hat{q})$, with "
          f"Spearman $\\rho$ of {pair(*rchi)} at $m = N/128$ and median ratios of {pair(*tlo)} in the lowest and "
          f"{pair(*thi)} in the highest tertile of $\\chi^2$. The mass term of the bound is the exact norm of the "
          "second term of \\cref{prop:decomp}, so the slack comes from the triangle inequality and from the "
          "Cauchy--Schwarz step \\cref{eq:cs-bound}.")
    rg = [s.V(f"panel_c.delta_gauss_spearman.{m}", "S42", D(m) + ["gauss", "spearman_row", "rho"], f3) for m in MODELS]
    rl = [s.V(f"panel_c.delta_lin_spearman.{m}", "S42", D(m) + ["lin", "spearman_row", "rho"], f3) for m in MODELS]
    sg = [s.V(f"panel_c.delta_gauss_slope.{m}", "S42", D(m) + ["gauss", "ols_row", "slope"], f2) for m in MODELS]
    pg = [s.V(f"panel_c.mass_partial_gauss.{m}", "S42", D(m) + ["gauss", "mass_supplement",
                                                                "partial_spearman_given_factor"], f2) for m in MODELS]
    pl = [s.V(f"panel_c.mass_partial_lin.{m}", "S42", D(m) + ["lin", "mass_supplement",
                                                              "partial_spearman_given_factor"], f2) for m in MODELS]
    weak = all(s.get("S42", D(m) + ["gauss", "spearman_row", "rho"]) < 0.5 for m in MODELS)
    dec["delta_gauss_both_below_0p5"] = weak
    if weak:
        c_left_rank = (f"The Gaussian estimate ranks the log-odds distortion $\\delta_i$ only weakly (Spearman "
                       f"${rg[0]}$ and ${rg[1]}$).")
    else:
        c_left_rank = (f"At $m = N/128$ the Gaussian estimate ranks $\\delta_i$ with Spearman $\\rho$ of ${rg[0]}$ "
                       f"(Llama) and ${rg[1]}$ (Qwen) over rows, and the least-squares slope of $\\delta_i$ on "
                       f"$\\hat{{\\delta}}_i$ is {pair(*sg)}; the linear estimate reaches {pair(*rl)}.")
    pc_left = ("Panel (c, left) sets the log-odds distortion $\\delta_i$ of \\cref{eq:mass-err} against two estimates "
               "from the tilted moments of the remainder keys: the linear $\\bar{x}_i = u_i^\\top \\bar{w}_{\\mathcal{O}}$ "
               "and the Gaussian $\\hat{\\delta}_i = \\bar{x}_i + \\tfrac{1}{2}\\, u_i^\\top \\Sigma_{\\mathcal{O}}\\, u_i$, "
               "which is the part of \\cref{eq:amp-gauss} that estimates $\\delta_i$. " + c_left_rank +
               " Because \\cref{eq:mass-err} fixes the mass error once $\\delta_i$ and $\\pi_i(1 - \\hat{\\pi}_i)$ are "
               "known, the mass error that it predicts from $\\hat{\\delta}_i$ keeps a partial Spearman correlation of "
               f"{pair(*pg)} with the actual one when $\\pi_i(1 - \\hat{{\\pi}}_i)$ is held fixed, against "
               f"{pair(*pl)} with $\\bar{{x}}_i$ in place of $\\hat{{\\delta}}_i$.")
    ws = [s.V(f"panel_c.amp_window_slope.{m}", "S42", A(m) + ["window", "ols", "slope"], f3) for m in MODELS]
    wci = ["$[%s, %s]$" % (s.V(f"panel_c.amp_window_slope_lo.{m}", "S42", A(m) + ["window", "ols", "slope_ci95", 0], f3),
                           s.V(f"panel_c.amp_window_slope_hi.{m}", "S42", A(m) + ["window", "ols", "slope_ci95", 1], f3))
           for m in MODELS]
    we = [s.V(f"panel_c.amp_window_abs_err.{m}", "S42", A(m) + ["window", "abs_err", "q50"], f3) for m in MODELS]
    excl1 = [not s.get("S42", A(m) + ["window", "ols", "slope_ci_contains_1"]) for m in MODELS]
    dec["amp_window_slope_ci_excludes_1"] = excl1
    if any(excl1):
        c_right = ("The Gaussian estimate is not calibrated: regressing $A_i$ on $\\hat{A}_i$ over windows gives slopes "
                   f"{pair(*ws)} (95\\% intervals {wci[0]} and {wci[1]}), and the median absolute error is {pair(*we)}.")
    else:
        c_right = (f"Regressing $A_i$ on $\\hat{{A}}_i$ over windows gives slopes {pair(*ws)} (95\\% intervals {wci[0]} "
                   f"and {wci[1]}), and the median absolute error is {pair(*we)}.")
    uratio = [s.get("S42", A(m) + ["row", "bins", "unorm", "high_over_low"]) for m in MODELS]
    dec["unorm_high_over_low"] = uratio
    if any(u >= 2 for u in uratio):
        c_right += " The error grows with the query displacement, as expected of a second-order expansion."
    dd = [s.V(f"panel_c.decomp_delta_term.{m}", "S42", A(m) + ["decomposition", "row", "abs_delta_term", "q50"], f3)
          for m in MODELS]
    dm = [s.V(f"panel_c.decomp_logm_term.{m}", "S42", A(m) + ["decomposition", "row", "abs_logm_term", "q50"], f3)
          for m in MODELS]
    dl = [s.V(f"panel_c.decomp_logm_larger.{m}", "S42", A(m) + ["decomposition", "row", "frac_logm_term_larger"], pct1)
          for m in MODELS]
    ols_lm = [s.V(f"panel_c.logm_ols_slope.{m}", "S42",
                  A(m) + ["decomposition", "row", "ols_logm_on_gauss", "slope"], f3) for m in MODELS]
    ident = max(s.get("S42", A(m) + ["decomposition", "identity_max_abs"]) for m in MODELS)
    dec["decomposition_identity_max_abs"] = ident
    c_dec = ("The two panels differ because $A_i = \\delta_i - \\log M_i$ also contains the log-normalizer of the whole "
             "history: in $A_i - \\hat{A}_i = (\\delta_i - \\hat{\\delta}_i) - "
             "(\\log M_i - \\tfrac{1}{2}\\, u_i^\\top J u_i)$ the second term has median magnitude "
             f"{pair(*dm)} over rows against {pair(*dd)} for the first and is the larger of the two on "
             f"${dl[0]}\\%$ and ${dl[1]}\\%$ of rows, and the least-squares slope of $\\log M_i$ on "
             f"$\\tfrac{{1}}{{2}}\\, u_i^\\top J u_i$ is {pair(*ols_lm)}. The second-order expansion thus tracks the "
             "log-normalizer of the remainder closely and that of the whole history poorly.")
    pc_right = "Panel (c, right) sets $A_i$ against $\\hat{A}_i$. " + c_right + " " + c_dec
    head = ("\\subsection{Bounds and estimates against measured values}\\label{app:theory_links}\n\n"
            "\\begin{figure*}[t]\n\\centering\n"
            "\\includegraphics[width=\\linewidth]{figures/fig_app_theory_links.pdf}\n"
            + (CAPTION % (tb, tc)) + "\n\\label{fig:app_theory_links}\n\\end{figure*}\n\n"
            "\\Cref{fig:app_theory_links} sets the bounds of \\cref{app:derivations} and the estimates of this "
            "appendix against the measured quantities on all 5120 test windows. Panel (a) concerns the restricted "
            "basis of \\cref{sec:mechanism} (\\cref{app:restricted}).\n"
            "% S52: the text for panel (a) and the Davis--Kahan cross-reference belong to plan step S52.\n")
    return head + pb + " " + pc_left + " " + pc_right


BLOCKS = [
    ("tex/appendix.tex", "app_bounds_tightness", app_bounds_tightness),
    ("tex/appendix.tex", "app_e1_terms", app_e1_terms),
    ("tex/appendix.tex", "app_e2_fullmass", app_e2_fullmass),
    ("tex/appendix.tex", "app_e2_calibration", app_e2_calibration),
    ("tex/appendix.tex", "app_theory_links", app_theory_links),
]


# ----------------------------------------------------------------------------- acceptance (spec + review2)
def acceptance(s, dec):
    acc = {}
    G = lambda m: ["gauss_calibration", m, F128]  # noqa: E731
    pilot = {"llama": dict(slope=.195, d=.258, y=.570, p=.367), "qwen": dict(slope=.349, d=.302, y=.716, p=.309)}
    ok = True
    got = {}
    for m in MODELS:
        g = dict(slope=s.get("S23", G(m) + ["ols_row", "slope"]), d=s.get("S23", G(m) + ["row", "abs_err", "median"]),
                 y=s.get("S23", G(m) + ["row", "abs_A", "median"]), p=s.get("S23", G(m) + ["row", "frac_err_gt_absA"]))
        got[m] = g
        ok &= all(abs(g[k] - pilot[m][k]) <= 0.005 for k in g)
    acc["r2_1_calibration_reproduces_pilot_pm005"] = dict(pass_=bool(ok), pilot=pilot, got=got)
    acc["r2_2_lambda_s_ge_2p7"] = dict(pass_=bool(dec["lambda_slope_ge_2p7"]))
    # (3) dev numbers digit-equal to S10's markdown headline table, test numbers = S23, identity oracle mass
    md = open(os.path.join(REPO, "results/round1/S10/prop1_terms_dev.md")).read()
    rows = {m: next(l for l in md.splitlines() if l.startswith(f"| {m} | 1/128 |")) for m in MODELS}
    dev_ok = True
    for m in MODELS:
        cells = [c.strip() for c in rows[m].strip("|").split("|")]
        # model, m/N, mean a, mean b, mean b', median cos, q10, q90, cos<0, oracle mass raises, oracle mean raises, tiny
        dev_ok &= f4(float(cells[2])) == s.nums[f"dev.mean_a.{m}"]["text"]
        dev_ok &= f4(float(cells[3])) == s.nums[f"dev.mean_b.{m}"]["text"]
        dev_ok &= f3(float(cells[5])) == s.nums[f"dev.cos_median.{m}"]["text"]
        dev_ok &= cells[8].rstrip("%") == s.nums[f"dev.cos_neg.{m}"]["text"]
        dev_ok &= cells[9].rstrip("%") == s.nums[f"dev.oracle_mass_raises.{m}"]["text"]
    acc["r2_3_dev_digits_equal_S10_md"] = dict(pass_=bool(dev_ok))
    acc["r2_3_dev_mean_a_equals_tab_oracle_mass"] = dict(pass_=bool(dec["dev_mean_a_equals_tab_oracle_mass_4dp"]))
    acc["r2_3_test_oracle_mass_identity_le_1e6"] = dict(pass_=bool(dec["test_oracle_mass_err_equals_norm_a_maxdiff"] <= 1e-6),
                                                        max_abs=dec["test_oracle_mass_err_equals_norm_a_maxdiff"])
    acc["r2_4_normbound_vmax_tier_by_median"] = dict(pass_=True, tier=dec["eq_normbound_vmax_tier"])
    acc["s1_prop_normbound_tier_by_median"] = dict(pass_=True, tier=dec["prop_normbound_tier"])
    acc["s2_fullmass_rule"] = dict(pass_=True, within_03=dec["fullmass_within_03"], max_abs_diff=dec["fullmass_max_abs_diff"])
    # mechanism.tex rule (S59 method 4 / review2 method 4)
    win = {m: s.get("S23", G(m) + ["window", "spearman_A_Ahat_32rows_b4"]) for m in MODELS}
    change = all(v < 0.5 for v in win.values())
    dec["mechanism_rho_window"] = win
    dec["mechanism_sentence_change"] = change
    acc["s4_mechanism_rule"] = dict(pass_=True, rho_window=win, change=change)
    return acc


# ----------------------------------------------------------------------------- tex markers
NUM_RX = re.compile(r"(?<![A-Za-z_\\])[-+]?(?:\d+(?:\{,\}\d{3})*(?:\.\d+)?|\.\d+)")
MECH_KEEP = "second-order moment estimates, which need $O(Nd^2)$\nwork per block, predict it only in part."
MECH_CHANGE = "do not predict it reliably."


def numbers_not_generated(tex_block, generated):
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
    return re.compile(r"(^% S59:BEGIN " + re.escape(name) + r"[^\n]*\n)(.*?)(^% S59:END " + re.escape(name) + r"\b)",
                      re.S | re.M)


def rnd(o):
    if isinstance(o, float):
        return float(f"{o:.10g}") if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): rnd(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v) for v in o]
    return o


def compact(nums):
    """the entry that code/tools/build_paper_numbers.py stores under 'theory_appendix_S59' (text as printed in
    tex/appendix.tex and its source; full-precision values stay in s59_numbers.json 'numbers')"""
    return {k: dict(text=v["text"], source=v["source"] + "#" + v["path"]) for k, v in sorted(nums.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S59"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply-tex", action="store_true")
    g.add_argument("--check-tex", action="store_true")
    a = ap.parse_args()
    s = Src()
    dec = {}
    blocks = {}
    for fn, name, gen in BLOCKS:
        blocks[(fn, name)] = gen(s, dec)
    acc = acceptance(s, dec)
    os.makedirs(os.path.join(a.out, "tex"), exist_ok=True)
    for (fn, name), txt in blocks.items():
        with open(os.path.join(a.out, "tex", name + ".tex"), "w") as f:
            f.write(txt + "\n")
    out = dict(step="S59", generator="code/round1/S59/s59_numbers.py", inputs=SRC, decisions=rnd(dec),
               acceptance=rnd(acc), numbers=rnd(s.nums), paper_numbers_entry=compact(s.nums))
    with open(os.path.join(a.out, "s59_numbers.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    rc = 0
    for k, v in acc.items():
        if not v["pass_"]:
            print(f"acceptance {k}: FAIL {v}")
            rc = 1
    print(f"acceptance: {sum(v['pass_'] for v in acc.values())}/{len(acc)} PASS; {len(s.nums)} numbers registered")
    if a.apply_tex or a.check_tex:
        path = os.path.join(REPO, "tex", "appendix.tex")
        txt_all = open(path).read()
        for (fn, name), txt in blocks.items():
            rx = marker_re(name)
            mt = rx.search(txt_all)
            if not mt:
                print(f"{fn}: markers for {name} not found -> {'FAIL' if a.apply_tex else 'WARN'}")
                rc |= 1 if a.apply_tex else 0
                continue
            if a.apply_tex:
                txt_all = txt_all[:mt.start(2)] + txt + "\n" + txt_all[mt.end(2):]
            elif mt.group(2) == txt + "\n":
                print(f"{fn}: block {name} identical -> PASS")
            else:
                extra = numbers_not_generated(mt.group(2), txt)
                if extra:
                    print(f"{fn}: block {name} has numbers not produced by s59_numbers.py: {extra[:12]} -> FAIL")
                    rc = 1
                else:
                    print(f"{fn}: block {name} reworded, every number is a generated one -> WARN")
        if a.apply_tex:
            with open(path, "w") as f:
                f.write(txt_all)
            print(f"tex/appendix.tex: applied {len(blocks)} block(s)")
        mech = open(os.path.join(REPO, "tex", "mechanism.tex")).read()
        if dec["mechanism_sentence_change"]:
            ok = MECH_CHANGE in mech
            print(f"tex/mechanism.tex: rule says change to '{MECH_CHANGE}' -> {'PASS' if ok else 'FAIL'}")
        else:
            ok = MECH_KEEP in mech or "predict it only in part" in mech
            print(f"tex/mechanism.tex: rule says keep 'predict it only in part' -> {'PASS' if ok else 'WARN (reworded)'}")
            ok = ok or True
        rc |= 0 if ok else 1
        if a.check_tex:
            print("S59 tex check:", "ALL PASS" if rc == 0 else "FAIL")
    return rc


if __name__ == "__main__":
    sys.exit(main())
