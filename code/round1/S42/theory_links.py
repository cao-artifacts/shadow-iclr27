"""S42: statistics and plot data for the appendix figure fig_app_theory_links (round-1 plan step S42).

Panels (test split; rows exclude the block-first anchor row i = 0):
  (a) subspace perturbation, m = N/128, per window. x = eta / gamma_8 with eta = ||J - J_H||_2 = ||J_O||_2 and
      gamma_8 = lambda_8(J) - lambda_9(J) (S22 scalars f0.007812.eta, J_eig[7], J_eig[8]);
      y1 = ||sin Theta(U_8(J), U_8(J_H))||_2 (S22 scalar f0.007812.r8.sin2);
      y2 = err(restricted_f128) - err(local r8), window means over the 32 rows, from results/b4_test
      (keys local.r8.exactexp.restricted_f128 and local.r8.exactexp), coloured by layer.
  (b) per-row actual error of the paper's operator (kbar centre) against prop:normbound, m = N/128 and N/16,
      log-log hexbin coloured by the within-cell percentile of chi^2; slack = bound / actual; violations at
      relative tolerance 1e-9 (bound < actual (1 - 1e-9)).
  (c) left: log-odds distortion delta_i = logit pi_i - logit pi_hat_i against delta_hat (Gaussian: xbar + Var/2;
      linear: xbar); supplement |pi_hat - pi| against pi (1 - pi_hat) |e^{-delta_hat} - 1| with the partial
      Spearman correlation given pi (1 - pi_hat).
      right: A_i (history-conditional amplification, amp) against A_hat_i (eq:amp-gauss, ahat_gauss); window
      level (mean of rows 1..31) is the main calibre, rows are the supplement; amp_lin (= xbar) beside.

Inputs (read only): results/round1/S22/b6_subspace/test/<model>/summary.jsonl, results/b4_test/<model>/summary.jsonl,
results/round1/S23/theory_diag/rows_<model>.npz.
Outputs: <out>/aggregate.json (numbers, decisions), <out>/figdata.json (everything the figure draws),
<out>/aggregate.md (short readable table).

Conventions follow S23 (code/round1/S23/theory_aggregate.py, imported): cluster = task:seq, bootstrap within
task, 2000 resamples, seed 202609102; Spearman with average ranks (rankstats) unless marked "_b4" (the archived
ordinal-rank version, used only to reproduce the paper's .480/.707).

Usage: python3 code/round1/S42/theory_links.py [--out results/round1/S42/theory_links]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S23"))

from theory_aggregate import binned, boot_ols, cluster_index, qs, tertile_medians  # noqa: E402
from rankstats import average_ranks, spearman  # noqa: E402
from b4_aggregate import spearman as spearman_ord  # noqa: E402

MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
N_LAYERS = {"llama": 28, "qwen": 36}
TAG128, TAG16 = "f0.007812", "f0.062500"
LABEL = {TAG128: "1/128", "f0.015625": "1/64", TAG16: "1/16"}
REPS, SEED = 2000, 202609102
REL_TOL = 1e-9
PAPER_RHO_WINDOW = {"llama": .480, "qwen": .707}
S22_DIR = os.path.join(REPO, "results", "round1", "S22", "b6_subspace", "test")
B4_DIR = os.path.join(REPO, "results", "b4_test")
S23_DIR = os.path.join(REPO, "results", "round1", "S23", "theory_diag")
GRID = 36               # hexbin gridsize (x direction)


# ----------------------------------------------------------------------------- helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def boot_spearman(x, y, clusters, reps=REPS, seed=SEED):
    """Spearman (average ranks) with a 95% CI from resampling task:seq clusters within task."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = cluster_index(list(clusters))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = []
        for _t, cl in idx.items():
            for j in rng.integers(0, len(cl), size=len(cl)):
                pick.append(cl[j])
        p = np.concatenate(pick)
        vals.append(spearman(x[p], y[p]))
    lo, hi = np.quantile(vals, [.025, .975])
    return dict(rho=spearman(x, y), ci95=[float(lo), float(hi)], n=int(x.size),
                clusters=len(set(clusters)), reps=reps, seed=seed)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y given z: Pearson correlation of the rank residuals after regressing the
    (average) ranks of x and y on the ranks of z."""
    rx, ry, rz = (average_ranks(v) for v in (x, y, z))
    rz = rz - rz.mean()

    def resid(r):
        r = r - r.mean()
        return r - rz * (r @ rz) / (rz @ rz)

    ex, ey = resid(rx), resid(ry)
    return float(ex @ ey / math.sqrt((ex @ ex) * (ey @ ey)))


def hexbin_grid(x, y, c=None, gridsize=GRID, extent=None, xlog=False, ylog=False):
    """Hexagonal binning with matplotlib's lattice (Axes.hexbin): returns the occupied hexagons' centres in the
    (possibly log10) plotting space, the counts and, when c is given, the median of c per hexagon."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    tx = np.log10(x) if xlog else x
    ty = np.log10(y) if ylog else y
    xmin, xmax, ymin, ymax = extent
    inside = (tx >= xmin) & (tx <= xmax) & (ty >= ymin) & (ty <= ymax) & np.isfinite(tx) & np.isfinite(ty)
    tx, ty = tx[inside], ty[inside]
    cc = None if c is None else np.asarray(c, float)[inside]
    nx = gridsize
    ny = int(nx / math.sqrt(3))
    pad = 1e-9 * (xmax - xmin)
    xmin, xmax = xmin - pad, xmax + pad
    pad = 1e-9 * (ymax - ymin)
    ymin, ymax = ymin - pad, ymax + pad
    sx, sy = (xmax - xmin) / nx, (ymax - ymin) / ny
    gx, gy = (tx - xmin) / sx, (ty - ymin) / sy
    ix1, iy1 = np.round(gx).astype(int), np.round(gy).astype(int)
    ix2, iy2 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    d1 = (gx - ix1) ** 2 + 3.0 * (gy - iy1) ** 2
    d2 = (gx - ix2 - .5) ** 2 + 3.0 * (gy - iy2 - .5) ** 2
    first = d1 < d2
    cx = np.where(first, xmin + ix1 * sx, xmin + (ix2 + .5) * sx)
    cy = np.where(first, ymin + iy1 * sy, ymin + (iy2 + .5) * sy)
    key = np.where(first, ix1 * 10007 + iy1, -(ix2 * 10007 + iy2) - 1)
    uk, inv = np.unique(key, return_inverse=True)
    count = np.bincount(inv)
    cxu = np.zeros(uk.size)
    cyu = np.zeros(uk.size)
    cxu[inv], cyu[inv] = cx, cy
    out = dict(gridsize=nx, extent=[float(v) for v in extent], xlog=xlog, ylog=ylog, sx=float(sx), sy=float(sy),
               n_in=int(inside.sum()), n_out=int((~inside).sum()),
               cx=[round(float(v), 6) for v in cxu], cy=[round(float(v), 6) for v in cyu],
               count=[int(v) for v in count])
    if cc is not None:
        order = np.argsort(inv, kind="stable")
        splits = np.split(cc[order], np.cumsum(count)[:-1])
        out["cmed"] = [round(float(np.median(s)), 4) for s in splits]
    return out


def ext_from(values, lo=.005, hi=.995, log=False):
    v = np.concatenate([np.asarray(a, float).ravel() for a in values])
    v = np.log10(v) if log else v
    v = v[np.isfinite(v)]
    a, b = np.quantile(v, [lo, hi])
    return float(a), float(b)


def rnd(v, k=6):
    return [None if not np.isfinite(t) else float(f"{t:.{k}g}") for t in np.asarray(v, float)]


# ----------------------------------------------------------------------------- panel (a)
def panel_a(model):
    s22 = read_jsonl(os.path.join(S22_DIR, model, "summary.jsonl"))
    b4 = {(r["unit"], r["window"]): r for r in read_jsonl(os.path.join(B4_DIR, model, "summary.jsonl"))}
    rows = []
    for r in s22:
        sc = r["scalars"]
        ev = sc["J_eig"]
        gap8 = ev[7] - ev[8]
        b = b4[(r["unit"], r["window"])]
        y2 = b["err_mean"]["local.r8.exactexp.restricted_f128"] - b["err_mean"]["local.r8.exactexp"]
        y2_s22 = r["err_mean"][f"{TAG128}.restricted.r8"] - r["err_mean"]["local.r8.exactexp"]
        rows.append(dict(unit=r["unit"], window=r["window"], cluster=r["cluster"], layer=r["layer"],
                         x=sc[f"{TAG128}.eta"] / gap8, y1=sc[f"{TAG128}.r8.sin2"], y2=y2, y2_s22=y2_s22,
                         xf={t: sc[f"{t}.eta"] / gap8 for t in LABEL}, gap_rel=gap8 / ev[7]))
    if len(rows) != len(b4):
        raise RuntimeError(f"{model}: S22 has {len(rows)} windows, b4_test {len(b4)}")
    x = np.array([r["x"] for r in rows])
    y1 = np.array([r["y1"] for r in rows])
    y2 = np.array([r["y2"] for r in rows])
    cl = [r["cluster"] for r in rows]
    layer = np.array([r["layer"] for r in rows])
    out = dict(
        windows=len(rows),
        eta_over_gap8=dict(median=float(np.median(x)), **qs(x), min=float(x.min()),
                           frac_lt_1=float(np.mean(x < 1)), n_lt_1=int((x < 1).sum()),
                           frac_lt_1_by_budget={LABEL[t]: float(np.mean([r["xf"][t] < 1 for r in rows]))
                                                for t in LABEL},
                           median_by_budget={LABEL[t]: float(np.median([r["xf"][t] for r in rows])) for t in LABEL}),
        gap8_over_lambda8=dict(median=float(np.median([r["gap_rel"] for r in rows]))),
        y1_sin2=dict(median=float(np.median(y1)), **qs(y1), frac_below_sin30=float(np.mean(y1 < .5))),
        y2_extra_error=dict(median=float(np.median(y2)), mean=float(np.mean(y2)), **qs(y2),
                            frac_negative=float(np.mean(y2 < 0)),
                            max_abs_diff_b4_vs_s22=float(np.max(np.abs(y2 - np.array([r["y2_s22"] for r in rows]))))),
        spearman_y2_x=boot_spearman(y2, x, cl),
        spearman_y1_x=boot_spearman(y1, x, cl),
        spearman_y2_y1=boot_spearman(y2, y1, cl),
        spearman_y2_layer=spearman(y2, layer),
    )
    sp = out["spearman_y2_x"]["rho"]
    majority_ge1 = out["eta_over_gap8"]["frac_lt_1"] <= .5
    out["rule"] = dict(majority_ge_1=bool(majority_ge1), spearman_lt_0p3=bool(sp < .3),
                       fallback=bool(majority_ge1 or sp < .3))
    fig = dict(x=rnd(x), y1=rnd(y1), y2=rnd(y2), layer=[int(v) for v in layer], n_layers=N_LAYERS[model])
    return out, fig


# ----------------------------------------------------------------------------- panel (b)
def panel_b(model, z):
    out, raw = {}, {}
    for tag in (TAG128, TAG16):
        e = z[f"vec.{tag}.kbar.err"][:, 1:].ravel()
        b = z[f"vec.{tag}.kbar.normbound"][:, 1:].ravel()
        chi = z[f"vec.{tag}.chi2"][:, 1:].ravel()
        slack = b / e
        viol = b < e * (1 - REL_TOL)
        chi_pct = 100.0 * (average_ranks(chi) - .5) / chi.size
        terc = np.quantile(chi, [1 / 3, 2 / 3])
        t = np.searchsorted(terc, chi, side="right")
        out[LABEL[tag]] = dict(
            rows=int(e.size), violations_rel_1e9=int(viol.sum()), min_slack=float(slack.min()),
            min_bound_minus_actual=float((b - e).min()),
            slack=dict(median=float(np.median(slack)), **qs(slack, (.1, .25, .5, .75, .9, .99))),
            spearman_bound_actual=spearman(b, e), spearman_chi2_slack=spearman(chi, slack),
            slack_median_by_chi2_tertile=[float(np.median(slack[t == i])) for i in range(3)])
        raw[tag] = (e, b, chi_pct)
    return out, raw


# ----------------------------------------------------------------------------- panel (c), left: delta
def panel_c_delta(model, z):
    tag = TAG128
    cl_w = list(z["meta.cluster"])
    d = z[f"vec.{tag}.delta"][:, 1:]
    est = {"gauss": z[f"vec.{tag}.dhat_gauss"][:, 1:], "lin": z[f"vec.{tag}.dhat_lin"][:, 1:]}
    cl_r = list(np.repeat(z["meta.cluster"], d.shape[1]))
    pi = z[f"vec.{tag}.pi"][:, 1:].ravel()
    pih = z[f"vec.{tag}.kbar.pihat"][:, 1:].ravel()
    omp = z[f"vec.{tag}.kbar.one_m_pihat"][:, 1:].ravel()
    dm = np.abs(pih - pi)
    fac = pi * omp
    ident = np.abs(dm - fac * np.abs(np.expm1(-d.ravel())))
    out = dict(rows=int(d.size), windows=int(d.shape[0]),
               identity_mass_err=dict(max_abs=float(ident.max()), note="|pi_hat - pi| = pi (1 - pi_hat) |e^{-delta} - 1|"),
               delta=qs(d), shared_factor_only=dict(spearman_absdm_factor=spearman(dm, fac)))
    for k, dh in est.items():
        cell = dict(
            spearman_row=boot_spearman(d.ravel(), dh.ravel(), cl_r),
            spearman_window=boot_spearman(d.mean(1), dh.mean(1), cl_w),
            ols_row=boot_ols(dh.ravel(), d.ravel(), cl_r),
            ols_window=boot_ols(dh.mean(1), d.mean(1), cl_w),
            abs_err_row=qs(np.abs(d - dh), (.5, .9)),
            calibration_line_row=binned(dh.ravel(), d.ravel()),
        )
        pred = fac * np.abs(np.expm1(-dh.ravel()))
        cell["mass_supplement"] = dict(
            spearman_absdm_pred=spearman(dm, pred),
            partial_spearman_given_factor=partial_spearman(dm, pred, fac),
            spearman_abs_expm1=spearman(np.abs(np.expm1(-d.ravel())), np.abs(np.expm1(-dh.ravel()))))
        out[k] = cell
    both_weak = None  # set in main after both models are known
    return out, both_weak


# ----------------------------------------------------------------------------- panel (c), right: A
def amp_calibration(model, z):
    out = {}
    cl_w = list(z["meta.cluster"])
    for tag in (TAG128, TAG16):
        A = z[f"vec.{tag}.amp"][:, 1:]
        Ah = z[f"vec.{tag}.ahat_gauss"][:, 1:]
        Al = z[f"vec.{tag}.xbar"][:, 1:]
        cl_r = list(np.repeat(z["meta.cluster"], A.shape[1]))
        a, ah = A.ravel(), Ah.ravel()
        aw, ahw, alw = A.mean(1), Ah.mean(1), Al.mean(1)
        d, dw = np.abs(a - ah), np.abs(aw - ahw)
        unorm = z["vec.unorm"][:, 1:]
        mx = z[f"vec.{tag}.maxabs_x"][:, 1:].ravel()
        dk3 = np.abs(z[f"vec.{tag}.kappa3_o"][:, 1:] - z["vec.kappa3"][:, 1:]).ravel()
        cell = dict(
            window=dict(
                windows=int(aw.size),
                spearman_b4_32rows=spearman_ord(z[f"vec.{tag}.amp"].mean(1), z[f"vec.{tag}.ahat_gauss"].mean(1)),
                spearman=boot_spearman(aw, ahw, cl_w),
                ols=boot_ols(ahw, aw, cl_w),
                abs_err=qs(dw, (.5, .9)), abs_A=qs(np.abs(aw), (.5, .9)),
                frac_err_gt_absA=float(np.mean(dw > np.abs(aw))),
                calibration_line=binned(ahw, aw),
                unorm_tertiles=tertile_medians(unorm.mean(1), dw, np.abs(aw)),
                amp_lin=dict(spearman_b4_32rows=spearman_ord(z[f"vec.{tag}.amp"].mean(1), z[f"vec.{tag}.xbar"].mean(1)),
                             spearman=spearman(aw, alw), ols=boot_ols(alw, aw, cl_w),
                             abs_err=qs(np.abs(aw - alw), (.5, .9)))),
            row=dict(
                rows=int(a.size),
                spearman=spearman(a, ah),
                ols=boot_ols(ah, a, cl_r),
                abs_err=qs(d, (.5, .9)), abs_A=qs(np.abs(a), (.5, .9)),
                frac_err_gt_absA=float(np.mean(d > np.abs(a))),
                calibration_line=binned(ah, a),
                bins=dict(unorm=tertile_medians(unorm.ravel(), d, np.abs(a)),
                          maxabs_x=tertile_medians(mx, d, np.abs(a)),
                          abs_dkappa3=tertile_medians(dk3, d, np.abs(a))),
                amp_lin=dict(spearman=spearman(a, Al.ravel()), abs_err=qs(np.abs(a - Al.ravel()), (.5, .9)))),
        )
        # A - A_hat = (delta - delta_hat_gauss) - (log M - E_pa x^2 / 2): which of the two Gaussian steps fails
        dl = z[f"vec.{tag}.delta"][:, 1:]
        dg = z[f"vec.{tag}.dhat_gauss"][:, 1:]
        lm = z["vec.log_m"][:, 1:]
        e2 = z["vec.ex2_all"][:, 1:] / 2
        ed, el = dl - dg, lm - e2
        cell["decomposition"] = dict(
            note="A - A_hat = (delta - delta_hat_gauss) - (log M - E_pa x^2/2)",
            identity_max_abs=float(np.max(np.abs((A - Ah) - (ed - el)))),
            row=dict(abs_delta_term=qs(np.abs(ed), (.5, .9)), abs_logm_term=qs(np.abs(el), (.5, .9)),
                     frac_logm_term_larger=float(np.mean(np.abs(el) > np.abs(ed))),
                     spearman_logm_vs_gauss=spearman(lm.ravel(), e2.ravel()),
                     ols_logm_on_gauss=boot_ols(e2.ravel(), lm.ravel(), cl_r)),
            window=dict(abs_delta_term=qs(np.abs(ed.mean(1)), (.5, .9)), abs_logm_term=qs(np.abs(el.mean(1)), (.5, .9)),
                        frac_logm_term_larger=float(np.mean(np.abs(el.mean(1)) > np.abs(ed.mean(1))))))
        if tag == TAG128:
            cell["window"]["reproduces_paper_rho"] = dict(
                paper=PAPER_RHO_WINDOW[model], got=round(cell["window"]["spearman_b4_32rows"], 4),
                within_0p001=bool(abs(cell["window"]["spearman_b4_32rows"] - PAPER_RHO_WINDOW[model]) <= .001))
        out[LABEL[tag]] = cell
    return out


# ----------------------------------------------------------------------------- decisions and text
def decisions(agg):
    dec = {}
    pa = agg["panel_a"]
    fb = any(pa[m]["rule"]["fallback"] for m in MODELS)
    dec["a_davis_kahan"] = dict(
        fallback=fb,
        frac_ge_1={m: 1 - pa[m]["eta_over_gap8"]["frac_lt_1"] for m in MODELS},
        spearman_y2_x={m: pa[m]["spearman_y2_x"]["rho"] for m in MODELS},
        median_sin2={m: pa[m]["y1_sin2"]["median"] for m in MODELS},
        note=("fallback wording applies (majority of windows >= 1 or Spearman < .3); the prescribed clause 'the principal "
              "angles themselves are small' is not supported by the data (median ||sin Theta||_2 is large, S22 rule (2) "
              "failed), so the report gives a corrected sentence" if fb else "no fallback"))
    pb = agg["panel_b"]
    dec["b_bound"] = dict(zero_violations=all(pb[m][b]["violations_rel_1e9"] == 0 for m in MODELS for b in ("1/128", "1/16")))
    pc = agg["panel_c_delta"]
    weak = {k: all(pc[m][k]["spearman_row"]["rho"] < .5 for m in MODELS) for k in ("gauss", "lin")}
    dec["c_delta"] = dict(gauss_both_below_0p5=weak["gauss"], lin_both_below_0p5=weak["lin"],
                          wording="weak" if weak["gauss"] else "report values without 'effectively'")
    ac = agg["amp_calibration"]
    ci_excl = {m: not ac[m]["1/128"]["window"]["ols"]["slope_ci_contains_1"] for m in MODELS}
    ratio = {m: ac[m]["1/128"]["row"]["bins"]["unorm"]["high_over_low"] for m in MODELS}
    ratio_w = {m: ac[m]["1/128"]["window"]["unorm_tertiles"]["high_over_low"] for m in MODELS}
    dec["c_amp"] = dict(
        slope_ci_excludes_1=ci_excl, not_calibrated_sentence=any(ci_excl.values()),
        unorm_high_over_low_row=ratio, unorm_high_over_low_window=ratio_w,
        displacement_sentence=bool(all(v is not None and v >= 2 for v in ratio.values())),
        reproduces_paper_rho={m: ac[m]["1/128"]["window"]["reproduces_paper_rho"] for m in MODELS})
    return dec


def write_md(agg, path):
    L = ["# S42 theory links (test split)", "",
         "Source: code/round1/S42/theory_links.py. Rows exclude i = 0; window = mean of rows 1..31 unless noted.", ""]
    L += ["## (a) Davis-Kahan ratio and restricted basis (m = N/128, windows)", "",
          "| model | windows | median eta/gamma8 | frac <1 | median sin2 | median y2 | Spearman(y2, x) [CI] | Spearman(y1, x) |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        a = agg["panel_a"][m]
        s = a["spearman_y2_x"]
        L.append(f"| {m} | {a['windows']} | {a['eta_over_gap8']['median']:.1f} | {a['eta_over_gap8']['frac_lt_1']:.4f} | "
                 f"{a['y1_sin2']['median']:.3f} | {a['y2_extra_error']['median']:+.4f} | {s['rho']:.3f} "
                 f"[{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | {a['spearman_y1_x']['rho']:.3f} |")
    L += ["", "## (b) prop:normbound slack (bound / actual, rows)", "",
          "| model | m/N | rows | violations (rel 1e-9) | min | q10 | median | q90 | q99 | Spearman(bound, actual) | Spearman(chi2, slack) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in ("1/128", "1/16"):
            c = agg["panel_b"][m][b]
            s = c["slack"]
            L.append(f"| {m} | {b} | {c['rows']} | {c['violations_rel_1e9']} | {c['min_slack']:.2f} | {s['q10']:.2f} | "
                     f"{s['median']:.2f} | {s['q90']:.2f} | {s['q99']:.1f} | {c['spearman_bound_actual']:.3f} | "
                     f"{c['spearman_chi2_slack']:.3f} |")
    L += ["", "## (c) left: delta against delta_hat (m = N/128)", "",
          "| model | estimate | Spearman row [CI] | Spearman window | OLS slope row [CI] | OLS slope window [CI] | "
          "Spearman |dpi| vs pred | partial given pi(1-pi_hat) |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for k in ("gauss", "lin"):
            c = agg["panel_c_delta"][m][k]
            sr, ow, orr = c["spearman_row"], c["ols_window"], c["ols_row"]
            L.append(f"| {m} | {k} | {sr['rho']:.3f} [{sr['ci95'][0]:.3f}, {sr['ci95'][1]:.3f}] | "
                     f"{c['spearman_window']['rho']:.3f} | {orr['slope']:.3f} [{orr['slope_ci95'][0]:.3f}, "
                     f"{orr['slope_ci95'][1]:.3f}] | {ow['slope']:.3f} [{ow['slope_ci95'][0]:.3f}, {ow['slope_ci95'][1]:.3f}] | "
                     f"{c['mass_supplement']['spearman_absdm_pred']:.3f} | "
                     f"{c['mass_supplement']['partial_spearman_given_factor']:.3f} |")
    L += ["", "## (c) right: A against A_hat (Gaussian)", "",
          "| model | m/N | level | Spearman | OLS slope [CI] | intercept | |A-A_hat| p50 / p90 | |A| p50 | err > |A| |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in ("1/128", "1/16"):
            for lev in ("window", "row"):
                c = agg["amp_calibration"][m][b][lev]
                o = c["ols"]
                rho = c["spearman"]["rho"] if isinstance(c["spearman"], dict) else c["spearman"]
                L.append(f"| {m} | {b} | {lev} | {rho:.3f} | {o['slope']:.3f} [{o['slope_ci95'][0]:.3f}, "
                         f"{o['slope_ci95'][1]:.3f}] | {o['intercept']:.3f} | {c['abs_err']['q50']:.3f} / "
                         f"{c['abs_err']['q90']:.3f} | {c['abs_A']['q50']:.3f} | {c['frac_err_gt_absA']:.3f} |")
    L += ["", "Tertile medians of |A - A_hat| (rows, 1/128):", ""]
    for m in MODELS:
        bins = agg["amp_calibration"][m]["1/128"]["row"]["bins"]
        L.append(f"- {m}: " + "; ".join(f"{k} " + ", ".join(f"{v:.3f}" for v in bins[k]["median_err"]) +
                                        f" (high/low {bins[k]['high_over_low']:.2f})" for k in ("unorm", "maxabs_x", "abs_dkappa3")))
    L += ["", "Decomposition A - A_hat = (delta - delta_hat) - (log M - E_pa x^2/2), 1/128 (median |term|, rows / windows):", ""]
    for m in MODELS:
        dc = agg["amp_calibration"][m]["1/128"]["decomposition"]
        L.append(f"- {m}: |delta term| {dc['row']['abs_delta_term']['q50']:.3f} / {dc['window']['abs_delta_term']['q50']:.3f}; "
                 f"|log M term| {dc['row']['abs_logm_term']['q50']:.3f} / {dc['window']['abs_logm_term']['q50']:.3f}; "
                 f"log M term larger on {100 * dc['row']['frac_logm_term_larger']:.1f}% of rows; OLS slope of log M on "
                 f"E x^2/2 {dc['row']['ols_logm_on_gauss']['slope']:.3f}; identity max {dc['identity_max_abs']:.1e}")
    L += ["", "## Decisions", "", "```json", json.dumps(agg["decisions"], indent=1), "```", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S42", "theory_links"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    agg = dict(conventions=dict(
        split="test", rows="i = 1..31 (block-first row excluded)", window="mean of rows 1..31 (Spearman_b4: 32-row mean, "
        "ordinal ranks, archived convention)", bootstrap=f"cluster task:seq within task, {REPS} resamples, seed {SEED}",
        spearman="average ranks (rankstats) unless marked b4", violation=f"bound < actual (1 - {REL_TOL})",
        hexbin=f"gridsize {GRID}, matplotlib lattice; axes clipped to the central 99% (0.5%-99.5%) of rows for (c), "
               "99.8% (0.1%-99.9%) for (b)"),
        inputs={})
    fig = dict(models=list(MODELS), names=NAME, a={}, b={}, c_delta={}, c_amp={})
    for m in MODELS:
        for p in (os.path.join(S22_DIR, m, "summary.jsonl"), os.path.join(B4_DIR, m, "summary.jsonl"),
                  os.path.join(S23_DIR, f"rows_{m}.npz")):
            agg["inputs"][os.path.relpath(p, REPO)] = sha256(p)
    agg["panel_a"], agg["panel_b"], agg["panel_c_delta"], agg["amp_calibration"] = {}, {}, {}, {}
    raw_b, zs = {}, {}
    for m in MODELS:
        print(f"[{m}] panel a", flush=True)
        agg["panel_a"][m], fig["a"][m] = panel_a(m)
        z = np.load(os.path.join(S23_DIR, f"rows_{m}.npz"))
        zs[m] = z
        print(f"[{m}] panel b", flush=True)
        agg["panel_b"][m], raw_b[m] = panel_b(m, z)
        print(f"[{m}] panel c delta", flush=True)
        agg["panel_c_delta"][m], _ = panel_c_delta(m, z)
        print(f"[{m}] panel c amp", flush=True)
        agg["amp_calibration"][m] = amp_calibration(m, z)
    agg["decisions"] = decisions(agg)

    # ---- figure data: common extents so that the two models share axes
    ext_b = [*ext_from([raw_b[m][t][0] for m in MODELS for t in raw_b[m]], .001, .999, log=True),
             *ext_from([raw_b[m][t][1] for m in MODELS for t in raw_b[m]], .001, .999, log=True)]
    for m in MODELS:
        fig["b"][m] = {}
        for t, (e, b, chi_pct) in raw_b[m].items():
            h = hexbin_grid(e, b, chi_pct, extent=ext_b, xlog=True, ylog=True)
            h["slack_median"] = agg["panel_b"][m][LABEL[t]]["slack"]["median"]
            h["slack_q90"] = agg["panel_b"][m][LABEL[t]]["slack"]["q90"]
            fig["b"][m][LABEL[t]] = h
    dz = {m: (zs[m][f"vec.{TAG128}.dhat_gauss"][:, 1:].ravel(), zs[m][f"vec.{TAG128}.delta"][:, 1:].ravel()) for m in MODELS}
    ext_d = [*ext_from([dz[m][0] for m in MODELS]), *ext_from([dz[m][1] for m in MODELS])]
    az = {m: (zs[m][f"vec.{TAG128}.ahat_gauss"][:, 1:].ravel(), zs[m][f"vec.{TAG128}.amp"][:, 1:].ravel()) for m in MODELS}
    ext_a = [*ext_from([az[m][0] for m in MODELS]), *ext_from([az[m][1] for m in MODELS])]
    for m in MODELS:
        c = agg["panel_c_delta"][m]
        fig["c_delta"][m] = dict(
            hex=hexbin_grid(*dz[m], extent=ext_d),
            line_gauss=[[r["median_x"], r["median_y"]] for r in c["gauss"]["calibration_line_row"]],
            line_lin=[[r["median_x"], r["median_y"]] for r in c["lin"]["calibration_line_row"]],
            rho_gauss=c["gauss"]["spearman_row"]["rho"], rho_lin=c["lin"]["spearman_row"]["rho"],
            slope_gauss=c["gauss"]["ols_row"]["slope"], slope_lin=c["lin"]["ols_row"]["slope"])
        a = agg["amp_calibration"][m]["1/128"]
        fig["c_amp"][m] = dict(
            hex=hexbin_grid(*az[m], extent=ext_a),
            line_row=[[r["median_x"], r["median_y"]] for r in a["row"]["calibration_line"]],
            line_window=[[r["median_x"], r["median_y"]] for r in a["window"]["calibration_line"]],
            ols_window=dict(slope=a["window"]["ols"]["slope"], intercept=a["window"]["ols"]["intercept"],
                            ci=a["window"]["ols"]["slope_ci95"]),
            rho_window=a["window"]["spearman_b4_32rows"], abs_err_window_median=a["window"]["abs_err"]["q50"])
    for name, obj in (("aggregate.json", agg), ("figdata.json", fig)):
        with open(os.path.join(args.out, name), "w") as fh:
            json.dump(obj, fh, indent=1 if name == "aggregate.json" else None, allow_nan=False)
            fh.write("\n")
    write_md(agg, os.path.join(args.out, "aggregate.md"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
