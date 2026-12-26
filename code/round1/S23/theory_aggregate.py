"""Aggregate the S23 theory diagnostics (test split) into aggregate.json / aggregate.md.

Inputs: OUT_DIR/rows_<model>.npz and OUT_DIR/<model>/summary.jsonl (consolidate_rows.py), the archived
results/b4_test (reproduction checks), results/round1/S10 (development-split values placed alongside).
Optional: OUT_DIR/lambda_rate.json (lambda_rate.py) and OUT_DIR/f32_vs_f64.json (compare_f32.py) are
folded into the markdown when present.

Conventions (see docs/planning/round1/S23.md):
  * bounds, ratios, Prop. 1 term statistics and the calibration statistics use rows 1..31 of every
    window (the block-first anchor row 0 is excluded);
  * window statistics of the correlation tables mirror the archived scripts: window means over all 32
    rows (row 0 contributes A_0 = 0), b4_aggregate's ordinal-rank Spearman (average-rank values beside);
  * error-type quantities are in units of the row's V_max; masses are absolute;
  * a bound is violated when actual - bound > 1e-6 (TOL); identities are checked at 1e-5 (max) and
    1e-6 (99.9% of rows);
  * cluster = task:seq; bootstrap within task, 2000 resamples, seed 202609102.

Usage: python3 code/round1/S23/theory_aggregate.py --dir results/round1/S23/theory_diag [--out OTHER_DIR]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

import capagg
from b4_aggregate import spearman as spearman_ord          # archived (ordinal) ranks
from rankstats import spearman                              # average ranks (S07 convention)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MODELS = ("llama", "qwen")
TAGS = ("f0.007812", "f0.015625", "f0.062500")
LABEL = {"f0.007812": "1/128", "f0.015625": "1/64", "f0.062500": "1/16"}
CENTERS = ("kbar", "kbarO")
TOL = 1e-6
REPS, SEED = 2000, 202609102
REF_REPRO = {"llama": dict(err=".0272", rho=.868), "qwen": dict(err=".0338", rho=.720)}
REF_PROTO = {"llama": dict(d_med=.258, d_q90=2.99, a_med=.570, a_q90=1.70),       # review2 calib_pilot / misc_checks
             "qwen": dict(d_med=.302, d_q90=2.58, a_med=.716, a_q90=2.30)}


def qs(x, ps=(.1, .25, .5, .75, .9)):
    x = np.asarray(x, float).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {f"q{int(round(p * 100))}": None for p in ps}
    return {f"q{int(round(p * 100))}": float(v) for p, v in zip(ps, np.quantile(x, ps))}


def load(d, model):
    z = np.load(os.path.join(d, f"rows_{model}.npz"))
    data = {k: z[k] for k in z.files}
    with open(os.path.join(d, model, "summary.jsonl")) as fh:
        rows = [json.loads(line) for line in fh]
    return data, rows


# ----------------------------------------------------------------------------- bootstrap OLS
def cluster_index(clusters):
    by_task = defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(clusters):
        by_task[c.split(":")[0]][c].append(i)
    return {t: [np.asarray(v) for _, v in sorted(cs.items())] for t, cs in sorted(by_task.items())}


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    b = ((x - xm) * (y - ym)).sum() / sxx
    return float(b), float(ym - b * xm)


def boot_ols(x, y, clusters, reps=REPS, seed=SEED):
    """OLS of y on x; 95% CI from resampling clusters (task:seq) within task."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = cluster_index(clusters)
    rng = np.random.default_rng(seed)
    slopes, icpts = [], []
    for _ in range(reps):
        pick = []
        for t, cl in idx.items():
            for j in rng.integers(0, len(cl), size=len(cl)):
                pick.append(cl[j])
        p = np.concatenate(pick)
        b, a = ols(x[p], y[p])
        slopes.append(b)
        icpts.append(a)
    b, a = ols(x, y)
    return dict(slope=b, slope_ci95=np.quantile(slopes, [.025, .975]).tolist(), intercept=a,
                intercept_ci95=np.quantile(icpts, [.025, .975]).tolist(), n=int(x.size), clusters=len(set(clusters)),
                slope_ci_contains_1=bool(np.quantile(slopes, .025) <= 1 <= np.quantile(slopes, .975)))


def cluster_mean(window_values, clusters):
    """Task-equal, cluster-equal mean of per-window values (the b4 table convention), with its 95% CI."""
    per = defaultdict(list)
    for v, c in zip(window_values, clusters):
        per[str(c)].append(float(v))
    st = capagg.cluster_bootstrap({c: float(np.mean(v)) for c, v in per.items()})
    return dict(estimate=st["estimate"], ci95=st["ci95"])


def binned(x, y, n_bins=10):
    """Median of y in quantile bins of x (calibration line)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_bins - 1)
    return [dict(bin=int(i), x_lo=float(edges[i]), x_hi=float(edges[i + 1]), n=int((b == i).sum()),
                 median_x=float(np.median(x[b == i])), median_y=float(np.median(y[b == i])))
            for i in range(n_bins) if (b == i).any()]


def tertile_medians(var, err, extra=None):
    var, err = np.asarray(var, float), np.asarray(err, float)
    cuts = np.quantile(var, [1 / 3, 2 / 3])
    t = np.searchsorted(cuts, var, side="right")
    out = dict(cuts=[float(c) for c in cuts],
               median_err=[float(np.median(err[t == i])) for i in range(3)],
               spearman_var_err=spearman(var, err))
    med = out["median_err"]
    out["monotone_increasing"] = bool(med[0] < med[1] < med[2])
    out["high_over_low"] = float(med[2] / med[0]) if med[0] > 0 else None
    if extra is not None:
        out["median_abs_A"] = [float(np.median(np.asarray(extra)[t == i])) for i in range(3)]
    return out


# ----------------------------------------------------------------------------- sections
def repro(model, data, rows):
    """Acceptance (1) and cross-checks against results/b4_test."""
    key = "gate.anchor_mass.f0.007812.anchor_only"
    st = capagg.level_cluster_stat(rows, key)
    mean, ci = capagg.fmt_level(st)
    tail32 = data["meta.tail32.f0.007812"]
    amp_mean = data["vec.f0.007812.amp"].mean(1)
    err = data[f"err.{key}"].mean(1)
    rho_ord = spearman_ord(np.log(tail32) + amp_mean, err)
    rho_avg = spearman(np.log(tail32) + amp_mean, err)
    out = dict(err_cluster_mean=mean, err_ci95=ci, err_ref=REF_REPRO[model]["err"],
               err_ok=mean[1:] == REF_REPRO[model]["err"][1:] or mean == "0" + REF_REPRO[model]["err"],
               rho_logT_plus_A=rho_ord, rho_logT_plus_A_avg=rho_avg, rho_ref=REF_REPRO[model]["rho"],
               rho_ok=abs(round(rho_ord, 3) - REF_REPRO[model]["rho"]) <= 0.001 + 1e-9,
               rho_logT=spearman_ord(np.log(tail32), err))
    out["err_ok"] = f"{st['estimate']:.4f}" == "0" + REF_REPRO[model]["err"]
    # per-window cross-check with the archived b4_test vectors
    arch = os.path.join(REPO, "results", "pod_results", "b4_test", model)
    worst = defaultdict(float)
    within = defaultdict(int)
    for w, (u, win) in enumerate(zip(data["meta.unit"], data["meta.window"])):
        z = np.load(os.path.join(arch, f"{u}.{win}.npz"))
        for tag in TAGS:
            pairs = {"err": (data[f"err.gate.anchor_mass.{tag}.anchor_only"][w], z[f"err.gate.anchor_mass.{tag}.anchor_only"]),
                     "amp_true": (data[f"vec.{tag}.amp"][w], z[f"vec.{tag}.amp_true"]),
                     "amp_gauss": (data[f"vec.{tag}.ahat_gauss"][w], z[f"vec.{tag}.amp_gauss"]),
                     "amp_lin": (data[f"vec.{tag}.xbar"][w], z[f"vec.{tag}.amp_lin"]),
                     "outside_share_true": (data[f"vec.{tag}.pi_hist"][w], z[f"vec.{tag}.outside_share_true"])}
            for name, (mine, ref) in pairs.items():
                d = float(np.max(np.abs(mine - ref)))
                worst[f"{name}.{tag}"] = max(worst[f"{name}.{tag}"], d)
                within[f"{name}.{tag}.le1e-4"] += int(d <= 1e-4)
                within[f"{name}.{tag}.le1e-6"] += int(d <= 1e-6)
        worst["unorm"] = max(worst["unorm"], float(np.max(np.abs(data["vec.unorm"][w] - z["vec.query_whitened_norm"]))))
    out["vs_archived_b4_test"] = dict(windows=int(len(data["meta.unit"])), max_abs=dict(worst),
                                      windows_within=dict(within))
    return out


def bounds_section(model, data):
    out = {}
    r = slice(1, None)
    for tag in TAGS:
        g = lambda k: data[f"vec.{tag}.{k}"][:, r].ravel()  # noqa: E731
        onorm = data["vec.onorm"][:, r].ravel()
        pi = g("pi")
        eps, rho, xbar, chi2 = g("eps"), g("rho"), g("xbar"), g("chi2")
        muerr = g("mu_err")
        cell = dict(rows=int(pi.size))
        viol, ratio, nonvac, rank = {}, {}, {}, {}

        def add(name, actual, bound, ratio_ok=None, nv=None):
            ex = actual - bound
            viol[name] = dict(n_violations=int((ex > TOL).sum()), max_excess=float(np.max(ex)))
            ok = actual > 1e-12 if ratio_ok is None else ratio_ok
            with np.errstate(divide="ignore", invalid="ignore"):
                rt = bound[ok] / actual[ok]
            ratio[name] = dict(**qs(rt), rows=int(ok.sum()), rows_excluded=int((~ok).sum()))
            rank[name] = spearman(bound, actual)
            if nv:
                nonvac[name] = {k: float(np.mean(bound < thr)) for k, thr in nv.items()}

        add("eq:cs-bound", muerr, g("cs_bound"), nv={"lt_2": 2.0})
        add("prop:bounded(a)", muerr, g("bounded_a"), nv={"lt_2": 2.0})
        viol["prop:bounded(b).rho_ge_0"] = dict(n_violations=int((rho < -TOL).sum()), min_rho=float(rho.min()))
        viol["prop:bounded(b).rho_le_eps2/2"] = dict(n_violations=int((rho - 0.5 * eps ** 2 > TOL).sum()),
                                                     max_excess=float(np.max(rho - 0.5 * eps ** 2)))
        viol["prop:bounded(b).rho_le_eps"] = dict(n_violations=int((rho - eps > TOL).sum()))
        for c in CENTERS:
            p = f"{c}."
            err = g(p + "err")
            dm = np.abs(g(p + "pihat") - pi)
            add(f"prop:normbound[{c}]", err, g(p + "normbound"), nv={"lt_2": 2.0, "lt_onorm": onorm})
            add(f"eq:normbound-vmax[{c}]", err, g(p + "normbound_vmax"), nv={"lt_2": 2.0, "lt_onorm": onorm})
            add(f"prop:bounded(c)[{c}]", err, g(p + "bounded_c"), nv={"lt_2": 2.0, "lt_onorm": onorm})
            add(f"eq:mass-tanh[{c}]", dm, g(p + "tanh_bound"), ratio_ok=dm > 1e-6)
            add(f"prop:bounded(b)-mass[{c}]", dm, g(p + "mass_bound_b"), ratio_ok=dm > 1e-6)
            me = np.abs(g(p + "mass_err_resid"))
            mel = np.abs(g(p + "mass_err_resid_log"))
            viol[f"eq:mass-err-residual[{c}]"] = dict(max_abs=float(me.max()), n_gt_tol=int((me > TOL).sum()),
                                                      max_abs_logdomain=float(mel.max()))
        cell.update(violations=viol, ratio_bound_over_actual=ratio, nonvacuous_fraction=nonvac,
                    spearman_bound_actual=rank)
        cell["eps"] = qs(eps)
        cell["maxabs_x"] = qs(g("maxabs_x"))
        cell["xbar"] = qs(xbar)
        cell["abs_xbar"] = qs(np.abs(xbar))
        cell["rho"] = qs(rho)
        cell["delta"] = qs(g("delta"))
        cell["chi2"] = qs(chi2)
        cell["sqrt_chi2"] = qs(np.sqrt(chi2))
        cell["sigma_v_over_vmax"] = qs(g("cs_bound") / np.maximum(np.sqrt(chi2), 1e-300))
        cell["onorm"] = qs(onorm)
        cell["mass_err_share_of_actual"] = dict(
            note="mass term |pi_hat - pi| ||mu_hat - nu|| / V_max over the actual error, kbar centre",
            **qs(np.abs(g("kbar.pihat") - pi) * g("munu") / np.maximum(g("kbar.err"), 1e-300)))
        out[tag] = cell
    return out


def terms_section(model, data, s10):
    out = {}
    r = slice(1, None)
    for tag in TAGS:
        g = lambda k: data[f"vec.{tag}.{k}"][:, r].ravel()  # noqa: E731
        na = g("na")
        err_om = g("err_om")
        cell = dict(identity_oracle_mass=dict(max_abs=float(np.max(np.abs(err_om - na))),
                                             frac_le_1e6=float(np.mean(np.abs(err_om - na) <= 1e-6))),
                    mean_a_table=float(data[f"vec.{tag}.na"].mean()),
                    mean_a_cluster=cluster_mean(data[f"vec.{tag}.na"].mean(1), data["meta.cluster"]))
        for c in CENTERS:
            p = f"{c}."
            err, rec, nb, ab = g(p + "err"), g(p + "rec_err"), g(p + "nb"), g(p + "ab")
            dif = np.abs(rec - err)
            ok = (na > 0) & (nb > 0)
            cos = ab[ok] / (na[ok] * nb[ok])
            ome = g(p + "err_ome")
            cell[c] = dict(
                identity=dict(max_abs=float(dif.max()), frac_le_1e6=float(np.mean(dif <= 1e-6)),
                              max_resid=float(g(p + "resid").max()),
                              pass_=bool(dif.max() <= 1e-5 and np.mean(dif <= 1e-6) >= 0.999)),
                mean_err_table=float(data[f"vec.{tag}.{c}.err"].mean()),
                mean_err_cluster=cluster_mean(data[f"vec.{tag}.{c}.err"].mean(1), data["meta.cluster"]),
                mean_b_cluster=cluster_mean(data[f"vec.{tag}.{c}.nb"].mean(1), data["meta.cluster"]),
                mean_b_table=float(data[f"vec.{tag}.{c}.nb"].mean()),
                cos=dict(median=float(np.median(cos)), q10=float(np.quantile(cos, .1)), q90=float(np.quantile(cos, .9)),
                         frac_neg=float(np.mean(cos < 0)), rows=int(ok.sum()), rows_excluded_zero_norm=int((~ok).sum())),
                oracle_mass_raises_error=float(np.mean(err_om > err * (1 + 1e-6) + 1e-9)),
                oracle_mean_raises_error=float(np.mean(ome > err * (1 + 1e-6) + 1e-9)),
                mean_oracle_mean_table=float(data[f"vec.{tag}.{c}.err_ome"].mean()),
                triangle=float(np.mean(err <= na + nb + 1e-6)))
        cell["mean_oracle_mass_table"] = float(data[f"vec.{tag}.err_om"].mean())
        dev = s10.get(f"{model}.{tag}")
        if dev:
            cell["dev_S10_direct64"] = dict(
                mean_a=dev["table_means"]["a_direct64_all"], mean_b=dev["table_means"]["b_direct64_all"],
                cos_median=dev["cos_direct64_all_rows"]["median_cos"], cos_frac_neg=dev["cos_direct64_all_rows"]["frac_cos_neg"],
                oracle_mass_raises=dev["oracle_mass_raises_error_direct64"],
                oracle_mean_raises=dev["oracle_mean_raises_error_direct64"])
        out[tag] = cell
    return out


def fullmass_section(model, data, rows, s10full):
    out = {}
    for tag in TAGS:
        err = data[f"err.gate.anchor_mass.{tag}.anchor_only"].mean(1)
        tail32 = data[f"meta.tail32.{tag}"]
        amp = data[f"vec.{tag}.amp"].mean(1)
        lhist = np.mean(np.log(np.maximum(data[f"vec.{tag}.pi_hist"], 1e-30)), 1)
        lfull = np.mean(np.log(np.maximum(data[f"vec.{tag}.pi"], 1e-30)), 1)
        le = np.log(err + 1e-9)
        cell = dict(windows=int(err.size),
                    rho_hist_b4=spearman_ord(np.log(tail32) + amp, err),
                    rho_hist_rows=spearman_ord(lhist, le), rho_full=spearman_ord(lfull, le),
                    rho_logT=spearman_ord(np.log(tail32), err),
                    average_rank=dict(rho_hist_b4=spearman(np.log(tail32) + amp, err), rho_hist_rows=spearman(lhist, le),
                                      rho_full=spearman(lfull, le), rho_logT=spearman(np.log(tail32), err)),
                    median_window_mean_pi=float(np.median(data[f"vec.{tag}.pi"].mean(1))),
                    median_window_mean_pi_hist=float(np.median(data[f"vec.{tag}.pi_hist"].mean(1))),
                    median_window_mean_pihat=float(np.median(data[f"vec.{tag}.kbar.pihat"].mean(1))),
                    median_window_mean_pihat_kbarO=float(np.median(data[f"vec.{tag}.kbarO.pihat"].mean(1))),
                    median_tail=float(np.median(tail32)))
        cell["drop_hist_to_full"] = cell["rho_hist_rows"] - cell["rho_full"]
        dev = s10full.get(f"{model}.{tag}")
        if dev:
            cell["dev_S10"] = dict(rho_hist=dev["rho_hist_b2"], rho_full=dev["rho_full"], drop=dev["drop_hist_to_full"])
        out[tag] = cell
    h = data["vec.h"]
    hw = h.mean(1)
    pos = data["meta.window"]
    out["h_distribution"] = dict(
        window_mean=dict(median=float(np.median(hw)), **qs(hw), min=float(hw.min()), mean=float(hw.mean()),
                         median_quarter=float(np.median(hw[pos == "quarter"])),
                         median_late=float(np.median(hw[pos == "late"]))),
        row=dict(median=float(np.median(h)), q10=float(np.quantile(h, .1)), min=float(h.min()),
                 frac_below_0p5=float(np.mean(h < .5)), median_rows_1_31=float(np.median(h[:, 1:]))))
    return out


def calibration_section(model, data):
    out = {}
    clusters_w = data["meta.cluster"]
    for tag in ("f0.007812", "f0.062500"):
        A = data[f"vec.{tag}.amp"][:, 1:]
        Ah = data[f"vec.{tag}.ahat_gauss"][:, 1:]
        cl_rows = np.repeat(clusters_w, A.shape[1])
        a, ah = A.ravel(), Ah.ravel()
        d = np.abs(a - ah)
        aw, ahw = A.mean(1), Ah.mean(1)
        dw = np.abs(aw - ahw)
        unorm = data["vec.unorm"][:, 1:].ravel()
        mx = data[f"vec.{tag}.maxabs_x"][:, 1:].ravel()
        dk3 = (data[f"vec.{tag}.kappa3_o"][:, 1:] - data["vec.kappa3"][:, 1:]).ravel()
        cell = dict(
            row=dict(abs_err=dict(median=float(np.median(d)), q90=float(np.quantile(d, .9)), q99=float(np.quantile(d, .99))),
                     abs_A=dict(median=float(np.median(np.abs(a))), q90=float(np.quantile(np.abs(a), .9))),
                     frac_err_gt_absA=float(np.mean(d > np.abs(a))), rows=int(a.size),
                     spearman_A_Ahat=spearman(a, ah)),
            window=dict(abs_err=dict(median=float(np.median(dw)), q90=float(np.quantile(dw, .9))),
                        abs_A=dict(median=float(np.median(np.abs(aw))), q90=float(np.quantile(np.abs(aw), .9))),
                        frac_err_gt_absA=float(np.mean(dw > np.abs(aw))), windows=int(aw.size),
                        spearman_A_Ahat_rows1_31=spearman(aw, ahw),
                        spearman_A_Ahat_32rows_b4=spearman_ord(data[f"vec.{tag}.amp"].mean(1), data[f"vec.{tag}.ahat_gauss"].mean(1)),
                        spearman_A_lin_32rows_b4=spearman_ord(data[f"vec.{tag}.amp"].mean(1), data[f"vec.{tag}.xbar"].mean(1))),
            ols_window=boot_ols(ahw, aw, clusters_w),
            ols_row=boot_ols(ah, a, cl_rows),
            calibration_line_window=binned(ahw, aw),
            calibration_line_row=binned(ah, a),
            bins=dict(unorm=tertile_medians(unorm, d, np.abs(a)), maxabs_x=tertile_medians(mx, d, np.abs(a)),
                      abs_dkappa3=tertile_medians(np.abs(dk3), d, np.abs(a))),
            dkappa3=qs(dk3), abs_dkappa3=qs(np.abs(dk3)),
        )
        # value-side first-order term
        covu = data[f"vec.{tag}.covu"][:, 1:].ravel()
        mue = data[f"vec.{tag}.mu_err"][:, 1:].ravel()
        res1 = data[f"vec.{tag}.mu_resid1"][:, 1:].ravel()
        ok = mue > 1e-12
        cell["value_first_order"] = dict(
            spearman_covu_muerr=spearman(covu, mue),
            ratio_covu_over_muerr=qs(covu[ok] / mue[ok]),
            r_mu_all_rows=dict(definition="||mu_i - mu_hat - Cov u_i|| / ||mu_i - mu_hat|| (lambda = 1, all rows 1..31)",
                               **qs(res1[ok] / mue[ok]), frac_above_0p5=float(np.mean(res1[ok] / mue[ok] > .5))),
            covu=qs(covu), mu_err=qs(mue))
        # log-odds distortion delta vs its cheap estimates (input for S42 panel (c))
        dl = data[f"vec.{tag}.delta"][:, 1:]
        cell["delta_estimates"] = dict(
            spearman_row=dict(lin=spearman(dl.ravel(), data[f"vec.{tag}.dhat_lin"][:, 1:].ravel()),
                              gauss=spearman(dl.ravel(), data[f"vec.{tag}.dhat_gauss"][:, 1:].ravel())),
            spearman_window=dict(lin=spearman(dl.mean(1), data[f"vec.{tag}.dhat_lin"][:, 1:].mean(1)),
                                 gauss=spearman(dl.mean(1), data[f"vec.{tag}.dhat_gauss"][:, 1:].mean(1))))
        if tag == "f0.007812":
            ref = REF_PROTO[model]
            got = dict(d_med=cell["row"]["abs_err"]["median"], d_q90=cell["row"]["abs_err"]["q90"],
                       a_med=cell["row"]["abs_A"]["median"], a_q90=cell["row"]["abs_A"]["q90"])
            rel = {k: abs(got[k] - ref[k]) / ref[k] for k in ref}
            cell["prototype_repro"] = dict(reference=ref, got=got, rel_dev=rel, pass_=bool(max(rel.values()) <= 0.05))
        out[tag] = cell
    return out


# ----------------------------------------------------------------------------- report
def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def markdown(rep):
    L = ["# S23 theory diagnostics on the test split (b6_theory_diag)", "",
         f"Windows: llama {rep['windows']['llama']}, qwen {rep['windows']['qwen']}; rows 1..31 per window for bounds, "
         "ratios and calibration; errors in units of V_max.  Source: rows_<model>.npz (float64 sweep).", ""]
    L += ["## (1) Reproduction", "", "| model | err 1/128 anchor_only (cluster mean) | ref | rho(log T + mean A, err) | ref | ok |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        r = rep["repro"][m]
        L.append(f"| {m} | {r['err_cluster_mean']} {r['err_ci95']} | {r['err_ref']} | {r['rho_logT_plus_A']:.4f} "
                 f"(avg-rank {r['rho_logT_plus_A_avg']:.4f}) | {r['rho_ref']:.3f} | {r['err_ok'] and r['rho_ok']} |")
    L += ["", "Cross-check with the archived b4_test vectors (max abs diff over all windows, 1/128):", ""]
    for m in MODELS:
        w = rep["repro"][m]["vs_archived_b4_test"]["max_abs"]
        L.append(f"- {m}: err {w['err.f0.007812']:.1e}, amp_true {w['amp_true.f0.007812']:.1e}, "
                 f"amp_gauss {w['amp_gauss.f0.007812']:.1e}, amp_lin {w['amp_lin.f0.007812']:.1e}, "
                 f"outside_share {w['outside_share_true.f0.007812']:.1e}, ||u|| {w['unorm']:.1e}")
    L += ["", "## (2)/(6) Violations (actual - bound > 1e-6) and identity residuals", "",
          "| model | m/N | check | violations | max excess |", "|---|---|---|---|---|"]
    for m in MODELS:
        for tag in TAGS:
            for k, v in rep["bounds"][m][tag]["violations"].items():
                if "n_violations" in v:
                    L.append(f"| {m} | {LABEL[tag]} | {k} | {v['n_violations']} | "
                             f"{v.get('max_excess', v.get('min_rho', float('nan'))):.2e} |")
                else:
                    L.append(f"| {m} | {LABEL[tag]} | {k} | {v['n_gt_tol']} | max |resid| {v['max_abs']:.1e} |")
    L += ["", "## (3)/(6) Tightness: bound / actual (median [q25, q75], q10-q90) and non-vacuous fractions", "",
          "| model | m/N | bound | median | IQR | q10 | q90 | Spearman(bound, actual) | bound < 2 | bound < ||o||/Vmax |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for tag in TAGS:
            c = rep["bounds"][m][tag]
            for k, v in c["ratio_bound_over_actual"].items():
                nv = c["nonvacuous_fraction"].get(k, {})
                L.append(f"| {m} | {LABEL[tag]} | {k} | {f3(v['q50'])} | [{f3(v['q25'])}, {f3(v['q75'])}] | {f3(v['q10'])} | "
                         f"{f3(v['q90'])} | {f3(c['spearman_bound_actual'][k])} | {f3(nv.get('lt_2'))} | {f3(nv.get('lt_onorm'))} |")
    L += ["", "eps_i = max_O |x_ij - xbar_i| and related (rows 1..31):", "",
          "| model | m/N | eps median [q10, q90] | max_O |x_ij| median | |xbar| median | rho median | sqrt(chi2) median |",
          "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for tag in TAGS:
            c = rep["bounds"][m][tag]
            L.append(f"| {m} | {LABEL[tag]} | {c['eps']['q50']:.2f} [{c['eps']['q10']:.2f}, {c['eps']['q90']:.2f}] | "
                     f"{c['maxabs_x']['q50']:.2f} | {c['abs_xbar']['q50']:.3f} | {c['rho']['q50']:.3f} | {c['sqrt_chi2']['q50']:.2f} |")
    L += ["", "## (4) Tail-share correlations on the test split, two mass conventions", "",
          "| model | m/N | rho(log T) | rho hist (b4 T3) | rho hist (rows) | rho full mass | hist - full | dev hist | dev full |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for tag in TAGS:
            c = rep["fullmass_corr_test"][m][tag]
            dv = c.get("dev_S10", {})
            L.append(f"| {m} | {LABEL[tag]} | {c['rho_logT']:.3f} | {c['rho_hist_b4']:.3f} | {c['rho_hist_rows']:.3f} | "
                     f"{c['rho_full']:.3f} | {c['drop_hist_to_full']:.3f} | {f3(dv.get('rho_hist'))} | {f3(dv.get('rho_full'))} |")
    L += ["", "h_i (full-softmax mass on the history), test:", ""]
    for m in MODELS:
        h = rep["fullmass_corr_test"][m]["h_distribution"]
        L.append(f"- {m}: window-mean median {h['window_mean']['median']:.3f} (q10 {h['window_mean']['q10']:.3f}; quarter "
                 f"{h['window_mean']['median_quarter']:.3f}, late {h['window_mean']['median_late']:.3f}); rows with h<.5: "
                 f"{h['row']['frac_below_0p5']:.3f}")
    L += ["", "## (5) Proposition 1 terms (rows 1..31)", "",
          "| model | m/N | centre | identity max|diff| | frac<=1e-6 | mean ||a|| | mean ||b|| | cos median [q10,q90] | cos<0 | "
          "oracle mass raises | oracle mean raises | dev cos median | dev cos<0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for tag in TAGS:
            c = rep["prop1_terms"][m][tag]
            dv = c.get("dev_S10_direct64", {})
            for ce in CENTERS:
                x = c[ce]
                L.append(f"| {m} | {LABEL[tag]} | {ce} | {x['identity']['max_abs']:.1e} | {x['identity']['frac_le_1e6']:.4f} | "
                         f"{c['mean_a_table']:.4f} | {x['mean_b_table']:.4f} | {x['cos']['median']:.3f} "
                         f"[{x['cos']['q10']:.2f}, {x['cos']['q90']:.2f}] | {x['cos']['frac_neg']:.3f} | "
                         f"{x['oracle_mass_raises_error']:.3f} | {x['oracle_mean_raises_error']:.3f} | "
                         f"{f3(dv.get('cos_median')) if ce == 'kbar' else '-'} | {f3(dv.get('cos_frac_neg')) if ce == 'kbar' else '-'} |")
    L += ["", "## (7) Gaussian estimate: error and calibration (A = history-conditional amplification)", ""]
    for tag in ("f0.007812", "f0.062500"):
        L += [f"m/N = {LABEL[tag]}", "",
              "| model | row |A-Ahat| med / q90 | row |A| med / q90 | rows err>|A| | window |A-Ahat| med / q90 | "
              "OLS window slope [CI] | intercept | OLS row slope [CI] | rho(A,Ahat) window (32 rows) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            c = rep["gauss_calibration"][m][tag]
            ow, orow = c["ols_window"], c["ols_row"]
            L.append(f"| {m} | {c['row']['abs_err']['median']:.3f} / {c['row']['abs_err']['q90']:.2f} | "
                     f"{c['row']['abs_A']['median']:.3f} / {c['row']['abs_A']['q90']:.2f} | {c['row']['frac_err_gt_absA']:.3f} | "
                     f"{c['window']['abs_err']['median']:.3f} / {c['window']['abs_err']['q90']:.2f} | "
                     f"{ow['slope']:.3f} [{ow['slope_ci95'][0]:.3f}, {ow['slope_ci95'][1]:.3f}] | {ow['intercept']:.3f} | "
                     f"{orow['slope']:.3f} [{orow['slope_ci95'][0]:.3f}, {orow['slope_ci95'][1]:.3f}] | "
                     f"{c['window']['spearman_A_Ahat_32rows_b4']:.3f} |")
        L += ["", "Median |A-Ahat| by tertile (low, mid, high) of the binning variable (rows 1..31):", ""]
        for m in MODELS:
            b = rep["gauss_calibration"][m][tag]["bins"]
            L.append(f"- {m}: ||u_i|| {', '.join(f'{x:.3f}' for x in b['unorm']['median_err'])}; "
                     f"max_O |x_ij| {', '.join(f'{x:.3f}' for x in b['maxabs_x']['median_err'])}; "
                     f"|kappa3_O - kappa3| {', '.join(f'{x:.3f}' for x in b['abs_dkappa3']['median_err'])}")
        L += ["", "Value-side first-order term Cov_qhat(v,w) u_i (rows 1..31):", ""]
        for m in MODELS:
            v = rep["gauss_calibration"][m][tag]["value_first_order"]
            L.append(f"- {m}: Spearman(||Cov u||, ||mu - mu_hat||) {v['spearman_covu_muerr']:.3f}; ratio median "
                     f"{v['ratio_covu_over_muerr']['q50']:.3f} [{v['ratio_covu_over_muerr']['q25']:.3f}, "
                     f"{v['ratio_covu_over_muerr']['q75']:.3f}]; unexplained fraction r_mu median "
                     f"{v['r_mu_all_rows']['q50']:.3f} [{v['r_mu_all_rows']['q25']:.3f}, {v['r_mu_all_rows']['q75']:.3f}]")
        L.append("")
    if rep.get("lambda_rate"):
        L += ["## (8) lambda rate (64 stratified windows per model, float64; see lambda_rate.json)", "",
              "| model | slope A median [IQR] | in [2.5,3.5] | slope mu median [IQR] | in [1.5,2.5] | r_A median [IQR] | "
              "Y = 1/r_A median | r_mu (Z) median [IQR] |", "|---|---|---|---|---|---|---|---|"]
        for m, c in rep["lambda_rate"]["budgets"]["f0.007812"].items():
            L.append(f"| {m} | {c['slope_A']['median']:.2f} [{c['slope_A']['q25']:.2f}, {c['slope_A']['q75']:.2f}] | "
                     f"{c['slope_A']['frac_in_2p5_3p5']:.3f} | {c['slope_mu']['median']:.2f} [{c['slope_mu']['q25']:.2f}, "
                     f"{c['slope_mu']['q75']:.2f}] | {c['slope_mu']['frac_in_1p5_2p5']:.3f} | {c['r_A']['median']:.2f} "
                     f"[{c['r_A']['q25']:.2f}, {c['r_A']['q75']:.2f}] | {c['third_term_share_Y']['median']:.3f} | "
                     f"{c['r_mu']['median']:.3f} [{c['r_mu']['q25']:.3f}, {c['r_mu']['q75']:.3f}] |")
        L.append("")
    if rep.get("f32_vs_f64"):
        L += ["## float32 vs float64 (sampled windows; see f32_vs_f64.json)", "", f"```\n{json.dumps(rep['f32_vs_f64']['summary'], indent=1)}\n```", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory with rows_<model>.npz, <model>/summary.jsonl (+ optional json)")
    ap.add_argument("--out", default="", help="output directory (default: --dir)")
    args = ap.parse_args()
    out_dir = args.out or args.dir
    os.makedirs(out_dir, exist_ok=True)
    s10 = json.load(open(os.path.join(REPO, "results", "round1", "S10", "prop1_terms_dev.json")))["results"]
    s10full = json.load(open(os.path.join(REPO, "results", "round1", "S10", "fullmass_corr_dev.json")))["results"]
    rep = dict(conventions=__doc__.split("Usage")[0].strip(), windows={}, repro={}, bounds={}, prop1_terms={},
               fullmass_corr_test={}, gauss_calibration={})
    for m in MODELS:
        data, rows = load(args.dir, m)
        rep["windows"][m] = len(rows)
        rep["repro"][m] = repro(m, data, rows)
        rep["bounds"][m] = bounds_section(m, data)
        rep["prop1_terms"][m] = terms_section(m, data, s10)
        rep["fullmass_corr_test"][m] = fullmass_section(m, data, rows, s10full)
        rep["gauss_calibration"][m] = calibration_section(m, data)
        print(json.dumps(dict(model=m, done=True)), flush=True)
    for extra in ("lambda_rate", "f32_vs_f64"):
        p = os.path.join(args.dir, f"{extra}.json")
        if os.path.exists(p):
            rep[extra] = json.load(open(p))
    # acceptance summary
    acc = {}
    for m in MODELS:
        v = rep["bounds"][m]
        nviol = sum(x.get("n_violations", 0) for tag in TAGS for x in v[tag]["violations"].values())
        mass_err_max = max(x["max_abs"] for tag in TAGS for k, x in v[tag]["violations"].items() if k.startswith("eq:mass-err"))
        ident = all(rep["prop1_terms"][m][tag][c]["identity"]["pass_"] for tag in TAGS for c in CENTERS)
        om = max(rep["prop1_terms"][m][tag]["identity_oracle_mass"]["max_abs"] for tag in TAGS)
        acc[m] = dict(a1_repro=bool(rep["repro"][m]["err_ok"] and rep["repro"][m]["rho_ok"]),
                      a2_a6_bound_violations=int(nviol), a2_mass_err_residual_max=float(mass_err_max),
                      a2_mass_err_le_1e6=bool(mass_err_max <= 1e-6),
                      a5_identity_pass=bool(ident), a5_oracle_mass_equals_a_max=float(om),
                      a7_prototype_pass=rep["gauss_calibration"][m]["f0.007812"]["prototype_repro"]["pass_"])
    rep["acceptance"] = acc
    with open(os.path.join(out_dir, "aggregate.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    with open(os.path.join(out_dir, "aggregate.md"), "w") as fh:
        fh.write(markdown(rep))
    print(json.dumps(acc, indent=1))


if __name__ == "__main__":
    main()
