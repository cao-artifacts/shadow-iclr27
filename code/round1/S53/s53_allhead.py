#!/usr/bin/env python3
"""Plan step S53: verdict of the pre-registered relative criteria (results/round1/S53/prereg.json) on the all-head
audit of S36, every number S53 writes into the manuscript, the App. C table tab:app_allhead and the data of
fig_app_allhead.

Inputs (read only)
  results/round1/S36/allhead/<model>/pairs.jsonl     one row per query-head x layer pair (primary source)
  results/round1/S36/allhead/<model>/summary.jsonl   test window rows (window-level statistics)
  results/round1/S36/aggregate.json                   cluster-bootstrap intervals (s53_inputs, A_ci, ...), checks
  results/round1/S53/prereg.json                      the rule (written before this script ran)
Every statistic that can be recomputed from pairs.jsonl or summary.jsonl is recomputed here and asserted equal to
the value in aggregate.json (so a number in the paper is found in the per-pair / per-window files); intervals come
from aggregate.json (code/round1/S36/s36_aggregate.py).

Outputs (--out, default results/round1/S53)
  verdict.json / verdict.md      criteria per model, sensitivity variants, verdict, branch
  numbers.json / numbers.md      formatted numbers, claims (tex file, exact snippet, source), decisions for wording
  figure_data.json               data of fig_app_allhead (figures/make_appendix_figures.py)
  tab_app_allhead.tex            App. C table (between '% S53:BEGIN/END tab_app_allhead' in tex/appendix.tex)

  --apply-tex   write the table into tex/appendix.tex between its markers
  --check-tex   every claim snippet present in its tex file (whitespace-normalised), the table verbatim, retired
                two-head phrases absent from the edited sentences; exit 1 on failure
Deterministic: a rerun is byte-identical.
    source code/env.sh; python3 code/round1/S53/s53_allhead.py [--check-tex]
"""
import argparse
import json
import os
import re
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
from rankstats import spearman  # noqa: E402

MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
HQ = {"llama": 24, "qwen": 32}
S36 = "results/round1/S36"
AGG = S36 + "/aggregate.json"
PAIRS = S36 + "/allhead/%s/pairs.jsonl"
WIN = S36 + "/allhead/%s/summary.jsonl"
PREREG = "results/round1/S53/prereg.json"
S12 = "results/round1/S12/aggregate.json"
THR_A, TOL_ERR, TOL_SHARE, DROP_A, DROP_B = 0.003, 0.001, 0.05, 0.10, 0.05
ESS_BINS = (1, 2, 4, 8, 16, 32, np.inf)
G = {"full": "local.r8.exactexp", "gate": "gate.anchor_mass.f0.015625.anchor_only"}
FIG_XLIM = {"d_rf": (-0.004, 0.016), "d_rg": (-0.08, 0.02)}   # fig_app_allhead (a), (b); the figure reads them


# ------------------------------------------------------------------ formatting (paper conventions)
def _nz(s):
    return re.sub(r"^(-?)0\.", r"\1.", s)


def f(x, d):
    return _nz("%.*f" % (d, x))


def fs(x, d):
    s = f(x, d)
    return s if s.startswith("-") else "+" + s


def pct(x):
    return "%d\\%%" % int(round(100.0 * x + 1e-9))


def ci(c, d):
    return "[%s,%s]" % (f(c[0], d), f(c[1], d))


def cis(c, d):
    return "[%s,%s]" % (fs(c[0], d), fs(c[1], d))


def load_json(repo, rel):
    with open(os.path.join(repo, rel)) as fh:
        return json.load(fh)


def load_jsonl(repo, rel):
    with open(os.path.join(repo, rel)) as fh:
        return [json.loads(line) for line in fh]


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


# ------------------------------------------------------------------ per model
def window_stats(repo, m, fixed_set):
    """Window-level statistics from summary.jsonl (test rows)."""
    gate, full, ang, em, fx, grp_union = [], [], [], [], [], {}
    pair_em = {}
    with open(os.path.join(repo, WIN % m)) as fh:
        for line in fh:
            x = json.loads(line)
            if x["split"] != "test":
                continue
            key = (x["layer"], x["head"])
            e, s = x["err_mean"], x["scalars"]
            gate.append(e[G["gate"]])
            full.append(e[G["full"]])
            ang.append(s["f0.007812.maxang"])
            fx.append(key in fixed_set)
            pair_em.setdefault(key, []).append(s["f0.007812.energy"] - s["f0.007812.mass"])
            grp_union.setdefault(key, []).append(s["gqa.f0.007812.union"])
    gate, full, ang, fx = map(np.asarray, (gate, full, ang, fx))
    em_med = {k: float(np.median(v)) for k, v in pair_em.items()}
    kv_size = HQ[m] // 8
    groups = {}
    for (li, h), v in grp_union.items():
        groups.setdefault((li, h // kv_size), []).append(float(np.nanmean(v)))
    gq = np.array([np.mean(v) for _, v in sorted(groups.items())])
    return dict(n=int(gate.size), n_fixed=int(fx.sum()),
                rho=float(spearman(gate, full)), rho_fixed=float(spearman(gate[fx], full[fx])),
                ang_lt30=float((ang < 30).mean()), ang_lt30_fixed=float((ang[fx] < 30).mean()),
                pairs_E_gt_M=float(np.mean([v > 0 for v in em_med.values()])),
                pairs_E_gt_M_fixed=float(np.mean([em_med[k] > 0 for k in fixed_set])),
                gqa_union_p50=float(np.median(gq)), gqa_groups=int(gq.size), gqa_group_size=kv_size)


def model_block(repo, m, agg):
    P = load_jsonl(repo, PAIRS % m)
    a = agg["models"][m]
    s53 = a["s53_inputs"]
    arr = lambda k: np.array([p[k] for p in P], float)  # noqa: E731
    fixed = np.array([p["fixed_head"] for p in P])
    assert fixed.sum() == 2 * len({p["layer"] for p in P})
    assert set(p["head"] for p in P if p["fixed_head"]) == {0, HQ[m] // 2}
    d_rf, d_rg, ess = arr("d_rf"), arr("d_rg"), arr("ess_test_p50")
    full, gate = arr("test.full"), arr("test.gate")
    Ew, Mw, E, M = arr("Ew1/128"), arr("Mw1/128"), arr("E1/128"), arr("M1/128")
    okA, okB = d_rf <= THR_A, d_rg < 0
    okX = okA & okB
    layers = np.array([p["layer"] for p in P])
    out = dict(model=NAME[m], pairs=len(P), fixed_pairs=int(fixed.sum()))
    # --- shares
    sh = dict(A_all=okA.mean(), A_fixed=okA[fixed].mean(), B_all=okB.mean(), B_fixed=okB[fixed].mean(),
              X_all=okX.mean(), X_fixed=okX[fixed].mean())
    for k in ("A_all", "A_fixed", "B_all", "B_fixed", "X_all", "X_fixed"):
        assert close(sh[k], s53[k], 6e-5), (m, k, sh[k], s53[k])
    assert close(sh["A_all"], a["A"], 6e-5) and close(sh["B_all"], a["B"], 6e-5) and close(sh["X_all"], a["X"], 6e-5)
    out["shares"] = {k: round(float(v), 6) for k, v in sh.items()}
    out["shares_ci"] = dict(A_all=a["A_ci"], B_all=a["B_ci"], X_all=a["X_ci"],
                            A_fixed=s53["A_fixed_ci"], B_fixed=s53["B_fixed_ci"])
    out["counts"] = dict(n_A=int(okA.sum()), n_B=int(okB.sum()), n_X=int(okX.sum()), fail_A=int((~okA).sum()),
                         fail_B=int((~okB).sum()), fail_X=int((~okX).sum()), gt_005=int((d_rf > 0.005).sum()),
                         fixed_fail_A=int((~okA[fixed]).sum()), fixed_fail_B=int((~okB[fixed]).sum()),
                         full_worse_than_global=int((arr("d_fg") >= 0).sum()))
    assert out["counts"]["gt_005"] == a["gt_005"] and out["counts"]["fail_X"] == a["exceptions"]["n_fail"]
    assert out["counts"]["fail_A"] == a["exceptions"]["n_fail_A"] and out["counts"]["fail_B"] == a["exceptions"]["n_fail_B"]
    # --- medians (criterion 1)
    med = {}
    for name, v, key in (("d_rf", d_rf, "median_d_rf"), ("d_rg", d_rg, "median_d_rg"),
                         ("E", Ew, "median_E128_weighted"), ("M", Mw, "median_M128_weighted")):
        al, fx = float(np.median(v)), float(np.median(v[fixed]))
        tol = 1.5e-6 if name.startswith("d_") else 6e-6   # pairs.jsonl rounds E/M to 5 decimals
        assert close(al, s53[key]["all"], tol) and close(fx, s53[key]["fixed"], tol), (m, name, al, s53[key]["all"])
        med[name] = dict(all=al, fixed=fx, fixed_ci=s53[key]["fixed_ci"], all_ci=s53[key]["all_ci"], diff=al - fx)
    out["medians"] = med
    # unweighted E, M (sensitivity S1) and the per-pair medians used in the text
    out["E_unweighted"] = dict(all=float(np.median(E)), fixed=float(np.median(E[fixed])))
    out["M_unweighted"] = dict(all=float(np.median(M)), fixed=float(np.median(M[fixed])))
    assert close(out["E_unweighted"]["all"], a["energy"]["1/128"]["p50"], 1.5e-5)
    assert close(out["M_unweighted"]["all"], a["mass"]["1/128"]["p50"], 1.5e-5)
    # --- exceptions and ESS strata (fallback support / scope boundary)
    strata = []
    for lo, hi in zip(ESS_BINS[:-1], ESS_BINS[1:]):
        s = (ess >= lo) & (ess < hi)
        strata.append(dict(ess="[%g,%s)" % (lo, "inf" if np.isinf(hi) else "%g" % hi), n=int(s.sum()),
                           A=float(okA[s].mean()), B=float(okB[s].mean()), X=float(okX[s].mean()),
                           full_p50=float(np.median(full[s])), gate_p50=float(np.median(gate[s])),
                           d_rf_p50=float(np.median(d_rf[s]))))
    for s_new, s_old in zip(strata, a["ess_strata"]):
        assert s_new["n"] == s_old["n"] and close(s_new["X"], s_old["X"], 6e-5) and close(s_new["full_p50"], s_old["full_p50"], 1.5e-6)
    out["ess_strata"] = strata
    lay = sorted(set(layers.tolist()))
    fail_share = {li: float((~okX[layers == li]).mean()) for li in lay}
    out["layers_fail_ge_50pct"] = [li for li in lay if fail_share[li] >= 0.5]
    assert out["layers_fail_ge_50pct"] == a["exceptions"]["layers_fail_ge_50pct"]
    out["layers_failB"] = sorted(((li, int((~okB[layers == li]).sum())) for li in lay if (~okB[layers == li]).sum() >= 3),
                                 key=lambda t: (-t[1], t[0]))
    out["ess_fail_p50"], out["ess_pass_p50"] = float(np.median(ess[~okX])), float(np.median(ess[okX]))
    assert close(out["ess_fail_p50"], a["exceptions"]["ess_fail"]["p50"], 1.5e-4)
    out["ess_failB_p50"] = float(np.median(ess[~okB]))
    out["rho"] = dict(d_rf_log_ess=float(spearman(d_rf, np.log(ess))),
                      rel_log_ess=float(spearman(d_rf / full, np.log(ess))),
                      full_log_ess=float(spearman(full, np.log(ess))))
    assert close(out["rho"]["d_rf_log_ess"], a["rho_d_rf_log_ess"], 6e-4)
    assert close(out["rho"]["rel_log_ess"], a["rho_rel_loss_log_ess"], 6e-4)
    out["worst"] = [dict(layer=int(layers[i]), head=int(P[i]["head"]), d_rf=float(d_rf[i]), ess=float(ess[i]))
                    for i in np.argsort(-d_rf)[:3]]
    out["worst_rg"] = [dict(layer=int(layers[i]), head=int(P[i]["head"]), d_rg=float(d_rg[i]), ess=float(ess[i]))
                       for i in np.argsort(-d_rg)[:3]]
    # --- energy against mass, capture, sink
    out["E_p50"], out["M_p50"] = out["E_unweighted"]["all"], out["M_unweighted"]["all"]
    rc, rcn = arr("s25.1/128.relcap"), arr("s25.1/128.relcap_ns")
    out["relcap_ge08"] = dict(all=float((rc >= 0.8).mean()), fixed=float((rc[fixed] >= 0.8).mean()),
                              all_nosink=float((rcn >= 0.8).mean()), fixed_nosink=float((rcn[fixed] >= 0.8).mean()),
                              p50=float(np.median(rc)), p50_nosink=float(np.median(rcn)))
    assert close(out["relcap_ge08"]["all"], a["s25"]["1/128"]["pairs_relcap_ge08"], 6e-5)
    sink = arr("sink_pi")
    out["sink"] = dict(p50=float(np.median(sink)), gt_half=float((sink > 0.5).mean()))
    assert close(out["sink"]["p50"], a["sink"]["history_mass_pos0_3"]["p50"], 1.5e-5)
    # --- pair level Spearman gate vs diagnostic
    out["rho_pair_gate_diag"] = float(spearman(gate, full))
    assert close(out["rho_pair_gate_diag"], a["spearman_gate_vs_diag"]["pair_level"], 6e-5)
    # --- dev (auxiliary)
    dv_rf, dv_rg = arr("dev_d_rf"), arr("dev_d_rg")
    out["dev"] = dict(A_all=float((dv_rf <= THR_A).mean()), A_fixed=float((dv_rf[fixed] <= THR_A).mean()),
                      B_all=float((dv_rg < 0).mean()), B_fixed=float((dv_rg[fixed] < 0).mean()),
                      rho_test_dev_d_rf=float(spearman(d_rf, dv_rf)))
    assert close(out["dev"]["A_all"], a["dev"]["A"], 6e-5) and close(out["dev"]["B_all"], a["dev"]["B"], 6e-5)
    # --- window level
    fixed_set = {(p["layer"], p["head"]) for p in P if p["fixed_head"]}
    w = window_stats(repo, m, fixed_set)
    sg = a["spearman_gate_vs_diag"]
    assert w["n"] == sg["n_windows"] and close(w["rho"], sg["window_level"], 6e-5) and close(w["rho_fixed"], sg["window_level_fixed_heads"], 6e-5)
    assert close(w["ang_lt30"], a["angles_1_128"]["windows_maxang_lt30"], 6e-5)
    assert close(w["pairs_E_gt_M"], a["pairs_E_gt_M"]["1/128"], 6e-5)
    assert close(w["gqa_union_p50"], a["gqa_union"]["1/128"]["union_over_m"]["p50"], 1.5e-5)
    w["rho_ci"] = sg["window_level_ci"]
    out["windows"] = w
    # --- figure data
    out["fig_outside"] = {k: int(((v < FIG_XLIM[k][0]) | (v > FIG_XLIM[k][1])).sum()) for k, v in (("d_rf", d_rf), ("d_rg", d_rg))}
    # the fixed heads of this run against the archived two-head analysis (S12, archived geometry)
    s12 = [p for p in load_json(repo, S12)["pairs"] if p["model"] == m]
    s12v = {(p["layer"], p["q_head"]): p["test"] for p in s12}
    fx_rows = [p for p in P if p["fixed_head"]]
    assert set(s12v) == {(p["layer"], p["head"]) for p in fx_rows}
    dmax = max(max(abs(p["d_rf"] - s12v[(p["layer"], p["head"])]["d_rf"]), abs(p["d_rg"] - s12v[(p["layer"], p["head"])]["d_rg"]))
               for p in fx_rows)
    s12A = np.mean([v["d_rf"] <= THR_A for v in s12v.values()])
    s12B = np.mean([v["d_rg"] < 0 for v in s12v.values()])
    assert s12A == sh["A_fixed"] and s12B == sh["B_fixed"]
    out["fixed_vs_S12"] = dict(max_abs_diff_d=dmax, A_S12=float(s12A), B_S12=float(s12B), shares_equal=True)
    out["_fig"] = dict(layer=layers.tolist(), head=[p["head"] for p in P], fixed=fixed.tolist(),
                       d_rf=[round(float(x), 7) for x in d_rf], d_rg=[round(float(x), 7) for x in d_rg],
                       ess=[round(float(x), 4) for x in ess])
    return out


# ------------------------------------------------------------------ rule
def evaluate(mb):
    res = {}
    for m in MODELS:
        b = mb[m]
        c1 = {}
        for name, tol in (("d_rf", TOL_ERR), ("d_rg", TOL_ERR), ("E", TOL_SHARE), ("M", TOL_SHARE)):
            x = b["medians"][name]
            inside = x["fixed_ci"][0] <= x["all"] <= x["fixed_ci"][1]
            within = abs(x["diff"]) <= tol
            c1[name] = dict(all=x["all"], fixed=x["fixed"], fixed_ci=x["fixed_ci"], diff=x["diff"], tol=tol,
                            inside_ci=bool(inside), within_tol=bool(within), holds=bool(inside or within))
        sh = b["shares"]
        c2 = dict(A_all=sh["A_all"], A_fixed=sh["A_fixed"], bound=sh["A_fixed"] - DROP_A, holds=bool(sh["A_all"] >= sh["A_fixed"] - DROP_A))
        c3 = dict(B_all=sh["B_all"], B_fixed=sh["B_fixed"], bound=sh["B_fixed"] - DROP_B, holds=bool(sh["B_all"] >= sh["B_fixed"] - DROP_B))
        res[m] = dict(criterion_1=dict(stats=c1, holds=all(v["holds"] for v in c1.values())),
                      criterion_2=c2, criterion_3=c3)
        res[m]["holds"] = bool(res[m]["criterion_1"]["holds"] and c2["holds"] and c3["holds"])
    verdict = "representative" if all(res[m]["holds"] for m in MODELS) else "fallback"
    return res, verdict


def sensitivity(mb):
    s1 = {}
    for m in MODELS:
        b = mb[m]
        s1[m] = dict(E_diff=b["E_unweighted"]["all"] - b["E_unweighted"]["fixed"],
                     M_diff=b["M_unweighted"]["all"] - b["M_unweighted"]["fixed"])
        s1[m]["holds"] = bool(abs(s1[m]["E_diff"]) <= TOL_SHARE and abs(s1[m]["M_diff"]) <= TOL_SHARE)
    # S2 pooled
    d = {k: np.concatenate([np.array(mb[m]["_fig"][k]) for m in MODELS]) for k in ("d_rf", "d_rg")}
    fx = np.concatenate([np.array(mb[m]["_fig"]["fixed"]) for m in MODELS])
    okA, okB = d["d_rf"] <= THR_A, d["d_rg"] < 0
    s2 = dict(A_all=float(okA.mean()), A_fixed=float(okA[fx].mean()), B_all=float(okB.mean()), B_fixed=float(okB[fx].mean()),
              med_d_rf_diff=float(np.median(d["d_rf"]) - np.median(d["d_rf"][fx])),
              med_d_rg_diff=float(np.median(d["d_rg"]) - np.median(d["d_rg"][fx])))
    s2["holds"] = bool(s2["A_all"] >= s2["A_fixed"] - DROP_A and s2["B_all"] >= s2["B_fixed"] - DROP_B
                       and abs(s2["med_d_rf_diff"]) <= TOL_ERR and abs(s2["med_d_rg_diff"]) <= TOL_ERR)
    s3 = {}
    for m in MODELS:
        dv = mb[m]["dev"]
        s3[m] = dict(dv, holds=bool(dv["A_all"] >= dv["A_fixed"] - DROP_A and dv["B_all"] >= dv["B_fixed"] - DROP_B))
    return dict(S1_unweighted_shares=s1, S2_pooled=s2, S3_dev_split=s3)


def decisions(mb):
    """Conditions of the wording (prereg 'diffuse_claim_support')."""
    dd = {}
    for m in MODELS:
        b = mb[m]
        st = {s["ess"]: s for s in b["strata"]} if "strata" in b else {s["ess"]: s for s in b["ess_strata"]}
        lo, mid = st["[1,2)"], st["[8,16)"]
        dd[m] = dict(ess_fail_gt_pass=bool(b["ess_fail_p50"] > b["ess_pass_p50"]),
                     X_low_gt_mid=bool(lo["X"] > mid["X"]),
                     errors_high=bool(mid["full_p50"] > lo["full_p50"] and mid["gate_p50"] > lo["gate_p50"]))
    return dict(diffuse_clause=all(v["ess_fail_gt_pass"] and v["X_low_gt_mid"] for v in dd.values()),
                both_errors_high_clause=all(v["errors_high"] for v in dd.values()), per_model=dd)


# ------------------------------------------------------------------ table
def table(mb, agg):
    L = ["\\begin{table}[t]", "\\centering",
         "\\caption{\\textbf{All query heads against the two fixed heads} (test split, $m=N/128$, $r=8$; per-pair values "
         "averaged as in \\cref{fig:layers}(b)). All: the 672 (Llama-3.2-3B) and 1{,}152 (Qwen3-8B-Base) head-layer pairs; "
         "fixed: heads $0$ and $H_q/2$ of every layer in the same run. Shares and medians are over pairs, with 95\\% "
         "cluster-bootstrap intervals (one resample of the 20 test items applied to every pair). $\\Delta_{\\mathrm{full}}$: "
         "restricted minus full-history basis; $\\Delta_{\\mathrm{glob}}$: restricted minus global basis; $E$, $M$: energy "
         "and mass shares of the top $N/128$ keys. The criterion column gives the thresholds fixed before the run (CI: "
         "the interval of the fixed heads; the row of $M$ applies the margin set for $E$); each criterion holds in both models. The last row is the Spearman correlation between the gate error at $m=N/64$ and the "
         "diagnostic error over all test windows.}",
         "\\label{tab:app_allhead}", "\\vspace{2mm}", "\\small", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{llll}", "\\toprule",
         "Statistic & All pairs & Fixed heads & Criterion \\\\", "\\midrule"]
    for m in MODELS:
        b = mb[m]
        sh, ci_, md = b["shares"], b["shares_ci"], b["medians"]
        w = b["windows"]
        L.append("\\multicolumn{4}{l}{\\emph{%s} (%s and %d pairs)} \\\\" % (
            NAME[m], "{:,}".format(b["pairs"]).replace(",", "{,}"), b["fixed_pairs"]))
        L.append("Share with $\\Delta_{\\mathrm{full}} \\le .003$ & $%s$ $%s$ & $%s$ $%s$ & all $\\ge$ fixed $-.10$ \\\\" % (
            f(sh["A_all"], 3), ci(ci_["A_all"], 3), f(sh["A_fixed"], 3), ci(ci_["A_fixed"], 3)))
        L.append("Share with $\\Delta_{\\mathrm{glob}} < 0$ & $%s$ $%s$ & $%s$ $%s$ & all $\\ge$ fixed $-.05$ \\\\" % (
            f(sh["B_all"], 3), ci(ci_["B_all"], 3), f(sh["B_fixed"], 3), ci(ci_["B_fixed"], 3)))
        for name, lab, d, tol in (("d_rf", "Median $\\Delta_{\\mathrm{full}}$", 4, ".001"), ("d_rg", "Median $\\Delta_{\\mathrm{glob}}$", 4, ".001"),
                                  ("E", "Median $E$", 3, ".05"), ("M", "Median $M$", 3, ".05")):
            x = md[name]
            fn, fc = (fs, cis) if name.startswith("d_") else (f, ci)
            L.append("%s & $%s$ $%s$ & $%s$ $%s$ & in CI or $\\pm%s$ \\\\" % (
                lab, fn(x["all"], d), fc(x["all_ci"], d), fn(x["fixed"], d), fc(x["fixed_ci"], d), tol))
        L.append("Spearman, gate vs.\\ diagnostic & $%s$ $%s$ & $%s$ & -- \\\\" % (f(w["rho"], 3), ci(w["rho_ci"], 3), f(w["rho_fixed"], 3)))
        if m != MODELS[-1]:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ paper numbers and claims


def paper_numbers(mb):
    Ll, Qq = mb["llama"], mb["qwen"]
    P = {}

    def both(fn):
        return fn(Ll), fn(Qq)
    P["A_all"] = both(lambda b: pct(b["shares"]["A_all"]))
    P["A_fixed"] = both(lambda b: pct(b["shares"]["A_fixed"]))
    P["B_all"] = both(lambda b: pct(b["shares"]["B_all"]))
    P["B_fixed"] = both(lambda b: pct(b["shares"]["B_fixed"]))
    P["X_all"] = both(lambda b: pct(b["shares"]["X_all"]))
    z_err = max(abs(mb[m]["medians"][k]["diff"]) for m in MODELS for k in ("d_rf", "d_rg"))
    z_share = max(abs(mb[m]["medians"][k]["diff"]) for m in MODELS for k in ("E", "M"))
    # rounded up at the displayed precision, so that 'within Z' is true
    P["Z_err"] = f(np.ceil(z_err * 1e4 - 1e-9) / 1e4, 4)
    P["Z_share"] = f(np.ceil(z_share * 1e3 - 1e-9) / 1e3, 3)
    P["fail_A"] = both(lambda b: pct(1 - b["shares"]["A_all"]))
    P["gt_005"] = both(lambda b: "%d" % b["counts"]["gt_005"])
    P["fail_B"] = both(lambda b: "%d" % b["counts"]["fail_B"])
    P["ess_fail"] = both(lambda b: "%.1f" % b["ess_fail_p50"])
    P["ess_pass"] = both(lambda b: "%.1f" % b["ess_pass_p50"])
    P["rho_ess"] = both(lambda b: f(b["rho"]["d_rf_log_ess"], 2))
    P["rho_rel"] = both(lambda b: f(b["rho"]["rel_log_ess"], 2))
    st = {m: {s["ess"]: s for s in mb[m]["ess_strata"]} for m in MODELS}
    P["X_ess_lo"] = tuple(f(st[m]["[1,2)"]["X"], 2) for m in MODELS)
    P["X_ess_816"] = tuple(f(st[m]["[8,16)"]["X"], 2) for m in MODELS)
    P["full_ess_lo"] = tuple(f(st[m]["[1,2)"]["full_p50"], 4) for m in MODELS)
    P["full_ess_816"] = tuple(f(st[m]["[8,16)"]["full_p50"], 4) for m in MODELS)
    P["gate_ess_lo"] = tuple(f(st[m]["[1,2)"]["gate_p50"], 4) for m in MODELS)
    P["gate_ess_816"] = tuple(f(st[m]["[8,16)"]["gate_p50"], 4) for m in MODELS)
    P["layers_fail"] = tuple(layer_list(mb[m]["layers_fail_ge_50pct"]) for m in MODELS)
    P["llama_failB_layer0"] = "%d" % dict(Ll["layers_failB"]).get(0, 0)
    P["qwen_worst_rg"] = [dict(layer=w["layer"], head=w["head"], d_rg=fs(w["d_rg"], 3)) for w in Qq["worst_rg"][:2]]
    P["E_p50"] = both(lambda b: pct(b["E_p50"]))
    P["M_p50"] = both(lambda b: pct(b["M_p50"]))
    P["E_le_M"] = both(lambda b: pct(1 - b["windows"]["pairs_E_gt_M"]))
    P["rho_w"] = both(lambda b: f(b["windows"]["rho"], 3))
    P["rho_w_fixed"] = both(lambda b: f(b["windows"]["rho_fixed"], 3))
    P["rho_w_ci"] = both(lambda b: ci(b["windows"]["rho_ci"], 3))
    P["n_w"] = both(lambda b: "{:,}".format(b["windows"]["n"]).replace(",", "{,}"))
    P["rho_pair"] = both(lambda b: f(b["rho_pair_gate_diag"], 3))
    P["ang_all"] = both(lambda b: pct(b["windows"]["ang_lt30"]))
    P["ang_fixed"] = both(lambda b: pct(b["windows"]["ang_lt30_fixed"]))
    P["relcap_all"] = both(lambda b: pct(b["relcap_ge08"]["all"]))
    P["relcap_fixed"] = both(lambda b: pct(b["relcap_ge08"]["fixed"]))
    P["relcap_ns_all"] = both(lambda b: pct(b["relcap_ge08"]["all_nosink"]))
    P["sink_p50"] = both(lambda b: f(b["sink"]["p50"], 2))
    P["sink_gt_half"] = both(lambda b: pct(b["sink"]["gt_half"]))
    P["dev_A"] = both(lambda b: pct(b["dev"]["A_all"]))
    P["dev_A_fixed"] = both(lambda b: pct(b["dev"]["A_fixed"]))
    P["dev_B"] = both(lambda b: pct(b["dev"]["B_all"]))
    P["dev_B_fixed"] = both(lambda b: pct(b["dev"]["B_fixed"]))
    P["rho_td"] = both(lambda b: f(b["dev"]["rho_test_dev_d_rf"], 2))
    P["outside_a"] = both(lambda b: "%d" % b["fig_outside"]["d_rf"])
    P["outside_b"] = both(lambda b: "%d" % b["fig_outside"]["d_rg"])
    # GQA union: reported in numbers.json for S54 (App. G traffic model), not written into the paper by S53
    P["gqa_union_not_in_paper"] = both(lambda b: "%.2f" % b["windows"]["gqa_union_p50"])
    return P


def layer_list(ls):
    """[8, 9, 10, 12, 13] -> '8--10 and 12--13'; [1, 2, 17, 20, 21] -> '1--2, 17 and 20--21'"""
    runs, cur = [], [ls[0]]
    for x in ls[1:]:
        if x == cur[-1] + 1:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    parts = ["%d--%d" % (r[0], r[-1]) if len(r) > 1 else "%d" % r[0] for r in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def pair_or_both(pair, tail):
    """'$a$ and $b$ <tail>' or, when equal, '$a$ <tail> in both models'"""
    if pair[0] == pair[1]:
        return "$%s$ %s in both models" % (pair[0], tail)
    return "$%s$ and $%s$ %s" % (pair[0], pair[1], tail)


def claims(P, agg):
    """(id, tex file, snippet, source) for every number or scope phrase S53 writes; snippets are matched on
    whitespace-normalised tex."""
    c = []
    A, M_, S, I, AB, C = ("tex/appendix.tex", "tex/mechanism.tex", "tex/setup.tex", "tex/intro.tex",
                          "tex/abstract.tex", "tex/conclusion.tex")

    def add(cid, tex, snippet, source):
        c.append(dict(id=cid, tex=tex, snippet=snippet, source=source))
    ck = agg["checks"]
    two = lambda k: (P[k][0], P[k][1])  # noqa: E731
    # ================= Sec. 5 (mechanism.tex)
    add("sec5.open_most", M_, "We find that, in most heads of both models, much of their", "verdict: representative")
    add("sec5.open_scope", M_,
        "for both models, the two query heads per layer of \\cref{sec:setup} (every query head for the restricted basis, "
        "the energy and mass shares and the pairing of the two errors, \\cref{app:allhead}), and all five task families",
        "scope of the S36 audit")
    add("sec51.allhead", M_,
        "The same comparison over all 1{,}824 head-layer pairs of the two models gives per-pair differences whose "
        "medians lie within $%s$ of those of the two fixed heads per layer (\\cref{app:allhead}): the restricted basis "
        "stays within $.003$ of the full-history basis in $%s$ (Llama) and $%s$ (Qwen) of pairs, against $%s$ and $%s$ "
        "for the fixed heads, and beats the global basis in $%s$ and $%s$, against $%s$ and $%s$."
        % ((P["Z_err"],) + two("A_all") + two("A_fixed") + two("B_all") + two("B_fixed")),
        "verdict.json rule_results (criteria 1-3); pairs.jsonl d_rf, d_rg, fixed_head")
    add("sec51.allhead_fail", M_,
        "The pairs that miss either condition have diffuse anchor distributions (median $\\ess$ of $%s$ and $%s$, against "
        "$%s$ and $%s$ for the other pairs; Spearman $\\rho$ between the gap and $\\log \\ess$ of $%s$ and $%s$), where "
        "the full-history basis is itself least accurate, and relative to the full-history error the gap is nearly "
        "unrelated to $\\ess$ ($\\rho$ of $%s$ and $%s$)."
        % (two("ess_fail") + two("ess_pass") + two("rho_ess") + two("rho_rel")),
        "pairs.jsonl ess_test_p50 split by ok_A and ok_B; spearman(d_rf, log ess), spearman(d_rf / test.full, log ess)")
    add("sec51.allhead_energy", M_,
        "Over all head-layer pairs on the test split, the median over pairs of this share for the top $1/128$ keys is "
        "$%s$ and $%s$, with $%s$ and $%s$ of the anchor mass, and the energy share stays below the mass share in %s "
        "(\\cref{app:allhead})."
        % (two("E_p50") + two("M_p50") + (pair_or_both(two("E_le_M"), "of pairs"),)),
        "pairs.jsonl E1/128, M1/128 (median over pairs); summary.jsonl per-pair median of energy - mass <= 0")
    add("sec55.boundary", M_,
        "First, the restricted basis, the energy and mass shares and the pairing of the two errors were also measured on "
        "every query head, where they agree with the two fixed heads (over all test windows the rank correlation between "
        "the gate error at $m=N/64$ and the diagnostic error is $%s$ and $%s$, against $%s$ and $%s$ for the fixed heads; "
        "\\cref{app:allhead}); every other result in this section comes from the two query heads per layer of "
        "\\cref{sec:setup}" % (two("rho_w") + two("rho_w_fixed")),
        "summary.jsonl err_mean gate / local.r8.exactexp, Spearman over all test windows and over fixed-head windows")
    # ================= setup.tex
    add("setup.pairs", S,
        "These 128 head-layer pairs are 7\\% of the 1{,}824 in the two models. The operator-level results use them, and "
        "for the restricted basis, the energy and mass shares and the pairing of the few-direction and few-key errors "
        "(\\cref{sec:mechanism}) we repeat the analysis on every query head, where criteria fixed before that run find the "
        "two heads representative (\\cref{app:allhead}); the end-to-end evaluation of \\cref{sec:e2e} replaces attention "
        "in every head.", "verdict: representative; prereg thresholds from reviews/round1_steps.md (fixed before S36 ran)")
    add("setup.scope", S,
        "the two captured query heads per layer at the operator level (every query head for the statistics of "
        "\\cref{app:allhead})", "scope")
    # ================= intro, abstract, conclusion
    add("intro.central", I, "In the two models, and in most of their query heads (\\cref{app:allhead}), the local",
        "verdict: representative")
    add("intro.scope", I,
        "The evidence covers two open models, inputs of up to 16K tokens, two query heads per layer for most operator-level results (all 1{,}824 "
        "query heads for the restricted basis, the energy share and the error pairing of \\cref{sec:mechanism}), and "
        "question sets", "scope")
    add("intro.bullet", I, "in most heads of the two models, much of the local low-dimensional structure",
        "verdict: representative")
    add("abstract.scope", AB, "In most of the 1{,}824 attention heads of the two models, much", "verdict: representative")
    add("concl.scope", C, "In the two models, and in most of their query heads, much of the local", "verdict: representative")
    add("concl.geometry", C,
        "It does, on the test split, for both models, and over all 1{,}824 query heads the restricted basis stays within "
        "$.003$ of the full-history basis in $%s$ of them and beats the global basis in $%s$ "
        "(\\cref{sec:mechanism,app:allhead})." % (P["A_pool"], P["B_pool"]),
        "pairs.jsonl pooled over both models (= aggregate.json decision.pooled A, B)")
    # ================= App. C.2 pointer and App. C.3 (app:allhead)
    add("appc2.pointer", A, "(\\cref{app:protocol}). \\Cref{app:allhead} repeats the comparison on every query head.",
        "pointer")
    rel_new = max(ck[m]["b"][s]["max_rel_diff_new_where_abs_ge_1e3"] for m in MODELS for s in ("test", "dev"))
    assert rel_new < 0.003
    assert all(ck[m]["b"][s]["max_abs_diff_archived_code"] == 0.0 and ck[m]["b"][s]["archived_code_share"] == 1.0
               for m in MODELS for s in ("test", "dev"))
    assert all(ck[m]["a"]["n_mismatch"] == 0 and ck[m]["a"]["archive_keys_covered"] == ck[m]["a"]["archive_keys_total"]
               for m in MODELS)
    assert max(ck[m]["c"]["max_angle_deg"] for m in MODELS) < 1e-5
    add("app.protocol_verify", A,
        "the query, key and value tensors of heads $0$ and $H_q/2$ were bit-identical to the archived captures for all "
        "40 sequences and all layers of both models, the archived analysis code applied to them reproduced every "
        "archived window value exactly, and the batched analyser matched the archived window values to within $0.3\\%$ "
        "(values of at least $10^{-3}$; TF32 disabled); the refitted global bases of the two fixed heads lie within "
        "$10^{-5}$ degrees of the archived ones",
        "aggregate.json checks.<m>.a (fingerprints), .b.{test,dev} (max rel .00218), .c (2e-06 deg)")
    add("app.rule_result", A,
        "All three criteria hold in both models (\\cref{tab:app_allhead}): over all pairs the medians of the two "
        "differences lie within $%s$ of those of the fixed heads, and the median energy and mass shares within $%s$."
        % (P["Z_err"], P["Z_share"]), "verdict.json rule_results; Z = max |median all - median fixed|, rounded up")
    add("app.shares", A,
        "The restricted basis stays within $.003$ of the full-history basis in $%s$ and $%s$ of pairs ($%s$ and $%s$ "
        "for the fixed heads) and beats the global basis in $%s$ and $%s$ ($%s$ and $%s$); $%s$ and $%s$ of pairs meet "
        "both conditions." % (two("A_all") + two("A_fixed") + two("B_all") + two("B_fixed") + two("X_all")),
        "pairs.jsonl d_rf, d_rg, fixed_head")
    add("app.dev", A,
        "On the development split the shares are $%s$ and $%s$ within $.003$ ($%s$ and $%s$ for the fixed heads) and "
        "$%s$ and $%s$ ahead of the global basis ($%s$ and $%s$), and the per-pair gaps of the two splits have "
        "Spearman $\\rho$ of $%s$ and $%s$."
        % (two("dev_A") + two("dev_A_fixed") + two("dev_B") + two("dev_B_fixed") + two("rho_td")),
        "pairs.jsonl dev_d_rf, dev_d_rg")
    add("app.fail_counts", A,
        "The restricted basis loses more than $.003$ in $%s$ and $%s$ of pairs and more than $.005$ in %s and %s pairs, "
        "and the pairs that miss either condition have a median $\\ess$ of $%s$ and $%s$, against $%s$ and $%s$ for the "
        "others." % (two("fail_A") + two("gt_005") + two("ess_fail") + two("ess_pass")), "pairs.jsonl d_rf, ess_test_p50")
    add("app.fail_strata", A,
        "the share of pairs that meet both conditions falls from $%s$ and $%s$ at $\\ess < 2$ to $%s$ and $%s$ at "
        "$8 \\le \\ess < 16$, while the median diagnostic error rises from $%s$ and $%s$ to $%s$ and $%s$ and the median "
        "gate error at $m=N/64$ from $%s$ and $%s$ to $%s$ and $%s$."
        % (two("X_ess_lo") + two("X_ess_816") + two("full_ess_lo") + two("full_ess_816") + two("gate_ess_lo")
           + two("gate_ess_816")), "pairs.jsonl by ESS stratum (fig_app_allhead (c))")
    add("app.fail_rho", A,
        "Spearman $\\rho$ between the gap and $\\log \\ess$ is $%s$ and $%s$, but relative to the full-history error the "
        "gap is nearly unrelated to $\\ess$ ($%s$ and $%s$)." % (two("rho_ess") + two("rho_rel")), "pairs.jsonl")
    add("app.fail_layers", A,
        "At least half of the heads miss a condition in layers %s of Llama-3.2-3B and %s of Qwen3-8B-Base."
        % two("layers_fail"), "pairs.jsonl by layer (share failing ok_A and ok_B >= .5)")
    w0, w1 = P["qwen_worst_rg"]
    assert w0["layer"] == w1["layer"]
    add("app.fail_B", A,
        "The restricted basis is worse than the global basis in %s and %s pairs; %s of the Llama pairs lie in layer 0, "
        "and the two largest gaps, $%s$ and $%s$, belong to heads %d and %d of layer %d of Qwen3-8B-Base."
        % (P["fail_B"][0], P["fail_B"][1], P["llama_failB_layer0"], w0["d_rg"], w1["d_rg"], w0["head"], w1["head"], w0["layer"]),
        "pairs.jsonl d_rg >= 0")
    add("app.energy", A,
        "Over all pairs, the per-pair median energy share of the top $N/128$ keys has median $%s$ and $%s$ and the mass "
        "share $%s$ and $%s$, and the energy share stays below the mass share in %s, as in \\cref{app:restricted}."
        % (two("E_p50") + two("M_p50") + (pair_or_both(two("E_le_M"), "of pairs"),)),
        "pairs.jsonl E1/128, M1/128; summary.jsonl energy - mass")
    add("app.spearman", A,
        "is $%s$ $%s$ and $%s$ $%s$ over the %s and %s test windows of all pairs, and $%s$ and $%s$ between the per-pair "
        "errors." % (P["rho_w"][0], P["rho_w_ci"][0], P["rho_w"][1], P["rho_w_ci"][1], P["n_w"][0], P["n_w"][1],
                     P["rho_pair"][0], P["rho_pair"][1]),
        "summary.jsonl (window level; CI aggregate.json spearman_gate_vs_diag.window_level_ci); pairs.jsonl test.gate/test.full")
    add("app.spearman_fixed", A, "$%s$ and $%s$ for the fixed heads (\\cref{sec:mechanism})" % two("rho_w_fixed"),
        "summary.jsonl fixed-head windows (= archived .895/.861)")
    add("app.angles", A,
        "the largest principal angle between the restricted and the full-history basis is below $30^\\circ$ in $%s$ and "
        "$%s$ of test windows, against $%s$ and $%s$ for the fixed heads." % (two("ang_all") + two("ang_fixed")),
        "summary.jsonl f0.007812.maxang")
    add("app.capture", A,
        "is at least $0.8$ in $%s$ and $%s$ of pairs, against $%s$ and $%s$ for the fixed heads, but in only $%s$ and "
        "$%s$ once the first four tokens are excluded; those tokens hold a median $%s$ and $%s$ of the history mass, and "
        "more than half of it in $%s$ and $%s$ of pairs"
        % (two("relcap_all") + two("relcap_fixed") + two("relcap_ns_all") + two("sink_p50") + two("sink_gt_half")),
        "pairs.jsonl s25.1/128.relcap, s25.1/128.relcap_ns, sink_pi")
    add("app.fig_caption", A,
        "%s and %s pairs lie outside the axis in (a) and %s and %s in (b)" % (two("outside_a") + two("outside_b")),
        "figure_data.json xlim; pairs.jsonl")
    return c


# ------------------------------------------------------------------ tex checks
RETIRED = [("tex/mechanism.tex", "Among the 128 head-layer pairs we sampled"),
           ("tex/setup.tex", "all operator-level results use them only"),
           ("tex/intro.tex", "two query heads per layer at the operator level, and question"),
           ("tex/mechanism.tex", "First, every result in this section comes from the two query"),
           ("tex/abstract.tex", "In the heads we study"),
           ("tex/conclusion.tex", "In the two models and the heads we study")]


def between(text, name):
    b, e = "% S53:BEGIN " + name + "\n", "% S53:END " + name
    if b not in text or e not in text:
        return None
    return text[text.index(b) + len(b):text.index(e)]


def check_tex(repo, cl, tab):
    fails, rows = [], []
    cache = {}
    for c in cl:
        if c["tex"] not in cache:
            with open(os.path.join(repo, c["tex"])) as fh:
                cache[c["tex"]] = re.sub(r"\s+", " ", fh.read())
        ok = c["snippet"] in cache[c["tex"]]
        rows.append((c["id"], ok))
        if not ok:
            fails.append("snippet missing in %s: %s | %s" % (c["tex"], c["id"], c["snippet"]))
    with open(os.path.join(repo, "tex/appendix.tex")) as fh:
        app = fh.read()
    if between(app, "tab_app_allhead") != tab:
        fails.append("tab_app_allhead not found verbatim between S53 markers")
    if "\\label{app:allhead}" not in app:
        fails.append("label app:allhead missing")
    for fn, phrase in RETIRED:
        with open(os.path.join(repo, fn)) as fh:
            if phrase in re.sub(r"\s+", " ", fh.read()):
                fails.append("retired two-head phrase still present in %s: %r" % (fn, phrase))
    return fails, rows


# ------------------------------------------------------------------ main
def build(repo):
    agg = load_json(repo, AGG)
    prereg = load_json(repo, PREREG)
    assert prereg["step"] == "S53"
    mb = {m: model_block(repo, m, agg) for m in MODELS}
    res, verdict = evaluate(mb)
    sens = sensitivity(mb)
    dec = decisions(mb)
    P = paper_numbers(mb)
    po = agg["decision"]["pooled"]
    # pooled shares, recomputed
    allrf = np.concatenate([np.array(mb[m]["_fig"]["d_rf"]) for m in MODELS])
    allrg = np.concatenate([np.array(mb[m]["_fig"]["d_rg"]) for m in MODELS])
    assert close((allrf <= THR_A).mean(), po["A"], 6e-5) and close((allrg < 0).mean(), po["B"], 6e-5)
    P["A_pool"], P["B_pool"] = pct((allrf <= THR_A).mean()), pct((allrg < 0).mean())
    # T4 input for S62 (T3 side only)
    rc = {m: mb[m]["relcap_ge08"]["all"] for m in MODELS}
    pooled_rc = (rc["llama"] * mb["llama"]["pairs"] + rc["qwen"] * mb["qwen"]["pairs"]) / 1824.0
    t4 = dict(T3_side=dict(per_model=rc, pooled=pooled_rc,
                           fixed_heads_T3_holds_on_S39="S39: T3 median ratio with sink .98/.94 (holds)",
                           share_ge_75pct_per_model={m: bool(rc[m] >= 0.75) for m in MODELS}),
              T2_side="not computable over all heads (S22's mass-matched random control was not run on the GPU; S36 "
                      "review2 rule); T2 fails on the fixed heads (S38/S22)")
    tab = table(mb, agg)
    cl = claims(P, agg)
    fig = {m: dict(mb[m]["_fig"], strata=mb[m]["ess_strata"], name=NAME[m]) for m in MODELS}
    fig["xlim"] = FIG_XLIM
    for m in MODELS:
        del mb[m]["_fig"]
    return agg, mb, res, verdict, sens, dec, P, t4, tab, cl, fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=None)
    ap.add_argument("--apply-tex", action="store_true")
    ap.add_argument("--check-tex", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.repo, "results", "round1", "S53")
    os.makedirs(out, exist_ok=True)
    agg, mb, res, verdict, sens, dec, P, t4, tab, cl, fig = build(a.repo)

    def dump(name, obj):
        with open(os.path.join(out, name), "w") as fh:
            json.dump(obj, fh, indent=1, sort_keys=False, default=float)
            fh.write("\n")
    dump("verdict.json", dict(step="S53", prereg=PREREG, rule_results=res, verdict=verdict,
                              branch="representative wording (prereg rule.wording_representative)" if verdict == "representative"
                              else "fallback wording (prereg rule.wording_fallback)",
                              sensitivity=sens, sensitivity_agrees=all(
                                  v["holds"] for v in [*sens["S1_unweighted_shares"].values(), sens["S2_pooled"],
                                                       *sens["S3_dev_split"].values()]),
                              wording_decisions=dec, s62_T4_input=t4, models=mb))
    dump("numbers.json", dict(step="S53", script="code/round1/S53/s53_allhead.py",
                              inputs=[AGG, PAIRS % "<model>", WIN % "<model>", PREREG], paper=P, claims=cl))
    dump("figure_data.json", fig)
    with open(os.path.join(out, "tab_app_allhead.tex"), "w") as fh:
        fh.write(tab)
    md = ["# S53 verdict and numbers (generated by code/round1/S53/s53_allhead.py; do not edit)", "",
          "Verdict: **%s**" % verdict, ""]
    md += ["| model | criterion | all | fixed | fixed CI | bound / tol | holds |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        r = res[m]
        for k, v in r["criterion_1"]["stats"].items():
            md.append("| %s | (1) median %s | %.5f | %.5f | [%.5f, %.5f] | ±%g | %s |" % (
                m, k, v["all"], v["fixed"], v["fixed_ci"][0], v["fixed_ci"][1], v["tol"],
                "yes (%s)" % ("in CI" if v["inside_ci"] else "within tol") if v["holds"] else "NO"))
        md.append("| %s | (2) A | %.4f | %.4f | | >= %.4f | %s |" % (m, r["criterion_2"]["A_all"], r["criterion_2"]["A_fixed"],
                                                               r["criterion_2"]["bound"], r["criterion_2"]["holds"]))
        md.append("| %s | (3) B | %.4f | %.4f | | >= %.4f | %s |" % (m, r["criterion_3"]["B_all"], r["criterion_3"]["B_fixed"],
                                                               r["criterion_3"]["bound"], r["criterion_3"]["holds"]))
    md += ["", "Sensitivity (reported, not deciding): " + json.dumps(sens, default=float)[:1500], "",
           "Wording decisions: " + json.dumps(dec), "", "S62 T4 input: " + json.dumps(t4, default=float), "",
           "## Claims", "", "| id | file | snippet | source |", "|---|---|---|---|"]
    for c in cl:
        md.append("| %s | %s | %s | %s |" % (c["id"], c["tex"], c["snippet"].replace("|", "\\|"), c["source"]))
    with open(os.path.join(out, "verdict.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("verdict:", verdict, "| claims:", len(cl))
    if a.apply_tex:
        p = os.path.join(a.repo, "tex", "appendix.tex")
        with open(p) as fh:
            app = fh.read()
        old = between(app, "tab_app_allhead")
        assert old is not None, "S53 table markers missing"
        app = app.replace("% S53:BEGIN tab_app_allhead\n" + old, "% S53:BEGIN tab_app_allhead\n" + tab, 1)
        with open(p, "w") as fh:
            fh.write(app)
        print("table written into", p)
    if a.check_tex:
        fails, rows = check_tex(a.repo, cl, tab)
        for cid, ok in rows:
            print("%-22s %s" % (cid, "ok" if ok else "MISSING"))
        if fails:
            print("\n".join("FAIL: " + x for x in fails))
            print("-> FAIL")
            sys.exit(1)
        print("all %d snippets present, table verbatim, retired two-head phrases absent -> PASS" % len(cl))


if __name__ == "__main__":
    main()
