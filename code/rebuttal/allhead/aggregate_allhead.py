#!/usr/bin/env python3
"""Experiment-1 aggregation (CPU, local): all-head rows on fresh inputs -> per-pair criteria, capture and closure
distributions by task subset, archived-vs-fresh agreement and the frozen-threshold prediction test.

Run check_outputs.py first.  This script runs the same check and REFUSES to aggregate an incomplete or inconsistent
(model, collection) - expected sequences, pairs and windows come from allhead_config.json, never from what was found -
unless --allow-partial is given; then it prints exactly what is missing, aggregates only the complete sequences and
labels every table PARTIAL.  --dryrun (CPU dry run on the archived two-head validation rows) checks only the heads
that exist and labels every table DRY RUN.

Task subsets (every block is computed for each):  all5 (niah, vt, fwe, lb_hotpotqa, lb_2wikimqa);
filler_indep (fwe, lb_hotpotqa, lb_2wikimqa: no filler text shared with the development inputs) = PRIMARY version of
the archived-vs-fresh agreement and of the prediction test; niah_vt (share filler with the development inputs, so
archived-vs-fresh agreement on them is optimistic); and each task alone (descriptive, 4 items per task).

Per model and subset: A (d_rf <= .003), B (d_rg < 0), X (both) shares with cluster-bootstrap CI (all pairs and heads
0 / Hq/2) and the S36 rule-(3) category; ESS strata; per-pair variance capture (t6b.f0.007812.r8.cap; windows with
m < 8 are excluded, counted); per-pair gap closure g = (P2 - gate128_p2) / (P2 - diag) (pairs with P2 - diag <= 0
counted and excluded; robustness on gap >= .002); projected-only and zero-order closures; T6-style model-level
closure.  Llama/Qwen: archived-vs-fresh Spearman/Pearson (all pairs from the S36 rows; capture / closure on the 128
fixed pairs from the T6 rows, on every pair if the archived_test all-head collection exists, with the GPU-vs-GPU
reproduction of the archived S36 rows).  Prediction: the thresholds of prereg_allhead.json applied unchanged, with
counts of positives / negatives, base rate, the constant-predictor baselines, a LOW_N flag (< 5 positives or
negatives), and cluster-bootstrap CIs.

Outputs (--out): aggregate.json, aggregate.md, response_tables.md (English, for the author response),
pairs_<model>_<subset>.jsonl (all5, filler_indep).

    python3 code/rebuttal/allhead/aggregate_allhead.py --pod results/rebuttal/allhead/pod_out --out results/rebuttal/allhead/aggregate
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
import sys
import warnings

# archived S36 rows carry no t6a./t6b. keys: their pair tables hold NaN closures by design
warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(REPO / "code" / "anchor"))
import ahstats as S  # noqa: E402  (frozen with the prereg: sha recorded in prereg_allhead.json)
import check_outputs as CO  # noqa: E402
from rankstats import spearman  # noqa: E402

CONFIG = json.loads((_HERE / "allhead_config.json").read_text())
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}
ARCH_TEST = (4, 5, 6, 7)
SUBSETS = {"all5": ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"),
           "filler_indep": ("fwe", "lb_hotpotqa", "lb_2wikimqa"),
           "niah_vt": ("niah", "vt")}
SUBSET_LABEL = {"all5": "all five tasks", "filler_indep": "filler-independent tasks (FWE, HotpotQA, 2Wiki)",
                "niah_vt": "NIAH + VT (filler shared with the development inputs)"}
PRIMARY = "filler_indep"
CORR_KEYS = {"d_rf": "restricted - full", "d_rg": "restricted - global", "full": "full-history basis error",
             "restr": "restricted basis error", "glob": "global basis error",
             "gate": "S36 gate N/64 zero-order (not the N/128 gate)", "p2f32": "local r8 P2 (float32)",
             "pred_ess": "ESS", "pred_mass128": "anchor mass top N/128", "pred_sink4": "anchor mass positions 0-3",
             "E128": "energy share top N/128", "M128": "mass share top N/128"}
LOW_N = 5
CAVEATS = [
    "Thresholds were frozen in prereg_allhead.json on archived data only, before any fresh all-head output existed; "
    "the evaluation code (this script) was revised afterwards (completeness checks, task subsets, baselines); "
    "the thresholds and definitions are applied unchanged.",
    "The closure >= .75 thresholds were fit on the 128 fixed head-layer pairs (heads 0 and Hq/2) of the archived test "
    "items, {pos} positive / {neg} negative; their archived metrics are in-sample (the threshold maximises balanced "
    "accuracy on those pairs). Fresh-input closure is evaluated on all pairs with P2 - diag > 0 (registered) and, as a "
    "sensitivity check, on pairs with P2 - diag >= {gapmin:.5f}, the smallest gap among the fitting pairs.",
    "Validation of the extended analyser on the archived two-head captures: the comparison rule for the principal-angle "
    "keys (|d sinF|, |d cos| <= 2e-3, |d maxang| <= 0.5 deg = tests_s36 rule 3) and for 32-row shares (<= 1/32) was "
    "adopted after a first run under a uniform 1% rule failed (99.866% / 98.75% of windows; failures only on "
    "principal-angle keys and one 32-row share key; every error, energy, mass and ESS value was within 1%).",
    "NIAH and VT inputs of Set A share filler text with the development inputs (8-gram overlap .93-.99), so their "
    "archived-vs-fresh agreement is optimistic; the filler-independent subset is the primary version.",
    "'gate' in the correlation tables is the S36 gate at m = N/64 with the zero-order remainder, not the N/128 gate.",
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return None if ok.sum() < 3 else float(np.corrcoef(a[ok], b[ok])[0, 1])


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return None if ok.sum() < 3 else float(spearman(a[ok], b[ok]))


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return None if pe >= 1 else (po - pe) / (1 - pe)


def by_tasks(rows, tasks):
    return [x for x in rows if x["task"] in tasks]


def archived_s36_rows(model):
    rows = S.read_jsonl([REPO / f"results/round1/S36/allhead/{model}/summary.jsonl"])
    return [x for x in rows if x["split"] == "test" and x["seq_index"] in ARCH_TEST]


def archived_t6_rows(model):
    """Fixed heads on archived inputs: t6a arms renamed to t6a.*, t6b capture renamed to t6b.*."""
    t6b = {(x["unit"], x["window"]): x for x in S.read_jsonl([REPO / f"results/round2/T6/t6b/{model}/summary.jsonl"])}
    out = []
    for x in S.read_jsonl([REPO / f"results/round2/T6/t6a/{model}/summary.jsonl"]):
        if x["seq_index"] not in ARCH_TEST:
            continue
        b = t6b[(x["unit"], x["window"])]
        out.append(dict(layer=x["layer"], head=x["head"], cluster=x["cluster"], window=x["window"], task=x["task"],
                        err_mean={f"t6a.{k}": v for k, v in x["err_mean"].items()},
                        scalars={S.CAP: b["scalars"]["f0.007812.r8.cap"]}))
    return out


def archived_fit_population():
    """The closure-threshold fitting population: 128 fixed pairs, archived items 4-7, all five tasks."""
    n_pos = n_neg = 0
    gaps = []
    for m in ("llama", "qwen"):
        gt = S.Grid(archived_t6_rows(m))
        pv = {k: gt.pair_value(gt.arr(S.KEYS[k])) for k in ("p2", "diag", "g128_p2")}
        gap = pv["p2"] - pv["diag"]
        clo = (pv["p2"] - pv["g128_p2"]) / gap
        ok = gap > 0
        n_pos += int((clo[ok] >= S.CLOSE).sum())
        n_neg += int((clo[ok] < S.CLOSE).sum())
        gaps += gap[ok].tolist()
    return dict(pos=n_pos, neg=n_neg, gap_min=float(min(gaps)))


def guard_capture(rows):
    """Capture is ill-defined when the restricted set has fewer than 8 keys (J_H rank < 8): set NaN, count."""
    n = 0
    for x in rows:
        if x["scalars"].get("t6b.f0.007812.m", 99) < 8:
            x["scalars"][S.CAP] = float("nan")
            n += 1
    return n


# ------------------------------------------------------------------------------------------ blocks
def criteria_block(g, pt, bt, fixed):
    A, B, X = pt["ok_A"], pt["ok_B"], pt["ok_X"]
    bA, bB, bX = (bt[k].mean(axis=0) for k in ("ok_A", "ok_B", "ok_X"))
    fA, fB, fX = (bt[k][fixed].mean(axis=0) for k in ("ok_A", "ok_B", "ok_X"))
    ess = pt["pred_ess"]
    strata = []
    for lo, hi in zip(S.ESS_BINS[:-1], S.ESS_BINS[1:]):
        m = (ess >= lo) & (ess < hi)
        if m.sum():
            strata.append(dict(ess=f"[{lo},{hi})", n=int(m.sum()), A=S.r(A[m].mean(), 4), B=S.r(B[m].mean(), 4),
                               X=S.r(X[m].mean(), 4), d_rf_p50=S.r(np.median(pt["d_rf"][m])),
                               closure_p50=S.r(np.nanmedian(pt["closure"][m])) if np.isfinite(pt["closure"][m]).any() else None,
                               cap_p50=S.r(np.nanmedian(pt["cap_med"][m]))))
    a, b = float(A.mean()), float(B.mean())
    lo = min(a, b)
    cat = "all_heads" if lo >= .80 else "most_heads" if lo >= .50 else "narrow"
    layers = np.array([p[0] for p in g.pairs])
    lay_fail = sorted({int(l) for l in set(layers.tolist()) if (1 - X[layers == l].mean()) >= 0.5})
    return dict(pairs=len(g.pairs), A=S.r(a, 4), B=S.r(b, 4), X=S.r(X.mean(), 4), A_ci=S.ci(bA), B_ci=S.ci(bB),
                X_ci=S.ci(bX), n_A=int(A.sum()), n_B=int(B.sum()), n_X=int(X.sum()), s36_rule3_category=cat,
                fixed_heads=dict(n=int(fixed.sum()), A=S.r(A[fixed].mean(), 4), B=S.r(B[fixed].mean(), 4),
                                 X=S.r(X[fixed].mean(), 4), A_ci=S.ci(fA), B_ci=S.ci(fB), X_ci=S.ci(fX)),
                d_rf=S.q5(pt["d_rf"]), d_rg=S.q5(pt["d_rg"]), gt_005=int((pt["d_rf"] > 0.005).sum()),
                ess=S.q5(ess), ess_fail=S.q5(ess[~X]), ess_pass=S.q5(ess[X]), ess_strata=strata,
                layers_with_ge_half_failing=lay_fail,
                rho_d_rf_log_ess=S.r(sp(pt["d_rf"], np.log(ess)), 4),
                rho_closure_log_ess=S.r(sp(pt["closure"], np.log(ess)), 4),
                rho_capture_log_ess=S.r(sp(pt["cap_med"], np.log(ess)), 4))


def capture_block(g, pt, fixed):
    capw = g.arr(S.CAP)
    c = pt["cap_med"]
    ok = np.isfinite(c)
    return dict(pairs=int(ok.sum()), pairs_without_capture=int((~ok).sum()), pair_median=S.q5(c), pair_mean=S.q5(pt["cap_mean"]),
                window_median_all=S.r(np.nanmedian(capw), 5), window_median_fixed=S.r(np.nanmedian(capw[fixed]), 5),
                windows=int(np.isfinite(capw).sum()),
                pairs_cap_ge_095=S.r((c[ok] >= .95).mean(), 4) if ok.any() else None,
                pairs_cap_ge_090=S.r((c[ok] >= .90).mean(), 4) if ok.any() else None,
                rho_capture_closure=S.r(sp(c, pt["closure"]), 4), rho_capture_d_rf=S.r(sp(c, pt["d_rf"]), 4))


def closure_stats(pt, fixed):
    d = pt["closure_defined"]
    big = pt["gap"] >= 0.002
    return dict(pairs=int(d.size), gap_le_0=int((~d).sum()), closure=S.q5(pt["closure"][d]),
                share_ge_075=S.r(pt["ok_close"][d].mean(), 4) if d.any() else None,
                share_ge_095=S.r((pt["closure"][d] >= .95).mean(), 4) if d.any() else None,
                closure_gap_ge_002=S.q5(pt["closure"][d & big]),
                share_ge_075_gap_ge_002=S.r((pt["closure"][d & big] >= S.CLOSE).mean(), 4) if (d & big).any() else None,
                n_gap_ge_002=int((d & big).sum()),
                closure_proj=S.q5(pt["closure_proj"][d]), closure_zero=S.q5(pt["closure_zero"][d]),
                fixed=dict(closure=S.q5(pt["closure"][d & fixed]),
                           share_ge_075=S.r(pt["ok_close"][d & fixed].mean(), 4) if (d & fixed).any() else None))


def model_level_closure(g, mask=None, reps=S.REPS):
    keys = [S.KEYS[k] for k in ("p2", "diag", "g128_p2", "g128_proj", "g128_zero")]
    arrs = [g.arr(k) for k in keys]
    per = {c: np.array([np.nanmean(a[:, g.ci[c]] if mask is None else a[mask][:, g.ci[c]]) for a in arrs]) for c in g.clusters}
    out = {}
    for j, lab in ((2, "gate128_p2"), (3, "projected_only"), (4, "gate128_zero")):
        st = S.multi_cluster_boot(per, lambda a, j=j: (a[..., 0] - a[..., j]) / (a[..., 0] - a[..., 1]), reps=reps)
        out[lab] = dict(g=S.r(st["estimate"], 5), ci95=[S.r(x, 5) for x in st["ci95"]] if st["ci95"] else None)
    out["levels"] = {lab: S.r(S.multi_cluster_boot(per, lambda a, j=j: a[..., j], reps=reps)["estimate"])
                     for j, lab in ((0, "p2"), (1, "diag"), (2, "gate128_p2"))}
    return out


def metric_record(m, reps_, auc, bauc, rule, n_pos, n_neg):
    rec = {k: (S.r(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    for k in ("precision", "recall", "specificity", "balanced_accuracy", "prevalence"):
        rec[f"{k}_ci"] = S.ci([x[k] for x in reps_])
    rec["auroc"] = S.r(auc, 4) if auc is not None else None
    rec["auroc_ci"] = S.ci(bauc) if bauc is not None else None
    rec.update(rule=rule, n=n_pos + n_neg, n_pos=n_pos, n_neg=n_neg,
               baseline=dict(always_positive=dict(precision=S.r(m["prevalence"], 4), recall=1.0, balanced_accuracy=0.5),
                             always_negative=dict(precision=None, recall=0.0, balanced_accuracy=0.5), auroc=0.5),
               low_n=bool(n_pos < LOW_N or n_neg < LOW_N))
    return rec


def prediction_block(g, pt, draws, prereg, model, reps, gap_min):
    th = prereg["thresholds"]
    bt = S.boot_pair_tables(g, draws, need_closure=True)
    preds = {p: pt[f"pred_{p}"] for p in S.PRED}
    boot_pred = {p: np.stack([g.boot_pair_median(g.arr(S.PRED[p]), draws, i) for i in range(reps)], axis=1) for p in S.PRED}
    out = {}
    targets = (("X", "ok_X", None), ("A", "ok_A", None), ("close", "ok_close", 0.0), ("close_fitgap", "ok_close", gap_min))
    for name, key, gmin in targets:
        tkey = "close" if name.startswith("close") else name
        lab = pt[key]
        if gmin is None:
            mask, bmask = np.ones(len(lab), bool), np.ones(bt[key].shape, bool)
        else:
            mask = pt["closure_defined"] & (pt["gap"] >= gmin)
            bmask = bt["closure_defined"]            # resampled gaps > 0; the fit-gap floor is applied to the point gaps
            bmask = bmask & (pt["gap"] >= gmin)[:, None]
        blab = bt[key]
        n_pos, n_neg = int(lab[mask].sum()), int((~lab[mask]).sum())
        res = {}
        for scope in ["pooled"] + ([model] if model in th[tkey] else []):
            for p, rule in th[tkey][scope].items():
                if p == "ess_and_mass128":
                    pred = S.apply_conjunction(preds["ess"], preds["mass128"], rule)
                    reps_ = [S.confusion(S.apply_conjunction(boot_pred["ess"][:, i], boot_pred["mass128"][:, i], rule)[bmask[:, i]],
                                         blab[:, i][bmask[:, i]]) for i in range(reps)]
                    auc = bauc = None
                elif rule.get("threshold") is None:
                    continue
                else:
                    pred = S.apply_rule(preds[p], rule)
                    reps_ = [S.confusion(S.apply_rule(boot_pred[p][:, i], rule)[bmask[:, i]], blab[:, i][bmask[:, i]])
                             for i in range(reps)]
                    auc = S.auroc(S.oriented(preds[p], rule["direction"])[mask], lab[mask])
                    bauc = [S.auroc(S.oriented(boot_pred[p][:, i], rule["direction"])[bmask[:, i]], blab[:, i][bmask[:, i]])
                            for i in range(reps)]
                res[f"{scope}.{p}"] = metric_record(S.confusion(pred[mask], lab[mask]), reps_, auc, bauc, rule, n_pos, n_neg)
        out[name] = dict(n=n_pos + n_neg, n_pos=n_pos, n_neg=n_neg, base_rate=S.r(n_pos / max(1, n_pos + n_neg), 4),
                         population=("all pairs" if gmin is None else f"pairs with P2 - diag > 0" if gmin == 0
                                     else f"pairs with P2 - diag >= {gmin:.5f} (fit-population floor)"),
                         low_n=bool(n_pos < LOW_N or n_neg < LOW_N), rules=res)
    return out


def archived_vs_fresh(model, tasks, pt_f, g_f, arch_rows):
    ga = S.Grid(by_tasks(arch_rows["s36"], tasks))
    pa_all = S.pair_table(ga)
    common = sorted(set(ga.pairs) & set(g_f.pairs))
    ia, jf = [ga.pi[p] for p in common], [g_f.pi[p] for p in common]
    pa = {k: v[ia] for k, v in pa_all.items()}
    pf = {k: v[jf] for k, v in pt_f.items()}
    out = dict(common_pairs=len(common), archived_clusters=len(ga.clusters), fresh_clusters=len(g_f.clusters),
               all_pairs={k: dict(label=CORR_KEYS[k], spearman=S.r(sp(pa[k], pf[k]), 4), pearson=S.r(pearson(pa[k], pf[k]), 4),
                                  archived_median=S.r(np.median(pa[k])), fresh_median=S.r(np.median(pf[k])))
                          for k in CORR_KEYS},
               label_X=dict(agree=S.r((pa["ok_X"] == pf["ok_X"]).mean(), 4), kappa=S.r(kappa(pa["ok_X"], pf["ok_X"]), 4),
                            archived_share=S.r(pa["ok_X"].mean(), 4), fresh_share=S.r(pf["ok_X"].mean(), 4)),
               label_A=dict(agree=S.r((pa["ok_A"] == pf["ok_A"]).mean(), 4), kappa=S.r(kappa(pa["ok_A"], pf["ok_A"]), 4)))
    gt = S.Grid(by_tasks(arch_rows["t6"], tasks))
    pvt = {k: gt.pair_value(gt.arr(S.KEYS[k])) for k in ("p2", "diag", "g128_p2")}
    gap = pvt["p2"] - pvt["diag"]
    with np.errstate(divide="ignore", invalid="ignore"):
        clo_a = np.where(gap > 0, (pvt["p2"] - pvt["g128_p2"]) / gap, np.nan)
    cap_a = gt.pair_median(gt.arr(S.CAP))
    keep = [i for i, p in enumerate(gt.pairs) if p in g_f.pi]
    idx = [g_f.pi[gt.pairs[i]] for i in keep]
    out["fixed_pairs"] = dict(n=len(idx),
                              closure=dict(spearman=S.r(sp(clo_a[keep], pt_f["closure"][idx]), 4),
                                           pearson=S.r(pearson(clo_a[keep], pt_f["closure"][idx]), 4),
                                           archived=S.q5(clo_a[keep]), fresh=S.q5(pt_f["closure"][idx])),
                              capture=dict(spearman=S.r(sp(cap_a[keep], pt_f["cap_med"][idx]), 4),
                                           pearson=S.r(pearson(cap_a[keep], pt_f["cap_med"][idx]), 4),
                                           archived=S.q5(cap_a[keep]), fresh=S.q5(pt_f["cap_med"][idx])))
    if arch_rows.get("allhead"):
        gah = S.Grid(by_tasks(arch_rows["allhead"], tasks))
        pah = S.pair_table(gah)
        cm = sorted(set(gah.pairs) & set(g_f.pairs))
        ia2, jf2 = [gah.pi[p] for p in cm], [g_f.pi[p] for p in cm]
        out["all_pairs_capture_closure"] = dict(
            source="archived_test all-head run (archived items 4-7, every head)", pairs=len(cm),
            closure=dict(spearman=S.r(sp(pah["closure"][ia2], pt_f["closure"][jf2]), 4), archived=S.q5(pah["closure"])),
            capture=dict(spearman=S.r(sp(pah["cap_med"][ia2], pt_f["cap_med"][jf2]), 4), archived=S.q5(pah["cap_med"])),
            X_archived_items_new_run=S.r(pah["ok_X"].mean(), 4))
    return out


def reproduce_s36(rows_new, arch_s36):
    arch = {(x["task"], x["seq_index"], x["layer"], x["head"], x["window"]): x for x in arch_s36}
    n = ok = 0
    worst = 0.0
    for x in rows_new:
        a = arch.get((x["task"], x["seq_index"], x["layer"], x["head"], x["window"]))
        if a is None:
            continue
        n += 1
        good = True
        for k, v in a["err_mean"].items():
            d = abs(x["err_mean"][k] - v)
            worst = max(worst, d)
            good &= d <= max(1e-4, 0.01 * abs(v))
        ok += good
    return dict(windows=n, within_max_1e4_1pct_errors=ok, share=S.r(ok / n, 5) if n else None, max_abs_err_diff=worst)


def subset_block(rows, tasks, model, prereg, reps, gap_min, arch_rows, full=True):
    g = S.Grid(by_tasks(rows, tasks))
    mc = CONFIG["models"][model]
    pt = S.pair_table(g)
    draws = g.draws(reps=reps)
    bt = S.boot_pair_tables(g, draws, need_closure=False)
    heads = np.array([p[1] for p in g.pairs])
    fixed = np.isin(heads, [0, mc["hq"] // 2])
    seqs_per_task = {t: len(g.task_clusters.get(t, [])) for t in tasks}
    res = dict(tasks=list(tasks), sequences=len(g.clusters), sequences_per_task=seqs_per_task, pairs=len(g.pairs),
               windows=int(g.count.sum()), windows_per_pair=int(g.count.sum(axis=(1, 2)).max()),
               criteria=criteria_block(g, pt, bt, fixed), capture=capture_block(g, pt, fixed),
               closure=closure_stats(pt, fixed))
    if full:
        res["closure_model_level"] = dict(all_pairs=model_level_closure(g, reps=reps),
                                          fixed_heads=model_level_closure(g, fixed, reps=reps))
        res["prediction"] = prediction_block(g, pt, draws, prereg, model, reps, gap_min)
        if arch_rows is not None:
            res["archived_vs_fresh"] = archived_vs_fresh(model, tasks, pt, g, arch_rows)
    return res, g, pt, fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod", required=True)
    ap.add_argument("--prereg", default=str(_HERE / "prereg_allhead.json"))
    ap.add_argument("--models", default="llama,qwen,mistral")
    ap.add_argument("--collections", default="setA", help="fresh collections to pool (setA or setA,setA8)")
    ap.add_argument("--archived-collection", default="archived_test")
    ap.add_argument("--bundle-manifest", default=str(REPO / "results/rebuttal/allhead/bundle/BUNDLE.sha256"))
    ap.add_argument("--allow-partial", action="store_true", help="aggregate the complete sequences only; label PARTIAL")
    ap.add_argument("--dryrun", action="store_true", help="CPU dry run on two-head rows: check only heads 0 / Hq/2")
    ap.add_argument("--reps", type=int, default=S.REPS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prereg = json.loads(Path(a.prereg).read_text())
    manifest = CO.read_manifest(a.bundle_manifest)
    colls = a.collections.split(",")
    fitpop = archived_fit_population()
    ahstats_sha = sha(_HERE / "ahstats.py")
    agg = dict(step="rebuttal-allhead aggregate", prereg=dict(file=str(a.prereg), sha256=sha(a.prereg)),
               code=dict(aggregate_allhead_sha256=sha(Path(__file__)), ahstats_sha256=ahstats_sha,
                         ahstats_equals_prereg=ahstats_sha == prereg.get("ahstats_sha256"),
                         check_outputs_sha256=sha(_HERE / "check_outputs.py")),
               collections=colls, dryrun=a.dryrun, partial=False, status="COMPLETE",
               caveats=[c.format(pos=fitpop["pos"], neg=fitpop["neg"], gapmin=fitpop["gap_min"]) for c in CAVEATS],
               closure_fit_population=fitpop, integrity={}, models={})
    failures = []
    for m in a.models.split(","):
        mc = CONFIG["models"][m]
        dry_heads = [0, mc["hq"] // 2] if a.dryrun else None
        reps_int = [CO.check(a.pod, m, c, manifest, dry_heads=dry_heads) for c in colls]
        rows = [r for rep in reps_int for r in rep.pop("rows")]
        agg["integrity"][m] = reps_int
        for rep in reps_int:
            print(CO.summary_line(rep))
            if not rep["complete"]:
                failures.append(f"{m}/{rep['collection']}")
        if not rows:
            agg["models"][m] = dict(missing=True)
            continue
        n_guard = guard_capture(rows)
        arch_rows = None
        if m in ("llama", "qwen"):
            arch_rows = dict(s36=archived_s36_rows(m), t6=archived_t6_rows(m))
            if a.archived_collection:
                rep = CO.check(a.pod, m, a.archived_collection, manifest, dry_heads=dry_heads)
                ah = rep.pop("rows")
                agg["integrity"][m].append(rep)
                if (Path(a.pod) / m / a.archived_collection).is_dir():
                    print(CO.summary_line(rep))
                    if not rep["complete"]:
                        failures.append(f"{m}/{a.archived_collection}")
                if ah:
                    guard_capture(ah)
                    arch_rows["allhead"] = ah
        res = dict(model=NAME[m], capture_windows_excluded_m_lt_8=n_guard, subsets={}, per_task={})
        for name, tasks in SUBSETS.items():
            blk, g, pt, fixed = subset_block(rows, tasks, m, prereg, a.reps, fitpop["gap_min"], arch_rows)
            res["subsets"][name] = blk
            with open(out / f"pairs_{m}_{name}.jsonl", "w") as fh:
                for i, (li, h) in enumerate(g.pairs):
                    fh.write(json.dumps(dict(model=m, subset=name, layer=int(li), head=int(h), fixed_head=bool(fixed[i]),
                                             **{k: (bool(v[i]) if v.dtype == bool else S.r(v[i], 8)) for k, v in pt.items()}),
                                        separators=(",", ":")) + "\n")
        for t in SUBSETS["all5"]:
            blk, *_ = subset_block(rows, (t,), m, prereg, a.reps, fitpop["gap_min"], None, full=False)
            res["per_task"][t] = blk
        if arch_rows and arch_rows.get("allhead"):
            res["s36_reproduction_gpu"] = reproduce_s36(arch_rows["allhead"], arch_rows["s36"])
        agg["models"][m] = res
    if failures:
        agg["partial"] = True
        agg["status"] = "PARTIAL: " + ", ".join(failures)
        if not a.allow_partial:
            (out / "integrity_FAILED.json").write_text(json.dumps(agg["integrity"], indent=1, default=str) + "\n")
            print(f"\nREFUSING TO AGGREGATE: incomplete or inconsistent {failures}; details in {out / 'integrity_FAILED.json'}."
                  "\nRe-run with --allow-partial to aggregate the complete sequences only (every table is then labelled PARTIAL).")
            raise SystemExit(2)
    if a.dryrun:
        agg["status"] = "DRY RUN (archived two-head rows; not fresh results)" + ("" if not failures else "; " + agg["status"])
    (out / "aggregate.json").write_text(json.dumps(agg, indent=1, sort_keys=True, default=str) + "\n")
    import report_allhead
    report_allhead.write_md(agg, out / "aggregate.md")
    report_allhead.write_response_tables(agg, out / "response_tables.md")
    print(json.dumps({m: {s: (v["subsets"][s]["criteria"]["X"], v["subsets"][s]["capture"]["window_median_all"],
                              v["subsets"][s]["closure"]["share_ge_075"]) for s in SUBSETS}
                      for m, v in agg["models"].items() if not v.get("missing")}))
    print("status:", agg["status"])


if __name__ == "__main__":
    main()
