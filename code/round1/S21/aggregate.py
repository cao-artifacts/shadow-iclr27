"""Aggregate the S21 e3_kernels sweep (b4 protocol) into aggregate.{json,md}.

    source code/env.sh
    python3 code/round1/S21/aggregate.py --root results/round1/S21/e3_kernels [--out-dir DIR]

Reads <root>/{llama,qwen}/summary.jsonl and the per-window npz files, results/b4_test (gate cost points, sanity),
the preregistered rules frozen in <root>/aggregate.json (block "preregistered", must match
code/round1/S21/prereg_rules.json byte for byte by sha256) and the review2 pilot
(scratch tail_pilot.json values are pinned below). Writes aggregate.json (the preregistered block is carried over
unchanged) and aggregate.md into --out-dir (default: root).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import capagg                      # noqa: E402
from rankstats import spearman     # noqa: E402
import e3_kernels as E             # noqa: E402

MODELS = ("llama", "qwen")
DV = D = 128
REPS, SEED = 2000, 202609102
SANITY = {"p2": (0.0695, 0.0653), "diag": (0.0205, 0.0268)}
SANITY_TOL = 0.0003
# review2 scratch pilot (scratchpad/review2/r2-paradox/tail_pilot.json), full precision as stored there
PILOT = {"llama": dict(taylor4=0.05985, p2s2=0.04401, taylor6=0.05309, diag=0.02882, p2=0.06497,
                       g_neg=0.565, g_pos=0.495, wdefect_neg=0.10991, wdefect_pos=0.19485, n_windows=140, n_rows=4340),
         "qwen": dict(taylor4=0.07156, p2s2=0.06066, taylor6=0.06401, diag=0.03524, p2=0.07785,
                      g_neg=0.36, g_pos=0.687, wdefect_neg=0.1124, wdefect_pos=0.32632, n_windows=180, n_rows=5580)}
PILOT_PLAN = {"taylor4": (0.0599, 0.0716), "p2s2": (0.0440, 0.0607), "taylor6": (0.0531, 0.0640), "g_neg": (0.57, 0.36),
              "g_pos": (0.50, 0.69), "wdefect_neg": (0.110, 0.112), "wdefect_pos": (0.195, 0.326)}
PILOT_LAYERS = {"llama": set(range(0, 28, 4)), "qwen": set(range(0, 36, 4))}
PILOT_TOL = 0.0005


# ------------------------------------------------------------------ candidate registry
def registry():
    reg = {}

    def add(key, label, features, family, oracle=False, separable=True, signed=False, ref="r8", degree=None, acc_order=None, pmin=None):
        reg[key] = dict(key=key, label=label, features=features, family=family, oracle=oracle, separable=separable,
                        signed=signed, reference=ref, degree=degree, order_at_0=acc_order, min_value=pmin,
                        floats_per_block=(features * (DV + 1) if features else None))
    add("diag", "exact exp on local r=8 (diagnostic)", None, "reference", separable=False)
    add("p2", "P2(t) (paper)", comb(10, 2), "scaled", degree=2, acc_order=2, pmin=0.5)
    add("p2s2", "P2(t/2)^2 (old key p4)", comb(12, 4), "scaled", degree=4, acc_order=2, pmin=0.25)
    add("p2s4", "P2(t/4)^4", comb(16, 8), "scaled", degree=8, acc_order=2, pmin=1 / 16)
    for n, mn in ((4, .2704), (6, .1493), (8, .0833)):
        add(f"taylor{n}", f"Taylor T{n}", comb(8 + n, n), "taylor", degree=n, acc_order=n, pmin=mn)
    add("shift_gauss", "e^s P2(t-s), s=E_pa[t^2]", comb(10, 2), "shifted", degree=2)
    add("shift_oracle", "e^s P2(t-s), s=E_diag[t] (oracle)", comb(10, 2), "shifted", oracle=True, degree=2)
    for n in E.DEGREES:
        add(f"cheb_oracle{n}", f"Chebyshev deg {n}, window interval (oracle), raw", comb(8 + n, n), "chebyshev", oracle=True, signed=True, degree=n)
        add(f"cheb_fixed{n}", f"Chebyshev deg {n}, [-B,B], raw", comb(8 + n, n), "chebyshev", signed=True, degree=n)
        add(f"sqcheb_oracle{n}", f"squared Chebyshev deg {n}, window interval (oracle)", comb(8 + n, n), "chebyshev_sq", oracle=True, degree=n)
        add(f"sqcheb_fixed{n}", f"squared Chebyshev deg {n}, [-B,B]", comb(8 + n, n), "chebyshev_sq", degree=n)
        add(f"wls_oracle{n}", f"attention-weighted LS deg {n} (oracle)", comb(8 + n, n), "wls", oracle=True, signed=True, degree=n)
    for nm in ("p2", "p2s2"):
        add(f"{nm}_negexact", f"{nm} with e^t on t<0 (oracle, not separable)", None, "signsplit", oracle=True, separable=False)
        add(f"{nm}_posexact", f"{nm} with e^t on t>=0 (oracle, not separable)", None, "signsplit", oracle=True, separable=False)
    for nm, lab in (("zero", "zero order (paper gate)"), ("p2", "local8 P2 remainder"), ("exactexp", "local8 exact remainder"),
                    ("p2_negexact", "P2 remainder, e^t on t<0"), ("p2_posexact", "P2 remainder, e^t on t>=0")):
        add(f"gate128_{nm}", f"gate N/128 + {lab}", None, "gate", separable=False, oracle=("exact" in nm and nm != "exactexp"))
    for space in ("r8", "full"):
        for M in E.FAVOR_M:
            add(f"favor_{space}_M{M}", f"FAVOR+ {space} M={M} (5-seed mean)", M, "favor", ref=("dense" if space == "full" else "r8"))
    return reg


REG = registry()
FAVOR_BASE = [k for k in REG if k.startswith("favor_")]


# ------------------------------------------------------------------ bootstrap of functions of cluster means
def multi_cluster_boot(per_cluster, fn, reps=REPS, seed=SEED):
    """per_cluster: {cluster: np.array(K)} window-averaged values of K quantities per cluster.
    Point estimate and 95% CI of fn(task-equal cluster means), resampling clusters within task jointly for all K
    (b4 RNG scheme: tasks sorted, one integers() draw per task). fn maps an (..., K) array to (...)."""
    tasks = defaultdict(list)
    for c, v in sorted(per_cluster.items()):
        tasks[c.split(":")[0]].append(np.asarray(v, float))
    rng = np.random.default_rng(seed)
    samples, means = [], []
    for task, data in sorted(tasks.items()):
        data = np.asarray(data)                               # (n, K)
        idx = rng.integers(0, len(data), size=(reps, len(data)))
        samples.append(data[idx].mean(axis=1))                # (reps, K)
        means.append(data.mean(axis=0))
    s = np.mean(samples, axis=0)
    est = fn(np.mean(means, axis=0))
    boot = fn(s)
    degenerate = any(len(d) < 2 for d in tasks.values())
    return dict(estimate=float(est), ci95=None if degenerate else [float(x) for x in np.nanquantile(boot, [.025, .975])],
                clusters=len(per_cluster))


def per_cluster_means(wins, keys, field):
    per = defaultdict(list)
    for w in wins:
        per[w["cluster"]].append([w[field][k] for k in keys])
    return {c: np.mean(v, axis=0) for c, v in per.items()}


# ------------------------------------------------------------------ loading
def load_model(root, model):
    rows = [json.loads(l) for l in open(os.path.join(root, model, "summary.jsonl"))]
    rows.sort(key=lambda r: (r["unit"], r["window"]))
    wins = []
    for r in rows:
        z = np.load(os.path.join(root, model, f"{r['unit']}.{r['window']}.npz"))
        err = {k[4:]: z[k] for k in z.files if k.startswith("err.")}
        vec = {k[4:]: z[k] for k in z.files if k.startswith("vec.")}
        wins.append(dict(row=r, err=err, vec=vec))
    return rows, wins


def window_fields(w):
    """Synthetic b4-style row with the aggregation fields computed from the per-row arrays."""
    r, err, vec = w["row"], w["err"], w["vec"]
    main, noanc, valid, le3, inval = {}, {}, {}, {}, {}
    for key, meta in REG.items():
        if meta["family"] == "favor":
            arrs = [err[f"{key}_s{s}"] for s in E.FAVOR_SEEDS]
            a = np.mean(arrs, axis=0)
            main[key] = float(np.mean(a))
            noanc[key] = float(np.mean(a[1:]))
            valid[key] = main[key]
            le3[key] = float(np.mean([np.mean(x <= 0.03) for x in arrs]))
            inval[key] = 0.0
            for s in E.FAVOR_SEEDS:
                x = err[f"{key}_s{s}"]
                main[f"{key}_s{s}"] = float(np.mean(x))
                le3[f"{key}_s{s}"] = float(np.mean(x <= 0.03))
            continue
        a = err[key]
        bad = vec[f"zbad.{key}"] > 0 if meta["signed"] else np.zeros(a.shape, bool)
        fin = np.isfinite(a)
        main[key] = float(np.mean(a[fin])) if fin.any() else float("nan")
        noanc[key] = float(np.mean(a[1:][fin[1:]])) if fin[1:].any() else float("nan")
        ok = fin & ~bad
        valid[key] = float(np.mean(a[ok])) if ok.any() else float("nan")
        le3[key] = float(np.mean(a[fin] <= 0.03)) if fin.any() else float("nan")
        inval[key] = float(np.mean(bad | ~fin))
    return dict(cluster=r["cluster"], model=r["model"], unit=r["unit"], window=r["window"], seq_index=r["seq_index"],
                layer=r["layer"], err_mean=main, err_noanchor=noanc, err_valid=valid, err_le03=le3, invalid=inval,
                history=r["scalars"]["history"])


def lvl(wins, key, field="err_mean"):
    rows = [dict(cluster=w["cluster"], v={key: w[field][key]}) for w in wins]
    return capagg.level_cluster_stat(rows, key, "v")


def fmt(x, d=4):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def fmt_ci(ci, d=4):
    return "-" if not ci else f"[{ci[0]:.{d}f},{ci[1]:.{d}f}]"


# ------------------------------------------------------------------ main pieces
def levels_table(W):
    out = {}
    for key, meta in REG.items():
        rec = dict(meta)
        for m in MODELS:
            st = lvl(W[m], key)
            rec[m] = dict(mean=st["estimate"], ci95=st["ci95"], clusters=st["clusters"],
                          le3=lvl(W[m], key, "err_le03")["estimate"],
                          mean_noanchor=lvl(W[m], key, "err_noanchor")["estimate"],
                          mean_valid_rows=lvl(W[m], key, "err_valid")["estimate"] if meta["signed"] else None,
                          invalid_row_frac=float(np.mean([w["invalid"][key] for w in W[m]])))
            if meta["family"] == "favor":
                seeds = [lvl(W[m], f"{key}_s{s}")["estimate"] for s in E.FAVOR_SEEDS]
                rec[m]["seed_means"] = seeds
                rec[m]["seed_sd"] = float(np.std(seeds, ddof=1))
        out[key] = rec
    return out


def paired_and_gap(W, levels):
    res = {}
    for key, meta in REG.items():
        if key in ("p2", "diag"):
            continue
        rec = {}
        for m in MODELS:
            pc = per_cluster_means(W[m], [key, "p2", "diag"], "err_mean")
            diff = multi_cluster_boot(pc, lambda a: a[..., 0] - a[..., 1])
            g = multi_cluster_boot(pc, lambda a: (a[..., 1] - a[..., 0]) / (a[..., 1] - a[..., 2]))
            e_x, e_p, e_d = levels[key][m]["mean"], levels["p2"][m]["mean"], levels["diag"][m]["mean"]
            rec[m] = dict(paired_minus_p2=diff["estimate"], paired_ci95=diff["ci95"], g=g["estimate"], g_ci95=g["ci95"],
                          threshold=e_d + 0.25 * (e_p - e_d), le_threshold=bool(e_x <= e_d + 0.25 * (e_p - e_d)),
                          le_125_diag=bool(e_x <= 1.25 * e_d), ratio_to_diag=e_x / e_d)
        rec["closes_gap_both_models"] = all(rec[m]["le_threshold"] for m in MODELS)
        rec["within_1.25_diag_both_models"] = all(rec[m]["le_125_diag"] for m in MODELS)
        res[key] = rec
    return res


POLY_PAIRS = (("taylor4", "p2s2"), ("taylor6", "p2s2"), ("taylor8", "p2s4"), ("taylor4", "p2"), ("taylor6", "taylor4"),
              ("favor_r8_M495", "p2s2"), ("favor_r8_M45", "p2"))


def poly_pairs(W):
    """Paired differences (a - b, b4 protocol) between realizations with the same or comparable state counts."""
    out = {}
    for a, b in POLY_PAIRS:
        rec = {}
        for m in MODELS:
            st = multi_cluster_boot(per_cluster_means(W[m], [a, b], "err_mean"), lambda x: x[..., 0] - x[..., 1])
            rec[m] = dict(diff=st["estimate"], ci95=st["ci95"],
                          reading=("a worse" if st["ci95"][0] > 0 else "a better" if st["ci95"][1] < 0 else "no detectable difference"))
        out[f"{a}-{b}"] = rec
    return out


def sign_split(W):
    out = {}
    specs = {"p2": ("p2", "p2_negexact", "p2_posexact", "diag"), "p2s2": ("p2s2", "p2s2_negexact", "p2s2_posexact", "diag"),
             "gate128_p2": ("gate128_p2", "gate128_p2_negexact", "gate128_p2_posexact", "gate128_exactexp")}
    for name, (P, Pn, Pp, Dg) in specs.items():
        rec = {}
        for field in ("err_mean", "err_noanchor"):
            sub = {}
            for m in MODELS:
                pc = per_cluster_means(W[m], [P, Pn, Pp, Dg], field)
                gn = multi_cluster_boot(pc, lambda a: (a[..., 0] - a[..., 1]) / (a[..., 0] - a[..., 3]))
                gp = multi_cluster_boot(pc, lambda a: (a[..., 0] - a[..., 2]) / (a[..., 0] - a[..., 3]))
                gi = multi_cluster_boot(pc, lambda a: 1 - (a[..., 0] - a[..., 1]) / (a[..., 0] - a[..., 3]) - (a[..., 0] - a[..., 2]) / (a[..., 0] - a[..., 3]))
                sub[m] = dict(g_neg=gn["estimate"], g_neg_ci95=gn["ci95"], g_pos=gp["estimate"], g_pos_ci95=gp["ci95"],
                              interaction=gi["estimate"], interaction_ci95=gi["ci95"],
                              larger_side="neg" if gn["estimate"] > gp["estimate"] else "pos")
            rec["with_anchor_rows" if field == "err_mean" else "no_anchor_rows"] = sub
        s = rec["with_anchor_rows"]
        neg_dom = all(s[m]["g_neg"] >= .60 for m in MODELS) and all(s[m]["g_pos"] <= .40 for m in MODELS)
        pos_dom = all(s[m]["g_pos"] >= .60 for m in MODELS) and all(s[m]["g_neg"] <= .40 for m in MODELS)
        rec["verdict"] = "negative side dominates" if neg_dom else "positive side dominates" if pos_dom else "both sides contribute"
        rec["larger_side_by_model"] = {m: s[m]["larger_side"] for m in MODELS}
        rec["model_dependent"] = len(set(rec["larger_side_by_model"].values())) > 1
        rec["role"] = "primary (rule applies)" if name == "p2" else "descriptive"
        out[name] = rec
    return out


def weighted_kernel(W):
    out = {}
    for X in E.WK_KEYS:
        rec = {}
        for version in ("dense", "proj"):
            if version == "proj" and X not in E.WK_PROJ:
                continue
            sub = {}
            for m in MODELS:
                act, bnd, hgm, gneg, gpos = [], [], [], [], []
                for w in W[m]:
                    v = w["vec"]
                    if version == "dense":
                        a = w["err"][X] if not X.startswith("favor") else w["err"][X]
                        gn, gp, h = v[f"wk.{X}.dn"], v[f"wk.{X}.dp"], v["h_dense"]
                    else:
                        a = v[f"wk.{X}.errdiag"]
                        gn, gp, h = v[f"wk.{X}.pn"], v[f"wk.{X}.pp"], v["h_diag"]
                    act.append(a); gneg.append(gn); gpos.append(gp); hgm.append(h * (gn + gp)); bnd.append(2 * h * (gn + gp))
                act, bnd, hgm, gneg, gpos = (np.stack(x) for x in (act, bnd, hgm, gneg, gpos))   # (windows, 32)
                viol = int((act > bnd * (1 + 1e-9) + 1e-12).sum())
                A, Bd = act[:, 1:].ravel(), bnd[:, 1:].ravel()
                ok = (A > 0) & np.isfinite(A) & np.isfinite(Bd)
                ratio = Bd[ok] / A[ok]
                sub[m] = dict(violations=viol, rows=int(act.size),
                              max_actual_over_bound=float(np.nanmax(np.where(bnd > 0, act / np.where(bnd > 0, bnd, 1), 0))),
                              ratio_median=float(np.median(ratio)), ratio_q10=float(np.quantile(ratio, .1)), ratio_q90=float(np.quantile(ratio, .9)),
                              bound_median=float(np.median(Bd)), bound_q10=float(np.quantile(Bd, .1)), bound_q90=float(np.quantile(Bd, .9)),
                              actual_median=float(np.median(A)),
                              spearman_hGM_err=spearman(hgm[:, 1:].ravel(), A),
                              spearman_Gneg_M_err=spearman(gneg[:, 1:].ravel(), A),
                              spearman_Gpos_M_err=spearman(gpos[:, 1:].ravel(), A),
                              spearman_hGM_err_all_rows=spearman(hgm.ravel(), act.ravel()),
                              mean_Gneg_M=float(gneg[:, 1:].mean()), mean_Gpos_M=float(gpos[:, 1:].mean()))
            sub["loose_gt10"] = any(sub[m]["ratio_median"] > 10 for m in MODELS)
            sub["rank_lt05"] = any(not (sub[m]["spearman_hGM_err"] >= 0.5) for m in MODELS)
            rec[version] = sub
        out[X] = rec
    p2d = out["p2"]["dense"]
    verdict = dict(
        decided_on="P2, dense version (preregistered)",
        loose_gt10=p2d["loose_gt10"],
        rank_lt05=p2d["rank_lt05"],
        app_b_quantitative_use="qualitative sentence only" if p2d["loose_gt10"] else "bound can be quoted with its tightness",
        rank_sentence=("the weighted kernel error bounds but does not rank the output error" if p2d["rank_lt05"] else None),
        violations_total_dense=sum(out[X]["dense"][m]["violations"] for X in out for m in MODELS),
        violations_total_proj=sum(out[X]["proj"][m]["violations"] for X in out if "proj" in out[X] for m in MODELS))
    return out, verdict


def s40_conditions(W):
    """Numbers S40 conditions on: T4 vs P2(t/2)^2 anchor-weighted defect on t<0; P2 positive-side defect share on top N/128 keys."""
    res = {}
    for m in MODELS:
        def pooled(key):
            return float(np.mean(np.concatenate([w["vec"][key][1:] for w in W[m]])))
        t4n, p22n = pooled("wk.taylor4.pn"), pooled("wk.p2s2.pn")
        t4nd, p22nd = pooled("wk.taylor4.dn"), pooled("wk.p2s2.dn")
        top = np.concatenate([w["vec"]["wk.p2.pp_top128"][1:] for w in W[m]])
        allp = np.concatenate([w["vec"]["wk.p2.pp"][1:] for w in W[m]])
        share = np.where(allp > 0, top / np.where(allp > 0, allp, 1), np.nan)
        res[m] = dict(taylor4_defect_neg_proj=t4n, p2s2_defect_neg_proj=p22n, taylor4_gt_p2s2_neg_proj=bool(t4n > p22n),
                      taylor4_defect_neg_dense=t4nd, p2s2_defect_neg_dense=p22nd, taylor4_gt_p2s2_neg_dense=bool(t4nd > p22nd),
                      p2_pos_defect_share_top128_pooled=float(top.mean() / allp.mean()),
                      p2_pos_defect_share_top128_row_median=float(np.nanmedian(share)))
    res["taylor4_neg_defect_exceeds_p2s2_both_models_proj"] = all(res[m]["taylor4_gt_p2s2_neg_proj"] for m in MODELS)
    res["p2_pos_top128_share_ge_05_both_models_pooled"] = all(res[m]["p2_pos_defect_share_top128_pooled"] >= .5 for m in MODELS)
    res["definitions"] = ("defects are the projected-version anchor-weighted kernel defects Gamma^-_i/M_i (sum_j p_a(j)|P-e^t| over t<0, "
                          "divided by M_i, not multiplied by h), pooled mean over rows 1..31; the top-N/128 share is sum over the top N/128 keys "
                          "by p_a of p_a|P2-e^t| on t>=0 divided by the same sum over all keys, pooled (ratio of means) and per-row median")
    return res


def pilot_repro(W):
    res, ok_all = {}, True
    for m in MODELS:
        sel = [w for w in W[m] if w["row"]["seq_index"] == 4 and w["row"]["layer"] in PILOT_LAYERS[m]]
        pool = lambda key: float(np.mean(np.concatenate([w["err"][key][1:] for w in sel])))   # noqa: E731
        vpool = lambda key: float(np.mean(np.concatenate([w["vec"][key][1:] for w in sel])))  # noqa: E731
        e = {k: pool(k) for k in ("taylor4", "p2s2", "taylor6", "diag", "p2", "p2_negexact", "p2_posexact")}
        gap = e["p2"] - e["diag"]
        got = dict(taylor4=e["taylor4"], p2s2=e["p2s2"], taylor6=e["taylor6"], diag=e["diag"], p2=e["p2"],
                   g_neg=(e["p2"] - e["p2_negexact"]) / gap, g_pos=(e["p2"] - e["p2_posexact"]) / gap,
                   wdefect_neg=vpool("wk.p2.pn"), wdefect_pos=vpool("wk.p2.pp"),
                   n_windows=len(sel), n_rows=int(sum(len(w["err"]["p2"]) - 1 for w in sel)))
        cmp = {}
        for k, ref in PILOT[m].items():
            if k in ("n_windows", "n_rows"):
                cmp[k] = dict(got=got[k], pilot=ref, ok=got[k] == ref)
            else:
                cmp[k] = dict(got=got[k], pilot=ref, diff=got[k] - ref, ok=abs(got[k] - ref) <= PILOT_TOL)
            ok_all &= cmp[k]["ok"]
        idx = MODELS.index(m)
        cmp_plan = {k: dict(got=got[k], plan=v[idx], ok=abs(round(got[k], 2 if k.startswith("g_") else 4 if k in ("taylor4", "p2s2", "taylor6") else 3) - v[idx]) < 1e-9)
                    for k, v in PILOT_PLAN.items()}
        res[m] = dict(vs_tail_pilot_json=cmp, vs_plan_rounded=cmp_plan)
    res["all_within_0.0005_of_tail_pilot"] = bool(ok_all)
    res["subset"] = "seq 4; Llama layers 0,4,..,24; Qwen 0,4,..,32; both heads; quarter+late; rows 1..31; pooled row means"
    return res


def sanity(levels, b4_levels):
    out, ok = {}, True
    for key, refs in SANITY.items():
        for i, m in enumerate(MODELS):
            got = levels[key][m]["mean"]
            b4 = float(b4_levels[(m, "local.r8.p2" if key == "p2" else "local.r8.exactexp")][2])
            good = abs(got - refs[i]) <= SANITY_TOL
            ok &= good
            out[f"{key}.{m}"] = dict(got=got, paper=refs[i], diff=got - refs[i], b4_test_printed=b4, ok=good)
    out["all_within_0.0003"] = bool(ok)
    return out


def t_stats(W):
    res = {}
    for m in MODELS:
        cat = lambda key: np.concatenate([w["vec"][key][1:] for w in W[m]])    # noqa: E731
        tmin, tmax = cat("tmin"), cat("tmax")
        amax = np.maximum(np.abs(tmin), np.abs(tmax))
        wmax = [max(abs(w["row"]["vec_max"]["tmax"]), abs(np.min(w["vec"]["tmin"]))) for w in W[m]]
        rec = dict(row_tmax_median=float(np.median(tmax)), row_tmin_median=float(np.median(tmin)),
                   row_abs_t_max_median=float(np.median(amax)), row_abs_t_max_p99=float(np.quantile(amax, .99)),
                   window_abs_t_max_median=float(np.median(wmax)),
                   frac_keys_abs_t_gt_B=float(np.mean([w["row"]["scalars"]["frac_abs_t_gt_B"] for w in W[m]])))
        for tag in ("cz2", "cz2_wa"):
            for q in (50, 90, 99):
                x = cat(f"{tag}_q{q}")
                rec[f"{tag}_q{q}_row_median"] = float(np.median(x))
                rec[f"{tag}_q{q}_row_p90"] = float(np.quantile(x, .9))
        res[m] = rec
    res["definitions"] = ("rows 1..31 of all test windows; tmin/tmax over history keys; cz2 = ||c_i + z_j||^2 in the local r=8 "
                          "coordinates, its row-wise quantiles under the dense history-conditional attention (cz2) or p_a (cz2_wa)")
    return res


def cheb_diag(W):
    res = {}
    for key in E.SIGNED:
        rec = {}
        for m in MODELS:
            neg = np.concatenate([w["vec"][f"neg.{key}"] for w in W[m]])
            bad = np.concatenate([w["vec"][f"zbad.{key}"] for w in W[m]])
            rec[m] = dict(mean_neg_key_frac=float(neg.mean()), rows_with_negative_weights=float(np.mean(neg > 0)),
                          rows_Z_le_0=float(bad.mean()), windows_with_Z_le_0=float(np.mean([w["vec"][f"zbad.{key}"].any() for w in W[m]])))
        res[key] = rec
    return res


def densities(W):
    res = {}
    edges = E.HIST_EDGES
    zero_bin = int(np.searchsorted(edges, 0.0, side="right"))       # torch.bucketize(right=True) index of t = 0
    for m in MODELS:
        rec = {}
        for kind in ("count", "attn", "anchor"):
            hs = []
            for w in W[m]:
                h = np.array(w["vec"][f"hist.{kind}"], dtype=float)
                # the anchor row has t = 0 exactly for every history key: remove its exact contribution
                # (N keys for count, total weight 1 for the row-normalized attention and for p_a)
                sub = float(w["history"]) if kind == "count" else 1.0
                assert h[zero_bin] >= sub - 1e-9, (w["unit"], kind)
                h[zero_bin] -= sub
                hs.append(h)
            hs = np.stack(hs)
            hs = hs / hs.sum(axis=1, keepdims=True)
            avg = hs.mean(axis=0)
            rec[kind] = dict(inner_density=(avg[1:-1] / np.diff(edges)).tolist(), under=float(avg[0]), over=float(avg[-1]))
        res[m] = rec
    res["edges"] = edges.tolist()
    res["definition"] = "window-equal average of per-window normalized histograms of t (rows 1..31 x history keys; the anchor row, t = 0, is removed exactly) with weights 1 (count), dense history-conditional attention (attn), p_a (anchor)"
    return res


def cost_points(W, b4_root):
    res = {}
    for m in MODELS:
        rows = [json.loads(l) for l in open(os.path.join(b4_root, m, "summary.jsonl"))]
        gates = []
        for tag, frac in (("f0.007812", "N/128"), ("f0.015625", "N/64"), ("f0.062500", "N/16")):
            key = f"gate.anchor_mass.{tag}.anchor_only"
            st = capagg.level_cluster_stat(rows, key)
            fl = [r["scalars"][f"{tag}.m"] * (D + DV) + (D + DV + 1) for r in rows]
            gates.append(dict(m=frac, key=key, mean=st["estimate"], ci95=st["ci95"], floats_per_block_mean=float(np.mean(fl))))
        dense = float(np.mean([r["scalars"]["history"] * (D + DV) for r in rows]))
        res[m] = dict(gate=gates, dense_floats_per_block_mean=dense,
                      history_mean=float(np.mean([r["scalars"]["history"] for r in rows])))
    return res


def outcome(levels, gap):
    closers = [k for k, r in gap.items() if r["closes_gap_both_models"]]
    sep_closers = [k for k in closers if REG[k]["separable"] and not REG[k]["oracle"] and REG[k]["reference"] == "r8"]
    small = [k for k in sep_closers if REG[k]["features"] <= 495]
    best = {}
    for budget in (45, 495, 3003, 12870):
        cands = [k for k in gap if REG[k]["separable"] and not REG[k]["oracle"] and REG[k]["reference"] == "r8"
                 and REG[k]["features"] is not None and REG[k]["features"] <= budget]
        if cands:
            k = max(cands, key=lambda k: min(gap[k][m]["g"] for m in MODELS))
            best[str(budget)] = dict(key=k, g={m: gap[k][m]["g"] for m in MODELS})
    return dict(closers_any=closers, closers_separable_nonoracle=sep_closers, closers_le_495_states=small,
                best_min_g_by_state_budget=best,
                outcome="B" if small else "A",
                note=("Outcome B requires a non-oracle separable realization with <= 495 states (the plan's outcome-A sentence "
                      "is scoped to <= 495 states); closers with more states are listed separately"))


# ------------------------------------------------------------------ markdown
def write_md(path, agg):
    L = []
    lv, gp = agg["levels"], agg["gap"]
    L.append("# S21 e3_kernels: other separable realizations on local r=8 coordinates (test split, float64)\n")
    L.append(f"Windows: {agg['windows']}. b4 protocol (task-equal cluster means, 95% cluster bootstrap). "
             "Mean L2/Vmax against dense; g = (P2 - X)/(P2 - diag); rule: g >= .75 on both models.\n")
    L.append("## Candidates\n")
    L.append("| key | candidate | features | floats/block | order@0 | min P | Llama mean [CI] | le3 | no-anchor | Qwen mean [CI] | le3 | no-anchor | invalid rows L/Q | g Llama | g Qwen | closes |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in lv.items():
        if REG[k]["family"] in ("gate",):
            continue
        g = gp.get(k)
        L.append("| {} | {}{} | {} | {} | {} | {} | {} {} | {} | {} | {} {} | {} | {} | {}/{} | {} | {} | {} |".format(
            k, r["label"], " †" if r["reference"] == "dense" else "", r["features"] or "-",
            f"{r['floats_per_block']:,}" if r["floats_per_block"] else "-", r["order_at_0"] or "-",
            fmt(r["min_value"], 4) if r["min_value"] else "-",
            fmt(r["llama"]["mean"]), fmt_ci(r["llama"]["ci95"]), fmt(r["llama"]["le3"], 3), fmt(r["llama"]["mean_noanchor"]),
            fmt(r["qwen"]["mean"]), fmt_ci(r["qwen"]["ci95"]), fmt(r["qwen"]["le3"], 3), fmt(r["qwen"]["mean_noanchor"]),
            fmt(r["llama"]["invalid_row_frac"], 3), fmt(r["qwen"]["invalid_row_frac"], 3),
            fmt(g["llama"]["g"], 3) if g else "-", fmt(g["qwen"]["g"], 3) if g else "-",
            ("yes" if g["closes_gap_both_models"] else "no") if g else "-"))
    L.append("\n† full-dimensional FAVOR+ approximates the dense interaction; its reference is dense (error 0), so its g is not a gap closure on r=8.\n")
    L.append("## Gated rows (b4 gate N/128, remainders)\n")
    L.append("| key | Llama | Qwen |\n|---|---|---|")
    for k, r in lv.items():
        if REG[k]["family"] == "gate":
            L.append(f"| {k} | {fmt(r['llama']['mean'])} {fmt_ci(r['llama']['ci95'])} | {fmt(r['qwen']['mean'])} {fmt_ci(r['qwen']['ci95'])} |")
    L.append("\n## Paired difference to P2 (X - P2)\n")
    L.append("| key | Llama | Qwen |\n|---|---|---|")
    for k, r in gp.items():
        L.append(f"| {k} | {r['llama']['paired_minus_p2']:+.4f} {fmt_ci(r['llama']['paired_ci95'])} | {r['qwen']['paired_minus_p2']:+.4f} {fmt_ci(r['qwen']['paired_ci95'])} |")
    L.append("\n## Paired differences between realizations (a - b)\n")
    L.append("| pair | Llama | Qwen |\n|---|---|---|")
    for k, r in agg["poly_pairs"].items():
        L.append(f"| {k} | {r['llama']['diff']:+.5f} {fmt_ci(r['llama']['ci95'], 5)} ({r['llama']['reading']}) | {r['qwen']['diff']:+.5f} {fmt_ci(r['qwen']['ci95'], 5)} ({r['qwen']['reading']}) |")
    L.append("\n## Sanity (1)\n")
    for k, v in agg["sanity"].items():
        if isinstance(v, dict):
            L.append(f"- {k}: {v['got']:.5f} vs paper {v['paper']:.4f} (diff {v['diff']:+.5f}) {'OK' if v['ok'] else 'FAIL'}")
    L.append(f"\n## Outcome\n\n```\n{json.dumps(agg['outcome'], indent=1)}\n```\n")
    L.append("## Sign split (8)\n")
    for name, rec in agg["sign_split"].items():
        s = rec["with_anchor_rows"]
        L.append(f"- {name} ({rec['role']}): verdict **{rec['verdict']}**; larger side {rec['larger_side_by_model']}; " +
                 "; ".join(f"{m}: g_neg {s[m]['g_neg']:.3f} {fmt_ci(s[m]['g_neg_ci95'],3)}, g_pos {s[m]['g_pos']:.3f} {fmt_ci(s[m]['g_pos_ci95'],3)}, "
                           f"interaction {s[m]['interaction']:+.3f} {fmt_ci(s[m]['interaction_ci95'],3)}" for m in MODELS))
    L.append("\n## Weighted kernel error (9)\n")
    L.append("| realization | version | Llama ratio med [q10,q90] | viol | rho(hG/M,err) | rho(G-/M) | rho(G+/M) | Qwen ratio med [q10,q90] | viol | rho(hG/M,err) | rho(G-/M) | rho(G+/M) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for X, rec in agg["weighted_kernel"].items():
        for ver, sub in rec.items():
            cells = []
            for m in MODELS:
                s = sub[m]
                cells.append(f"{s['ratio_median']:.1f} [{s['ratio_q10']:.1f},{s['ratio_q90']:.1f}] | {s['violations']} | "
                             f"{s['spearman_hGM_err']:.3f} | {s['spearman_Gneg_M_err']:.3f} | {s['spearman_Gpos_M_err']:.3f}")
            L.append(f"| {X} | {ver} | " + " | ".join(cells) + " |")
    L.append(f"\nVerdict: `{json.dumps(agg['weighted_kernel_verdict'])}`\n")
    L.append(f"## Pilot reproduction (6)\n\nall within ±.0005 of tail_pilot.json: {agg['pilot_reproduction']['all_within_0.0005_of_tail_pilot']}\n")
    for m in MODELS:
        L.append(f"- {m}: " + ", ".join(f"{k} {v['got']:.5f}" if isinstance(v['got'], float) else f"{k} {v['got']}"
                                         for k, v in agg["pilot_reproduction"][m]["vs_tail_pilot_json"].items()))
    L.append("\n## Conditions for S40\n")
    L.append(f"```\n{json.dumps(agg['s40_conditions'], indent=1)}\n```\n")
    L.append("## Chebyshev (raw) negative weights and Z<=0 rows\n")
    L.append("| key | Llama neg-key frac | rows w/ neg | Z<=0 rows | Qwen neg-key frac | rows w/ neg | Z<=0 rows |\n|---|---|---|---|---|---|---|")
    for k, r in agg["chebyshev_signed"].items():
        L.append(f"| {k} | {r['llama']['mean_neg_key_frac']:.3f} | {r['llama']['rows_with_negative_weights']:.3f} | {r['llama']['rows_Z_le_0']:.3f} | "
                 f"{r['qwen']['mean_neg_key_frac']:.3f} | {r['qwen']['rows_with_negative_weights']:.3f} | {r['qwen']['rows_Z_le_0']:.3f} |")
    L.append(f"\n## t statistics (for S50)\n\n```\n{json.dumps(agg['t_stats'], indent=1)}\n```\n")
    L.append(f"## Cost points (gate from b4_test)\n\n```\n{json.dumps(agg['cost_points'], indent=1)}\n```\n")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "results", "round1", "S21", "e3_kernels"))
    ap.add_argument("--b4-root", default=os.path.join(REPO, "results", "b4_test"))
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    out_dir = args.out_dir or args.root
    t0 = time.time()
    prereg_raw = open(os.path.join(HERE, "prereg_rules.json"), "rb").read()
    prereg_sha = hashlib.sha256(prereg_raw).hexdigest()
    old = json.load(open(os.path.join(args.root, "aggregate.json")))
    assert old["preregistered_sha256"] == prereg_sha and old["preregistered"] == json.loads(prereg_raw), "preregistered block changed"
    W, nwin = {}, 0
    for m in MODELS:
        rows, wins = load_model(args.root, m)
        for w in wins:
            w.update(window_fields(w))
        W[m] = wins
        nwin += len(wins)
        # the npz-derived window means of positive candidates must equal the summary err_mean
        for w in wins[:50]:
            for k in ("p2", "diag", "taylor4"):
                assert abs(w["err_mean"][k] - w["row"]["err_mean"][k]) < 1e-15
    b4_levels = {(r[0], r[1]): r for r in json.load(open(os.path.join(args.b4_root, "aggregate.json")))["levels"]}
    levels = levels_table(W)
    gap = paired_and_gap(W, levels)
    wk, wk_verdict = weighted_kernel(W)
    agg = dict(status="complete", preregistered=old["preregistered"], preregistered_sha256=prereg_sha,
               preregistered_source=old["preregistered_source"],
               windows=nwin, windows_by_model={m: len(W[m]) for m in MODELS},
               split_check_all_windows={m: int(sum(w["row"]["scalars"]["split_check.p2"] and w["row"]["scalars"]["split_check.p2s2"] for w in W[m])) for m in MODELS},
               taylor_min_positive_all_windows={m: bool(all(w["row"]["scalars"][f"taylor{n}.min"] > 0 for w in W[m] for n in E.DEGREES)) for m in MODELS},
               sanity=sanity(levels, b4_levels), levels=levels, gap=gap, outcome=outcome(levels, gap),
               poly_pairs=poly_pairs(W), sign_split=sign_split(W), weighted_kernel=wk, weighted_kernel_verdict=wk_verdict,
               s40_conditions=s40_conditions(W), pilot_reproduction=pilot_repro(W), t_stats=t_stats(W),
               chebyshev_signed=cheb_diag(W), densities=densities(W), cost_points=cost_points(W, args.b4_root),
               fixed_interval_B=E.FIXED_B,
               key_notes=dict(p2s2="P2(t/2)^2; the old h2lab/b0 key 'p4' is this polynomial (degree 4, second-order accurate), not the degree-4 Taylor polynomial",
                              taylor4="true degree-4 Taylor polynomial T4 (fourth-order accurate), 495 features"),
               elapsed_s=round(time.time() - t0, 1))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
    write_md(os.path.join(out_dir, "aggregate.md"), agg)
    print(json.dumps(dict(windows=nwin, sanity=agg["sanity"]["all_within_0.0003"], outcome=agg["outcome"]["outcome"],
                          pilot=agg["pilot_reproduction"]["all_within_0.0005_of_tail_pilot"],
                          sign_split=agg["sign_split"]["p2"]["verdict"], wk=wk_verdict, elapsed=agg["elapsed_s"]), indent=1))


if __name__ == "__main__":
    main()
