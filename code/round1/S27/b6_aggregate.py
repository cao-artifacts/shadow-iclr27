"""S27 aggregation: m_eps(N), the exponent alpha, fixed-m curves, and the matched question-row analysis.

Reads the capsweep output of b6_budget_scaling (results/round1/S27/sweep/{llama,qwen}/summary.jsonl) and the
round-2 e2e unit JSONs (results/e2e_r2/<run>/, through fd_anchor_pertask.load_units, plan step S08), and
writes into --out:

  per_window.jsonl     one row per window (identity, kind, N, m grid, window-mean errors for every
                       selector x remainder x metric, question-row errors for the question block, anchor tail
                       masses T and true outside shares on the m grid, Vmax / ||o|| means)
  rank_mass_grid.npz   the 64-point log-rank grid per window (for S44): r, T_first(r), T_max4(r),
                       p_first(r) (r-th largest anchor weight), share_first(r) (true outside share)
  aggregate.json       all statistics; curves.json the aggregated error curves e_N(m)

Definitions are those of results/round1/S27/prereg.json (written before the sweep). Aggregation follows
code/anchor/b4_aggregate.py: window values averaged within a cluster (task:seq), clusters equal within a
task, tasks equal; bootstrap = cluster resampling within task, 2000 replicates, seed 202609102 (tasks in
sorted order, one rng.integers(0, n, (2000, n)) draw per task). For alpha the whole pipeline (curves,
m_eps(N), OLS slope) is recomputed per replicate on the same draws; a cluster without a window at some N
(LongBench) is skipped in that N's task mean (nan-mean over the resampled clusters).
Deterministic: a rerun is byte-identical.

Usage: python3 code/round1/S27/b6_aggregate.py --sweep results/round1/S27/sweep --out results/round1/S27
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

from b4_aggregate import cluster_bootstrap  # noqa: E402

N_GRID = (1024, 2048, 4096, 8192, 12288, 16320)
Q_N = 16352
SELECTORS = ("first", "max4", "own")
REMAINDERS = ("zero", "drop")
METRICS = ("l2v", "rel")
EPS = {"l2v": (0.01, 0.02, 0.03), "rel": (0.02, 0.05, 0.10)}
EPS_PRIMARY = {"l2v": 0.03, "rel": 0.05}
FIXED_M = (256, 1024)
SETS = {"all": ("filler", "lb"), "synthetic": ("filler",), "longbench": ("lb",)}
REPS, SEED = 2000, 202609102
RUNS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
HQ = {"llama": 24, "qwen": 32}
SYNTH = ("fwe", "niah", "vt")
ARM4, ARM1 = "fixed_mean_1/4@a4", "fixed_mean_1/4"
FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
FLAG = {0: "ok", 1: "left", 2: "right"}


def frac_m(n, f):
    return max(1, int(round(f * n)))


def m_grid(n):
    ms = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096} | {frac_m(n, f) for f in FRACS}
    return sorted(m for m in ms if m < n)


def ckey(c):
    t, s = c.split(":")
    return (t, int(s))


def rnd(x, nd=6):
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rnd(v, nd) for v in x]
    x = float(x)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(f"{x:.{nd}g}")


def pct(x, q=(2.5, 97.5)):
    """Percentiles over finite-or-inf samples (NaN dropped). Linear interpolation (numpy default) when all
    samples are finite, the inverted-CDF rule when some are infinite (censored)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    method = "linear" if np.isfinite(x).all() else "inverted_cdf"
    return [float(v) for v in np.percentile(x, q, method=method)]


def category(ci):
    if ci is None:
        return "not_estimable"
    lo, hi = ci
    if 0.8 <= lo and hi <= 1.2:
        return "proportional"
    if hi < 0.8:
        return "sublinear"
    if lo > 1.2:
        return "superlinear"
    return "too_short"


# ============================================================================ loading
def load_sweep(root):
    rows = []
    for model in ("llama", "qwen"):
        with open(os.path.join(root, model, "summary.jsonl")) as fh:
            for line in fh:
                r = json.loads(line)
                s = r["scalars"]
                w = dict(model=r["model"], task=r["task"], seq=int(r["seq_index"]), cluster=r["cluster"],
                         layer=int(r["layer"]), head=int(r["head"]), head_index=int(r["head_index"]),
                         unit=r["unit"], window=r["window"], kind=s["kind"], N=int(s["N"]),
                         n_seq=int(s["n_seq"]), m=[int(x) for x in s["m"]], scalars=s)
                if w["m"] != m_grid(w["N"]):
                    raise AssertionError(f"m grid mismatch {w['unit']} {w['window']}")
                w["E"] = {k[4:]: np.asarray(v, dtype=float) for k, v in s.items() if k.startswith("err.")}
                rows.append(w)
    rows.sort(key=lambda w: (w["model"], w["task"], w["seq"], w["layer"], w["head"], w["N"]))
    if len({(w["model"], w["unit"], w["window"]) for w in rows}) != len(rows):
        raise AssertionError("duplicate windows in the sweep")
    return rows


def write_per_window(rows, out):
    with open(os.path.join(out, "per_window.jsonl"), "w") as fh:
        for w in rows:
            s = w["scalars"]
            rec = {k: w[k] for k in ("model", "task", "seq", "cluster", "layer", "head", "head_index", "unit",
                                     "window", "kind", "N", "n_seq", "m")}
            rec.update({k: s[k] for k in sorted(s) if not k.startswith("lg.") and k not in ("kind", "N", "n_seq", "m")})
            fh.write(json.dumps(rec) + "\n")
    arrays = defaultdict(list)
    for w in rows:
        s = w["scalars"]
        for k in ("model", "task", "unit", "kind", "window", "seq", "layer", "head", "N"):
            arrays[k].append(w[k])
        for k in ("r", "T_first", "T_max4", "p_first", "share_first"):
            arrays[k].append(s[f"lg.{k}"])
    npz = {k: np.asarray(v) for k, v in arrays.items()}
    npz["r"] = npz["r"].astype(np.int64)
    for k in ("T_first", "T_max4", "p_first", "share_first"):
        npz[k] = npz[k].astype(np.float64)
    npz["readme"] = np.asarray(
        "S27 rank-mass grid: one row per window of per_window.jsonl (same order). r = 64 log-spaced ranks "
        "round(geomspace(1, N, 64)); T_first(r) = block-first anchor mass outside its top-r keys; T_max4(r) = "
        "block-first anchor mass outside the top-r keys of the 4-anchor union (anchors 0,10,21,31); p_first(r) = "
        "r-th largest block-first anchor weight; share_first(r) = mean over the 32 rows of the true (dense) "
        "history-attention share outside the block-first top-r set. float64 CPU, N = history length.")
    with open(os.path.join(out, "rank_mass_grid.npz"), "wb") as fh:
        np.savez_compressed(fh, **npz)


class Table:
    """Cluster-mean curves: cm[(model, kind, N, key)] = {cluster: mean vector over its windows}."""

    def __init__(self, rows):
        acc = defaultdict(lambda: defaultdict(list))
        self.windows = defaultdict(list)
        for w in rows:
            self.windows[(w["model"], w["kind"], w["N"])].append(w)
            for k, v in w["E"].items():
                acc[(w["model"], w["kind"], w["N"], k)][w["cluster"]].append(v)
        self.cm = {key: {c: np.mean(v, axis=0) for c, v in sorted(d.items(), key=lambda kv: ckey(kv[0]))}
                   for key, d in acc.items()}

    def clusters(self, model, kinds, N, key):
        out = {}
        for kind in kinds:
            out.update(self.cm.get((model, kind, N, key), {}))
        return out

    def value_at_m(self, model, kinds, N, key, m):
        """{cluster: window-mean error at budget m} (m >= N is exact attention: 0)."""
        d = self.clusters(model, kinds, N, key)
        if m >= N:
            return {c: 0.0 for c in d}
        i = m_grid(N).index(m)
        return {c: float(v[i]) for c, v in d.items()}


# ============================================================================ interpolation
def m_eps_batch(ms, E, eps):
    """E [R, G] (eps scalar or [R]) -> (m [R], flag [R]: 0 ok / 1 left / 2 right / 3 nan).
    First grid point with e <= eps; log m interpolated linearly in log e between it and the previous point;
    left -> m = ms[0] (upper bound), right -> +inf."""
    E = np.atleast_2d(np.asarray(E, dtype=float))
    R, G = E.shape
    eps = np.broadcast_to(np.asarray(eps, dtype=float), (R,))
    below = E <= eps[:, None]
    anyb = below.any(axis=1)
    k = np.where(anyb, below.argmax(axis=1), -1)
    lm = np.log(np.asarray(ms, dtype=float))
    out = np.full(R, np.inf)
    flag = np.full(R, 2, dtype=np.int8)
    left = k == 0
    out[left] = ms[0]
    flag[left] = 1
    mid = k > 0
    if mid.any():
        kk = k[mid]
        e0, e1, ee = E[mid, kk - 1], E[mid, kk], eps[mid]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.log(ee) - np.log(e0)) / (np.log(e1) - np.log(e0))
            val = np.exp(lm[kk - 1] + t * (lm[kk] - lm[kk - 1]))
        val = np.where(e1 <= 0, np.asarray(ms, dtype=float)[kk], val)
        out[mid] = val
        flag[mid] = 0
    nan = np.isnan(E).any(axis=1) | np.isnan(eps)
    out[nan] = np.nan
    flag[nan] = 3
    return out, flag


def m_eps_one(ms, e, eps):
    m, f = m_eps_batch(ms, np.asarray(e, dtype=float)[None, :], eps)
    return float(m[0]), FLAG.get(int(f[0]), "nan")


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm = x - x.mean()
    s = float((xm * (y - y.mean())).sum() / (xm * xm).sum())
    return s, float(y.mean() - s * x.mean())


def masked_slopes(x, Y, mask):
    """Row-wise OLS slope of Y[r, mask[r]] on x[mask[r]]; NaN where fewer than 3 points."""
    W = mask.astype(float)
    n = W.sum(axis=1)
    Yz = np.where(mask, Y, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xb = (W * x[None, :]).sum(axis=1) / n
        yb = Yz.sum(axis=1) / n
        dx = np.where(mask, x[None, :] - xb[:, None], 0.0)
        s = (dx * (Yz - yb[:, None])).sum(axis=1) / (dx * dx).sum(axis=1)
    s[n < 3] = np.nan
    return s


# ============================================================================ cluster statistics
def task_split(d):
    tasks = defaultdict(list)
    for c in sorted(d, key=ckey):
        tasks[c.split(":")[0]].append(c)
    return dict(sorted(tasks.items()))


def draws_for(tasks):
    rng = np.random.default_rng(SEED)
    return {t: rng.integers(0, len(cs), size=(REPS, len(cs))) for t, cs in tasks.items()}


def te_point(mats):
    """{task: [n_c, G] (NaN rows = missing)} -> task-equal curve [G]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([np.nanmean(a, axis=0) for a in mats.values()]), axis=0)


def te_boot(mats, draws):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([np.nanmean(a[draws[t]], axis=1) for t, a in mats.items()]), axis=0)


def scaling_fit(tab, model, kinds, key, eps):
    """m_eps(N) on the aggregated curves, alpha, bootstrap. Cluster set = union over N (per task)."""
    per_N = {N: tab.clusters(model, kinds, N, key) for N in N_GRID}
    ns = [N for N in N_GRID if per_N[N]]
    allc = {}
    for N in ns:
        allc.update({c: None for c in per_N[N]})
    tasks = task_split(allc)
    draws = draws_for(tasks)
    point_m, point_f, boot_m, boot_f, curves, n_tasks, n_clusters = {}, {}, {}, {}, {}, {}, {}
    for N in ns:
        ms = m_grid(N)
        mats = {}
        for t, cs in tasks.items():
            rowsN = [per_N[N].get(c) for c in cs]
            if all(r is None for r in rowsN):
                continue
            mats[t] = np.stack([r if r is not None else np.full(len(ms), np.nan) for r in rowsN])
        curve = te_point(mats)
        curves[N] = curve
        m, f = m_eps_batch(ms, curve[None, :], eps)
        point_m[N], point_f[N] = float(m[0]), int(f[0])
        bm, bf = m_eps_batch(ms, te_boot(mats, {t: draws[t] for t in mats}), eps)
        boot_m[N], boot_f[N] = bm, bf
        n_tasks[N] = sorted(mats)
        n_clusters[N] = len(per_N[N])
    unc = [N for N in ns if point_f[N] == 0]
    res = dict(eps=eps, N=ns, m_eps={str(N): rnd(point_m[N]) for N in ns},
               flag={str(N): FLAG[point_f[N]] for N in ns}, uncensored_N=unc,
               n_left=sum(point_f[N] == 1 for N in ns), n_right=sum(point_f[N] == 2 for N in ns),
               tasks_per_N={str(N): n_tasks[N] for N in ns}, clusters_per_N={str(N): n_clusters[N] for N in ns})
    if len(unc) >= 3:
        a, b = ols_slope(np.log(unc), np.log([point_m[N] for N in unc]))
        res.update(alpha=rnd(a), intercept=rnd(b))
    else:
        res.update(alpha=None, intercept=None)
    M = np.stack([boot_m[N] for N in ns], axis=1)
    F = np.stack([boot_f[N] for N in ns], axis=1)
    mask = F == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        logM = np.log(np.where(mask, M, 1.0))
    alphas = masked_slopes(np.log(np.asarray(ns, dtype=float)), logM, mask)
    unc_mask = np.array([N in unc for N in ns])
    est = float(np.isfinite(alphas).mean())
    ci = pct(alphas) if est >= 0.5 and res["alpha"] is not None else None
    res.update(alpha_ci95=rnd(ci), alpha_boot_estimable=rnd(est),
               alpha_boot_same_uncensored_set=rnd(float((mask == unc_mask[None, :]).all(axis=1).mean())),
               category=category(ci) if res["alpha"] is not None else "not_estimable")
    res["m_eps_ci95"] = {str(N): rnd(pct(M[:, j])) for j, N in enumerate(ns)}
    res["boot_right_censored_share"] = {str(N): rnd(float((F[:, j] == 2).mean())) for j, N in enumerate(ns)}
    res["boot_left_censored_share"] = {str(N): rnd(float((F[:, j] == 1).mean())) for j, N in enumerate(ns)}
    return res, curves


def per_unit_slopes(tab, model, kinds, key, eps):
    """Per window m_eps on its own curve, per unit OLS slope over its uncensored N (>= 3)."""
    per_unit = defaultdict(dict)
    for N in N_GRID:
        ws = [w for kind in kinds for w in tab.windows.get((model, kind, N), [])]
        if not ws:
            continue
        m, f = m_eps_batch(m_grid(N), np.stack([w["E"][key] for w in ws]), eps)
        for w, mi, fi in zip(ws, m, f):
            per_unit[(w["cluster"], w["unit"])][N] = (mi, fi)
    ns = np.array(N_GRID, dtype=float)
    units = sorted(per_unit, key=lambda cu: (ckey(cu[0]), cu[1]))
    Y = np.zeros((len(units), len(N_GRID)))
    mask = np.zeros((len(units), len(N_GRID)), dtype=bool)
    for i, u in enumerate(units):
        for j, N in enumerate(N_GRID):
            if N in per_unit[u] and per_unit[u][N][1] == 0:
                Y[i, j] = math.log(per_unit[u][N][0])
                mask[i, j] = True
    s = masked_slopes(np.log(ns), Y, mask)
    ok = np.isfinite(s)
    out = dict(eps=eps, units=len(units), units_with_slope=int(ok.sum()),
               window_flags=dict(ok=int(sum(f == 0 for d in per_unit.values() for _, f in d.values())),
                                 left=int(sum(f == 1 for d in per_unit.values() for _, f in d.values())),
                                 right=int(sum(f == 2 for d in per_unit.values() for _, f in d.values()))))
    if not ok.any():
        out["median"] = None
        return out
    vals = s[ok]
    out.update(median=rnd(np.median(vals)), q25=rnd(np.percentile(vals, 25)), q75=rnd(np.percentile(vals, 75)))
    per_c = defaultdict(list)
    for (c, u), v, o in zip(units, s, ok):
        if o:
            per_c[c].append(v)
    tasks = task_split(per_c)
    draws = draws_for(tasks)
    arrs = {t: [np.asarray(per_c[c]) for c in cs] for t, cs in tasks.items()}
    meds = np.empty(REPS)
    for r in range(REPS):
        meds[r] = np.median(np.concatenate([arrs[t][i] for t in tasks for i in draws[t][r]]))
    out["median_ci95"] = rnd(pct(meds))
    return out


def level_stat(vals):
    if not vals:
        return None
    st = cluster_bootstrap(vals)
    return dict(mean=rnd(st["estimate"]), ci95=rnd(st["ci95"]), clusters=st["clusters"])


def ratio_boot(a, b):
    """Ratio of two task-equal cluster means; joint cluster resampling over the common clusters."""
    common = sorted(set(a) & set(b), key=ckey)
    if not common:
        return None
    tasks = task_split({c: None for c in common})
    draws = draws_for(tasks)
    na, nb, pa, pb = [], [], [], []
    for t, cs in tasks.items():
        arr = np.asarray([(a[c], b[c]) for c in cs])
        na.append(arr[draws[t], 0].mean(axis=1))
        nb.append(arr[draws[t], 1].mean(axis=1))
        pa.append(arr[:, 0].mean())
        pb.append(arr[:, 1].mean())
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = np.mean(na, axis=0) / np.mean(nb, axis=0)
    return dict(num=rnd(np.mean(pa)), den=rnd(np.mean(pb)), ratio=rnd(np.mean(pa) / np.mean(pb)), ci95=rnd(pct(rb)),
                clusters=len(common))


# ============================================================================ fixed m, Q19
def fixed_m_curves(tab, model):
    out = {}
    for setname, kinds in SETS.items():
        for sel in SELECTORS:
            for rem in REMAINDERS:
                for met in METRICS:
                    key = f"{sel}.{rem}.{met}"
                    for m in FIXED_M:
                        pts = {}
                        for N in N_GRID:
                            st = level_stat(tab.value_at_m(model, kinds, N, key, m))
                            if st:
                                st["dense"] = m >= N
                                pts[str(N)] = st
                        if pts:
                            out[f"{setname}|{key}|m{m}"] = pts
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in METRICS:
                for rk, suf in (("all_rows", ""), ("question_rows", "_q")):
                    key = f"{sel}.{rem}.{met}{suf}"
                    for m in FIXED_M:
                        st = level_stat(tab.value_at_m(model, ("question",), Q_N, key, m))
                        if st:
                            out[f"question_block_{rk}|{sel}.{rem}.{met}|m{m}"] = {str(Q_N): st}
    return out


def q19(tab, model):
    q = {}
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in METRICS:
                key = f"{sel}.{rem}.{met}"
                f16 = tab.value_at_m(model, ("filler",), 16320, key, 1024)
                f4 = tab.value_at_m(model, ("filler",), 4096, key, 1024)
                a16 = tab.value_at_m(model, ("filler", "lb"), 16320, key, 1024)
                a4 = tab.value_at_m(model, ("filler", "lb"), 4096, key, 1024)
                qq = tab.value_at_m(model, ("question",), Q_N, key + "_q", 1024)
                qa = tab.value_at_m(model, ("question",), Q_N, key, 1024)
                q[f"synthetic|{key}|m1024|16320/4096"] = ratio_boot(f16, f4)
                q[f"all|{key}|m1024|16320/4096"] = ratio_boot(a16, a4)
                q[f"question_rows16352/filler16320|{key}|m1024"] = ratio_boot(qq, f16)
                q[f"question_rows16352/filler4096|{key}|m1024"] = ratio_boot(qq, f4)
                q[f"question_block_allrows16352/filler16320|{key}|m1024"] = ratio_boot(qa, f16)
    return q


# ============================================================================ question rows + e2e target
def load_e2e(model):
    import fd_anchor_pertask as P
    U = P.load_units(os.path.join(REPO, "results", "e2e_r2", RUNS[model]), arms=[ARM4, ARM1], keep_layers=True)
    heads = [0, HQ[model] // 2]
    out = {}
    for arm in (ARM4, ARM1):
        d = U[arm]
        out[arm] = dict(
            all200_rel_q=float(np.mean([u["rel_q"] for u in d.values()])),
            matched={f"{t}:{s}": d[f"{t}_{s}"]["rel_report"][:, heads] for t in SYNTH for s in range(8)},
            sha={f"{t}:{s}": d[f"{t}_{s}"]["input_sha256"] for t in SYNTH for s in range(8)},
            n_units=len(d),
            all200_heads_0_half=float(np.mean([np.mean(u["rel_report"][:, heads]) for u in d.values()])),
            synth24_all_heads=float(np.mean([d[f"{t}_{s}"]["rel_q"] for t in SYNTH for s in range(8)])))
    return out


def capture_sha(model):
    import torch
    out = {}
    for t in SYNTH:
        for s in range(8):
            obj = torch.load(os.path.join(REPO, "data", "captures", model, f"{t}_{s}.L0.pt"), map_location="cpu",
                             weights_only=False)
            out[f"{t}:{s}"] = obj["input_sha256"]
    return out


def te_dict(vals):
    """{cluster: value or array} -> task-equal mean (clusters equal within task)."""
    tasks = defaultdict(list)
    for c in sorted(vals, key=ckey):
        tasks[c.split(":")[0]].append(np.asarray(vals[c], dtype=float))
    return np.mean([np.mean(v, axis=0) for _, v in sorted(tasks.items())], axis=0)


def paired_m_boot(ms, cvm, targ_c, reps=REPS):
    """m at which the task-equal curve reaches the task-equal target, with joint cluster resampling."""
    tasks = task_split(cvm)
    draws = draws_for(tasks)
    CB = np.mean([np.stack([cvm[c] for c in cs])[draws[t]].mean(axis=1) for t, cs in tasks.items()], axis=0)
    TB = np.mean([np.asarray([targ_c[c] for c in cs])[draws[t]].mean(axis=1) for t, cs in tasks.items()], axis=0)
    return m_eps_batch(ms, CB, TB)


def question_analysis(tab, model, e2e, cap_sha):
    qw = tab.windows[(model, "question", Q_N)]
    ms = m_grid(Q_N)
    i4 = ms.index(frac_m(Q_N, 1 / 4))
    clusters = sorted({w["cluster"] for w in qw}, key=ckey)
    layers = sorted({w["layer"] for w in qw})
    res = dict(m_grid=ms, N=Q_N, m_N4=frac_m(Q_N, 1 / 4), clusters=len(clusters), layers=len(layers),
               windows=len(qw), n_qrows={t: sorted({w["scalars"]["n_qrows"] for w in qw if w["task"] == t}) for t in SYNTH})
    mism = [c for c in clusters if e2e[ARM4]["sha"][c] != cap_sha[c] or e2e[ARM1]["sha"][c] != cap_sha[c]]
    res["input_sha256_match"] = dict(checked=len(clusters), mismatches=mism)
    # (a) operator-level curves on the question rows
    curves = {}
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in ("rel_q", "l2v_q", "rel", "l2v"):
                key = f"{sel}.{rem}.{met}"
                cv = tab.clusters(model, ("question",), Q_N, key)
                curves[key] = dict(mean=rnd(te_dict(cv)),
                                   ci95=[rnd(cluster_bootstrap({c: v[g] for c, v in cv.items()})["ci95"]) for g in range(len(ms))],
                                   per_task={t: rnd(np.mean([v for c, v in cv.items() if c.startswith(t + ":")], axis=0))
                                             for t in SYNTH if any(c.startswith(t + ":") for c in cv)})
    res["a_curves"] = curves
    res["a_at_N4"] = {k: dict(mean=v["mean"][i4], ci95=v["ci95"][i4]) for k, v in curves.items()}
    # (b) matched e2e target
    b = {}
    for arm in (ARM4, ARM1):
        mt = e2e[arm]["matched"]
        st = cluster_bootstrap({c: float(np.mean(v)) for c, v in mt.items()})
        b[arm] = dict(matched_mean=rnd(st["estimate"]), matched_ci95=rnd(st["ci95"]), clusters=st["clusters"],
                      per_layer=rnd(te_dict({c: v.mean(axis=1) for c, v in mt.items()})),
                      all200_rel_q=rnd(e2e[arm]["all200_rel_q"]),
                      matched_minus_all200=rnd(st["estimate"] - e2e[arm]["all200_rel_q"]),
                      all200_heads_0_half=rnd(e2e[arm]["all200_heads_0_half"]),
                      synth24_all_heads_input_mean=rnd(e2e[arm]["synth24_all_heads"]))
    res["b_e2e_target"] = b
    # per (cluster, layer) operator values on the question rows
    def op_cl(sel, gi):
        per = defaultdict(lambda: defaultdict(list))
        for w in qw:
            per[w["cluster"]][w["layer"]].append(w["E"][f"{sel}.zero.rel_q"][gi])
        return {c: np.array([np.mean(d[l]) for l in layers]) for c, d in per.items()}

    # (c) calibration ratios op(N/4) / e2e, per layer and overall
    c_out = {}
    for sel, arm in (("max4", ARM4), ("first", ARM1)):
        opcv = op_cl(sel, i4)
        opl = te_dict(opcv)
        e2l = np.asarray(b[arm]["per_layer"], dtype=float)[layers]
        ratio = opl / e2l
        rb = ratio_boot({c: float(np.mean(v)) for c, v in opcv.items()},
                        {c: float(np.mean(v)) for c, v in e2e[arm]["matched"].items()})
        c_out[f"{sel}_vs_{arm}"] = dict(
            op_per_layer=rnd(opl), e2e_per_layer=rnd(e2l), ratio_per_layer=rnd(ratio),
            ratio_median=rnd(np.median(ratio)), ratio_iqr=rnd([np.percentile(ratio, 25), np.percentile(ratio, 75)]),
            ratio_min=rnd(ratio.min()), ratio_max=rnd(ratio.max()), layers_ratio_lt_0_7=int((ratio < 0.7).sum()),
            op_mean=rb["num"], e2e_mean=rb["den"], ratio_of_means=rb["ratio"], ratio_of_means_ci95=rb["ci95"])
    res["c_calibration"] = c_out
    # (d) m needed to reach the @a4 matched target (overall and per layer)
    target = b[ARM4]["matched_mean"]
    targ_c = {c: float(np.mean(v)) for c, v in e2e[ARM4]["matched"].items()}
    per_layer_target = np.asarray(b[ARM4]["per_layer"], dtype=float)[layers]
    d_out = dict(target=target, target_source=f"{ARM4} matched (24 synthetic sequences, heads 0 and Hq/2)")
    for sel in SELECTORS:
        cvm = tab.clusters(model, ("question",), Q_N, f"{sel}.zero.rel_q")
        m, f = m_eps_one(ms, te_dict(cvm), target)
        mb, fb = paired_m_boot(ms, cvm, targ_c)
        per = defaultdict(lambda: defaultdict(list))
        for w in qw:
            per[w["cluster"]][w["layer"]].append(w["E"][f"{sel}.zero.rel_q"])
        lay = te_dict({c: np.stack([np.mean(dd[l], axis=0) for l in layers]) for c, dd in per.items()})   # [layers, G]
        plm, plf = m_eps_batch(ms, lay, per_layer_target)
        d_out[sel] = dict(m=rnd(m), flag=f, m_over_N=rnd(m / Q_N) if math.isfinite(m) else None, ci95=rnd(pct(mb)),
                          boot_right_censored_share=rnd(float((fb == 2).mean())),
                          boot_left_censored_share=rnd(float((fb == 1).mean())),
                          reaches_within_N4=bool((f == "ok" and m <= frac_m(Q_N, 1 / 4)) or f == "left"),
                          per_layer_m_median=rnd(np.median(plm)), per_layer_right_censored=int((plf == 2).sum()),
                          per_layer_left_censored=int((plf == 1).sum()), n_layers=len(layers))
    res["d_m_to_target"] = d_out
    # Z: filler window N = 16320, m = N/128, synthetic set
    z = {}
    for sel in ("first", "max4"):
        for met in METRICS:
            st = level_stat(tab.value_at_m(model, ("filler",), 16320, f"{sel}.zero.{met}", frac_m(16320, 1 / 128)))
            st["m"] = frac_m(16320, 1 / 128)
            z[f"{sel}.zero.{met}"] = st
    res["Z_filler_16320_N128"] = z
    return res


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=os.path.join(REPO, "results", "round1", "S27", "sweep"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S27"))
    ap.add_argument("--skip-per-window", action="store_true", help="do not rewrite per_window.jsonl / rank_mass_grid.npz")
    ap.add_argument("--no-capture-sha", action="store_true", help="skip reading captures for the input_sha256 check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load_sweep(args.sweep)
    if not args.skip_per_window:
        write_per_window(rows, args.out)
    tab = Table(rows)
    agg = dict(prereg="results/round1/S27/prereg.json", windows={}, scaling={}, per_unit={}, fixed_m={}, q19={},
               question={}, notes=[
                   "m_eps: first grid point with aggregated error <= eps, log-log interpolation with the previous point; "
                   "left = already below eps at the smallest grid budget (value = that budget, an upper bound); right = not "
                   "reached by the largest grid budget (< N)",
                   "alpha: OLS slope of log m_eps on log N over uncensored N (>= 3); CI = percentile over bootstrap "
                   "replicates in which alpha is estimable (cluster resampling within task, 2000, seed 202609102)",
                   "set 'all' has LongBench windows only where N <= N_item - 64, so its task mix changes with N "
                   "(5 tasks at small N, 3 synthetic tasks at N = 16320); 'synthetic' is balanced",
                   "e2e rel_report: bf16-delivered gated output vs bf16 SDPA on the layer's own (upstream-perturbed) "
                   "inputs; operator level: float64 dense reference on the exact-model captures"])
    for model in ("llama", "qwen"):
        cnt = defaultdict(int)
        for w in rows:
            if w["model"] == model:
                cnt[f"{w['kind']}:{w['N']}"] += 1
        agg["windows"][model] = dict(sorted(cnt.items()))
    curves_out = {}
    for model in ("llama", "qwen"):
        for setname, kinds in SETS.items():
            for sel in SELECTORS:
                for rem in REMAINDERS:
                    for met in METRICS:
                        key = f"{sel}.{rem}.{met}"
                        if not any(tab.clusters(model, kinds, N, key) for N in N_GRID):
                            continue
                        for eps in EPS[met]:
                            r, curves = scaling_fit(tab, model, kinds, key, eps)
                            agg["scaling"][f"{model}|{setname}|{key}|eps{eps:g}"] = r
                        curves_out[f"{model}|{setname}|{key}"] = {str(N): rnd(c) for N, c in curves.items()}
                        if setname == "all":
                            for eps in EPS[met]:
                                agg["per_unit"][f"{model}|all|{key}|eps{eps:g}"] = per_unit_slopes(tab, model, kinds, key, eps)
        agg["fixed_m"][model] = fixed_m_curves(tab, model)
        agg["q19"][model] = q19(tab, model)
        if tab.windows.get((model, "question", Q_N)):
            e2e = load_e2e(model)
            cap = e2e[ARM4]["sha"] if args.no_capture_sha else capture_sha(model)
            agg["question"][model] = question_analysis(tab, model, e2e, cap)
    dec = {}
    for model in ("llama", "qwen"):
        for sel in SELECTORS:
            for met in METRICS:
                k = f"{sel}.zero.{met}|eps{EPS_PRIMARY[met]:g}"
                r = agg["scaling"].get(f"{model}|all|{k}")
                if r is None:
                    continue
                rs = agg["scaling"].get(f"{model}|synthetic|{k}", {})
                dec[f"{model}|{sel}|{met}"] = dict(alpha=r["alpha"], ci95=r["alpha_ci95"], category=r["category"],
                                                   flags=r["flag"], synthetic_alpha=rs.get("alpha"),
                                                   synthetic_ci95=rs.get("alpha_ci95"),
                                                   synthetic_category=rs.get("category"),
                                                   per_unit_median=agg["per_unit"].get(f"{model}|all|{k}", {}).get("median"),
                                                   per_unit_median_ci95=agg["per_unit"].get(f"{model}|all|{k}", {}).get("median_ci95"))
    agg["decision_primary"] = dec
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(args.out, "curves.json"), "w") as fh:
        json.dump(curves_out, fh, indent=0)
        fh.write("\n")
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
