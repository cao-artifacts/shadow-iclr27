"""Shared statistics of the Experiment-1 aggregation (rebuttal all-head study).

Pair level (S36 prereg 'aggregation', code/round1/S36/s36_aggregate.Grid): window value -> mean within cluster
(task:item) -> clusters equal within task -> tasks equal.  Pair predictors: median over the pair's windows (S36
`ess_test_p50`).  Bootstrap: clusters resampled within task (tasks sorted, clusters sorted, numpy default_rng(SEED),
one integers() draw per task = b4_aggregate.cluster_bootstrap order, 2000 resamples); one resample is applied to every
pair at once; under a resample the pair medians are taken over the windows of the drawn clusters (with repeats).
"""
from __future__ import annotations

import json
import math

import numpy as np

SEED, REPS = 202609102, 2000
THR_A = 0.003
CLOSE = 0.75
ESS_BINS = (1, 2, 4, 8, 16, 32, np.inf)
KEYS = {"full": "local.r8.exactexp", "restr": "local.r8.exactexp.restricted_f128", "glob": "global.r8.exactexp",
        "p2f32": "local.r8.p2", "r0": "anchor_only.r0", "gate": "gate.anchor_mass.f0.015625.anchor_only",
        "gdrop": "gate.anchor_mass.f0.015625.drop", "own": "gate.query_own_topk.f0.015625.drop",
        "p2": "t6a.p2", "diag": "t6a.diag", "g128_zero": "t6a.gate128_zero", "g128_p2": "t6a.gate128_p2",
        "g128_ee": "t6a.gate128_exactexp", "g128_proj": "t6a.gate128_p2_projexact"}
PRED = {"ess": "pred.ess", "mass128": "pred.mass128", "sink4": "pred.sink4"}
PRED_FROM_SCALARS = {"pred.ess": "ess", "pred.mass128": "f0.007812.mass", "pred.sink4": "sink.wa"}
CAP = "t6b.f0.007812.r8.cap"


def r(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def q5(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    a = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
    return dict(n=int(v.size), p10=r(a[0]), p25=r(a[1]), p50=r(a[2]), p75=r(a[3]), p90=r(a[4]), min=r(v.min()),
                max=r(v.max()), mean=r(v.mean()))


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return None if x.size == 0 else [r(np.quantile(x, 0.025)), r(np.quantile(x, 0.975))]


def read_jsonl(paths):
    out = []
    for p in paths:
        with open(p) as fh:
            out.extend(json.loads(line) for line in fh if line.strip())
    return out


def value(row, key):
    """err_mean key, then scalars, then pred (archived S36 rows have no pred dict: map to their scalars)."""
    if key in row.get("err_mean", {}):
        return row["err_mean"][key]
    if key in row.get("scalars", {}):
        return row["scalars"][key]
    if "pred" in row and key in row["pred"]:
        return row["pred"][key]
    if key in PRED_FROM_SCALARS:
        return row["scalars"][PRED_FROM_SCALARS[key]]
    return np.nan


class Grid:
    """Window values as arrays [pair, cluster, window] (pairs = (layer, head))."""

    def __init__(self, rows):
        self.pairs = sorted({(x["layer"], x["head"]) for x in rows})
        self.clusters = sorted({x["cluster"] for x in rows})
        self.windows = sorted({x["window"] for x in rows})
        self.pi = {p: i for i, p in enumerate(self.pairs)}
        self.ci = {c: i for i, c in enumerate(self.clusters)}
        self.wi = {w: i for i, w in enumerate(self.windows)}
        self.rows = rows
        self.shape = (len(self.pairs), len(self.clusters), len(self.windows))
        self.count = np.zeros(self.shape, int)
        self._idx = []
        for x in rows:
            t = (self.pi[(x["layer"], x["head"])], self.ci[x["cluster"]], self.wi[x["window"]])
            self.count[t] += 1
            self._idx.append(t)
        if self.count.max() > 1:
            raise ValueError("duplicate (pair, cluster, window) rows")
        self.tasks = sorted({c.split(":")[0] for c in self.clusters})
        self.task_clusters = {t: [self.ci[c] for c in self.clusters if c.split(":")[0] == t] for t in self.tasks}
        self._cache = {}

    def arr(self, key):
        if key not in self._cache:
            a = np.full(self.shape, np.nan)
            for t, x in zip(self._idx, self.rows):
                a[t] = value(x, key)
            self._cache[key] = a
        return self._cache[key]

    def pair_value(self, a):
        cm = np.nanmean(a, axis=2)
        return np.mean([cm[:, self.task_clusters[t]].mean(axis=1) for t in self.tasks], axis=0)

    def pair_median(self, a):
        return np.nanmedian(a.reshape(a.shape[0], -1), axis=1)

    def draws(self, reps=REPS, seed=SEED):
        rng = np.random.default_rng(seed)
        return {t: rng.integers(0, len(self.task_clusters[t]), size=(reps, len(self.task_clusters[t]))) for t in self.tasks}

    def boot_pair_values(self, a, draws):
        cm = np.nanmean(a, axis=2)
        out = 0.0
        for t in self.tasks:
            ct = cm[:, self.task_clusters[t]]
            out = out + ct[:, draws[t]].mean(axis=2)
        return out / len(self.tasks)                     # [P, reps]

    def boot_pair_median(self, a, draws, rep):
        sel = np.concatenate([np.asarray(self.task_clusters[t])[draws[t][rep]] for t in self.tasks])
        return np.nanmedian(a[:, sel].reshape(a.shape[0], -1), axis=1)

    def cluster_means_over_pairs(self, a, mask=None):
        """{cluster: mean over the windows of all (selected) pairs} (T6-style model-level cluster value)."""
        sub = a if mask is None else a[mask]
        return {c: float(np.nanmean(sub[:, self.ci[c]])) for c in self.clusters}


def multi_cluster_boot(per_cluster, fn, reps=REPS, seed=SEED):
    """code/round2/T6/aggregate.multi_cluster_boot (verbatim logic): per_cluster {cluster: (K,)}, ratio/paired stats."""
    from collections import defaultdict
    tasks = defaultdict(list)
    for c, v in sorted(per_cluster.items()):
        tasks[c.split(":")[0]].append(np.asarray(v, float))
    rng = np.random.default_rng(seed)
    samples, means = [], []
    for task, data in sorted(tasks.items()):
        data = np.asarray(data)
        idx = rng.integers(0, len(data), size=(reps, len(data)))
        samples.append(data[idx].mean(axis=1))
        means.append(data.mean(axis=0))
    s = np.mean(samples, axis=0)
    est = fn(np.mean(means, axis=0))
    boot = fn(s)
    degenerate = any(len(d) < 2 for d in tasks.values())
    return dict(estimate=float(est), ci95=None if degenerate else [float(x) for x in np.nanquantile(boot, [.025, .975])],
                clusters=len(per_cluster))


# ------------------------------------------------------------------------------------- pair-level quantities
def pair_table(g):
    """Every per-pair value the aggregation uses (point estimates)."""
    pv = {k: g.pair_value(g.arr(v)) for k, v in KEYS.items()}
    out = dict(pv)
    out["d_rf"], out["d_rg"], out["d_fg"] = pv["restr"] - pv["full"], pv["restr"] - pv["glob"], pv["full"] - pv["glob"]
    out["ok_A"], out["ok_B"] = out["d_rf"] <= THR_A, out["d_rg"] < 0
    out["ok_X"] = out["ok_A"] & out["ok_B"]
    gap = pv["p2"] - pv["diag"]
    out["gap"] = gap
    with np.errstate(divide="ignore", invalid="ignore"):
        out["closure"] = np.where(gap > 0, (pv["p2"] - pv["g128_p2"]) / gap, np.nan)
        out["closure_proj"] = np.where(gap > 0, (pv["p2"] - pv["g128_proj"]) / gap, np.nan)
        out["closure_zero"] = np.where(gap > 0, (pv["p2"] - pv["g128_zero"]) / gap, np.nan)
    out["ok_close"] = np.where(gap > 0, out["closure"] >= CLOSE, False)
    out["closure_defined"] = gap > 0
    capa = g.arr(CAP)
    out["cap_med"] = g.pair_median(capa)
    out["cap_mean"] = g.pair_value(capa)
    for name, key in PRED.items():
        out[f"pred_{name}"] = g.pair_median(g.arr(key))
    for lab, t in (("E128", "f0.007812.energy"), ("M128", "f0.007812.mass")):
        out[lab] = g.pair_median(g.arr(t))
    return out


def boot_pair_tables(g, draws, need_closure=True):
    """Bootstrap replicates of the labels (cluster means) for every pair: dict of [P, reps] arrays."""
    b = {k: g.boot_pair_values(g.arr(KEYS[k]), draws) for k in ("full", "restr", "glob")}
    out = dict(d_rf=b["restr"] - b["full"], d_rg=b["restr"] - b["glob"])
    out["ok_A"], out["ok_B"] = out["d_rf"] <= THR_A, out["d_rg"] < 0
    out["ok_X"] = out["ok_A"] & out["ok_B"]
    if need_closure:
        p2, dg, gp = (g.boot_pair_values(g.arr(KEYS[k]), draws) for k in ("p2", "diag", "g128_p2"))
        gap = p2 - dg
        with np.errstate(divide="ignore", invalid="ignore"):
            cl = np.where(gap > 0, (p2 - gp) / gap, np.nan)
        out["closure"], out["closure_defined"] = cl, gap > 0
        out["ok_close"] = np.where(gap > 0, cl >= CLOSE, False)
    return out


# ------------------------------------------------------------------------------------- classification metrics
def auroc(score, label):
    """Mann-Whitney AUROC of score for label (True = positive), average ranks for ties; NaN if one class is empty."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    from scipy.stats import rankdata
    rk = rankdata(score)
    return float((rk[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def confusion(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    tp, fp = int((pred & label).sum()), int((pred & ~label).sum())
    fn, tn = int((~pred & label).sum()), int((~pred & ~label).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ba = 0.5 * (rec + spec) if math.isfinite(rec) and math.isfinite(spec) else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, specificity=spec, balanced_accuracy=ba,
                prevalence=(tp + fn) / max(1, tp + fp + fn + tn), predicted_positive=(tp + fp) / max(1, tp + fp + fn + tn))


def oriented(x, direction):
    """Score whose larger values predict the positive class: 'low' -> -x, 'high' -> x."""
    x = np.asarray(x, float)
    return -x if direction == "low" else x


def apply_rule(x, rule):
    x = np.asarray(x, float)
    return x <= rule["threshold"] if rule["direction"] == "low" else x >= rule["threshold"]


def fit_threshold(x, label, direction):
    """Threshold maximising balanced accuracy of 'x <= t' (direction low) or 'x >= t' (high); candidates = midpoints
    between consecutive distinct values (plus the two outer edges); ties -> the middle candidate of the optimal set."""
    x, label = np.asarray(x, float), np.asarray(label, bool)
    ok = np.isfinite(x)
    x, label = x[ok], label[ok]
    u = np.unique(x)
    cand = np.concatenate([[u[0] - 1e-12], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-12]])
    best, ts = -1.0, []
    for t in cand:
        pred = x <= t if direction == "low" else x >= t
        ba = confusion(pred, label)["balanced_accuracy"]
        if not math.isfinite(ba):
            continue
        if ba > best + 1e-12:
            best, ts = ba, [t]
        elif abs(ba - best) <= 1e-12:
            ts.append(t)
    t = float(ts[len(ts) // 2])
    return dict(direction=direction, threshold=t, fit_balanced_accuracy=float(best), n_optimal_candidates=len(ts))


def fit_conjunction(x1, x2, label, d1="low", d2="high", grid=99):
    """Secondary rule 'x1 <= t1 (d1 low) AND x2 >= t2 (d2 high)': thresholds on the 1..grid % quantile grid of each
    predictor, maximising balanced accuracy (ties -> first in (t1, t2) grid order)."""
    x1, x2, label = np.asarray(x1, float), np.asarray(x2, float), np.asarray(label, bool)
    ok = np.isfinite(x1) & np.isfinite(x2)
    x1, x2, label = x1[ok], x2[ok], label[ok]
    qs = np.linspace(0.01, 0.99, grid)
    c1, c2 = np.quantile(x1, qs), np.quantile(x2, qs)
    best = (-1.0, None, None)
    for t1 in c1:
        p1 = x1 <= t1 if d1 == "low" else x1 >= t1
        for t2 in c2:
            p2 = x2 <= t2 if d2 == "low" else x2 >= t2
            ba = confusion(p1 & p2, label)["balanced_accuracy"]
            if math.isfinite(ba) and ba > best[0] + 1e-12:
                best = (ba, float(t1), float(t2))
    return dict(rule="conjunction", parts=[dict(direction=d1, threshold=best[1]), dict(direction=d2, threshold=best[2])],
                fit_balanced_accuracy=float(best[0]))


def apply_conjunction(x1, x2, rule):
    return apply_rule(x1, rule["parts"][0]) & apply_rule(x2, rule["parts"][1])


def evaluate_rule(x, label, rule):
    m = confusion(apply_rule(x, rule), label)
    m["auroc"] = auroc(oriented(x, rule["direction"]), label)
    return {k: (r(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
