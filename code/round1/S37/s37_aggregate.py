#!/usr/bin/env python3
"""S37 aggregation: m_eps(N) for N = 4K-128K (Llama) / 32K (Qwen), alpha with cluster CI, fixed-m curves,
question-row scaling, and the measured column of Table 8 (tab:app_cost).

Reads the pod rows (results/round1/S37/pod_out/<run>/rows/<seq>.jsonl, written by s37_pod_run.py) and
writes into --out:
  per_window.jsonl.gz  one row per window (identity, kind, N, m grid, window-mean errors for every
                       selector x remainder x metric, question-row errors, T(m), outside shares, Vmax, ||o||)
  rank_mass_grid.npz   64-point log-rank grid per window (r, T_first, T_max4, p_first, share_first), same order
  aggregate.json       all statistics; curves.json the aggregated error curves e_N(m)
Definitions: results/round1/S37/prereg.json (written before any output).  Aggregation as S27 / b4_aggregate:
window values averaged within a cluster (task:item), clusters equal within a task, tasks equal; cluster
bootstrap within task, 2000 replicates, seed 202609102.  Deterministic (a rerun is byte-identical).
Usage: python3 code/round1/S37/s37_aggregate.py [--pod-out DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import math
import os
import sys
import warnings
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S27"))

from b4_aggregate import cluster_bootstrap  # noqa: E402
import b6_aggregate as A27  # noqa: E402

SELECTORS = ("first", "max4", "own")
REMAINDERS = ("zero", "drop")
METRICS = ("l2v", "rel")
EPS = {"l2v": (0.01, 0.02, 0.03), "rel": (0.02, 0.05, 0.10)}
HEADLINE = ("rel", 0.05)
FIXED_M = (64, 128, 256, 512, 1024, 4096, 16384)
REPS, SEED = 2000, 202609102
MAIN = {"llama": "llama_128k", "qwen": "qwen_32k"}
PRIMARY_N = {"llama": (4096, 8192, 16384, 32768, 65536, 130944), "qwen": (4096, 8192, 16384, 32640)}
SECONDARY_N = {"llama": (1024, 2048), "qwen": (1024, 2048)}
SETS = {
    "llama": {"primary": PRIMARY_N["llama"], "all": (1024, 2048) + PRIMARY_N["llama"],
              "short_1K_16K": (1024, 2048, 4096, 8192, 16384), "long_16K_128K": (16384, 32768, 65536, 130944)},
    "qwen": {"primary": PRIMARY_N["qwen"], "all": (1024, 2048) + PRIMARY_N["qwen"],
             "short_1K_16K": (1024, 2048, 4096, 8192, 16384)},
}
QUESTION_RUNS = {
    "llama": {4064: ["llama_4k_late"], 8160: ["llama_8k_late"], 16352: ["llama_16k_late03", "llama_16k_late47"],
              32736: ["llama_32k_late"], 65504: ["llama_64k_late"], 130976: ["llama_128k"]},
    "qwen": {4064: ["qwen_4k_late"], 8160: ["qwen_8k_late"], 16352: ["qwen_16k_late03", "qwen_16k_late47"],
             32672: ["qwen_32k"]},
}
TOP_N = {"llama": 130944, "qwen": 32640}
MAC_D = 128
FLAG = {0: "ok", 1: "left", 2: "right", 3: "nan"}
rnd, pct = A27.rnd, A27.pct
ckey, task_split = A27.ckey, A27.task_split


def m_grid37(n):
    ms = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384} | {A27.frac_m(n, f) for f in A27.FRACS}
    return sorted(m for m in ms if m < n)


# ============================================================================ m_eps rules
def m_eps_linear(ms, E, eps):
    """Spec rule: e linear in log m between the first grid point with e <= eps and the previous one.
    E [R, G], eps scalar or [R] -> (m [R], flag [R] 0 ok / 1 left / 2 right / 3 nan)."""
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
            t = (e0 - ee) / (e0 - e1)
        t = np.clip(np.where(np.isfinite(t), t, 1.0), 0.0, 1.0)
        out[mid] = np.exp(lm[kk - 1] + t * (lm[kk] - lm[kk - 1]))
        flag[mid] = 0
    nan = np.isnan(E).any(axis=1) | np.isnan(eps)
    out[nan] = np.nan
    flag[nan] = 3
    return out, flag


RULES = {"spec": m_eps_linear, "s27": A27.m_eps_batch}


def cat37(ci):
    """Spec (3): linear if the CI contains 1 or its lower bound >= 0.9; sublinear if the upper bound < 0.9."""
    if ci is None:
        return "not_estimable"
    lo, hi = ci
    if lo <= 1.0 <= hi or lo >= 0.9:
        return "linear"
    if hi < 0.9:
        return "sublinear"
    return "between"


# ============================================================================ loading
def load_rows(pod_out):
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(pod_out, "*"))):
        run = os.path.basename(run_dir)
        if run.endswith("_ctrl"):
            continue          # the control (S27 grid) is used only by s37_consistency.py
        for p in sorted(glob.glob(os.path.join(run_dir, "rows", "*.jsonl"))):
            if p.endswith(".fingerprint.jsonl"):
                continue
            sid = os.path.basename(p)[: -len(".jsonl")]
            if not os.path.exists(os.path.join(run_dir, "rows", f"{sid}.done.json")):
                continue
            with open(p) as fh:
                for line in fh:
                    r = json.loads(line)
                    s = r["scalars"]
                    w = dict(run=r["run"], model=r["model"], task=r["task"], seq=int(r["seq"]), cluster=r["cluster"],
                             layer=int(r["layer"]), head=int(r["head"]), head_index=int(r["head_index"]),
                             unit=r["unit"], window=r["window"], kind=s["kind"], N=int(s["N"]), n_seq=int(s["n_seq"]),
                             m=[int(x) for x in s["m"]], primary=bool(s["primary"]),
                             verify_rel_err=float(r["verify_rel_err"]), scalars=s)
                    if w["m"] != m_grid37(w["N"]):
                        raise AssertionError(f"m grid mismatch {w['run']} {w['unit']} {w['window']}")
                    w["E"] = {k[4:]: np.asarray(v, dtype=float) for k, v in s.items() if k.startswith("err.")}
                    rows.append(w)
    rows.sort(key=lambda w: (w["model"], w["run"], w["task"], w["seq"], w["layer"], w["head"], w["N"]))
    if len({(w["run"], w["unit"], w["window"]) for w in rows}) != len(rows):
        raise AssertionError("duplicate windows")
    return rows


def write_per_window(rows, out):
    raw = open(os.path.join(out, "per_window.jsonl.gz"), "wb")
    gz = gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0)   # deterministic bytes
    with io.TextIOWrapper(gz, encoding="utf-8") as fh:
        for w in rows:
            s = w["scalars"]
            rec = {k: w[k] for k in ("run", "model", "task", "seq", "cluster", "layer", "head", "head_index", "unit",
                                     "window", "kind", "N", "n_seq", "m", "primary", "verify_rel_err")}
            rec.update({k: s[k] for k in sorted(s) if not k.startswith("lg.")
                        and k not in ("kind", "N", "n_seq", "m", "primary")})
            fh.write(json.dumps(rec) + "\n")
    raw.close()
    arrays = defaultdict(list)
    for w in rows:
        s = w["scalars"]
        for k in ("run", "model", "task", "unit", "kind", "window", "seq", "layer", "head", "N"):
            arrays[k].append(w[k])
        for k in ("r", "T_first", "T_max4", "p_first", "share_first"):
            arrays[k].append(s[f"lg.{k}"])
    npz = {k: np.asarray(v) for k, v in arrays.items()}
    npz["r"] = npz["r"].astype(np.int64)
    for k in ("T_first", "T_max4", "p_first", "share_first"):
        npz[k] = npz[k].astype(np.float64)
    npz["readme"] = np.asarray(
        "S37 rank-mass grid: one row per window of per_window.jsonl.gz (same order). r = 64 log-spaced ranks "
        "round(geomspace(1, N, 64)); T_first(r) = block-first anchor mass outside its top-r keys; T_max4(r) = "
        "block-first anchor mass outside the top-r keys of the 4-anchor union; p_first(r) = r-th largest block-first "
        "anchor weight; share_first(r) = mean over the 32 rows of the dense history-attention share outside the "
        "block-first top-r set. float64 on GPU from bf16 captures, N = history length.")
    with open(os.path.join(out, "rank_mass_grid.npz"), "wb") as fh:
        np.savez_compressed(fh, **npz)


class Table:
    """cm[(run, kind, N, key)] = {cluster: window-mean vector}; windows[(run, kind, N)] = [rows]."""

    def __init__(self, rows):
        acc = defaultdict(lambda: defaultdict(list))
        self.windows = defaultdict(list)
        for w in rows:
            self.windows[(w["run"], w["kind"], w["N"])].append(w)
            for k, v in w["E"].items():
                acc[(w["run"], w["kind"], w["N"], k)][w["cluster"]].append(v)
        self.cm = {key: {c: np.mean(v, axis=0) for c, v in sorted(d.items(), key=lambda kv: ckey(kv[0]))}
                   for key, d in acc.items()}

    def clusters(self, runs, kind, N, key):
        out = {}
        for run in ([runs] if isinstance(runs, str) else runs):
            for c, v in self.cm.get((run, kind, N, key), {}).items():
                if c in out:
                    raise AssertionError(f"cluster {c} twice at N={N}")
                out[c] = v
        return out

    def value_at_m(self, runs, kind, N, key, m):
        d = self.clusters(runs, kind, N, key)
        if m >= N:
            return {c: 0.0 for c in d}
        i = m_grid37(N).index(m)
        return {c: float(v[i]) for c, v in d.items()}


def draws_for(tasks, seed=SEED):
    rng = np.random.default_rng(seed)
    return {t: rng.integers(0, len(cs), size=(REPS, len(cs))) for t, cs in tasks.items()}


def te_point(mats):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([np.nanmean(a, axis=0) for a in mats.values()]), axis=0)


def te_boot(mats, draws):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([np.nanmean(a[draws[t]], axis=1) for t, a in mats.items()]), axis=0)


def mats_for(per_N_N, tasks, ms):
    mats = {}
    for t, cs in tasks.items():
        rows = [per_N_N.get(c) for c in cs]
        if all(r is None for r in rows):
            continue
        mats[t] = np.stack([r if r is not None else np.full(len(ms), np.nan) for r in rows])
    return mats


def window_censoring(tab, runs, kind, N, key, eps, rule):
    ws = [w for run in ([runs] if isinstance(runs, str) else runs) for w in tab.windows.get((run, kind, N), [])]
    if not ws:
        return None
    _, f = RULES[rule](m_grid37(N), np.stack([w["E"][key] for w in ws]), eps)
    return dict(windows=len(ws), left=float((f == 1).mean()), right=float((f == 2).mean()))


def fit_alpha(ns, point_m, point_f, boot_m, boot_f):
    unc = [N for N in ns if point_f[N] == 0]
    res = dict(uncensored_N=unc)
    if len(unc) >= 3:
        a, b = A27.ols_slope(np.log(unc), np.log([point_m[N] for N in unc]))
        res.update(alpha=rnd(a), intercept=rnd(b))
    else:
        res.update(alpha=None, intercept=None)
    M = np.stack([boot_m[N] for N in ns], axis=1)
    F = np.stack([boot_f[N] for N in ns], axis=1)
    mask = F == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        logM = np.log(np.where(mask, M, 1.0))
    alphas = A27.masked_slopes(np.log(np.asarray(ns, dtype=float)), logM, mask)
    unc_mask = np.array([N in unc for N in ns])
    est = float(np.isfinite(alphas).mean())
    ci = pct(alphas) if est >= 0.5 and res["alpha"] is not None else None
    res.update(alpha_ci95=rnd(ci), alpha_boot_estimable=rnd(est),
               alpha_boot_same_uncensored_set=rnd(float((mask == unc_mask[None, :]).all(axis=1).mean())),
               category=cat37(ci) if res["alpha"] is not None else "not_estimable",
               category_s27_rule=A27.category(ci) if res["alpha"] is not None else "not_estimable")
    res["m_eps_ci95"] = {str(N): rnd(pct(M[:, j])) for j, N in enumerate(ns)}
    res["boot_right_censored_share"] = {str(N): rnd(float((F[:, j] == 2).mean())) for j, N in enumerate(ns)}
    res["boot_left_censored_share"] = {str(N): rnd(float((F[:, j] == 1).mean())) for j, N in enumerate(ns)}
    return res


def scaling_fit(tab, run, ns, key, eps, rule="spec", task_only=None):
    """Paired design: the same clusters at every N (filler windows of one long input)."""
    per_N = {N: tab.clusters(run, "filler", N, key) for N in ns}
    ns = [N for N in ns if per_N[N]]
    allc = {c: None for N in ns for c in per_N[N] if task_only is None or c.startswith(task_only + ":")}
    tasks = task_split(allc)
    draws = draws_for(tasks)
    pm, pf, bm, bf, curves = {}, {}, {}, {}, {}
    for N in ns:
        ms = m_grid37(N)
        mats = mats_for(per_N[N], tasks, ms)
        curve = te_point(mats)
        curves[N] = curve
        m, f = RULES[rule](ms, curve[None, :], eps)
        pm[N], pf[N] = float(m[0]), int(f[0])
        bm[N], bf[N] = RULES[rule](ms, te_boot(mats, {t: draws[t] for t in mats}), eps)
    res = dict(eps=eps, rule=rule, N=ns, m_eps={str(N): rnd(pm[N]) for N in ns},
               m_over_N={str(N): rnd(pm[N] / N) if math.isfinite(pm[N]) else None for N in ns},
               flag={str(N): FLAG[pf[N]] for N in ns}, clusters=len(allc), tasks=sorted(tasks))
    res.update(fit_alpha(ns, pm, pf, bm, bf))
    return res, curves


def unpaired_fit(tab, run_map, key, eps, rule="spec", kind="question"):
    """Different sequences at each N: each N's clusters are resampled independently (seed SEED + index)."""
    ns = sorted(run_map)
    pm, pf, bm, bf, curves, ncl = {}, {}, {}, {}, {}, {}
    for i, N in enumerate(ns):
        cv = tab.clusters(run_map[N], kind, N, key)
        if not cv:
            continue
        ms = m_grid37(N)
        tasks = task_split(cv)
        draws = draws_for(tasks, SEED + i)
        mats = mats_for(cv, tasks, ms)
        curve = te_point(mats)
        curves[N] = curve
        m, f = RULES[rule](ms, curve[None, :], eps)
        pm[N], pf[N] = float(m[0]), int(f[0])
        bm[N], bf[N] = RULES[rule](ms, te_boot(mats, draws), eps)
        ncl[N] = len(cv)
    ns = [N for N in ns if N in pm]
    res = dict(eps=eps, rule=rule, N=ns, m_eps={str(N): rnd(pm[N]) for N in ns},
               m_over_N={str(N): rnd(pm[N] / N) if math.isfinite(pm[N]) else None for N in ns},
               flag={str(N): FLAG[pf[N]] for N in ns}, clusters={str(N): ncl[N] for N in ns})
    res.update(fit_alpha(ns, pm, pf, bm, bf))
    return res, curves


def level_stat(vals):
    if not vals:
        return None
    st = cluster_bootstrap(vals)
    return dict(mean=rnd(st["estimate"]), ci95=rnd(st["ci95"]), clusters=st["clusters"])


def ratio_boot(a, b):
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


# ============================================================================ sections
def scaling_section(tab, model):
    run = MAIN[model]
    out, curves_out, cens = {}, {}, {}
    for setname, ns in SETS[model].items():
        for sel in SELECTORS:
            for rem in REMAINDERS:
                for met in METRICS:
                    key = f"{sel}.{rem}.{met}"
                    for eps in EPS[met]:
                        for rule in (("spec", "s27") if setname == "primary" else ("spec",)):
                            r, curves = scaling_fit(tab, run, ns, key, eps, rule)
                            if setname == "primary" and rule == "spec":
                                cw = {str(N): window_censoring(tab, run, "filler", N, key, eps, rule) for N in ns}
                                r["window_censored_share"] = {n: rnd(v["left"] + v["right"]) for n, v in cw.items()}
                                flagged = [n for n in cw if (cw[n]["left"] + cw[n]["right"]) > 0.2
                                           or (r["boot_right_censored_share"][n] or 0) + (r["boot_left_censored_share"][n] or 0) > 0.2]
                                r["censoring_flag_N"] = flagged
                            out[f"{model}|{setname}|{key}|eps{eps:g}|{rule}"] = r
                    if setname == "all":
                        _, curves = scaling_fit(tab, run, ns, key, EPS[met][0])
                        curves_out[f"{model}|filler|{key}"] = {str(N): rnd(c) for N, c in curves.items()}
    # per-task alpha for the headline cells
    for sel in ("first", "max4"):
        for met, eps in (("rel", 0.05), ("rel", 0.10), ("l2v", 0.03)):
            for t in ("fwe", "niah", "vt"):
                r, _ = scaling_fit(tab, run, SETS[model]["primary"], f"{sel}.zero.{met}", eps, "spec", task_only=t)
                out[f"{model}|primary_task_{t}|{sel}.zero.{met}|eps{eps:g}|spec"] = r
    return out, curves_out


def fixed_m_section(tab, model):
    run = MAIN[model]
    ns = SETS[model]["all"]
    out, ratios = {}, {}
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in METRICS:
                key = f"{sel}.{rem}.{met}"
                for m in FIXED_M:
                    pts = {}
                    for N in ns:
                        st = level_stat(tab.value_at_m(run, "filler", N, key, m))
                        if st:
                            st["dense"] = m >= N
                            pts[str(N)] = st
                    out[f"filler|{key}|m{m}"] = pts
                    top = TOP_N[model]
                    if m < 16384:
                        ratios[f"{key}|m{m}|{top}/16384"] = ratio_boot(tab.value_at_m(run, "filler", top, key, m),
                                                                        tab.value_at_m(run, "filler", 16384, key, m))
                    ratios[f"{key}|m{m}|{top}/4096"] = (ratio_boot(tab.value_at_m(run, "filler", top, key, m),
                                                                   tab.value_at_m(run, "filler", 4096, key, m))
                                                        if m < 4096 else None)
    rule = {}
    if model == "llama":
        for sel in ("first", "max4"):
            r = ratios[f"{sel}.zero.rel|m1024|{TOP_N[model]}/16384"]
            rule[sel] = dict(ratio=r["ratio"], ci95=r["ci95"], exceeds_2=bool(r["ratio"] > 2))
        rule["triggered"] = any(v["exceeds_2"] for v in rule.values())
        rule["rule"] = "e(N=130944)/e(N=16384) at m = 1024, zero, rel, filler, same 24 sequences; > 2 for first or max4 -> limit every efficiency statement to <= 16K"
    return out, ratios, rule


def question_section(tab, model, targets):
    qr = QUESTION_RUNS[model]
    res = dict(N=sorted(qr), runs={str(N): v for N, v in qr.items()}, per_N={}, scaling={}, curves={})
    for N in sorted(qr):
        ws = [w for run in qr[N] for w in tab.windows.get((run, "question", N), [])]
        if not ws:
            continue
        ms = m_grid37(N)
        i4 = ms.index(A27.frac_m(N, 1 / 4))
        d = dict(windows=len(ws), clusters=len({w["cluster"] for w in ws}),
                 n_qrows=sorted({w["scalars"]["n_qrows"] for w in ws}), m_N4=ms[i4],
                 max_verify_rel_err=max(w["verify_rel_err"] for w in ws))
        for sel in SELECTORS:
            for rem in REMAINDERS:
                for met in ("rel_q", "l2v_q", "rel", "l2v"):
                    key = f"{sel}.{rem}.{met}"
                    cv = tab.clusters(qr[N], "question", N, key)
                    d[f"{key}|N/4"] = level_stat({c: float(v[i4]) for c, v in cv.items()})
                    if 1024 in ms:
                        d[f"{key}|m1024"] = level_stat({c: float(v[ms.index(1024)]) for c, v in cv.items()})
                    if 4096 in ms:
                        d[f"{key}|m4096"] = level_stat({c: float(v[ms.index(4096)]) for c, v in cv.items()})
        # m to reach the S27 matched e2e target on the question rows (zero-order)
        for sel in SELECTORS:
            cv = tab.clusters(qr[N], "question", N, f"{sel}.zero.rel_q")
            curve = A27.te_dict(cv)
            m, f = m_eps_linear(ms, curve[None, :], targets["@a4"])
            tasks = task_split(cv)
            mats = mats_for(cv, tasks, ms)
            bm, bf = m_eps_linear(ms, te_boot(mats, draws_for(tasks)), targets["@a4"])
            d[f"m_to_target_a4|{sel}"] = dict(target=targets["@a4"], m=rnd(float(m[0])), flag=FLAG[int(f[0])],
                                               m_over_N=rnd(float(m[0]) / N) if np.isfinite(m[0]) else None,
                                               ci95=rnd(pct(bm)), boot_right_censored_share=rnd(float((bf == 2).mean())))
        res["per_N"][str(N)] = d
    for sel in SELECTORS:
        for rem in REMAINDERS:
            for met in ("rel_q", "l2v_q"):
                key = f"{sel}.{rem}.{met}"
                base = met[:-2]
                for eps in EPS[base]:
                    r, curves = unpaired_fit(tab, qr, key, eps)
                    res["scaling"][f"{key}|eps{eps:g}|spec"] = r
                res["curves"][key] = {str(N): rnd(c) for N, c in curves.items()}
    return res


def table8(scal, model):
    """Measured column for tab:app_cost: MAC ratio of eq:app_cost_ours at the measured m_eps(N)."""
    d = dv = MAC_D
    out = {}
    for sel, na in (("first", 1), ("max4", 4)):
        for met, eps in (("rel", 0.05), ("rel", 0.10), ("l2v", 0.03)):
            r = scal[f"{model}|primary|{sel}.zero.{met}|eps{eps:g}|spec"]
            rows = {}
            for N in r["N"]:
                m = r["m_eps"][str(N)]
                flag = r["flag"][str(N)]
                dense = 64 * d * N + 1056 * d

                def ours(mm):
                    return ((na + 1) * d + dv + 1) * N + (64 * d - dv - 1) * mm + 1088 * d + 32 * (dv + 1)
                n4 = A27.frac_m(N, 1 / 4)
                row = dict(m_eps=m, flag=flag, m_over_N=r["m_over_N"][str(N)], m_eps_ci95=r["m_eps_ci95"][str(N)],
                           mac_ratio_at_N4=rnd(ours(n4) / dense, 4), dense_mmacs=rnd(dense / 1e6, 5))
                if flag == "ok" or flag == "left":
                    row["mac_ratio_at_m_eps"] = rnd(ours(float(m)) / dense, 4)
                    row["mmacs_at_m_eps"] = rnd(ours(float(m)) / 1e6, 5)
                else:
                    row["mac_ratio_at_m_eps"] = f"> {rnd(ours(m_grid37(N)[-1]) / dense, 4)} (m_eps > {m_grid37(N)[-1]})"
                rows[str(N)] = row
            out[f"{sel}(n_a={na})|{met}{eps:g}"] = rows
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-out", default=os.path.join(REPO, "results", "round1", "S37", "pod_out"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S37"))
    ap.add_argument("--skip-per-window", action="store_true")
    args = ap.parse_args()
    rows = load_rows(args.pod_out)
    if not args.skip_per_window:
        write_per_window(rows, args.out)
    tab = Table(rows)
    s27 = json.load(open(os.path.join(REPO, "results", "round1", "S27", "aggregate.json")))
    agg = dict(prereg="results/round1/S37/prereg.json", windows={}, scaling={}, fixed_m={}, fixed_m_ratios={},
               fixed_m_rule={}, question={}, table8={}, verify={}, notes=[
                   "m_eps (rule 'spec'): first grid point with aggregated error <= eps, error interpolated linearly in log m "
                   "with the previous point; rule 's27': log m linear in log e (S27). left = below eps at the smallest grid "
                   "budget (value = that budget, an upper bound); right = not reached by the largest grid budget (< N)",
                   "alpha: OLS slope of log m_eps on log N over uncensored N (>= 3); CI = percentile over bootstrap replicates "
                   "where alpha is estimable (cluster resampling within task, 2000, seed 202609102); filler sets are paired "
                   "(the same 24 sequences at every N); question-row sets are unpaired (different sequences per N)",
                   "category (spec 3): linear if the CI contains 1 or lower >= 0.9; sublinear if upper < 0.9; between otherwise",
                   "operator level: float64 dense reference on the exact-model bf16 captures (heads 0 and Hq/2, all layers)"])
    for model in ("llama", "qwen"):
        cnt = defaultdict(int)
        for w in rows:
            if w["model"] == model:
                cnt[f"{w['run']}|{w['kind']}:{w['N']}"] += 1
        agg["windows"][model] = dict(sorted(cnt.items()))
        agg["verify"][model] = dict(max_verify_rel_err=max(w["verify_rel_err"] for w in rows if w["model"] == model),
                                    sequences=len({(w["run"], w["cluster"]) for w in rows if w["model"] == model}))
    curves_out = {}
    for model in ("llama", "qwen"):
        if not tab.windows.get((MAIN[model], "filler", PRIMARY_N[model][0])):
            continue
        sc, cv = scaling_section(tab, model)
        agg["scaling"].update(sc)
        curves_out.update(cv)
        fm, ra, rule = fixed_m_section(tab, model)
        agg["fixed_m"][model], agg["fixed_m_ratios"][model], agg["fixed_m_rule"][model] = fm, ra, rule
        agg["table8"][model] = table8(agg["scaling"], model)
    for model in ("llama", "qwen"):
        tgt = s27["question"][model]["b_e2e_target"]["fixed_mean_1/4@a4"]["matched_mean"]
        agg["question"][model] = question_section(tab, model, {"@a4": tgt})
    # decision summary
    dec = {}
    for model in ("llama", "qwen"):
        for sel in ("first", "max4", "own"):
            for met in METRICS:
                for eps in EPS[met]:
                    r = agg["scaling"].get(f"{model}|primary|{sel}.zero.{met}|eps{eps:g}|spec")
                    if r is None:
                        continue
                    ra = agg["scaling"].get(f"{model}|all|{sel}.zero.{met}|eps{eps:g}|spec", {})
                    r27 = agg["scaling"].get(f"{model}|primary|{sel}.zero.{met}|eps{eps:g}|s27", {})
                    dec[f"{model}|{sel}|{met}{eps:g}"] = dict(
                        alpha=r["alpha"], ci95=r["alpha_ci95"], category=r["category"], flags=r["flag"],
                        m_eps=r["m_eps"], m_over_N=r["m_over_N"], censoring_flag_N=r["censoring_flag_N"],
                        alpha_all_N=ra.get("alpha"), ci95_all_N=ra.get("alpha_ci95"),
                        alpha_s27_rule=r27.get("alpha"), ci95_s27_rule=r27.get("alpha_ci95"))
    agg["decision"] = dec
    agg["headline"] = {k: v for k, v in dec.items() if k.endswith("|rel0.05") and ("|first|" in k or "|max4|" in k)}
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(args.out, "curves.json"), "w") as fh:
        json.dump(dict(filler=curves_out, question={m: agg["question"][m].pop("curves") for m in agg["question"]}),
                  fh, indent=0)
        fh.write("\n")
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
        fh.write("\n")
    print(json.dumps(agg["headline"], indent=1))
    print(json.dumps(agg["fixed_m_rule"], indent=1))


if __name__ == "__main__":
    main()
