"""Aggregate the S24 b6_center sweep (dev and test) into results/round1/S24/b6_center/aggregate.{json,md}.

Statistics follow capagg / b4_aggregate: window means are averaged within a cluster (task:seq), clusters weigh
equally within a task and tasks equally; 95% CIs are cluster bootstraps within task, 2000 resamples,
seed 202609102. Row-level quantiles (q50/q90/q99), the median of per-window maxima and the 1%-trimmed mean use the
same weights (each row weighs 1/(rows in its cluster x clusters in its task x tasks)) and the same cluster
bootstrap (clusters resampled within task, multiplicities carried as weights).

Sections of aggregate.json
  regression      acceptance (i): variants (2)/(1) against results/b4_test and results/b4_dev2 (per window, six
                  budgets), cluster means against the archived aggregates, dev pooled means against b0 gate_table
  levels          cluster mean [CI] and le3 of every variant, per split / model / selector / budget
  paired          paired cluster CIs: kbarO-kbar, (4)-(3), (5)-(3), (6)-(3), kbar-drop, and the 4-anchor versions
  acceptance_ii   the S43 / S34 trigger rules on the test split
  metrics         acceptance (v): four error measures for drop / kbar / kbarO (cluster means, paired CIs,
                  row quantiles, median window max, trimmed relative mean, question rows of the synthetic tasks)
  equal_cost      acceptance (vi): zero-order@m minus drop@m_kp and drop@m_mac, both selectors
  cost_states     acceptance (iv): states per block and MACs per block of each variant (arithmetic)
  diagnostics     mean omitted interaction xbar, Jensen gap rho, delta = rho + xbar; f64 spot checks
  eq_app_cost_ours  the version of eq:app_cost_ours used for m_mac
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))

import capagg  # noqa: E402

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
FRACS_A4 = (1 / 16, 1 / 4)
FNAME = {1 / 128: "1/128", 1 / 64: "1/64", 1 / 32: "1/32", 1 / 16: "1/16", 1 / 8: "1/8", 1 / 4: "1/4"}
A1_VARIANTS = ("drop", "kbar", "kbarO", "kbarO_m1", "kbarO_g2", "kbarO_m1_g2", "c8r_m1", "c8r_m1_g2", "c8g_m1",
               "c8g_m1_g2", "drop_kp", "drop_mac")
A4_VARIANTS = ("drop", "kbar", "kbarO", "kbarO_m1", "drop_kp", "drop_mac")
METRIC_VARIANTS = ("drop", "kbar", "kbarO")
METRICS = ("l2vmax", "rel", "vrms", "abs")
MODELS = ("llama", "qwen")
REPS, SEED = capagg.BOOTSTRAP_REPS, capagg.BOOTSTRAP_SEED
REF_ROOT = {"test": REPO / "results" / "b4_test", "dev": REPO / "results" / "b4_dev2"}
SYNTH = ("niah", "vt", "fwe")


def tag(sel, f):
    return f"{sel}.f{f:.6f}"


def r4(x):
    return None if x is None else float(f"{x:.6g}")


def lvl(rows, key, field="err_mean"):
    st = capagg.level_cluster_stat(rows, key, field)
    return dict(mean=st["estimate"], ci=st["ci95"], clusters=st["clusters"])


def paired(rows, a, b, field="err_mean", field_b=None):
    per = defaultdict(list)
    fb = field_b or field
    for r in rows:
        per[r["cluster"]].append(r[field][a] - r[fb][b])
    st = capagg.cluster_bootstrap({c: np.mean(v) for c, v in per.items()})
    return dict(diff=st["estimate"], ci=st["ci95"], clusters=st["clusters"])


def fmt(v, ci=None, nd=4, sign=False):
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    if ci:
        s += f" [{ci[0]:+.{nd}f},{ci[1]:+.{nd}f}]" if sign else f" [{ci[0]:.{nd}f},{ci[1]:.{nd}f}]"
    return s


# ------------------------------------------------------------------ weighted row statistics with cluster bootstrap
class RowStat:
    """Rows grouped by cluster; weights 1/(n_rows_c * n_clusters_task * n_tasks); cluster bootstrap within task.

    Point estimates are exact weighted statistics of the rows. For the bootstrap each cluster is summarized by a
    histogram on G bins whose edges are the pooled row quantiles, so a resample is a matrix product; a bootstrap
    quantile is interpolated linearly inside its bin (bin mass <= 1/G of the rows)."""

    G = 4096

    def __init__(self, clusters, values):
        clusters = np.asarray(clusters)
        values = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(values)
        clusters, values = clusters[ok], values[ok]
        self.cl_names = sorted(set(clusters.tolist()))
        cidx = {c: i for i, c in enumerate(self.cl_names)}
        ci_rows = np.array([cidx[c] for c in clusters])
        tasks = defaultdict(list)
        for c in self.cl_names:
            tasks[c.split(":")[0]].append(cidx[c])
        self.tasks = [np.array(tasks[t]) for t in sorted(tasks)]
        n_rows_c = np.bincount(ci_rows, minlength=len(self.cl_names)).astype(float)
        self.cw_c = np.zeros(len(self.cl_names))            # cluster weight (sums to 1)
        for tl in self.tasks:
            self.cw_c[tl] = 1.0 / (len(tl) * len(self.tasks))
        w_rows = (self.cw_c / np.maximum(n_rows_c, 1))[ci_rows]
        order = np.argsort(values, kind="stable")
        self.v, self.w = values[order], w_rows[order]
        ci_sorted = ci_rows[order]
        edges = np.unique(np.quantile(values, np.linspace(0, 1, self.G + 1)))
        if len(edges) < 2:
            edges = np.array([edges[0], edges[0] + 1e-300])
        self.edges = edges
        b = np.clip(np.searchsorted(edges, self.v, side="right") - 1, 0, len(edges) - 2)
        nb = len(edges) - 1
        self.H = np.zeros((len(self.cl_names), nb))           # fraction of cluster rows per bin
        self.S = np.zeros((len(self.cl_names), nb))           # sum of values / n_rows_c per bin
        np.add.at(self.H, (ci_sorted, b), 1.0)
        np.add.at(self.S, (ci_sorted, b), self.v)
        self.H /= np.maximum(n_rows_c, 1)[:, None]
        self.S /= np.maximum(n_rows_c, 1)[:, None]

    def _rep_weights(self):
        """(REPS, clusters) cluster weights of each resample, drawn exactly as capagg.cluster_bootstrap."""
        rng = np.random.default_rng(SEED)
        W = np.zeros((REPS, len(self.cl_names)))
        for tl in self.tasks:
            idx = rng.integers(0, len(tl), size=(REPS, len(tl)))
            for j in range(len(tl)):
                np.add.at(W, (np.arange(REPS), tl[idx[:, j]]), 1.0 / (len(tl) * len(self.tasks)))
        return W

    def _exact_q(self, q):
        cw = np.cumsum(self.w)
        return float(self.v[min(np.searchsorted(cw, q * cw[-1] - 1e-12 * cw[-1]), len(self.v) - 1)])

    def _boot_q(self, mass, q):
        cdf = np.cumsum(mass, axis=1)
        tgt = q * cdf[:, -1]
        j = np.minimum((cdf < tgt[:, None]).sum(axis=1), mass.shape[1] - 1)
        r = np.arange(len(j))
        prev = np.where(j > 0, cdf[r, np.maximum(j - 1, 0)], 0.0)
        mj = mass[r, j]
        frac = np.where(mj > 0, (tgt - prev) / np.where(mj > 0, mj, 1), 0.5)
        return self.edges[j] + np.clip(frac, 0, 1) * (self.edges[j + 1] - self.edges[j])

    def quantiles(self, qs=(0.5, 0.9, 0.99)):
        mass = self._rep_weights() @ self.H
        return {f"q{int(round(q * 100))}": dict(est=self._exact_q(q),
                                                ci=np.quantile(self._boot_q(mass, q), [.025, .975]).tolist())
                for q in qs}

    def trimmed_mean(self, trim=0.01):
        cw = np.cumsum(self.w)
        tot = cw[-1]
        keep = (cw - self.w >= trim * tot - 1e-12 * tot) & (cw <= (1 - trim) * tot + 1e-12 * tot)
        est = float((self.w * self.v)[keep].sum() / self.w[keep].sum())
        W = self._rep_weights()
        mass, sums = W @ self.H, W @ self.S
        cdf = np.cumsum(mass, axis=1)
        t = cdf[:, -1:]
        lo, hi = trim * t, (1 - trim) * t
        prev = cdf - mass
        inside = np.clip(np.minimum(cdf, hi) - np.maximum(prev, lo), 0, None)   # mass of each bin inside [lo, hi]
        share = np.where(mass > 0, inside / np.where(mass > 0, mass, 1), 0.0)
        b = (share * sums).sum(axis=1) / (share * mass).sum(axis=1)
        return dict(est=est, ci=np.quantile(b, [.025, .975]).tolist(), trim_each_side=trim)


# ------------------------------------------------------------------ loading
def load_split(root):
    rows = capagg.load_rows(root)
    return {m: [r for r in rows if r["model"] == m] for m in MODELS}


def load_row_arrays(root, rows_by_model):
    """Per model: {key: (clusters list, per-row values)} for the multi-metric variants, window maxima, question rows."""
    out = {}
    keys = []
    for sel, fr in (("a1", FRACS), ("a4", FRACS_A4)):
        for f in fr:
            for var in METRIC_VARIANTS:
                keys.append((tag(sel, f), var))
    for model in MODELS:
        rowvals = defaultdict(list)         # (t, var, metric) -> list of arrays
        rowcl = defaultdict(list)
        wmax = defaultdict(list)            # per-window maxima
        wcl = defaultdict(list)
        qrow = defaultdict(list)            # question-row window means
        qcl = defaultdict(list)
        for r in rows_by_model[model]:
            z = np.load(os.path.join(root, model, f"{r['unit']}.{r['window']}.npz"))
            q0 = r["scalars"].get("q_row0")
            for t, var in keys:
                for met in METRICS:
                    a = z[f"err.{t}.{var}"] if met == "l2vmax" else z[f"vec.{t}.{var}.{met}"]
                    k = (t, var, met)
                    rowvals[k].append(a)
                    rowcl[k].append(np.full(len(a), r["cluster"], dtype=object))
                    wmax[k].append(float(np.max(a)))
                    wcl[k].append(r["cluster"])
                    if q0 is not None and q0 < len(a):
                        qrow[k].append(float(np.mean(a[q0:])))
                        qcl[k].append(r["cluster"])
        out[model] = dict(rows={k: (np.concatenate(rowcl[k]), np.concatenate(v)) for k, v in rowvals.items()},
                          wmax={k: (np.array(wcl[k], dtype=object), np.array(v)) for k, v in wmax.items()},
                          qrow={k: (qcl[k], qrow[k]) for k in qrow})
    return out


# ------------------------------------------------------------------ sections
def regression(split, rows_by_model):
    ref_rows = capagg.load_rows(REF_ROOT[split])
    ref = {(r["unit"], r["window"]): r for r in ref_rows}
    per_window, missing = [], 0
    for model in MODELS:
        for r in rows_by_model[model]:
            o = ref.get((r["unit"], r["window"]))
            if o is None:
                missing += 1
                continue
            diffs = {}
            for f in FRACS:
                t = f"f{f:.6f}"
                diffs[f"{t}.kbar"] = abs(r["err_mean"][f"a1.{t}.kbar"] - o["err_mean"][f"gate.anchor_mass.{t}.anchor_only"])
                diffs[f"{t}.drop"] = abs(r["err_mean"][f"a1.{t}.drop"] - o["err_mean"][f"gate.anchor_mass.{t}.drop"])
            worst = max(diffs, key=diffs.get)
            per_window.append(dict(unit=r["unit"], window=r["window"], model=model, max_abs=diffs[worst], worst_key=worst))
    n = len(per_window)
    vals = np.array([p["max_abs"] for p in per_window])
    over = sorted([p for p in per_window if p["max_abs"] > 1e-5], key=lambda p: -p["max_abs"])
    # cluster means of (2) and (1) against the archived aggregates (same capagg code on the archived rows)
    arch = {m: [r for r in ref_rows if r["model"] == m] for m in MODELS}
    levels = []
    for model in MODELS:
        for f in FRACS:
            t = f"f{f:.6f}"
            for mine, theirs in ((f"a1.{t}.kbar", f"gate.anchor_mass.{t}.anchor_only"), (f"a1.{t}.drop", f"gate.anchor_mass.{t}.drop")):
                a = capagg.level_cluster_stat(rows_by_model[model], mine)
                b = capagg.level_cluster_stat(arch[model], theirs)
                fa, fb = capagg.fmt_level(a), capagg.fmt_level(b)
                levels.append(dict(model=model, key=mine, archived_key=theirs, mine=fa, archived=fb, same=fa == fb))
    ref_agg = json.load(open(REF_ROOT[split] / "aggregate.json"))
    b4agg = {(l[0], l[1]): l for l in ref_agg["levels"]}
    eval_seqs = set(ref_agg["eval_seqs"])          # b4_dev2 levels cover its eval seqs 2-3 only; b4_test all 4-7
    agg_check = []
    for (model, key), l in sorted(b4agg.items()):
        mt = re.fullmatch(r"gate\.anchor_mass\.(f[0-9.]+)\.(drop|anchor_only)", key)
        if not mt or model not in MODELS:
            continue
        mine = f"a1.{mt.group(1)}.{'kbar' if mt.group(2) == 'anchor_only' else 'drop'}"
        sub = [r for r in rows_by_model[model] if r["seq_index"] in eval_seqs]
        st = capagg.level_cluster_stat(sub, mine)
        le = capagg.level_cluster_stat(sub, mine, "err_le03")
        m_, ci_ = capagg.fmt_level(st)
        agg_check.append(dict(model=model, key=key, seqs=sorted(eval_seqs), mine=[m_, ci_, f"{le['estimate']:.3f}"], archived=l[2:5],
                              same=[m_, ci_, f"{le['estimate']:.3f}"] == l[2:5]))
    out = dict(windows_compared=n, windows_missing_in_ref=missing, ref_windows=len(ref_rows),
               max_abs=float(vals.max()), frac_le_1e5=float((vals <= 1e-5).mean()), n_le_1e4=int((vals <= 1e-4).sum()),
               n_le_1e6=int((vals <= 1e-6).sum()), windows_over_1e5=over[:50], n_over_1e5=len(over),
               cluster_levels_vs_archived_rows=levels, all_levels_same=all(l["same"] for l in levels),
               archived_aggregate_levels=agg_check, all_archived_aggregate_same=all(a["same"] for a in agg_check))
    out["pass"] = bool(n == len(ref_rows) and missing == 0 and vals.max() <= 1e-4 and (vals <= 1e-5).mean() >= 0.99)
    if split == "dev":
        b0 = json.load(open(REPO / "results" / "b0" / "aggregate.json"))["gate_table"]
        b0map = {(r[0], r[2]): r[3:] for r in b0 if r[1] == "anchor_mass" and r[2] in ("anchor_only", "drop")}
        chk = []
        for model in MODELS:
            for var, b0name in (("kbar", "anchor_only"), ("drop", "drop")):
                mine = []
                for f in FRACS:
                    v = [r["err_mean"][f"a1.f{f:.6f}.{var}"] for r in rows_by_model[model]]
                    le = [r["err_le03"][f"a1.f{f:.6f}.{var}"] for r in rows_by_model[model]]
                    mine.append(f"{np.mean(v):.4f}/{np.mean(le):.2f}")
                chk.append(dict(model=model, variant=var, mine_pooled=mine, b0_gate_table=b0map[(model, b0name)],
                                same=mine == b0map[(model, b0name)]))
        out["b0_pooled_check"] = chk
        out["b0_all_same"] = all(c["same"] for c in chk)
    return out


def levels_and_paired(rows_by_model):
    levels, pairs = {}, {}
    for model in MODELS:
        rows = rows_by_model[model]
        for sel, fr, variants in (("a1", FRACS, A1_VARIANTS), ("a4", FRACS_A4, A4_VARIANTS)):
            for f in fr:
                t = tag(sel, f)
                for var in variants:
                    st = lvl(rows, f"{t}.{var}")
                    le = capagg.level_cluster_stat(rows, f"{t}.{var}", "err_le03")["estimate"]
                    levels[f"{model}|{t}.{var}"] = dict(st, le3=le)
                comps = [("kbarO", "kbar"), ("kbar", "drop"), ("kbarO", "drop"), ("kbarO_m1", "kbarO")]
                if sel == "a1":
                    comps += [("kbarO_g2", "kbarO"), ("kbarO_m1_g2", "kbarO"), ("kbarO_m1_g2", "kbarO_m1"),
                              ("c8r_m1", "kbarO"), ("c8g_m1", "kbarO"), ("c8r_m1_g2", "kbarO"), ("c8g_m1_g2", "kbarO"),
                              ("c8r_m1", "kbarO_m1"), ("c8g_m1", "kbarO_m1")]
                for a, b in comps:
                    p = paired(rows, f"{t}.{a}", f"{t}.{b}")
                    base = levels[f"{model}|{t}.{b}"]["mean"]
                    p["rel_change"] = p["diff"] / base
                    p["rel_ci"] = [c / base for c in p["ci"]] if p["ci"] else None
                    pairs[f"{model}|{t}|{a}-{b}"] = p
    return levels, pairs


def acceptance_ii(pairs):
    ci_neg = lambda k: pairs[k]["ci"] is not None and pairs[k]["ci"][1] < 0  # noqa: E731
    s43 = {f"{m}|{FNAME[f]}": ci_neg(f"{m}|a1.f{f:.6f}|kbarO-kbar") for m in MODELS for f in (1 / 128, 1 / 4)}
    s34 = {m: dict(ci_below_0=ci_neg(f"{m}|a4.f0.250000|kbarO-kbar"),
                   rel_change=pairs[f"{m}|a4.f0.250000|kbarO-kbar"]["rel_change"]) for m in MODELS}
    s34_trig = all(v["ci_below_0"] and v["rel_change"] <= -0.10 for v in s34.values())
    return dict(s43_row_rule=s43, s43_add_row=all(s43.values()), s34_rule=s34, s34_triggered=s34_trig,
                rule_text=("S43 adds a tab:operator row iff CI(kbarO-kbar) < 0 for both models at 1/128 and 1/4 (test); "
                           "S34 triggers iff the 4-anchor CI(kbarO-kbar) at 1/4 < 0 for both models and the relative "
                           "decrease is >= 10%"))


def metrics_section(rows_by_model, arrays):
    out = {}
    for model in MODELS:
        rows = rows_by_model[model]
        A = arrays[model]
        for sel, fr in (("a1", FRACS), ("a4", FRACS_A4)):
            for f in fr:
                t = tag(sel, f)
                for met in METRICS:
                    field = "err_mean"
                    keyf = (lambda v: f"{t}.{v}") if met == "l2vmax" else (lambda v, met=met: f"{t}.{v}.{met}")
                    if met != "l2vmax":
                        field = "vec_mean"
                    rec = {}
                    for var in METRIC_VARIANTS:
                        st = lvl(rows, keyf(var), field)
                        cl, vals = A["rows"][(t, var, met)]
                        rs = RowStat(cl, vals)
                        e = dict(cluster_mean=st["mean"], ci=st["ci"], row_quantiles=rs.quantiles())
                        wc, wv = A["wmax"][(t, var, met)]
                        e["median_window_max"] = RowStat(wc, wv).quantiles((0.5,))["q50"]
                        if met == "rel":
                            e["trimmed_mean_1pct"] = rs.trimmed_mean(0.01)
                        qc, qv = A["qrow"].get((t, var, met), ([], []))
                        if qv:
                            per = defaultdict(list)
                            for c, v in zip(qc, qv):
                                per[c].append(v)
                            qs = capagg.cluster_bootstrap({c: np.mean(v) for c, v in per.items()})
                            e["question_rows"] = dict(mean=qs["estimate"], ci=qs["ci95"], clusters=qs["clusters"],
                                                      windows=len(qv))
                        rec[var] = e
                    for a, b in (("kbar", "drop"), ("kbarO", "drop"), ("kbarO", "kbar")):
                        p = paired(rows, keyf(a), keyf(b), field)
                        rec[f"paired_{a}-{b}"] = p
                        qa, qb = A["qrow"].get((t, a, met)), A["qrow"].get((t, b, met))
                        if qa and qa[1]:
                            per = defaultdict(list)
                            for c, va, vb in zip(qa[0], qa[1], qb[1]):
                                per[c].append(va - vb)
                            qs = capagg.cluster_bootstrap({c: np.mean(v) for c, v in per.items()})
                            rec[f"paired_{a}-{b}"]["question_rows"] = dict(diff=qs["estimate"], ci=qs["ci95"])
                    out[f"{model}|{t}|{met}"] = rec
    return out


def equal_cost(rows_by_model):
    out, onset = {}, {}
    for model in MODELS:
        rows = rows_by_model[model]
        for sel, fr in (("a1", FRACS), ("a4", FRACS_A4)):
            for f in fr:
                t = tag(sel, f)
                rec = {}
                for zo in ("kbar", "kbarO"):
                    for dk in ("drop_kp", "drop_mac"):
                        rec[f"{zo}-{dk}"] = paired(rows, f"{t}.{zo}", f"{t}.{dk}")
                rec["m_over_N"] = float(np.mean([r["scalars"][f"{t}.m"] / r["scalars"]["history"] for r in rows]))
                rec["m_kp_over_N"] = float(np.mean([r["scalars"][f"{t}.m_kp"] / r["scalars"]["history"] for r in rows]))
                rec["m_mac_over_N"] = float(np.mean([r["scalars"][f"{t}.m_mac"] / r["scalars"]["history"] for r in rows]))
                rec["m_kp_over_m"] = float(np.mean([r["scalars"][f"{t}.m_kp"] / r["scalars"][f"{t}.m"] for r in rows]))
                rec["m_mac_over_m"] = float(np.mean([r["scalars"][f"{t}.m_mac"] / r["scalars"][f"{t}.m"] for r in rows]))
                out[f"{model}|{t}"] = rec
        for dk in ("drop_kp", "drop_mac"):
            wins = [out[f"{model}|a1.f{f:.6f}"][f"kbar-{dk}"]["ci"][1] < 0 for f in FRACS]
            loses = [out[f"{model}|a1.f{f:.6f}"][f"kbar-{dk}"]["ci"][0] > 0 for f in FRACS]
            start = None
            for i in range(len(FRACS)):
                if all(wins[i:]):
                    start = FNAME[FRACS[i]]
                    break
            onset[f"{model}|{dk}"] = dict(remainder_wins=dict(zip([FNAME[f] for f in FRACS], wins)),
                                          drop_wins=dict(zip([FNAME[f] for f in FRACS], loses)),
                                          wins_from=start, wins_all=all(wins))
    all_win = all(v["wins_all"] for v in onset.values())
    return dict(pairs=out, onset=onset, all_budgets_both_ledgers_both_models=all_win)


def cost_states():
    d = dv = 128
    dense_n, dense_c = 64 * d, 1056 * d          # MACs per block = 64 d N + 1056 d
    rows = [
        dict(variant="(1) drop", extra_states=0, mac_per_block_N="0 (beyond anchor rows, exact set, causal)", ratio_to_dense=0.0),
        dict(variant="(2) zero-order, centre k-bar", extra_states=d + dv + 1, mac_per_block_N="d N + (d_v+1)(N-m) = 257N - 129m",
             ratio_to_dense=(d + dv + 1) / dense_n),
        dict(variant="(3) zero-order, centre k-bar_O", extra_states=d + dv + 1,
             mac_per_block_N="as (2) (k-bar_O = (sum_all - sum_H) p_a k / T adds d m)", ratio_to_dense=(d + dv + 1) / dense_n),
        dict(variant="(4) + first-order KV moment M1 (d x d_v)", extra_states=d * dv, mac_per_block_N="d d_v (N-m) = 16384 N",
             ratio_to_dense=d * dv / dense_n),
        dict(variant="(5) + Gaussian mass factor Sigma_O (d(d+1)/2)", extra_states=d * (d + 1) // 2,
             mac_per_block_N="d(d+1)/2 (N-m) = 8256 N", ratio_to_dense=d * (d + 1) / 2 / dense_n),
        dict(variant="(5b) M1 + Sigma_O", extra_states=d * dv + d * (d + 1) // 2, mac_per_block_N="24640 N",
             ratio_to_dense=(d * dv + d * (d + 1) / 2) / dense_n),
        dict(variant="(6) compact: M1_8 (8 x d_v) + Sigma_8 (36), 8 whitened directions", extra_states=8 * dv + 36,
             mac_per_block_N="key projection 8 d N = 1024 N; M1_8 8 d_v (N-m) = 1024 N; Sigma_8 36 N; total 2084 N",
             ratio_to_dense=(8 * d + 8 * dv + 36) / dense_n,
             ratio_key_projection_only=8 * d / dense_n,
             basis_construction=("restricted B8(J_H): (N/128) d(d+1)/2 MACs + O(d^3) eigensolve (~ .008 dense + 2.1M); "
                                 "global basis: frozen, 0 per block"),
             note="the spec's 'about 1/8 of dense' counts the key projection only; with the M1_8 accumulation the "
                  "construction is about 1/4 of dense per block"),
    ]
    return dict(d=d, d_v=dv, dense_macs_per_block="64 d N + 1056 d = 8192 N + 135168", rows=rows,
                note="MACs per block of L=32 queries over N history keys, leading order in N; ratio = coefficient on N / 8192")


def diagnostics(rows_by_model, split_root):
    out = {}
    for model in MODELS:
        rows = rows_by_model[model]
        for f in FRACS:
            t = f"a1.f{f:.6f}"
            rec = {}
            for v in ("rho", "xbar", "delta"):
                rec[v] = lvl(rows, f"{t}.{v}", "vec_mean")
            rec["tail_mass"] = lvl(rows, f"{t}.tail_mass", "scalars")
            out[f"{model}|{t}"] = rec
        for f in FRACS_A4:
            t = f"a4.f{f:.6f}"
            out[f"{model}|{t}"] = dict(overlap_with_a1_set=lvl(rows, f"{t}.overlap_a1", "scalars"),
                                       tail_mass=lvl(rows, f"{t}.tail_mass", "scalars"))
    spot = []
    p = os.path.join(split_root, "f64_spotcheck.jsonl")
    if os.path.exists(p):
        for line in open(p):
            d = json.loads(line)
            a = d["analyzers"]["b6"]
            spot.append(dict(unit=d["unit"], window=d["window"], max_mean_abs=a["max_mean_abs"], max_row_abs=a["max_row_abs"]))
    out["f64_spotcheck"] = dict(windows=len(spot), max_mean_abs=max((s["max_mean_abs"] for s in spot), default=None),
                                max_row_abs=max((s["max_row_abs"] for s in spot), default=None), per_window=spot)
    return out


def eq_version():
    tex = REPO / "tex" / "appendix.tex"
    lines = tex.read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if "label{eq:app_cost_ours}" in l)
    return dict(file="tex/appendix.tex", line=i + 1, text=lines[i + 1].strip(),
                sha256_appendix_tex=hashlib.sha256(tex.read_bytes()).hexdigest(),
                drop_difference="MACs_ours - MACs_drop(same n_a) = d N + (d_v+1)(N-m) + 32 d + 32 (d_v+1) = 257 N - 129 m + 8224",
                m_mac="m + round((257 N - 129 m + 8224) / 8192), capped at N (one exact key = 64 d = 8192 MACs per block)",
                m_kp="m + round(129 N / 8192), capped at N (summary s_b (d_v+1)/(2d) key pairs per block = 32 (m'-m))",
                rounding="Python round (half to even), as for m = max(1, round(f N))",
                cost_ledger="results/cost/cost_ledger.json equal_cost agrees within rounding (tests_b6_center.py)",
                note="if S30/S46 change eq:app_cost_ours, m_mac must be recomputed")


# ------------------------------------------------------------------ markdown
def write_md(agg, path):
    L = ["# S24 b6_center: remainder centering, first-order moment, equal-cost drop (aggregate)", "",
         "Cluster means [95% cluster-bootstrap CI], L2/Vmax unless noted. Test = reporting split. Generated by "
         "`code/round1/S24/b6_aggregate.py`.", ""]
    for split in ("test", "dev"):
        if split not in agg["splits"]:
            continue
        S = agg["splits"][split]
        reg = S["regression"]
        L += [f"## {split}", "", "### Regression (acceptance i)", "",
              f"- windows {reg['windows_compared']}/{reg['ref_windows']}, max |d err_mean| {reg['max_abs']:.2e}, "
              f"<=1e-5: {reg['frac_le_1e5']*100:.2f}%, <=1e-4: {reg['n_le_1e4']}, <=1e-6: {reg['n_le_1e6']}; "
              f"cluster levels same as archive: {reg['all_levels_same']}, archived aggregate rows reproduced: "
              f"{reg['all_archived_aggregate_same']}; PASS={reg['pass']}"]
        if "b0_all_same" in reg:
            L.append(f"- b0 gate_table pooled means (anchor_only, drop, 6 budgets, both models) reproduced: {reg['b0_all_same']}")
        L += ["", "### Single anchor: variants by budget", "",
              "| model | f | (1) drop | (2) k-bar | (3) k-bar_O | (4) +M1 | (5a) +Gauss | (5b) +M1+Gauss | (6) c8r M1 | (6) c8g M1 | (3)-(2) | rel |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lv, pr = S["levels"], S["paired"]
        for m in MODELS:
            for f in FRACS:
                t = f"a1.f{f:.6f}"
                g = lambda v: f"{lv[f'{m}|{t}.{v}']['mean']:.4f}"  # noqa: E731
                p = pr[f"{m}|{t}|kbarO-kbar"]
                L.append(f"| {m} | {FNAME[f]} | {g('drop')} | {g('kbar')} | {g('kbarO')} | {g('kbarO_m1')} | {g('kbarO_g2')} | "
                         f"{g('kbarO_m1_g2')} | {g('c8r_m1')} | {g('c8g_m1')} | {fmt(p['diff'], p['ci'], sign=True)} | {p['rel_change']*100:+.1f}% |")
        L += ["", "### Paired differences (single anchor)", "", "| model | f | (4)-(3) | (5a)-(3) | (5b)-(3) | (6)c8r-(3) | (6)c8g-(3) | (2)-(1) |", "|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for f in FRACS:
                t = f"a1.f{f:.6f}"
                q = lambda k: fmt(pr[f"{m}|{t}|{k}"]["diff"], pr[f"{m}|{t}|{k}"]["ci"], sign=True)  # noqa: E731
                L.append(f"| {m} | {FNAME[f]} | {q('kbarO_m1-kbarO')} | {q('kbarO_g2-kbarO')} | {q('kbarO_m1_g2-kbarO')} | "
                         f"{q('c8r_m1-kbarO')} | {q('c8g_m1-kbarO')} | {q('kbar-drop')} |")
        L += ["", "### Four anchors (0,10,21,31)", "", "| model | f | drop | k-bar | k-bar_O | k-bar_O+M1 | (3)-(2) | rel | (4)-(3) |", "|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for f in FRACS_A4:
                t = f"a4.f{f:.6f}"
                g = lambda v: f"{lv[f'{m}|{t}.{v}']['mean']:.4f}"  # noqa: E731
                p, p2 = pr[f"{m}|{t}|kbarO-kbar"], pr[f"{m}|{t}|kbarO_m1-kbarO"]
                L.append(f"| {m} | {FNAME[f]} | {g('drop')} | {g('kbar')} | {g('kbarO')} | {g('kbarO_m1')} | "
                         f"{fmt(p['diff'], p['ci'], sign=True)} | {p['rel_change']*100:+.1f}% | {fmt(p2['diff'], p2['ci'], sign=True)} |")
        ec = S["equal_cost"]
        L += ["", "### Equal cost (acceptance vi): zero-order (k-bar) @m minus drop @m'", "",
              "| model | selector f | m_kp/m | kbar - drop@m_kp | m_mac/m | kbar - drop@m_mac |", "|---|---|---|---|---|---|"]
        for m in MODELS:
            for sel, fr in (("a1", FRACS), ("a4", FRACS_A4)):
                for f in fr:
                    e = ec["pairs"][f"{m}|{sel}.f{f:.6f}"]
                    L.append(f"| {m} | {sel} {FNAME[f]} | {e['m_kp_over_m']:.2f} | {fmt(e['kbar-drop_kp']['diff'], e['kbar-drop_kp']['ci'], sign=True)} | "
                             f"{e['m_mac_over_m']:.2f} | {fmt(e['kbar-drop_mac']['diff'], e['kbar-drop_mac']['ci'], sign=True)} |")
        L += [""] + [f"- {k}: remainder wins (CI<0) from {v['wins_from']}; all budgets: {v['wins_all']}; drop wins (CI>0) at "
                     f"{[f for f, w in v['drop_wins'].items() if w]}" for k, v in ec["onset"].items()]
        mt = S["metrics"]
        L += ["", "### Four error measures (acceptance v), single anchor", "",
              "| model | f | measure | drop | zero-order (k-bar) | k-bar_O | (2)-(1) | (2)-(1) question rows |", "|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for f in (1 / 128, 1 / 16, 1 / 4):
                t = f"a1.f{f:.6f}"
                for met in METRICS:
                    r = mt[f"{m}|{t}|{met}"]
                    p = r["paired_kbar-drop"]
                    qr = p.get("question_rows")
                    L.append(f"| {m} | {FNAME[f]} | {met} | {r['drop']['cluster_mean']:.4g} | {r['kbar']['cluster_mean']:.4g} | "
                             f"{r['kbarO']['cluster_mean']:.4g} | {fmt(p['diff'], p['ci'], nd=4 if met != 'abs' else 3, sign=True)} | "
                             f"{fmt(qr['diff'], qr['ci'], nd=4 if met != 'abs' else 3, sign=True) if qr else '-'} |")
        L += ["", "Row quantiles (q50/q90/q99) and trimmed relative means: see aggregate.json `metrics`.", ""]
        acc = S.get("acceptance_ii")
        if acc:
            L += ["### Acceptance (ii)", "", f"- S43 row rule: {acc['s43_row_rule']} -> add row: {acc['s43_add_row']}",
                  f"- S34 rule: {acc['s34_rule']} -> triggered: {acc['s34_triggered']}", ""]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "results" / "round1" / "S24" / "b6_center"))
    ap.add_argument("--splits", default="test,dev")
    ap.add_argument("--out", default="")
    ap.add_argument("--models", default="llama,qwen", help="debug only: restrict the models")
    args = ap.parse_args()
    global MODELS
    MODELS = tuple(args.models.split(","))
    root = Path(args.root)
    agg = dict(splits={}, eq_app_cost_ours=eq_version(), cost_states=cost_states(),
               conventions=dict(bootstrap_reps=REPS, seed=SEED, weights="clusters equal within task, tasks equal",
                                row_quantiles="weighted row quantiles, row weight 1/(rows in cluster x clusters in task x tasks)",
                                trimmed_mean="weighted mean of rows between the weighted 1% and 99% quantiles",
                                question_rows="synthetic tasks (niah, vt, fwe), late window, rows >= question_start (data/wl meta)"))
    for split in args.splits.split(","):
        sroot = root / split
        rows = load_split(sroot)
        print(split, {m: len(v) for m, v in rows.items()}, flush=True)
        S = dict(windows={m: len(v) for m, v in rows.items()})
        S["regression"] = regression(split, rows)
        print(split, "regression", S["regression"]["pass"], S["regression"]["max_abs"], flush=True)
        S["levels"], S["paired"] = levels_and_paired(rows)
        S["acceptance_ii"] = acceptance_ii(S["paired"])
        S["equal_cost"] = equal_cost(rows)
        arrays = load_row_arrays(sroot, rows)
        print(split, "arrays loaded", flush=True)
        S["metrics"] = metrics_section(rows, arrays)
        S["diagnostics"] = diagnostics(rows, sroot)
        agg["splits"][split] = S
    out = Path(args.out) if args.out else root / "aggregate.json"
    with open(out, "w") as fh:
        json.dump(agg, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_md(agg, out.with_suffix(".md"))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
