#!/usr/bin/env python3
"""S36 aggregation (CPU): all-head window rows -> per-pair and per-layer distributions, the pre-registered decision
rule (results/round1/S36/prereg.json) and the acceptance checks (1)(a)-(c), (2).

Inputs
  <pod>/<model>/rows/<seq>.jsonl                   window rows of every head (s36_pod_run.py analyze)
  <pod>/<model>/rows/<seq>.check.jsonl             heads 0 / Hq/2 with the archived geometry (new analyser + archived code)
  <pod>/<model>/rows/<seq>.{geom,analyze}.fingerprint.jsonl, <seq>.*.done.json, check_c.json
  results/round1/S36/archive_fingerprints.jsonl, results/b4_test, results/b2 (archived rows)
Outputs (--out, default results/round1/S36)
  allhead/<model>/summary.jsonl   window rows (sorted), allhead/<model>/pairs.jsonl (one row per head-layer pair)
  aggregate.json, aggregate.md

Pair level (prereg 'aggregation'): window value -> mean within cluster (task:item) -> clusters equal-weighted within task ->
tasks equal-weighted (code/anchor/mech_head_breakdown.cluster_task_mean); primary split test (items 4-7).
Bootstrap: clusters resampled within task (sorted tasks, sorted clusters, numpy default_rng(202609102), draws of
b4_aggregate.cluster_bootstrap, 2000 resamples); one resample is applied to every pair at once.
Deterministic: a rerun is byte-identical.

    source code/env.sh; python3 code/round1/S36/s36_aggregate.py --pod results/round1/S36/pod_out
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import argparse
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))
from rankstats import spearman  # noqa: E402

MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
GEOM = {"llama": dict(hq=24, hkv=8, layers=28), "qwen": dict(hq=32, hkv=8, layers=36)}
TEST_ITEMS = (4, 5, 6, 7)
KEYS = {"full": "local.r8.exactexp", "restr": "local.r8.exactexp.restricted_f128", "glob": "global.r8.exactexp",
        "p2": "local.r8.p2", "r0": "anchor_only.r0", "gate": "gate.anchor_mass.f0.015625.anchor_only",
        "gdrop": "gate.anchor_mass.f0.015625.drop", "own": "gate.query_own_topk.f0.015625.drop"}
TAGS = {"1/128": "f0.007812", "1/64": "f0.015625", "1/16": "f0.062500"}
THR_A = 0.003
SEED, REPS = 202609102, 2000
ESS_BINS = (1, 2, 4, 8, 16, 32, np.inf)
B4_MAP = {n: n for n in KEYS.values()}
B2_MAP = {"local8_full": "local.r8.exactexp", "global8": "global.r8.exactexp", "anchor_only": "anchor_only.r0",
          "f0.007812.local8_restricted": "local.r8.exactexp.restricted_f128",
          "f0.015625.gate_anchor_only": "gate.anchor_mass.f0.015625.anchor_only",
          "f0.015625.gate_drop": "gate.anchor_mass.f0.015625.drop"}
TOL_REL, TOL_ABS = 0.01, 1e-4


def r(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def q3(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    a = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
    return dict(n=int(v.size), p10=r(a[0]), p25=r(a[1]), p50=r(a[2]), p75=r(a[3]), p90=r(a[4]), min=r(v.min()),
                max=r(v.max()), mean=r(v.mean()))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def within(new, old):
    d = abs(float(new) - float(old))
    return d <= max(TOL_ABS, TOL_REL * abs(float(old))), d


# ------------------------------------------------------------------------------------------ loading
def load_model_rows(pod, model):
    rows = []
    for p in sorted(glob.glob(str(Path(pod) / model / "rows" / "*.jsonl"))):
        name = Path(p).name
        if name.endswith(".check.jsonl") or name.endswith(".fingerprint.jsonl"):
            continue
        with open(p) as fh:
            rows.extend(json.loads(line) for line in fh)
    rows.sort(key=lambda x: (x["split"] != "test", x["seq_index"], x["task"], x["layer"], x["head"], x["window"]))
    return rows


def load_jsonl(paths):
    out = []
    for p in paths:
        with open(p) as fh:
            out.extend(json.loads(line) for line in fh)
    return out


class Grid:
    """Window values of one split as arrays [pair, cluster, window]."""

    def __init__(self, rows, model):
        self.pairs = sorted({(x["layer"], x["head"]) for x in rows})
        self.clusters = sorted({x["cluster"] for x in rows})
        self.windows = sorted({x["window"] for x in rows})
        self.pi = {p: i for i, p in enumerate(self.pairs)}
        self.ci = {c: i for i, c in enumerate(self.clusters)}
        self.wi = {w: i for i, w in enumerate(self.windows)}
        self.rows = rows
        self.shape = (len(self.pairs), len(self.clusters), len(self.windows))
        self.count = np.zeros(self.shape, int)
        for x in rows:
            self.count[self.pi[(x["layer"], x["head"])], self.ci[x["cluster"]], self.wi[x["window"]]] += 1
        self.tasks = sorted({c.split(":")[0] for c in self.clusters})
        self.task_clusters = {t: [self.ci[c] for c in self.clusters if c.split(":")[0] == t] for t in self.tasks}
        self._cache = {}

    def arr(self, fn, name):
        if name not in self._cache:
            a = np.full(self.shape, np.nan)
            for x in self.rows:
                a[self.pi[(x["layer"], x["head"])], self.ci[x["cluster"]], self.wi[x["window"]]] = fn(x)
            self._cache[name] = a
        return self._cache[name]

    def err(self, key):
        return self.arr(lambda x, k=key: x["err_mean"][k], "e:" + key)

    def sc(self, key):
        return self.arr(lambda x, k=key: x["scalars"][k], "s:" + key)

    def pair_value(self, a):
        """S12 weighting: [P,C,W] -> [P]."""
        cm = np.nanmean(a, axis=2)
        return np.mean([cm[:, self.task_clusters[t]].mean(axis=1) for t in self.tasks], axis=0)

    def draws(self, reps=REPS, seed=SEED):
        """Resampled cluster indices per task in b4_aggregate.cluster_bootstrap order."""
        rng = np.random.default_rng(seed)
        return {t: rng.integers(0, len(self.task_clusters[t]), size=(reps, len(self.task_clusters[t]))) for t in self.tasks}

    def boot_pair_values(self, a, draws):
        """[P,C,W] -> [P, reps] pair values under each cluster resample."""
        cm = np.nanmean(a, axis=2)
        out = 0.0
        for t in self.tasks:
            ct = cm[:, self.task_clusters[t]]            # [P, n_t]
            out = out + ct[:, draws[t]].mean(axis=2)     # [P, reps]
        return out / len(self.tasks)

    def pair_median(self, a):
        return np.nanmedian(a.reshape(a.shape[0], -1), axis=1)


# ------------------------------------------------------------------------------------------ checks
def check_fingerprints(pod, models):
    arch = {}
    with open(REPO / "results/round1/S36/archive_fingerprints.jsonl") as fh:
        for line in fh:
            x = json.loads(line)
            arch[(x["model"], x["seq"], x["layer"], x["head"])] = (x["Q"], x["K"], x["V"])
    out = {}
    for model in models:
        fps = load_jsonl(sorted(glob.glob(str(Path(pod) / model / "rows" / "*.fingerprint.jsonl"))))
        seen, eq, mism = set(), 0, []
        for x in fps:
            key = (x["model"], x["seq"], x["layer"], x["head"])
            if key not in arch:
                mism.append(dict(key=list(key), reason="not in archive"))
                continue
            seen.add(key)
            if (x["Q"], x["K"], x["V"]) == arch[key]:
                eq += 1
            else:
                mism.append(dict(key=list(key), tensors=[n for n, a, b in zip("QKV", (x["Q"], x["K"], x["V"]), arch[key]) if a != b]))
        n_arch = sum(1 for k in arch if k[0] == model)
        out[model] = dict(fingerprints_compared=len(fps), equal=eq, mismatches=mism[:50], n_mismatch=len(mism),
                          archive_keys_covered=len(seen), archive_keys_total=n_arch,
                          pass_=bool(fps) and not mism)
    return out


def arch_rows(model, split):
    path = REPO / "results" / ("b4_test" if split == "test" else "b2") / model / "summary.jsonl"
    out = {}
    with open(path) as fh:
        for line in fh:
            x = json.loads(line)
            out[(x["task"], x["seq_index"], x["layer"], x["head"], x["window"])] = x
    return out


def check_b(pod, model):
    chk = load_jsonl(sorted(glob.glob(str(Path(pod) / model / "rows" / "*.check.jsonl"))))
    res = {}
    for split in ("test", "dev"):
        rows = [x for x in chk if x["split"] == split]
        if not rows:
            continue
        arch = arch_rows(model, split)
        n_new = n_old = 0
        worst_new, worst_old, fail_new, fail_old = 0.0, 0.0, [], []
        per_key_new = defaultdict(lambda: [0, 0])
        mx = dict(new_abs=0.0, new_rel=0.0, old_abs=0.0, old_rel=0.0)
        for x in rows:
            a = arch[(x["task"], x["seq_index"], x["layer"], x["head"], x["window"])]
            pairs_new, pairs_old = [], []
            if split == "test":
                pairs_new += [(k, x["new_err_mean"][m], a["err_mean"][k]) for k, m in B4_MAP.items()]
                pairs_new += [(f"{t}.tail_mass", 1 - x["new_scalars"][f"{t}.mass"], a["scalars"][f"{t}.tail_mass"])
                              for t in TAGS.values()]
                pairs_new += [("ess", x["new_scalars"]["ess"], a["scalars"]["ess"])]
            else:
                pairs_new += [(k, x["new_err_mean"][m], a["err_mean"][k]) for k, m in B2_MAP.items()]
                pairs_new += [(f"{t}.top8_energy_from_topm", x["new_scalars"][f"{t}.energy"], a["scalars"][f"{t}.top8_energy_from_topm"])
                              for t in TAGS.values()]
                pairs_new += [(f"{t}.anchor_tail_mass", 1 - x["new_scalars"][f"{t}.mass"], a["scalars"][f"{t}.anchor_tail_mass"])
                              for t in TAGS.values()]
            pairs_old += [(k, x["arch_err_mean"][k], v) for k, v in a["err_mean"].items()]
            pairs_old += [(k, x["arch_scalars"][k], v) for k, v in a["scalars"].items()
                          if isinstance(v, (int, float)) and k in x["arch_scalars"]]
            okn = True
            for k, nv, ov in pairs_new:
                ok, d = within(nv, ov)
                per_key_new[k][0] += ok
                per_key_new[k][1] += 1
                okn &= ok
                mx["new_abs"] = max(mx["new_abs"], d)
                if abs(ov) >= 1e-3:
                    mx["new_rel"] = max(mx["new_rel"], d / abs(ov))
                if not ok:
                    worst_new = max(worst_new, d)
            oko = True
            for k, nv, ov in pairs_old:
                ok, d = within(nv, ov)
                oko &= ok
                mx["old_abs"] = max(mx["old_abs"], d)
                if abs(ov) >= 1e-3:
                    mx["old_rel"] = max(mx["old_rel"], d / abs(ov))
                if not ok:
                    worst_old = max(worst_old, d)
            n_new += okn
            n_old += oko
            if not okn:
                fail_new.append(f"{x['task']}_{x['seq_index']} L{x['layer']} h{x['head']} {x['window']}")
            if not oko:
                fail_old.append(f"{x['task']}_{x['seq_index']} L{x['layer']} h{x['head']} {x['window']}")
        res[split] = dict(archive="results/b4_test" if split == "test" else "results/b2", windows=len(rows),
                          new_analyser_pass=n_new, new_analyser_share=r(n_new / len(rows), 5),
                          archived_code_pass=n_old, archived_code_share=r(n_old / len(rows), 5),
                          new_failures=fail_new[:30], archived_failures=fail_old[:30],
                          new_per_key_pass={k: f"{v[0]}/{v[1]}" for k, v in sorted(per_key_new.items())},
                          max_abs_diff_new=float(f"{mx['new_abs']:.3g}"), max_rel_diff_new_where_abs_ge_1e3=float(f"{mx['new_rel']:.3g}"),
                          max_abs_diff_archived_code=float(f"{mx['old_abs']:.3g}"),
                          max_rel_diff_archived_code_where_abs_ge_1e3=float(f"{mx['old_rel']:.3g}"),
                          pass_=bool(n_new / len(rows) >= 0.99 and n_old / len(rows) >= 0.99))
    return res


# ------------------------------------------------------------------------------------------ analysis
def category(a, b):
    lo = min(a, b)
    if lo >= 0.80:
        return "all_heads"
    if lo >= 0.50:
        return "most_heads"
    return "narrow"


def literal_category(a, b):
    if a >= 0.80 and b >= 0.80:
        return "all_heads"
    if 0.50 <= a < 0.80 and 0.50 <= b < 0.80:
        return "most_heads"
    return "narrow"


def ci(x):
    x = np.asarray(x, float)
    return [r(np.quantile(x, 0.025)), r(np.quantile(x, 0.975))]


def model_analysis(model, rows_test, rows_dev):
    g = Grid(rows_test, model)
    geo = GEOM[model]
    P = len(g.pairs)
    layers = np.array([p[0] for p in g.pairs])
    heads = np.array([p[1] for p in g.pairs])
    fixed = np.isin(heads, [0, geo["hq"] // 2])
    E = {k: g.err(v) for k, v in KEYS.items()}
    pv = {k: g.pair_value(a) for k, a in E.items()}
    d_rf, d_rg, d_fg = pv["restr"] - pv["full"], pv["restr"] - pv["glob"], pv["full"] - pv["glob"]
    okA, okB = d_rf <= THR_A, d_rg < 0
    okX = okA & okB
    ess = g.pair_median(g.sc("ess"))
    draws = g.draws()
    bt = {k: g.boot_pair_values(E[k], draws) for k in ("full", "restr", "glob")}
    b_rf, b_rg = bt["restr"] - bt["full"], bt["restr"] - bt["glob"]
    bA, bB = (b_rf <= THR_A).mean(axis=0), (b_rg < 0).mean(axis=0)
    bX = ((b_rf <= THR_A) & (b_rg < 0)).mean(axis=0)
    rf_lo, rf_hi = np.quantile(b_rf, [0.025, 0.975], axis=1)
    rg_lo, rg_hi = np.quantile(b_rg, [0.025, 0.975], axis=1)
    # energy / mass / angles / S25 / sink / gqa, per pair
    en = {lab: g.pair_median(g.sc(f"{t}.energy")) for lab, t in TAGS.items()}
    ma = {lab: g.pair_median(g.sc(f"{t}.mass")) for lab, t in TAGS.items()}
    em_diff = {lab: g.pair_median(g.sc(f"{t}.energy") - g.sc(f"{t}.mass")) for lab, t in TAGS.items()}
    em_ratio = {lab: g.pair_median(g.sc(f"{t}.energy") / g.sc(f"{t}.mass")) for lab, t in TAGS.items()}
    en_w = {lab: g.pair_value(g.sc(f"{t}.energy")) for lab, t in TAGS.items()}   # S12-weighted (bootstrap-able)
    ma_w = {lab: g.pair_value(g.sc(f"{t}.mass")) for lab, t in TAGS.items()}
    sinf = g.pair_median(g.sc("f0.007812.sinF"))
    maxang = g.pair_median(g.sc("f0.007812.maxang"))
    ang_w = g.sc("f0.007812.maxang")
    s25 = {}
    for lab, t in (("1/128", "f0.007812"), ("1/64", "f0.015625")):
        s25[lab] = dict(pi_out=g.pair_median(g.sc(f"s25.{t}.pi_out")), overlap=g.pair_median(g.sc(f"s25.{t}.overlap")),
                        relcap=g.pair_median(g.sc(f"s25.{t}.relcap_med")),
                        relcap_ns=g.pair_median(g.sc(f"s25.{t}.relcap_ns_med")),
                        ge08=g.pair_median(g.sc(f"s25.{t}.relcap_ge08")))
    sink = g.pair_median(g.sc("sink.pi"))
    sink_wa = g.pair_median(g.sc("sink.wa"))
    # Spearman gate vs diagnostic (window level, all test windows), bootstrap over clusters
    gw, dw = E["gate"], E["full"]
    rho_w = spearman(gw.ravel(), dw.ravel())
    rho_fixed_w = spearman(gw[fixed].ravel(), dw[fixed].ravel())
    rng_idx = draws
    boots = []
    for rep in range(REPS):
        sel = np.concatenate([np.asarray(g.task_clusters[t])[rng_idx[t][rep]] for t in g.tasks])
        boots.append(spearman(gw[:, sel].ravel(), dw[:, sel].ravel()))
    rho_pair = spearman(pv["gate"], pv["full"])
    lay = sorted(set(layers.tolist()))
    lay_med_g = [np.median(pv["gate"][layers == li]) for li in lay]
    lay_med_d = [np.median(pv["full"][layers == li]) for li in lay]
    rho_layer = spearman(lay_med_g, lay_med_d)
    # per-layer table
    layer_table = []
    for li in lay:
        m = layers == li
        layer_table.append(dict(layer=li, n=int(m.sum()), ess_p50=r(np.median(ess[m]), 3),
                                d_rf_p50=r(np.median(d_rf[m])), d_rf_max=r(np.max(d_rf[m])),
                                d_rg_p50=r(np.median(d_rg[m])), d_rg_max=r(np.max(d_rg[m])),
                                A=r(okA[m].mean(), 4), B=r(okB[m].mean(), 4), X=r(okX[m].mean(), 4),
                                E128_p50=r(np.median(en["1/128"][m]), 4), M128_p50=r(np.median(ma["1/128"][m]), 4),
                                full_p50=r(np.median(pv["full"][m])), gate_p50=r(np.median(pv["gate"][m])),
                                sink_p50=r(np.median(sink[m]), 4), relcap128_p50=r(np.median(s25["1/128"]["relcap"][m]), 4)))
    # ESS strata
    strata = []
    for lo, hi in zip(ESS_BINS[:-1], ESS_BINS[1:]):
        m = (ess >= lo) & (ess < hi)
        if m.sum():
            strata.append(dict(ess=f"[{lo},{hi})", n=int(m.sum()), A=r(okA[m].mean(), 4), B=r(okB[m].mean(), 4),
                               X=r(okX[m].mean(), 4), d_rf_p50=r(np.median(d_rf[m])), full_p50=r(np.median(pv["full"][m])),
                               gate_p50=r(np.median(pv["gate"][m]))))
    fail = ~okX
    exc = dict(n_fail=int(fail.sum()), n_fail_A=int((~okA).sum()), n_fail_B=int((~okB).sum()),
               ess_fail=q3(ess[fail]), ess_pass=q3(ess[~fail]),
               layers_by_fail_share=sorted(({"layer": t["layer"], "fail_share": r(1 - t["X"], 4), "n": t["n"]} for t in layer_table),
                                           key=lambda z: (-z["fail_share"], z["layer"]))[:10],
               layers_fail_ge_50pct=[t["layer"] for t in layer_table if 1 - t["X"] >= 0.5],
               worst_d_rf=[dict(layer=int(layers[i]), head=int(heads[i]), d_rf=r(d_rf[i]), ess=r(ess[i], 3), full=r(pv["full"][i]))
                           for i in np.argsort(-d_rf)[:10]],
               worst_d_rg=[dict(layer=int(layers[i]), head=int(heads[i]), d_rg=r(d_rg[i]), ess=r(ess[i], 3))
                           for i in np.argsort(-d_rg)[:10]])
    # fixed heads vs all heads (S53 inputs)
    def med_ci(vals_boot, mask):
        return ci(np.median(vals_boot[mask], axis=0))
    bt_en = g.boot_pair_values(g.sc("f0.007812.energy"), draws)
    bt_ma = g.boot_pair_values(g.sc("f0.007812.mass"), draws)
    s53 = dict(
        note="inputs of S53's relative criteria; the S53 verdict belongs to S53",
        A_all=r(okA.mean(), 4), A_fixed=r(okA[fixed].mean(), 4), B_all=r(okB.mean(), 4), B_fixed=r(okB[fixed].mean(), 4),
        X_all=r(okX.mean(), 4), X_fixed=r(okX[fixed].mean(), 4),
        A_fixed_ci=ci((b_rf[fixed] <= THR_A).mean(axis=0)), B_fixed_ci=ci((b_rg[fixed] < 0).mean(axis=0)),
        median_d_rf=dict(all=r(np.median(d_rf)), fixed=r(np.median(d_rf[fixed])), fixed_ci=med_ci(b_rf, fixed),
                         all_ci=med_ci(b_rf, np.ones(P, bool))),
        median_d_rg=dict(all=r(np.median(d_rg)), fixed=r(np.median(d_rg[fixed])), fixed_ci=med_ci(b_rg, fixed),
                         all_ci=med_ci(b_rg, np.ones(P, bool))),
        median_E128_weighted=dict(all=r(np.median(en_w["1/128"])), fixed=r(np.median(en_w["1/128"][fixed])),
                                  fixed_ci=med_ci(bt_en, fixed), all_ci=med_ci(bt_en, np.ones(P, bool))),
        median_M128_weighted=dict(all=r(np.median(ma_w["1/128"])), fixed=r(np.median(ma_w["1/128"][fixed])),
                                  fixed_ci=med_ci(bt_ma, fixed), all_ci=med_ci(bt_ma, np.ones(P, bool))))
    out = dict(
        model=NAME[model], pairs=P, expected_pairs=geo["hq"] * geo["layers"], clusters=len(g.clusters),
        windows_per_pair_test=dict(min=int(g.count.sum(axis=(1, 2)).min()), max=int(g.count.sum(axis=(1, 2)).max())),
        levels=dict(full=q3(pv["full"]), restr=q3(pv["restr"]), glob=q3(pv["glob"]), p2=q3(pv["p2"]), r0=q3(pv["r0"]),
                    gate=q3(pv["gate"]), gate_drop=q3(pv["gdrop"]), own_drop=q3(pv["own"])),
        model_level_means=dict(full=r(pv["full"].mean()), restr=r(pv["restr"].mean()), glob=r(pv["glob"].mean()),
                               d_rf=r(d_rf.mean()), d_rg=r(d_rg.mean())),
        d_rf=q3(d_rf), d_rg=q3(d_rg), d_fg=q3(d_fg),
        A=r(okA.mean(), 4), B=r(okB.mean(), 4), X=r(okX.mean(), 4), A_ci=ci(bA), B_ci=ci(bB), X_ci=ci(bX),
        n_A=int(okA.sum()), n_B=int(okB.sum()), n_X=int(okX.sum()),
        pairs_ci_rf_below_thr=int((rf_hi <= THR_A).sum()), pairs_ci_rf_above_thr=int((rf_lo > THR_A).sum()),
        pairs_ci_rg_below_0=int((rg_hi < 0).sum()), pairs_ci_rg_above_0=int((rg_lo > 0).sum()),
        full_worse_than_global=int((d_fg >= 0).sum()),
        gt_005=int((d_rf > 0.005).sum()),
        rho_d_rf_log_ess=r(spearman(d_rf, np.log(ess)), 4), rho_rel_loss_log_ess=r(spearman(d_rf / pv["full"], np.log(ess)), 4),
        rho_full_log_ess=r(spearman(pv["full"], np.log(ess)), 4),
        ess=q3(ess), log_ess=q3(np.log(ess)),
        energy={lab: q3(v) for lab, v in en.items()}, mass={lab: q3(v) for lab, v in ma.items()},
        energy_minus_mass={lab: q3(v) for lab, v in em_diff.items()}, energy_over_mass={lab: q3(v) for lab, v in em_ratio.items()},
        pairs_E_gt_M={lab: r((em_diff[lab] > 0).mean(), 4) for lab in TAGS},
        window_level_energy={lab: q3(g.sc(f"{t}.energy").ravel()) for lab, t in TAGS.items()},
        window_level_mass={lab: q3(g.sc(f"{t}.mass").ravel()) for lab, t in TAGS.items()},
        angles_1_128=dict(sinF=q3(sinf), maxang=q3(maxang), windows_maxang_lt30=r((ang_w < 30).mean(), 4)),
        s25={lab: dict(pi_out=q3(v["pi_out"]), overlap=q3(v["overlap"]), relcap=q3(v["relcap"]), relcap_nosink=q3(v["relcap_ns"]),
                       pairs_relcap_ge08=r((v["relcap"] >= 0.8).mean(), 4), pairs_relcap_nosink_ge08=r((v["relcap_ns"] >= 0.8).mean(), 4),
                       fixed_pairs_relcap_ge08=r((v["relcap"][fixed] >= 0.8).mean(), 4),
                       fixed_pairs_relcap_nosink_ge08=r((v["relcap_ns"][fixed] >= 0.8).mean(), 4))
             for lab, v in s25.items()},
        sink=dict(history_mass_pos0_3=q3(sink), anchor_weight_pos0_3=q3(sink_wa), pairs_sink_gt_half=r((sink > 0.5).mean(), 4)),
        spearman_gate_vs_diag=dict(window_level=r(rho_w, 4), window_level_ci=ci(np.asarray(boots)), n_windows=int(np.isfinite(gw).sum()),
                                   window_level_fixed_heads=r(rho_fixed_w, 4), pair_level=r(rho_pair, 4), layer_level=r(rho_layer, 4),
                                   archived_two_heads={"llama": 0.895, "qwen": 0.861}[model]),
        layer_table=layer_table, ess_strata=strata, exceptions=exc, s53_inputs=s53,
        fixed_heads_this_run=dict(A=r(okA[fixed].mean(), 4), B=r(okB[fixed].mean(), 4), X=r(okX[fixed].mean(), 4),
                                  n=int(fixed.sum()), d_rf=q3(d_rf[fixed]), d_rg=q3(d_rg[fixed])),
    )
    # GQA union per KV group (1/128, 1/64)
    gq = {}
    for lab, t in (("1/128", "f0.007812"), ("1/64", "f0.015625")):
        u = g.sc(f"gqa.{t}.union")
        gsz = g.sc(f"gqa.{t}.group_size")
        per_group = defaultdict(list)
        for i, (li, h) in enumerate(g.pairs):
            per_group[(li, h // (geo["hq"] // geo["hkv"]))].append(np.nanmean(u[i]))
        vals = np.array([np.mean(v) for v in per_group.values()])
        gq[lab] = dict(group_size=int(np.nanmax(gsz)), union_over_m=q3(vals), groups=len(vals))
    out["gqa_union"] = gq
    # dev (auxiliary)
    pair_rows = []
    dev = None
    if rows_dev:
        gd = Grid(rows_dev, model)
        pvd = {k: gd.pair_value(gd.err(v)) for k, v in KEYS.items()}
        drf_d, drg_d = pvd["restr"] - pvd["full"], pvd["restr"] - pvd["glob"]
        assert gd.pairs == g.pairs
        dev = dict(windows_per_pair=dict(min=int(gd.count.sum(axis=(1, 2)).min()), max=int(gd.count.sum(axis=(1, 2)).max())),
                   d_rf=q3(drf_d), d_rg=q3(drg_d), A=r((drf_d <= THR_A).mean(), 4), B=r((drg_d < 0).mean(), 4),
                   X=r(((drf_d <= THR_A) & (drg_d < 0)).mean(), 4),
                   rho_test_dev_d_rf=r(spearman(d_rf, drf_d), 4), rho_test_dev_d_rg=r(spearman(d_rg, drg_d), 4),
                   test_fail_also_dev_fail=int((fail & ~((drf_d <= THR_A) & (drg_d < 0))).sum()),
                   spearman_gate_vs_diag_window=r(spearman(gd.err(KEYS["gate"]).ravel(), gd.err(KEYS["full"]).ravel()), 4))
        out["dev"] = dev
    for i, (li, h) in enumerate(g.pairs):
        pr = dict(model=model, layer=int(li), head=int(h), kv=int(h // (geo["hq"] // geo["hkv"])), fixed_head=bool(fixed[i]),
                  n_test_windows=int(g.count[i].sum()), ess_test_p50=r(ess[i], 4),
                  **{f"test.{k}": r(pv[k][i], 8) for k in KEYS},
                  d_rf=r(d_rf[i], 8), d_rg=r(d_rg[i], 8), d_fg=r(d_fg[i], 8),
                  d_rf_ci=[r(rf_lo[i], 8), r(rf_hi[i], 8)], d_rg_ci=[r(rg_lo[i], 8), r(rg_hi[i], 8)],
                  ok_A=bool(okA[i]), ok_B=bool(okB[i]),
                  **{f"E{lab}": r(en[lab][i], 5) for lab in TAGS}, **{f"M{lab}": r(ma[lab][i], 5) for lab in TAGS},
                  **{f"Ew{lab}": r(en_w[lab][i], 5) for lab in TAGS}, **{f"Mw{lab}": r(ma_w[lab][i], 5) for lab in TAGS},
                  sinF128=r(sinf[i], 5), maxang128=r(maxang[i], 3),
                  **{f"s25.{lab}.{k}": r(v[k][i], 5) for lab, v in s25.items() for k in v},
                  sink_pi=r(sink[i], 5), sink_wa=r(sink_wa[i], 5))
        if dev is not None:
            pr.update(dev_d_rf=r(drf_d[i], 8), dev_d_rg=r(drg_d[i], 8), n_dev_windows=int(gd.count[i].sum()))
        pair_rows.append(pr)
    return out, pair_rows, (okA, okB, okX, b_rf, b_rg)


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for row in rows:
        s += "| " + " | ".join("" if v is None else str(v) for v in row) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod", default=str(REPO / "results/round1/S36/pod_out"))
    ap.add_argument("--out", default=str(REPO / "results/round1/S36"))
    ap.add_argument("--models", default="llama,qwen")
    a = ap.parse_args()
    out = Path(a.out)
    models = a.models.split(",")
    agg = dict(step="S36", prereg=dict(file="results/round1/S36/prereg.json",
                                       sha256=sha256(REPO / "results/round1/S36/prereg.json")),
               definitions=dict(pair_level="window err_mean -> cluster mean -> task-equal (S12)", split="test items 4-7 (20 clusters)",
                                d_rf="restricted_f128 - full (local.r8.exactexp)", d_rg="restricted_f128 - global",
                                A="share d_rf <= .003", B="share d_rg < 0", X="share of both",
                                bootstrap=f"clusters within task, {REPS} resamples, seed {SEED}",
                                tolerance_b=f"max({TOL_ABS}, {TOL_REL} rel)"),
               checks={}, models={})
    boot = {}
    allpairs = {}
    for model in models:
        rows = load_model_rows(a.pod, model)
        d = out / "allhead" / model
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "summary.jsonl", "w") as fh:
            for x in rows:
                fh.write(json.dumps(x, separators=(",", ":"), sort_keys=True) + "\n")
        rt = [x for x in rows if x["split"] == "test"]
        rd = [x for x in rows if x["split"] == "dev"]
        res, prs, bt = model_analysis(model, rt, rd)
        agg["models"][model] = res
        boot[model] = bt
        allpairs[model] = prs
        with open(d / "pairs.jsonl", "w") as fh:
            for x in prs:
                fh.write(json.dumps(x, separators=(",", ":")) + "\n")
        # checks
        cc = json.loads((Path(a.pod) / model / "check_c.json").read_text())
        dones = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(Path(a.pod) / model / "rows" / "*.done.json")))]
        agg["checks"][model] = dict(
            b=check_b(a.pod, model),
            c=dict(max_angle_deg=r(cc["max_angle_deg"], 6), pass_=cc["pass_"], pairs=len(cc["pairs"])),
            coverage=dict(pairs=res["pairs"], expected=res["expected_pairs"], test_windows_per_pair=res["windows_per_pair_test"],
                          dev_windows_per_pair=(res.get("dev") or {}).get("windows_per_pair"),
                          pass_=bool(res["pairs"] == res["expected_pairs"] and res["windows_per_pair_test"]["min"] == 40
                                     and res["windows_per_pair_test"]["max"] == 40)),
            verify=dict(sequences=len(dones), max_verify_rel_err=r(max(x["max_verify_rel_err"] for x in dones), 8)),
        )
    fpc = check_fingerprints(a.pod, models)
    for model in models:
        agg["checks"][model]["a"] = fpc[model]
    # pooled decision (prereg)
    okA = np.concatenate([boot[m][0] for m in models])
    okB = np.concatenate([boot[m][1] for m in models])
    okX = np.concatenate([boot[m][2] for m in models])
    b_rf = np.concatenate([boot[m][3] for m in models])
    b_rg = np.concatenate([boot[m][4] for m in models])
    A, B, X = okA.mean(), okB.mean(), okX.mean()
    per_model_cat = {m: category(agg["models"][m]["A"], agg["models"][m]["B"]) for m in models}
    order = {"all_heads": 2, "most_heads": 1, "narrow": 0}
    cat = category(A, B)
    agg["decision"] = dict(
        pooled=dict(pairs=int(okA.size), A=r(A, 4), B=r(B, 4), X=r(X, 4),
                    A_ci=ci((b_rf <= THR_A).mean(axis=0)), B_ci=ci((b_rg < 0).mean(axis=0)),
                    X_ci=ci(((b_rf <= THR_A) & (b_rg < 0)).mean(axis=0))),
        category=cat, literal_category=literal_category(A, B), per_model_category=per_model_cat,
        model_below_pool=[m for m in models if order[per_model_cat[m]] < order[cat]],
        rule="prereg decision_rule_(3): min(A,B) >= .80 -> all_heads; [.50,.80) -> most_heads; < .50 -> narrow")
    agg["checks"]["pass"] = bool(all(agg["checks"][m]["a"]["pass_"] and all(v["pass_"] for v in agg["checks"][m]["b"].values())
                                     and agg["checks"][m]["c"]["pass_"] and agg["checks"][m]["coverage"]["pass_"] for m in models))
    (out / "aggregate.json").write_text(json.dumps(agg, indent=1, sort_keys=True) + "\n")
    write_md(agg, models, out / "aggregate.md")
    print(json.dumps(dict(decision=agg["decision"], checks_pass=agg["checks"]["pass"]), indent=1))


def write_md(agg, models, path):
    s = "# S36 all-head audit: aggregate\n\n"
    s += f"prereg sha256 `{agg['prereg']['sha256']}`; test split (items 4-7), S12 pair weighting; bootstrap {REPS}x seed {SEED}.\n\n"
    d = agg["decision"]
    s += "## Decision (prereg rule (3))\n\n"
    s += md_table(["", "pairs", "A (d_rf<=.003)", "B (d_rg<0)", "X (both)", "category"],
                  [["pooled", d["pooled"]["pairs"], f"{d['pooled']['A']} {d['pooled']['A_ci']}", f"{d['pooled']['B']} {d['pooled']['B_ci']}",
                    f"{d['pooled']['X']} {d['pooled']['X_ci']}", d["category"]]] +
                  [[NAME[m], agg["models"][m]["pairs"], f"{agg['models'][m]['A']} {agg['models'][m]['A_ci']}",
                    f"{agg['models'][m]['B']} {agg['models'][m]['B_ci']}", f"{agg['models'][m]['X']} {agg['models'][m]['X_ci']}",
                    d["per_model_category"][m]] for m in models])
    s += f"\nliteral reading of the spec text: {d['literal_category']}; models below the pooled category: {d['model_below_pool']}\n\n"
    s += "## Checks\n\n"
    rows = []
    for m in models:
        c = agg["checks"][m]
        b = c["b"]
        rows.append([NAME[m], f"{c['a']['equal']}/{c['a']['fingerprints_compared']} bit-equal",
                     "; ".join(f"{k}: new {v['new_analyser_share']}, archived code {v['archived_code_share']} ({v['windows']} windows)" for k, v in b.items()),
                     f"{c['c']['max_angle_deg']} deg", f"{c['coverage']['pairs']}/{c['coverage']['expected']}, test {c['coverage']['test_windows_per_pair']}, dev {c['coverage']['dev_windows_per_pair']}",
                     c["verify"]["max_verify_rel_err"]])
    s += md_table(["model", "(a) Q/K/V", "(b) share of windows within max(1e-4,1%)", "(c) max angle", "(2) coverage", "max verify err"], rows)
    s += f"\nall checks pass: {agg['checks']['pass']}\n\n"
    for m in models:
        x = agg["models"][m]
        s += f"## {NAME[m]}\n\n"
        s += md_table(["quantity", "p10", "p50", "p90", "min", "max"],
                      [[k, x[k]["p10"], x[k]["p50"], x[k]["p90"], x[k]["min"], x[k]["max"]] for k in ("d_rf", "d_rg", "d_fg")] +
                      [[f"level {k}", v["p10"], v["p50"], v["p90"], v["min"], v["max"]] for k, v in x["levels"].items()] +
                      [[f"E {lab}", v["p10"], v["p50"], v["p90"], v["min"], v["max"]] for lab, v in x["energy"].items()] +
                      [[f"M {lab}", v["p10"], v["p50"], v["p90"], v["min"], v["max"]] for lab, v in x["mass"].items()] +
                      [[f"E-M {lab}", v["p10"], v["p50"], v["p90"], v["min"], v["max"]] for lab, v in x["energy_minus_mass"].items()] +
                      [["ESS (test, pair median)", x["ess"]["p10"], x["ess"]["p50"], x["ess"]["p90"], x["ess"]["min"], x["ess"]["max"]],
                       ["sinF 1/128", *[x["angles_1_128"]["sinF"][k] for k in ("p10", "p50", "p90", "min", "max")]],
                       ["max angle 1/128", *[x["angles_1_128"]["maxang"][k] for k in ("p10", "p50", "p90", "min", "max")]],
                       ["sink mass (pos 0-3)", *[x["sink"]["history_mass_pos0_3"][k] for k in ("p10", "p50", "p90", "min", "max")]]] +
                      [[f"relcap {lab}", *[v["relcap"][k] for k in ("p10", "p50", "p90", "min", "max")]] for lab, v in x["s25"].items()] +
                      [[f"relcap no-sink {lab}", *[v["relcap_nosink"][k] for k in ("p10", "p50", "p90", "min", "max")]] for lab, v in x["s25"].items()])
        sp = x["spearman_gate_vs_diag"]
        s += (f"\nA={x['A']} B={x['B']} X={x['X']}; pairs >.005: {x['gt_005']}; full worse than global: {x['full_worse_than_global']}; "
              f"rho(d_rf, log ESS)={x['rho_d_rf_log_ess']}, rho(d_rf/full, log ESS)={x['rho_rel_loss_log_ess']}; "
              f"Spearman gate vs diagnostic: windows {sp['window_level']} {sp['window_level_ci']} (n={sp['n_windows']}; fixed heads "
              f"{sp['window_level_fixed_heads']}; archived {sp['archived_two_heads']}), pairs {sp['pair_level']}, layers {sp['layer_level']}.\n")
        s += f"pairs with E>M: {x['pairs_E_gt_M']}; relcap>=.8 share: " + \
             ", ".join(f"{lab}: all {v['pairs_relcap_ge08']} / fixed {v['fixed_pairs_relcap_ge08']} (no sink: {v['pairs_relcap_nosink_ge08']} / {v['fixed_pairs_relcap_nosink_ge08']})" for lab, v in x["s25"].items()) + "\n\n"
        s += "ESS strata\n\n" + md_table(["ESS", "n", "A", "B", "X", "d_rf p50", "full p50", "gate p50"],
                                         [[t["ess"], t["n"], t["A"], t["B"], t["X"], t["d_rf_p50"], t["full_p50"], t["gate_p50"]] for t in x["ess_strata"]])
        s += "\nPer layer\n\n" + md_table(["layer", "ESS p50", "d_rf p50", "d_rf max", "d_rg p50", "A", "B", "X", "E128", "M128", "full", "gate", "sink", "relcap128"],
                                          [[t["layer"], t["ess_p50"], t["d_rf_p50"], t["d_rf_max"], t["d_rg_p50"], t["A"], t["B"], t["X"],
                                            t["E128_p50"], t["M128_p50"], t["full_p50"], t["gate_p50"], t["sink_p50"], t["relcap128_p50"]] for t in x["layer_table"]])
        e = x["exceptions"]
        s += (f"\nExceptions: {e['n_fail']} pairs fail A or B (A: {e['n_fail_A']}, B: {e['n_fail_B']}); ESS of failing pairs "
              f"p25/p50/p75 {e['ess_fail']['p25'] if e['ess_fail'] else None}/{e['ess_fail']['p50'] if e['ess_fail'] else None}/"
              f"{e['ess_fail']['p75'] if e['ess_fail'] else None} vs passing {e['ess_pass']['p25']}/{e['ess_pass']['p50']}/{e['ess_pass']['p75']}; "
              f"layers with >=50% failing pairs: {e['layers_fail_ge_50pct']}\n\n")
        s53 = x["s53_inputs"]
        s += "S53 inputs (all heads vs the two fixed heads of this run)\n\n" + md_table(
            ["quantity", "all", "fixed", "fixed CI", "all CI"],
            [["A", s53["A_all"], s53["A_fixed"], s53["A_fixed_ci"], x["A_ci"]], ["B", s53["B_all"], s53["B_fixed"], s53["B_fixed_ci"], x["B_ci"]],
             ["median d_rf", s53["median_d_rf"]["all"], s53["median_d_rf"]["fixed"], s53["median_d_rf"]["fixed_ci"], s53["median_d_rf"]["all_ci"]],
             ["median d_rg", s53["median_d_rg"]["all"], s53["median_d_rg"]["fixed"], s53["median_d_rg"]["fixed_ci"], s53["median_d_rg"]["all_ci"]],
             ["median E 1/128 (weighted)", s53["median_E128_weighted"]["all"], s53["median_E128_weighted"]["fixed"], s53["median_E128_weighted"]["fixed_ci"], s53["median_E128_weighted"]["all_ci"]],
             ["median M 1/128 (weighted)", s53["median_M128_weighted"]["all"], s53["median_M128_weighted"]["fixed"], s53["median_M128_weighted"]["fixed_ci"], s53["median_M128_weighted"]["all_ci"]]])
        if "dev" in x:
            dv = x["dev"]
            s += (f"\nDev (items 0-3, auxiliary): A={dv['A']} B={dv['B']} X={dv['X']}; rho(test d_rf, dev d_rf)={dv['rho_test_dev_d_rf']}; "
                  f"rho(test d_rg, dev d_rg)={dv['rho_test_dev_d_rg']}; Spearman gate vs diagnostic (dev windows) {dv['spearman_gate_vs_diag_window']}\n")
        s += f"\nGQA union / m: " + ", ".join(f"{lab}: group size {v['group_size']}, p50 {v['union_over_m']['p50']}, p90 {v['union_over_m']['p90']}" for lab, v in x["gqa_union"].items()) + "\n\n"
    path.write_text(s)


if __name__ == "__main__":
    main()
