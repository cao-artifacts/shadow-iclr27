"""Aggregate the S22 b6_subspace sweep into results/round1/S22/aggregate.{json,md}.

    source code/env.sh
    python3 code/round1/S22/aggregate.py [--root results/round1/S22/b6_subspace] [--out results/round1/S22]

Reads <root>/{dev,test}/{llama,qwen}/summary.jsonl and the per-window npz (per-row TV vectors and errors),
results/round1/S22/prereg.json (copied verbatim into aggregate.json["prereg"] after its sha256 is checked against
prereg_registration.json), and the archived results/b2, results/b4_test, results/b0 (dev) and results/round1/S20/b0_test
for the reproduction checks. Cluster statistics use capagg (b4 convention: task:seq clusters, task-equal weights,
2000-replicate bootstrap within task, seed 202609102). The decision rules are those of prereg.json; every decision is
written to aggregate.json["decisions"] with the numbers it rests on.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(REPO / "code" / "anchor"), str(REPO / "code" / "anchor" / "diag")]
import capagg  # noqa: E402

MODELS = ("llama", "qwen")
SPLITS = ("dev", "test")
FRACS = (1 / 128, 1 / 64, 1 / 16)
TAGS = tuple(f"f{f:.6f}" for f in FRACS)
FNAME = {"f0.007812": "1/128", "f0.015625": "1/64", "f0.062500": "1/16"}
DEC = "f0.007812"
RANKS = (1, 2, 4, 8, 16)
CTRL = ("tail", "unif", "next", "pas", "lev", "geo", "mm")
SEEDED = {"unif": 3, "pas": 3, "mm": 3}
EXTRA_SEEDS = (20260911, 20260912, 20260913, 20260914, 20260915)
TASKS = ("fwe", "niah", "vt", "lb_hotpotqa", "lb_2wikimqa")


# ------------------------------------------------------------------ loading
def load_rows(root, split, model):
    path = Path(root) / split / model / "summary.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in open(path)]
    seen = {}
    for r in rows:
        seen[(r["unit"], r["window"])] = r
    return list(seen.values())


def load_npz(root, split, model, rows, keys):
    """Per-row arrays for the given npz keys, in row order: {key: list of arrays}."""
    out = {k: [] for k in keys}
    for r in rows:
        z = np.load(Path(root) / split / model / f"{r['unit']}.{r['window']}.npz")
        for k in keys:
            out[k].append(z[k] if k in z.files else None)
    return out


# ------------------------------------------------------------------ statistics
def rnd(x, k=6):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [rnd(v, k) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return round(float(x), k)


def cstat(rows, fn):
    """Cluster mean (b4 convention) and 95% cluster-bootstrap CI of the per-window value fn(row)."""
    per = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None and math.isfinite(v):
            per[r["cluster"]].append(v)
    if not per:
        return None
    st = capagg.cluster_bootstrap({c: float(np.mean(v)) for c, v in per.items()})
    return dict(est=rnd(st["estimate"]), ci=rnd(st["ci95"]) if st["ci95"] else None, clusters=st["clusters"],
                n=sum(len(v) for v in per.values()))


def ci_contains0(st):
    return st["ci"] is None or (st["ci"][0] <= 0 <= st["ci"][1])


def qs(vals, probs=(0.1, 0.5, 0.9)):
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return {f"q{int(round(p * 100))}": rnd(float(np.quantile(v, p))) for p in probs}


def frac(vals, pred):
    v = [x for x in vals if x is not None]
    return rnd(sum(1 for x in v if pred(x)) / len(v)) if v else None


def med(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    return rnd(float(np.median(v))) if v else None


def seedmean(r, fmt, field="scalars", n=3):
    src = r[field]
    vals = [src[fmt.format(s)] for s in range(n)]
    return float(np.mean(vals))


def err(r, key):
    return r["err_mean"][key]


def ctrl_err(r, tag, c):
    if c in SEEDED:
        return float(np.mean([r["err_mean"][f"{tag}.c.{c}{s}.r8"] for s in range(SEEDED[c])]))
    return r["err_mean"][f"{tag}.c.{c}.r8"]


def ctrl_scal(r, tag, c, what):
    if c in SEEDED:
        return float(np.mean([r["scalars"][f"{tag}.c.{c}{s}.{what}"] for s in range(SEEDED[c])]))
    return r["scalars"][f"{tag}.c.{c}.{what}"]


# ------------------------------------------------------------------ blocks
def block_repro(root, rows):
    """Acceptance (1): per-window differences against the archived sweeps."""
    out = {}
    specs = {
        "dev": ("results/b2", "{m}/summary.jsonl",
                [("err", "local.r8.exactexp", "local8_full", "J"), ("err", "global.r8.exactexp", "global8", None),
                 ("err", "anchor_only.r0", "anchor_only", None)]
                + [("err", f"{t}.restricted.r8", f"{t}.local8_restricted", t) for t in TAGS]
                + [("scal", f"{t}.r8.E", f"{t}.top8_energy_from_topm", "J") for t in TAGS]
                + [("scal", f"{t}.T32", f"{t}.anchor_tail_mass", None) for t in TAGS]),
        "test": ("results/b4_test", "{m}/summary.jsonl",
                 [("err", "local.r8.exactexp", "local.r8.exactexp", "J"), ("err", "global.r8.exactexp", "global.r8.exactexp", None),
                  ("err", "random.r8.exactexp", "random.r8.exactexp", None), ("err", "anchor_only.r0", "anchor_only.r0", None),
                  ("err", "f0.007812.restricted.r8", "local.r8.exactexp.restricted_f128", "f0.007812")]
                 + [("scal", f"{t}.T32", f"{t}.tail_mass", None) for t in TAGS]),
    }
    extra = {
        "dev": ("results/b0", "{m}/summary_shard*.jsonl"),
        "test": ("results/round1/S20/b0_test", "{m}/summary_shard*.jsonl"),
    }
    extra_keys = [f"local.r{r}.exactexp" for r in (1, 2, 4, 16)] + [f"random.r{r}.{k}" for r in (1, 8) for k in ("exactexp", "p2")]
    for split in SPLITS:
        ref_root, pattern, keys = specs[split]
        res_split = {}
        for model in MODELS:
            new = rows[split][model]
            if not new:
                continue
            ref = {}
            for path in glob.glob(str(REPO / ref_root / pattern.format(m=model))):
                for line in open(path):
                    o = json.loads(line)
                    ref[(o["unit"], o["window"])] = o
            per_window, exceed, missing = [], [], 0
            key_max = defaultdict(float)
            for r in new:
                o = ref.get((r["unit"], r["window"]))
                if o is None:
                    missing += 1
                    continue
                worst, worst_key, gapped = 0.0, None, True
                over = []
                for kind, mine, theirs, gapref in keys:
                    a = r["err_mean"][mine] if kind == "err" else r["scalars"][mine]
                    b = o["err_mean"][theirs] if kind == "err" else o["scalars"][theirs]
                    dlt = abs(a - b)
                    key_max[mine] = max(key_max[mine], dlt)
                    if dlt > worst:
                        worst, worst_key = dlt, mine
                    if dlt > 1e-5:
                        gap = (r["scalars"]["J_gap8_rel"] if gapref == "J" else
                               None if gapref is None else _gap_h(r, gapref))
                        over.append(dict(key=mine, diff=dlt, gap8_rel=gap))
                        if gap is None or gap >= 1e-3:
                            gapped = False
                per_window.append(worst)
                if over:
                    exceed.append(dict(unit=r["unit"], window=r["window"], max_diff=worst, worst_key=worst_key,
                                       keys=over, allowed_by_gap=gapped))
            n = len(per_window)
            le5 = sum(1 for x in per_window if x <= 1e-5)
            allowed = sum(1 for e in exceed if e["allowed_by_gap"])
            # extra comparison with the b0 sweep (h2lab, same float32 path)
            ref0 = {}
            for path in glob.glob(str(REPO / extra[split][0] / extra[split][1].format(m=model))):
                for line in open(path):
                    o = json.loads(line)
                    if o["model"] == model:
                        ref0[(o["unit"], o["window"])] = o
            ex_max = defaultdict(float)
            ex_n = 0
            for r in new:
                o = ref0.get((r["unit"], r["window"]))
                if o is None:
                    continue
                ex_n += 1
                for k in extra_keys:
                    ex_max[k] = max(ex_max[k], abs(r["err_mean"][k] - o["err_mean"][k]))
            res_split[model] = dict(
                ref=ref_root, windows=n, missing_in_ref=missing, max_abs=rnd(max(per_window), 9) if n else None,
                all_le_1e4=all(x <= 1e-4 for x in per_window), le_1e5=le5, frac_le_1e5=rnd(le5 / n) if n else None,
                exceed_1e5=len(exceed), exceed_allowed_by_gap=allowed,
                frac_le_1e5_or_gap_allowed=rnd((le5 + allowed) / n) if n else None,
                per_key_max={k: rnd(v, 9) for k, v in sorted(key_max.items())},
                exceed_windows=[dict(e, max_diff=rnd(e["max_diff"], 9),
                                     keys=[dict(k, diff=rnd(k["diff"], 9), gap8_rel=rnd(k["gap8_rel"], 9)) for k in e["keys"]])
                                for e in sorted(exceed, key=lambda e: -e["max_diff"])[:40]],
                extra_b0=dict(ref=extra[split][0], windows=ex_n, per_key_max={k: rnd(v, 9) for k, v in ex_max.items()}))
        out[split] = res_split
    # headline reproductions
    head = {}
    for model in MODELS:
        t = rows["test"][model]
        d = rows["dev"][model]
        if t:
            st = cstat(t, lambda r: err(r, "f0.007812.restricted.r8"))
            head[f"{model}.test.restricted_f128.cluster_mean"] = f"{st['est']:.4f}"
            head[f"{model}.test.restricted_f128.ci95"] = [f"{x:.4f}" for x in st["ci"]] if st["ci"] else None
        if d:
            head[f"{model}.dev.energy_share_f128.median"] = f"{np.median([r['scalars']['f0.007812.r8.E'] for r in d]):.3f}"
    expected = {"llama.test.restricted_f128.cluster_mean": "0.0223", "qwen.test.restricted_f128.cluster_mean": "0.0289",
                "llama.dev.energy_share_f128.median": "0.699", "qwen.dev.energy_share_f128.median": "0.723"}
    out["headline"] = dict(values=head, expected=expected,
                           all_match=all(head.get(k) == v for k, v in expected.items()))
    return out


def _gap_h(r, tag):
    ev = r["scalars"][f"{tag}.JH_eig"]
    return (ev[7] - ev[8]) / ev[7] if ev[7] > 0 else 0.0


def dk_bounds(r, tag):
    s = r["scalars"]
    lam = s["J_eig"]
    gap = lam[7] - lam[8]
    eta = s[f"{tag}.eta"]
    yws = 2 * min(math.sqrt(8) * eta, s[f"{tag}.JO_fro"]) / gap if gap > 0 else float("inf")
    return dict(yws=yws, eta_gap=eta / gap if gap > 0 else float("inf"))


def block_angles(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                g = lambda k: [r["scalars"][f"{tag}.{k}"] for r in rs]  # noqa: E731
                cos = np.asarray([r["scalars"][f"{tag}.r8.cos"] for r in rs])
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    windows=len(rs),
                    frac_maxang_lt30=frac(g("r8.maxang"), lambda x: x < 30),
                    maxang=qs(g("r8.maxang")), sinF=qs(g("r8.sinF")), sin2=qs(g("r8.sin2")),
                    PmPH_2=qs(g("r8.PmPH_2")), PmPH_F=qs(g("r8.PmPH_F")),
                    capture=qs(g("r8.cap")), energy_share=qs(g("r8.E")), mass_share=qs(g("M")),
                    frac_E_lt_M=frac([r["scalars"][f"{tag}.r8.E"] - r["scalars"][f"{tag}.M"] for r in rs], lambda x: x < 0),
                    gap8_rel=qs([r["scalars"]["J_gap8_rel"] for r in rs]),
                    frac_gap8_rel_lt_1e3=frac([r["scalars"]["J_gap8_rel"] for r in rs], lambda x: x < 1e-3),
                    median_cos_by_index=[rnd(x) for x in np.median(cos, axis=0)],
                    contain12_maxang=qs(g("contain12.maxang")),
                    frac_contain12_lt30=frac(g("contain12.maxang"), lambda x: x < 30),
                    capture_cluster=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.cap"]),
                    sinF_cluster=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.sinF"]))
    return out


def block_dk(rows):
    out = {}
    viol = 0
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                b = [dk_bounds(r, tag) for r in rs]
                s = lambda k: [r["scalars"][f"{tag}.{k}"] for r in rs]  # noqa: E731
                deficit = [1 - r["scalars"][f"{tag}.r8.cap"] for r in rs]
                for r in rs:
                    sc = r["scalars"]
                    cap, kd, kf = sc[f"{tag}.r8.cap"], 1 - sc[f"{tag}.kyfan8_data"], 1 - sc[f"{tag}.kyfan8"]
                    if not (cap >= kd - 1e-10 and kd >= kf - 1e-10):
                        viol += 1
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    frac_yws_nonvacuous=frac([x["yws"] for x in b], lambda x: x < math.sqrt(8)),
                    frac_eta_over_gap_lt1=frac([x["eta_gap"] for x in b], lambda x: x < 1),
                    frac_2eta_over_gap_lt1=frac([x["eta_gap"] for x in b], lambda x: 2 * x < 1),
                    yws_bound=qs([x["yws"] for x in b]), eta_over_gap=qs([x["eta_gap"] for x in b]),
                    kyfan_gapfree_bound=qs(s("kyfan8")), kyfan_data_bound=qs(s("kyfan8_data")),
                    capture_deficit=qs(deficit),
                    eta_over_trJ=qs([r["scalars"][f"{tag}.eta"] / r["scalars"]["J_trace"] for r in rs]),
                    trJO_over_top8=qs([r["scalars"][f"{tag}.JO_tr"] / sum(r["scalars"]["J_eig"][:8]) for r in rs]))
    out["check_capture_ge_data_bound_ge_kyfan_violations"] = viol
    return out


def block_controls(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                lev = {}
                lev["restricted"] = cstat(rs, lambda r: err(r, f"{tag}.restricted.r8"))
                lev["local"] = cstat(rs, lambda r: err(r, "local.r8.exactexp"))
                lev["global"] = cstat(rs, lambda r: err(r, "global.r8.exactexp"))
                lev["anchor_only"] = cstat(rs, lambda r: err(r, "anchor_only.r0"))
                lev["self"] = cstat(rs, lambda r: err(r, f"{tag}.self.r8"))
                for c in CTRL:
                    lev[c] = cstat(rs, lambda r, c=c: ctrl_err(r, tag, c))
                paired = {c: cstat(rs, lambda r, c=c: ctrl_err(r, tag, c) - err(r, f"{tag}.restricted.r8")) for c in CTRL}
                paired["local"] = cstat(rs, lambda r: err(r, "local.r8.exactexp") - err(r, f"{tag}.restricted.r8"))
                paired["global"] = cstat(rs, lambda r: err(r, "global.r8.exactexp") - err(r, f"{tag}.restricted.r8"))
                geo = {}
                for c in CTRL:
                    geo[c] = dict(E=med([ctrl_scal(r, tag, c, "E") for r in rs]), M=med([ctrl_scal(r, tag, c, "M") for r in rs]),
                                  cap=med([ctrl_scal(r, tag, c, "cap") for r in rs]),
                                  sinF=med([ctrl_scal(r, tag, c, "sinF") for r in rs]),
                                  maxang=med([ctrl_scal(r, tag, c, "maxang") for r in rs]),
                                  frac_maxang_lt30=frac([ctrl_scal(r, tag, c, "maxang") for r in rs], lambda x: x < 30),
                                  size_over_m=med([ctrl_scal(r, tag, c, "size") / r["scalars"][f"{tag}.m"] for r in rs]),
                                  overlap_over_m=med([ctrl_scal(r, tag, c, "overlap") / r["scalars"][f"{tag}.m"] for r in rs]))
                geo["restricted"] = dict(E=med([r["scalars"][f"{tag}.r8.E"] for r in rs]), M=med([r["scalars"][f"{tag}.M"] for r in rs]),
                                         cap=med([r["scalars"][f"{tag}.r8.cap"] for r in rs]),
                                         sinF=med([r["scalars"][f"{tag}.r8.sinF"] for r in rs]),
                                         maxang=med([r["scalars"][f"{tag}.r8.maxang"] for r in rs]),
                                         frac_maxang_lt30=frac([r["scalars"][f"{tag}.r8.maxang"] for r in rs], lambda x: x < 30))
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(levels=lev, paired_minus_restricted=paired, geometry_medians=geo,
                                                            sinF_paired_minus_restricted={c: cstat(rs, lambda r, c=c: ctrl_scal(r, tag, c, "sinF") - r["scalars"][f"{tag}.r8.sinF"]) for c in CTRL},
                                                            capture_paired_minus_restricted={c: cstat(rs, lambda r, c=c: ctrl_scal(r, tag, c, "cap") - r["scalars"][f"{tag}.r8.cap"]) for c in CTRL})
    return out


def block_self(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    self=cstat(rs, lambda r: err(r, f"{tag}.self.r8")),
                    self_minus_local=cstat(rs, lambda r: err(r, f"{tag}.self.r8") - err(r, "local.r8.exactexp")),
                    self_minus_restricted=cstat(rs, lambda r: err(r, f"{tag}.self.r8") - err(r, f"{tag}.restricted.r8")),
                    global_minus_self=cstat(rs, lambda r: err(r, "global.r8.exactexp") - err(r, f"{tag}.self.r8")),
                    global_minus_restricted=cstat(rs, lambda r: err(r, "global.r8.exactexp") - err(r, f"{tag}.restricted.r8")),
                    energy_share_self=qs([r["scalars"][f"{tag}.self.E"] for r in rs]),
                    energy_share_fullcentre=qs([r["scalars"][f"{tag}.r8.E"] for r in rs]),
                    capture_self=qs([r["scalars"][f"{tag}.self.cap"] for r in rs]),
                    maxang_self=qs([r["scalars"][f"{tag}.self.maxang"] for r in rs]),
                    frac_self_maxang_lt30=frac([r["scalars"][f"{tag}.self.maxang"] for r in rs], lambda x: x < 30),
                    sinF_self=qs([r["scalars"][f"{tag}.self.sinF"] for r in rs]),
                    identity_resid_max=rnd(max(r["scalars"][f"{tag}.self.identity_resid"] for r in rs), 12))
    return out


TV_KEYS = (["tv.local.r8~dense", "tv.anchor_only.r0~local.r8", "tv.anchor_only.r0~dense", "tv.global.r8~local.r8",
            "tv.global.r8~dense", "tv.random.r8~local.r8", "tv.random.r8~dense"]
           + [f"tv.{t}.{b}~{ref}" for t in TAGS for b in ("restricted.r8", "self.r8", "c.tail.r8") for ref in ("local.r8", "dense")]
           + [f"tv.{t}.c.{c}.r8~local.r8" for t in TAGS for c in ("unif0", "unif1", "unif2", "next", "pas0", "pas1", "pas2",
                                                                   "lev", "geo", "mm0", "mm1", "mm2")])


def block_tv(root, rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            arr = load_npz(root, split, model, rs, ["vec." + k for k in TV_KEYS])
            res = {}
            for k in TV_KEYS:
                vals = arr["vec." + k]
                pooled = np.concatenate([v for v in vals if v is not None])
                res[k] = dict(rows=int(pooled.size), median=rnd(float(np.quantile(pooled, 0.5))),
                              p90=rnd(float(np.quantile(pooled, 0.9))), mean=rnd(float(pooled.mean())),
                              p99=rnd(float(np.quantile(pooled, 0.99))))
            for tag in TAGS:
                # seed-averaged controls: pool the per-seed rows
                for c, n in SEEDED.items():
                    pooled = np.concatenate([v for s in range(n) for v in arr[f"vec.tv.{tag}.c.{c}{s}.r8~local.r8"]])
                    res[f"tv.{tag}.c.{c}*.r8~local.r8"] = dict(rows=int(pooled.size), median=rnd(float(np.quantile(pooled, 0.5))),
                                                               p90=rnd(float(np.quantile(pooled, 0.9))), mean=rnd(float(pooled.mean())))
            res["window_mean_cluster.restricted_f128~local"] = cstat(rs, lambda r: r["vec_mean"]["tv.f0.007812.restricted.r8~local.r8"])
            out[f"{split}.{model}"] = res
    return out


def block_rsweep(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            res = {}
            for r_ in RANKS:
                res[f"local.r{r_}"] = cstat(rs, lambda r, r_=r_: err(r, f"local.r{r_}.exactexp"))
                for tag in TAGS:
                    rsel = [r for r in rs if not (r_ == 16 and r["scalars"][f"{tag}.m"] < 16)]
                    g = lambda k: [r["scalars"][f"{tag}.r{r_}.{k}"] for r in rsel]  # noqa: E731
                    res[f"{FNAME[tag]}.r{r_}"] = dict(
                        windows=len(rsel), excluded_m_lt_16=len(rs) - len(rsel),
                        error=cstat(rsel, lambda r: err(r, f"{tag}.restricted.r{r_}")),
                        minus_local=cstat(rsel, lambda r: err(r, f"{tag}.restricted.r{r_}") - err(r, f"local.r{r_}.exactexp")),
                        maxang=qs(g("maxang")), sinF=qs(g("sinF")), sin2=qs(g("sin2")), capture=qs(g("cap")),
                        energy_share=qs(g("E")), frac_maxang_lt30=frac(g("maxang"), lambda x: x < 30))
            out[f"{split}.{model}"] = res
    return out


def block_leverage(rows):
    out = {}
    bad = 0
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                bad += sum(1 for r in rs if r["scalars"][f"{tag}.lev_check_ok"] != 1)
                ratio = [r["scalars"][f"{tag}.r8.E"] / r["scalars"][f"{tag}.c.lev.E"] for r in rs]
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    E_top_over_E_lev_cluster=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.E"] / r["scalars"][f"{tag}.c.lev.E"]),
                    E_top_over_E_lev=qs(ratio), frac_ratio_ge_09=frac(ratio, lambda x: x >= 0.9),
                    E_lev=qs([r["scalars"][f"{tag}.c.lev.E"] for r in rs]), E_top=qs([r["scalars"][f"{tag}.r8.E"] for r in rs]),
                    E_geo=qs([r["scalars"][f"{tag}.c.geo.E"] for r in rs]),
                    lev_overlap_with_H_over_m=qs([r["scalars"][f"{tag}.c.lev.overlap"] / r["scalars"][f"{tag}.m"] for r in rs]),
                    lev_mass_share=qs([r["scalars"][f"{tag}.c.lev.M"] for r in rs]),
                    lev_minus_restricted_err=cstat(rs, lambda r: ctrl_err(r, tag, "lev") - err(r, f"{tag}.restricted.r8")))
    out["acceptance7_violations"] = bad
    return out


def block_mass_matched(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    size_over_m=qs([ctrl_scal(r, tag, "mm", "size") / r["scalars"][f"{tag}.m"] for r in rs]),
                    overlap_over_m=qs([ctrl_scal(r, tag, "mm", "overlap") / r["scalars"][f"{tag}.m"] for r in rs]),
                    overlap_over_size=qs([float(np.mean([r["scalars"][f"{tag}.c.mm{s}.overlap"] / r["scalars"][f"{tag}.c.mm{s}.size"] for s in range(3)])) for r in rs]),
                    E=qs([ctrl_scal(r, tag, "mm", "E") for r in rs]), E_top=qs([r["scalars"][f"{tag}.r8.E"] for r in rs]),
                    mass=qs([ctrl_scal(r, tag, "mm", "M") for r in rs]),
                    err=cstat(rs, lambda r: ctrl_err(r, tag, "mm")),
                    err_minus_restricted=cstat(rs, lambda r: ctrl_err(r, tag, "mm") - err(r, f"{tag}.restricted.r8")),
                    sinF_minus_restricted=cstat(rs, lambda r: ctrl_scal(r, tag, "mm", "sinF") - r["scalars"][f"{tag}.r8.sinF"]),
                    windows_T_ge_half=sum(1 for r in rs if r["scalars"][f"{tag}.T"] >= 0.5), windows=len(rs))
    return out


def block_shuffle(rows):
    out = {}
    neq = 0
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                neq += sum(1 for r in rs for s in range(3) if r["scalars"][f"{tag}.shuf.M_equal{s}"] != 1)
                obs = lambda r: r["scalars"][f"{tag}.shuf.E_obs"] / r["scalars"][f"{tag}.shuf.M_obs"]  # noqa: E731
                shf = lambda r: float(np.mean([r["scalars"][f"{tag}.shuf.E{s}"] / r["scalars"][f"{tag}.shuf.M{s}"] for s in range(3)]))  # noqa: E731
                o = [obs(r) for r in rs]
                s_ = [shf(r) for r in rs]
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    ratio_obs=cstat(rs, obs), ratio_shuf=cstat(rs, shf),
                    delta=cstat(rs, lambda r: obs(r) - shf(r)), shuf_minus_1=cstat(rs, lambda r: shf(r) - 1),
                    median_ratio_obs=med(o), median_ratio_shuf=med(s_),
                    frac_obs_lt_shuf=frac([a - b for a, b in zip(o, s_)], lambda x: x < 0),
                    frac_shuf_lt1=frac(s_, lambda x: x < 1), frac_obs_lt1=frac(o, lambda x: x < 1),
                    E_obs_matches_energy_share_maxdiff=rnd(max(abs(r["scalars"][f"{tag}.shuf.E_obs"] - r["scalars"][f"{tag}.r8.E"]) for r in rs), 12))
    out["acceptance8_M_not_bitwise_equal"] = neq
    return out


def block_rankm(rows):
    out = {}
    viol, viol_cap, checked = 0, 0, 0
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            for tag in TAGS:
                sub = [r for r in rs if r["scalars"][f"{tag}.m"] < 128]
                for r in rs:
                    s = r["scalars"]
                    if s[f"{tag}.r8.cap"] < s[f"{tag}.r8.E"] - 1e-10:
                        viol_cap += 1
                for r in sub:
                    s = r["scalars"]
                    tol = 1e-9 * s["J_trace"]
                    checked += 1
                    if not (s[f"{tag}.tailspec_m"] <= s[f"{tag}.span_resid"] + tol <= s[f"{tag}.JO_tr"] + 2 * tol
                            <= s[f"{tag}.TBw2"] + 3 * tol):
                        viol += 1
                q = lambda k: qs([r["scalars"][k] / r["scalars"]["J_trace"] for r in sub]) if sub else None  # noqa: E731
                out[f"{split}.{model}.{FNAME[tag]}"] = dict(
                    windows_m_lt_d=len(sub), windows=len(rs),
                    tailspec_over_trJ=q(f"{tag}.tailspec_m"), span_resid_over_trJ=q(f"{tag}.span_resid"),
                    trJO_over_trJ=qs([r["scalars"][f"{tag}.JO_tr"] / r["scalars"]["J_trace"] for r in rs]),
                    TBw2_over_trJ=qs([r["scalars"][f"{tag}.TBw2"] / r["scalars"]["J_trace"] for r in rs]),
                    RB_over_trJ=qs([r["scalars"][f"{tag}.RB"] / r["scalars"]["J_trace"] for r in rs]),
                    frac_TBw2_lt_trJ_on_m_lt_d=frac([r["scalars"][f"{tag}.TBw2"] / r["scalars"]["J_trace"] for r in sub], lambda x: x < 1) if sub else None,
                    frac_TBw2_lt_trJ=frac([r["scalars"][f"{tag}.TBw2"] / r["scalars"]["J_trace"] for r in rs], lambda x: x < 1),
                    maxO_w2_over_trJ=qs([r["scalars"][f"{tag}.maxO_w2"] / r["scalars"]["J_trace"] for r in rs]),
                    frac_TBw2_lt_top8=frac([r["scalars"][f"{tag}.TBw2"] / sum(r["scalars"]["J_eig"][:8]) for r in rs], lambda x: x < 1),
                    frac_trJO_lt_top8=frac([r["scalars"][f"{tag}.JO_tr"] / sum(r["scalars"]["J_eig"][:8]) for r in rs], lambda x: x < 1))
    out["acceptance9_windows_checked"] = checked
    out["acceptance9_violations"] = viol
    out["S52_capture_lt_energy_share_violations"] = viol_cap
    return out


def a2_style(rows_by_model, npz_by_model, key):
    """Sec 4 convention (diag/a2_analyze.py): per cluster the statistic over all rows of both models,
    clusters equal within task, tasks equal."""
    per = defaultdict(list)
    for model in MODELS:
        for r, a in zip(rows_by_model[model], npz_by_model[model][key]):
            per[r["cluster"]].append(a)
    med_c = {c: float(np.median(np.concatenate(v))) for c, v in per.items()}
    le3_c = {c: float(np.mean(np.concatenate(v) <= 0.03)) for c, v in per.items()}

    def task_mean(d):
        tasks = defaultdict(list)
        for c, v in d.items():
            tasks[c.rsplit(":", 1)[0]].append(v)
        return float(np.mean([np.mean(v) for v in tasks.values()]))
    return dict(median=rnd(task_mean(med_c)), frac_le_003=rnd(task_mean(le3_c)))


def block_random(root, rows):
    rs = {m: rows["test"][m] for m in MODELS}
    if not all(rs.values()):
        return None
    seeds = [("20260910", "random")] + [(str(s), f"random_s{s}") for s in EXTRA_SEEDS]
    keys = [f"err.{p}.r{r}.{k}" for _, p in seeds for r in (1, 8) for k in ("exactexp", "p2")] + ["err.local.r8.exactexp", "err.global.r8.exactexp"]
    npz = {m: load_npz(root, "test", m, rs[m], keys) for m in MODELS}
    out = dict(per_seed={}, levels={})
    for model in MODELS:
        out["levels"][model] = dict(anchor_only=cstat(rs[model], lambda r: err(r, "anchor_only.r0")),
                                    global_r8=cstat(rs[model], lambda r: err(r, "global.r8.exactexp")))
    for seed, p in seeds:
        d = {}
        for model in MODELS:
            for r_ in (1, 8):
                for k in ("exactexp", "p2"):
                    d[f"{model}.r{r_}.{k}"] = cstat(rs[model], lambda r, key=f"{p}.r{r_}.{k}": err(r, key))
            d[f"{model}.r8.exactexp_minus_anchor_only"] = cstat(rs[model], lambda r, key=f"{p}.r8.exactexp": err(r, key) - err(r, "anchor_only.r0"))
        for r_ in (1, 8):
            for k in ("exactexp", "p2"):
                d[f"sec4_both.r{r_}.{k}"] = a2_style(rs, npz, f"err.{p}.r{r_}.{k}")
        out["per_seed"][seed] = d
    out["sec4_both.local.r8.exactexp"] = a2_style(rs, npz, "err.local.r8.exactexp")
    out["sec4_both.global.r8.exactexp"] = a2_style(rs, npz, "err.global.r8.exactexp")
    rng = {}
    for model in MODELS:
        for r_ in (1, 8):
            for k in ("exactexp", "p2"):
                v = [out["per_seed"][s][f"{model}.r{r_}.{k}"]["est"] for s, _ in seeds]
                rng[f"{model}.r{r_}.{k}"] = dict(min=min(v), max=max(v), archived=v[0],
                                                 max_abs_dev_from_archived=rnd(max(abs(x - v[0]) for x in v[1:])))
    for r_ in (1, 8):
        for k in ("exactexp", "p2"):
            for stat in ("median", "frac_le_003"):
                v = [out["per_seed"][s][f"sec4_both.r{r_}.{k}"][stat] for s, _ in seeds]
                rng[f"sec4_both.r{r_}.{k}.{stat}"] = dict(min=min(v), max=max(v), archived=v[0])
    out["ranges"] = rng
    return out


def block_t2(rows):
    out = {}
    for split in SPLITS:
        for model in MODELS:
            rs = rows[split][model]
            if not rs:
                continue
            tag = DEC
            out[f"{split}.{model}"] = dict(
                sinF_restricted_minus_mm=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.sinF"] - ctrl_scal(r, tag, "mm", "sinF")),
                maxang_restricted_minus_mm=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.maxang"] - ctrl_scal(r, tag, "mm", "maxang")),
                err_restricted_minus_mm=cstat(rs, lambda r: err(r, f"{tag}.restricted.r8") - ctrl_err(r, tag, "mm")),
                sinF_restricted=cstat(rs, lambda r: r["scalars"][f"{tag}.r8.sinF"]),
                sinF_mm=cstat(rs, lambda r: ctrl_scal(r, tag, "mm", "sinF")))
    return out


# ------------------------------------------------------------------ decisions
def decide(agg, pre):
    th = pre["thresholds"]
    dec = {}
    have_test = all(f"test.{m}.1/128" in agg["angles"] for m in MODELS)
    if not have_test:
        return dict(note="test split incomplete; no decisions")
    # R1
    rep = agg["repro"]
    r1 = dict(per_split={s: {m: dict(all_le_1e4=rep[s][m]["all_le_1e4"], frac_le_1e5=rep[s][m]["frac_le_1e5"],
                                     frac_le_1e5_or_gap=rep[s][m]["frac_le_1e5_or_gap_allowed"],
                                     exceed_1e5=rep[s][m]["exceed_1e5"], allowed_by_gap=rep[s][m]["exceed_allowed_by_gap"])
                             for m in MODELS if m in rep.get(s, {})} for s in SPLITS},
              headline=rep["headline"])
    ok = all(v["all_le_1e4"] and v["frac_le_1e5_or_gap"] >= 0.99 for s in r1["per_split"].values() for v in s.values())
    r1["pass"] = bool(ok and rep["headline"]["all_match"])
    dec["R1_repro"] = r1
    # R2
    fr = {m: agg["angles"][f"test.{m}.1/128"]["frac_maxang_lt30"] for m in MODELS}
    holds = {m: fr[m] >= th["angle_frac"] for m in MODELS}
    cap = {m: agg["angles"][f"test.{m}.1/128"]["capture"]["q50"] for m in MODELS}
    gap = {m: agg["angles"][f"test.{m}.1/128"]["gap8_rel"]["q50"] for m in MODELS}
    dec["R2_subspace"] = dict(frac_maxang_lt30=fr, holds=holds,
                              wording=("reproduce the full-history subspace" if all(holds.values()) else
                                       "energy-capture + near-degeneracy fallback sentence"),
                              fallback_numbers=dict(median_capture=cap, median_gap8_over_lambda8=gap,
                                                    restricted_minus_local=dict((m, agg["controls"][f"test.{m}.1/128"]["paired_minus_restricted"]["local"]) for m in MODELS)))
    # R3
    nv = {m: agg["dk"][f"test.{m}.1/128"]["frac_yws_nonvacuous"] for m in MODELS}
    dec["R3_davis_kahan"] = dict(frac_nonvacuous=nv,
                                 frac_eta_over_gap_lt1={m: agg["dk"][f"test.{m}.1/128"]["frac_eta_over_gap_lt1"] for m in MODELS},
                                 essentially_vacuous=all(v < th["dk_nonvacuous_frac"] for v in nv.values()),
                                 consequence=("S52 as the Ky Fan energy proposition" if all(v < th["dk_nonvacuous_frac"] for v in nv.values())
                                              else "Davis-Kahan statement possible"))
    # R4
    r4 = {}
    for m in MODELS:
        pm = agg["controls"][f"test.{m}.1/128"]["paired_minus_restricted"]
        tail = pm["tail"]
        tail_close = ci_contains0(tail) or tail["est"] < th["tail_close"]
        ev = {c: pm[c] for c in ("unif", "next", "pas")}
        evidence = all(v["ci"] is not None and v["ci"][0] > 0 for v in ev.values())   # control - restricted > 0 <=> top-m - control < 0
        r4[m] = dict(tail_minus_restricted=tail, tail_close=tail_close,
                     controls_minus_restricted={c: pm[c] for c in ("unif", "next", "pas", "lev", "geo", "mm")},
                     topm_beats_three_controls=evidence)
    r4["consequence"] = ("rewrite Sec 5.1: 'the local directions are a property of the concentrated tilted distribution'; "
                         "remove key-identity statements" + (" (both models)" if all(r4[m]["tail_close"] for m in MODELS) else
                                                             " for " + ",".join(m for m in MODELS if r4[m]["tail_close"]))
                         if any(r4[m]["tail_close"] for m in MODELS) else "tail basis clearly worse; no rewrite from rule (4)")
    r4["evidence_listed"] = {m: r4[m]["topm_beats_three_controls"] for m in MODELS}
    dec["R4_controls"] = r4
    # R5
    r5 = {}
    for m in MODELS:
        s = agg["self"][f"test.{m}.1/128"]
        a_ = s["self_minus_local"]["est"] <= th["self_close"]
        b_ = s["global_minus_self"]["est"] < th["self_half"] * s["global_minus_restricted"]["est"]
        r5[m] = dict(self_minus_local=s["self_minus_local"], self_minus_restricted=s["self_minus_restricted"],
                     global_minus_self=s["global_minus_self"], global_minus_restricted=s["global_minus_restricted"],
                     rule_a=a_, rule_b=b_,
                     wording=("'determined by a small exact set together with the full-history tilted mean, which one anchor row provides'" if b_
                              else "'Recomputing the center on H changes the error by X'" if a_ else "numbers only"))
    dec["R5_self_centre"] = r5
    # A TV
    tv = {m: agg["tv"][f"test.{m}"]["tv.f0.007812.restricted.r8~local.r8"] for m in MODELS}
    ok_tv = all(tv[m]["median"] <= th["tv_median"] and tv[m]["p90"] <= th["tv_p90"] for m in MODELS)
    dec["A_tv"] = dict(restricted_vs_local=tv,
                       scale_local_vs_dense={m: agg["tv"][f"test.{m}"]["tv.local.r8~dense"] for m in MODELS},
                       scale_restricted_vs_dense={m: agg["tv"][f"test.{m}"]["tv.f0.007812.restricted.r8~dense"] for m in MODELS},
                       holds=ok_tv, wording=("'induces nearly the same attention distribution' allowed (distribution level only)"
                                             if ok_tv else "only 'matches in diagnostic error'"))
    # C lev
    lv = {m: agg["leverage"][f"test.{m}.1/128"] for m in MODELS}
    lev_ok = all(lv[m]["E_top_over_E_lev_cluster"]["est"] >= th["lev_ratio"] for m in MODELS)
    dec["C_lev"] = dict(ratio_cluster={m: lv[m]["E_top_over_E_lev_cluster"] for m in MODELS},
                        frac_ratio_ge_09={m: lv[m]["frac_ratio_ge_09"] for m in MODELS}, sentence_allowed=lev_ok,
                        acceptance7_violations=agg["leverage"]["acceptance7_violations"])
    # G shuffle
    g = {}
    for split in SPLITS:
        for m in MODELS:
            k = f"{split}.{m}.1/128"
            if k not in agg["shuffle_null"]:
                continue
            s = agg["shuffle_null"][k]
            dl, sm = s["delta"], s["shuf_minus_1"]
            c1 = sm["ci"] is not None and sm["ci"][1] < 0 and (ci_contains0(dl) or abs(dl["est"]) <= th["shuffle_delta"])
            c2 = dl["est"] < 0 and dl["ci"] is not None and dl["ci"][1] < 0 and abs(dl["est"]) > th["shuffle_delta"]
            c3 = dl["est"] > 0 and dl["ci"] is not None and dl["ci"][0] > 0 and abs(dl["est"]) > th["shuffle_delta"]
            case = 1 if c1 else 2 if c2 else 3 if c3 else 0
            g[f"{split}.{m}"] = dict(case=case, delta=dl, shuf_minus_1=sm, ratio_obs=s["ratio_obs"], ratio_shuf=s["ratio_shuf"])
    g["acceptance8_M_not_bitwise_equal"] = agg["shuffle_null"]["acceptance8_M_not_bitwise_equal"]
    dec["G_shuffle"] = g
    # D rank-m
    dec["D_rank_m"] = dict(acceptance9_checked=agg["rankm"]["acceptance9_windows_checked"],
                           acceptance9_violations=agg["rankm"]["acceptance9_violations"],
                           S52_capture_lt_E_violations=agg["rankm"]["S52_capture_lt_energy_share_violations"],
                           test_f128={m: dict((k, agg["rankm"][f"test.{m}.1/128"][k]) for k in
                                              ("windows_m_lt_d", "span_resid_over_trJ", "tailspec_over_trJ", "TBw2_over_trJ",
                                               "frac_TBw2_lt_trJ_on_m_lt_d")) for m in MODELS})
    # E random seeds
    rs = agg["random_seeds"]
    if rs:
        lev_ = rs["levels"]
        fail = []
        for seed, d in rs["per_seed"].items():
            for m in MODELS:
                v = d[f"{m}.r8.exactexp"]["est"]
                if abs(v - lev_[m]["anchor_only"]["est"]) > th["random_vs_anchor"] or v < th["global_r8_test"][m]:
                    fail.append(dict(seed=seed, model=m, r8=v, anchor_only=lev_[m]["anchor_only"]["est"]))
        x = max(rs["ranges"][f"{m}.r8.exactexp"]["max_abs_dev_from_archived"] for m in MODELS)
        dec["E_random_seeds"] = dict(violations=fail, rewrite_sec4=bool(fail), X_max_abs_dev_r8=x,
                                     wording=("S40 rewrites the Sec 4 random-basis sentence with the range" if fail else
                                              f"App H: 'Five further random draws change the random-basis diagnostic error by at most {x:.4f}.'"),
                                     ranges=rs["ranges"])
    # T2
    t2 = {m: agg["t2_for_s62"][f"test.{m}"] for m in MODELS}
    dec["T2_for_S62"] = dict(per_model=t2, holds={m: (t2[m]["sinF_restricted_minus_mm"]["ci"] is not None
                                                      and t2[m]["sinF_restricted_minus_mm"]["ci"][1] < 0) for m in MODELS})
    dec["T2_for_S62"]["holds_both"] = all(dec["T2_for_S62"]["holds"].values())
    return dec


# ------------------------------------------------------------------ markdown
def fmt(st, k=4):
    if st is None:
        return "-"
    ci = f" [{st['ci'][0]:+.{k}f},{st['ci'][1]:+.{k}f}]" if st.get("ci") else ""
    return f"{st['est']:+.{k}f}{ci}"


def fmtl(st, k=4):
    if st is None:
        return "-"
    ci = f" [{st['ci'][0]:.{k}f},{st['ci'][1]:.{k}f}]" if st.get("ci") else ""
    return f"{st['est']:.{k}f}{ci}"


def markdown(agg):
    L = ["# S22 restricted-basis subspace analysis (b6_subspace)", "",
         "Generated by `code/round1/S22/aggregate.py` from `results/round1/S22/b6_subspace/{dev,test}`. Cluster means with "
         "95% cluster-bootstrap CIs (b4 convention). Window medians unless stated. m = N/128 unless stated. "
         "Pre-registration: `results/round1/S22/prereg.json` (copied into aggregate.json).", ""]
    dec = agg["decisions"]
    if "R1_repro" not in dec:
        return "\n".join(L + ["(incomplete)"])
    L += ["## Decisions (test, m = N/128)", ""]
    r2 = dec["R2_subspace"]
    L.append(f"- R2 max principal angle < 30°: llama {r2['frac_maxang_lt30']['llama']:.3f}, qwen {r2['frac_maxang_lt30']['qwen']:.3f} → {r2['wording']}")
    r3 = dec["R3_davis_kahan"]
    L.append(f"- R3 Davis-Kahan non-vacuous: llama {r3['frac_nonvacuous']['llama']:.3f}, qwen {r3['frac_nonvacuous']['qwen']:.3f} → {r3['consequence']}")
    r4 = dec["R4_controls"]
    for m in MODELS:
        L.append(f"- R4 {m}: tail − restricted {fmt(r4[m]['tail_minus_restricted'])}, tail_close={r4[m]['tail_close']}; "
                 f"top-m beats unif/next/pas: {r4[m]['topm_beats_three_controls']}")
    L.append(f"- R4 consequence: {r4['consequence']}")
    for m in MODELS:
        r5 = dec["R5_self_centre"][m]
        L.append(f"- R5 {m}: self − local {fmt(r5['self_minus_local'])}, self − restricted {fmt(r5['self_minus_restricted'])}, "
                 f"global − self {fmt(r5['global_minus_self'])} vs global − restricted {fmt(r5['global_minus_restricted'])} → {r5['wording']}")
    a = dec["A_tv"]
    L.append("- A TV restricted~local (rows 1-31): " + ", ".join(f"{m} median {a['restricted_vs_local'][m]['median']:.4f} p90 {a['restricted_vs_local'][m]['p90']:.4f}" for m in MODELS) + f" → {a['wording']}")
    c = dec["C_lev"]
    L.append("- C E_top/E_lev: " + ", ".join(f"{m} {fmtl(c['ratio_cluster'][m], 3)}" for m in MODELS) + f" → sentence allowed: {c['sentence_allowed']}; acceptance (7) violations {c['acceptance7_violations']}")
    for k, v in dec["G_shuffle"].items():
        if isinstance(v, dict):
            L.append(f"- G shuffle {k}: case {v['case']}; Δ {fmt(v['delta'], 3)}, shuf−1 {fmt(v['shuf_minus_1'], 3)}, obs {fmtl(v['ratio_obs'], 3)}, shuf {fmtl(v['ratio_shuf'], 3)}")
    L.append(f"- G acceptance (8): M not bit-identical in {dec['G_shuffle']['acceptance8_M_not_bitwise_equal']} window-shuffles")
    d = dec["D_rank_m"]
    L.append(f"- D acceptance (9): {d['acceptance9_violations']} violations in {d['acceptance9_checked']} window-budgets with m < d; capture < E violations {d['S52_capture_lt_E_violations']}")
    if "E_random_seeds" in dec:
        e = dec["E_random_seeds"]
        L.append(f"- E random seeds: violations {len(e['violations'])} → {e['wording']}")
    t2 = dec["T2_for_S62"]
    L.append("- T2 (S62 data): sinF restricted − mm " + ", ".join(f"{m} {fmt(t2['per_model'][m]['sinF_restricted_minus_mm'], 3)}" for m in MODELS) + f" → holds {t2['holds']}")
    L.append(f"- R1 reproduction pass: {dec['R1_repro']['pass']}; headline {dec['R1_repro']['headline']['values']}")
    L += ["", "## Angles, capture and gaps (window quantiles q10/q50/q90)", "",
          "| split | model | m | <30° | max angle | ‖sinΘ‖_F | ‖P−P_H‖_2 | capture | energy share E | mass M | gap8/λ8 | contain12 <30° |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["angles"].items():
        s, m, f = k.split(".", 2)
        q = lambda x: f"{x['q10']:.3g}/{x['q50']:.3g}/{x['q90']:.3g}"  # noqa: E731
        L.append(f"| {s} | {m} | {f} | {v['frac_maxang_lt30']:.3f} | {q(v['maxang'])} | {q(v['sinF'])} | {q(v['PmPH_2'])} | "
                 f"{q(v['capture'])} | {q(v['energy_share'])} | {q(v['mass_share'])} | {q(v['gap8_rel'])} | {v['frac_contain12_lt30']:.3f} |")
    L += ["", "## Davis-Kahan and gap-free bounds", "",
          "| split | model | m | YWS non-vacuous | η/γ8<1 | η/γ8 q50 | Ky Fan bound q50 | data bound q50 | capture deficit q50 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["dk"].items():
        if not isinstance(v, dict):
            continue
        s, m, f = k.split(".", 2)
        L.append(f"| {s} | {m} | {f} | {v['frac_yws_nonvacuous']:.3f} | {v['frac_eta_over_gap_lt1']:.3f} | {v['eta_over_gap']['q50']:.3g} | "
                 f"{v['kyfan_gapfree_bound']['q50']:.3g} | {v['kyfan_data_bound']['q50']:.3g} | {v['capture_deficit']['q50']:.3g} |")
    L += ["", "## Equal-m controls: r=8 diagnostic error (cluster mean) and control − restricted (paired)", ""]
    for k, v in agg["controls"].items():
        L += [f"### {k}", "", "| basis | error | minus restricted | E (median) | M (median) | capture | ‖sinΘ‖_F | max angle | <30° | size/m | overlap/m |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in ("restricted", "local", "global", "anchor_only", "self") + CTRL:
            gm = v["geometry_medians"].get(b, {})
            pm = v["paired_minus_restricted"].get(b)
            g_ = lambda x: "-" if gm.get(x) is None else f"{gm[x]:.3f}"  # noqa: E731
            L.append(f"| {b} | {fmtl(v['levels'][b])} | {fmt(pm) if pm else '-'} | {g_('E')} | {g_('M')} | {g_('cap')} | {g_('sinF')} | "
                     f"{g_('maxang')} | {g_('frac_maxang_lt30')} | {g_('size_over_m')} | {g_('overlap_over_m')} |")
        L.append("")
    L += ["## Self-centred restricted basis (Q10)", "", "| key | self err | self − local | self − restricted | global − self | global − restricted | E self q50 | E q50 | max angle self q50 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["self"].items():
        L.append(f"| {k} | {fmtl(v['self'])} | {fmt(v['self_minus_local'])} | {fmt(v['self_minus_restricted'])} | {fmt(v['global_minus_self'])} | "
                 f"{fmt(v['global_minus_restricted'])} | {v['energy_share_self']['q50']:.3f} | {v['energy_share_fullcentre']['q50']:.3f} | {v['maxang_self']['q50']:.1f} |")
    L += ["", "## TV of history-conditional distributions (rows 1-31 pooled; median / p90)", "", "| split.model | key | median | p90 | mean |", "|---|---|---|---|---|"]
    for k, v in agg["tv"].items():
        for kk, vv in v.items():
            if kk.startswith("tv.") and (".f0.015625." not in kk and ".f0.062500." not in kk or "restricted" in kk):
                L.append(f"| {k} | {kk[3:]} | {vv['median']:.4f} | {vv['p90']:.4f} | {vv['mean']:.4f} |")
    L += ["", "## r sweep (restricted vs full-history basis at the same r)", "", "| split.model | m.r | windows | restricted err | minus local | max angle q50 | <30° | capture q50 | E q50 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["r_sweep"].items():
        for kk, vv in v.items():
            if kk.startswith("local"):
                continue
            L.append(f"| {k} | {kk} | {vv['windows']} | {fmtl(vv['error'])} | {fmt(vv['minus_local'])} | {vv['maxang']['q50']:.1f} | {vv['frac_maxang_lt30']:.3f} | "
                     f"{vv['capture']['q50']:.3f} | {vv['energy_share']['q50']:.3f} |")
    L += ["", "## Leverage (E_top / E_lev) and mass-matched sets", "", "| key | ratio cluster | ratio q50 | ≥.9 | E_lev q50 | E_top q50 | E_geo q50 | mm size/m q50 | mm overlap/m q50 | mm − restricted err | T ≥ 1/2 windows |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["leverage"].items():
        if not isinstance(v, dict):
            continue
        mm = agg["mass_matched"][k]
        L.append(f"| {k} | {fmtl(v['E_top_over_E_lev_cluster'], 3)} | {v['E_top_over_E_lev']['q50']:.3f} | {v['frac_ratio_ge_09']:.3f} | {v['E_lev']['q50']:.3f} | "
                 f"{v['E_top']['q50']:.3f} | {v['E_geo']['q50']:.3f} | {mm['size_over_m']['q50']:.3f} | {mm['overlap_over_m']['q50']:.3f} | {fmt(mm['err_minus_restricted'])} | {mm['windows_T_ge_half']}/{mm['windows']} |")
    L += ["", "## Shuffle null (g)", "", "| key | E/M obs | E/M shuf | Δ = obs − shuf | shuf − 1 | median obs | median shuf | obs<shuf | shuf<1 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in agg["shuffle_null"].items():
        if not isinstance(v, dict):
            continue
        L.append(f"| {k} | {fmtl(v['ratio_obs'], 3)} | {fmtl(v['ratio_shuf'], 3)} | {fmt(v['delta'], 3)} | {fmt(v['shuf_minus_1'], 3)} | {v['median_ratio_obs']:.3f} | "
                 f"{v['median_ratio_shuf']:.3f} | {v['frac_obs_lt_shuf']:.3f} | {v['frac_shuf_lt1']:.3f} |")
    L += ["", "## Rank-m remark (S52), ratios to tr J (q10/q50/q90)", "", "| key | m<d windows | Σ_{l>m}λ_l | span_resid | tr J_O | T·B_w² | T·B_w² < tr J (m<d) |", "|---|---|---|---|---|---|---|"]
    for k, v in agg["rankm"].items():
        if not isinstance(v, dict):
            continue
        q = lambda x: "-" if x is None else f"{x['q10']:.3g}/{x['q50']:.3g}/{x['q90']:.3g}"  # noqa: E731
        L.append(f"| {k} | {v['windows_m_lt_d']}/{v['windows']} | {q(v['tailspec_over_trJ'])} | {q(v['span_resid_over_trJ'])} | {q(v['trJO_over_trJ'])} | "
                 f"{q(v['TBw2_over_trJ'])} | {v['frac_TBw2_lt_trJ_on_m_lt_d'] if v['frac_TBw2_lt_trJ_on_m_lt_d'] is not None else '-'} |")
    rs = agg.get("random_seeds")
    if rs:
        L += ["", "## Random basis, six seeds (test)", "", "| seed | llama r8 | qwen r8 | llama r1 | qwen r1 | llama r8 P2 | qwen r8 P2 | Sec4 both r8 median | ≤3% |", "|---|---|---|---|---|---|---|---|---|"]
        for seed, d in rs["per_seed"].items():
            L.append(f"| {seed} | {fmtl(d['llama.r8.exactexp'])} | {fmtl(d['qwen.r8.exactexp'])} | {d['llama.r1.exactexp']['est']:.4f} | {d['qwen.r1.exactexp']['est']:.4f} | "
                     f"{d['llama.r8.p2']['est']:.4f} | {d['qwen.r8.p2']['est']:.4f} | {d['sec4_both.r8.exactexp']['median']:.4f} | {d['sec4_both.r8.exactexp']['frac_le_003']:.3f} |")
        L.append(f"\nanchor-only r0: llama {fmtl(rs['levels']['llama']['anchor_only'])}, qwen {fmtl(rs['levels']['qwen']['anchor_only'])}; "
                 f"global r8: llama {fmtl(rs['levels']['llama']['global_r8'])}, qwen {fmtl(rs['levels']['qwen']['global_r8'])}")
    L += ["", "## Reproduction (acceptance 1)", ""]
    for s in SPLITS:
        for m, v in agg["repro"].get(s, {}).items():
            L.append(f"- {s} {m} vs {v['ref']}: {v['windows']} windows, max |d| {v['max_abs']:.2e}, all ≤1e-4 {v['all_le_1e4']}, ≤1e-5 {v['frac_le_1e5']:.4f}, "
                     f"exceed {v['exceed_1e5']} (allowed by gap {v['exceed_allowed_by_gap']}) → ≤1e-5 or gap {v['frac_le_1e5_or_gap_allowed']:.4f}; extra b0 max {max(v['extra_b0']['per_key_max'].values()) if v['extra_b0']['per_key_max'] else '-'}")
    L.append(f"- headline: {agg['repro']['headline']}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "results" / "round1" / "S22" / "b6_subspace"))
    ap.add_argument("--out", default=str(REPO / "results" / "round1" / "S22"))
    ap.add_argument("--prereg", default=str(REPO / "results" / "round1" / "S22" / "prereg.json"))
    args = ap.parse_args()
    pre_text = open(args.prereg).read()
    reg = json.load(open(Path(args.prereg).with_name("prereg_registration.json")))
    sha = hashlib.sha256(pre_text.encode()).hexdigest()
    if sha != reg["sha256"]:
        sys.exit(f"prereg.json sha256 {sha} differs from the registration {reg['sha256']}")
    pre = json.loads(pre_text)
    rows = {s: {m: load_rows(args.root, s, m) for m in MODELS} for s in SPLITS}
    counts = {s: {m: len(rows[s][m]) for m in MODELS} for s in SPLITS}
    agg = dict(prereg=pre, prereg_registration=reg, counts=counts)
    agg["repro"] = block_repro(args.root, rows)
    agg["angles"] = block_angles(rows)
    agg["dk"] = block_dk(rows)
    agg["controls"] = block_controls(rows)
    agg["self"] = block_self(rows)
    agg["tv"] = block_tv(args.root, rows)
    agg["r_sweep"] = block_rsweep(rows)
    agg["leverage"] = block_leverage(rows)
    agg["mass_matched"] = block_mass_matched(rows)
    agg["shuffle_null"] = block_shuffle(rows)
    agg["rankm"] = block_rankm(rows)
    agg["random_seeds"] = block_random(args.root, rows)
    agg["t2_for_s62"] = block_t2(rows)
    agg["decisions"] = decide(agg, pre)
    os.makedirs(args.out, exist_ok=True)
    with open(Path(args.out) / "aggregate.json", "w") as fh:
        json.dump(agg, fh, indent=1)
    with open(Path(args.out) / "aggregate.md", "w") as fh:
        fh.write(markdown(agg))
    print(json.dumps(dict(counts=counts, decisions_keys=list(agg["decisions"].keys())), indent=1))


if __name__ == "__main__":
    main()
