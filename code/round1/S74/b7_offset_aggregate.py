"""Aggregate the b7_offset capsweep (plan step S74): question-aligned block offsets at the operator level.

Reads <sweep>/<model>/summary.jsonl (for the unit list and clusters) and the per-window npz files that
capsweep --save-npz wrote next to them, and writes <out>/<model>/aggregate.{json,md} plus
<out>/decision.{json,md} (the S71 decision rule, the preregistered negative-result sentence and the row
recommendation).

Statistics are the capagg / b4_aggregate ones: windows averaged within a cluster (task:seq), tasks equal
weight, percentile cluster bootstrap within task (2000 resamples, seed 202609102).  The bootstrap is
vectorised over keys with the same RNG stream as capagg.cluster_bootstrap (the resample indices do not
depend on the values); it is checked against capagg.level_cluster_stat / paired_cluster_stat on a sample of
keys at run time.  Paired differences are within unit (the evaluated rows are the same at every offset).

Keys (per window, means over rows):
  metric    l2 (L2/Vmax, the paper's error), rel (||.||/||o||), ehist (history-conditional L2/Vmax)
  rows      r12 = question rows 0-11 (the spec), r11 = rows 1-11 (drops the first question row, which is
            the block-first anchor row at o = 0, where the zero-order remainder is exact by construction),
            r7 = rows 0-6 (common to the supplementary offsets 22, 24, 25)
  policy    P1 = gate the (possibly truncated) block; P2 = a truncated block (L_b < 32) is exact (error 0)
  level     o in {0,2,...,20} and 9 (pooled over tasks), 'ocur' (each task's current offset qs mod 32),
            per task also its own o_cur; supplementary o in {22,24,25} (r7 only)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b7_offset as B  # noqa: E402
import capagg  # noqa: E402
from b4_cluster_sensitivity import cluster_sensitivity  # noqa: E402

SEED, REPS = capagg.BOOTSTRAP_SEED, capagg.BOOTSTRAP_REPS
MODELS = ("llama", "qwen")
MODEL_NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
SEL, FR, RM, MET = B.SELECTORS, B.FRACS, B.REMS, B.METRICS
FTAG = {1 / 128: "1/128", 1 / 16: "1/16", 1 / 4: "1/4"}
POOLED_O = sorted(set(B.O_GRID) | set(B.O_EXTRA))
CAUSAL = ("first", "prev", "progressive")
ROWSETS = {"r12": slice(0, 12), "r11": slice(1, 12), "r7": slice(0, 7)}


def _r(x, nd=8):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else float(f"{x:.{nd}g}")


def key(metric, rows, policy, sel, frac, rem, lev):
    return f"{metric}|{rows}|{policy}|{sel}|{FTAG[frac]}|{rem}|{lev}"


def build_window(npz, o_cur):
    a = B.unpack(npz)
    e = B.unpack(npz, "ext.")
    og, lb = [int(x) for x in a["ogrid"]], [int(x) for x in a["lb"]]
    vals = {}

    def put(arrs, olist, lblist, rowsets):
        for oi, o in enumerate(olist):
            levs = [f"o{o}"] + (["ocur"] if o == o_cur else [])
            trunc = lblist[oi] < B.BLOCK
            for mname in MET:
                arr = arrs[mname][oi]                       # [S, F, 2, R]
                for rs in rowsets:
                    m = arr[..., ROWSETS[rs]].mean(axis=-1)  # [S, F, 2]
                    for si, sel in enumerate(SEL):
                        for fi, frac in enumerate(FR):
                            for ri, rem in enumerate(RM):
                                v1 = float(m[si, fi, ri])
                                for lev in levs:
                                    vals[key(mname, rs, "P1", sel, frac, rem, lev)] = v1
                                    vals[key(mname, rs, "P2", sel, frac, rem, lev)] = 0.0 if trunc else v1
            for rs in rowsets:
                om = float(arrs["omh"][oi][ROWSETS[rs]].mean())
                for lev in levs:
                    vals[f"omh|{rs}|{lev}"] = om
                    vals[f"lb|{lev}"] = float(lblist[oi])
            if "outshare" in arrs:
                for si, sel in enumerate(SEL):
                    for fi, frac in enumerate(FR):
                        os_ = float(arrs["outshare"][oi][si, fi, ROWSETS["r12"]].mean())
                        tt = float(arrs["tailT"][oi][si, fi, ROWSETS["r12"]].mean())
                        for lev in levs:
                            vals[f"outshare|r12|{sel}|{FTAG[frac]}|{lev}"] = os_
                            vals[f"tailT|r12|{sel}|{FTAG[frac]}|{lev}"] = tt

    put(a, og, lb, ("r12", "r11", "r7"))
    put(e, [int(x) for x in e["ogrid"]], [int(x) for x in e["lb"]], ("r7",))
    return vals, og


def load_model(sweep, model):
    rows = [json.loads(l) for l in open(os.path.join(sweep, model, "summary.jsonl"))]
    rows.sort(key=lambda r: (r["unit"], r["window"]))
    out, checks = [], defaultdict(float)
    for r in rows:
        path = os.path.join(sweep, model, f"{r['unit']}.{r['window']}.npz")
        with np.load(path) as z:
            vals, og = build_window(z, int(r["scalars"]["o_cur"]))
        for c in ("ref_check", "check.outshare_minus_T", "check.zero_l2_row0", "check.zero_ehist_row0"):
            checks[c] = max(checks[c], abs(float(r["scalars"][c])))
        out.append(dict(unit=r["unit"], task=r["task"], cluster=r["cluster"], o_cur=int(r["scalars"]["o_cur"]),
                        qs=int(r["scalars"]["qs"]), v=vals))
    return out, dict(checks)


class Boot:
    """Vectorised capagg.cluster_bootstrap over many keys (same RNG stream)."""

    def __init__(self, clusters):
        self.clusters = sorted(clusters)
        tasks = defaultdict(list)
        for i, c in enumerate(self.clusters):
            tasks[c.split(":")[0]].append(i)
        self.tasks = [(t, np.asarray(ix)) for t, ix in sorted(tasks.items())]
        rng = np.random.default_rng(SEED)
        self.idx = [rng.integers(0, len(ix), size=(REPS, len(ix))) for _, ix in self.tasks]
        self.degenerate = any(len(ix) < 2 for _, ix in self.tasks)

    def stat(self, C):
        """C: [n_clusters, K] cluster values (NaN = missing for that key) -> estimate, lo, hi arrays [K]."""
        est = np.mean([np.mean(C[ix], axis=0) for _, ix in self.tasks], axis=0)
        lo, hi = np.zeros(C.shape[1]), np.zeros(C.shape[1])
        for j0 in range(0, C.shape[1], 1000):
            Cj = C[:, j0:j0 + 1000]
            samples = [Cj[ix][idx].mean(axis=1) for (t, ix), idx in zip(self.tasks, self.idx)]
            s = np.mean(samples, axis=0)                  # same reduction order as cluster_bootstrap
            lo[j0:j0 + 1000], hi[j0:j0 + 1000] = np.quantile(s, [.025, .975], axis=0)
        return est, lo, hi


def cluster_matrix(wins, keys, clusters):
    ci = {c: i for i, c in enumerate(clusters)}
    S = np.zeros((len(clusters), len(keys)))
    N = np.zeros((len(clusters), len(keys)))
    for w in wins:
        i = ci[w["cluster"]]
        for j, k in enumerate(keys):
            if k in w["v"]:
                S[i, j] += w["v"][k]
                N[i, j] += 1
    with np.errstate(invalid="ignore"):
        return S / N, N


def build_matrix(wins):
    clusters = sorted({w["cluster"] for w in wins})
    keys = sorted(set().union(*[w["v"].keys() for w in wins]))
    C, N = cluster_matrix(wins, keys, clusters)
    return dict(clusters=clusters, keys=keys, C=C, N=N)


def aggregate_model(wins, mat, task_filter=None):
    if task_filter:
        wins = [w for w in wins if w["task"] == task_filter]
    clusters = sorted({w["cluster"] for w in wins})
    rows_sel = [mat["clusters"].index(c) for c in clusters]
    boot = Boot(clusters)
    C, N = mat["C"][rows_sel], mat["N"][rows_sel]
    complete = (N > 0).all(axis=0)
    keys = [k for k, ok in zip(mat["keys"], complete) if ok]
    C = C[:, complete]
    est, lo, hi = boot.stat(C)
    level = {k: dict(estimate=float(e), ci95=[float(a), float(b)]) for k, e, a, b in zip(keys, est, lo, hi)}
    kidx = {k: j for j, k in enumerate(keys)}
    # paired contrasts
    pairs = []
    for k in keys:
        parts = k.split("|")
        if parts[0] not in MET:
            continue
        mname, rs, pol, sel, ft, rem, lev = parts
        ref_same = "|".join([mname, rs, pol, sel, ft, rem, "ocur"])
        ref_max4 = "|".join([mname, rs, pol, "max4", ft, rem, "ocur"])
        ref_max4z = "|".join([mname, rs, pol, "max4", ft, "zero", "ocur"])
        for tag, rk in (("vs_same_ocur", ref_same), ("vs_max4_ocur", ref_max4), ("vs_max4zero_ocur", ref_max4z)):
            if rk in kidx and rk != k and (tag != "vs_max4zero_ocur" or rem == "drop"):
                pairs.append((k, rk, tag))
    D = np.stack([C[:, kidx[a]] - C[:, kidx[b]] for a, b, _ in pairs], axis=1) if pairs else np.zeros((len(clusters), 0))
    pe, pl, ph = boot.stat(D)
    paired = {f"{a} :: {tag}": dict(a=a, b=b, estimate=float(e), ci95=[float(x), float(y)])
              for (a, b, tag), e, x, y in zip(pairs, pe, pl, ph)}
    # verify the vectorised bootstrap against capagg on a sample of keys
    rows_capagg = [dict(cluster=w["cluster"], v=w["v"]) for w in wins]
    rng = np.random.default_rng(7)
    ver = 0.0
    for k in [keys[i] for i in rng.choice(len(keys), size=min(6, len(keys)), replace=False)]:
        st = capagg.level_cluster_stat(rows_capagg, k, field="v")
        ver = max(ver, abs(st["estimate"] - level[k]["estimate"]), *[abs(a - b) for a, b in zip(st["ci95"], level[k]["ci95"])])
    for pk in [list(paired)[i] for i in rng.choice(len(paired), size=min(6, len(paired)), replace=False)]:
        p = paired[pk]
        st = capagg.paired_cluster_stat(rows_capagg, p["a"], p["b"], field="v")
        ver = max(ver, abs(st["estimate"] - p["estimate"]), *[abs(a - b) for a, b in zip(st["ci95"], p["ci95"])])
    return dict(level=level, paired=paired, clusters=clusters, n_windows=len(wins), capagg_check_max_abs=ver,
                cluster_values={k: C[:, kidx[k]].tolist() for k in keys if k.startswith("l2|r12|P1|") and "|1/4|" in k})


def fmt(st, nd=4):
    return f"{st['estimate']:.{nd}f} [{st['ci95'][0]:.{nd}f},{st['ci95'][1]:.{nd}f}]"


def fmtd(st, nd=4):
    return f"{st['estimate']:+.{nd}f} [{st['ci95'][0]:+.{nd}f},{st['ci95'][1]:+.{nd}f}]"


def overlaps(a, b):
    return not (a["ci95"][0] > b["ci95"][1] or b["ci95"][0] > a["ci95"][1])


def model_md(model, agg, per_task, info):
    L, P = agg["level"], agg["paired"]
    lines = [f"# b7_offset aggregate: {MODEL_NAMES[model]} ({model}), split {info['split']}", "",
             f"Windows {agg['n_windows']} (units = task_seq x layer x head; synthetic tasks niah, fwe, vt), "
             f"clusters {len(agg['clusters'])} (task:seq). Mean [95% cluster-bootstrap CI]; Δ = paired difference "
             f"against the same selector at the current offset o_cur (per task: fwe 5, vt {info['vt_ocur']}, niah 18). "
             f"Rows = the first 12 question tokens; error = L2/Vmax unless stated. P1 = the truncated block is gated.", "",
             "Block length L_b by offset (per task): " + "; ".join(
                 f"{t}: " + ", ".join(f"o{o}:{int(lb)}" for o, lb in pt) for t, pt in info["lb"].items()), ""]
    levs = [f"o{o}" for o in POOLED_O] + ["ocur"]
    for rem in RM:
        for frac in FR:
            lines += [f"## L2/Vmax, P1, rows 0-11, remainder {rem}, m = N·{FTAG[frac]}", "",
                      "| offset | " + " | ".join(f"{s} | Δ {s}" for s in SEL) + " |",
                      "|---|" + "---|---|" * len(SEL)]
            for lev in levs:
                cells = []
                for s in SEL:
                    k = key("l2", "r12", "P1", s, frac, rem, lev)
                    cells.append(fmt(L[k]))
                    pk = f"{k} :: vs_same_ocur"
                    cells.append(fmtd(P[pk]) if pk in P else "(ref)")
                lines.append(f"| {lev} | " + " | ".join(cells) + " |")
            lines.append("")
    frac = 1 / 4
    lines += ["## Against max4 at o_cur (the e2e 4-anchor arm), m = N/4, P1, rows 0-11", "",
              "Δ = candidate − max4@o_cur (same remainder; for drop also against max4@o_cur zero-order).", "",
              "| offset | " + " | ".join(f"{s} zero | {s} drop vs max4 zero" for s in SEL) + " |",
              "|---|" + "---|---|" * len(SEL)]
    for lev in levs:
        cells = []
        for s in SEL:
            kz = key("l2", "r12", "P1", s, frac, "zero", lev)
            kd = key("l2", "r12", "P1", s, frac, "drop", lev)
            pz, pd = P.get(f"{kz} :: vs_max4_ocur"), P.get(f"{kd} :: vs_max4zero_ocur")
            cells += [fmtd(pz) if pz else "(ref)" if (s == "max4" and lev == "ocur") else "-", fmtd(pd) if pd else "-"]
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", "## Other metrics at m = N/4, zero-order, P1, rows 0-11", "",
              "| offset | 1−h | " + " | ".join(f"rel {s}" for s in SEL) + " | " + " | ".join(f"e_hist {s}" for s in SEL) + " |",
              "|---|---|" + "---|" * (2 * len(SEL))]
    for lev in levs:
        cells = [fmt(L[f"omh|r12|{lev}"], 3)]
        cells += [fmt(L[key("rel", "r12", "P1", s, frac, "zero", lev)]) for s in SEL]
        cells += [fmt(L[key("ehist", "r12", "P1", s, frac, "zero", lev)]) for s in SEL]
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", "## Outside share (history-normalised reference mass outside H) and block-first tail mass T, m = N/4", "",
              "| offset | " + " | ".join(f"outshare {s}" for s in SEL) + " | " + " | ".join(f"T {s}" for s in SEL) + " |",
              "|---|" + "---|" * (2 * len(SEL))]
    for lev in levs:
        cells = [fmt(L[f"outshare|r12|{s}|1/4|{lev}"]) for s in SEL] + [fmt(L[f"tailT|r12|{s}|1/4|{lev}"]) for s in SEL]
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", "## Sensitivity: rows 1-11 (drop the first question row), m = N/4, zero-order, P1", "",
              "| offset | " + " | ".join(f"{s} | Δ {s}" for s in SEL) + " |", "|---|" + "---|---|" * len(SEL)]
    for lev in levs:
        cells = []
        for s in SEL:
            k = key("l2", "r11", "P1", s, frac, "zero", lev)
            cells.append(fmt(L[k]))
            pk = f"{k} :: vs_same_ocur"
            cells.append(fmtd(P[pk]) if pk in P else "(ref)")
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", "## P2 (a truncated final block is computed exactly), m = N/4, zero-order, rows 0-11", "",
              "| offset | " + " | ".join(f"{s} | Δ {s}" for s in SEL) + " |", "|---|" + "---|---|" * len(SEL)]
    for lev in levs:
        cells = []
        for s in SEL:
            k = key("l2", "r12", "P2", s, frac, "zero", lev)
            cells.append(fmt(L[k]))
            pk = f"{k} :: vs_same_ocur"
            cells.append(fmtd(P[pk]) if pk in P else "(ref)")
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", "## Per task, m = N/4, zero-order, P1, rows 0-11 (4 clusters per task)", ""]
    for t, agt in per_task.items():
        Lt, Pt = agt["level"], agt["paired"]
        tl = [f"o{o}" for o in POOLED_O] + ["ocur"]
        lines += [f"### {t} (o_cur = {info['ocur'][t]})", "",
                  "| offset | " + " | ".join(f"{s} | Δ {s}" for s in SEL) + " |", "|---|" + "---|---|" * len(SEL)]
        for lev in tl:
            cells = []
            for s in SEL:
                k = key("l2", "r12", "P1", s, frac, "zero", lev)
                cells.append(fmt(Lt[k]))
                pk = f"{k} :: vs_same_ocur"
                cells.append(fmtd(Pt[pk]) if pk in Pt else "(ref)")
            lines.append(f"| {lev} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Supplementary offsets beyond the spec grid (rows 0-6 only), m = N/4, zero-order, P1", "",
              "Rows 0-6 are the rows that stay in the block up to o = 25 (S71 uses question-start rows 0, 9, 25).", "",
              "| offset | " + " | ".join(f"{s} | Δ {s}" for s in SEL) + " |", "|---|" + "---|---|" * len(SEL)]
    for lev in [f"o{o}" for o in POOLED_O + list(B.O_EXT)] + ["ocur"]:
        cells = []
        for s in SEL:
            k = key("l2", "r7", "P1", s, frac, "zero", lev)
            if k not in L:
                cells += ["-", "-"]
                continue
            cells.append(fmt(L[k]))
            pk = f"{k} :: vs_same_ocur"
            cells.append(fmtd(P[pk]) if pk in P else "(ref)")
        lines.append(f"| {lev} | " + " | ".join(cells) + " |")
    lines += ["", f"Self-checks (max over windows): {json.dumps({k: _r(v, 3) for k, v in info['checks'].items()})}; "
              f"vectorised bootstrap vs capagg max |d| = {agg['capagg_check_max_abs']:.1e}.", ""]
    return "\n".join(lines)


SUMMARY = 129 / 256          # (d_v + 1) / (2 d), zero-order summary build per history key (anchor_gate ledger)


def arm_cost_frac(n, n_rows, frac, block=32):
    """Key-pair cost of a fixed-frac gated arm on the standard grid, as a fraction of dense prefill n(n+1)/2
    (anchor_gate r2/r3 ledger: first block dense; gated block s_b (n_rows + summary) + L m_b + L(L+1)/2)."""
    nb = n // block
    cost = block * (block + 1) / 2
    for b in range(1, nb):
        sb = b * block
        m = min(max(1, round(frac * sb)), sb)
        cost += sb * (n_rows + SUMMARY) + block * m + block * (block + 1) / 2
    tail = n - nb * block
    if tail:
        cost += tail * nb * block + tail * (tail + 1) / 2
    return cost / (n * (n + 1) / 2)


def p2_extra(n, s, lb, n_rows, frac):
    """Extra key pairs of computing the (truncated) question block [s, s+lb) exactly instead of gating it,
    as a fraction of dense prefill n(n+1)/2 (per head and layer)."""
    m = min(max(1, round(frac * s)), s)
    dense = lb * s + lb * (lb + 1) / 2
    gated = s * (n_rows + SUMMARY) + lb * m + lb * (lb + 1) / 2
    return (dense - gated) / (n * (n + 1) / 2)


def p2_costs(info_by_model, n=16384):
    out = {}
    for model, info in info_by_model.items():
        out[model] = dict(arm_frac={"first": arm_cost_frac(n, 1, 0.25), "max4": arm_cost_frac(n, 4, 0.25)}, tasks={})
        for t, pt in info["lb"].items():
            qs = info["qs"][t]
            rows = []
            for o, lb in pt:
                if lb < 32:
                    s = qs - o
                    rows.append(dict(o=o, lb=int(lb), first=p2_extra(n, s, int(lb), 1, 0.25),
                                     max4=p2_extra(n, s, int(lb), 4, 0.25)))
            out[model]["tasks"][t] = rows
    return out


def decide(aggs, per_task_all):
    """S71 decision rule, negative-result sentence and row recommendation."""
    frac = 1 / 4
    out = dict(rule="A strictly causal selector (first, prev, progressive) at some offset o with m = N/4 reaches the "
                    "question-row error of max4 at o_cur if its level CI overlaps that of max4@o_cur or its mean is lower "
                    "(literal spec, P1, rows 0-11, L2/Vmax); required on both models. Stricter reading also reported: "
                    "the paired CI of (candidate - max4@o_cur) has lower bound <= 0.",
               reference={}, candidates=[])
    levs = [f"o{o}" for o in POOLED_O] + ["ocur"]
    for model, agg in aggs.items():
        out["reference"][model] = agg["level"][key("l2", "r12", "P1", "max4", frac, "zero", "ocur")]
    for sel in CAUSAL:
        for rem in RM:
            for lev in levs:
                rec = dict(selector=sel, remainder=rem, offset=lev, models={})
                for model, agg in aggs.items():
                    k = key("l2", "r12", "P1", sel, frac, rem, lev)
                    ref = out["reference"][model]
                    st = agg["level"][k]
                    pk = f"{k} :: {'vs_max4_ocur' if rem == 'zero' else 'vs_max4zero_ocur'}"
                    pst = agg["paired"][pk]
                    rec["models"][model] = dict(level=st, paired_vs_max4_ocur=pst,
                                                literal=bool(overlaps(st, ref) or st["estimate"] <= ref["estimate"]),
                                                paired_not_worse=bool(pst["ci95"][0] <= 0))
                rec["literal_both"] = all(m["literal"] for m in rec["models"].values())
                rec["paired_both"] = all(m["paired_not_worse"] for m in rec["models"].values())
                out["candidates"].append(rec)
    q_lit = [c for c in out["candidates"] if c["literal_both"]]
    q_pair = [c for c in out["candidates"] if c["paired_both"]]
    out["qualifying_literal"] = [(c["selector"], c["remainder"], c["offset"]) for c in q_lit]
    out["qualifying_paired"] = [(c["selector"], c["remainder"], c["offset"]) for c in q_pair]
    # negative-result sentence: single block-first anchor, o = 0 vs o_cur, m = N/4 (zero-order: the e2e arm)
    neg = {}
    for model, agg in aggs.items():
        neg[model] = {}
        for rem in RM:
            for rs in ("r12", "r11"):
                k0 = key("l2", rs, "P1", "first", frac, rem, "o0")
                kc = key("l2", rs, "P1", "first", frac, rem, "ocur")
                pd = agg["paired"][f"{k0} :: vs_same_ocur"]
                vals = {c: v for c, v in zip(agg["clusters"], np.asarray(aggs[model]["cluster_values"].get(k0, [np.nan])) -
                                              np.asarray(aggs[model]["cluster_values"].get(kc, [np.nan])))} if rs == "r12" else None
                sens = cluster_sensitivity(vals) if vals and all(np.isfinite(list(vals.values()))) else None
                neg[model][f"{rem}|{rs}"] = dict(o0=agg["level"][k0], ocur=agg["level"][kc], diff=pd,
                                                 lowered=bool(pd["ci95"][1] < 0),
                                                 sensitivity=None if sens is None else dict(
                                                     t_ci95=sens["t_ci95"], signflip_p=sens["signflip_p"],
                                                     n_neg=sens["n_neg"], n_pos=sens["n_pos"], loto=sens["loto"]))
    out["negative_sentence"] = neg
    out["negative_sentence_applies"] = all(not neg[m]["zero|r12"]["lowered"] for m in neg)
    # rows for S71: where is the operator error largest (per task, rows 0-6 so o up to 25 is comparable)
    rows = {}
    for model, pt in per_task_all.items():
        rows[model] = {}
        for task, agt in pt.items():
            rows[model][task] = {}
            for sel in ("max4", "first", "progressive"):
                series = []
                for o in POOLED_O + list(B.O_EXT) + ["ocur"]:
                    lev = f"o{o}" if o != "ocur" else "ocur"
                    k = key("l2", "r7", "P1", sel, frac, "zero", lev)
                    if k in agt["level"]:
                        series.append((lev, agt["level"][k]["estimate"]))
                grid = [(l, v) for l, v in series if l != "ocur"]
                worst = max(grid, key=lambda t: t[1])
                rows[model][task][sel] = dict(series=series, argmax=worst[0], max=worst[1])
    out["rows_for_S71"] = rows
    return out


def decision_md(dec, info):
    L = ["# S74 decision for S71", "", f"Split: {next(iter(info.values()))['split']}.", "", dec["rule"], ""]
    L += ["Reference max4@o_cur, m = N/4, zero-order: " + "; ".join(
        f"{MODEL_NAMES[m]} {fmt(st)}" for m, st in dec["reference"].items()), ""]
    L += ["| selector | rem | offset | " + " | ".join(f"{MODEL_NAMES[m]} level | Δ vs max4@o_cur" for m in dec["reference"]) +
          " | literal (both) | paired (both) |", "|---|---|---|" + "---|---|" * len(dec["reference"]) + "---|---|"]
    for c in dec["candidates"]:
        cells = []
        for m in dec["reference"]:
            mm = c["models"][m]
            cells += [fmt(mm["level"]), fmtd(mm["paired_vs_max4_ocur"])]
        L.append(f"| {c['selector']} | {c['remainder']} | {c['offset']} | " + " | ".join(cells) +
                 f" | {'yes' if c['literal_both'] else 'no'} | {'yes' if c['paired_both'] else 'no'} |")
    L += ["", f"Qualifying (literal, both models): {dec['qualifying_literal'] or 'none'}",
          f"Qualifying (paired, both models): {dec['qualifying_paired'] or 'none'}", ""]
    L += ["## Negative-result sentence (single block-first anchor, o = 0 vs o_cur, m = N/4)", ""]
    for m, d in dec["negative_sentence"].items():
        for kk, v in d.items():
            s = v.get("sensitivity")
            extra = "" if not s else (f"; t-CI [{s['t_ci95'][0]:+.4f},{s['t_ci95'][1]:+.4f}], sign-flip p {s['signflip_p']:.3g}, "
                                      f"clusters lower/higher {s['n_neg']}/{s['n_pos']}")
            L.append(f"- {MODEL_NAMES[m]} {kk}: o=0 {fmt(v['o0'])} vs o_cur {fmt(v['ocur'])}, Δ {fmtd(v['diff'])}"
                     f" -> {'lowered' if v['lowered'] else 'not lowered'}{extra}")
    L += ["", f"Sentence applies (zero-order, rows 0-11, neither model lowered): {dec['negative_sentence_applies']}", ""]
    L += ["## Where is the question-row error largest? (rows 0-6, m = N/4, zero-order, P1, per task)", ""]
    for m, tasks in dec["rows_for_S71"].items():
        for t, d in tasks.items():
            for sel, v in d.items():
                ser = ", ".join(f"{l}:{x:.4f}" for l, x in v["series"])
                L.append(f"- {MODEL_NAMES[m]} {t} {sel}: argmax {v['argmax']} ({v['max']:.4f}); {ser}")
    L += ["", "## Cost of P2 (compute the truncated question block exactly), m = N/4", "",
          "Extra key pairs over gating the same block, as a fraction of dense prefill n(n+1)/2 per head and layer; "
          "for scale, the whole gated arm costs the 'arm' fraction on the standard grid.", ""]
    for m, c in dec["p2_cost"].items():
        L.append(f"- {MODEL_NAMES[m]}: arm key-pair fraction first {c['arm_frac']['first']:.4f}, max4 {c['arm_frac']['max4']:.4f}")
        for t, rows in c["tasks"].items():
            if rows:
                L.append(f"  - {t}: " + ", ".join(f"o{r['o']} (L_b {r['lb']}): +{r['first']:.5f} / +{r['max4']:.5f}" for r in rows)
                         + " (first / max4)")
    return "\n".join(L) + "\n"


def lb_table(wins):
    out = {}
    for w in wins:
        t = w["task"]
        if t in out:
            continue
        out[t] = sorted({int(k.split("o")[1]): w["v"][k] for k in w["v"] if k.startswith("lb|o") and k != "lb|ocur"}.items())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help="capsweep --out root (with <model>/summary.jsonl and npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    aggs, per_task_all, infos = {}, {}, {}
    for model in MODELS:
        wins, checks = load_model(args.sweep, model)
        mat = build_matrix(wins)
        agg = aggregate_model(wins, mat)
        per_task = {t: aggregate_model(wins, mat, t) for t in B.SYN_TASKS}
        ocur = {t: sorted({w["o_cur"] for w in wins if w["task"] == t}) for t in B.SYN_TASKS}
        info = dict(split=args.split, checks=checks, lb=lb_table(wins),
                    ocur={t: v[0] for t, v in ocur.items()}, vt_ocur=ocur["vt"][0],
                    qs={t: sorted({w["qs"] for w in wins if w["task"] == t})[0] for t in B.SYN_TASKS})
        os.makedirs(os.path.join(args.out, model), exist_ok=True)
        payload = dict(model=model, split=args.split, n_windows=agg["n_windows"], clusters=agg["clusters"],
                       o_cur=info["ocur"], block_lengths=info["lb"], self_checks=checks,
                       capagg_check_max_abs=agg["capagg_check_max_abs"],
                       level={k: dict(estimate=_r(v["estimate"]), ci95=[_r(x) for x in v["ci95"]]) for k, v in agg["level"].items()},
                       paired={k: dict(a=v["a"], b=v["b"], estimate=_r(v["estimate"]), ci95=[_r(x) for x in v["ci95"]])
                               for k, v in agg["paired"].items()},
                       per_task={t: dict(level={k: dict(estimate=_r(v["estimate"]), ci95=[_r(x) for x in v["ci95"]])
                                                for k, v in a["level"].items() if "|1/4|" in k or k.startswith(("omh", "lb"))},
                                         paired={k: dict(estimate=_r(v["estimate"]), ci95=[_r(x) for x in v["ci95"]])
                                                 for k, v in a["paired"].items() if "|1/4|" in k})
                                 for t, a in per_task.items()},
                       key_format="metric|rows|policy|selector|frac|remainder|level (see module docstring)")
        with open(os.path.join(args.out, model, "aggregate.json"), "w") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)
        with open(os.path.join(args.out, model, "aggregate.md"), "w") as fh:
            fh.write(model_md(model, agg, per_task, info))
        aggs[model], per_task_all[model], infos[model] = agg, per_task, info
    dec = decide(aggs, per_task_all)
    dec["p2_cost"] = p2_costs(infos)
    with open(os.path.join(args.out, "decision.json"), "w") as fh:
        json.dump(json.loads(json.dumps(dec, default=float)), fh, indent=1, sort_keys=True)
    with open(os.path.join(args.out, "decision.md"), "w") as fh:
        fh.write(decision_md(dec, infos))
    print(json.dumps(dict(qualifying_literal=dec["qualifying_literal"], qualifying_paired=dec["qualifying_paired"],
                          negative_sentence_applies=dec["negative_sentence_applies"],
                          capagg_check={m: a["capagg_check_max_abs"] for m, a in aggs.items()})))


if __name__ == "__main__":
    main()
