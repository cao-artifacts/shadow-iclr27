"""Round-1 step S39: row-offset statistics of the anchor's exact set for Section 5.3 and App D.

Read-only, CPU. Every number that S39 writes into tex/mechanism.tex (Section 5.3/5.5), tex/appendix.tex
(App D) and tex/e2e.tex comes from the JSON this script writes, which it computes from:

  dev  b1 per-row arrays   results/pod_results/b1/<model>/*.L256.npz            (quarter position; S13's source)
  S25  per-row arrays      results/round1/S25/b7_shared/<split>/<model>/*.npz  (test and dev; quarter, pre-question
                           and late blocks; history-conditional error e^hist, history mass h, capture shares)
  S25  aggregates          results/round1/S25/b7_shared/aggregate_test.json, test/<model>/aggregate.json,
                           relative_capture_test.json, figure_data_test.json   (readings (a), (b), (c'), (vi))
  S13  row table           results/round1/S13/stage1_rows.json                   (dev causal-anchor control)

Row segments (review2 S39 method 2): row 0 (the anchor row, where the zero-order remainder is exact by
construction) on its own, then rows 1-31, 32-63, 64-127, 128-255 of the L = 256 blocks (row i = i-th query
after the anchor; every block length starts at the same query, so row i is the same in every block that
contains it). Two finer segments 1-15 and 16-31 are added only for the "beyond the first 16 rows" sentence.

Statistics: task-equal cluster means (cluster = task:sequence, item-equal inside a cluster) with a cluster
bootstrap (2000 resamples of clusters within each task, seed 202609102, b4_aggregate draw order) and a
task-stratified t interval (df = clusters - tasks), both via code/anchor/b7_stage1.Clusters; ratios and
contrasts inside the same resamples (b7_stage1.Clusters.stat); a contrast is read by the union of the two
intervals (b7_stage1.interval_reading). Quantities, m = N/64 unless stated:
  a  zero-order error of the block-first anchor's set (full output, L2 / Vmax);
  b  treatment-consistent comparison with each query's own top-m keys (an oracle that needs every query's full
     scores): both with the unselected keys dropped, ratio = first.drop / own.drop (b1 and S25 store own top-m
     only with drop, so no zero-order own column exists and the zero-order anchor error is never divided by an
     own drop error);
  c  history-conditional error e^hist = ||o_hat^hist - o^hist|| / Vmax, exact and approximate outputs both
     normalised over the history keys only (S25 field hist_zo);
  d  h_i, the history mass of the row (reported as the in-block mass 1 - h_i);
  also overlap |H_anchor cap H_i| / m and the history-conditional outside share pi_out at m = N/128.

Pre-registered reading (review2 S39 acceptance, fixed in the plan before this script ran; applied per model
and split, main text = test split, quarter position): if the union interval of first.drop/own.drop on rows
128-255 lies entirely above the union interval on rows 1-31 -> branch "rises" (sentence: "The anchor's set
serves distant rows less well than nearby ones: relative to each query's own top-$m$ keys, its error ratio rises
from X to Y."); if the two intervals overlap -> branch "holds" ("Beyond the first 16 rows, the ratio between
the error of the anchor's set and that of each query's own top-$m$ keys stays between X and Y.", X and Y = the
smallest and largest point estimate over rows 16-31, 32-63, 64-127 and 128-255). Two models: a branch is used
for the sentence only when it holds on both models; otherwise each model gets its own clause. Before this script
ran, the S13 (dev, other segments) and S25 (test, rows 1-31 vs 192-255) point estimates of the two drop errors had
been seen; the intervals of this comparison had not.

Outputs (--out, default results/round1/S39): rowseg.json (all statistics, readings, formatted paper strings),
rowseg.md (tables), figure_data.json (data of figures/fig_app_shared_capture), tab_app_decay.tex (the generated
table block of tex/appendix.tex). --apply-tex rewrites the block between the "% S39:BEGIN tab_app_decay" and
"% S39:END tab_app_decay" markers in tex/appendix.tex; --check-tex (used by the S39 hook) verifies that the block
and every paper string listed in PAPER_STRINGS occur in the tex. Deterministic: a rerun writes identical files.

Usage: source code/env.sh; python3 code/round1/S39/s39_rowseg.py --out results/round1/S39 --workers 8
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DEFAULT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO_DEFAULT, "code", "anchor"))
from b7_stage1 import Clusters, interval_reading  # noqa: E402

MODELS = ("llama", "qwen")
MODEL_NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
SEG = ((0, 1), (1, 32), (32, 64), (64, 128), (128, 256))
FINE = ((1, 16), (16, 32))
ALLSEG = SEG + FINE
T128, T64 = "f0.007812", "f0.015625"
# S25 packed field orders (code/round1/S25/b7_shared_set.py)
BASE = {"h": 0, "pi_sink": 1, "qrow": 2}
OWN = {"hist_drop": 0, "pi_in": 1, "pi_in_nosink": 2, "pi_inter": 3, "pi_inter_nosink": 4}
ANC = {"hist_zo": 0, "hist_drop": 1, "pi_out": 2, "pi_in_nosink": 3, "p_out": 4, "overlap": 5, "contrib": 6}
S25_RE = re.compile(r"^(llama|qwen)\.(.+)_(\d+)\.L(\d+)\.h(\d+)\.(quarter\.L256|late\.L256|s16064\.L256|quarter|late|s16288\.L32)\.npz$")
B1_RE = re.compile(r"^(llama|qwen)\.(.+)_(\d+)\.L(\d+)\.h(\d+)\.L256\.npz$")
WIN = {"quarter.L256": ("quarter", 256), "late.L256": ("late", 256), "s16064.L256": ("preq", 256),
       "quarter": ("quarter", 32), "late": ("late", 32), "s16288.L32": ("preq", 32)}
POS_NAMES = {"quarter": "quarter position", "preq": "block ending before the question", "late": "final block"}


def seglab(s, e):
    return f"{s}" if e - s == 1 else f"{s}-{e - 1}"


# ------------------------------------------------------------------------------------------------ loading
def _load_s25(path):
    """Only the per-row series S39 uses, as float64."""
    with np.load(path) as z:
        out = {}
        L = z["vec.rows.base"].shape[1]
        out["h"] = z["vec.rows.base"][BASE["h"]].astype(np.float64)
        out["pi_sink"] = z["vec.rows.base"][BASE["pi_sink"]].astype(np.float64)
        out["qrow"] = z["vec.rows.base"][BASE["qrow"]].astype(np.float64)
        for t in (T128, T64):
            out[f"zo.{t}"] = z[f"err.first.{t}.zo"].astype(np.float64)
            out[f"drop.{t}"] = z[f"err.first.{t}.drop"].astype(np.float64)
            out[f"own.{t}"] = z[f"err.own.{t}.drop"].astype(np.float64)
            a = z[f"vec.rows.first.{t}"].astype(np.float64)
            o = z[f"vec.rows.own.{t}"].astype(np.float64)
            out[f"ehist.{t}"] = a[ANC["hist_zo"]]
            out[f"ehist_drop.{t}"] = a[ANC["hist_drop"]]
            out[f"own_ehist_drop.{t}"] = o[OWN["hist_drop"]]
            out[f"pi_out.{t}"] = a[ANC["pi_out"]]
            out[f"overlap.{t}"] = a[ANC["overlap"]]
            out[f"anc_nosink.{t}"] = a[ANC["pi_in_nosink"]]
            out[f"own_in.{t}"] = o[OWN["pi_in"]]
            out[f"own_nosink.{t}"] = o[OWN["pi_in_nosink"]]
        out["prev.zo." + T64] = z[f"err.prev.{T64}.zo"].astype(np.float64)
        if L == 256 or "err.max4.f0.015625.zo" in z.files:
            out["max4.zo." + T64] = z[f"err.max4.{T64}.zo"].astype(np.float64)
    return out


def _load_b1(path):
    keys = {"zo." + T64: f"err.first.{T64}.anchor_only", "drop." + T64: f"err.first.{T64}.drop",
            "own." + T64: f"err.own.{T64}.drop", "prev.zo." + T64: f"err.prev.{T64}.anchor_only",
            "zo." + T128: f"err.first.{T128}.anchor_only", "drop." + T128: f"err.first.{T128}.drop",
            "own." + T128: f"err.own.{T128}.drop", "overlap." + T128: f"vec.first.{T128}.overlap_with_own",
            "outside." + T128: f"vec.first.{T128}.outside_mass", "prev_outside." + T128: f"vec.prev.{T128}.outside_mass"}
    with np.load(path) as z:
        return {k: z[v].astype(np.float64) for k, v in keys.items()}


def load_s25(pool, root, model, wins):
    paths, metas = [], []
    for p in sorted(glob.glob(os.path.join(root, model, "*.npz"))):
        mt = S25_RE.match(os.path.basename(p))
        if not mt or mt.group(6) not in wins:
            continue
        m_, task, seq, layer, head, w = mt.groups()
        pos, L = WIN[w]
        paths.append(p)
        metas.append(dict(unit=f"{m_}.{task}_{seq}.L{layer}.h{head}", task=task, seq=int(seq), pos=pos, L=L,
                          cluster=f"{task}:{seq}"))
    arrays = pool.map(_load_s25, paths, chunksize=32)
    return metas, arrays


def load_b1(pool, root, model):
    paths = sorted(glob.glob(os.path.join(root, model, "*.L256.npz")))
    metas = []
    for p in paths:
        mt = B1_RE.match(os.path.basename(p))
        m_, task, seq, layer, head = mt.groups()
        metas.append(dict(unit=f"{m_}.{task}_{seq}.L{layer}.h{head}", task=task, seq=int(seq), pos="quarter", L=256,
                          cluster=f"{task}:{seq}"))
    arrays = pool.map(_load_b1, paths, chunksize=32)
    return metas, arrays


# ------------------------------------------------------------------------------------------------ statistics
class Group:
    def __init__(self, metas, arrays):
        self.metas, self.arr = metas, arrays
        self.clusters = [m["cluster"] for m in metas]
        self.cl = Clusters(self.clusters)
        self.n = len(metas)

    def seg_matrix(self, fn, segs=ALLSEG):
        """(n_windows, n_segs) per-window segment means of the per-row series fn(a)."""
        return np.stack([[fn(a)[s:e].mean() for s, e in segs] for a in self.arr])

    def cm(self, X):
        xm, _ = self.cl.cluster_means(self.clusters, X)
        return xm

    def lin(self, X):
        est, lo, hi, tlo, thi = self.cl.linear(self.cm(X))
        out = []
        for j in range(X.shape[1]):
            d = dict(estimate=float(est[j]), ci95_boot=[float(lo[j]), float(hi[j])], ci95_t=[float(tlo[j]), float(thi[j])])
            d["union"] = [min(d["ci95_boot"][0], d["ci95_t"][0]), max(d["ci95_boot"][1], d["ci95_t"][1])]
            out.append(d)
        return out

    def stat(self, X, f):
        st = self.cl.stat(self.cm(X), f)
        st["reading"] = interval_reading(st)
        st["union"] = st["reading"]["union"]
        return st

    def info(self):
        return dict(windows=self.n, clusters=len(self.cl.names), tasks=self.cl.tasks, df_t=self.cl.df)


RELCHANGE = ("zo_N64", "drop_N64", "own_drop_N64", "zo_N128", "ehist_zo_N64", "in_block_mass", "max4_zo_N64")


def segment_series(g, name, fn):
    X = g.seg_matrix(fn)
    lin = g.lin(X)
    i1, i4 = ALLSEG.index((1, 32)), ALLSEG.index((128, 256))
    res = dict(segments={seglab(s, e): lin[j] for j, (s, e) in enumerate(ALLSEG)})
    res["contrast_128_255_minus_1_31"] = g.stat(X, lambda th: th[..., i4] - th[..., i1])
    if name in RELCHANGE:
        res["relchange_128_255_vs_1_31"] = g.stat(X, lambda th: th[..., i4] / th[..., i1] - 1)
    # per-task estimates of the contrast (task mean of the cluster means; no interval)
    xm = g.cm(X)
    res["contrast_by_task"] = {t: float(xm[gi][:, i4].mean() - xm[gi][:, i1].mean()) for t, gi in zip(g.cl.tasks, g.cl.groups)}
    return res


def ratio_block(g, num_fn, den_fn):
    """Ratio of segment means num/den (treatment-consistent columns) with CIs, and paired contrasts."""
    N, D = g.seg_matrix(num_fn), g.seg_matrix(den_fn)
    k = len(ALLSEG)
    X = np.concatenate([N, D], axis=1)
    rows = {}
    for j, (s, e) in enumerate(ALLSEG):
        st = g.stat(X, lambda th, j=j: th[..., j] / th[..., k + j])
        rows[seglab(s, e)] = st
    i1, i4 = ALLSEG.index((1, 32)), ALLSEG.index((128, 256))
    c = g.stat(X, lambda th: th[..., i4] / th[..., k + i4] - th[..., i1] / th[..., k + i1])
    return dict(segments=rows, contrast_128_255_minus_1_31=c)


def group_stats(g, has_s25):
    out = dict(info=g.info())
    ser = {
        "zo_N64": lambda a: a["zo." + T64],
        "drop_N64": lambda a: a["drop." + T64],
        "own_drop_N64": lambda a: a["own." + T64],
        "prev_zo_N64": lambda a: a["prev.zo." + T64],
        "zo_N128": lambda a: a["zo." + T128],
        "overlap_N128": lambda a: a["overlap." + T128],
    }
    if has_s25:
        ser.update({
            "ehist_zo_N64": lambda a: a["ehist." + T64],
            "ehist_zo_N128": lambda a: a["ehist." + T128],
            "err_over_h_N64": lambda a: a["zo." + T64] / a["h"],
            "in_block_mass": lambda a: 1 - a["h"],
            "pi_out_N128": lambda a: a["pi_out." + T128],
            "pi_out_N64": lambda a: a["pi_out." + T64],
            "question_rows": lambda a: a["qrow"],
            "ehist_drop_N64": lambda a: a["ehist_drop." + T64],
            "own_ehist_drop_N64": lambda a: a["own_ehist_drop." + T64],
        })
        if "max4.zo." + T64 in g.arr[0]:
            ser["max4_zo_N64"] = lambda a: a["max4.zo." + T64]
    else:
        ser.update({"outside_mass_N128": lambda a: a["outside." + T128],
                    "prev_outside_mass_N128": lambda a: a["prev_outside." + T128]})
    out["series"] = {k: segment_series(g, k, f) for k, f in ser.items()}
    out["ratio_drop_first_over_own_N64"] = ratio_block(g, lambda a: a["drop." + T64], lambda a: a["own." + T64])
    out["ratio_drop_first_over_own_N128"] = ratio_block(g, lambda a: a["drop." + T128], lambda a: a["own." + T128])
    if has_s25:
        out["ratio_hist_drop_first_over_own_N64"] = ratio_block(g, lambda a: a["ehist_drop." + T64],
                                                                lambda a: a["own_ehist_drop." + T64])
    # row-0 checks: zero-order remainder exact on the anchor row; anchor drop = own drop there
    out["row0_zo_max"] = float(max(a["zo." + T64][0] for a in g.arr))
    out["row0_drop_minus_own_maxabs"] = float(max(abs(a["drop." + T64][0] - a["own." + T64][0]) for a in g.arr))
    return out


def reading(ratio):
    """Pre-registered branch for one model: rows 128-255 vs rows 1-31, union intervals."""
    r1, r4 = ratio["segments"]["1-31"], ratio["segments"]["128-255"]
    rises = r4["union"][0] > r1["union"][1]
    later = ("16-31", "32-63", "64-127", "128-255")
    ests = [ratio["segments"][k]["estimate"] for k in later]
    return dict(branch="rises" if rises else "holds", ratio_1_31=r1["estimate"], ratio_128_255=r4["estimate"],
                union_1_31=r1["union"], union_128_255=r4["union"], ratio_1_15=ratio["segments"]["1-15"]["estimate"],
                beyond16_min=min(ests), beyond16_max=max(ests), beyond16_segments=dict(zip(later, ests)),
                paired_contrast=ratio["contrast_128_255_minus_1_31"]["estimate"],
                paired_contrast_union=ratio["contrast_128_255_minus_1_31"]["union"])


# ------------------------------------------------------------------------------------------------ figure data
def per_row(g, fn):
    """Task-equal per-row means with union intervals: fn(a) -> (L,)."""
    X = np.stack([fn(a) for a in g.arr])
    lin = g.lin(X)
    return dict(mean=[d["estimate"] for d in lin], lo=[d["union"][0] for d in lin], hi=[d["union"][1] for d in lin])


# ------------------------------------------------------------------------------------------------ formatting
def f(x, nd=4):
    """Paper style: .0252 (no leading zero), sign kept."""
    s = f"{x:.{nd}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def fs(x, nd=4):
    s = f(abs(x), nd)
    return ("+" if x >= 0 else "-") + s


def ci(u, nd=4, signed=False):
    g = fs if signed else f
    return f"[{g(u[0], nd)}, {g(u[1], nd)}]"


def pct(x):
    return f"{100 * x:.0f}"


# ------------------------------------------------------------------------------------------------ table
TABLE_ROWS = (  # (series key or ratio key, label, digits)
    ("zo_N64", "error, zero-order", 4),
    ("ratio", "drop error ratio", 2),
    ("ehist_zo_N64", r"$e^{\mathrm{hist}}$, zero-order", 4),
    ("in_block_mass", "in-block mass $1-h_i$", 3),
)
TABLE_CAPTION = (
    r"\caption{\textbf{Within-block error by distance from the anchor.} Rows of the $L=256$ blocks at the quarter "
    r"position, counted from the anchor (row $0$, the block's first query), with the block-first anchor at $m=N/64$. "
    r"Means with the five task families weighted equally and 95\% intervals over the NSEQ sequences of each split "
    r"(the union of the cluster-bootstrap and stratified $t$ intervals). The drop error ratio divides the error of the "
    r"anchor's set by that of each query's own top-$m$ keys, an oracle that needs every query's full scores, with the "
    r"unselected keys dropped in both. The history-conditional error $e^{\mathrm{hist}}$ normalizes the exact and the "
    r"approximate output over the history keys only; $1-h_i$ is the attention mass on keys inside the block. On row $0$ "
    r"the zero-order remainder is exact and the two sets coincide.}")


def cell(d, nd):
    lo, hi = d["union"]
    return f"${f(d['estimate'], nd)}$\\,{{\\scriptsize[{f(lo, nd)},{f(hi, nd)}]}}"


def table_block(stats):
    segs = [seglab(s, e) for s, e in SEG]
    info_t, info_d = stats["test"]["quarter"]["llama"]["info"], stats["dev_b1"]["quarter"]["llama"]["info"]
    assert info_t["clusters"] == info_d["clusters"]
    L = []
    L.append("% S39:BEGIN tab_app_decay (generated by code/round1/S39/s39_rowseg.py --apply-tex; edit the script, not this block)")
    L.append("\\begin{table}[t]")
    L.append("\\centering")
    L.append(TABLE_CAPTION.replace("NSEQ", str(info_t["clusters"])))
    L.append("\\label{tab:app_decay}")
    L.append("\\vspace{2mm}")
    L.append("\\resizebox{\\linewidth}{!}{%")
    L.append("\\begin{tabular}{lccccc}")
    L.append("\\toprule")
    L.append("Quantity & Row $0$ & Rows $1$--$31$ & Rows $32$--$63$ & Rows $64$--$127$ & Rows $128$--$255$ \\\\")
    for m in MODELS:
        for split, key in (("test", "test"), ("development", "dev")):
            L.append("\\midrule")
            L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{MODEL_NAMES[m]}, {split} split}}}} \\\\")
            for sk, lab, nd in TABLE_ROWS:
                if key == "dev" and sk in ("ehist_zo_N64", "in_block_mass"):
                    src = stats["dev"]["quarter"][m]
                else:
                    src = stats["test" if key == "test" else "dev_b1"]["quarter"][m]
                if sk == "ratio":
                    ds = [src["ratio_drop_first_over_own_N64"]["segments"][s] for s in segs]
                    cells = ["$1$"] + [cell(d, nd) for d in ds[1:]]
                else:
                    ds = [src["series"][sk]["segments"][s] for s in segs]
                    cells = [cell(d, nd) for d in ds]
                    if sk in ("zo_N64", "ehist_zo_N64") and max(abs(ds[0]["estimate"]), *map(abs, ds[0]["union"])) < 5e-6:
                        cells[0] = "$0$"
                L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}%")
    L.append("}")
    L.append("\\end{table}")
    L.append("% S39:END tab_app_decay")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--apply-tex", action="store_true")
    ap.add_argument("--check-tex", default=None, help="tex dir to verify the generated table and paper strings against")
    ap.add_argument("--tex-only", action="store_true", help="read <out>/rowseg.json instead of recomputing (apply/check only)")
    args = ap.parse_args()
    R = lambda *p: os.path.join(args.repo, *p)  # noqa: E731
    out = args.out or R("results", "round1", "S39")
    os.makedirs(out, exist_ok=True)
    if args.tex_only:
        res = json.load(open(os.path.join(out, "rowseg.json")))
        tb = table_block(res["stats"])
        if args.apply_tex:
            apply_block(R("tex", "appendix.tex"), tb)
        rc = check_tex(args.check_tex, tb, res["paper"]) if args.check_tex else 0
        sys.exit(rc)

    stats = dict(test={}, dev={}, dev_b1={})
    fig = {}
    s25root = R("results", "round1", "S25", "b7_shared")
    with Pool(args.workers) as pool:
        for m in MODELS:
            for split in ("test", "dev"):
                metas, arrays = load_s25(pool, os.path.join(s25root, split), m, ("quarter.L256", "late.L256", "s16064.L256"))
                for pos in ("quarter", "preq", "late"):
                    sel = [i for i, x in enumerate(metas) if x["pos"] == pos]
                    g = Group([metas[i] for i in sel], [arrays[i] for i in sel])
                    stats[split].setdefault(pos, {})[m] = group_stats(g, True)
                    if split == "test" and pos == "quarter":
                        fig.setdefault(m, {})["capture_L256_quarter"] = {
                            "anchor": per_row(g, lambda a: 1 - a["pi_out." + T128]),
                            "own": per_row(g, lambda a: a["own_in." + T128]),
                            "anchor_nosink": per_row(g, lambda a: a["anc_nosink." + T128]),
                            "own_nosink": per_row(g, lambda a: a["own_nosink." + T128])}
                    if split == "dev" and pos == "quarter":
                        dev_quarter = (metas, arrays, sel)
                del arrays
                if split == "dev":
                    dq_metas, dq_arrays, dq_sel = dev_quarter
            # dev b1 (S13's source) and cross-check against the S25 dev quarter blocks
            bm, ba = load_b1(pool, R("results", "pod_results", "b1"), m)
            gb = Group(bm, ba)
            stats["dev_b1"].setdefault("quarter", {})[m] = group_stats(gb, False)
            s25_by_unit = {dq_metas[i]["unit"]: dq_arrays[i] for i in dq_sel}
            diffs = {}
            for k in ("zo." + T64, "drop." + T64, "own." + T64, "zo." + T128, "overlap." + T128):
                d = [float(np.abs(a[k] - s25_by_unit[x["unit"]][k]).max()) for x, a in zip(bm, ba)]
                diffs[k] = dict(max=max(d), windows_over_1e5=int(sum(v > 1e-5 for v in d)), windows=len(d))
            stats["dev_b1"]["quarter"][m]["cross_check_vs_S25_dev"] = diffs
            del ba, dq_arrays, s25_by_unit
            # L = 32 blocks (test, quarter + late pooled): capture share by row for the figure
            metas, arrays = load_s25(pool, os.path.join(s25root, "test"), m, ("quarter", "late"))
            g = Group(metas, arrays)
            fig[m]["capture_L32_quarter_late"] = {
                "anchor": per_row(g, lambda a: 1 - a["pi_out." + T128]),
                "own": per_row(g, lambda a: a["own_in." + T128]),
                "anchor_nosink": per_row(g, lambda a: a["anc_nosink." + T128]),
                "own_nosink": per_row(g, lambda a: a["own_nosink." + T128])}
            fig[m]["capture_L32_quarter_late_info"] = g.info()
            del arrays

    # ---------------------------------------------------------------- readings (pre-registered, see docstring)
    readings = {}
    for split, src in (("test", "test"), ("dev", "dev_b1")):
        per = {m: reading(stats[src]["quarter"][m]["ratio_drop_first_over_own_N64"]) for m in MODELS}
        both = {per[m]["branch"] for m in MODELS}
        readings[split] = dict(per_model=per, branch=both.pop() if len(both) == 1 else "mixed")
    # the same rule applied, descriptively, to the other positions (not part of the pre-registered main-text reading)
    readings["other_positions"] = {}
    for split in ("test", "dev"):
        for pos in ("preq", "late"):
            per = {m: reading(stats[split][pos][m]["ratio_drop_first_over_own_N64"]) for m in MODELS}
            readings["other_positions"][f"{split}.{pos}"] = {m: per[m]["branch"] for m in MODELS}

    # ---------------------------------------------------------------- S25 numbers used by S39 (read, not recomputed)
    a25 = json.load(open(os.path.join(s25root, "aggregate_test.json")))
    a25d = json.load(open(os.path.join(s25root, "aggregate_dev.json")))
    b1agg = json.load(open(R("results", "b1", "aggregate.json")))
    rel = json.load(open(os.path.join(s25root, "relative_capture_test.json")))
    fd25 = json.load(open(os.path.join(s25root, "figure_data_test.json")))
    per25 = {m: json.load(open(os.path.join(s25root, "test", m, "aggregate.json"))) for m in MODELS}
    s13 = json.load(open(R("results", "round1", "S13", "stage1_rows.json")))

    num = {}
    for m in MODELS:
        ra = a25["readings"]["a"]["per_model"][m]
        ss = per25[m]["shared_set"]["ql.L32"]["first"][T128]
        rb = a25["readings"]["b"]["per_model"][m]
        rc_q = a25["readings"]["c_prime"]["quarter"]["per_model"][m]
        rc_p = a25["readings"]["c_prime"]["preq"]["per_model"][m]
        viq = per25[m]["vi"]["quarter"]
        vil = per25[m]["vi"]["late"]
        cq = [ss["capture_quartiles"][i]["estimate"] for i in range(4)]
        num[m] = dict(
            capture_median=ra["a2_capture_median"], capture_median_ci=ss["capture_median"]["median_ci95_boot"],
            capture_q1=cq[0], capture_q4=cq[3], capture_lt_half=ss["capture_gt_half_outside"],
            pi_sink_median=ra["pi_sink_median"], sink_share_of_capture=ra["sink_share_of_capture_median"],
            anchor_nosink_capture=rel[m]["N/128"]["anchor_nosink_capture_median"],
            own_nosink_capture=rel[m]["N/128"]["own_nosink_capture_median"],
            rel_capture_nosink=rel[m]["N/128"]["ratio_nosink_median"],
            persistence_nosink=ra["a1_persistence_nosink_top32_top2m_weighted"],
            persistence_sink=ra["persistence_sink_kept"],
            drift_quarter=rb["quarter"]["plain_quartiles"], drift_quarter_ratio=rb["quarter"]["q3_over_q1"],
            drift_quarter_ratio_ci=rb["quarter"]["q3_over_q1_ci95_boot"],
            drift_late=rb["late"]["plain_quartiles"], drift_late_ratio=rb["late"]["q3_over_q1"],
            drift_preq=rb["preq"]["plain_quartiles"], drift_preq_ratio=rb["preq"]["q3_over_q1"],
            drift_preq_ratio_ci=rb["preq"]["q3_over_q1_ci95_boot"],
            max4_late_N64=rb["max4_reduction_late"]["N/64"]["estimate"],
            max4_late_N64_ci=rb["max4_reduction_late"]["N/64"]["ci95_boot"],
            vi_quarter=dict(D0=rc_q["vi_D0"], D32=rc_q["vi_D32"], D96=rc_q["vi_D96"], D224=rc_q["vi_D224"],
                            prev=rc_q["vi_prev"], diff=rc_q["vi_D224_minus_D0"], diff_union=rc_q["vi_D224_minus_D0_union"],
                            monotone=rc_q["vi_monotone"]),
            vi_preq=dict(D0=rc_p["vi_D0"], D224=rc_p["vi_D224"], diff=rc_p["vi_D224_minus_D0"],
                         diff_union=rc_p["vi_D224_minus_D0_union"], monotone=rc_p["vi_monotone"]),
            vi_late=dict(D0=vil["R.N/64.full_zo"]["means"]["D0"]["estimate"],
                         D224=vil["R.N/64.full_zo"]["means"]["D224"]["estimate"],
                         diff=vil["R.N/64.full_zo"]["D224-D0"]["estimate"],
                         diff_union=vil["R.N/64.full_zo"]["D224-D0"]["reading"]["union"]),
            vi_quarter_R2=dict(row32=viq["R2.N/64.full_zo"]["means"]["row32"]["estimate"],
                               row0=viq["R2.N/64.full_zo"]["means"]["row0"]["estimate"],
                               diff=viq["R2.N/64.full_zo"]["row0-row32"]["estimate"],
                               diff_union=viq["R2.N/64.full_zo"]["row0-row32"]["reading"]["union"]),
            s13_causal_by_segment=s13["models"][m]["causal_anchor_outside_mass_by_segment"]["1/128"],
            dev_drift_quarter=a25d["readings"]["b"]["per_model"][m]["quarter"]["plain_quartiles"],
            dev_drift_quarter_ratio=a25d["readings"]["b"]["per_model"][m]["quarter"]["q3_over_q1"],
            dev_drift_quarter_ratio_ci=a25d["readings"]["b"]["per_model"][m]["quarter"]["q3_over_q1_ci95_boot"],
            pers_rank1_sink=ss["persistence"]["sink_kept.top_2m.pa_weighted.1"]["estimate"],
            pers_rank1_nosink=ss["persistence"]["sink_removed.top_2m.pa_weighted.1"]["estimate"],
            rel_capture_sink=ss["relative_capture_median"]["median"],
            # b1 dev L = 32, m = N/128, zero-order ("anchor_only"): block-first vs preceding query (length_anchor_table)
            b1_first_vs_prev_L32_N128=[float(next(r for r in b1agg["length_anchor_table"]
                                                  if r[:4] == [m, 32, an, "anchor_only"])[5].split("/")[0])
                                       for an in ("first", "prev")],
        )
        # persistence histogram (sink positions removed from the anchor ranking; own top-2m; ranks 1-32),
        # 20 bins of width .05 merged into four classes of eight or nine values k/32 each
        h = np.asarray(fd25[m]["persistence_hist_first_N128_L32_quarter_late"]["sink_removed.top_2m.1-32"], float)
        hk = np.asarray(fd25[m]["persistence_hist_first_N128_L32_quarter_late"]["sink_kept.top_2m.1-32"], float)
        fig[m]["persistence_classes"] = dict(
            edges=[0, .25, .5, .75, 1.0], sink_removed=(h.reshape(4, 5).sum(1) / h.sum()).tolist(),
            sink_kept=(hk.reshape(4, 5).sum(1) / hk.sum()).tolist(), keys=int(h.sum()),
            weighted_mean_sink_removed=ra["a1_persistence_nosink_top32_top2m_weighted"],
            weighted_mean_sink_kept=ra["persistence_sink_kept"])
        fig[m]["drift_L32_N64_zo"] = {pos: {an: fd25[m]["quartile_error_curves_L32_N64_zo"][pos][an]
                                            for an in ("first", "max4")} for pos in ("quarter", "preq", "late")}

    # pre-question block: E = 16320 for every captured synthetic item; distance E -> question start
    for m, run in (("llama", "fd_llama3b_16k"), ("qwen", "fd_qwen8b_16k")):
        qs = {r["seq_id"]: int(r["question_start"]) for r in json.load(open(R("data", "wl", run, "meta.json")))}
        items = sorted({re.match(r"^\w+\.(.+_\d+)\.L", os.path.basename(p)).group(1)
                        for sp in ("test", "dev") for p in glob.glob(os.path.join(s25root, sp, m, "*.s16064.L256.npz"))})
        gap = {it: qs[it] - 16320 for it in items}
        num[m]["preq_gap_tokens"] = dict(min=min(gap.values()), max=max(gap.values()), items=len(items),
                                         by_task={t: sorted({v for k, v in gap.items() if k.startswith(t + "_")})
                                                  for t in ("niah", "vt", "fwe")})

    # max |prev - first| of the dev outside mass over rows >= 1 (S13 segments), N/128 and N/64
    for m in MODELS:
        mx = 0.0
        for fr in ("1/128", "1/64"):
            for r in s13["models"][m]["causal_anchor_outside_mass_by_segment"][fr]:
                if r["rows"] != "0":
                    mx = max(mx, abs(r["prev_minus_first"]["estimate"]))
        num[m]["s13_prev_minus_first_outside_max_rows_ge1"] = mx

    # qualitative statements the S39 text makes; each must hold on the data (checked, recorded, asserted)
    def rd(split, pos, m, key, ser=True):
        g = stats[split][pos][m]
        return (g["series"][key] if ser else g[key])["contrast_128_255_minus_1_31"]["reading"]
    ra_ = a25["readings"]["a"]
    claims = dict(
        zo_falls_quarter=all(rd(k, "quarter", m, "zo_N64")["below_zero"] for k in ("test", "dev_b1") for m in MODELS),
        inblock_rises_quarter=all(rd(k, "quarter", m, "in_block_mass")["above_zero"] for k in ("test", "dev") for m in MODELS),
        ehist_N64_rises_quarter=all(rd(k, "quarter", m, "ehist_zo_N64")["above_zero"] for k in ("test", "dev") for m in MODELS),
        ehist_N128_test_llama_contains0_qwen_above0=(rd("test", "quarter", "llama", "ehist_zo_N128")["contains_zero"]
                                                     and rd("test", "quarter", "qwen", "ehist_zo_N128")["above_zero"]),
        ehist_N128_dev_contains0=all(rd("dev", "quarter", m, "ehist_zo_N128")["contains_zero"] for m in MODELS),
        own_and_anchor_drop_fall=all(stats["test"]["quarter"][m]["series"][k]["relchange_128_255_vs_1_31"]["reading"]["below_zero"]
                                     for m in MODELS for k in ("drop_N64", "own_drop_N64")),
        overlap_falls=all(rd(k, "quarter", m, "overlap_N128")["below_zero"] for k in ("test", "dev_b1") for m in MODELS),
        vi_D224_above_D0_all_positions=all(num[m][k]["diff_union"][0] > 0 for m in MODELS
                                           for k in ("vi_quarter", "vi_preq", "vi_late", "vi_quarter_R2")),
        vi_monotone_qwen_not_llama=(num["qwen"]["vi_quarter"]["monotone"] and not num["llama"]["vi_quarter"]["monotone"]),
        ratio_holds_quarter_both_splits=readings["test"]["branch"] == "holds" and readings["dev"]["branch"] == "holds",
        ratio_rises_late=all(readings["other_positions"]["test.late"][m] == "rises" for m in MODELS),
        ratio_preq_llama_holds_qwen_rises=readings["other_positions"]["test.preq"] == {"llama": "holds", "qwen": "rises"},
        late_zo_rises=all(rd("test", "late", m, "zo_N64")["above_zero"] for m in MODELS),
        late_max4_flat=all(rd("test", "late", m, "max4_zo_N64")["contains_zero"] for m in MODELS),
        rule_a_fails=(not ra_["block_shared_set"] and ra_["per_model"]["llama"]["a2_pass"] and ra_["per_model"]["llama"]["a3_pass"]
                      and not ra_["per_model"]["llama"]["a1_pass"]
                      and not any(ra_["per_model"]["qwen"][k] for k in ("a1_pass", "a2_pass", "a3_pass"))),
        drift_quarter_test_flat=all(a25["readings"]["b"]["per_model"][m]["quarter"]["flat"] for m in MODELS),
        drift_quarter_dev_llama_rises=a25d["readings"]["b"]["per_model"]["llama"]["quarter"]["rises"],
        drift_preq_and_late_rise=all(a25["readings"]["b"]["per_model"][m][p_]["rises"] for m in MODELS for p_ in ("preq", "late")),
        max4_sentence_allowed=a25["readings"]["b"]["max4_sentence_allowed"],
        drift_not_attributed_to_question=not a25["readings"]["b"]["attribute_rise_to_question_start"],
        prev_first_outside_below_01=all(num[m]["s13_prev_minus_first_outside_max_rows_ge1"] < .01 for m in MODELS),
    )
    bad = [k for k, v in claims.items() if not v]
    assert not bad, f"claims not supported by the data: {bad}"
    res = dict(stats=stats, readings=readings, s25_numbers=num, claims=claims,
               segments=[seglab(s, e) for s, e in ALLSEG],
               notes=dict(ratio="first.drop / own.drop (both with the unselected keys dropped; treatment-consistent)",
                          splits="test = S25 test (seq 4-7), dev = b1 per-row npz for errors/overlap and S25 dev for "
                                 "e^hist and h (same windows; cross-checked)"))
    res["_fig_persist"] = {m: fig[m]["persistence_classes"]["sink_removed"] for m in MODELS}
    res["paper"] = paper_strings(res)
    del res["_fig_persist"]
    with open(os.path.join(out, "rowseg.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    with open(os.path.join(out, "figure_data.json"), "w") as fh:
        json.dump(fig, fh, indent=1, sort_keys=True)
    for key in ("test", "dev_b1"):
        for m in MODELS:
            g = stats[key]["quarter"][m]
            r0 = g["ratio_drop_first_over_own_N64"]["segments"]["0"]["estimate"]
            assert abs(r0 - 1) < 1e-4, (key, m, r0)
            assert g["row0_zo_max"] < 5e-6, (key, m)
    tb = table_block(stats)
    with open(os.path.join(out, "tab_app_decay.tex"), "w") as fh:
        fh.write(tb)
    with open(os.path.join(out, "rowseg.md"), "w") as fh:
        fh.write(markdown(res))
    if args.apply_tex:
        apply_block(R("tex", "appendix.tex"), tb)
    rc = 0
    if args.check_tex:
        rc = check_tex(args.check_tex, tb, res["paper"])
    print(json.dumps(dict(out=out, readings={k: v["branch"] for k, v in readings.items() if "branch" in v},
                          other_positions=readings["other_positions"], check_rc=rc)))
    sys.exit(rc)


# ------------------------------------------------------------------------------------------------ paper strings
def paper_strings(res):
    """Formatted strings as they appear in the tex (the hook checks that each occurs)."""
    st, num = res["stats"], res["s25_numbers"]
    P = {}
    for m in MODELS:
        t = st["test"]["quarter"][m]
        tp = st["test"]["preq"][m]
        tl = st["test"]["late"][m]
        d = st["dev_b1"]["quarter"][m]
        dd = st["dev"]["quarter"][m]
        s = t["series"]
        r = t["ratio_drop_first_over_own_N64"]["segments"]
        rd = d["ratio_drop_first_over_own_N64"]["segments"]
        rt = res["readings"]["test"]["per_model"][m]
        rdv = res["readings"]["dev"]["per_model"][m]
        P[m] = dict(
            clusters_test=t["info"]["clusters"], clusters_dev=d["info"]["clusters"], blocks_test=t["info"]["windows"],
            blocks_dev=d["info"]["windows"], clusters_preq=tp["info"]["clusters"],
            zo_1_31=f(s["zo_N64"]["segments"]["1-31"]["estimate"]),
            zo_128_255=f(s["zo_N64"]["segments"]["128-255"]["estimate"]),
            zo_contrast=fs(s["zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            zo_contrast_ci=ci(s["zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            ehist_1_31=f(s["ehist_zo_N64"]["segments"]["1-31"]["estimate"]),
            ehist_128_255=f(s["ehist_zo_N64"]["segments"]["128-255"]["estimate"]),
            ehist_contrast=fs(s["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            ehist_contrast_ci=ci(s["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            ehist_contrast_reading=s["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["reading"],
            ehist128_contrast=fs(s["ehist_zo_N128"]["contrast_128_255_minus_1_31"]["estimate"]),
            ehist128_contrast_ci=ci(s["ehist_zo_N128"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            ehist128_contrast_reading=s["ehist_zo_N128"]["contrast_128_255_minus_1_31"]["reading"],
            inblock_1_31=f(s["in_block_mass"]["segments"]["1-31"]["estimate"], 2),
            inblock_128_255=f(s["in_block_mass"]["segments"]["128-255"]["estimate"], 2),
            ratio_1_15=f(r["1-15"]["estimate"], 2), ratio_1_31=f(r["1-31"]["estimate"], 2),
            ratio_128_255=f(r["128-255"]["estimate"], 2),
            ratio_1_31_ci=ci(r["1-31"]["union"], 2), ratio_128_255_ci=ci(r["128-255"]["union"], 2),
            ratio_beyond16=[f(rt["beyond16_min"], 2), f(rt["beyond16_max"], 2)],
            ratio_dev_1_31=f(rd["1-31"]["estimate"], 2), ratio_dev_128_255=f(rd["128-255"]["estimate"], 2),
            ratio_dev_1_15=f(rd["1-15"]["estimate"], 2),
            ratio_dev_beyond16=[f(rdv["beyond16_min"], 2), f(rdv["beyond16_max"], 2)],
            own_drop_relchange=pct(-s["own_drop_N64"]["relchange_128_255_vs_1_31"]["estimate"]),
            drop_relchange=pct(-s["drop_N64"]["relchange_128_255_vs_1_31"]["estimate"]),
            overlap_1_31=f(s["overlap_N128"]["segments"]["1-31"]["estimate"], 2),
            overlap_128_255=f(s["overlap_N128"]["segments"]["128-255"]["estimate"], 2),
            pi_out_1_31=f(s["pi_out_N128"]["segments"]["1-31"]["estimate"], 2),
            pi_out_128_255=f(s["pi_out_N128"]["segments"]["128-255"]["estimate"], 2),
            pi_out_row0=f(s["pi_out_N128"]["segments"]["0"]["estimate"], 2),
            dev_zo_1_31=f(d["series"]["zo_N64"]["segments"]["1-31"]["estimate"]),
            dev_zo_128_255=f(d["series"]["zo_N64"]["segments"]["128-255"]["estimate"]),
            dev_ehist_contrast=fs(dd["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            dev_ehist_contrast_ci=ci(dd["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            preq_zo_1_31=f(tp["series"]["zo_N64"]["segments"]["1-31"]["estimate"]),
            preq_zo_128_255=f(tp["series"]["zo_N64"]["segments"]["128-255"]["estimate"]),
            preq_zo_contrast_ci=ci(tp["series"]["zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            preq_ehist_contrast=fs(tp["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            preq_ehist_contrast_ci=ci(tp["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            late_zo_1_31=f(tl["series"]["zo_N64"]["segments"]["1-31"]["estimate"]),
            late_zo_128_255=f(tl["series"]["zo_N64"]["segments"]["128-255"]["estimate"]),
            late_zo_contrast_ci=ci(tl["series"]["zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            late_ehist_contrast=fs(tl["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            late_ehist_contrast_ci=ci(tl["series"]["ehist_zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            late_qrows_128_255=f(tl["series"]["question_rows"]["segments"]["128-255"]["estimate"], 2),
            late_ratio_1_31=f(tl["ratio_drop_first_over_own_N64"]["segments"]["1-31"]["estimate"], 2),
            late_ratio_128_255=f(tl["ratio_drop_first_over_own_N64"]["segments"]["128-255"]["estimate"], 2),
            late_ratio_1_31_ci=ci(tl["ratio_drop_first_over_own_N64"]["segments"]["1-31"]["union"], 2),
            late_ratio_128_255_ci=ci(tl["ratio_drop_first_over_own_N64"]["segments"]["128-255"]["union"], 2),
            preq_ratio_1_31=f(tp["ratio_drop_first_over_own_N64"]["segments"]["1-31"]["estimate"], 2),
            preq_ratio_128_255=f(tp["ratio_drop_first_over_own_N64"]["segments"]["128-255"]["estimate"], 2),
            late_max4_1_31=f(tl["series"]["max4_zo_N64"]["segments"]["1-31"]["estimate"]),
            late_max4_128_255=f(tl["series"]["max4_zo_N64"]["segments"]["128-255"]["estimate"]),
            late_zo_contrast=fs(tl["series"]["zo_N64"]["contrast_128_255_minus_1_31"]["estimate"]),
            late_max4_contrast_ci=ci(tl["series"]["max4_zo_N64"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            ehist_by_task={k: fs(v) for k, v in s["ehist_zo_N64"]["contrast_by_task"].items()},
            ratio_hist_1_31=f(t["ratio_hist_drop_first_over_own_N64"]["segments"]["1-31"]["estimate"], 2),
            ratio_hist_128_255=f(t["ratio_hist_drop_first_over_own_N64"]["segments"]["128-255"]["estimate"], 2),
            ratio_hist_1_31_ci=ci(t["ratio_hist_drop_first_over_own_N64"]["segments"]["1-31"]["union"], 2),
            ratio_hist_128_255_ci=ci(t["ratio_hist_drop_first_over_own_N64"]["segments"]["128-255"]["union"], 2),
            ratio_N128_1_31=f(t["ratio_drop_first_over_own_N128"]["segments"]["1-31"]["estimate"], 2),
            ratio_N128_128_255=f(t["ratio_drop_first_over_own_N128"]["segments"]["128-255"]["estimate"], 2),
            dev_overlap_1_31=f(d["series"]["overlap_N128"]["segments"]["1-31"]["estimate"], 2),
            dev_overlap_128_255=f(d["series"]["overlap_N128"]["segments"]["128-255"]["estimate"], 2),
            dev_ehist128_contrast_ci=ci(dd["series"]["ehist_zo_N128"]["contrast_128_255_minus_1_31"]["union"], signed=True),
            dev_inblock_1_31=f(dd["series"]["in_block_mass"]["segments"]["1-31"]["estimate"], 2),
            dev_inblock_128_255=f(dd["series"]["in_block_mass"]["segments"]["128-255"]["estimate"], 2),
            pi_out_N64_1_31=f(s["pi_out_N64"]["segments"]["1-31"]["estimate"], 2),
            pi_out_N64_128_255=f(s["pi_out_N64"]["segments"]["128-255"]["estimate"], 2),
            late_pi_out_1_31=f(tl["series"]["pi_out_N128"]["segments"]["1-31"]["estimate"], 2),
            late_pi_out_128_255=f(tl["series"]["pi_out_N128"]["segments"]["128-255"]["estimate"], 2),
        )
        n = num[m]
        P[m].update(
            capture_median=f(n["capture_median"], 2), capture_q1=f(n["capture_q1"], 2), capture_q4=f(n["capture_q4"], 2),
            capture_lt_half=pct(n["capture_lt_half"]),
            pi_sink=f(n["pi_sink_median"], 2), sink_share_capture=f(n["sink_share_of_capture"], 2),
            anchor_nosink=f(n["anchor_nosink_capture"], 2), own_nosink=f(n["own_nosink_capture"], 2),
            rel_nosink=f(n["rel_capture_nosink"], 2),
            persistence_nosink=f(n["persistence_nosink"], 2), persistence_sink=f(n["persistence_sink"], 2),
            drift_quarter=[f(x) for x in n["drift_quarter"]], drift_quarter_ratio=f(n["drift_quarter_ratio"], 2),
            drift_quarter_ratio_ci=ci(n["drift_quarter_ratio_ci"], 2),
            drift_late=[f(x) for x in n["drift_late"]], drift_late_ratio=f(n["drift_late_ratio"], 2),
            drift_preq=[f(x) for x in n["drift_preq"]], drift_preq_ratio=f(n["drift_preq_ratio"], 2),
            drift_preq_ratio_ci=ci(n["drift_preq_ratio_ci"], 2),
            max4_late=pct(n["max4_late_N64"]), max4_late_ci=f"[{pct(n['max4_late_N64_ci'][0])}, {pct(n['max4_late_N64_ci'][1])}]",
            vi_D0=f(n["vi_quarter"]["D0"]), vi_D32=f(n["vi_quarter"]["D32"]), vi_D96=f(n["vi_quarter"]["D96"]),
            vi_D224=f(n["vi_quarter"]["D224"]), vi_prev=f(n["vi_quarter"]["prev"]),
            vi_diff=f(n["vi_quarter"]["diff"]), vi_diff_ci=ci(n["vi_quarter"]["diff_union"]),
            vi_monotone=n["vi_quarter"]["monotone"],
            vi_preq_diff=f(n["vi_preq"]["diff"]), vi_preq_diff_ci=ci(n["vi_preq"]["diff_union"]),
            vi_late_D0=f(n["vi_late"]["D0"]), vi_late_D224=f(n["vi_late"]["D224"]),
            vi_R2_row32=f(n["vi_quarter_R2"]["row32"]), vi_R2_row0=f(n["vi_quarter_R2"]["row0"]),
            vi_R2_diff=f(n["vi_quarter_R2"]["diff"]), vi_R2_diff_ci=ci(n["vi_quarter_R2"]["diff_union"]),
            prev_first_outside_max=f(n["s13_prev_minus_first_outside_max_rows_ge1"], 4),
            preq_gap=[n["preq_gap_tokens"]["min"], n["preq_gap_tokens"]["max"]],
            dev_drift_quarter=[f(x) for x in n["dev_drift_quarter"]], dev_drift_quarter_ratio=f(n["dev_drift_quarter_ratio"], 2),
            dev_drift_quarter_ratio_ci=ci(n["dev_drift_quarter_ratio_ci"], 2),
            drift_late_ratio_s=f(n["drift_late_ratio"], 2),
            pers_rank1_sink=f(n["pers_rank1_sink"], 2), pers_rank1_nosink=f(n["pers_rank1_nosink"], 2),
            rel_capture_sink=f(n["rel_capture_sink"], 2),
            b1_first_L32_N128=f(n["b1_first_vs_prev_L32_N128"][0]), b1_prev_L32_N128=f(n["b1_first_vs_prev_L32_N128"][1]),
            persist_classes=[f(x, 2) for x in res["_fig_persist"][m]],
        )
    return P


def markdown(res):
    L = ["# S39 row-offset statistics (generated by code/round1/S39/s39_rowseg.py)", ""]
    for split, key in (("test (S25)", "test"), ("dev (S25; e^hist, h)", "dev"), ("dev (b1 per-row npz)", "dev_b1")):
        for pos in ("quarter", "preq", "late"):
            if pos not in res["stats"][key]:
                continue
            for m in MODELS:
                g = res["stats"][key][pos][m]
                inf = g["info"]
                L.append(f"## {split}, {pos}, {MODEL_NAMES[m]}: {inf['windows']} blocks, {inf['clusters']} clusters, "
                         f"df_t {inf['df_t']}")
                L.append("| series | " + " | ".join(res["segments"]) + " | (128-255)-(1-31) [union] | reading |")
                L.append("|---|" + "---|" * (len(res["segments"]) + 2))
                for k, v in g["series"].items():
                    c = v["contrast_128_255_minus_1_31"]
                    rd = "above 0" if c["reading"]["above_zero"] else "below 0" if c["reading"]["below_zero"] else "contains 0"
                    L.append(f"| {k} | " + " | ".join(f"{v['segments'][s]['estimate']:.4f} [{v['segments'][s]['union'][0]:.4f}, "
                                                        f"{v['segments'][s]['union'][1]:.4f}]" for s in res["segments"]) +
                             f" | {c['estimate']:+.4f} [{c['union'][0]:+.4f}, {c['union'][1]:+.4f}] | {rd} |")
                for rk in ("ratio_drop_first_over_own_N64", "ratio_drop_first_over_own_N128", "ratio_hist_drop_first_over_own_N64"):
                    if rk not in g:
                        continue
                    v = g[rk]
                    c = v["contrast_128_255_minus_1_31"]
                    rd = "above 0" if c["reading"]["above_zero"] else "below 0" if c["reading"]["below_zero"] else "contains 0"
                    L.append(f"| {rk} | " + " | ".join(f"{v['segments'][s]['estimate']:.3f} [{v['segments'][s]['union'][0]:.3f}, "
                                                         f"{v['segments'][s]['union'][1]:.3f}]" for s in res["segments"]) +
                             f" | {c['estimate']:+.3f} [{c['union'][0]:+.3f}, {c['union'][1]:+.3f}] | {rd} |")
                L.append(f"row 0: zero-order error max {g['row0_zo_max']:.1e}; |anchor drop - own drop| max "
                         f"{g['row0_drop_minus_own_maxabs']:.1e}")
                if "cross_check_vs_S25_dev" in g:
                    L.append("cross-check b1 vs S25 dev (per-row max |diff|): " + ", ".join(
                        f"{k} {v['max']:.1e} ({v['windows_over_1e5']}/{v['windows']} windows > 1e-5)"
                        for k, v in g["cross_check_vs_S25_dev"].items()))
                L.append("")
    L.append("## Pre-registered reading (drop error ratio, rows 128-255 vs rows 1-31, union intervals)")
    for split, r in res["readings"].items():
        if split == "other_positions":
            L.append(f"- same rule, other positions (descriptive): {r}")
            continue
        L.append(f"- {split}: branch **{r['branch']}**")
        for m, v in r["per_model"].items():
            L.append(f"  - {m}: {v['branch']}; 1-31 {v['ratio_1_31']:.3f} {v['union_1_31']}, 128-255 {v['ratio_128_255']:.3f} "
                     f"{v['union_128_255']}; 1-15 {v['ratio_1_15']:.3f}; rows>=16 segments {v['beyond16_segments']} -> "
                     f"[{v['beyond16_min']:.3f}, {v['beyond16_max']:.3f}]; paired contrast {v['paired_contrast']:+.3f} "
                     f"{v['paired_contrast_union']}")
    L.append("")
    L.append("## Paper strings")
    L.append("```json")
    L.append(json.dumps(res["paper"], indent=1, sort_keys=True))
    L.append("```")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ tex
BEGIN, END = "% S39:BEGIN tab_app_decay", "% S39:END tab_app_decay"


def apply_block(path, block):
    tex = open(path).read()
    i = tex.index(BEGIN)
    j = tex.index(END, i) + len(END) + 1
    open(path, "w").write(tex[:i] + block + tex[j:])


def tex_expectations(P):
    """Substrings (compared with all whitespace removed) that the S39 text must contain, per tex file."""
    L, Q = P["llama"], P["qwen"]
    both = lambda fmt: [fmt(L), fmt(Q)]  # noqa: E731
    mech, app = [], []
    # Section 5.3 (test split, quarter position, L = 256, m = N/64 unless stated)
    mech += [f"the {L['clusters_test']} test sequences"]
    mech += both(lambda x: f"from ${x['zo_1_31']}$ to ${x['zo_128_255']}$")
    mech += both(lambda x: f"from ${x['inblock_1_31']}$ to ${x['inblock_128_255']}$")
    mech += both(lambda x: f"${x['ehist_contrast']}$ ${x['ehist_contrast_ci']}$")
    mech += both(lambda x: f"from ${x['vi_D0']}$ to ${x['vi_D224']}$")
    mech += both(lambda x: f"${x['vi_diff']}$ ${x['vi_diff_ci']}$")
    mech += [f"(${L['vi_prev']}$ and ${Q['vi_prev']}$)"]
    mech += both(lambda x: f"between ${x['ratio_beyond16'][0]}$ and ${x['ratio_beyond16'][1]}$")
    mech += [f"it is ${L['ratio_1_15']}$ and ${Q['ratio_1_15']}$ on rows 1 to 15",
             f"by ${L['own_drop_relchange']}\\%$ and ${Q['own_drop_relchange']}\\%$"]
    mech += [f"from ${L['overlap_1_31']}$ on rows 1 to 31 to ${L['overlap_128_255']}$ on rows 128 to 255",
             f"from ${Q['overlap_1_31']}$ to ${Q['overlap_128_255']}$ on Qwen3-8B-Base, so the anchor"]
    mech += [f"is ${L['capture_median']}$ on Llama-3.2-3B and ${Q['capture_median']}$ on",
             f"from ${L['capture_q1']}$ to ${L['capture_q4']}$ and from ${Q['capture_q1']}$ to ${Q['capture_q4']}$",
             f"${L['capture_lt_half']}\\%$ and ${Q['capture_lt_half']}\\%$ of queries",
             f"hold ${L['pi_sink']}$ of the median query's history mass on Llama-3.2-3B and ${Q['pi_sink']}$",
             f"a median ${L['sink_share_capture']}$ and ${Q['sink_share_capture']}$ of the mass",
             f"capture a median ${L['anchor_nosink']}$ and ${Q['anchor_nosink']}$ of the history mass, against ${L['own_nosink']}$ and ${Q['own_nosink']}$"]
    assert L["drift_quarter_ratio"] == Q["drift_quarter_ratio"]
    mech += [f"is ${L['drift_quarter_ratio']}$ in both models"]
    mech += both(lambda x: f"from ${x['drift_late'][0]}$ to ${x['drift_late'][2]}$")
    mech += [f"ends {L['preq_gap'][0]} to {L['preq_gap'][1]} tokens before the question"]
    assert L["preq_gap"] == Q["preq_gap"]
    mech += both(lambda x: f"from ${x['drift_preq'][0]}$ to ${x['drift_preq'][2]}$")
    mech += [f"from ${L['late_ratio_1_31']}$ on rows 1 to 31 to ${L['late_ratio_128_255']}$ on rows 128 to 255",
             f"from ${Q['late_ratio_1_31']}$ to ${Q['late_ratio_128_255']}$ on Qwen3-8B-Base",
             f"${L['max4_late']}\\%$ and ${Q['max4_late']}\\%$ at the same $m$",
             f"from ${L['b1_first_L32_N128']}$ to ${L['b1_prev_L32_N128']}$ on Llama and from ${Q['b1_first_L32_N128']}$ to ${Q['b1_prev_L32_N128']}$ on Qwen"]
    # App D
    app += [f"({L['blocks_test']} blocks for Llama-3.2-3B and {Q['blocks_test']} for Qwen3-8B-Base on each split, from {L['clusters_test']} sequences"]
    assert (L["blocks_test"], Q["blocks_test"], L["clusters_dev"]) == (L["blocks_dev"], Q["blocks_dev"], L["clusters_test"])
    app += [f"from ${L['zo_1_31']}$ to ${L['zo_128_255']}$ (difference ${L['zo_contrast']}$ ${L['zo_contrast_ci']}$)",
            f"from ${Q['zo_1_31']}$ to ${Q['zo_128_255']}$ (${Q['zo_contrast']}$ ${Q['zo_contrast_ci']}$)",
            f"from ${L['dev_zo_1_31']}$ to ${L['dev_zo_128_255']}$ and from ${Q['dev_zo_1_31']}$ to ${Q['dev_zo_128_255']}$",
            f"grows from ${L['inblock_1_31']}$ to ${L['inblock_128_255']}$ and from ${Q['inblock_1_31']}$ to ${Q['inblock_128_255']}$ (development: ${L['dev_inblock_1_31']}$ to ${L['dev_inblock_128_255']}$ and ${Q['dev_inblock_1_31']}$ to ${Q['dev_inblock_128_255']}$)",
            f"by ${L['ehist_contrast']}$ ${L['ehist_contrast_ci']}$ and ${Q['ehist_contrast']}$ ${Q['ehist_contrast_ci']}$ on the test split and by ${L['dev_ehist_contrast']}$ ${L['dev_ehist_contrast_ci']}$ and ${Q['dev_ehist_contrast']}$ ${Q['dev_ehist_contrast_ci']}$",
            f"the test intervals are ${L['ehist128_contrast_ci']}$ and ${Q['ehist128_contrast_ci']}$ (development ${L['dev_ehist128_contrast_ci']}$ and ${Q['dev_ehist128_contrast_ci']}$)",
            f"(${L['ehist_by_task']['lb_2wikimqa']}$; ${Q['ehist_by_task']['lb_2wikimqa']}$ and ${Q['ehist_by_task']['lb_hotpotqa']}$)"]
    assert L["ehist_by_task"]["lb_2wikimqa"].startswith("-") and Q["ehist_by_task"]["lb_2wikimqa"].startswith("-")
    assert Q["ehist_by_task"]["lb_hotpotqa"].startswith("-") and L["ehist_by_task"]["lb_hotpotqa"].startswith("+")
    assert all(v.startswith("+") for k, v in list(L["ehist_by_task"].items()) + list(Q["ehist_by_task"].items())
               if k in ("niah", "vt", "fwe"))
    for x in (L, Q):
        app += [f"${x['vi_D0']}$, ${x['vi_D32']}$, ${x['vi_D96']}$, ${x['vi_D224']}$ and ${x['vi_prev']}$"]
    assert (L["vi_monotone"], Q["vi_monotone"], L["vi_D32"] == L["vi_D96"]) == (False, True, True)
    app += [f"adds ${L['vi_diff']}$ ${L['vi_diff_ci']}$ and ${Q['vi_diff']}$ ${Q['vi_diff_ci']}$",
            f"from ${L['vi_R2_row32']}$ to ${L['vi_R2_row0']}$ and from ${Q['vi_R2_row32']}$ to ${Q['vi_R2_row0']}$ (differences ${L['vi_R2_diff']}$ ${L['vi_R2_diff_ci']}$ and ${Q['vi_R2_diff']}$ ${Q['vi_R2_diff_ci']}$)",
            f"gives ${L['vi_preq_diff']}$ ${L['vi_preq_diff_ci']}$ and ${Q['vi_preq_diff']}$ ${Q['vi_preq_diff_ci']}$",
            f"from ${L['vi_late_D0']}$ to ${L['vi_late_D224']}$ and from ${Q['vi_late_D0']}$ to ${Q['vi_late_D224']}$ in the final"]
    app += [f"it is ${L['ratio_1_31']}$ ${L['ratio_1_31_ci']}$ on rows $1$--$31$ and ${L['ratio_128_255']}$ ${L['ratio_128_255_ci']}$",
            f"and ${Q['ratio_1_31']}$ ${Q['ratio_1_31_ci']}$ and ${Q['ratio_128_255']}$ ${Q['ratio_128_255_ci']}$ on Qwen3-8B-Base",
            f"it is ${L['ratio_dev_1_31']}$ and ${L['ratio_dev_128_255']}$, and ${Q['ratio_dev_1_31']}$ and ${Q['ratio_dev_128_255']}$",
            f"(${L['ratio_dev_1_15']}$)",
            f"between ${L['ratio_dev_beyond16'][0]}$ and ${L['ratio_dev_beyond16'][1]}$ and between ${Q['ratio_dev_beyond16'][0]}$ and ${Q['ratio_dev_beyond16'][1]}$",
            f"from ${L['ratio_hist_1_31']}$ ${L['ratio_hist_1_31_ci']}$ to ${L['ratio_hist_128_255']}$ ${L['ratio_hist_128_255_ci']}$ and from ${Q['ratio_hist_1_31']}$ ${Q['ratio_hist_1_31_ci']}$ to ${Q['ratio_hist_128_255']}$ ${Q['ratio_hist_128_255_ci']}$"]
    assert L["late_qrows_128_255"] == Q["late_qrows_128_255"]
    app += [f"make up ${L['late_qrows_128_255']}$ of rows", f"ends ${L['preq_gap'][0]}$ to ${L['preq_gap'][1]}$ tokens"]
    app += [f"quarter is ${L['drift_quarter_ratio']}$ ${L['drift_quarter_ratio_ci']}$ and ${Q['drift_quarter_ratio']}$ ${Q['drift_quarter_ratio_ci']}$)",
            f"from ${L['dev_drift_quarter'][0]}$ to ${L['dev_drift_quarter'][2]}$ (${L['dev_drift_quarter_ratio']}$ ${L['dev_drift_quarter_ratio_ci']}$)",
            f"factor of ${Q['dev_drift_quarter_ratio']}$ ${Q['dev_drift_quarter_ratio_ci']}$",
            f"(${L['drift_preq_ratio']}$ ${L['drift_preq_ratio_ci']}$ and ${Q['drift_preq_ratio']}$ ${Q['drift_preq_ratio_ci']}$)",
            f"(${L['drift_late_ratio_s']}$ and ${Q['drift_late_ratio_s']}$)",
            f"from ${L['late_ratio_1_31']}$ ${L['late_ratio_1_31_ci']}$ on rows $1$--$31$ to ${L['late_ratio_128_255']}$ ${L['late_ratio_128_255_ci']}$",
            f"from ${Q['late_ratio_1_31']}$ ${Q['late_ratio_1_31_ci']}$ to ${Q['late_ratio_128_255']}$ ${Q['late_ratio_128_255_ci']}$",
            f"from ${L['late_zo_1_31']}$ to ${L['late_zo_128_255']}$ and from ${Q['late_zo_1_31']}$ to ${Q['late_zo_128_255']}$",
            f"(${L['preq_ratio_1_31']}$ and ${L['preq_ratio_128_255']}$)",
            f"(${Q['preq_ratio_1_31']}$ to ${Q['preq_ratio_128_255']}$)",
            f"by ${L['max4_late']}\\%$ ${L['max4_late_ci']}$ and ${Q['max4_late']}\\%$ ${Q['max4_late_ci']}$",
            f"(${L['late_max4_1_31']}$ on rows $1$--$31$ and ${L['late_max4_128_255']}$ on rows $128$--$255$ on Llama-3.2-3B, ${Q['late_max4_1_31']}$ and ${Q['late_max4_128_255']}$",
            f"rest on ${L['clusters_preq']}$ sequences"]
    app += [f"(${L['capture_median']}$; ${L['capture_q4']}$ against ${L['capture_q1']}$) but not the third (${L['persistence_nosink']}$)",
            f"(${Q['capture_median']}$; ${Q['capture_q4']}$ against ${Q['capture_q1']}$; ${Q['persistence_nosink']}$)",
            f"${L['capture_lt_half']}\\%$ and ${Q['capture_lt_half']}\\%$ of queries",
            f"median ${L['pi_sink']}$ (Llama-3.2-3B) and ${Q['pi_sink']}$ (Qwen3-8B-Base)",
            f"and ${L['sink_share_capture']}$ and ${Q['sink_share_capture']}$ of the mass",
            f"median ${L['anchor_nosink']}$ and ${Q['anchor_nosink']}$ of the history mass, against ${L['own_nosink']}$ and ${Q['own_nosink']}$",
            f"is ${L['rel_nosink']}$ and ${Q['rel_nosink']}$, against ${L['rel_capture_sink']}$ and ${Q['rel_capture_sink']}$",
            f"weighted ${L['persistence_sink']}$ and ${Q['persistence_sink']}$ of the rows, and its single highest-weight key in ${L['pers_rank1_sink']}$ and ${Q['pers_rank1_sink']}$",
            f"are ${L['persistence_nosink']}$ and ${Q['persistence_nosink']}$, and ${L['pers_rank1_nosink']}$ and ${Q['pers_rank1_nosink']}$",
            f"${pct(float(L['persist_classes'][3]))}\\%$ and ${pct(float(Q['persist_classes'][3]))}\\%$ of these keys",
            f"${pct(float(L['persist_classes'][0]))}\\%$ and ${pct(float(Q['persist_classes'][0]))}\\%$ in fewer than a quarter"]
    app += [f"from ${L['overlap_1_31']}$ on rows $1$--$31$ to ${L['overlap_128_255']}$ on rows $128$--$255$ on Llama-3.2-3B and from ${Q['overlap_1_31']}$ to ${Q['overlap_128_255']}$",
            f"(test split; development ${L['dev_overlap_1_31']}$ to ${L['dev_overlap_128_255']}$ and ${Q['dev_overlap_1_31']}$ to ${Q['dev_overlap_128_255']}$)",
            f"at most ${L['prev_first_outside_max']}$ (Llama) and ${Q['prev_first_outside_max']}$ (Qwen)"]
    return {"mechanism.tex": mech, "appendix.tex": app}


def check_tex(texdir, block, paper):
    rc = 0
    app = open(os.path.join(texdir, "appendix.tex")).read()
    ok = block in app
    print(f"tab_app_decay block {'identical' if ok else 'DIFFERS'}")
    rc |= 0 if ok else 1
    nows = lambda x: re.sub(r"\s+", "", x)  # noqa: E731
    n = bad = 0
    for fn, subs in tex_expectations(paper).items():
        tex = nows(open(os.path.join(texdir, fn)).read())
        for sub in subs:
            n += 1
            if nows(sub) not in tex:
                bad += 1
                print(f"MISSING in {fn}: {sub}")
    print(f"paper strings: {n - bad}/{n} found")
    rc |= 0 if bad == 0 else 1
    return rc


if __name__ == "__main__":
    main()
