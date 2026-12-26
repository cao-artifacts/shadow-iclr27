"""B7 stage 1 (round-1 plan step S13): direct statistics of the anchor's exact set, from existing per-query arrays.

Read-only, CPU, numpy/scipy. No GPU and no model weights: every number comes from npz/jsonl files that the
b1/b2/b4 sweeps already wrote.

Part 1 (dev, b2 npz, quarter/late windows, L=32, m in {N/128, N/64, N/16}; anchor = block-first query):
  per query, p_out_true (mass outside the anchor's exact set H under the full causal softmax) and
  outside_share_true (the same mass as a share of the query's history mass). By in-block position 0..31:
  median, p90, share of queries with share > .5; overall: per-query median/p90/share>.5 and the median of
  per-window means (reproduces b2 aggregate T3 "share"), with the anchor tail mass (T3 "tail").
Part 3 (test, b4_test): the same share statistics from outside_share_true (npz) and vec_mean (summary).
Part 2 (dev, b1 npz, quarter position, L in {32,64,128,256}, anchors first/prev/prevmean, 6 budgets):
  (a) reproduce b1 aggregate overlap_table and decay_table (= tab:app_decay) cell by cell;
  (b) row-offset summary: every block length starts at the same query with the same anchor, so row i of
      L=256 is row i of every shorter block (checked: rows 0..31 agree across L). Rows are grouped into the
      segments {0},{1-7},{8-15},{16-23},{24-31},{32-63},{64-95},{96-127},{128-191},{192-255};
      each segment mean gets a task-equal cluster bootstrap 95% CI (cluster = task:seq, 2000 resamples of
      clusters within each task, seed 202609102, the b4_aggregate convention) and a task-stratified t
      interval (df = clusters - tasks = 15) as a sensitivity check;
  (c) ratio anchor drop / own (per-query) top-m drop as a ratio of segment means, their difference, and
      paired contrasts computed inside the same resamples: ratio(192-255) - ratio(8-15) (main),
      ratio(8-15) - ratio(1-7), relative change of own drop from rows 1-7 to rows 192-255; the L=32
      Q3 - Q1 paired difference of the first-anchor zero-order error at N/64;
  (d) prev/prevmean minus first outside mass (operator-level causal control, C3);
  (e) per-row curves (rows 0..255) with bootstrap bands for the appendix figure (S29).
  Post-hoc (labelled as such, not pre-registered): ratio contrasts against rows 16-23 and 32-63, where the ratio
  peaks between the two segments of the main contrast.
Parts 1/3 also give position segments {0},{1-7},{8-15},{16-23},{24-31} of the 32-row window (mean share and
share > .5 with CIs, adjacent paired differences) to make "grows, then levels off" testable.
Correctness checks: row 0 of every window has outside_share_true == anchor tail mass; rows 0-31 identical
across L; first-anchor row 0 has overlap 1 and anchor drop == own drop (required at N/128 and N/64; the other
budgets are reported, with the units where a top-m boundary tie breaks differently); tab:app_decay reproduced
both from each L and from the rows of the L=256 block alone.
Pre-registered S39 reading with two models: 'keeps losing ground' if either model's main-contrast interval
(union of bootstrap and t) lies above zero; 'over the first rows after the anchor' kept only if neither model's
early-contrast interval contains zero.

Usage:
  source code/env.sh
  python code/anchor/b7_stage1.py --out results/round1/S13 --workers 8
Outputs (in --out): stage1_llama.json, stage1_qwen.json, stage1.md, stage1_rows.json, stage1_rows.md.
Deterministic: a rerun writes byte-identical files.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

MODELS = ("llama", "qwen")
MODEL_NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
SEED, REPS = 202609102, 2000
B1_LENGTHS = (32, 64, 128, 256)
B1_FRACS = (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8)
B1_ANCHORS = ("first", "prev", "prevmean")
B2_FRACS = (1 / 128, 1 / 64, 1 / 16)
SEGMENTS = ((0, 1), (1, 8), (8, 16), (16, 24), (24, 32), (32, 64), (64, 96), (96, 128), (128, 192), (192, 256))
UNIT_RE = re.compile(r"^(llama|qwen)\.(.+)_(\d+)\.L(\d+)\.h(\d+)\.(L\d+|quarter|late)\.npz$")
PREVIEW = {  # values the plan quotes (scratch previews, dev, no CI); compared, not asserted, except where noted
    "llama": dict(share_window_mean_median=.132, tail_median=.073, test_share=.128, test_tail=.076,
                  per_query_median=.114, gt_half=.141, ratio_1_7=1.445, ratio_8_15=1.565, ratio_192_255=1.566,
                  own_1_7=.0248, own_192_255=.0171,
                  overlap_L32_first=["0.393", "0.402", "0.421", "0.445", "0.479", "0.527"]),
    "qwen": dict(share_window_mean_median=.288, tail_median=.113, test_share=.265, test_tail=.107,
                 per_query_median=.243, gt_half=.287, ratio_1_7=1.623, ratio_8_15=1.693, ratio_192_255=1.710,
                 own_1_7=.0254, own_192_255=.0152),
}


def tag(frac):
    return f"f{frac:.6f}"


def mlabel(frac):
    return f"1/{int(round(1 / frac))}"


def seglabel(s, e):
    return f"{s}" if e - s == 1 else f"{s}-{e - 1}"


def fr(x, nd=4):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# ----------------------------------------------------------------------------------------------------------
# loading

def _load(path):
    with np.load(path) as z:
        return {k: np.asarray(z[k], dtype=np.float64) for k in sorted(z.files)}


def parse(path):
    m = UNIT_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(path)
    model, task, seq, layer, head, win = m.groups()
    return dict(model=model, task=task, seq=int(seq), layer=int(layer), head=int(head), window=win,
                unit=f"{model}.{task}_{seq}.L{layer}.h{head}", cluster=f"{task}:{seq}")


def sort_key(meta):
    return (meta["task"], meta["seq"], meta["layer"], meta["head"], meta["window"])


def load_windows(pool, root, model, windows):
    paths = []
    for w in windows:
        paths += glob.glob(os.path.join(root, model, f"*.{w}.npz"))
    metas = [parse(p) for p in paths]
    order = sorted(range(len(paths)), key=lambda i: sort_key(metas[i]))
    paths, metas = [paths[i] for i in order], [metas[i] for i in order]
    arrays = pool.map(_load, paths, chunksize=16)
    return metas, arrays


def load_summary(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            key = (r["unit"], r.get("window", r.get("length")))
            if key in out:
                raise ValueError(f"duplicate summary row {key} in {path}")
            out[key] = r
    return out


# ----------------------------------------------------------------------------------------------------------
# cluster statistics (task-equal; bootstrap resamples clusters within each task, b4_aggregate convention)

class Clusters:
    def __init__(self, cluster_names, seed=SEED, reps=REPS):
        self.names = sorted(set(cluster_names))
        tasks = defaultdict(list)
        for i, c in enumerate(self.names):
            tasks[c.split(":")[0]].append(i)
        self.tasks = sorted(tasks)
        self.groups = [np.asarray(tasks[t]) for t in self.tasks]
        rng = np.random.default_rng(seed)  # same draw order as b4_aggregate.cluster_bootstrap
        self.idx = [rng.integers(0, len(g), size=(reps, len(g))) for g in self.groups]
        self.df = sum(len(g) - 1 for g in self.groups)
        from scipy.stats import t as student_t
        self.tq = float(student_t.ppf(0.975, self.df))
        self.index = {c: i for i, c in enumerate(self.names)}

    def cluster_means(self, cluster_of_item, values):
        """values: (n_items, k) -> (n_clusters, k), item-equal mean inside each cluster."""
        values = np.asarray(values, dtype=np.float64)
        ids = np.asarray([self.index[c] for c in cluster_of_item])
        out = np.zeros((len(self.names),) + values.shape[1:])
        counts = np.bincount(ids, minlength=len(self.names))
        np.add.at(out, ids, values)
        if (counts == 0).any():
            raise ValueError("empty cluster")
        return out / counts.reshape((-1,) + (1,) * (values.ndim - 1)), counts

    def mean(self, x):
        return np.mean([x[g].mean(axis=0) for g in self.groups], axis=0)

    def boot(self, x):
        """x: (n_clusters, k) -> (reps, k) task-equal means over resampled clusters."""
        return np.mean([x[g][ix].mean(axis=1) for g, ix in zip(self.groups, self.idx)], axis=0)

    def t_se(self, z):
        """stratified SE of the task-equal mean of z: (n_clusters, k) -> (k,)."""
        var = sum(z[g].var(axis=0, ddof=1) / len(g) for g in self.groups)
        return np.sqrt(var) / len(self.groups)

    def linear(self, x):
        """Task-equal means of every column with bootstrap and stratified-t 95% intervals."""
        est = self.mean(x)
        b = self.boot(x)
        lo, hi = np.quantile(b, [.025, .975], axis=0)
        se = self.t_se(x)
        return est, lo, hi, est - self.tq * se, est + self.tq * se

    def stat(self, x, f):
        """Smooth statistic f of the task-equal component means (x: (n_clusters, k)); f maps (..., k) -> (...).
        Bootstrap percentile CI inside the same resamples; t interval by linearisation (numerical gradient)."""
        theta = self.mean(x)
        est = float(f(theta))
        b = f(self.boot(x))
        lo, hi = (float(v) for v in np.quantile(b, [.025, .975]))
        grad = np.zeros_like(theta)
        scale = max(float(np.abs(theta).max()), 1e-12)
        for j in range(len(theta)):
            h = 1e-6 * max(abs(theta[j]), 1e-3 * scale)
            tp, tm = theta.copy(), theta.copy()
            tp[j] += h
            tm[j] -= h
            grad[j] = (f(tp) - f(tm)) / (2 * h)
        se = float(self.t_se((x @ grad)[:, None])[0])
        return dict(estimate=est, ci95_boot=[lo, hi], ci95_t=[est - self.tq * se, est + self.tq * se], se_t=se,
                    df=self.df)


def _side(lo, hi):
    return "above_zero" if lo > 0 else ("below_zero" if hi < 0 else "contains_zero")


def interval_reading(st):
    """Pre-registered: when bootstrap and t disagree, read by the wider interval (here: their union)."""
    lo = min(st["ci95_boot"][0], st["ci95_t"][0])
    hi = max(st["ci95_boot"][1], st["ci95_t"][1])
    boot, t = _side(*st["ci95_boot"]), _side(*st["ci95_t"])
    return dict(union=[lo, hi], contains_zero=bool(lo <= 0 <= hi), above_zero=bool(lo > 0), below_zero=bool(hi < 0),
                boot=boot, t=t, boot_and_t_agree=boot == t)


# ----------------------------------------------------------------------------------------------------------
# parts 1 and 3: per-query outside share by in-block position

def share_block(cl, metas, share, pout, tails, median_ci=True):
    """share: (n_windows, 32) history-conditional outside share; pout: full-causal outside mass or None."""
    n, L = share.shape
    clusters = [m["cluster"] for m in metas]
    res = dict(windows=int(n), queries=int(n * L))
    flat = share.ravel()
    res["per_query"] = dict(median=float(np.median(flat)), p90=float(np.quantile(flat, .9)), mean=float(flat.mean()),
                            gt_half=float(np.mean(flat > .5)))
    res["window_mean_median"] = float(np.median(share.mean(axis=1)))
    res["tail_median"] = float(np.median(tails))
    res["by_position"] = dict(median=np.median(share, axis=0).tolist(), p90=np.quantile(share, .9, axis=0).tolist(),
                              mean=share.mean(axis=0).tolist(), gt_half=np.mean(share > .5, axis=0).tolist())
    # task-equal cluster statistics (the design is balanced, so the task-equal mean equals the pooled mean)
    xm, counts = cl.cluster_means(clusters, np.concatenate([share > .5, share], axis=1).astype(np.float64))
    est, lo, hi, tlo, thi = cl.linear(xm)
    res["gt_half_task_equal"] = dict(estimate=float(est[:L].mean()), by_position=est[:L].tolist(),
                                     by_position_ci95_boot=[lo[:L].tolist(), hi[:L].tolist()])
    overall = cl.stat(xm[:, :L], lambda t: t.mean(axis=-1))
    res["gt_half_task_equal"]["overall"] = overall
    res["mean_share_task_equal"] = cl.stat(xm[:, L:], lambda t: t.mean(axis=-1))
    if median_ci:  # cluster bootstrap of the pooled per-query median (resample clusters within tasks, pool queries)
        cl_arr = np.asarray(clusters)
        per_cluster = [share[cl_arr == name].ravel() for name in cl.names]
        meds = np.empty(REPS)
        for r in range(REPS):
            parts = [per_cluster[g[i]] for g, ix in zip(cl.groups, cl.idx) for i in ix[r]]
            meds[r] = np.median(np.concatenate(parts))
        res["per_query"]["median_ci95_boot"] = np.quantile(meds, [.025, .975]).tolist()
    res["per_query"]["gt_half_ci95_boot"] = overall["ci95_boot"]
    if pout is not None:
        pf = pout.ravel()
        res["p_out_true"] = dict(median=float(np.median(pf)), p90=float(np.quantile(pf, .9)), mean=float(pf.mean()),
                                 gt_half=float(np.mean(pf > .5)), window_mean_median=float(np.median(pout.mean(axis=1))),
                                 by_position=dict(median=np.median(pout, axis=0).tolist(),
                                                  p90=np.quantile(pout, .9, axis=0).tolist(),
                                                  gt_half=np.mean(pout > .5, axis=0).tolist()))
    res["cluster_sizes"] = sorted(set(int(c) for c in counts))
    # position segments (rows of the 32-row block; row 0 = the anchor): mean share and share>.5 with CIs, and
    # adjacent paired differences of the mean share (same resamples)
    segs = [(s, e) for s, e in SEGMENTS if e <= L]
    seg_share = np.stack([xm[:, L + s:L + e].mean(axis=1) for s, e in segs], axis=1)
    seg_gt = np.stack([xm[:, s:e].mean(axis=1) for s, e in segs], axis=1)
    est, lo, hi, tlo, thi = cl.linear(seg_share)
    gest, glo, ghi, gtlo, gthi = cl.linear(seg_gt)
    res["by_segment"] = [dict(rows=seglabel(s, e), pooled_median=float(np.median(share[:, s:e])),
                              mean=float(est[j]), mean_ci95_boot=[float(lo[j]), float(hi[j])],
                              mean_ci95_t=[float(tlo[j]), float(thi[j])],
                              gt_half=float(gest[j]), gt_half_ci95_boot=[float(glo[j]), float(ghi[j])],
                              gt_half_ci95_t=[float(gtlo[j]), float(gthi[j])])
                         for j, (s, e) in enumerate(segs)]
    diffs = {}
    for j in range(1, len(segs)):
        st = cl.stat(seg_share, lambda th, j=j: th[..., j] - th[..., j - 1])
        st["reading"] = interval_reading(st)
        diffs[f"mean_share({seglabel(*segs[j])}) - mean_share({seglabel(*segs[j - 1])})"] = st
    st = cl.stat(seg_share, lambda th: th[..., len(segs) - 1] - th[..., 2])
    st["reading"] = interval_reading(st)
    diffs[f"mean_share({seglabel(*segs[-1])}) - mean_share({seglabel(*segs[2])})"] = st
    res["segment_contrasts"] = diffs
    return res


def part_share(pool, cl_cache, root_npz, root_summary, model, fracs, tail_key, share_key, pout_key):
    metas, arrays = load_windows(pool, root_npz, model, ("quarter", "late"))
    summ = load_summary(os.path.join(root_summary, model, "summary.jsonl"))
    if len(summ) != len(metas):
        raise ValueError(f"{model}: {len(summ)} summary rows vs {len(metas)} npz")
    cl = cl_cache.setdefault(tuple(sorted({m["cluster"] for m in metas})),
                             Clusters([m["cluster"] for m in metas]))
    out, checks = {}, {}
    for frac in fracs:
        t = tag(frac)
        share = np.stack([a[share_key.format(t=t)] for a in arrays])
        pout = np.stack([a[pout_key.format(t=t)] for a in arrays]) if pout_key else None
        tails = np.asarray([summ[(m["unit"], m["window"])]["scalars"][tail_key.format(t=t)] for m in metas])
        vm = np.asarray([summ[(m["unit"], m["window"])]["vec_mean"][share_key.format(t=t)[4:]] for m in metas])
        block = dict(all=share_block(cl, metas, share, pout, tails))
        for w in ("quarter", "late"):
            sel = np.asarray([m["window"] == w for m in metas])
            block[w] = share_block(cl, [m for m, s in zip(metas, sel) if s], share[sel],
                                   None if pout is None else pout[sel], tails[sel], median_ci=False)
        block["all"]["summary_vec_mean_median"] = float(np.median(vm))
        out[mlabel(frac)] = block
        d0 = np.abs(share[:, 0] - tails)
        checks[mlabel(frac)] = dict(
            row0_share_equals_tail_maxabs=float(d0.max()), row0_pass=bool(d0.max() < 1e-5),
            npz_window_mean_vs_summary_vec_mean_maxabs=float(np.abs(share.mean(axis=1) - vm).max()))
        if pout is not None:  # full-causal mass can only be smaller than the history-conditional share
            checks[mlabel(frac)]["p_out_le_share"] = bool(np.all(pout <= share + 1e-9))
    return dict(windows=len(metas), clusters=cl.names, tasks=cl.tasks, df_t=cl.df, stats=out, checks=checks)


# ----------------------------------------------------------------------------------------------------------
# part 2: b1 block analysis

def load_b1(pool, root, model):
    per_len = {}
    units = None
    for L in B1_LENGTHS:
        metas, arrays = load_windows(pool, root, model, (f"L{L}",))
        u = [m["unit"] for m in metas]
        if units is None:
            units, base_metas = u, metas
        elif u != units:
            raise ValueError(f"{model}: units differ between block lengths")
        keys = sorted(arrays[0])
        per_len[L] = {k: np.stack([a[k] for a in arrays]) for k in keys}
    return base_metas, per_len


def b1_part(pool, root, agg_path, model, cl_cache):
    metas, data = load_b1(pool, root, model)
    clusters = [m["cluster"] for m in metas]
    cl = cl_cache.setdefault(tuple(sorted(set(clusters))), Clusters(clusters))
    agg = json.load(open(agg_path))
    res, checks = dict(units=len(metas), clusters=cl.names, tasks=cl.tasks, df_t=cl.df), {}

    # cross-L identity of shared rows
    keys = sorted(data[32])
    cross = {}
    for k in keys:
        md = 0.0
        for i, La in enumerate(B1_LENGTHS):
            for Lb in B1_LENGTHS[i + 1:]:
                md = max(md, float(np.abs(data[Lb][k][:, :La] - data[La][k]).max()))
        cross[k] = md
    checks["cross_L_rows_maxabs"] = max(cross.values())
    checks["cross_L_rows_0_31_maxabs"] = max(float(np.abs(data[L][k][:, :32] - data[32][k]).max())
                                            for k in keys for L in (64, 128, 256))
    checks["cross_L_pass"] = bool(checks["cross_L_rows_0_31_maxabs"] <= 2e-6)
    checks["cross_L_by_key_max"] = {k: cross[k] for k in keys}

    # (a) overlap_table and decay_table reproduction
    ov_ref = {(r[0], r[1], r[2]): r[3:] for r in agg["overlap_table"] if r[0] == model}
    dec_ref = {(r[0], r[1], r[2]): r[3:] for r in agg["decay_table"] if r[0] == model}
    ov_rows, ov_ok = [], True
    for L in B1_LENGTHS:
        for an in B1_ANCHORS:
            vals = [f"{np.mean(data[L][f'vec.{an}.{tag(f)}.overlap_with_own'].mean(axis=1)):.3f}" for f in B1_FRACS]
            ok = vals == ov_ref[(model, L, an)]
            ov_ok &= ok
            ov_rows.append(dict(L=L, anchor=an, values=vals, reference=ov_ref[(model, L, an)], match=ok))
    dec_rows, dec_ok = [], True
    for L in B1_LENGTHS:
        for an in ("first", "prev"):
            e = data[L][f"err.{an}.f0.015625.anchor_only"]
            q = [float(np.mean(e[:, i * L // 4:(i + 1) * L // 4].mean(axis=1))) for i in range(4)]
            vals = [f"{x:.4f}" for x in q]
            ok = vals == dec_ref[(model, L, an)]
            dec_ok &= ok
            dec_rows.append(dict(L=L, anchor=an, values=vals, exact=q, reference=dec_ref[(model, L, an)], match=ok))
    res["overlap_table"], res["decay_table"] = ov_rows, dec_rows
    checks["overlap_table_all_cells_match"], checks["decay_table_all_cells_match"] = bool(ov_ok), bool(dec_ok)

    # row-0 checks (first anchor = row 0 itself)
    # overlap was stored as count / m computed on the GPU (division by a scalar = multiplication by its reciprocal),
    # so a full overlap can read 1 - 1e-16; the tolerance only absorbs that rounding.
    d256 = data[256]
    r0 = {}
    for f in B1_FRACS:
        t = tag(f)
        ov = d256[f"vec.first.{t}.overlap_with_own"][:, 0]
        dd = np.abs(d256[f"err.first.{t}.drop"][:, 0] - d256[f"err.own.{t}.drop"][:, 0])
        bad = np.flatnonzero((ov < 1 - 1e-12) | (dd > 1e-12))
        r0[mlabel(f)] = dict(overlap_min=float(ov.min()), drop_minus_own_maxabs=float(dd.max()),
                             units_not_identical=[dict(unit=metas[i]["unit"], overlap=float(ov[i]), drop_minus_own=float(dd[i]))
                                                  for i in bad])
    checks["row0_first"] = r0
    checks["row0_first_pass_analysed_budgets"] = bool(all(not r0[x]["units_not_identical"] for x in ("1/128", "1/64")))
    checks["row0_first_pass_all_budgets"] = bool(all(not v["units_not_identical"] for v in r0.values()))

    # tab:app_decay again, now from the rows of the L=256 block only (row i of L=256 is row i of every shorter block)
    rows_dec, rows_dec_ok = [], True
    for L in B1_LENGTHS:
        for an in ("first", "prev"):
            e = d256[f"err.{an}.f0.015625.anchor_only"]
            q = [float(np.mean(e[:, i * L // 4:(i + 1) * L // 4].mean(axis=1))) for i in range(4)]
            vals = [f"{x:.4f}" for x in q]
            ok = vals == dec_ref[(model, L, an)]
            rows_dec_ok &= ok
            rows_dec.append(dict(L=L, anchor=an, rows=[f"{i * L // 4}-{(i + 1) * L // 4 - 1}" for i in range(4)],
                                 values=vals, exact=q, reference=dec_ref[(model, L, an)], match=ok))
    res["decay_table_from_L256_rows"] = rows_dec
    checks["decay_table_from_L256_rows_all_cells_match"] = bool(rows_dec_ok)

    # (b) row-offset segment table (L=256)
    seg_series = []
    for f in (1 / 128, 1 / 64):
        t = tag(f)
        for an in ("first", "prev"):
            seg_series += [f"err.{an}.{t}.anchor_only", f"err.{an}.{t}.drop"]
        seg_series.append(f"err.own.{t}.drop")
        for an in ("first", "prev"):
            seg_series.append(f"vec.{an}.{t}.overlap_with_own")
        for an in B1_ANCHORS:
            seg_series.append(f"vec.{an}.{t}.outside_mass")
    seg_means = {}
    for k in seg_series:
        cols = np.stack([d256[k][:, s:e].mean(axis=1) for s, e in SEGMENTS], axis=1)  # (units, segs)
        seg_means[k], _ = cl.cluster_means(clusters, cols)
    seg_table = {}
    for k in seg_series:
        est, lo, hi, tlo, thi = cl.linear(seg_means[k])
        pooled = [float(d256[k][:, s:e].mean()) for s, e in SEGMENTS]
        seg_table[k] = [dict(rows=seglabel(s, e), mean=float(est[j]), pooled_mean=pooled[j],
                             ci95_boot=[float(lo[j]), float(hi[j])], ci95_t=[float(tlo[j]), float(thi[j])])
                        for j, (s, e) in enumerate(SEGMENTS)]
    res["segments"] = [seglabel(s, e) for s, e in SEGMENTS]
    res["segment_table"] = seg_table
    checks["task_equal_equals_pooled_maxabs"] = max(abs(r["mean"] - r["pooled_mean"]) for v in seg_table.values() for r in v)

    # (c) ratios, differences and paired contrasts
    si = {seglabel(s, e): j for j, (s, e) in enumerate(SEGMENTS)}
    ratios, contrasts, post_hoc = {}, {}, {}
    for f in (1 / 128, 1 / 64):
        t = tag(f)
        own = seg_means[f"err.own.{t}.drop"]
        for an in ("first", "prev"):
            anc = seg_means[f"err.{an}.{t}.drop"]
            name = f"{an}.{mlabel(f)}"
            rows = []
            for lab, j in si.items():
                x = np.stack([anc[:, j], own[:, j]], axis=1)
                rows.append(dict(rows=lab, ratio=cl.stat(x, lambda th: th[..., 0] / th[..., 1]),
                                 difference=cl.stat(x, lambda th: th[..., 0] - th[..., 1])))
            ratios[name] = rows

            def pair(a_lab, b_lab):
                ja, jb = si[a_lab], si[b_lab]
                x = np.stack([anc[:, ja], own[:, ja], anc[:, jb], own[:, jb]], axis=1)
                st = cl.stat(x, lambda th: th[..., 0] / th[..., 1] - th[..., 2] / th[..., 3])
                st["reading"] = interval_reading(st)
                return st

            c = dict(ratio_192_255_minus_8_15=pair("192-255", "8-15"), ratio_8_15_minus_1_7=pair("8-15", "1-7"),
                     ratio_192_255_minus_1_7=pair("192-255", "1-7"))
            j1, j2 = si["1-7"], si["192-255"]
            xo = np.stack([own[:, j2], own[:, j1]], axis=1)
            c["own_drop_rel_change_192_255_vs_1_7"] = cl.stat(xo, lambda th: th[..., 0] / th[..., 1] - 1)
            c["own_drop_diff_192_255_minus_1_7"] = cl.stat(xo, lambda th: th[..., 0] - th[..., 1])
            xa = np.stack([anc[:, j2], anc[:, j1]], axis=1)
            c["anchor_drop_rel_change_192_255_vs_1_7"] = cl.stat(xa, lambda th: th[..., 0] / th[..., 1] - 1)
            for k in ("own_drop_rel_change_192_255_vs_1_7", "own_drop_diff_192_255_minus_1_7",
                      "anchor_drop_rel_change_192_255_vs_1_7"):
                c[k]["reading"] = interval_reading(c[k])
            contrasts[name] = c
            # not pre-registered: added after seeing the segment table, because the ratio peaks between the two
            # segments of the main contrast; reported so that 'then holds' is not read as 'flat after rows 8-15'
            post_hoc[name] = dict(ratio_16_23_minus_8_15=pair("16-23", "8-15"), ratio_32_63_minus_8_15=pair("32-63", "8-15"),
                                  ratio_192_255_minus_16_23=pair("192-255", "16-23"),
                                  ratio_192_255_minus_32_63=pair("192-255", "32-63"))
    res["ratios"], res["contrasts"], res["post_hoc_contrasts"] = ratios, contrasts, post_hoc
    checks["row0_ratio_first"] = {mlabel(f): ratios[f"first.{mlabel(f)}"][0]["ratio"]["estimate"] for f in (1 / 128, 1 / 64)}

    # L=32 quartile contrast (the .0201 -> .0300 reading in App D)
    e32 = data[32]["err.first.f0.015625.anchor_only"]
    q = np.stack([e32[:, 0:8].mean(axis=1), e32[:, 16:24].mean(axis=1), e32[:, 1:8].mean(axis=1)], axis=1)
    qm, _ = cl.cluster_means(clusters, q)
    l32 = dict(Q1=cl.stat(qm[:, :1], lambda th: th[..., 0]), Q3=cl.stat(qm[:, 1:2], lambda th: th[..., 0]),
               Q3_minus_Q1=cl.stat(qm[:, :2], lambda th: th[..., 1] - th[..., 0]),
               Q3_minus_rows_1_7=cl.stat(qm[:, 1:], lambda th: th[..., 0] - th[..., 1]),
               Q3_over_Q1_minus_1=cl.stat(qm[:, :2], lambda th: th[..., 1] / th[..., 0] - 1))
    for k in ("Q3_minus_Q1", "Q3_minus_rows_1_7", "Q3_over_Q1_minus_1"):
        l32[k]["reading"] = interval_reading(l32[k])
    res["L32_quartile_contrast_first_anchor_only_1_64"] = l32

    # (d) causal-anchor control: outside mass (full causal) of prev / prevmean minus first
    ctrl = {}
    for L in (32, 256):
        for f in B1_FRACS:
            t = tag(f)
            cols = np.stack([data[L][f"vec.{an}.{t}.outside_mass"].mean(axis=1) for an in B1_ANCHORS], axis=1)
            xm, _ = cl.cluster_means(clusters, cols)
            ent = dict(first=cl.stat(xm, lambda th: th[..., 0]),
                       prev=cl.stat(xm, lambda th: th[..., 1]),
                       prevmean=cl.stat(xm, lambda th: th[..., 2]),
                       prev_minus_first=cl.stat(xm, lambda th: th[..., 1] - th[..., 0]),
                       prevmean_minus_first=cl.stat(xm, lambda th: th[..., 2] - th[..., 0]))
            for k in ("prev_minus_first", "prevmean_minus_first"):
                ent[k]["reading"] = interval_reading(ent[k])
            ctrl[f"L{L}.{mlabel(f)}"] = ent
    # by segment (L=256), 1/128 and 1/64
    for f in (1 / 128, 1 / 64):
        t = tag(f)
        first, prev, pm = (seg_means[f"vec.{an}.{t}.outside_mass"] for an in B1_ANCHORS)
        rows = []
        for lab, j in si.items():
            x = np.stack([first[:, j], prev[:, j], pm[:, j]], axis=1)
            rows.append(dict(rows=lab, prev_minus_first=cl.stat(x, lambda th: th[..., 1] - th[..., 0]),
                             prevmean_minus_first=cl.stat(x, lambda th: th[..., 2] - th[..., 0])))
        ctrl[f"by_segment.{mlabel(f)}"] = rows
    res["causal_anchor_outside_mass"] = ctrl

    # (e) per-row curves for the appendix figure
    curves = {}
    for k in ("err.first.f0.015625.anchor_only", "err.first.f0.015625.drop", "err.own.f0.015625.drop",
              "err.prev.f0.015625.anchor_only", "vec.first.f0.007812.overlap_with_own",
              "vec.first.f0.015625.overlap_with_own", "vec.first.f0.007812.outside_mass"):
        xm, _ = cl.cluster_means(clusters, d256[k])
        est, lo, hi, tlo, thi = cl.linear(xm)
        curves[k] = dict(mean=est.tolist(), ci95_boot_lo=lo.tolist(), ci95_boot_hi=hi.tolist(),
                         ci95_t_lo=tlo.tolist(), ci95_t_hi=thi.tolist())
    res["row_curves_L256"] = curves
    return res, checks


# ----------------------------------------------------------------------------------------------------------
# pre-registered reading for S39

def reading_for_s39(rows):
    out = dict(rule="Pre-registered in reviews/round1_steps.md S13 (review2): read by the wider of the bootstrap "
                    "and t intervals; main contrast ratio(192-255) - ratio(8-15) of first-anchor drop / own drop at N/64.")
    main = {m: rows[m]["contrasts"]["first.1/64"]["ratio_192_255_minus_8_15"]["reading"] for m in MODELS}
    early = {m: rows[m]["contrasts"]["first.1/64"]["ratio_8_15_minus_1_7"]["reading"] for m in MODELS}
    out["main_contrast"] = main
    out["early_contrast"] = early

    def val(m, lab):
        return next(r["ratio"]["estimate"] for r in rows[m]["ratios"]["first.1/64"] if r["rows"] == lab)

    X, Y, Z = (val("llama", lab) for lab in ("1-7", "8-15", "192-255"))
    X2, Y2, Z2 = (val("qwen", lab) for lab in ("1-7", "8-15", "192-255"))
    W = -rows["llama"]["contrasts"]["first.1/64"]["own_drop_rel_change_192_255_vs_1_7"]["estimate"] * 100
    W2 = -rows["qwen"]["contrasts"]["first.1/64"]["own_drop_rel_change_192_255_vs_1_7"]["estimate"] * 100
    main_any_above = any(v["above_zero"] for v in main.values())
    main_any_below = any(v["below_zero"] for v in main.values())
    early_any_zero = any(v["contains_zero"] for v in early.values())
    head = "Relative to per-query selection on the same rows, the anchor's set loses ground"
    if not early_any_zero:
        head += " over the first rows after the anchor"
    if main_any_above:
        head += f" and keeps losing ground, from {Y:.2f} to {Z:.2f} between rows 8 to 15 and rows 192 to 255"
    else:
        head += " and then holds"
    sentence = (head + f": with the unselected keys dropped at $m=N/64$, the ratio of their errors is {X:.2f} on rows 1 to 7, "
                f"{Y:.2f} on rows 8 to 15 and {Z:.2f} on rows 192 to 255 on Llama-3.2-3B ({X2:.2f}, {Y2:.2f}, {Z2:.2f} on "
                f"Qwen3-8B-Base). Both errors fall over a long block, per-query selection by {W:.0f}\\% and {W2:.0f}\\% "
                f"between rows 1 to 7 and rows 192 to 255, so the later decline is not specific to the anchor's set.")
    out["branch"] = dict(main_contrast="above zero (keeps losing ground)" if main_any_above else
                         ("below zero (not pre-registered; anchor regains ground)" if main_any_below else "contains zero (then holds)"),
                         early_phrase_kept=not early_any_zero)
    out["note_on_mixed_models"] = ("The rules are stated per contrast, not per model, and the sentence speaks for both models. "
                                   "Conservative reading used here: the 'keeps losing ground' wording applies if either model's "
                                   "main-contrast interval lies above zero, and 'over the first rows after the anchor' is kept only "
                                   "if no model's early-contrast interval contains zero. Model-specific early-contrast readings "
                                   "are listed under early_contrast for an optional per-model clause.")
    out["early_contrast_per_model_clause"] = {
        m: ("rise from rows 1-7 to rows 8-15 resolved (interval above zero)" if v["above_zero"] else
            ("interval contains zero" if v["contains_zero"] else "interval below zero")) for m, v in early.items()}
    # the sentence also asserts "both errors fall over a long block": check it rather than assume it
    fall = {m: dict(own_drop=rows[m]["contrasts"]["first.1/64"]["own_drop_rel_change_192_255_vs_1_7"]["reading"]["below_zero"],
                    anchor_drop=rows[m]["contrasts"]["first.1/64"]["anchor_drop_rel_change_192_255_vs_1_7"]["reading"]["below_zero"])
            for m in MODELS}
    out["both_errors_fall_rows_1_7_to_192_255"] = fall
    out["both_errors_fall_supported"] = bool(all(v["own_drop"] and v["anchor_drop"] for v in fall.values()))
    out["values"] = dict(X=X, Y=Y, Z=Z, Xq=X2, Yq=Y2, Zq=Z2, W_llama_pct=W, W_qwen_pct=W2)
    out["sentence"] = sentence
    out["not_allowed"] = ("Do not add 'because later rows have more exact in-block keys'; only if S25 rule (c') supports "
                          "dilution may S39 append 'as later rows place more of their mass on exact keys in the block'.")
    return out


# ----------------------------------------------------------------------------------------------------------
# markdown

def md_table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def ci(st, nd=4, key="ci95_boot"):
    return f"[{fr(st[key][0], nd)}, {fr(st[key][1], nd)}]"


def write_stage1_md(path, per_model, rule_invariant):
    L = ["# B7 stage 1 (S13): anchor exact set, direct statistics", "",
         "Generated by `code/anchor/b7_stage1.py`; inputs are the existing b1/b2/b4_test per-query arrays (read-only).",
         "Share = history-conditional outside share (mass a query puts outside the anchor's exact set H, as a share of "
         "its history mass); p_out = the same mass under the full causal softmax (history + in-block keys). "
         "Anchor = block-first query; windows = quarter and late, L=32. CIs: task-equal cluster bootstrap "
         "(task:seq clusters, 2000 resamples within task, seed 202609102), descriptive (4 clusters per task).", ""]
    L.append("## Headline (m = N/128)")
    lines = []
    for m in MODELS:
        d = per_model[m]["dev_b2"]["stats"]["1/128"]["all"]
        t = per_model[m]["test_b4"]["stats"]["1/128"]["all"]
        lines.append([MODEL_NAMES[m], fr(d["window_mean_median"], 3), fr(d["tail_median"], 3), fr(d["per_query"]["median"], 3),
                      f"{fr(d['per_query']['gt_half'], 3)} {ci(d['gt_half_task_equal']['overall'], 3)}",
                      fr(t["window_mean_median"], 3), fr(t["tail_median"], 3), fr(t["per_query"]["median"], 3),
                      f"{fr(t['per_query']['gt_half'], 3)} {ci(t['gt_half_task_equal']['overall'], 3)}"])
    L.append(md_table(["model", "dev median of window-mean share", "dev median tail", "dev per-query median share",
                       "dev share>.5 [boot]", "test window-mean share", "test tail", "test per-query median",
                       "test share>.5 [boot]"], lines))
    L.append("")
    L.append(f"Pre-registered rule for S39: share>.5 >= 10% in either model -> no 'invariant subset/property' in §5.3. "
             f"Result: {'rule triggered' if rule_invariant else 'rule not triggered'}.")
    for split, key in (("dev (b2)", "dev_b2"), ("test (b4_test)", "test_b4")):
        L += ["", f"## {split}: overall per budget"]
        lines = []
        for m in MODELS:
            for fl, blk in per_model[m][key]["stats"].items():
                for w in ("all", "quarter", "late"):
                    b = blk[w]
                    lines.append([m, fl, w, b["windows"], fr(b["window_mean_median"], 3), fr(b["tail_median"], 3),
                                  fr(b["per_query"]["median"], 3), fr(b["per_query"]["p90"], 3), fr(b["per_query"]["gt_half"], 3),
                                  fr(b["p_out_true"]["median"], 3) if "p_out_true" in b else "-",
                                  fr(b["p_out_true"]["gt_half"], 3) if "p_out_true" in b else "-"])
        L.append(md_table(["model", "m", "windows", "n", "median window-mean share", "median tail", "per-query median",
                           "per-query p90", "share>.5", "p_out median", "p_out>.5"], lines))
        L += ["", f"## {split}: by position segment (all windows): mean share [boot], pooled median, share>.5 [boot]"]
        for fl in per_model["llama"][key]["stats"]:
            lines = []
            for m in MODELS:
                for x in per_model[m][key]["stats"][fl]["all"]["by_segment"]:
                    lines.append([m, x["rows"], f"{fr(x['mean'], 3)} [{fr(x['mean_ci95_boot'][0], 3)}, {fr(x['mean_ci95_boot'][1], 3)}]",
                                  fr(x["pooled_median"], 3),
                                  f"{fr(x['gt_half'], 3)} [{fr(x['gt_half_ci95_boot'][0], 3)}, {fr(x['gt_half_ci95_boot'][1], 3)}]"])
            L += ["", f"### m = {fl}", md_table(["model", "rows", "mean share [boot]", "median share", "share>.5 [boot]"], lines), ""]
            lines = []
            for m in MODELS:
                for k, v in per_model[m][key]["stats"][fl]["all"]["segment_contrasts"].items():
                    lines.append([m, k, fr(v["estimate"], 4), ci(v, 4), ci(v, 4, "ci95_t"), v["reading"]["contains_zero"]])
            L += [f"Paired contrasts of the mean share, m = {fl}", "",
                  md_table(["model", "contrast", "estimate", "[boot]", "[t]", "union contains 0"], lines)]
        L += ["", f"## {split}: by in-block position (all windows), share median / p90 / share>.5"
              + (" / full-causal p_out median" if key == "dev_b2" else "")]
        for fl in per_model["llama"][key]["stats"]:
            lines = []
            for i in range(32):
                row = [i]
                for m in MODELS:
                    blk = per_model[m][key]["stats"][fl]["all"]
                    bp = blk["by_position"]
                    row += [fr(bp["median"][i], 3), fr(bp["p90"][i], 3), fr(bp["gt_half"][i], 3)]
                    if "p_out_true" in blk:
                        row.append(fr(blk["p_out_true"]["by_position"]["median"][i], 3))
                lines.append(row)
            hdr = ["pos"]
            for m in MODELS:
                hdr += [f"{m} med", f"{m} p90", f"{m} >.5"] + ([f"{m} p_out med"] if key == "dev_b2" else [])
            L += ["", f"### m = {fl}", md_table(hdr, lines)]
    L += ["", "## dev (b1): overlap_table and decay_table (tab:app_decay) reproduction"]
    for m in MODELS:
        b = per_model[m]["b1"]
        L.append("")
        L.append(md_table(["model", "L", "anchor"] + [mlabel(f) for f in B1_FRACS] + ["match"],
                          [[m, r["L"], r["anchor"]] + r["values"] + [r["match"]] for r in b["overlap_table"]]))
        L.append("")
        L.append(md_table(["model", "L", "anchor", "Q1", "Q2", "Q3", "Q4", "match"],
                          [[m, r["L"], r["anchor"]] + r["values"] + [r["match"]] for r in b["decay_table"]]))
        L.append("")
        L.append(f"Same cells from the rows of the L=256 block only ({m}): all match = "
                 f"{per_model[m]['checks']['b1']['decay_table_from_L256_rows_all_cells_match']}")
    L += ["", "## dev (b1): outside mass (full causal) by anchor, block mean; causal-anchor control (prev/prevmean - first)"]
    lines = []
    for m in MODELS:
        for k, e in per_model[m]["b1"]["causal_anchor_outside_mass"].items():
            if k.startswith("by_segment"):
                continue
            lines.append([m, k, fr(e["first"]["estimate"]), fr(e["prev"]["estimate"]), fr(e["prevmean"]["estimate"]),
                          f"{fr(e['prev_minus_first']['estimate'])} {ci(e['prev_minus_first'])}",
                          f"{fr(e['prevmean_minus_first']['estimate'])} {ci(e['prevmean_minus_first'])}"])
    L.append(md_table(["model", "block/m", "first", "prev", "prevmean", "prev-first [boot]", "prevmean-first [boot]"], lines))
    L += ["", "## Checks"]
    lines = []
    for m in MODELS:
        c = per_model[m]["checks"]
        for split in ("dev_b2", "test_b4"):
            for fl, v in c[split].items():
                lines.append([m, split, fl, f"{v['row0_share_equals_tail_maxabs']:.2e}", v["row0_pass"],
                              f"{v['npz_window_mean_vs_summary_vec_mean_maxabs']:.2e}"])
    L.append(md_table(["model", "split", "m", "row-0 max|share - tail|", "< 1e-5", "max|npz window mean - summary vec_mean|"], lines))
    L.append("")
    for m in MODELS:
        c = per_model[m]["checks"]["b1"]
        L.append(f"- {m}: rows shared across L max|d| = {c['cross_L_rows_maxabs']:.2e} (rows 0-31: {c['cross_L_rows_0_31_maxabs']:.2e}, "
                 f"pass {c['cross_L_pass']}); overlap_table match {c['overlap_table_all_cells_match']}; decay_table match "
                 f"{c['decay_table_all_cells_match']} (from L=256 rows: {c['decay_table_from_L256_rows_all_cells_match']}); row 0 "
                 f"first-anchor overlap = 1 and drop = own drop at N/128, N/64: {c['row0_first_pass_analysed_budgets']}, at all six "
                 f"budgets: {c['row0_first_pass_all_budgets']}"
                 + "".join(f"; exception {fl}: {json.dumps(v['units_not_identical'])}" for fl, v in c["row0_first"].items()
                           if v["units_not_identical"]))
    open(path, "w").write("\n".join(L) + "\n")


def write_rows_md(path, rows, reading):
    L = ["# B7 stage 1 (S13): row-offset summary of the b1 blocks (dev, quarter position, L=256)", "",
         "Row 0 is the anchor row (block-first anchor: its exact set is the row's own top-m). Segment means are task-equal "
         "(balanced design: equal to the pooled mean). CIs: cluster bootstrap [boot] (task:seq clusters, 2000 resamples "
         "within task, seed 202609102) and task-stratified t [t] (df=15; delta method for ratios). Ratio = segment mean of "
         "anchor drop / segment mean of own (per-query) top-m drop, same m.", ""]
    for m in MODELS:
        r = rows[m]
        L += [f"## {MODEL_NAMES[m]}", ""]
        for f in (1 / 128, 1 / 64):
            t = tag(f)
            L.append(f"### m = {mlabel(f)}: segment means [boot] ")
            keys = [f"err.first.{t}.anchor_only", f"err.first.{t}.drop", f"err.own.{t}.drop", f"err.prev.{t}.anchor_only",
                    f"err.prev.{t}.drop", f"vec.first.{t}.overlap_with_own", f"vec.first.{t}.outside_mass",
                    f"vec.prev.{t}.outside_mass"]
            lines = []
            for j, lab in enumerate(r["segments"]):
                lines.append([lab] + [f"{fr(r['segment_table'][k][j]['mean'])} {ci(r['segment_table'][k][j])}" for k in keys])
            L.append(md_table(["rows", "first 0-order", "first drop", "own drop", "prev 0-order", "prev drop",
                               "overlap first", "outside mass first", "outside mass prev"], lines))
            L.append("")
            for an in ("first", "prev"):
                lines = []
                for x in r["ratios"][f"{an}.{mlabel(f)}"]:
                    lines.append([x["rows"], fr(x["ratio"]["estimate"], 3), ci(x["ratio"], 3), ci(x["ratio"], 3, "ci95_t"),
                                  fr(x["difference"]["estimate"]), ci(x["difference"]), ci(x["difference"], 4, "ci95_t")])
                L += [f"Ratio {an} drop / own drop, m = {mlabel(f)}", "",
                      md_table(["rows", "ratio", "[boot]", "[t]", "difference", "[boot]", "[t]"], lines), ""]
                c = r["contrasts"][f"{an}.{mlabel(f)}"]
                lines = [[k, fr(v["estimate"], 4), ci(v, 4), ci(v, 4, "ci95_t"), v["reading"]["contains_zero"]] for k, v in c.items()]
                L += [f"Paired contrasts ({an}, m = {mlabel(f)})", "", md_table(["contrast", "estimate", "[boot]", "[t]", "union contains 0"], lines), ""]
                c = r["post_hoc_contrasts"][f"{an}.{mlabel(f)}"]
                lines = [[k, fr(v["estimate"], 4), ci(v, 4), ci(v, 4, "ci95_t"), v["reading"]["contains_zero"]] for k, v in c.items()]
                L += [f"Post-hoc contrasts, not pre-registered ({an}, m = {mlabel(f)})", "",
                      md_table(["contrast", "estimate", "[boot]", "[t]", "union contains 0"], lines), ""]
        q = r["L32_quartile_contrast_first_anchor_only_1_64"]
        L += ["### L=32, first anchor, zero-order remainder, m = N/64", "",
              md_table(["quantity", "estimate", "[boot]", "[t]"],
                       [[k, fr(v["estimate"]), ci(v), ci(v, 4, "ci95_t")] for k, v in q.items()]), ""]
        lines = []
        for f in (1 / 128, 1 / 64):
            for x in r["causal_anchor_outside_mass_by_segment"][mlabel(f)]:
                lines.append([mlabel(f), x["rows"], f"{fr(x['prev_minus_first']['estimate'])} {ci(x['prev_minus_first'])}",
                              f"{fr(x['prevmean_minus_first']['estimate'])} {ci(x['prevmean_minus_first'])}"])
        L += ["### Outside mass, prev/prevmean minus first, by segment", "",
              md_table(["m", "rows", "prev - first [boot]", "prevmean - first [boot]"], lines), ""]
    L += ["## Pre-registered reading for S39", "", f"- Branch: {reading['branch']}",
          f"- Main contrast readings: {json.dumps(reading['main_contrast'])}",
          f"- Early contrast readings: {json.dumps(reading['early_contrast'])}",
          f"- Mixed-model rule: {reading['note_on_mixed_models']}",
          f"- Early contrast per model: {json.dumps(reading['early_contrast_per_model_clause'])}",
          f"- 'Both errors fall' (rows 1-7 -> 192-255, intervals below zero): {json.dumps(reading['both_errors_fall_rows_1_7_to_192_255'])}; "
          f"supported: {reading['both_errors_fall_supported']}",
          "", "Sentence:", "", reading["sentence"], "", reading["not_allowed"], ""]
    L += ["## Checks", ""]
    for m in MODELS:
        c = rows[m]["checks"]
        L.append(f"- {m}: rows 0-31 across L max|d| = {c['cross_L_rows_0_31_maxabs']:.2e} (<= 2e-6: {c['cross_L_pass']}); "
                 f"tab:app_decay cells reproduced: {c['decay_table_all_cells_match']} (from L=256 rows: "
                 f"{c['decay_table_from_L256_rows_all_cells_match']}); row 0 overlap = 1 and anchor drop = own drop at N/128, N/64: "
                 f"{c['row0_first_pass_analysed_budgets']}; row-0 ratio = {json.dumps(c['row0_ratio_first'])}; "
                 f"task-equal = pooled max|d| {c['task_equal_equals_pooled_maxabs']:.1e}")
    open(path, "w").write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------------------

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.normpath(os.path.join(here, "..", "..")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    R = lambda *p: os.path.join(args.repo, *p)  # noqa: E731
    os.makedirs(args.out, exist_ok=True)
    per_model, rows, cl_cache = {}, {}, {}
    with Pool(args.workers) as pool:
        for m in MODELS:
            dev = part_share(pool, cl_cache, R("results/pod_results/b2"), R("results/b2"), m, B2_FRACS,
                             "{t}.anchor_tail_mass", "vec.{t}.outside_share_true", "vec.{t}.p_out_true")
            test = part_share(pool, cl_cache, R("results/pod_results/b4_test"), R("results/b4_test"), m, B2_FRACS,
                              "{t}.tail_mass", "vec.{t}.outside_share_true", None)
            b1, b1_checks = b1_part(pool, R("results/pod_results/b1"), R("results/b1/aggregate.json"), m, cl_cache)
            curves = b1.pop("row_curves_L256")
            row_keys = ("segments", "segment_table", "ratios", "contrasts", "post_hoc_contrasts",
                        "L32_quartile_contrast_first_anchor_only_1_64")
            rows[m] = {k: b1.pop(k) for k in row_keys}
            rows[m]["causal_anchor_outside_mass_by_segment"] = {
                k.split(".", 1)[1]: v for k, v in b1["causal_anchor_outside_mass"].items() if k.startswith("by_segment.")}
            rows[m]["row_curves_L256"] = curves
            rows[m]["checks"] = {k: v for k, v in b1_checks.items() if k != "cross_L_by_key_max"}
            rows[m]["units"], rows[m]["df_t"] = b1["units"], b1["df_t"]
            checks = dict(dev_b2=dev.pop("checks"), test_b4=test.pop("checks"), b1=b1_checks)
            p = PREVIEW[m]
            d, t = dev["stats"]["1/128"]["all"], test["stats"]["1/128"]["all"]
            acceptance = dict(
                dev_window_mean_share_median=[round(d["window_mean_median"], 3), p["share_window_mean_median"]],
                dev_tail_median=[round(d["tail_median"], 3), p["tail_median"]],
                test_window_mean_share_median=[round(t["window_mean_median"], 3), p["test_share"]],
                test_tail_median=[round(t["tail_median"], 3), p["test_tail"]],
                preview_per_query_median=[round(d["per_query"]["median"], 3), p["per_query_median"]],
                preview_gt_half=[round(d["per_query"]["gt_half"], 3), p["gt_half"]])
            acceptance["exact_matches"] = {k: v[0] == v[1] for k, v in acceptance.items() if not k.startswith("preview")}
            per_model[m] = dict(model=m, model_name=MODEL_NAMES[m], dev_b2=dev, test_b4=test, b1=b1, checks=checks,
                                acceptance_vs_plan=acceptance)
    rule_invariant = any(per_model[m]["dev_b2"]["stats"]["1/128"]["all"]["per_query"]["gt_half"] >= .10 for m in MODELS)
    for m in MODELS:
        per_model[m]["s39_rule_share_gt_half_ge_10pct_any_model"] = rule_invariant
        with open(os.path.join(args.out, f"stage1_{m}.json"), "w") as f:
            json.dump(per_model[m], f, ensure_ascii=False, indent=1)
    reading = reading_for_s39(rows)
    rows_out = dict(models=rows, reading_for_s39=reading,
                    preview_vs_plan={m: dict(
                        ratio_1_7=[next(x["ratio"]["estimate"] for x in rows[m]["ratios"]["first.1/64"] if x["rows"] == "1-7"),
                                   PREVIEW[m]["ratio_1_7"]],
                        ratio_8_15=[next(x["ratio"]["estimate"] for x in rows[m]["ratios"]["first.1/64"] if x["rows"] == "8-15"),
                                    PREVIEW[m]["ratio_8_15"]],
                        ratio_192_255=[next(x["ratio"]["estimate"] for x in rows[m]["ratios"]["first.1/64"] if x["rows"] == "192-255"),
                                       PREVIEW[m]["ratio_192_255"]],
                        own_drop_1_7=[rows[m]["segment_table"]["err.own.f0.015625.drop"][1]["mean"], PREVIEW[m]["own_1_7"]],
                        own_drop_192_255=[rows[m]["segment_table"]["err.own.f0.015625.drop"][9]["mean"], PREVIEW[m]["own_192_255"]])
                        for m in MODELS})
    with open(os.path.join(args.out, "stage1_rows.json"), "w") as f:
        json.dump(rows_out, f, ensure_ascii=False, indent=1)
    write_stage1_md(os.path.join(args.out, "stage1.md"), per_model, rule_invariant)
    write_rows_md(os.path.join(args.out, "stage1_rows.md"), rows, reading)
    print(json.dumps(dict(done=True, out=args.out, rule_invariant=rule_invariant, branch=reading["branch"])))


if __name__ == "__main__":
    main()
