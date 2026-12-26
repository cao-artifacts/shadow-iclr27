"""Aggregate the S25 b7_shared_set sweep (results/round1/S25/b7_shared/<split>/<model>/*.npz + summary.jsonl).

Statistics are task-equal cluster means (cluster = task:seq; item-equal inside a cluster; bootstrap = 2000
resamples of clusters within each task, seed 202609102, the b4_aggregate draw order, via b7_stage1.Clusters)
with bootstrap and stratified-t 95% intervals; contrasts and ratios are computed inside the same resamples,
and a contrast is read by the union of the two intervals (b7_stage1.interval_reading). Pooled per-query
medians get a cluster-bootstrap interval (resample clusters, pool their queries).

Pre-registered readings (fixed in this file before the test sweep was aggregated; spec S25 + review2):
  (a) block-shared set, test, L = 32, quarter + late pooled, anchor = first, m = N/128:
      a1 p_a-weighted persistence of the anchor's top-32 non-sink keys (sink positions 0-3 removed from the
         anchor ranking) in each row's own top-2m >= .9;
      a2 pooled median of the per-query capture share (history-conditional mass inside H_anchor) >= .8 on
         both models;
      a3 capture ratio Q4/Q1 (mean capture share of rows 24-31 over rows 0-7) >= .95;
      all three on both models -> scoped "block-shared set"; else "capture most, but not all" + sink share.
  (b) drift, test, L = 32, first anchor, zero-order, m = N/64 (the quoted .0176/.0286 setting):
      flat := Q3/Q1 <= 1.15 (task-equal ratio); rises := Q3/Q1 > 1.15 and Q3-Q1 interval above 0.
      If the pre-question block is flat (like quarter) and late rises on both models -> attribute the rise to
      the start of the question. max4 sentence only if 1 - mean_{Q2-Q4}(max4)/mean_{Q2-Q4}(first) > .25 at
      late (same m, zero-order) on both models.
  (c') L = 256, quarter and pre-question separately, first anchor, zero-order, m = N/64, row segments from
      row 1 (row 0 alone): E = e^hist(rows 192-255) - e^hist(rows 1-31) interval above 0 while the full error
      falls (full(rows 192-255) - full(rows 1-31) interval below 0) -> sentence 1; (vi) rows 225-255: full
      error increases with D over D = 0, 32, 96, 224 (point estimates) and D224 - D0 interval above 0 ->
      sentence 2 with X = mean at D = 0, Y = at D = 224. One significant -> only its sentence, the other
      reported with "interval contains 0"; neither -> the null sentence. A sentence is used for a position only
      when it holds on both models.
Usage: source code/env.sh; python code/round1/S25/aggregate_b7.py --split test --out results/round1/S25/b7_shared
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

import b7_shared_set as b7
from b7_stage1 import Clusters, interval_reading, REPS

MODELS = ("llama", "qwen")
MODEL_NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
RE = re.compile(r"^(llama|qwen)\.(.+)_(\d+)\.L(\d+)\.h(\d+)\.(quarter(?:\.L\d+)?|late(?:\.L\d+)?|s\d+\.L\d+)\.npz$")
T128, T64, T4 = b7.tag(1 / 128), b7.tag(1 / 64), b7.tag(1 / 4)
FLAB = {T128: "N/128", T64: "N/64", T4: "N/4"}
AF = {n: i for i, n in enumerate(b7.ANCHOR_FIELDS)}
OF = {n: i for i, n in enumerate(b7.OWN_FIELDS)}
BF = {n: i for i, n in enumerate(b7.BASE_FIELDS)}
VF = {n: i for i, n in enumerate(b7.VI_FIELDS)}
SEG256 = ((0, 1), (1, 32), (32, 64), (64, 128), (128, 192), (192, 256))
B1_AGG = "results/b1/aggregate.json"


def seglab(s, e):
    return f"{s}" if e - s == 1 else f"{s}-{e - 1}"


def fr(x, nd=4):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def ci(st, nd=4, key="ci95_boot"):
    return f"[{st[key][0]:.{nd}f}, {st[key][1]:.{nd}f}]"


# ------------------------------------------------------------------ loading
def parse_window(w):
    if w.startswith("quarter") or w.startswith("late"):
        pos, _, lt = w.partition(".L")
        return pos, int(lt) if lt else 32
    s, lt = w.split(".L")
    return "preq", int(lt)


def _load(path):
    with np.load(path) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def load_split(root, model, workers, partial=False):
    paths = sorted(glob.glob(os.path.join(root, model, "*.npz")))
    summ = {}
    with open(os.path.join(root, model, "summary.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            summ[(r["unit"], r["window"])] = r
    metas = []
    for p in paths:
        mt = RE.match(os.path.basename(p))
        if not mt:
            raise ValueError(p)
        model_, task, seq, layer, head, w = mt.groups()
        pos, L = parse_window(w)
        if partial and (f"{model_}.{task}_{seq}.L{layer}.h{head}", w) not in summ:
            continue
        metas.append(dict(unit=f"{model_}.{task}_{seq}.L{layer}.h{head}", task=task, seq=int(seq), layer=int(layer),
                          head=int(head), window=w, pos=pos, L=L, cluster=f"{task}:{seq}", synth=task in b7.SYNTH))
    paths = [os.path.join(root, model, f"{m['unit']}.{m['window']}.npz") for m in metas]
    with Pool(workers) as pool:
        arrays = pool.map(_load, paths, chunksize=32)
    for m in metas:
        m["scalars"] = summ[(m["unit"], m["window"])]["scalars"]
    if len(summ) != len(metas) and not partial:
        raise ValueError(f"{model}: {len(summ)} summary rows vs {len(metas)} npz")
    return metas, arrays


class Group:
    """Windows of one (position set, L) with their cluster structure."""

    def __init__(self, metas, arrays, sel):
        self.metas = [metas[i] for i in sel]
        self.arr = [arrays[i] for i in sel]
        self.clusters = [m["cluster"] for m in self.metas]
        self.cl = Clusters(self.clusters)
        self.n = len(sel)

    def stack(self, fn):
        return np.stack([fn(a, m) for a, m in zip(self.arr, self.metas)]).astype(np.float64)

    def lin(self, x):
        """x: (n_windows, k) -> list of dicts (task-equal mean, boot and t intervals) per column."""
        xm, _ = self.cl.cluster_means(self.clusters, x)
        est, lo, hi, tlo, thi = self.cl.linear(xm)
        return [dict(estimate=float(est[j]), ci95_boot=[float(lo[j]), float(hi[j])], ci95_t=[float(tlo[j]), float(thi[j])])
                for j in range(x.shape[1])]

    def stat(self, x, f, read=False):
        xm, _ = self.cl.cluster_means(self.clusters, x)
        st = self.cl.stat(xm, f)
        if read:
            st["reading"] = interval_reading(st)
        return st

    def pooled_median(self, rowsfn, boot=True):
        """rowsfn(a, m) -> 1-D per-query values of the window; pooled median + cluster bootstrap interval."""
        per = [np.asarray(rowsfn(a, m), np.float64) for a, m in zip(self.arr, self.metas)]
        flat = np.concatenate(per)
        out = dict(median=float(np.median(flat)), mean=float(flat.mean()), p10=float(np.quantile(flat, .1)),
                   queries=int(flat.size))
        if boot:
            cl = self.cl
            idx = defaultdict(list)
            for i, c in enumerate(self.clusters):
                idx[c].append(i)
            pc = [np.concatenate([per[i] for i in idx[name]]) for name in cl.names]
            meds = np.empty(REPS)
            for r in range(REPS):
                meds[r] = np.median(np.concatenate([pc[g[i]] for g, ix in zip(cl.groups, cl.idx) for i in ix[r]]))
            out["median_ci95_boot"] = [float(v) for v in np.quantile(meds, [.025, .975])]
        return out


def quart(x):
    L = x.shape[-1]
    return np.stack([x[..., i * L // 4:(i + 1) * L // 4].mean(axis=-1) for i in range(4)], axis=-1)


def rowsA(a, an, t, field):
    return a[f"vec.rows.{an}.{t}"][AF[field]]


def capture(a, an, t):
    return 1 - a[f"vec.rows.{an}.{t}"][AF["pi_out"]].astype(np.float64)


# ------------------------------------------------------------------ blocks of the report
def shared_set_block(g, an, t, boot_median=True):
    """(i)-(iii) and the rule-(a) quantities for one group, anchor and budget."""
    res = {}
    P = g.stack(lambda a, m: a[f"vec.pers.{an}.{t}"].reshape(-1))            # (n, 2*2*2*5)
    shape = (2, 2, 2, len(b7.STRATA))
    pers = {}
    for sr, srn in enumerate(("sink_kept", "sink_removed")):
        for kk, kn in enumerate(("top_m", "top_2m")):
            for ww, wn in enumerate(("unweighted", "pa_weighted")):
                for s, sn in enumerate(b7.STRATA_NAMES):
                    j = np.ravel_multi_index((sr, kk, ww, s), shape)
                    col = P[:, j]
                    ok = np.isfinite(col)
                    entry = dict(pooled_mean=float(col[ok].mean()) if ok.any() else None, windows=int(ok.sum()))
                    if ok.all():
                        entry.update(g.lin(col[:, None])[0])
                    pers[f"{srn}.{kn}.{wn}.{sn}"] = entry
    res["persistence"] = pers
    Q = g.stack(lambda a, m: a[f"vec.persq.{an}.{t}"].reshape(-1))            # (n, 2*4)
    res["persistence_by_quartile_top2m_weighted_1_32"] = {
        srn: [e["estimate"] for e in g.lin(Q[:, sr * 4:(sr + 1) * 4])] for sr, srn in enumerate(("sink_kept", "sink_removed"))}
    H = g.stack(lambda a, m: a[f"vec.phist.{an}.{t}"].reshape(-1)).sum(axis=0).reshape(2, 2, len(b7.STRATA), b7.NBINS)
    res["persistence_hist_counts"] = {f"{srn}.{kn}.{sn}": H[sr, kk, s].astype(int).tolist()
                                      for sr, srn in enumerate(("sink_kept", "sink_removed"))
                                      for kk, kn in enumerate(("top_m", "top_2m")) for s, sn in enumerate(b7.STRATA_NAMES)}
    # (ii) capture shares
    res["capture_median"] = g.pooled_median(lambda a, m: capture(a, an, t), boot=boot_median)
    res["capture_nosink_median"] = g.pooled_median(lambda a, m: rowsA(a, an, t, "pi_in_nosink"), boot=False)
    res["sink_share_of_capture_median"] = g.pooled_median(
        lambda a, m: 1 - rowsA(a, an, t, "pi_in_nosink").astype(np.float64) / np.maximum(capture(a, an, t), 1e-30), boot=False)
    res["pi_sink_median"] = g.pooled_median(lambda a, m: a["vec.rows.base"][BF["pi_sink"]], boot=False)
    res["own_capture_median"] = g.pooled_median(lambda a, m: a[f"vec.rows.own.{t}"][OF["pi_in"]], boot=False)
    res["own_capture_nosink_median"] = g.pooled_median(lambda a, m: a[f"vec.rows.own.{t}"][OF["pi_in_nosink"]], boot=False)
    res["inter_capture_median"] = g.pooled_median(lambda a, m: a[f"vec.rows.own.{t}"][OF["pi_inter"]], boot=False)
    res["inter_capture_nosink_median"] = g.pooled_median(lambda a, m: a[f"vec.rows.own.{t}"][OF["pi_inter_nosink"]], boot=False)
    rel = lambda a, m: capture(a, an, t) / np.maximum(a[f"vec.rows.own.{t}"][OF["pi_in"]].astype(np.float64), 1e-30)
    res["relative_capture_median"] = g.pooled_median(rel, boot=False)
    res["relative_capture_ge_0.8"] = float(np.mean(np.concatenate([rel(a, m) >= .8 for a, m in zip(g.arr, g.metas)])))
    res["capture_gt_half_outside"] = float(np.mean(np.concatenate([capture(a, an, t) < .5 for a, m in zip(g.arr, g.metas)])))
    C = g.stack(lambda a, m: quart(capture(a, an, t)))
    res["capture_quartiles"] = g.lin(C)
    res["capture_q4_over_q1"] = g.stat(C, lambda th: th[..., 3] / th[..., 0])
    res["capture_q4_minus_q1"] = g.stat(C, lambda th: th[..., 3] - th[..., 0], read=True)
    CN = g.stack(lambda a, m: quart(rowsA(a, an, t, "pi_in_nosink").astype(np.float64)))
    res["capture_nosink_quartiles"] = g.lin(CN)
    res["inter_union"] = {k: g.lin(g.stack(lambda a, m, k=k: np.array([m["scalars"][f"own.{t}.{k}"]])))[0]
                          for k in ("inter_frac", "union_frac", "inter_frac_nosink", "union_frac_nosink")}
    # (iii) output contribution, overlap
    res["contrib_quartiles"] = g.lin(g.stack(lambda a, m: quart(rowsA(a, an, t, "contrib").astype(np.float64))))
    res["overlap_quartiles"] = g.lin(g.stack(lambda a, m: quart(rowsA(a, an, t, "overlap").astype(np.float64))))
    res["sink_in_H_mean"] = float(np.mean([m["scalars"][f"{an}.{t}.sink_in_H"] for m in g.metas]))
    return res


def error_quartiles(g, an, t, rem):
    X = g.stack(lambda a, m: quart(a[f"err.{an}.{t}.{rem}"].astype(np.float64)))
    return dict(plain_mean=[float(v) for v in X.mean(axis=0)], task_equal=g.lin(X),
                q3_over_q1=g.stat(X, lambda th: th[..., 2] / th[..., 0]),
                q3_minus_q1=g.stat(X, lambda th: th[..., 2] - th[..., 0], read=True),
                q4_over_q1=g.stat(X, lambda th: th[..., 3] / th[..., 0]))


def max4_reduction(g, t, rem="zo"):
    X = g.stack(lambda a, m: np.concatenate([quart(a[f"err.max4.{t}.{rem}"].astype(np.float64)),
                                             quart(a[f"err.first.{t}.{rem}"].astype(np.float64))]))
    return g.stat(X, lambda th: 1 - th[..., 1:4].mean(axis=-1) / th[..., 5:8].mean(axis=-1))


def segments256(g, fn):
    """fn(a, m) -> (256,) per-row values; returns per-segment task-equal means and the (192-255) - (1-31) contrast."""
    X = g.stack(lambda a, m: np.array([np.asarray(fn(a, m), np.float64)[s:e].mean() for s, e in SEG256]))
    lin = g.lin(X)
    st = g.stat(X, lambda th: th[..., 5] - th[..., 1], read=True)
    return dict(segments={seglab(s, e): lin[j] for j, (s, e) in enumerate(SEG256)}, contrast_192_255_minus_1_31=st)


def c_prime_block(g):
    out = {}
    for t in (T128, T64):
        for rem in ("zo", "drop"):
            out[f"first.{FLAB[t]}.{rem}.full"] = segments256(g, lambda a, m, t=t, rem=rem: a[f"err.first.{t}.{rem}"])
            out[f"first.{FLAB[t]}.{rem}.hist"] = segments256(g, lambda a, m, t=t, rem=rem: rowsA(a, "first", t, f"hist_{rem}"))
            out[f"first.{FLAB[t]}.{rem}.err_over_h"] = segments256(
                g, lambda a, m, t=t, rem=rem: a[f"err.first.{t}.{rem}"].astype(np.float64) / a["vec.rows.base"][BF["h"]])
        out[f"own.{FLAB[t]}.drop.full"] = segments256(g, lambda a, m, t=t: a[f"err.own.{t}.drop"])
        out[f"own.{FLAB[t]}.drop.hist"] = segments256(g, lambda a, m, t=t: a[f"vec.rows.own.{t}"][OF["hist_drop"]])
        out[f"first.{FLAB[t]}.pi_out"] = segments256(g, lambda a, m, t=t: rowsA(a, "first", t, "pi_out"))
        out[f"first.{FLAB[t]}.overlap"] = segments256(g, lambda a, m, t=t: rowsA(a, "first", t, "overlap"))
    out["in_block_mass_1_minus_h"] = segments256(g, lambda a, m: 1 - a["vec.rows.base"][BF["h"]].astype(np.float64))
    out["question_rows_fraction"] = segments256(g, lambda a, m: a["vec.rows.base"][BF["qrow"]])
    # (iv) quartile distributions of 1-h, err/h, e^hist (per-row pooled quartile medians and task-equal means)
    q = {}
    for name, fn in (("1-h", lambda a, m: 1 - a["vec.rows.base"][BF["h"]].astype(np.float64)),
                     ("err_over_h", lambda a, m: a[f"err.first.{T64}.zo"].astype(np.float64) / a["vec.rows.base"][BF["h"]]),
                     ("e_hist", lambda a, m: rowsA(a, "first", T64, "hist_zo").astype(np.float64)),
                     ("e_full", lambda a, m: a[f"err.first.{T64}.zo"].astype(np.float64))):
        rows = np.stack([np.asarray(fn(a, m), np.float64) for a, m in zip(g.arr, g.metas)])
        L = rows.shape[1]
        q[name] = dict(pooled_median=[float(np.median(rows[:, i * L // 4:(i + 1) * L // 4])) for i in range(4)],
                       pooled_p90=[float(np.quantile(rows[:, i * L // 4:(i + 1) * L // 4], .9)) for i in range(4)],
                       task_equal_mean=[e["estimate"] for e in g.lin(quart(rows))])
    out["quartile_distributions_first_N64_zo"] = q
    return out


def vi_block(g):
    out = {}
    for rs, names, key in (("R", b7.VI_R_ANCHORS, "vec.vi.R"), ("R2", b7.VI_R2_ANCHORS, "vec.vi.R2")):
        for fi, frac in enumerate(b7.VI_FRACS):
            t = b7.tag(frac)
            for field in b7.VI_FIELDS:
                X = g.stack(lambda a, m: a[key][:, fi, VF[field]].mean(axis=-1))       # (n, anchors)
                lin = g.lin(X)
                ent = dict(means={n: lin[j] for j, n in enumerate(names)})
                ref = 0
                for j, n in enumerate(names):
                    if j == ref:
                        continue
                    ent[f"{n}-{names[ref]}"] = g.stat(X, lambda th, j=j: th[..., j] - th[..., ref], read=True)
                if rs == "R":
                    means = [lin[names.index(d)]["estimate"] for d in ("D0", "D32", "D96", "D224")]
                    ent["monotone_increasing_in_D"] = bool(all(b > a_ for a_, b in zip(means, means[1:])))
                out[f"{rs}.{FLAB[t]}.{field}"] = ent
    qf = g.stack(lambda a, m: np.array([a["vec.rows.base"][BF["qrow"]][b7.VI_R[0]:b7.VI_R[1]].mean()]))
    out["R_question_row_fraction"] = float(qf.mean())
    return out


def overlap_decay_repro(metas, arrays, model):
    """dev: b1 overlap_table (first/prev/prevmean x 6 budgets x L) and decay_table (first/prev, N/64 zo)."""
    agg = json.load(open(os.path.join(b7.REPO, B1_AGG)))
    ov_ref = {(r[0], r[1], r[2]): r[3:] for r in agg["overlap_table"] if r[0] == model}
    dec_ref = {(r[0], r[1], r[2]): r[3:] for r in agg["decay_table"] if r[0] == model}
    ov_rows, dec_rows, ok_ov, ok_dec = [], [], True, True
    for L in (32, 64, 128, 256):
        sel = [i for i, m in enumerate(metas) if m["pos"] == "quarter" and m["L"] == L]
        for ai, an in enumerate(b7.B1_ANCHORS):
            vals = [f"{np.mean([arrays[i]['vec.b1ov'][ai, fi].astype(np.float64).mean() for i in sel]):.3f}"
                    for fi in range(len(b7.B1_FRACS))]
            ok = vals == ov_ref[(model, L, an)]
            ok_ov &= ok
            ov_rows.append(dict(L=L, anchor=an, values=vals, reference=ov_ref[(model, L, an)], match=ok))
        for an in ("first", "prev"):
            X = np.stack([quart(arrays[i][f"err.{an}.{T64}.zo"].astype(np.float64)) for i in sel])
            vals = [f"{v:.4f}" for v in X.mean(axis=0)]
            ok = vals == dec_ref[(model, L, an)]
            ok_dec &= ok
            dec_rows.append(dict(L=L, anchor=an, values=vals, exact=X.mean(axis=0).tolist(), reference=dec_ref[(model, L, an)], match=ok))
    return dict(overlap_table=ov_rows, decay_table=dec_rows, overlap_all_match=bool(ok_ov), decay_all_match=bool(ok_dec))


def checks_block(metas, arrays):
    sc = [m["scalars"] for m in metas]
    out = dict(windows=len(metas),
               row0_identity_max=max(s["anchor_row0_identity"] for s in sc),
               row0_ehist_zo_max=max(s["anchor_row0_ehist_zo"] for s in sc),
               row0_efull_zo_max=max(s["anchor_row0_efull_zo"] for s in sc),
               own_tie_rows_total=int(sum(s.get("own_tie_rows", 0) for s in sc)),
               own_tie_windows=int(sum(1 for s in sc if s.get("own_tie_rows", 0))))
    vi = [s for s in sc if "vi_check_D224_vs_first_maxabs" in s]
    for k in ("vi_check_D224_vs_first_maxabs", "vi_check_prev_vs_prev_maxabs", "vi_check_R2_row0_vs_first_maxabs",
              "vi_check_R2_prev_vs_prev_maxabs", "vi_arow_max_pi_minus_T", "vi_arow_max_ehist_zo", "vi_arow_max_efull_zo"):
        out[k] = max(s[k] for s in vi) if vi else None
    out["vi_windows"] = len(vi)
    out["pass"] = bool(out["row0_identity_max"] <= 1e-5 and out["row0_ehist_zo_max"] <= 1e-5 and
                       (not vi or max(out[k] for k in out if k.startswith("vi_")) <= 1e-5))
    return out


# ------------------------------------------------------------------ readings
def reading_a(res):
    per = {}
    for model in MODELS:
        s = res[model]["shared_set"]["ql.L32"]["first"][T128]
        a1 = s["persistence"]["sink_removed.top_2m.pa_weighted.1-32"]["estimate"]
        a2 = s["capture_median"]["median"]
        a3 = s["capture_q4_over_q1"]["estimate"]
        per[model] = dict(a1_persistence_nosink_top32_top2m_weighted=a1, a1_pass=bool(a1 >= .9),
                          a2_capture_median=a2, a2_pass=bool(a2 >= .8), a3_capture_q4_over_q1=a3, a3_pass=bool(a3 >= .95),
                          sink_share_of_capture_median=s["sink_share_of_capture_median"]["median"],
                          pi_sink_median=s["pi_sink_median"]["median"],
                          persistence_sink_kept=s["persistence"]["sink_kept.top_2m.pa_weighted.1-32"]["estimate"])
    all_pass = all(per[m][k] for m in MODELS for k in ("a1_pass", "a2_pass", "a3_pass"))
    return dict(per_model=per, block_shared_set=all_pass,
                wording="scoped 'block-shared set'" if all_pass else "capture most, but not all (fallback) + sink share")


def reading_b(res):
    per = {}
    for model in MODELS:
        d = res[model]["drift"]
        e = {}
        for pos in ("quarter", "late", "preq", "late_synth", "late_lb"):
            if pos in d:
                x = d[pos]["first"][T64]["zo"]
                r = x["q3_over_q1"]["estimate"]
                e[pos] = dict(q3_over_q1=r, q3_over_q1_ci95_boot=x["q3_over_q1"]["ci95_boot"],
                              q3_minus_q1_above_zero=x["q3_minus_q1"]["reading"]["above_zero"],
                              flat=bool(r <= 1.15), rises=bool(r > 1.15 and x["q3_minus_q1"]["reading"]["above_zero"]),
                              plain_quartiles=x["plain_mean"])
        red = {FLAB[t]: d["late"]["max4_reduction_Q2_Q4"][t] for t in (T128, T64, T4)}
        e["max4_reduction_late_N64"] = red["N/64"]["estimate"]
        e["max4_reduction_late"] = {k: dict(estimate=v["estimate"], ci95_boot=v["ci95_boot"], ci95_t=v["ci95_t"]) for k, v in red.items()}
        per[model] = e
    attribute = all(per[m]["preq"]["flat"] and per[m]["quarter"]["flat"] and per[m]["late"]["rises"] for m in MODELS)
    max4 = all(per[m]["max4_reduction_late_N64"] > .25 for m in MODELS)
    return dict(per_model=per, attribute_rise_to_question_start=attribute, max4_sentence_allowed=max4)


def reading_c(res):
    out = {}
    for pos in ("quarter", "preq"):
        per = {}
        for model in MODELS:
            c = res[model]["c_prime"].get(pos)
            v = res[model]["vi"].get(pos)
            if c is None:
                continue
            eh = c[f"first.N/64.zo.hist"]["contrast_192_255_minus_1_31"]
            ef = c[f"first.N/64.zo.full"]["contrast_192_255_minus_1_31"]
            vv = v["R.N/64.full_zo"]
            d224 = vv["D224-D0"]
            per[model] = dict(
                ehist_contrast=eh["estimate"], ehist_union=eh["reading"]["union"], ehist_above_zero=eh["reading"]["above_zero"],
                full_contrast=ef["estimate"], full_union=ef["reading"]["union"], full_below_zero=ef["reading"]["below_zero"],
                sentence1=bool(eh["reading"]["above_zero"] and ef["reading"]["below_zero"]),
                vi_D0=vv["means"]["D0"]["estimate"], vi_D32=vv["means"]["D32"]["estimate"], vi_D96=vv["means"]["D96"]["estimate"],
                vi_D224=vv["means"]["D224"]["estimate"], vi_prev=vv["means"]["prev"]["estimate"],
                vi_D224_minus_D0=d224["estimate"], vi_D224_minus_D0_union=d224["reading"]["union"],
                vi_monotone=vv["monotone_increasing_in_D"],
                sentence2=bool(vv["monotone_increasing_in_D"] and d224["reading"]["above_zero"]))
        s1 = all(per[m]["sentence1"] for m in per) and len(per) == 2
        s2 = all(per[m]["sentence2"] for m in per) and len(per) == 2
        which = ("both" if s1 and s2 else "history_conditional_only" if s1 else "fixed_row_only" if s2 else "neither")
        out[pos] = dict(per_model=per, sentence1_both_models=s1, sentence2_both_models=s2, case=which)
    return out


# ------------------------------------------------------------------ main
def analyse_model(metas, arrays, split, model, heavy):
    idx = defaultdict(list)
    for i, m in enumerate(metas):
        idx[(m["pos"], m["L"])].append(i)
    Ls = sorted({m["L"] for m in metas})
    res = dict(windows=len(metas), counts={f"{p}.L{L}": len(v) for (p, L), v in sorted(idx.items())})
    res["checks"] = checks_block(metas, arrays)
    if split == "dev":
        res["b1_repro"] = overlap_decay_repro(metas, arrays, model)
    late32 = [i for i in idx[("late", 32)]]
    X = np.stack([quart(arrays[i][f"err.first.{T64}.zo"].astype(np.float64)) for i in late32])
    res["late_L32_first_N64_zo_plain"] = [float(v) for v in X.mean(axis=0)]
    groups = {}
    for L in Ls:
        for pos in ("quarter", "late", "preq"):
            if idx[(pos, L)]:
                groups[f"{pos}.L{L}"] = idx[(pos, L)]
        groups[f"ql.L{L}"] = idx[("quarter", L)] + idx[("late", L)]
        groups[f"late_synth.L{L}"] = [i for i in idx[("late", L)] if metas[i]["synth"]]
        groups[f"late_lb.L{L}"] = [i for i in idx[("late", L)] if not metas[i]["synth"]]
    G = {k: Group(metas, arrays, v) for k, v in groups.items() if v}
    # shared set statistics
    res["shared_set"] = {}
    for gk, g in G.items():
        if not heavy and not gk.endswith("L32"):
            continue
        res["shared_set"][gk] = {}
        for an in b7.ANCHORS:
            res["shared_set"][gk][an] = {}
            for frac in b7.ANCHOR_FRACS[an]:
                t = b7.tag(frac)
                boot = gk in ("ql.L32", "quarter.L32", "late.L32", "preq.L32") and an == "first" and t == T128
                res["shared_set"][gk][an][t] = shared_set_block(g, an, t, boot_median=boot)
        print(f"  {model} shared_set {gk}", flush=True)
    # drift: error quartiles (v)
    res["drift"] = {}
    for gk, g in G.items():
        pos, L = gk.split(".L")
        if L != "32" and not heavy:
            continue
        key = pos if L == "32" else f"{pos}.L{L}"
        blk = {}
        for an in b7.ANCHORS:
            blk[an] = {t: {rem: error_quartiles(g, an, t, rem) for rem in ("zo", "drop")}
                       for t in (b7.tag(f) for f in b7.ANCHOR_FRACS[an])}
        blk["own"] = {t: {"drop": error_quartiles(g, "own", t, "drop")} for t in (T128, T64, T4)}
        blk["max4_reduction_Q2_Q4"] = {t: max4_reduction(g, t) for t in (T128, T64, T4)}
        res["drift"][key] = blk
    # (c') and (vi) on L = 256
    res["c_prime"], res["vi"] = {}, {}
    for pos in ("quarter", "preq", "late", "late_synth", "late_lb"):
        g = G.get(f"{pos}.L256")
        if g is None:
            continue
        res["c_prime"][pos] = c_prime_block(g)
        res["vi"][pos] = vi_block(g)
    # figure data: capture share by block row, L = 32 and 256, first anchor
    fig = {}
    for gk in ("quarter.L32", "late.L32", "preq.L32", "quarter.L256", "preq.L256", "late.L256"):
        g = G.get(gk)
        if g is None:
            continue
        for t in (T128, T64):
            rows = g.stack(lambda a, m, t=t: capture(a, "first", t))
            lin = g.lin(rows)
            fig[f"capture_by_row.{gk}.{FLAB[t]}"] = dict(mean=[e["estimate"] for e in lin],
                                                         lo=[e["ci95_boot"][0] for e in lin], hi=[e["ci95_boot"][1] for e in lin])
    res["figure_data"] = fig
    return res


def markdown(split, res, readings):
    md = [f"# S25 b7_shared_set, {split} split", ""]
    for model in [m for m in MODELS if m in res]:
        r = res[model]
        md.append(f"## {MODEL_NAMES[model]}: windows {r['windows']}  ({', '.join(f'{k} {v}' for k, v in r['counts'].items())})")
        c = r["checks"]
        md.append(f"- checks: row-0 |pi_out - T| max {c['row0_identity_max']:.1e}, e^hist_zo(row 0) max {c['row0_ehist_zo_max']:.1e}, "
                  f"(vi) D224/prev vs main max {max(c['vi_check_D224_vs_first_maxabs'] or 0, c['vi_check_prev_vs_prev_maxabs'] or 0):.1e}, "
                  f"R' row0/prev {max(c['vi_check_R2_row0_vs_first_maxabs'] or 0, c['vi_check_R2_prev_vs_prev_maxabs'] or 0):.1e}, "
                  f"anchor-row pi-T {c['vi_arow_max_pi_minus_T'] or 0:.1e}; own-set tie rows {c['own_tie_rows_total']} "
                  f"in {c['own_tie_windows']} windows -> {'PASS' if c['pass'] else 'FAIL'}")
        md.append(f"- late L=32 first N/64 zero-order, plain quartile means: " + " / ".join(f"{v:.4f}" for v in r["late_L32_first_N64_zo_plain"]))
        if "b1_repro" in r:
            b = r["b1_repro"]
            md.append(f"- b1 overlap_table reproduced: {b['overlap_all_match']}; decay_table reproduced: {b['decay_all_match']}")
        md.append("")
        md.append("### Shared set, L=32 (task-equal means; capture median pooled over queries)")
        md.append("| group | anchor | m | capture median [boot] | own-set capture median | rel. capture median | share rows capture<.5 | capture Q1..Q4 | Q4/Q1 | pers. top-2m wtd 1-32 (sink kept / removed) | sink share of capture (median) | pi_sink median | |cap|/m | |cup|/m |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for gk in ("ql.L32", "quarter.L32", "late.L32", "preq.L32"):
            if gk not in r["shared_set"]:
                continue
            for an in b7.ANCHORS:
                for t, s in r["shared_set"][gk][an].items():
                    cm = s["capture_median"]
                    cmci = f" {ci(dict(ci95_boot=cm['median_ci95_boot']), 3)}" if "median_ci95_boot" in cm else ""
                    md.append(f"| {gk} | {an} | {FLAB[t]} | {cm['median']:.3f}{cmci} | {s['own_capture_median']['median']:.3f} | "
                              f"{s['relative_capture_median']['median']:.3f} | {s['capture_gt_half_outside']:.3f} | "
                              + "/".join(f"{e['estimate']:.3f}" for e in s["capture_quartiles"]) +
                              f" | {s['capture_q4_over_q1']['estimate']:.3f} | "
                              f"{s['persistence']['sink_kept.top_2m.pa_weighted.1-32']['estimate']:.3f} / "
                              f"{s['persistence']['sink_removed.top_2m.pa_weighted.1-32']['estimate']:.3f} | "
                              f"{s['sink_share_of_capture_median']['median']:.3f} | {s['pi_sink_median']['median']:.3f} | "
                              f"{s['inter_union']['inter_frac']['estimate']:.3f} | {s['inter_union']['union_frac']['estimate']:.2f} |")
        md.append("")
        md.append("### Persistence by anchor rank (first anchor, N/128, L=32, quarter+late; p_a-weighted, own top-m / top-2m)")
        md.append("| sink | 1 | 2-8 | 9-32 | 33-m |")
        md.append("|---|---|---|---|---|")
        s = r["shared_set"]["ql.L32"]["first"][T128]["persistence"]
        for srn in ("sink_kept", "sink_removed"):
            cells = []
            for sn in ("1", "2-8", "9-32", "33-m"):
                a_, b_ = s[f"{srn}.top_m.pa_weighted.{sn}"]["pooled_mean"], s[f"{srn}.top_2m.pa_weighted.{sn}"]["pooled_mean"]
                cells.append(f"{fr(a_, 3)} / {fr(b_, 3)}")
            md.append(f"| {srn} | " + " | ".join(cells) + " |")
        md.append("")
        md.append("### Drift, L=32: error quartile means (plain) and Q3/Q1 (task-equal, [boot])")
        md.append("| position | anchor | m | rem | Q1 | Q2 | Q3 | Q4 | Q3/Q1 | Q3-Q1 reading |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for pos in ("quarter", "late", "preq", "late_synth", "late_lb"):
            if pos not in r["drift"]:
                continue
            for an in ("first", "prev", "max4", "own"):
                for t, dd in r["drift"][pos][an].items():
                    for rem, x in dd.items():
                        if an in ("prev",) and rem == "drop":
                            continue
                        md.append(f"| {pos} | {an} | {FLAB[t]} | {rem} | " + " | ".join(f"{v:.4f}" for v in x["plain_mean"]) +
                                  f" | {x['q3_over_q1']['estimate']:.3f} {ci(x['q3_over_q1'], 3)} | "
                                  f"{'above 0' if x['q3_minus_q1']['reading']['above_zero'] else 'below 0' if x['q3_minus_q1']['reading']['below_zero'] else 'contains 0'} |")
        md.append("")
        md.append("max4 reduction of late Q2-Q4 mean zero-order error vs first (same m): " + ", ".join(
            f"{FLAB[t]} {v['estimate']:.3f} {ci(v, 3)}" for t, v in r["drift"]["late"]["max4_reduction_Q2_Q4"].items()))
        md.append("")
        for pos in ("quarter", "preq", "late", "late_synth"):
            if pos not in r["c_prime"]:
                continue
            c = r["c_prime"][pos]
            md.append(f"### L=256 row segments, {pos} (first anchor; task-equal means; contrast (192-255)-(1-31) [boot] / [t])")
            md.append("| series | " + " | ".join(seglab(s_, e_) for s_, e_ in SEG256) + " | contrast | reading |")
            md.append("|---|" + "---|" * (len(SEG256) + 2))
            for key in ("first.N/64.zo.full", "first.N/64.zo.hist", "first.N/64.drop.full", "first.N/64.drop.hist",
                        "first.N/128.zo.full", "first.N/128.zo.hist", "first.N/64.zo.err_over_h", "own.N/64.drop.full",
                        "own.N/64.drop.hist", "first.N/64.pi_out", "first.N/64.overlap", "in_block_mass_1_minus_h",
                        "question_rows_fraction"):
                x = c[key]
                cst = x["contrast_192_255_minus_1_31"]
                md.append(f"| {key} | " + " | ".join(f"{x['segments'][seglab(s_, e_)]['estimate']:.4f}" for s_, e_ in SEG256) +
                          f" | {cst['estimate']:+.4f} {ci(cst)} / {ci(cst, key='ci95_t')} | "
                          f"{'above 0' if cst['reading']['above_zero'] else 'below 0' if cst['reading']['below_zero'] else 'contains 0'} |")
            md.append("")
            v = r["vi"][pos]
            md.append(f"(vi) fixed rows 225-255, {pos} (R question-row fraction {v['R_question_row_fraction']:.3f}); means and contrast vs D0 [boot]:")
            md.append("| series | D0 | D32 | D96 | D224 | prev | D224-D0 | reading | monotone |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            for key in ("R.N/64.full_zo", "R.N/64.hist_zo", "R.N/64.full_drop", "R.N/64.hist_drop", "R.N/64.pi_out", "R.N/64.overlap",
                        "R.N/128.full_zo", "R.N/128.hist_zo", "R.N/128.pi_out"):
                x = v[key]
                d = x["D224-D0"]
                md.append(f"| {key} | " + " | ".join(f"{x['means'][n]['estimate']:.4f}" for n in b7.VI_R_ANCHORS) +
                          f" | {d['estimate']:+.4f} {ci(d)} | "
                          f"{'above 0' if d['reading']['above_zero'] else 'below 0' if d['reading']['below_zero'] else 'contains 0'} | {x['monotone_increasing_in_D']} |")
            md.append("| rows 33-63 | row32 | row0 | prev | row0-row32 | reading |  |  |  |")
            for key in ("R2.N/64.full_zo", "R2.N/64.hist_zo", "R2.N/64.pi_out"):
                x = v[key]
                d = x["row0-row32"]
                md.append(f"| {key} | " + " | ".join(f"{x['means'][n]['estimate']:.4f}" for n in b7.VI_R2_ANCHORS) +
                          f" | {d['estimate']:+.4f} {ci(d)} | {'above 0' if d['reading']['above_zero'] else 'below 0' if d['reading']['below_zero'] else 'contains 0'} |  |  |")
            md.append("")
    if readings:
        md.append("## Pre-registered readings")
        md.append("```json")
        md.append(json.dumps(readings, indent=1))
        md.append("```")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("dev", "test"))
    ap.add_argument("--root", default=os.path.join(b7.REPO, "results", "round1", "S25", "b7_shared"))
    ap.add_argument("--out", default=os.path.join(b7.REPO, "results", "round1", "S25", "b7_shared"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--light", action="store_true", help="shared-set statistics only for L = 32 (dev design pass)")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--partial", action="store_true", help="dry run on an unfinished sweep (windows in both npz and summary)")
    args = ap.parse_args()
    res = {}
    models = [m for m in args.models.split(",") if m]
    for model in models:
        os.makedirs(os.path.join(args.out, args.split, model), exist_ok=True)
        metas, arrays = load_split(os.path.join(args.root, args.split), model, args.workers, args.partial)
        print(f"{model}: {len(metas)} windows loaded", flush=True)
        res[model] = analyse_model(metas, arrays, args.split, model, heavy=not args.light)
        with open(os.path.join(args.out, args.split, model, "aggregate.json"), "w") as fh:
            json.dump(res[model], fh, indent=1)
        del metas, arrays
    readings = dict(a=reading_a(res), b=reading_b(res), c_prime=reading_c(res)) if len(models) == 2 else None
    out = dict(split=args.split, readings=readings, models={m: {k: res[m][k] for k in ("windows", "counts", "checks")} for m in models})
    with open(os.path.join(args.out, f"aggregate_{args.split}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    fig = {}
    for m in models:
        r = res[m]
        f = dict(capture_by_row=r["figure_data"])
        f["persistence_hist_first_N128_L32_quarter_late"] = r["shared_set"]["ql.L32"]["first"][T128]["persistence_hist_counts"]
        f["persistence_hist_bins"] = np.linspace(0, 1, b7.NBINS + 1).tolist()
        f["quartile_error_curves_L32_N64_zo"] = {
            pos: {an: dict(mean=[e["estimate"] for e in r["drift"][pos][an][T64]["zo"]["task_equal"]],
                           lo=[e["ci95_boot"][0] for e in r["drift"][pos][an][T64]["zo"]["task_equal"]],
                           hi=[e["ci95_boot"][1] for e in r["drift"][pos][an][T64]["zo"]["task_equal"]],
                           plain=r["drift"][pos][an][T64]["zo"]["plain_mean"])
                  for an in b7.ANCHORS}
            for pos in ("quarter", "late", "preq", "late_synth", "late_lb") if pos in r["drift"]}
        fig[m] = f
    with open(os.path.join(args.out, f"figure_data_{args.split}.json"), "w") as fh:
        json.dump(fig, fh, indent=1)
    with open(os.path.join(args.out, f"aggregate_{args.split}.md"), "w") as fh:
        fh.write(markdown(args.split, res, readings))
    print(json.dumps(readings, indent=1)[:4000])


if __name__ == "__main__":
    main()
