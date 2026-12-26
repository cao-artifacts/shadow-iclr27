"""Aggregate the norms128 sweep (YQb5 W5): arm levels and paired rankings under several error measures.

    source code/env.sh
    python3 code/rebuttal/offline/agg_norms128.py --sweep results/rebuttal/offline/norms128/sweep \
        --out results/rebuttal/offline/norms128 [--validate]

Statistics: windows averaged within a cluster (task:seq), clusters equal within task, tasks equal; 95% intervals from
the task-stratified cluster bootstrap (2000 resamples, seed 202609102) of code/anchor/capagg.py, with several
quantities resampled jointly (paired differences, ratios) by multi_cluster_boot of code/round2/T6/aggregate.py.
Measures (per window, then the b4 cluster mean):
  vmax        mean over rows of ||o_hat - o|| / Vmax                       (L2/Vmax, the paper's measure)
  onorm       mean over rows of ||o_hat - o|| / ||o||                      (output-relative, row mean)
  onorm_med   median over the window's rows of ||o_hat - o|| / ||o||       (per-window median)
  onorm_trim  10%-trimmed row mean of ||o_hat - o|| / ||o||
  onorm_fro   ||O_hat - O||_F / ||O||_F over the window's rows             (pooled relative error of the block)
  onorm_pool  sum over all rows of ||o_hat - o|| / sum of ||o||, as a ratio of cluster means (raw / onorm_mean)
  rms         mean over rows of ||o_hat - o|| / causal value RMS;  rms_med the per-window median
  raw         mean over rows of ||o_hat - o||;  vmax_med the per-window median of L2/Vmax
--validate compares the vmax (and, for S41, all four) per-window means with the archived rows of results/b4_test
(float32), results/round2/T6/t6a (float64), results/round1/S41/norms_test (float32, N/64) and results/round1/S20/b0_test
(float32, h2lab: own top-k with the zero-order remainder). It needs the archived test items 4-7.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                     # noqa: E402

F128, F64, F16, F8 = "f0.007812", "f0.015625", "f0.062500", "f0.125000"
GATE = f"gate.anchor_mass.{F128}.anchor_only"
ARM_LABEL = {
    "local.r8.p2": "local r8 P2 (standalone summary)",
    "local.r8.exactexp": "local r8 e^t (diagnostic)",
    "global.r8.exactexp": "global r8 e^t",
    "anchor_only.r0": "zero-order tilt only",
    f"gate.anchor_mass.{F128}.anchor_only": "gate N/128 + zero-order",
    f"gate.anchor_mass.{F128}.local8_p2": "gate128_p2 (N/128 exact + P2)",
    f"gate.anchor_mass.{F128}.drop": "gate N/128, drop",
    f"gate.query_own_topk.{F128}.drop": "own top-k N/128, drop",
    f"gate.query_own_topk.{F128}.anchor_only": "own top-k N/128 + zero-order",
    f"gate.anchor_mass.{F64}.anchor_only": "gate N/64 + zero-order",
    f"gate.anchor_mass.{F64}.local8_p2": "gate64_p2",
    f"gate.anchor_mass.{F64}.drop": "gate N/64, drop",
    f"gate.query_own_topk.{F64}.drop": "own top-k N/64, drop",
    f"gate.query_own_topk.{F64}.anchor_only": "own top-k N/64 + zero-order",
    f"gate.anchor_mass.{F16}.anchor_only": "gate N/16 + zero-order",
    f"gate.anchor_mass.{F8}.anchor_only": "gate N/8 + zero-order",
}
COMPARISONS = [
    ("gate-P2", GATE, "local.r8.p2", "gate N/128 + zero-order − local r8 P2"),
    ("gate128p2-P2", f"gate.anchor_mass.{F128}.local8_p2", "local.r8.p2", "gate128_p2 − local r8 P2"),
    ("own-gate.zero", f"gate.query_own_topk.{F128}.anchor_only", GATE, "zero-order: per-query set − anchor set (N/128)"),
    ("own-gate.drop", f"gate.query_own_topk.{F128}.drop", f"gate.anchor_mass.{F128}.drop", "drop: per-query set − anchor set (N/128)"),
    ("gate-own.zero", GATE, f"gate.query_own_topk.{F128}.anchor_only", "zero-order: anchor set − own set (N/128)"),
    ("gate-own.drop", f"gate.anchor_mass.{F128}.drop", f"gate.query_own_topk.{F128}.drop", "drop: anchor set − own set (N/128)"),
    ("gate.zero-own.drop", GATE, f"gate.query_own_topk.{F128}.drop", "gate+zero − own+drop (N/128, prereg mix)"),
    ("gate16-own128.zero", f"gate.anchor_mass.{F16}.anchor_only", f"gate.query_own_topk.{F128}.anchor_only", "zero-order: anchor set N/16 − own set N/128"),
    ("gate8-own128.zero", f"gate.anchor_mass.{F8}.anchor_only", f"gate.query_own_topk.{F128}.anchor_only", "zero-order: anchor set N/8 − own set N/128"),
    ("gate64-P2", f"gate.anchor_mass.{F64}.anchor_only", "local.r8.p2", "gate N/64 + zero-order − local r8 P2"),
    ("gate64-own64.zero", f"gate.anchor_mass.{F64}.anchor_only", f"gate.query_own_topk.{F64}.anchor_only", "zero-order: anchor − own (N/64)"),
    ("gate64-own64.drop", f"gate.anchor_mass.{F64}.drop", f"gate.query_own_topk.{F64}.drop", "drop: anchor − own (N/64)"),
    ("gate64.zero-own64.drop", f"gate.anchor_mass.{F64}.anchor_only", f"gate.query_own_topk.{F64}.drop", "gate+zero − own+drop (N/64; S41)"),
]
MEASURES = ("vmax", "onorm", "onorm_med", "onorm_trim", "onorm_fro", "onorm_pool", "rms", "rms_med", "raw", "vmax_med")
MEASURE_LABEL = {"vmax": "L2/Vmax (mean)", "onorm": "relative ‖ô−o‖/‖o‖ (row mean)",
                 "onorm_med": "relative (per-window median)", "onorm_trim": "relative (10% trimmed row mean)",
                 "onorm_fro": "relative (Frobenius per window)", "onorm_pool": "relative (pooled Σ‖ô−o‖/Σ‖o‖)",
                 "rms": "‖ô−o‖/value-RMS (mean)", "rms_med": "‖ô−o‖/value-RMS (per-window median)",
                 "raw": "absolute ‖ô−o‖ (mean)", "vmax_med": "L2/Vmax (per-window median)"}
PAPER = {  # tex numbers (L2/Vmax) for the validation table
    ("llama", "level", GATE): .0272, ("qwen", "level", GATE): .0338,
    ("llama", "level", "local.r8.p2"): .0695, ("qwen", "level", "local.r8.p2"): .0653,
    ("llama", "level", f"gate.anchor_mass.{F128}.local8_p2"): .0228, ("qwen", "level", f"gate.anchor_mass.{F128}.local8_p2"): .0290,
    ("llama", "level", f"gate.anchor_mass.{F128}.drop"): .0377, ("qwen", "level", f"gate.anchor_mass.{F128}.drop"): .0450,
    ("llama", "level", "local.r8.exactexp"): .0205, ("qwen", "level", "local.r8.exactexp"): .0268,
    ("llama", "diff", "gate-P2"): -.0423, ("qwen", "diff", "gate-P2"): -.0315,
    ("llama", "diff", "gate-own.drop"): .0138, ("qwen", "diff", "gate-own.drop"): .0197,
    ("llama", "diff", "gate-own.zero"): .0115, ("qwen", "diff", "gate-own.zero"): .0181,
    ("llama", "diff", "gate16-own128.zero"): .0018, ("qwen", "diff", "gate16-own128.zero"): .0035,
    ("llama", "diff", "gate8-own128.zero"): -.0024, ("qwen", "diff", "gate8-own128.zero"): -.0013,
    ("llama", "diff", "gate.zero-own.drop"): .0033, ("qwen", "diff", "gate.zero-own.drop"): .0084,
    ("llama", "closure", "gate128_p2"): .954, ("qwen", "closure", "gate128_p2"): .944,
}


def getter(measure, arm):
    if measure == "vmax":
        return lambda r: r["err_mean"][f"vmax.{arm}"]
    if measure == "vmax_med":
        return lambda r: r["err_median"][f"vmax.{arm}"]
    if measure == "onorm":
        return lambda r: r["err_mean"][f"onorm.{arm}"]
    if measure == "onorm_med":
        return lambda r: r["err_median"][f"onorm.{arm}"]
    if measure == "onorm_trim":
        return lambda r: r["scalars"][f"trim10.{arm}"]
    if measure == "onorm_fro":
        return lambda r: r["scalars"][f"fro.{arm}"]
    if measure == "rms":
        return lambda r: r["err_mean"][f"rms.{arm}"]
    if measure == "rms_med":
        return lambda r: r["err_median"][f"rms.{arm}"]
    if measure == "raw":
        return lambda r: r["err_mean"][f"raw.{arm}"]
    raise KeyError(measure)


ONORM_MEAN = lambda r: r["scalars"]["onorm_mean"]        # noqa: E731


def level(rows, measure, arm):
    if measure == "onorm_pool":
        st = C.ratio_of_means(rows, getter("raw", arm), ONORM_MEAN)
        return dict(mean=st["value"], ci95=st["ci95"], clusters=st["clusters"])
    return C.level(rows, getter(measure, arm))


def paired(rows, measure, a, b):
    if measure != "onorm_pool":
        return C.paired(rows, getter(measure, a), getter(measure, b))
    ga, gb = getter("raw", a), getter("raw", b)
    pc = C.per_cluster_values(rows, [ga, gb, ONORM_MEAN])
    st = C.multi_cluster_boot(pc, lambda x: (x[..., 0] - x[..., 1]) / x[..., 2])
    d = {c: float((v[0] - v[1]) / v[2]) for c, v in pc.items()}
    est = st["estimate"]
    side = sum((x < 0) if est < 0 else (x > 0) for x in d.values())
    per_task = {}
    by_t = defaultdict(dict)
    for c, v in pc.items():
        by_t[C.cluster_task(c)][c] = v
    for t, sub in sorted(by_t.items()):
        arr = np.asarray(list(sub.values()))
        val = float((arr[:, 0].mean() - arr[:, 1].mean()) / arr[:, 2].mean())
        tb = C.multi_cluster_boot(sub, lambda x: (x[..., 0] - x[..., 1]) / x[..., 2])
        per_task[t] = dict(diff=val, ci95=tb["ci95"], clusters=len(sub),
                           side=sum((d[c] < 0) if est < 0 else (d[c] > 0) for c in sub), n_neg=sum(d[c] < 0 for c in sub))
    return dict(diff=est, ci95=st["ci95"], clusters=st["clusters"], side=side, n_neg=sum(x < 0 for x in d.values()),
                per_task=per_task,
                per_item={c: d[c] for c in sorted(d, key=C.ckey)})


def closure(rows, measure, arm, p2="local.r8.p2", diag="local.r8.exactexp"):
    """g = (P2 - X) / (P2 - diag) on task-equal cluster means, joint resampling (T6 closure)."""
    if measure == "onorm_pool":
        gs = [getter("raw", p2), getter("raw", arm), getter("raw", diag)]
    else:
        gs = [getter(measure, p2), getter(measure, arm), getter(measure, diag)]
    st = C.multi_cluster_boot(C.per_cluster_values(rows, gs), lambda x: (x[..., 0] - x[..., 1]) / (x[..., 0] - x[..., 2]))
    return dict(value=st["estimate"], ci95=st["ci95"])


# ------------------------------------------------------------------ validation against archived rows
def _index(rows):
    return {(r["unit"], r["window"]): r for r in rows}


def _load_dir(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        with open(p) as fh:
            rows.extend(json.loads(line) for line in fh)
    for r in rows:                                    # S20 b0 rows have no cluster field
        r.setdefault("cluster", f"{r['task']}:{r['seq_index']}")
    return rows


def validate(rows_by_model):
    S = C.S
    sources = {
        "b4_test (float32)": (str(S / "results/b4_test/{m}/summary.jsonl"), {
            f"vmax.{k}": k for k in ("local.r8.p2", "local.r8.exactexp", "global.r8.exactexp", "anchor_only.r0",
                                     f"gate.anchor_mass.{F128}.anchor_only", f"gate.anchor_mass.{F128}.drop",
                                     f"gate.anchor_mass.{F128}.local8_p2", f"gate.query_own_topk.{F128}.drop",
                                     f"gate.anchor_mass.{F64}.anchor_only", f"gate.anchor_mass.{F64}.drop",
                                     f"gate.anchor_mass.{F64}.local8_p2", f"gate.query_own_topk.{F64}.drop",
                                     f"gate.anchor_mass.{F16}.anchor_only", f"gate.anchor_mass.{F8}.anchor_only")}),
        "T6 t6a (float64)": (str(S / "results/round2/T6/t6a/{m}/summary.jsonl"), {
            "vmax.local.r8.p2": "p2", "vmax.local.r8.exactexp": "diag", f"vmax.gate.anchor_mass.{F128}.anchor_only": "gate128_zero",
            f"vmax.gate.anchor_mass.{F128}.local8_p2": "gate128_p2", f"vmax.gate.anchor_mass.{F64}.local8_p2": "gate64_p2"}),
        "S41 norms_test (float32, N/64)": (str(S / "results/round1/S41/norms_test/{m}/summary.jsonl"), {
            f"{n}.{k}": f"{n}.{k}" for n in ("vmax", "onorm", "rms", "raw")
            for k in ("local.r8.p2", "local.r8.exactexp", "global.r8.exactexp", "anchor_only.r0",
                      f"gate.anchor_mass.{F64}.anchor_only", f"gate.query_own_topk.{F64}.drop")}),
        "S20 b0_test (float32, h2lab)": (str(S / "results/round1/S20/b0_test/{m}/summary_shard*.jsonl"), {
            f"vmax.gate.query_own_topk.{F128}.anchor_only": f"gate.query_own_topk.{F128}.anchor_only",
            f"vmax.gate.query_own_topk.{F64}.anchor_only": f"gate.query_own_topk.{F64}.anchor_only",
            f"vmax.gate.query_own_topk.{F128}.drop": f"gate.query_own_topk.{F128}.drop",
            f"vmax.gate.anchor_mass.{F128}.anchor_only": f"gate.anchor_mass.{F128}.anchor_only"}),
    }
    out = {}
    for src, (pattern, keymap) in sources.items():
        res = {}
        for model, rows in rows_by_model.items():
            ref = _index(_load_dir(pattern.format(m=model)))
            new = _index(rows)
            common_w = sorted(set(ref) & set(new))
            if len(common_w) != len(new) or len(ref) != len(new):
                raise C.Incomplete(f"validation {src} {model}: {len(common_w)} common windows, new {len(new)}, ref {len(ref)}")
            per_key = {}
            for nk, rk in keymap.items():
                diffs = np.array([abs(new[w]["err_mean"][nk] - ref[w]["err_mean"][rk]) for w in common_w])
                st_new = C.capagg().level_cluster_stat([new[w] for w in common_w], nk)
                st_ref = C.capagg().level_cluster_stat([ref[w] for w in common_w], rk)
                per_key[nk] = dict(ref_key=rk, windows=len(common_w), max_abs=float(diffs.max()),
                                   n_gt_1e5=int((diffs > 1e-5).sum()), n_gt_1e6=int((diffs > 1e-6).sum()),
                                   agg_new=st_new["estimate"], agg_ref=st_ref["estimate"],
                                   agg_abs_diff=abs(st_new["estimate"] - st_ref["estimate"]))
            res[model] = dict(windows_new=len(new), windows_ref=len(ref), windows_common=len(common_w),
                              max_abs=max(v["max_abs"] for v in per_key.values()),
                              max_agg_abs_diff=max(v["agg_abs_diff"] for v in per_key.values()),
                              windows_any_gt_1e5=len({w for w in common_w for nk, rk in keymap.items()
                                                      if abs(new[w]["err_mean"][nk] - ref[w]["err_mean"][rk]) > 1e-5}),
                              per_key=per_key)
        out[src] = res
    return out


# ------------------------------------------------------------------ main
ARCHIVED = dict(items=(4, 5, 6, 7), tasks=("fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"),
                expected={"llama": 2240, "qwen": 2880})


def model_block(rows, measures=MEASURES):
    """Levels, paired differences and closures of one model on one row set (all statistics of the report)."""
    clusters = sorted({r["cluster"] for r in rows}, key=C.ckey)
    tasks = sorted({C.cluster_task(c) for c in clusters})
    info = dict(windows=len(rows), clusters=len(clusters), tasks=tasks,
                clusters_per_task={t: sum(C.cluster_task(c) == t for c in clusters) for t in tasks},
                items=sorted({r["seq_index"] for r in rows}), layers=len({r["layer"] for r in rows}),
                windows_kind=sorted({r["window"] for r in rows}))
    lv = {meas: {arm: level(rows, meas, arm) for arm in ARM_LABEL} for meas in measures}
    pr = {meas: {cid: paired(rows, meas, a, b) for cid, a, b, _ in COMPARISONS} for meas in measures}
    cl = {meas: {arm: closure(rows, meas, arm) for arm in (f"gate.anchor_mass.{F128}.local8_p2", GATE,
                                                             f"gate.anchor_mass.{F128}.drop")}
          for meas in measures}
    on_min = np.array([r["scalars"]["onorm_min"] for r in rows])
    on_mean = np.array([r["scalars"]["onorm_mean"] for r in rows])
    return dict(info=info, levels=lv, paired=pr, closure=cl,
                onorm_stats=dict(window_min_q=[float(x) for x in np.quantile(on_min, [.01, .1, .5])],
                                 window_mean_q=[float(x) for x in np.quantile(on_mean, [.01, .1, .5])]))


def load_checked(sweep, model, items, tasks, expected, label):
    rows = C.load_rows(os.path.join(sweep, model, "summary.jsonl"))
    info = C.check_complete(rows, items, tasks, expected, windows=("quarter", "late"), label=label)
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--preset", choices=("archived",), help="archived test split: items 4-7 x five tasks")
    ap.add_argument("--prereg")
    ap.add_argument("--collection")
    ap.add_argument("--validate", action="store_true", help="compare with the archived rows (archived preset only)")
    args = ap.parse_args()
    C.assert_safe_out(args.out)
    models = [m for m in args.models.split(",") if m]
    if args.preset == "archived":
        spec = {m: dict(items=list(ARCHIVED["items"]), tasks=list(ARCHIVED["tasks"]), expected=ARCHIVED["expected"][m]) for m in models}
    elif args.prereg and args.collection:
        spec = C.prereg_spec(args.prereg, "norms128", args.collection, models)
    else:
        raise SystemExit("give --preset archived or --prereg/--collection: item sets are never implied")
    if args.validate and args.preset != "archived":
        raise SystemExit("--validate compares with archived rows: only with --preset archived")
    rows_by_model, complete = {}, {}
    for m in models:
        rows_by_model[m], complete[m] = load_checked(args.sweep, m, spec[m]["items"], spec[m]["tasks"], spec[m]["expected"],
                                                     f"norms128 {m}")
    agg = dict(source=os.path.relpath(os.path.realpath(args.sweep), os.path.realpath(C.S)), models={}, completeness=complete,
               comparisons=[c[:4] for c in COMPARISONS], measures=MEASURE_LABEL, arms=ARM_LABEL)
    for m, rows in rows_by_model.items():
        agg["models"][m] = model_block(rows)
    if args.validate:
        agg["validation"] = validate(rows_by_model)
        agg["paper_check"] = {f"{m}|{kind}|{key}": dict(
            paper=val, ours=(agg["models"][m]["levels"]["vmax"][key]["mean"] if kind == "level" else
                             agg["models"][m]["paired"]["vmax"][key]["diff"] if kind == "diff" else
                             agg["models"][m]["closure"]["vmax"][f"gate.anchor_mass.{F128}.local8_p2"]["value"]))
            for (m, kind, key), val in PAPER.items() if m in agg["models"]}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
    print(json.dumps({m: agg["models"][m]["info"] for m in agg["models"]}, indent=1))
    if args.validate:
        print(json.dumps({s: {m: {k: v for k, v in d.items() if k != "per_key"} for m, d in r.items()}
                          for s, r in agg["validation"].items()}, indent=1))


if __name__ == "__main__":
    main()
