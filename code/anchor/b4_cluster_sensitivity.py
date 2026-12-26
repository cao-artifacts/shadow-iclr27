"""Small-sample sensitivity of the operator-level paired comparisons (round-1 plan step S14).

New file (2026-09-25); it is not one of the verbatim copies in code/anchor/. It reads the same
per-window summary rows as b4_aggregate.py and, for every paired comparison a - b the paper makes
on the test split, reports

  * the per-cluster differences (cluster = one item, task:seq; windows, layers and heads averaged
    inside the cluster first, exactly as b4_aggregate.paired_cluster_stat does),
  * the task-equal estimate and the percentile cluster bootstrap of b4_aggregate
    (2000 resamples within each task, seed 202609102) -- reproduced bit for bit,
  * a task-stratified t interval: SE^2 = (1/T^2) sum_t s_t^2 / n_t with the within-task sample
    variance s_t^2 (ddof 1) and df = sum_t (n_t - 1) = 15 for 5 tasks x 4 items,
  * the number of items whose difference has the sign of the estimate, with an exact two-sided
    binomial sign test,
  * an exact two-sided sign-flip (randomization) p value for the task-weighted mean: all 2^n sign
    patterns of the n = 20 item differences are enumerated (meet in the middle), so the smallest
    attainable value is 2 / 2^20 = 2^-19,
  * leave-one-task-out estimates (tasks re-weighted equally over the remaining four) and their range,
  * the rule flags that the writing step (S43) applies: a comparison may be called a difference
    only if the t interval excludes zero AND the sign-flip p < .05; a comparison with fewer than
    15/20 items in the direction of the estimate is reported with its n/20.

With four items per task the within-task percentile bootstrap uses the plug-in variance, which is
(n - 1)/n = 3/4 of the unbiased one; together with t_{.975,15} = 2.131 against z = 1.960 this makes
the t interval about 1.25 times as wide as the bootstrap interval when the resampling distribution
is close to normal.

Usage (the S14 run):
  python code/anchor/b4_cluster_sensitivity.py --root results/b4_test --seqs 4,5,6,7 \
      --check-aggregate results/b4_test/aggregate.json \
      --out results/round1/S14/cluster_sensitivity.json > results/round1/S14/cluster_sensitivity.md
Other roots (S20 symmetric rows, S24 b6_center) take their own pairs with --pairs-json FILE, a JSON
list of {"id", "a", "b", "label", "source", "set"} objects (set: "paper" | "text" | "supplementary"),
and --glob 'summary_shard*.jsonl' for b0-format sweeps (cluster = task:seq is derived when absent).
Other scripts (S07 capagg) can import cluster_sensitivity() and per_cluster().
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b4_aggregate import cluster_bootstrap  # noqa: E402  (verbatim-copied module, not edited)

REPS = 2000
SEED = 202609102

# Paired comparisons on the test split. "paper": b4_aggregate T2 (pre-registered; the paper quotes
# their bootstrap intervals). "text": differences the paper states from table-1 levels without an
# interval. "supplementary": same comparison as a paper pair at the other budgets of the test rows.
DEFAULT_PAIRS = [
    dict(id="zo_vs_drop_128", set="paper", a="gate.anchor_mass.f0.007812.anchor_only", b="gate.anchor_mass.f0.007812.drop",
         label="gate 1/128: zero-order remainder vs drop", source="gated.tex fig:gating reading 1 (-.0105/-.0112)"),
    dict(id="zo_vs_drop_16", set="paper", a="gate.anchor_mass.f0.062500.anchor_only", b="gate.anchor_mass.f0.062500.drop",
         label="gate 1/16: zero-order remainder vs drop", source="gated.tex fig:gating reading 1 (-.0048/-.0038)"),
    dict(id="gate_vs_p2", set="paper", a="gate.anchor_mass.f0.007812.anchor_only", b="local.r8.p2",
         label="gate 1/128 + zero-order vs local r8 P2 (headline)", source="gated.tex tab:operator text (-.0423/-.0315)"),
    dict(id="gate_vs_ownk", set="paper", a="gate.anchor_mass.f0.007812.anchor_only", b="gate.query_own_topk.f0.007812.drop",
         label="gate 1/128 + zero-order vs per-query own top-k + drop", source="gated.tex tab:operator text (+.0033/+.0084)"),
    dict(id="restricted_vs_local", set="paper", a="local.r8.exactexp.restricted_f128", b="local.r8.exactexp",
         label="restricted basis vs full-history local basis (exact exp)", source="mechanism.tex 5.1, fig:layers(b) (+.0017/+.0021)"),
    dict(id="restricted_vs_global", set="paper", a="local.r8.exactexp.restricted_f128", b="global.r8.exactexp",
         label="restricted basis vs global basis (exact exp)", source="mechanism.tex 5.1, fig:layers(b) (-.0208/-.0198)"),
    dict(id="local_vs_global", set="paper", a="local.r8.exactexp", b="global.r8.exactexp",
         label="local vs global basis (exact exp)", source="b4_aggregate T2 (fig:layers(b) reference)"),
    dict(id="anchorset_vs_ownset_drop_128", set="text", a="gate.anchor_mass.f0.007812.drop", b="gate.query_own_topk.f0.007812.drop",
         label="1/128 + drop: anchor's set vs per-query own set", source="gated.tex 'one anchor row chooses a clearly worse set' (.0377 vs .0239)"),
    dict(id="zo_vs_exactrem_128", set="text", a="gate.anchor_mass.f0.007812.anchor_only", b="gate.anchor_mass.f0.007812.local8_exactexp",
         label="gate 1/128: zero-order vs local r8 exact-exp remainder (diagnostic)", source="gated.tex '.0100 and .0122 separate it from that reference'"),
    dict(id="p2rem_vs_zo_128", set="text", a="gate.anchor_mass.f0.007812.local8_p2", b="gate.anchor_mass.f0.007812.anchor_only",
         label="gate 1/128: P2 remainder on local r8 vs zero-order remainder", source="mechanism.tex 'a richer low-rank term also helps' (.0228 vs .0272)"),
    dict(id="p2rem_vs_p2all", set="text", a="gate.anchor_mass.f0.007812.local8_p2", b="local.r8.p2",
         label="local r8 P2 on the keys outside the 1/128 set vs on every key", source="mechanism.tex / paradox.tex (.0228 vs .0695)"),
    dict(id="p2rem_vs_exactrem_128", set="text", a="gate.anchor_mass.f0.007812.local8_p2", b="gate.anchor_mass.f0.007812.local8_exactexp",
         label="gate 1/128 remainder: local r8 P2 vs exact exp", source="paradox.tex (.0228 vs .0172)"),
    dict(id="p2all_vs_exactall", set="text", a="local.r8.p2", b="local.r8.exactexp",
         label="every key, local r8: P2 vs exact exp (diagnostic)", source="paradox.tex (.0695 vs .0205)"),
]
for _f, _n in ((1 / 64, "64"), (1 / 32, "32"), (1 / 8, "8"), (1 / 4, "4")):
    DEFAULT_PAIRS.append(dict(id=f"zo_vs_drop_{_n}", set="supplementary", a=f"gate.anchor_mass.f{_f:.6f}.anchor_only",
                              b=f"gate.anchor_mass.f{_f:.6f}.drop", label=f"gate 1/{_n}: zero-order remainder vs drop",
                              source="test rows at the budgets the paper reports only on the development split"))

# b4_aggregate T2 labels of the "paper" pairs, for the reproduction check against aggregate.json
T2_LABELS = {
    "zo_vs_drop_128": "1/128：零阶摘要 vs 丢弃", "zo_vs_drop_16": "1/16：零阶摘要 vs 丢弃",
    "gate_vs_p2": "1/128 门控+摘要 vs 主战役 local r8 P₂", "gate_vs_ownk": "1/128 门控+摘要 vs 逐query top-k 丢弃",
    "restricted_vs_local": "受限基 vs 全历史 local 基（精确指数）", "restricted_vs_global": "受限基 vs global 基（精确指数）",
    "local_vs_global": "local vs global（精确指数）",
}

T_QUANTILE_975 = {15: 2.131449545559776}  # fallback if scipy is missing


def load_sorted(root, pattern="summary.jsonl"):
    """Rows of <root>/*/<pattern>, files in sorted order, rows in file order (deterministic).

    Rows without a "cluster" field (b0_sweep format, e.g. S20's summary_shard*.jsonl) get
    cluster = "<task>:<seq_index>", the b4_confirm convention.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", pattern))):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                r.setdefault("cluster", f"{r['task']}:{r['seq_index']}")
                rows.append(r)
    return rows


def _r(x):
    """Round for the JSON file (8 significant digits) so reruns are byte-identical and readable."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.8g}")


def t_quantile(p, df):
    try:
        from scipy import stats
        return float(stats.t.ppf(p, df))
    except ImportError:  # pragma: no cover
        if p == 0.975 and df in T_QUANTILE_975:
            return T_QUANTILE_975[df]
        raise


def per_cluster(rows, key_a, key_b, field="err_mean", joint=False):
    """Per-cluster means of a, b and a - b (windows, layers, heads averaged inside the cluster).

    joint=True averages first within (cluster, model) and then over models, as b4_aggregate T2 'joint'.
    Returns {cluster: (mean_a, mean_b, mean_diff)}.
    """
    if joint:
        per = defaultdict(lambda: defaultdict(list))
        for r in rows:
            per[r["cluster"]][r["model"]].append((r[field][key_a], r[field][key_b], r[field][key_a] - r[field][key_b]))
        out = {}
        for c, d in per.items():
            mm = [np.mean(np.asarray(v), axis=0) for _, v in sorted(d.items())]
            out[c] = tuple(float(x) for x in np.mean(mm, axis=0))
        return out
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append((r[field][key_a], r[field][key_b], r[field][key_a] - r[field][key_b]))
    return {c: tuple(float(x) for x in np.mean(np.asarray(v), axis=0)) for c, v in per.items()}


def _by_task(values_by_cluster):
    tasks = defaultdict(list)
    for c, v in sorted(values_by_cluster.items()):
        tasks[c.split(":")[0]].append(float(v))
    return {t: np.asarray(v) for t, v in sorted(tasks.items())}


def bootstrap_samples(values_by_cluster, reps=REPS, seed=SEED):
    """The resampling distribution of b4_aggregate.cluster_bootstrap (same RNG stream, same order)."""
    tasks = _by_task(values_by_cluster)
    rng = np.random.default_rng(seed)
    samples = []
    for _, data in tasks.items():
        idx = rng.integers(0, len(data), size=(reps, len(data)))
        samples.append(data[idx].mean(axis=1))
    return np.mean(samples, axis=0)


def stratified_t(values_by_cluster, level=0.95):
    tasks = _by_task(values_by_cluster)
    T = len(tasks)
    est = float(np.mean([d.mean() for d in tasks.values()]))
    if any(len(d) < 2 for d in tasks.values()):
        return dict(estimate=est, se=None, df=None, ci95=None)
    se = math.sqrt(sum(d.var(ddof=1) / len(d) for d in tasks.values())) / T
    df = int(sum(len(d) - 1 for d in tasks.values()))
    q = t_quantile(0.5 + level / 2, df)
    return dict(estimate=est, se=se, df=df, tq=q, ci95=[est - q * se, est + q * se])


def signflip_p(values_by_cluster):
    """Exact two-sided sign-flip p value of the task-weighted mean (all 2^n sign patterns)."""
    tasks = _by_task(values_by_cluster)
    T = len(tasks)
    x = np.concatenate([d / (T * len(d)) for d in tasks.values()])
    n = len(x)
    obs = abs(float(x.sum()))
    if obs == 0.0:
        return 1.0, n
    h = n // 2

    def all_sums(v):
        k = len(v)
        signs = 1.0 - 2.0 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)
        return signs @ v

    a = all_sums(x[:h])
    b = np.sort(all_sums(x[h:]))
    thr = obs * (1 - 1e-9)  # ties within floating-point noise count as extreme
    upper = (len(b) - np.searchsorted(b, thr - a, side="left")).sum()
    lower = np.searchsorted(b, -thr - a, side="right").sum()
    return float((upper + lower) / 2 ** n), n


def sign_test_p(k_pos, k_neg):
    """Exact two-sided binomial sign test on the non-zero differences."""
    n = k_pos + k_neg
    if n == 0:
        return 1.0
    k = max(k_pos, k_neg)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def leave_one_task_out(values_by_cluster):
    tasks = _by_task(values_by_cluster)
    return {t: float(np.mean([d.mean() for u, d in tasks.items() if u != t])) for t in tasks}


def cluster_sensitivity(values_by_cluster, reps=REPS, seed=SEED):
    """All sensitivity statistics for one set of per-cluster values (e.g. paired differences)."""
    boot = cluster_bootstrap(values_by_cluster, reps=reps, seed=seed)  # the paper's interval
    s = bootstrap_samples(values_by_cluster, reps=reps, seed=seed)
    ci_b = boot["ci95"]
    if ci_b is not None:
        assert np.allclose(np.quantile(s, [.025, .975]), ci_b, rtol=0, atol=0), "bootstrap replication mismatch"
    tt = stratified_t(values_by_cluster)
    est = boot["estimate"]
    vals = np.asarray([v for _, v in sorted(values_by_cluster.items())])
    k_pos, k_neg = int((vals > 0).sum()), int((vals < 0).sum())
    k_zero = len(vals) - k_pos - k_neg
    consistent = k_pos if est > 0 else k_neg if est < 0 else 0
    p_flip, n = signflip_p(values_by_cluster)
    loto = leave_one_task_out(values_by_cluster)
    w_b = None if ci_b is None else ci_b[1] - ci_b[0]
    w_t = None if tt["ci95"] is None else tt["ci95"][1] - tt["ci95"][0]
    t_excl = tt["ci95"] is not None and (tt["ci95"][0] > 0 or tt["ci95"][1] < 0)
    b_excl = ci_b is not None and (ci_b[0] > 0 or ci_b[1] < 0)
    loto_vals = list(loto.values())
    return dict(
        estimate=est, n_clusters=n,
        boot_ci95=ci_b, boot_sd=float(s.std(ddof=0)),
        t_ci95=tt["ci95"], t_se=tt["se"], t_df=tt["df"], t_quantile=tt.get("tq"),
        width_ratio_t_over_boot=(w_t / w_b) if (w_b and w_t) else None,
        sd_ratio_boot_over_tse=(float(s.std(ddof=0)) / tt["se"]) if tt["se"] else None,
        n_pos=k_pos, n_neg=k_neg, n_zero=k_zero, n_consistent=consistent,
        sign_test_p=sign_test_p(k_pos, k_neg), signflip_p=p_flip,
        loto=loto, loto_min=min(loto_vals), loto_max=max(loto_vals),
        loto_same_sign=all(np.sign(v) == np.sign(est) for v in loto_vals),
        boot_excludes_zero=b_excl, t_excludes_zero=t_excl,
        may_call_difference=bool(t_excl and p_flip < 0.05),
        report_n_of_20=bool(consistent < 15),
        boot_t_agree=bool(b_excl == t_excl),
    )


def _fmt(x, nd=4, sign=True):
    if x is None:
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _fmt_ci(ci, nd=4):
    return "-" if ci is None else f"[{ci[0]:+.{nd}f},{ci[1]:+.{nd}f}]"


def _fmt_p(p):
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="directory with <model>/summary.jsonl (b4_confirm format)")
    ap.add_argument("--seqs", default="4,5,6,7", help="sequence indices to use (test split: 4,5,6,7)")
    ap.add_argument("--glob", default="summary.jsonl", help="per-model file pattern (b0 format: summary_shard*.jsonl)")
    ap.add_argument("--field", default="err_mean")
    ap.add_argument("--pairs-json", help="JSON list of pair objects; default: the S14 set in this file")
    ap.add_argument("--check-aggregate", help="aggregate.json of b4_aggregate whose 'paired' rows must be reproduced")
    ap.add_argument("--out", required=True, help="output JSON; the Markdown report goes to stdout")
    args = ap.parse_args()

    seqs = {int(s) for s in args.seqs.split(",")}
    rows = [r for r in load_sorted(args.root, args.glob) if r["seq_index"] in seqs]
    pairs = DEFAULT_PAIRS
    if args.pairs_json:
        with open(args.pairs_json) as f:
            pairs = json.load(f)
    models = sorted({r["model"] for r in rows})
    groups = [(m, [r for r in rows if r["model"] == m], False) for m in models]
    if len(models) > 1:
        groups.append(("joint", rows, True))

    report = dict(
        step="S14", script="code/anchor/b4_cluster_sensitivity.py", root=os.path.relpath(os.path.abspath(args.root)),
        glob=args.glob, seqs=sorted(seqs), field=args.field, windows=len(rows), reps=REPS, seed=SEED,
        definitions=dict(
            cluster="item = task:seq; windows, layers and heads averaged within the cluster (joint: within model, then over models)",
            estimate="equal-weight mean over tasks of the within-task mean over clusters",
            boot_ci95="b4_aggregate.cluster_bootstrap: percentile interval, 2000 resamples of clusters within each task, seed 202609102",
            t_ci95="task-stratified t interval: SE^2 = (1/T^2) sum_t s_t^2/n_t (ddof 1), df = sum_t (n_t - 1)",
            n_consistent="clusters whose difference has the sign of the estimate",
            sign_test_p="exact two-sided binomial sign test on non-zero cluster differences",
            signflip_p="exact two-sided sign-flip p of the task-weighted mean over all 2^n sign patterns (min 2^-19 for n=20)",
            loto="estimate with one task left out (remaining tasks weighted equally)",
            may_call_difference="t interval excludes 0 and signflip_p < .05 (S43 rule)",
            report_n_of_20="n_consistent < 15: quote n/20 in the text (S43 rule)",
        ),
        pairs=[{k: p[k] for k in ("id", "set", "a", "b", "label", "source")} for p in pairs],
        results=[], checks={},
    )

    for m, rs, joint in groups:
        for p in pairs:
            pc = per_cluster(rs, p["a"], p["b"], args.field, joint=joint)
            diffs = {c: v[2] for c, v in pc.items()}
            st = cluster_sensitivity(diffs)
            level_a = cluster_bootstrap({c: v[0] for c, v in pc.items()})["estimate"]
            level_b = cluster_bootstrap({c: v[1] for c, v in pc.items()})["estimate"]
            report["results"].append(dict(
                model=m, id=p["id"], set=p["set"], level_a=level_a, level_b=level_b, **st,
                clusters=[dict(cluster=c, a=pc[c][0], b=pc[c][1], diff=pc[c][2]) for c in sorted(pc)],
            ))

    # ---------------------------------------------------------------- checks
    checks = report["checks"]
    by = {(r["model"], r["id"]): r for r in report["results"]}
    if args.check_aggregate:
        with open(args.check_aggregate) as f:
            agg = json.load(f)
        ref = {(row[0], row[1]): row for row in agg["paired"]}
        n_ok, bad = 0, []
        for (m, pid), r in by.items():
            if pid not in T2_LABELS:
                continue
            row = ref.get((m, T2_LABELS[pid]))
            mine = [f"{r['estimate']:.4f}", f"[{r['boot_ci95'][0]:.4f},{r['boot_ci95'][1]:.4f}]"]
            if row is not None and row[2:] == mine:
                n_ok += 1
            else:
                bad.append([m, pid, mine, None if row is None else row[2:]])
        checks["aggregate_T2_reproduced"] = dict(n_matched=n_ok, n_expected=len(T2_LABELS) * len(groups), mismatches=bad,
                                                 passed=(not bad and n_ok == len(T2_LABELS) * len(groups)))
        lev = {(row[0], row[1]): row[2] for row in agg["levels"]}
        n_ok, bad = 0, []
        for (m, pid), r in by.items():
            if m == "joint":
                continue
            p = next(q for q in pairs if q["id"] == pid)
            for key, val in ((p["a"], r["level_a"]), (p["b"], r["level_b"])):
                if (m, key) in lev:
                    if lev[(m, key)] == f"{val:.4f}":
                        n_ok += 1
                    else:
                        bad.append([m, key, f"{val:.4f}", lev[(m, key)]])
        checks["aggregate_T1_levels_reproduced"] = dict(n_matched=n_ok, mismatches=bad, passed=not bad)
    ncl = sorted({r["n_clusters"] for r in report["results"]})
    checks["clusters_per_comparison"] = ncl
    checks["t_df"] = sorted({r["t_df"] for r in report["results"] if r["t_df"] is not None})
    checks["bootstrap_replicated_in_process"] = True  # asserted inside cluster_sensitivity()

    # ---------------------------------------------------------------- JSON (rounded, stable)
    def rnd(o):
        if isinstance(o, float):
            return _r(o)
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        if isinstance(o, (np.floating,)):
            return _r(float(o))
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rnd(report), f, ensure_ascii=False, indent=1)
        f.write("\n")

    # ---------------------------------------------------------------- Markdown
    md = [f"# Cluster sensitivity of the operator-level paired comparisons ({report['root']}, seqs {sorted(seqs)})", "",
          f"Windows {len(rows)}; clusters per comparison {ncl}; bootstrap {REPS} resamples within task, seed {SEED}; "
          f"t interval task-stratified, df {checks['t_df']}. Differences are a - b (negative favors a). "
          "`cons` = items with the sign of the estimate; `sign p` = binomial sign test; `flip p` = exact sign-flip "
          f"test of the task-weighted mean (2^{max(ncl)} patterns); `t/boot` = width ratio of the two 95% intervals; "
          "`LOTO` = range of the estimate with one task left out; `claim` = t interval excludes 0 and flip p < .05 (S43 rule); "
          "`n/20` = fewer than 15/20 consistent items (quote n/20).", ""]
    for cmp_set, title in (("paper", "Comparisons quoted with an interval in the paper (b4_aggregate T2)"),
                           ("text", "Differences the paper states from table-1 levels without an interval"),
                           ("supplementary", "Supplementary: zero-order vs drop at the other test-row budgets")):
        ids = [p["id"] for p in pairs if p["set"] == cmp_set]
        if not ids:
            continue
        md += [f"## {title}", "",
               f"| model | comparison | a | b | estimate | boot 95% | t({','.join(map(str, checks['t_df']))}) 95% | t/boot | cons | sign p | flip p | LOTO | claim | n/20 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, _, _ in groups:
            for pid in ids:
                r = by[(m, pid)]
                lab = next(q["label"] for q in pairs if q["id"] == pid)
                md.append("| " + " | ".join([
                    m, lab, _fmt(r["level_a"], sign=False), _fmt(r["level_b"], sign=False), _fmt(r["estimate"]),
                    _fmt_ci(r["boot_ci95"]), _fmt_ci(r["t_ci95"]),
                    "-" if r["width_ratio_t_over_boot"] is None else f"{r['width_ratio_t_over_boot']:.2f}",
                    f"{r['n_consistent']}/{r['n_clusters']}", _fmt_p(r["sign_test_p"]), _fmt_p(r["signflip_p"]),
                    f"[{r['loto_min']:+.4f},{r['loto_max']:+.4f}]", "yes" if r["may_call_difference"] else "NO",
                    "quote" if r["report_n_of_20"] else "-"]) + " |")
        md.append("")
    wr = [r["width_ratio_t_over_boot"] for r in report["results"] if r["width_ratio_t_over_boot"] is not None and r["model"] != "joint"]
    sr = [r["sd_ratio_boot_over_tse"] for r in report["results"] if r["sd_ratio_boot_over_tse"] is not None and r["model"] != "joint"]
    if wr and sr:
        md += ["## Interval widths", "",
               f"Per model (joint excluded), over all {len(wr)} comparison x model cells: t/boot width ratio "
               f"median {np.median(wr):.3f}, range [{min(wr):.3f}, {max(wr):.3f}]; bootstrap SD / t standard error "
               f"median {np.median(sr):.3f} (sqrt(3/4) = {math.sqrt(0.75):.3f} expected from the plug-in variance).", ""]
    md += ["## Per-item differences (dot-plot data), paper comparisons", ""]
    ids = [p["id"] for p in pairs if p["set"] == "paper"]
    for m, _, _ in groups:
        md += [f"### {m}", "", "| item | " + " | ".join(ids) + " |", "|---|" + "---|" * len(ids)]
        clusters = [c["cluster"] for c in by[(m, ids[0])]["clusters"]]
        for i, c in enumerate(clusters):
            md.append(f"| {c} | " + " | ".join(f"{by[(m, pid)]['clusters'][i]['diff']:+.4f}" for pid in ids) + " |")
        md.append("")
    md += ["## Checks", ""]
    for k, v in checks.items():
        md.append(f"- {k}: {json.dumps(rnd(v), ensure_ascii=False)}")
    print("\n".join(md))
    ok = all(v.get("passed", True) for v in checks.values() if isinstance(v, dict))
    if not ok:
        print("CHECK FAILED", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
