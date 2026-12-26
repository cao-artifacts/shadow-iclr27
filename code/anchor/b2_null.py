"""S11 (round-1 plan): energy share vs anchor-mass share of the top-m keys (read-only).

Reads only results/b2/{llama,qwen}/summary.jsonl (dev split, 5120 windows) and writes
null_energy_mass.{json,md} to --out-dir (default results/round1/S11). Nothing else is touched.

Per window and budget m in {1/128, 1/64, 1/16} of the history:
  E_m = tr(B8' J_top B8) / tr(B8' J B8)   (scalars "<tag>.top8_energy_from_topm", b2_mechanism.py)
        J = beta^2 R C R, C = p_a-weighted covariance of the history keys centred at the
        full-history tilted mean k-bar; J_top keeps only the p_a weights of the top-m keys and
        is NOT renormalised; B8 = top-8 eigenvectors of J.
  M_m = sum_{j in H} p_a(j) = 1 - T                (T = scalars "<tag>.anchor_tail_mass")

Statistics (all deterministic; bootstrap: cluster = task:seq_index, clusters resampled within
task, 2000 replicates, seed 202609102, a fresh generator per statistic as in b4_aggregate.py):
  summary    per model x m: medians of E, M, E-M, E/M; share of windows with E > M;
             mean(E-M) as cluster mean -> task-equal mean with its bootstrap 95% CI;
             Spearman rho(E/M, log ESS) over windows.
  groups     per model x m x window x head x ESS tertile of the head-layer pair
             (tertiles of the per-pair median ESS, within model x head).
  pairs      the 128 captured head-layer pairs: per-pair distribution of E/M and E, M.
  per_window (review-2 addendum) Spearman(E, M) (scipy, average ranks) and a decile table on M
             (edges np.quantile of pooled M): n, mean E, mean M, bootstrap 95% CI of the bin's
             pooled mean E, and the number of bins with mean E > mean M.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

FRACS = (1 / 128, 1 / 64, 1 / 16)
MODELS = ("llama", "qwen")
REPS, SEED = 2000, 202609102
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def tag_of(frac):
    return f"f{frac:.6f}"


def label_of(frac):
    return f"1/{int(round(1 / frac))}"


def rnd(x, nd=6):
    """Round floats recursively so the JSON is stable across platforms."""
    if isinstance(x, dict):
        return {k: rnd(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, nd) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if not np.isfinite(x) else round(x, nd)
    if isinstance(x, np.integer):
        return int(x)
    return x


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(model):
    rel = f"results/b2/{model}/summary.jsonl"
    path = os.path.join(REPO, rel)
    with open(path) as f:
        rows = [json.loads(line) for line in f]
    d = dict(
        cluster=np.array([f"{r['task']}:{r['seq_index']}" for r in rows]),
        task=np.array([r["task"] for r in rows]),
        layer=np.array([r["layer"] for r in rows]),
        head=np.array([r["head"] for r in rows]),
        window=np.array([r["window"] for r in rows]),
        ess=np.array([r["scalars"]["ess"] for r in rows], float),
    )
    for frac in FRACS:
        t = tag_of(frac)
        d[f"E{t}"] = np.array([r["scalars"][f"{t}.top8_energy_from_topm"] for r in rows], float)
        d[f"M{t}"] = 1 - np.array([r["scalars"][f"{t}.anchor_tail_mass"] for r in rows], float)
        d[f"m{t}"] = np.array([r["scalars"][f"{t}.m"] for r in rows], int)
    return d, dict(path=rel, sha256=sha256(path), windows=len(rows))


def rho(x, y):
    return float(spearmanr(x, y).statistic) if len(x) > 2 else float("nan")


def cluster_bootstrap(values_by_cluster):
    """Cluster mean -> clusters equal within task -> tasks equal; CI by resampling clusters
    within task (identical to b4_aggregate.cluster_bootstrap)."""
    tasks = defaultdict(list)
    for c, v in sorted(values_by_cluster.items()):
        tasks[c.split(":")[0]].append(float(v))
    rng = np.random.default_rng(SEED)
    samples = []
    for _, data in sorted(tasks.items()):
        data = np.asarray(data)
        idx = rng.integers(0, len(data), size=(REPS, len(data)))
        samples.append(data[idx].mean(axis=1))
    s = np.mean(samples, axis=0)
    est = float(np.mean([np.mean(v) for v in tasks.values()]))
    return dict(estimate=est, ci95=np.quantile(s, [.025, .975]).tolist(), clusters=len(values_by_cluster))


def pooled_bootstrap(values, clusters, member):
    """Pooled mean of `values` over the windows with member=True; CI by resampling all clusters
    of the model within task (clusters with no member window contribute zero windows)."""
    all_clusters = sorted(set(clusters.tolist()))
    tasks = defaultdict(list)
    for c in all_clusters:
        tasks[c.split(":")[0]].append(c)
    rng = np.random.default_rng(SEED)
    acc_s, acc_n = np.zeros(REPS), np.zeros(REPS)
    for _, cs in sorted(tasks.items()):
        s = np.array([values[member & (clusters == c)].sum() for c in cs])
        n = np.array([(member & (clusters == c)).sum() for c in cs], float)
        idx = rng.integers(0, len(cs), size=(REPS, len(cs)))
        acc_s += s[idx].sum(axis=1)
        acc_n += n[idx].sum(axis=1)
    ok = acc_n > 0
    stat = acc_s[ok] / acc_n[ok]
    return dict(estimate=float(values[member].mean()), ci95=np.quantile(stat, [.025, .975]).tolist(),
                empty_replicates=int((~ok).sum()))


def describe(e, m):
    r = e / m
    return dict(n=int(len(e)), median_E=np.median(e), median_M=np.median(m), median_E_minus_M=np.median(e - m),
                frac_E_gt_M=np.mean(e > m), median_E_over_M=np.median(r), mean_E=np.mean(e), mean_M=np.mean(m),
                window_mean_E_minus_M=np.mean(e - m))


def tertiles(d):
    """Tertile (0 low, 1 mid, 2 high) of each window's head-layer pair by the pair's median ESS,
    computed within model x head; also returns the per-pair medians and the boundaries."""
    out = np.zeros(len(d["ess"]), int)
    info = {}
    for h in sorted(set(d["head"].tolist())):
        layers = sorted(set(d["layer"][d["head"] == h].tolist()))
        med = {l: float(np.median(d["ess"][(d["head"] == h) & (d["layer"] == l)])) for l in layers}
        q1, q2 = np.quantile(list(med.values()), [1 / 3, 2 / 3])
        ter = {l: (0 if v <= q1 else 1 if v <= q2 else 2) for l, v in med.items()}
        for l in layers:
            out[(d["head"] == h) & (d["layer"] == l)] = ter[l]
        info[str(h)] = dict(boundaries_median_ess=[float(q1), float(q2)],
                            layers_by_tertile={k: [l for l in layers if ter[l] == i] for i, k in enumerate(("low", "mid", "high"))})
    return out, info


def analyse(model, d):
    res = dict(summary={}, groups=[], pairs=[], pair_summary={}, per_window={})
    ter, ter_info = tertiles(d)
    res["ess_tertiles"] = ter_info
    loge = np.log(d["ess"])
    for frac in FRACS:
        t, lab = tag_of(frac), label_of(frac)
        e, m = d[f"E{t}"], d[f"M{t}"]
        s = describe(e, m)
        per = defaultdict(list)
        for c, v in zip(d["cluster"], e - m):
            per[c].append(v)
        s["mean_E_minus_M_cluster"] = cluster_bootstrap({c: np.mean(v) for c, v in per.items()})
        s["rho_E_over_M_log_ess"] = rho(e / m, loge)
        s["m_keys_range"] = [int(d[f"m{t}"].min()), int(d[f"m{t}"].max())]
        res["summary"][lab] = s

        # groups: window x head x ESS tertile
        for w in sorted(set(d["window"].tolist())):
            for h in sorted(set(d["head"].tolist())):
                for k, kn in enumerate(("low", "mid", "high")):
                    sel = (d["window"] == w) & (d["head"] == h) & (ter == k)
                    g = describe(e[sel], m[sel])
                    g.update(m=lab, window=w, head=int(h), ess_tertile=kn,
                             pairs=int(len(set(d["layer"][sel].tolist()))), median_ess=np.median(d["ess"][sel]),
                             rho_E_over_M_log_ess=rho(e[sel] / m[sel], loge[sel]))
                    res["groups"].append(g)

        # the head-layer pairs
        med_ratio = []
        for l in sorted(set(d["layer"].tolist())):
            for h in sorted(set(d["head"].tolist())):
                sel = (d["layer"] == l) & (d["head"] == h)
                if not sel.any():
                    continue
                r = e[sel] / m[sel]
                q = np.quantile(r, [0, .1, .25, .5, .75, .9, 1])
                res["pairs"].append(dict(m=lab, layer=int(l), head=int(h), n=int(sel.sum()), median_ess=np.median(d["ess"][sel]),
                                         mean_E=np.mean(e[sel]), median_E=np.median(e[sel]), mean_M=np.mean(m[sel]),
                                         median_M=np.median(m[sel]), mean_E_over_M=np.mean(r),
                                         E_over_M_quantiles=dict(zip(("min", "p10", "p25", "p50", "p75", "p90", "max"), q)),
                                         frac_E_gt_M=np.mean(e[sel] > m[sel]), mean_E_minus_M=np.mean(e[sel] - m[sel])))
                med_ratio.append((float(q[3]), float(np.mean(e[sel] > m[sel])), int(l), int(h)))
        mr = np.array([x[0] for x in med_ratio])
        fg = np.array([x[1] for x in med_ratio])
        worst = sorted(med_ratio, key=lambda x: (-x[0], x[2], x[3]))[:5]
        res["pair_summary"][lab] = dict(
            pairs=len(med_ratio),
            median_E_over_M_across_pairs=dict(zip(("min", "p10", "p50", "p90", "max"), np.quantile(mr, [0, .1, .5, .9, 1]))),
            pairs_median_E_over_M_gt_1=int((mr > 1).sum()),
            pairs_frac_E_gt_M_ge_half=int((fg >= .5).sum()),
            highest_median_E_over_M=[dict(layer=x[2], head=x[3], median_E_over_M=x[0], frac_E_gt_M=x[1]) for x in worst],
            rho_pair_median_E_over_M_log_median_ess=rho(mr, np.log([p["median_ess"] for p in res["pairs"] if p["m"] == lab])))

        # review-2 addendum: Spearman(E, M) and deciles of M
        edges = np.quantile(m, np.linspace(0, 1, 11))
        b = np.searchsorted(edges[1:-1], m, side="left")  # bin k: edges[k] < M <= edges[k+1] (bin 0 includes the minimum)
        bins = []
        for k in range(10):
            sel = b == k
            ci = pooled_bootstrap(e, d["cluster"], sel)
            bins.append(dict(decile=k + 1, M_range=[edges[k], edges[k + 1]], n=int(sel.sum()),
                             clusters=int(len(set(d["cluster"][sel].tolist()))), mean_E=ci["estimate"],
                             mean_E_ci95=ci["ci95"], mean_M=float(m[sel].mean()), E_gt_M=bool(e[sel].mean() > m[sel].mean()),
                             empty_replicates=ci["empty_replicates"]))
        res["per_window"][lab] = dict(spearman_E_M=rho(e, m), n=int(len(e)), decile_edges=edges.tolist(), deciles=bins,
                                      bins_E_gt_M=int(sum(x["E_gt_M"] for x in bins)),
                                      bins_E_gt_M_list=[x["decile"] for x in bins if x["E_gt_M"]])
    return res


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def nolead(x, nd=2):
    """.89 style (leading zero dropped) for numbers in [0, 1)."""
    s = fmt(x, nd)
    return s[1:] if s.startswith("0.") else s


def interpretation(report):
    pw = {mdl: report["models"][mdl]["per_window"] for mdl in MODELS}
    counts = {mdl: {lab: pw[mdl][lab]["bins_E_gt_M"] for lab in pw[mdl]} for mdl in MODELS}
    all_le2 = all(c <= 2 for mdl in MODELS for c in counts[mdl].values())
    any_ge3 = {mdl: [lab for lab, c in counts[mdl].items() if c >= 3] for mdl in MODELS}
    only_lowest = all(set(pw[mdl][lab]["bins_E_gt_M_list"]) <= {1} for mdl in MODELS for lab in pw[mdl])
    out = dict(bins_E_gt_M=counts, rule_below_in_at_least_8_of_10=all_le2, models_with_3plus_bins=any_ge3,
               E_gt_M_only_in_lowest_mass_decile=only_lowest)
    s = {mdl: report["models"][mdl]["summary"]["1/128"] for mdl in MODELS}
    out["s38_sentence_section_5_1"] = (
        "Measured against the anchor mass they carry, the top keys hold slightly less of this energy than of the mass "
        f"(median ratio {nolead(s['llama']['median_E_over_M'])} on Llama and {nolead(s['qwen']['median_E_over_M'])} on Qwen; "
        f"the energy share exceeds the mass share in {100 * s['llama']['frac_E_gt_M']:.0f}\\% and {100 * s['qwen']['frac_E_gt_M']:.0f}\\% of windows), "
        "so the directions are as concentrated as the anchor mass predicts and not more.")
    if all_le2:
        out["s38_sentence_app_c"] = (
            "Across windows the energy share rises with the mass share (Spearman $\\rho$ of "
            f"{nolead(pw['llama']['1/128']['spearman_E_M'])} and {nolead(pw['qwen']['1/128']['spearman_E_M'])} at $m=N/128$) "
            "but stays below it in all but the lowest-mass decile, so the top keys carry no more of the directional energy "
            "than their mass implies.")
    return out


def write_md(report, path):
    L = ["# S11 energy share vs anchor-mass share of the top-m keys (dev, b2)", "",
         "Generated by `code/anchor/b2_null.py` (read-only) from `results/b2/{llama,qwen}/summary.jsonl`; "
         f"{sum(v['windows'] for v in report['inputs'].values())} windows. Numbers rounded for display; full values in `null_energy_mass.json`.", "",
         "## Definitions", "",
         "- $E_m=\\mathrm{tr}(B_8^\\top J_{\\text{top}}B_8)/\\mathrm{tr}(B_8^\\top JB_8)$ with $J=\\beta^2RCR$; $C$ is the $p_a$-weighted "
         "key covariance centred at the full-history tilted mean $\\bar k$; $J_{\\text{top}}$ keeps only the weights of the top-$m$ keys "
         "(by $p_a$) and is **not** renormalised; $B_8$ = top-8 eigenvectors of $J$ (`top8_energy_from_topm`, `b2_mechanism.py`).",
         "- $M_m=\\sum_{j\\in H}p_a(j)=1-T$, the anchor mass of the same top-$m$ set (`anchor_tail_mass` = $T$).",
         "- m = 1/128, 1/64, 1/16 of the history (32/64/256 keys at 4096; the quarter and late windows have different history lengths).",
         "- Bootstrap: cluster = task:seq_index, clusters resampled within task, 2000 replicates, seed 202609102. "
         "`mean(E-M) [cluster]` = cluster mean, clusters equal within task, tasks equal (as `b4_aggregate.py`). "
         "Decile CIs are for the pooled window mean of E in the bin, all 20 clusters resampled within task. "
         "The dev split has 4 clusters per task, so within-task resampling understates the variance by about (n-1)/n = 3/4; "
         "read the intervals as descriptive.",
         "- ESS tertile: tertile of the head-layer pair's median ESS (over its 40 windows), within model x head.",
         "- **E and M are computed from the same top-m set, so a positive correlation between them is expected.** "
         "What is informative is whether E exceeds M, overall and within mass deciles.",
         "- Q9 (how much of the restricted-basis *error* result goes beyond mass concentration) is not settled here: "
         "see S22's equal-mass / equal-m controls.", ""]
    L += ["## 1. Summary (per window)", "",
          "| model | m | n | median E | median M | median E−M | E>M | median E/M | mean(E−M) [cluster] | 95% CI | ρ(E/M, log ESS) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mdl in MODELS:
        for lab, s in report["models"][mdl]["summary"].items():
            c = s["mean_E_minus_M_cluster"]
            L.append(f"| {mdl} | {lab} | {s['n']} | {fmt(s['median_E'])} | {fmt(s['median_M'])} | {fmt(s['median_E_minus_M'], 4)} | "
                     f"{100 * s['frac_E_gt_M']:.1f}% | {fmt(s['median_E_over_M'])} | {fmt(c['estimate'], 4)} | "
                     f"[{fmt(c['ci95'][0], 4)}, {fmt(c['ci95'][1], 4)}] | {fmt(s['rho_E_over_M_log_ess'])} |")
    L += ["", "## 2. Per-window relation (review-2 addendum)", "",
          "Spearman(E, M) over windows (scipy, average ranks) and deciles of M (edges = `np.quantile` of pooled M; "
          "bin k holds edges[k] < M ≤ edges[k+1]).", "",
          "| model | m | Spearman(E,M) | bins with mean E > mean M | which deciles |", "|---|---|---|---|---|"]
    for mdl in MODELS:
        for lab, p in report["models"][mdl]["per_window"].items():
            L.append(f"| {mdl} | {lab} | {fmt(p['spearman_E_M'])} | {p['bins_E_gt_M']}/10 | {p['bins_E_gt_M_list'] or '—'} |")
    for mdl in MODELS:
        for lab, p in report["models"][mdl]["per_window"].items():
            L += ["", f"### {mdl}, m = {lab}", "", "| decile | M range | n | clusters | mean E | 95% CI (E) | mean M | E>M |", "|---|---|---|---|---|---|---|---|"]
            for x in p["deciles"]:
                L.append(f"| {x['decile']} | {fmt(x['M_range'][0])}–{fmt(x['M_range'][1])} | {x['n']} | {x['clusters']} | {fmt(x['mean_E'])} | "
                         f"[{fmt(x['mean_E_ci95'][0])}, {fmt(x['mean_E_ci95'][1])}] | {fmt(x['mean_M'])} | {'yes' if x['E_gt_M'] else 'no'} |")
    L += ["", "## 3. Groups: model × window × head × ESS tertile of the pair", "",
          "| model | m | window | head | ESS tertile | pairs | n | median ESS | median E | median M | median E/M | E>M | ρ(E/M, log ESS) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mdl in MODELS:
        for g in report["models"][mdl]["groups"]:
            L.append(f"| {mdl} | {g['m']} | {g['window']} | {g['head']} | {g['ess_tertile']} | {g['pairs']} | {g['n']} | {fmt(g['median_ess'], 1)} | "
                     f"{fmt(g['median_E'])} | {fmt(g['median_M'])} | {fmt(g['median_E_over_M'])} | {100 * g['frac_E_gt_M']:.1f}% | {fmt(g['rho_E_over_M_log_ess'])} |")
    L += ["", "ESS tertile boundaries (median ESS of the pair) and layers:", ""]
    for mdl in MODELS:
        for h, info in report["models"][mdl]["ess_tertiles"].items():
            b = info["boundaries_median_ess"]
            lt = info["layers_by_tertile"]
            L.append(f"- {mdl} head {h}: boundaries {fmt(b[0], 1)}, {fmt(b[1], 1)}; low {lt['low']}; mid {lt['mid']}; high {lt['high']}")
    L += ["", "## 4. The 128 head-layer pairs", "",
          "Distribution over pairs of the per-pair median E/M (each pair has 40 windows: 20 items x 2 windows).", "",
          "| model | m | pairs | min | p10 | p50 | p90 | max | pairs with median E/M > 1 | pairs with E>M in ≥ half of windows | ρ(pair median E/M, log median ESS) | highest median E/M (layer, head: value) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mdl in MODELS:
        for lab, s in report["models"][mdl]["pair_summary"].items():
            q = s["median_E_over_M_across_pairs"]
            w = "; ".join(f"L{x['layer']} h{x['head']}: {fmt(x['median_E_over_M'])}" for x in s["highest_median_E_over_M"])
            L.append(f"| {mdl} | {lab} | {s['pairs']} | {fmt(q['min'])} | {fmt(q['p10'])} | {fmt(q['p50'])} | {fmt(q['p90'])} | {fmt(q['max'])} | "
                     f"{s['pairs_median_E_over_M_gt_1']} | {s['pairs_frac_E_gt_M_ge_half']} | {fmt(s['rho_pair_median_E_over_M_log_median_ess'])} | {w} |")
    L += ["", "Per-pair rows (m = 1/128; all three budgets in the JSON `pairs`):", "",
          "| model | layer | head | median ESS | mean E | mean M | median E/M | p10 E/M | p90 E/M | E>M |", "|---|---|---|---|---|---|---|---|---|---|"]
    for mdl in MODELS:
        for p in report["models"][mdl]["pairs"]:
            if p["m"] != "1/128":
                continue
            q = p["E_over_M_quantiles"]
            L.append(f"| {mdl} | {p['layer']} | {p['head']} | {fmt(p['median_ess'], 1)} | {fmt(p['mean_E'])} | {fmt(p['mean_M'])} | "
                     f"{fmt(q['p50'])} | {fmt(q['p10'])} | {fmt(q['p90'])} | {100 * p['frac_E_gt_M']:.0f}% |")
    it = report["interpretation"]
    L += ["", "## 5. Reading rules (fixed in the plan before this run)", "",
          f"- Bins with mean E > mean M: {json.dumps(it['bins_E_gt_M'])}.",
          f"- E < M in at least 8 of 10 deciles for both models at all three m: **{it['rule_below_in_at_least_8_of_10']}**; "
          f"models with ≥3 bins E > M: {json.dumps(it['models_with_3plus_bins'])}; "
          f"E > M only in the lowest-mass decile: **{it['E_gt_M_only_in_lowest_mass_decile']}**.",
          "- Sentence for §5.1 (S38): " + it["s38_sentence_section_5_1"]]
    if "s38_sentence_app_c" in it:
        L.append("- Sentence for App C (S38): " + it["s38_sentence_app_c"])
    L.append("- The paper must not present the energy share as evidence of concentration beyond the anchor mass.")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "round1", "S11"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    report = dict(step="S11", script="code/anchor/b2_null.py",
                  bootstrap=dict(cluster="task:seq_index", resample="clusters within task", reps=REPS, seed=SEED),
                  fracs=[label_of(f) for f in FRACS], inputs={}, models={})
    for mdl in MODELS:
        d, meta = load(mdl)
        report["inputs"][mdl] = meta
        report["models"][mdl] = analyse(mdl, d)
    report["interpretation"] = interpretation(report)
    report = rnd(report)
    with open(os.path.join(args.out_dir, "null_energy_mass.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    write_md(report, os.path.join(args.out_dir, "null_energy_mass.md"))
    for mdl in MODELS:
        for lab, s in report["models"][mdl]["summary"].items():
            p = report["models"][mdl]["per_window"][lab]
            print(mdl, lab, f"medE {s['median_E']:.3f} medM {s['median_M']:.3f} E>M {s['frac_E_gt_M']:.3f} "
                  f"medE/M {s['median_E_over_M']:.3f} rho(E/M,logESS) {s['rho_E_over_M_log_ess']:.3f} "
                  f"spearman(E,M) {p['spearman_E_M']:.3f} binsE>M {p['bins_E_gt_M']} {p['bins_E_gt_M_list']}")


if __name__ == "__main__":
    main()
