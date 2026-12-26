"""Per head-layer distribution of the restricted-basis mechanism statistics (plan step S12).

Reads only archived per-window summaries (no captures, no GPU):
  <results>/b4_test/{llama,qwen}/summary.jsonl   test split (seqs 4-7): main measure
  <results>/b2/{llama,qwen}/summary.jsonl        dev split (seqs 0-3): three restricted-basis budgets,
                                                 energy share E, dev ESS
  <results>/b1/{llama,qwen}/summary.jsonl        dev split: block-anchor overlap with each query's own top-m
  <results>/b0/aggregate.json                    dev layer_table ESS (cross-check only)
  <results>/b4_test/aggregate.json, <results>/b1/aggregate.json, <results>/b2/aggregate.json
                                                 model-level values (cross-checks only)

For every (model, layer, query head) pair:
  test  (main, as fig. 3(b)): window err_mean of the exact-exponential diagnostic with r = 8, averaged
        within cluster (task:seq), clusters equal-weighted within task, tasks equal-weighted; then the
        differences restricted_f128 - full, restricted_f128 - global, full - global;
  dev   (auxiliary): the same weighting on b2, restricted (top 1/128, 1/64, 1/16 keys) - full, and
        restricted - global;
  E     median over the pair's dev windows of top8_energy_from_topm at 1/128, 1/64, 1/16 (the
        per-window E/M comparison is S11's b2_null.py; E/M is not recomputed here);
  ESS   median over the pair's windows of the anchor ESS (test and dev separately);
  overlap  mean over the pair's b1 units of |H_anchor n H_query| / m ("first" anchor) at 1/128, L = 32
        and L = 256.
Distribution summaries per model: p10/p50/p90/min/max (np.quantile, linear), the number of pairs whose
restricted basis is worse than the global basis, the pairs with restricted - full > .005, and Spearman
rho (average ranks, scipy.stats.spearmanr) of the pair-level difference with log ESS. Heads 0 and H_q/2
are compared descriptively only.

Usage (from the repository root):
  python3 code/anchor/mech_head_breakdown.py --results results --out results/round1/S12
writes <out>/aggregate.json and <out>/aggregate.md. Deterministic: a rerun is byte-identical.
The functions pair_level() and dist() take arbitrary head sets, so the all-head audit (S36) can reuse
them on new captures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

MODELS = ("llama", "qwen")
# (query heads, key/value heads) per model; tex/appendix.tex App H
HEADS = {"llama": (24, 8), "qwen": (32, 8)}
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
FRAC_TAGS = {"1/128": "f0.007812", "1/64": "f0.015625", "1/16": "f0.062500"}
THRESH = 0.005
ND = 8  # decimals stored for errors and differences


def r8(x):
    return None if x is None or not np.isfinite(x) else round(float(x), ND)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def kv_head(model, q_head):
    hq, hkv = HEADS[model]
    return q_head // (hq // hkv)


def head_role(model, q_head):
    hq, _ = HEADS[model]
    return "0" if q_head == 0 else ("Hq/2" if q_head == hq // 2 else "other")


def cluster_task_mean(rows, fn):
    """Window values -> mean within cluster (task:seq) -> equal weight over clusters within task -> tasks."""
    per_cluster = defaultdict(list)
    for r in rows:
        per_cluster[r.get("cluster") or f"{r['task']}:{r['seq_index']}"].append(fn(r))
    per_task = defaultdict(list)
    for c in sorted(per_cluster):
        per_task[c.split(":")[0]].append(float(np.mean(per_cluster[c])))
    return float(np.mean([np.mean(per_task[t]) for t in sorted(per_task)]))


def group_pairs(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["layer"], r["head"])].append(r)
    return g


def pair_level(rows, keys, field="err_mean"):
    """{(layer, head): {name: cluster/task-weighted mean of rows[field][key]}} for keys = {name: key}."""
    out = {}
    for k, rs in sorted(group_pairs(rows).items()):
        out[k] = {name: cluster_task_mean(rs, lambda r, key=key: r[field][key]) for name, key in keys.items()}
        out[k]["n_windows"] = len(rs)
        out[k]["n_clusters"] = len({r.get("cluster") or f"{r['task']}:{r['seq_index']}" for r in rs})
    return out


def dist(values):
    v = np.asarray(values, float)
    q = np.quantile(v, [0.1, 0.5, 0.9])
    return dict(n=int(v.size), p10=r8(q[0]), p50=r8(q[1]), p90=r8(q[2]), min=r8(v.min()), max=r8(v.max()),
                mean=r8(v.mean()))


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    return r4(spearmanr(x[ok], y[ok]).statistic)


def pair_id(p):
    return f"{p['model']} L{p['layer']} h{p['q_head']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results", help="the repository's results/ directory")
    ap.add_argument("--out", required=True, help="output directory for aggregate.{json,md}")
    args = ap.parse_args()
    res = args.results

    inputs, pairs = [], []
    ess_layer_dev = defaultdict(list)  # (model, layer) -> dev window ESS (both heads), for the b0 cross-check
    for m in MODELS:
        p_test = os.path.join(res, "b4_test", m, "summary.jsonl")
        p_dev = os.path.join(res, "b2", m, "summary.jsonl")
        p_b1 = os.path.join(res, "b1", m, "summary.jsonl")
        for p in (p_test, p_dev, p_b1):
            inputs.append(dict(path=os.path.relpath(p, os.path.dirname(os.path.abspath(res))), sha256=sha256(p)))
        test, dev, b1 = load_rows(p_test), load_rows(p_dev), load_rows(p_b1)
        assert all(4 <= r["seq_index"] <= 7 for r in test) and all(0 <= r["seq_index"] <= 3 for r in dev)

        t_lv = pair_level(test, {"restricted": "local.r8.exactexp.restricted_f128", "full": "local.r8.exactexp",
                                 "global": "global.r8.exactexp"})
        d_keys = {"full": "local8_full", "global": "global8"}
        d_keys.update({f"restricted_{b}": f"{t}.local8_restricted" for b, t in FRAC_TAGS.items()})
        d_lv = pair_level(dev, d_keys)
        t_g, d_g, b1_g = group_pairs(test), group_pairs(dev), group_pairs(b1)
        for r in dev:
            ess_layer_dev[(m, r["layer"])].append(r["scalars"]["ess"])

        for (layer, h) in sorted(t_lv):
            t, d = t_lv[(layer, h)], d_lv[(layer, h)]
            rs_t, rs_d, rs_b1 = t_g[(layer, h)], d_g[(layer, h)], b1_g[(layer, h)]
            ess_t = float(np.median([r["scalars"]["ess"] for r in rs_t]))
            ess_d = float(np.median([r["scalars"]["ess"] for r in rs_d]))
            ov = {}
            for L in (32, 256):
                u = [r for r in rs_b1 if r["length"] == L]
                ov[f"L{L}_1/128"] = r4(np.mean([r["overlap_mean"]["first.f0.007812.overlap_with_own"] for r in u]))
                ov[f"n_units_L{L}"] = len(u)
            pairs.append(dict(
                model=m, layer=layer, q_head=h, kv_head=kv_head(m, h), head_role=head_role(m, h),
                test=dict(restricted=r8(t["restricted"]), full=r8(t["full"]), glob=r8(t["global"]),
                          d_rf=r8(t["restricted"] - t["full"]), d_rg=r8(t["restricted"] - t["global"]),
                          d_fg=r8(t["full"] - t["global"]), ess=r4(ess_t), n_windows=t["n_windows"],
                          n_clusters=t["n_clusters"]),
                dev=dict(full=r8(d["full"]), glob=r8(d["global"]),
                         **{f"restricted_{b}": r8(d[f"restricted_{b}"]) for b in FRAC_TAGS},
                         **{f"d_rf_{b}": r8(d[f"restricted_{b}"] - d["full"]) for b in FRAC_TAGS},
                         **{f"d_rg_{b}": r8(d[f"restricted_{b}"] - d["global"]) for b in FRAC_TAGS},
                         d_fg=r8(d["full"] - d["global"]), ess=r4(ess_d), n_windows=d["n_windows"],
                         n_clusters=d["n_clusters"]),
                E={b: r4(np.median([r["scalars"][f"{tg}.top8_energy_from_topm"] for r in rs_d])) for b, tg in FRAC_TAGS.items()},
                overlap_b1=ov,
            ))

    # ---------------------------------------------------------------- per-model summaries
    summary = {}
    for m in MODELS:
        P = [p for p in pairs if p["model"] == m]
        s = dict(n_pairs=len(P), n_layers=len({p["layer"] for p in P}), q_heads=sorted({p["q_head"] for p in P}))
        log_ess_t = np.log([p["test"]["ess"] for p in P])
        log_ess_d = np.log([p["dev"]["ess"] for p in P])

        def brief(p, split, key):
            return dict(pair=pair_id(p), layer=p["layer"], q_head=p["q_head"], kv_head=p["kv_head"],
                        ess=p[split]["ess"], value=p[split][key],
                        d_rf=p[split]["d_rf" if split == "test" else "d_rf_1/128"],
                        d_rg=p[split]["d_rg" if split == "test" else "d_rg_1/128"])

        test = {}
        for key in ("d_rf", "d_rg", "d_fg"):
            vals = [p["test"][key] for p in P]
            d = dist(vals)
            d["argmin"] = pair_id(P[int(np.argmin(vals))])
            d["argmax"] = pair_id(P[int(np.argmax(vals))])
            d["rho_log_ess"] = rho(vals, log_ess_t)
            test[key] = d
        big = sorted([p for p in P if p["test"]["d_rf"] > THRESH], key=lambda p: -p["test"]["d_rf"])
        worse = sorted([p for p in P if p["test"]["d_rg"] > 0], key=lambda p: -p["test"]["d_rg"])
        test["n_d_rf_gt_005"] = len(big)
        test["pairs_d_rf_gt_005"] = [brief(p, "test", "d_rf") for p in big]
        test["n_restricted_worse_than_global"] = len(worse)
        test["pairs_restricted_worse_than_global"] = [brief(p, "test", "d_rg") for p in worse]
        test["n_full_worse_than_global"] = sum(p["test"]["d_fg"] > 0 for p in P)
        test["mean_over_pairs"] = dict(restricted=r4(np.mean([p["test"]["restricted"] for p in P])),
                                       full=r4(np.mean([p["test"]["full"] for p in P])),
                                       glob=r4(np.mean([p["test"]["glob"] for p in P])),
                                       d_rf=r4(np.mean([p["test"]["d_rf"] for p in P])),
                                       d_rg=r4(np.mean([p["test"]["d_rg"] for p in P])))
        test["ess"] = dist([p["test"]["ess"] for p in P])
        test["rho_d_rf"] = dict(log_ess=rho([p["test"]["d_rf"] for p in P], log_ess_t),
                                E_1_128_dev=rho([p["test"]["d_rf"] for p in P], [p["E"]["1/128"] for p in P]),
                                overlap_L32_dev=rho([p["test"]["d_rf"] for p in P], [p["overlap_b1"]["L32_1/128"] for p in P]),
                                full_err=rho([p["test"]["d_rf"] for p in P], [p["test"]["full"] for p in P]),
                                rel_log_ess=rho([p["test"]["d_rf"] / p["test"]["full"] for p in P], log_ess_t),
                                full_err_log_ess=rho([p["test"]["full"] for p in P], log_ess_t))
        s["test"] = test

        dev = {}
        for b in FRAC_TAGS:
            vals = [p["dev"][f"d_rf_{b}"] for p in P]
            d = dist(vals)
            d["argmax"] = pair_id(P[int(np.argmax(vals))])
            d["rho_log_ess"] = rho(vals, log_ess_d)
            d["n_gt_005"] = int(sum(v > THRESH for v in vals))
            d["n_restricted_worse_than_global"] = int(sum(p["dev"][f"d_rg_{b}"] > 0 for p in P))
            dev[f"d_rf_{b}"] = d
        big_d = sorted([p for p in P if p["dev"]["d_rf_1/128"] > THRESH], key=lambda p: -p["dev"]["d_rf_1/128"])
        worse_d = sorted([p for p in P if p["dev"]["d_rg_1/128"] > 0], key=lambda p: -p["dev"]["d_rg_1/128"])
        dev["pairs_d_rf_1/128_gt_005"] = [brief(p, "dev", "d_rf_1/128") for p in big_d]
        dev["pairs_restricted_1/128_worse_than_global"] = [brief(p, "dev", "d_rg_1/128") for p in worse_d]
        dev["d_fg"] = dist([p["dev"]["d_fg"] for p in P])
        dev["ess"] = dist([p["dev"]["ess"] for p in P])
        s["dev"] = dev

        s["E_dev"] = {b: dist([p["E"][b] for p in P]) for b in FRAC_TAGS}
        s["overlap_b1_dev"] = {k: dist([p["overlap_b1"][k] for p in P]) for k in ("L32_1/128", "L256_1/128")}
        s["rho_test_dev_d_rf_1_128"] = rho([p["test"]["d_rf"] for p in P], [p["dev"]["d_rf_1/128"] for p in P])

        # heads 0 vs H_q/2: descriptive only
        by_head = {}
        for role in ("0", "Hq/2"):
            Q = [p for p in P if p["head_role"] == role]
            if not Q:
                continue
            by_head[role] = dict(
                q_head=Q[0]["q_head"], kv_head=Q[0]["kv_head"], n_pairs=len(Q),
                test_d_rf=dist([p["test"]["d_rf"] for p in Q]), test_d_rg=dist([p["test"]["d_rg"] for p in Q]),
                test_d_fg=dist([p["test"]["d_fg"] for p in Q]),
                test_n_d_rf_gt_005=int(sum(p["test"]["d_rf"] > THRESH for p in Q)),
                test_n_restricted_worse_than_global=int(sum(p["test"]["d_rg"] > 0 for p in Q)),
                test_full=dist([p["test"]["full"] for p in Q]), test_ess=dist([p["test"]["ess"] for p in Q]),
                dev_d_rf_1_128=dist([p["dev"]["d_rf_1/128"] for p in Q]),
                E_1_128=dist([p["E"]["1/128"] for p in Q]),
                overlap_L32_1_128=dist([p["overlap_b1"]["L32_1/128"] for p in Q]))
        hq2 = HEADS[m][0] // 2
        lay = sorted({p["layer"] for p in P})
        idx = {(p["layer"], p["q_head"]): p for p in P}
        diffs = [idx[(l, 0)]["test"]["d_rf"] - idx[(l, hq2)]["test"]["d_rf"] for l in lay if (l, 0) in idx and (l, hq2) in idx]
        by_head["paired_by_layer"] = dict(
            n_layers=len(diffs), note="head 0 minus head H_q/2 of the same layer, test d_rf; descriptive only",
            median=r8(np.median(diffs)), n_head0_larger=int(sum(x > 0 for x in diffs)))
        s["by_head"] = by_head
        summary[m] = s

    # ---------------------------------------------------------------- pooled 128 pairs + sentence numbers
    n_all = len(pairs)
    n_big = sum(p["test"]["d_rf"] > THRESH for p in pairs)
    n_worse = sum(p["test"]["d_rg"] > 0 for p in pairs)
    rho_by_model = {m: summary[m]["test"]["d_rf"]["rho_log_ess"] for m in MODELS}
    diffuse_clause = all(v is not None and v > 0.3 for v in rho_by_model.values())
    pooled = dict(
        n_pairs=n_all, test_d_rf=dist([p["test"]["d_rf"] for p in pairs]),
        test_n_d_rf_gt_005=int(n_big), test_n_within_005=int(n_all - n_big),
        test_n_restricted_worse_than_global=int(n_worse),
        dev_n_d_rf_1_128_gt_005=int(sum(p["dev"]["d_rf_1/128"] > THRESH for p in pairs)),
        dev_n_restricted_1_128_worse_than_global=int(sum(p["dev"]["d_rg_1/128"] > 0 for p in pairs)),
        rho_d_rf_log_ess_by_model=rho_by_model,
        diffuse_layer_clause_allowed=bool(diffuse_clause),
        rule="S38: write 'in all but k of 128 pairs' and name the worst pair; the clause 'the largest losses occur in "
             "layers with diffuse anchor distributions' only if rho(d_rf, log ESS) > .3 (required here in both models)",
    )

    # ---------------------------------------------------------------- cross-checks against archived aggregates
    checks = []

    def check(name, got, want, tol):
        checks.append(dict(name=name, got=got, want=want, ok=bool(abs(float(got) - float(want)) <= tol)))

    b4 = json.load(open(os.path.join(res, "b4_test", "aggregate.json")))
    lv = {(r[0], r[1]): r[2] for r in b4["levels"]}
    pr = {(r[0], r[1]): r[2] for r in b4["paired"]}
    b1a = json.load(open(os.path.join(res, "b1", "aggregate.json")))
    ovt = {(r[0], r[1], r[2]): r for r in b1a["overlap_table"]}
    b2a = json.load(open(os.path.join(res, "b2", "aggregate.json")))
    rb = {r[0]: r for r in b2a["restricted_basis"]}
    b0a = json.load(open(os.path.join(res, "b0", "aggregate.json")))
    for m in MODELS:
        mo = summary[m]["test"]["mean_over_pairs"]
        check(f"{m} test mean restricted = b4_test levels", mo["restricted"], lv[(m, "local.r8.exactexp.restricted_f128")], 5e-5)
        check(f"{m} test mean full = b4_test levels", mo["full"], lv[(m, "local.r8.exactexp")], 5e-5)
        check(f"{m} test mean global = b4_test levels", mo["glob"], lv[(m, "global.r8.exactexp")], 5e-5)
        check(f"{m} test mean d_rf = b4_test paired", mo["d_rf"], pr[(m, "受限基 vs 全历史 local 基（精确指数）")], 5e-5)
        check(f"{m} test mean d_rg = b4_test paired", mo["d_rg"], pr[(m, "受限基 vs global 基（精确指数）")], 5e-5)
        P = [p for p in pairs if p["model"] == m]
        check(f"{m} dev mean full = b2 restricted_basis col 1 (mean)", np.mean([p["dev"]["full"] for p in P]), rb[m][1].split("/")[0], 5e-5)
        check(f"{m} dev mean global = b2 restricted_basis col 2 (mean)", np.mean([p["dev"]["glob"] for p in P]), rb[m][2].split("/")[0], 5e-5)
        for i, b in ((4, "1/128"), (5, "1/64"), (6, "1/16")):
            check(f"{m} dev mean restricted {b} = b2 restricted_basis col {i} (mean)", np.mean([p["dev"][f"restricted_{b}"] for p in P]), rb[m][i].split("/")[0], 5e-5)
        check(f"{m} b1 mean overlap L32 1/128 = b1 overlap_table", np.mean([p["overlap_b1"]["L32_1/128"] for p in P]), ovt[(m, 32, "first")][4], 5e-4)
        check(f"{m} b1 mean overlap L256 1/128 = b1 overlap_table", np.mean([p["overlap_b1"]["L256_1/128"] for p in P]), ovt[(m, 256, "first")][4], 5e-4)
        bad = 0
        for r in b0a["layer_table"]:
            if r[0] == m and abs(float(np.median(ess_layer_dev[(m, r[1])])) - float(r[6])) > 0.05 + 1e-9:
                bad += 1
        checks.append(dict(name=f"{m} dev per-layer median ESS (b2 windows, both heads) = b0 layer_table ESS (0.1)",
                           got=bad, want=0, ok=bad == 0))
    for m in MODELS:
        for p in [p for p in pairs if p["model"] == m]:
            assert p["test"]["n_windows"] == 40 and p["test"]["n_clusters"] == 20, pair_id(p)
            assert p["dev"]["n_windows"] == 40 and p["dev"]["n_clusters"] == 20, pair_id(p)
            assert p["overlap_b1"]["n_units_L32"] == 20 and p["overlap_b1"]["n_units_L256"] == 20, pair_id(p)

    report = dict(
        step="S12", script="code/anchor/mech_head_breakdown.py", inputs=inputs,
        definitions=dict(
            test="b4_test (seqs 4-7), window err_mean (L2/Vmax) of the exact-exponential diagnostic, r = 8; "
                 "restricted = local basis from the top 1/128 anchor-mass keys (local.r8.exactexp.restricted_f128), "
                 "full = full-history local basis (local.r8.exactexp), glob = frozen global basis (global.r8.exactexp); "
                 "per pair: mean within cluster (task:seq), clusters equal within task, tasks equal (as fig. 3(b)); "
                 "d_rf = restricted - full, d_rg = restricted - glob, d_fg = full - glob (negative favours the first)",
            dev="b2 (seqs 0-3), same weighting; restricted_<b> = local8_restricted from the top <b> keys "
                "(b = 1/128, 1/64, 1/16), full = local8_full, glob = global8",
            E="median over the pair's 40 dev windows of top8_energy_from_topm (b2); the E/M comparison is S11",
            ess="median over the pair's 40 windows of the anchor ESS (test from b4_test, dev from b2)",
            overlap_b1="mean over the pair's 20 b1 units of |H_anchor n H_query|/m, first-block anchor, m = N/128, "
                       "block length L = 32 and 256 (dev)",
            quantiles="np.quantile (linear) over pairs; rho = Spearman (scipy, average ranks) over pairs",
            kv_head="q_head // (H_q / H_kv); Llama 24/8, Qwen 32/8",
        ),
        pooled=pooled, summary=summary, cross_checks=checks, pairs=pairs,
    )
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "aggregate.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(args.out, "aggregate.md"), "w") as f:
        f.write(render_md(report))
    n_bad = sum(not c["ok"] for c in checks)
    print(f"pairs {n_all}; test d_rf > .005: {n_big}; restricted worse than global: {n_worse}; "
          f"cross-checks {len(checks) - n_bad}/{len(checks)} ok")
    return 0 if n_bad == 0 else 1


def f4(x):
    return "-" if x is None else f"{x:+.4f}"


def render_md(rep):
    S, P = rep["summary"], rep["pairs"]
    o = ["# S12: restricted-basis statistics per head-layer pair",
         "",
         "Generated by `code/anchor/mech_head_breakdown.py` from archived per-window summaries (b4_test, b2, b1); "
         "no GPU. All errors are L2/Vmax of the r = 8 exact-exponential diagnostic. "
         "Differences are first minus second, so a positive `d_rf` means the restricted basis is worse than the full-history basis.",
         "",
         "## Definitions",
         ""]
    for k, v in rep["definitions"].items():
        o.append(f"- **{k}**: {v}")
    po = rep["pooled"]
    o += ["", "## Headline (test, 128 pairs)", "",
          f"- restricted - full > .005 in {po['test_n_d_rf_gt_005']} of {po['n_pairs']} pairs "
          f"(within .005 in {po['test_n_within_005']}); restricted worse than global in {po['test_n_restricted_worse_than_global']} of {po['n_pairs']}.",
          f"- dev (1/128): restricted - full > .005 in {po['dev_n_d_rf_1_128_gt_005']}, restricted worse than global in {po['dev_n_restricted_1_128_worse_than_global']}.",
          f"- rho(d_rf, log ESS), test: " + ", ".join(f"{NAME[m]} {v:+.3f}" for m, v in po["rho_d_rf_log_ess_by_model"].items())
          + f" -> diffuse-layer clause allowed: {'yes' if po['diffuse_layer_clause_allowed'] else 'no'} (rule: rho > .3).",
          f"- pooled test d_rf: p10 {f4(po['test_d_rf']['p10'])}, median {f4(po['test_d_rf']['p50'])}, p90 {f4(po['test_d_rf']['p90'])}, max {f4(po['test_d_rf']['max'])}.",
          "", "## Distribution over pairs, per model (test, main measure)", "",
          "| model | quantity | n | p10 | p50 | p90 | min | max | argmax | rho(., log ESS) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for key, lab in (("d_rf", "restricted - full"), ("d_rg", "restricted - global"), ("d_fg", "full - global")):
            d = S[m]["test"][key]
            o.append(f"| {NAME[m]} | {lab} | {d['n']} | {f4(d['p10'])} | {f4(d['p50'])} | {f4(d['p90'])} | {f4(d['min'])} | {f4(d['max'])} | {d['argmax']} | {d['rho_log_ess']:+.3f} |")
    o += ["", "| model | pairs with restricted - full > .005 | restricted worse than global | full worse than global | mean over pairs: restricted / full / global (= b4_test levels) |",
          "|---|---|---|---|---|"]
    for m in MODELS:
        t = S[m]["test"]
        mo = t["mean_over_pairs"]
        o.append(f"| {NAME[m]} | {t['n_d_rf_gt_005']} / {S[m]['n_pairs']} | {t['n_restricted_worse_than_global']} / {S[m]['n_pairs']} | "
                 f"{t['n_full_worse_than_global']} / {S[m]['n_pairs']} | {mo['restricted']:.4f} / {mo['full']:.4f} / {mo['glob']:.4f} |")
    o += ["", "### Pairs with restricted - full > .005 (test)", "",
          "| model | layer | q head | kv head | test ESS | restricted - full | restricted - global |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in S[m]["test"]["pairs_d_rf_gt_005"]:
            o.append(f"| {NAME[m]} | {b['layer']} | {b['q_head']} | {b['kv_head']} | {b['ess']:.1f} | {f4(b['d_rf'])} | {f4(b['d_rg'])} |")
    o += ["", "### Pairs whose restricted basis is worse than the global basis (test)", "",
          "| model | layer | q head | kv head | test ESS | restricted - global | restricted - full |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in S[m]["test"]["pairs_restricted_worse_than_global"]:
            o.append(f"| {NAME[m]} | {b['layer']} | {b['q_head']} | {b['kv_head']} | {b['ess']:.1f} | {f4(b['d_rg'])} | {f4(b['d_rf'])} |")
    o += ["", "### Descriptive rank correlations of the pair-level test d_rf (Spearman)", "",
          "| model | log test ESS | dev E at 1/128 | dev b1 overlap (L = 32, 1/128) | test full-history error | test d_rf vs dev d_rf 1/128 | d_rf / full vs log test ESS | full vs log test ESS |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        r = S[m]["test"]["rho_d_rf"]
        o.append(f"| {NAME[m]} | {r['log_ess']:+.3f} | {r['E_1_128_dev']:+.3f} | {r['overlap_L32_dev']:+.3f} | {r['full_err']:+.3f} | {S[m]['rho_test_dev_d_rf_1_128']:+.3f} | "
                 f"{r['rel_log_ess']:+.3f} | {r['full_err_log_ess']:+.3f} |")
    o += ["", "## Dev (auxiliary): restricted - full at three budgets", "",
          "| model | budget | p10 | p50 | p90 | min | max | argmax | pairs > .005 | restricted worse than global | rho(., log dev ESS) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in FRAC_TAGS:
            d = S[m]["dev"][f"d_rf_{b}"]
            o.append(f"| {NAME[m]} | {b} | {f4(d['p10'])} | {f4(d['p50'])} | {f4(d['p90'])} | {f4(d['min'])} | {f4(d['max'])} | {d['argmax']} | {d['n_gt_005']} / {d['n']} | {d['n_restricted_worse_than_global']} / {d['n']} | {d['rho_log_ess']:+.3f} |")
    o += ["", "Dev pairs with restricted (1/128) worse than global:", ""]
    for m in MODELS:
        lst = ", ".join(f"L{b['layer']} h{b['q_head']} ({f4(b['d_rg'])}, ESS {b['ess']:.1f})" for b in S[m]["dev"]["pairs_restricted_1/128_worse_than_global"])
        o.append(f"- {NAME[m]}: {lst or 'none'}")
    o += ["", "## Energy share E, ESS and b1 overlap over pairs (dev unless marked)", "",
          "| model | quantity | p10 | p50 | p90 | min | max |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for b in FRAC_TAGS:
            d = S[m]["E_dev"][b]
            o.append(f"| {NAME[m]} | E {b} | {d['p10']:.3f} | {d['p50']:.3f} | {d['p90']:.3f} | {d['min']:.3f} | {d['max']:.3f} |")
        for k, d in (("ESS test", S[m]["test"]["ess"]), ("ESS dev", S[m]["dev"]["ess"])):
            o.append(f"| {NAME[m]} | {k} | {d['p10']:.1f} | {d['p50']:.1f} | {d['p90']:.1f} | {d['min']:.1f} | {d['max']:.1f} |")
        for k in ("L32_1/128", "L256_1/128"):
            d = S[m]["overlap_b1_dev"][k]
            o.append(f"| {NAME[m]} | overlap {k} | {d['p10']:.3f} | {d['p50']:.3f} | {d['p90']:.3f} | {d['min']:.3f} | {d['max']:.3f} |")
    o += ["", "## Head 0 vs head H_q/2 (descriptive only; different GQA groups)", "",
          "| model | q head (kv) | pairs | test d_rf median / p90 / max | > .005 | worse than global | test full error median | test ESS median | dev E 1/128 median | overlap L32 median |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for role in ("0", "Hq/2"):
            h = S[m]["by_head"].get(role)
            if not h:
                continue
            d = h["test_d_rf"]
            o.append(f"| {NAME[m]} | {h['q_head']} ({h['kv_head']}) | {h['n_pairs']} | {f4(d['p50'])} / {f4(d['p90'])} / {f4(d['max'])} | {h['test_n_d_rf_gt_005']} | "
                     f"{h['test_n_restricted_worse_than_global']} | {h['test_full']['p50']:.4f} | {h['test_ess']['p50']:.1f} | {h['E_1_128']['p50']:.3f} | {h['overlap_L32_1_128']['p50']:.3f} |")
        pb = S[m]["by_head"]["paired_by_layer"]
        o.append(f"| {NAME[m]} | same layer, head 0 - head H_q/2 | {pb['n_layers']} layers | median {f4(pb['median'])} | head 0 larger in {pb['n_head0_larger']} of {pb['n_layers']} layers | | | | | |")
    o += ["", "## Cross-checks against archived aggregates", "", "| check | got | want | ok |", "|---|---|---|---|"]
    for c in rep["cross_checks"]:
        got = c["got"] if isinstance(c["got"], int) else f"{float(c['got']):.4f}"
        o.append(f"| {c['name']} | {got} | {c['want']} | {'PASS' if c['ok'] else 'FAIL'} |")
    o += ["", "## Per-pair table", "",
          "test: restricted / full / global errors and the three differences; dev: d_rf at 1/128, 1/64, 1/16; E at 1/128 (dev); ESS (test, dev); b1 overlap at 1/128 (L = 32, 256).", "",
          "| model | layer | q head | kv | T restricted | T full | T global | T R-F | T R-G | T F-G | D R-F 1/128 | D R-F 1/64 | D R-F 1/16 | D R-G 1/128 | E 1/128 | ESS T | ESS D | ov L32 | ov L256 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in P:
        t, d = p["test"], p["dev"]
        o.append(f"| {NAME[p['model']]} | {p['layer']} | {p['q_head']} | {p['kv_head']} | {t['restricted']:.4f} | {t['full']:.4f} | {t['glob']:.4f} | "
                 f"{f4(t['d_rf'])} | {f4(t['d_rg'])} | {f4(t['d_fg'])} | {f4(d['d_rf_1/128'])} | {f4(d['d_rf_1/64'])} | {f4(d['d_rf_1/16'])} | {f4(d['d_rg_1/128'])} | "
                 f"{p['E']['1/128']:.3f} | {t['ess']:.1f} | {d['ess']:.1f} | {p['overlap_b1']['L32_1/128']:.3f} | {p['overlap_b1']['L256_1/128']:.3f} |")
    o += ["", "## Inputs", ""]
    for i in rep["inputs"]:
        o.append(f"- `{i['path']}` sha256 `{i['sha256']}`")
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
