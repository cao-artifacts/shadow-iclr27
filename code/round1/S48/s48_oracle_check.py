"""S48: reference check behind the decision on the old hindsight-oracle rows (App F).

Decision (docs/planning/decisions_round1.md section 7): the `oracle_exact` / `oracle_0.03` rows of
results/e2e_r2/*/summary.json are NOT shown in the paper; S60 runs (pod group 3) and supplies the
end-to-end reference. This script records what those two rows are, so that the note in
results/README.md is exact and so that the decision can be reversed cheaply.

Part A (in-repo, always): read the oracle rows of results/e2e_r2/<run>/summary.json and verify that
  their diff/lo/hi fields were paired against the round-2 `exact` arm (diff == total difference),
  i.e. against a different setup's exact reference, not against the oracle grid's own exact run.

Part B (optional, read-only): if the old oracle-top-k unit files of the main campaign exist
  (<oracle_root>/<run>/<seq_id>.{exact,0.03}.json; they were never copied into this repository),
  rebuild the two rows with code/anchor/fd_anchor_stats.load_oracle + summarize, check they equal
  summary.json, compute the self-paired interval oracle_0.03 - oracle_exact with
  fd_anchor_stats.paired_bootstrap (seed 20260726, 2000 resamples within task, sorted task order),
  count per-input differences between oracle_exact and the round-2 exact arm, and write a sha256
  manifest of the 800 source files. Nothing is copied or hard-linked (the decision is "not shown").

Usage:
  source code/env.sh
  python3 code/round1/S48/s48_oracle_check.py [--oracle-root DIR | --no-external] [--out DIR]
Writes <out>/oracle_check.json, <out>/oracle_check.md and, with Part B, <out>/oracle_source_manifest.tsv
(default out: results/round1/S48). Output contains no timestamps (byte-reproducible).
Exit 0 iff every assertion holds.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
import fd_anchor_stats as fds  # noqa: E402  (verbatim research code, read-only use)

RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
MODEL = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B"}
ORACLE_ROOT_DEFAULT = ("<work>/iclr.compress/results/runpod_20260908/full_recovery/pods/"
                       "m0yhkkqf8y3o49/snapshots/d2e324da19464c37a5f26ac09e5d3e99/data/full/exp/fd")
# Values quoted in the S48 specification (reviews/round1_steps.md, acceptance criteria), 3 decimals.
SPEC = {
    "fd_llama3b_16k": dict(oracle_003_total=.496, oracle_exact_total=.481, cost=.349,
                           self_diff=.015, self_lo=.002, self_hi=.033),
    "fd_qwen8b_16k": dict(oracle_003_total=.576, oracle_exact_total=.576, cost=.226,
                          self_diff=.000, self_lo=-.015, self_hi=.015),
}
FAILS: list[str] = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
    return bool(cond)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r3(x):
    return None if x is None else round(float(x) + 0.0, 3) + 0.0


def part_a(run):
    path = os.path.join(REPO, "results", "e2e_r2", run, "summary.json")
    rows = {r["arm"]: r for r in json.load(open(path, encoding="utf-8"))}
    ex, oe, o3 = rows["exact"], rows["oracle_exact"], rows["oracle_0.03"]
    out = dict(summary_json=os.path.relpath(path, REPO), summary_sha256=sha256(path),
               exact_r2_total=ex["total"])
    for name, row in (("oracle_exact", oe), ("oracle_0.03", o3)):
        tot_diff = row["total"] - ex["total"]
        paired_vs_r2 = abs(row["diff"] - tot_diff) < 1e-12
        check(paired_vs_r2, f"{run} {name}: summary diff {row['diff']} != total - r2 exact {tot_diff}")
        out[name] = dict(total=row["total"], per_task=row["per_task"], cost_frac=row["cost_frac"],
                         fallback_frac=row["fallback_frac"], n=row["n"],
                         summary_diff_vs_r2_exact=dict(diff=row["diff"], lo=row["lo"], hi=row["hi"]),
                         summary_diff_is_paired_against_r2_exact=paired_vs_r2)
    s = SPEC[run]
    check(r3(o3["total"]) == s["oracle_003_total"], f"{run} oracle_0.03 total {o3['total']:.4f} != spec")
    check(r3(oe["total"]) == s["oracle_exact_total"], f"{run} oracle_exact total {oe['total']:.4f} != spec")
    check(r3(o3["cost_frac"]) == s["cost"], f"{run} oracle_0.03 cost {o3['cost_frac']:.4f} != spec")
    out["cross_setup_exact_gap"] = oe["total"] - ex["total"]
    return out, rows


def part_b(run, root, rows_summary, manifest):
    odir = os.path.join(root, run)
    files = sorted(glob.glob(os.path.join(odir, "*.exact.json")) + glob.glob(os.path.join(odir, "*.0.03.json")))
    for p in files:
        manifest.append((run, os.path.basename(p), os.path.getsize(p), sha256(p)))
    data = fds.load_oracle(odir)  # {"oracle_0.03": {...}, "oracle_exact": {...}}
    r2, _ = fds.load_results(os.path.join(REPO, "results", "e2e_r2", run))
    ex = r2["exact"]
    out = dict(n_files=len(files), n_bytes=sum(os.path.getsize(p) for p in files))
    check(len(files) == 400, f"{run}: expected 400 oracle files, found {len(files)}")
    for arm in ("oracle_exact", "oracle_0.03"):
        s = fds.summarize(data[arm])
        ref = rows_summary[arm]
        same = (s["total"] == ref["total"] and s["cost_frac"] == ref["cost_frac"]
                and s["fallback_frac"] == ref["fallback_frac"] and s["per_task"] == ref["per_task"]
                and s["n"] == ref["n"])
        check(same, f"{run} {arm}: rebuilt row differs from summary.json")
        pb = fds.paired_bootstrap(data[arm], ex)
        same_pb = all(pb[k] == ref[k] for k in ("diff", "lo", "hi", "n_pairs"))
        check(same_pb, f"{run} {arm}: rebuilt pairing vs r2 exact differs from summary.json")
        out[arm] = dict(rebuilt_equals_summary_json=same, pairing_vs_r2_exact_equals_summary_json=same_pb)
    selfp = fds.paired_bootstrap(data["oracle_0.03"], data["oracle_exact"])
    out["self_paired_oracle_003_minus_oracle_exact"] = selfp
    sp = SPEC[run]
    # The point estimate is exact; the spec's preview endpoints came from a different RNG task order.
    # Accept a Monte-Carlo deviation of at most .001 per endpoint (3 decimals) and record it.
    check(r3(selfp["diff"]) == sp["self_diff"], f"{run}: self-paired diff {selfp['diff']} != spec {sp['self_diff']}")
    dlo, dhi = r3(selfp["lo"]) - sp["self_lo"], r3(selfp["hi"]) - sp["self_hi"]
    check(abs(dlo) <= .0010001 and abs(dhi) <= .0010001,
          f"{run}: self-paired endpoints {selfp} deviate from spec by more than .001")
    out["self_paired_deviation_from_spec_preview"] = dict(lo=round(dlo, 3) + 0.0, hi=round(dhi, 3) + 0.0)
    # Sensitivity of the endpoints to the order in which tasks consume the seeded RNG (all 120 orders).
    a_t, e_t = fds.by_task(data["oracle_0.03"]), fds.by_task(data["oracle_exact"])
    tasks = sorted(set(a_t) & set(e_t))
    los, his = [], []
    for order in itertools.permutations(tasks):
        rng = np.random.default_rng(fds.BOOT_SEED)
        boots = []
        for t in order:
            ids_t = sorted(set(a_t[t]) & set(e_t[t]))
            d = np.array([a_t[t][i] - e_t[t][i] for i in ids_t], dtype=float)
            boots.append(d[rng.integers(0, len(d), size=(fds.B_BOOT, len(d)))].mean(axis=1))
        lo, hi = np.percentile(np.mean(np.stack(boots, axis=0), axis=0),
                               [100 * fds.ALPHA / 2, 100 * (1 - fds.ALPHA / 2)])
        los.append(float(lo))
        his.append(float(hi))
    out["self_paired_endpoint_range_over_task_orders"] = dict(
        n_orders=len(los), lo_min=min(los), lo_max=max(los), hi_min=min(his), hi_max=max(his))
    out["self_paired_per_task_diff"] = {t: float(np.mean([a_t[t][i] - e_t[t][i] for i in sorted(a_t[t])]))
                                        for t in tasks}
    # per-input differences between the oracle grid's own exact run and the round-2 exact arm
    ids = sorted(set(ex) & set(data["oracle_exact"]))
    ndiff = sum(1 for i in ids if ex[i]["score"] != data["oracle_exact"][i]["score"])
    per_task = {}
    for i in ids:
        if ex[i]["score"] != data["oracle_exact"][i]["score"]:
            t = ex[i]["workload"]
            per_task[t] = per_task.get(t, 0) + 1
    out["oracle_exact_vs_r2_exact_inputs_differing"] = dict(n=ndiff, of=len(ids), by_task=per_task)
    # per-input: how many inputs oracle_0.03 scores above / below its own exact
    o3, oe = data["oracle_0.03"], data["oracle_exact"]
    up = sum(1 for i in ids if o3[i]["score"] > oe[i]["score"])
    dn = sum(1 for i in ids if o3[i]["score"] < oe[i]["score"])
    out["oracle_003_vs_own_exact_inputs"] = dict(higher=up, lower=dn, of=len(ids))
    # budget rule recorded in the unit files (all must be rule=err, eps=0.03, impl=oracle_cut)
    rules = set()
    for p in glob.glob(os.path.join(odir, "*.0.03.json")):
        u = json.load(open(p, encoding="utf-8"))
        rules.add((u.get("rule"), u.get("eps"), u.get("impl")))
    out["oracle_003_rule_eps_impl"] = sorted([list(x) for x in rules])
    check(rules == {("err", 0.03, "oracle_cut")}, f"{run}: unexpected rule/eps/impl {rules}")
    return out


def fmt(x, nd=3, sign=False):
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}").replace("-0.000", "0.000").replace("+0.000", ".000")


def render_md(res):
    L = ["# S48: old hindsight-oracle rows of e2e_r2 (reference check; decision = not shown)", "",
         "Generated by `code/round1/S48/s48_oracle_check.py`. Decision and reasons: "
         "`docs/planning/decisions_round1.md` section 7. The rows are not used by the paper.", "",
         "| run | arm | total | cost_frac | fallback_frac | summary.json diff [lo, hi] (vs round-2 exact) |",
         "|---|---|---|---|---|---|"]
    for run in RUNS:
        a = res["in_repo"][run]
        L.append(f"| {run} | exact (round 2) | {a['exact_r2_total']:.3f} | 1.000 | - | - |")
        for arm in ("oracle_exact", "oracle_0.03"):
            r = a[arm]
            d = r["summary_diff_vs_r2_exact"]
            L.append(f"| {run} | {arm} | {r['total']:.3f} | {r['cost_frac']:.3f} | {r['fallback_frac']:.3f} "
                     f"| {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] |")
    L += ["", "The summary.json `diff/lo/hi` of both oracle rows equal (row total − round-2 exact total): "
          "they are paired against the round-2 exact arm, i.e. against another setup's exact reference.", ""]
    if res.get("external"):
        L += ["## Part B: rebuilt from the old per-input files (not in this repository)", "",
              "| run | rebuilt rows equal summary.json | self-paired oracle_0.03 − oracle_exact [95% CI] "
              "| inputs above / below own exact | oracle_exact vs round-2 exact: inputs differing |",
              "|---|---|---|---|---|"]
        for run in RUNS:
            b = res["external"][run]
            sp = b["self_paired_oracle_003_minus_oracle_exact"]
            eq = all(b[a]["rebuilt_equals_summary_json"] and b[a]["pairing_vs_r2_exact_equals_summary_json"]
                     for a in ("oracle_exact", "oracle_0.03"))
            ud = b["oracle_003_vs_own_exact_inputs"]
            xd = b["oracle_exact_vs_r2_exact_inputs_differing"]
            L.append(f"| {run} | {'yes' if eq else 'NO'} | {sp['diff']:+.3f} [{sp['lo']:+.3f}, {sp['hi']:+.3f}] "
                     f"(n={sp['n_pairs']}) | {ud['higher']} / {ud['lower']} of {ud['of']} "
                     f"| {xd['n']} of {xd['of']} {json.dumps(xd['by_task'], sort_keys=True)} |")
        L += ["", "Self-paired interval: repository convention (seed 20260726, sorted task order). Endpoint range over "
              "all 120 orders in which the five tasks can consume the seeded RNG, and per-task differences:", "",
              "| run | lo range | hi range | spec preview | per-task oracle_0.03 − oracle_exact |", "|---|---|---|---|---|"]
        for run in RUNS:
            b = res["external"][run]
            rg = b["self_paired_endpoint_range_over_task_orders"]
            s = SPEC[run]
            pt = ", ".join(f"{t} {v:+.3f}" for t, v in b["self_paired_per_task_diff"].items())
            L.append(f"| {run} | [{rg['lo_min']:+.4f}, {rg['lo_max']:+.4f}] | [{rg['hi_min']:+.4f}, {rg['hi_max']:+.4f}] "
                     f"| {s['self_diff']:+.3f} [{s['self_lo']:+.3f}, {s['self_hi']:+.3f}] | {pt} |")
        L += ["", "Budget rule of the oracle_0.03 unit files: each query keeps its own top-k keys; one k per "
              "head is chosen from the exact output (mean per-row relative L2 error ≤ 0.03 in fp32 and in the "
              "delivered dtype, dense otherwise); `cost_frac` counts kept causal key pairs only and excludes the "
              "dense scoring and the exact reference the rule needs (`fulldepth._cut_head`).",
              "Source-file sha256 manifest: `oracle_source_manifest.tsv` (800 files; nothing copied)."]
    else:
        L += ["Part B skipped: old per-input oracle files not available."]
    L += ["", f"Assertions: {'all PASS' if not res['fails'] else 'FAIL: ' + '; '.join(res['fails'])}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-root", default=os.environ.get("S48_ORACLE_ROOT", ORACLE_ROOT_DEFAULT))
    ap.add_argument("--no-external", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S48"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = dict(step="S48", decision="not shown (superseded by S60; confirmed by the author delegation "
                                    "of 2026-09-25)",
               bootstrap=dict(seed=fds.BOOT_SEED, resamples=fds.B_BOOT, alpha=fds.ALPHA,
                              scheme="within-task resampling of inputs, task-equal total, sorted task order "
                                     "(fd_anchor_stats.paired_bootstrap)"),
               spec_values=SPEC, in_repo={}, external=None)
    summaries = {}
    for run in RUNS:
        res["in_repo"][run], summaries[run] = part_a(run)
    have_ext = (not args.no_external) and all(
        os.path.isdir(os.path.join(args.oracle_root, r)) for r in RUNS)
    manifest = []
    if have_ext:
        res["external"] = {run: part_b(run, args.oracle_root, summaries[run], manifest) for run in RUNS}
        res["external_source"] = "main-campaign oracle-top-k grid (fd_anchor_stats.ORACLE_DEFAULT layout), read-only"
        with open(os.path.join(args.out, "oracle_source_manifest.tsv"), "w", encoding="utf-8") as f:
            f.write("run\tfile\tbytes\tsha256\n")
            for row in manifest:
                f.write("\t".join(str(x) for x in row) + "\n")
    res["fails"] = FAILS
    with open(os.path.join(args.out, "oracle_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(args.out, "oracle_check.md"), "w", encoding="utf-8") as f:
        f.write(render_md(res))
    print(render_md(res))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
