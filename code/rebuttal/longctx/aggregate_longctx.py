#!/usr/bin/env python3
"""Experiment-2 aggregation (CPU, local): operator error at 128-query blocks vs paired 32-query blocks on long inputs.

Run check_outputs.py first.  This script runs the same check per run and REFUSES to aggregate an incomplete or
inconsistent run (24 / 24 / 12 / 12 sequences, every layer, heads 0 / Hq/2, every planned block; plan and code sha
against the shipped bundle; status done = selected; control fingerprints) unless --allow-partial is given: then it
prints exactly what is missing, aggregates only the complete sequences, reports the task balance and labels every
table PARTIAL.  --rows RUN=PATH,... aggregates explicit rows files (CPU validation rows; labelled DRY RUN).

Inputs/lengths are named in every table.  The fast configuration of app:timing (128K tokens, L = 128, one anchor row,
m = 1024) exists only in the Llama-3.2-3B 128K run (first selector, zero-order remainder, m = 1024).  Qwen3-8B-Base has
32,768 positions without YaRN; its 32K numbers are NOT measurements of that configuration (the timing table's Qwen
ratio at 128K has no accuracy counterpart).

Aggregation (S37 / S27): a block's value (mean or median over its rows, from fastcfg) -> mean over layers and the two
heads within a cluster (task:item) -> clusters equal within task -> tasks equal; 95% CI from the task-stratified cluster
bootstrap (2000 resamples, seed 202609102; paired L128 - t32 differences and ratios resample clusters jointly).

    python3 code/rebuttal/longctx/aggregate_longctx.py --pod results/rebuttal/longctx/pod_out --out results/rebuttal/longctx/aggregate
Outputs: aggregate.json, aggregate.md, response_tables.md (English).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import glob
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "rebuttal" / "allhead"))
sys.path.insert(0, str(_HERE))
import ahstats as S  # noqa: E402  (multi_cluster_boot = T6 aggregate's)
import check_outputs as CO  # noqa: E402

CONFIG = json.loads((_HERE / "longctx_config.json").read_text())
SELS, REMS, METS, STATS = ("first", "max4"), ("zero", "drop"), ("rel", "l2v"), ("mean", "median")
TARGET = 0.05
RUN_LABEL = {
    "llama_128k": "Llama-3.2-3B, 128K synthetic inputs (131,008 tokens; NIAH/VT/FWE x 8)",
    "qwen_32k": "Qwen3-8B-Base, 32K synthetic inputs (32,704 tokens = its maximum without YaRN; NIAH/VT/FWE x 8)",
    "llama_16k_ctrl": "Llama-3.2-3B, 16K archived inputs (control; NIAH/VT/FWE items 4-7)",
    "qwen_16k_ctrl": "Qwen3-8B-Base, 16K archived inputs (control; NIAH/VT/FWE items 4-7)",
}
FAST_NOTE = {
    "llama_128k": "Contains the fast configuration of app:timing (128K tokens, L = 128, one anchor row, m = 1024): "
                  "selector first, zero-order remainder, column m = 1024.",
    "qwen_32k": "NOT the fast configuration of app:timing: that configuration is 128K tokens, which Qwen3-8B-Base cannot "
                "process without YaRN; these are 32K measurements of the same block lengths and budgets.",
    "llama_16k_ctrl": "Control at 16K (not the fast configuration).", "qwen_16k_ctrl": "Control at 16K (not the fast configuration).",
}
MET_NAME = {"rel": "output-relative error ||o_hat - o|| / ||o||", "l2v": "L2/Vmax ||o_hat - o|| / Vmax"}
SEL_NAME = {"first": "one anchor row", "max4": "four anchor rows"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class BlockRows:
    """Rows of one block; per-cluster means (over layers and heads) of every list-valued key, computed once."""

    def __init__(self, rows):
        self.rows = rows
        clusters = [f"{r['task']}:{r['seq']}" for r in rows]
        self.names = sorted(set(clusters))
        pos = {c: i for i, c in enumerate(self.names)}
        self.idx = np.array([pos[c] for c in clusters])
        self.count = np.bincount(self.idx, minlength=len(self.names)).astype(float)
        self._cache = {}

    def means(self, key):
        if key not in self._cache:
            v = np.array([r["scalars"][key] for r in self.rows], dtype=float)          # [rows, labels]
            acc = np.zeros((len(self.names), v.shape[1]))
            np.add.at(acc, self.idx, v)
            self._cache[key] = acc / self.count[:, None]
        return self._cache[key]

    def per_cluster(self, key, li):
        m = self.means(key)[:, li]
        return {c: np.array([m[i]]) for i, c in enumerate(self.names)}


def cell(br, key, li, reps):
    st = S.multi_cluster_boot(br.per_cluster(key, li), lambda a: a[..., 0], reps=reps)
    return dict(mean=S.r(st["estimate"], 6), ci95=[S.r(x, 6) for x in st["ci95"]] if st["ci95"] else None,
                clusters=st["clusters"])


def paired(br, k1, k2, li, reps):
    a, b = br.per_cluster(k1, li), br.per_cluster(k2, li)
    pc = {c: np.concatenate([a[c], b[c]]) for c in a}
    d = S.multi_cluster_boot(pc, lambda x: x[..., 0] - x[..., 1], reps=reps)
    q = S.multi_cluster_boot(pc, lambda x: x[..., 0] / x[..., 1], reps=reps)
    return dict(diff=S.r(d["estimate"], 6), diff_ci95=[S.r(x, 6) for x in d["ci95"]] if d["ci95"] else None,
                ratio=S.r(q["estimate"], 4), ratio_ci95=[S.r(x, 4) for x in q["ci95"]] if q["ci95"] else None)


def run_block(rows, reps, full=True):
    labels = rows[0]["scalars"]["labels"]
    by_start = defaultdict(list)
    for r in rows:
        by_start[(r["kind"], r["q_start"])].append(r)
    out = {}
    for (kind, start), rs in sorted(by_start.items(), key=lambda x: x[0][1]):
        sc0 = rs[0]["scalars"]
        br = BlockRows(rs)
        rec = dict(kind=kind, start=start, history=int(sc0["N"]), rows=len(rs), labels=labels,
                   sequences=len({(r["task"], r["seq"]) for r in rs}), m_eff=sc0["m_eff"], exact=sc0["exact"],
                   t32_exact_share=sc0.get("t32.exact_share"), s37_starts=rs[0]["s37_starts"], cells={}, paired={})
        prefixes = ["blk", "t32"] + (["blk.q", "t32.q"] if kind == "question" else [])
        sels = SELS if full else ("first",)
        for pre in prefixes:
            for sel in sels:
                for rem in REMS if full else ("zero",):
                    for met in METS if full else ("rel",):
                        for stat in STATS if full else ("mean",):
                            key = f"{pre}.{sel}.{rem}.{met}.{stat}"
                            rec["cells"][key] = [cell(br, key, li, reps) for li in range(len(labels))]
        for sel in sels:
            for rem in REMS if full else ("zero",):
                for met in METS if full else ("rel",):
                    for q in ([""] + ([".q"] if kind == "question" else [])):
                        k1, k2 = f"blk{q}.{sel}.{rem}.{met}.mean", f"t32{q}.{sel}.{rem}.{met}.mean"
                        rec["paired"][f"L128_vs_t32{q}.{sel}.{rem}.{met}"] = [
                            None if sc0["exact"][li] else paired(br, k1, k2, li, reps) for li in range(len(labels))]
        out[f"{kind}.s{start}"] = rec
    return out


def headline(blocks, lab="1024"):
    rows = []
    for name, b in blocks.items():
        li = b["labels"].index(lab)
        k = "blk.q.first.zero.rel.mean" if b["kind"] == "question" else "blk.first.zero.rel.mean"
        kt = k.replace("blk", "t32", 1)
        pk = "L128_vs_t32.q.first.zero.rel" if b["kind"] == "question" else "L128_vs_t32.first.zero.rel"
        rows.append(dict(block=name, history=b["history"], exact=bool(b["exact"][li]),
                         L128=b["cells"][k][li], t32=b["cells"][kt][li], paired=b["paired"][pk][li],
                         L128_meets_005=None if b["exact"][li] else bool(b["cells"][k][li]["mean"] <= TARGET)))
    return rows


def reproduction_vs_s37(run, rows):
    ref_dir = REPO / CONFIG["reference_rows"].get(run, "")
    if not ref_dir.is_dir():
        return None
    ref = {}
    for p in glob.glob(str(ref_dir / "*.jsonl")):
        if p.endswith(".fingerprint.jsonl"):
            continue
        for line in open(p):
            r = json.loads(line)
            ref[(r["unit"], r["window"])] = r["scalars"]
    n, worst, missing = 0, 0.0, 0
    for r in rows:
        sc = r["scalars"]
        unit = f"{r['model']}.{r['task']}_{r['seq']}.L{r['layer']}.h{r['head']}"
        for b, N in enumerate(r["s37_starts"]):
            if N is None:
                continue
            a = ref.get((unit, f"s{N}.L32"))
            if a is None:
                missing += 1
                continue
            idx = {m: i for i, m in enumerate(a["m"])}
            for sel in SELS:
                for rem in REMS:
                    for met in METS:
                        for li, m in enumerate(sc[f"t32.sb{b}.m_eff"]):
                            if m in idx and m < int(a["N"]):
                                x, y = float(sc[f"t32.sb{b}.{sel}.{rem}.{met}.mean"][li]), float(a[f"err.{sel}.{rem}.{met}"][idx[m]])
                                worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
                                n += 1
    return dict(reference=str(ref_dir.relative_to(REPO)), values=n, s37_windows_without_reference=missing,
                max_rel_diff=float(f"{worst:.3g}"),
                rule="S37 rows carry 7 significant digits: expect <= 1e-6 when Q/K/V are bit-identical",
                pass_=bool(n > 0 and worst <= 1e-6))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod", default=None)
    ap.add_argument("--rows", default=None, help="RUN=PATH[,RUN=PATH] (e.g. the CPU validation rows; labelled DRY RUN)")
    ap.add_argument("--runs", default="llama_128k,qwen_32k,llama_16k_ctrl,qwen_16k_ctrl")
    ap.add_argument("--bundle-manifest", default=str(REPO / "results/rebuttal/longctx/bundle/BUNDLE.sha256"))
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--reps", type=int, default=S.REPS)
    ap.add_argument("--headline-only", action="store_true", help="first/zero/rel/mean cells only (fast; pod gate)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = CO.read_manifest(a.bundle_manifest)
    plan_runs = {}
    if a.rows:
        for item in a.rows.split(","):
            k, _, p = item.partition("=")
            plan_runs[k] = [p]
    else:
        plan_runs = {r: None for r in a.runs.split(",")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agg = dict(step="rebuttal-longctx aggregate", config_budgets=CONFIG["budgets"], target=TARGET, dryrun=bool(a.rows),
               code=dict(aggregate_longctx_sha256=sha(Path(__file__)), check_outputs_sha256=sha(_HERE / "check_outputs.py")),
               status="COMPLETE", partial=False, integrity={}, runs={})
    failures = []
    for run, files in plan_runs.items():
        if files is None and not (Path(a.pod) / run).is_dir():
            agg["integrity"][run] = dict(absent=True)
            failures.append(f"{run} (absent)")
            print(f"{run}: ABSENT from {a.pod}")
            continue
        rep = CO.check(a.pod, run, man, rows_files=files)
        rows_by_seq = rep.pop("rows_by_seq")
        print(CO.summary_line(rep))
        agg["integrity"][run] = rep
        if not rep["complete"]:
            failures.append(run)
        rows = [r for rs in rows_by_seq.values() for r in rs]
        if not rows:
            continue
        for r in rows:
            r.setdefault("model", CONFIG["runs"][run]["model"])
        blocks = run_block(rows, a.reps, full=not a.headline_only)
        agg["runs"][run] = dict(label=RUN_LABEL[run], note=FAST_NOTE[run], model=CONFIG["runs"][run]["model"],
                                rows=len(rows), sequences=len(rows_by_seq), sequences_per_task=rep["complete_sequences_per_task"],
                                complete=rep["complete"], headline_m1024=headline(blocks),
                                reproduction_vs_s37=reproduction_vs_s37(run, rows), blocks=blocks)
    if failures:
        agg["partial"] = True
        agg["status"] = "PARTIAL: " + ", ".join(failures)
        if not a.allow_partial:
            (out / "integrity_FAILED.json").write_text(json.dumps(agg["integrity"], indent=1, default=str) + "\n")
            print(f"\nREFUSING TO AGGREGATE: incomplete or absent runs {failures}; details in {out / 'integrity_FAILED.json'}."
                  "\nRe-run with --allow-partial (and --runs to select runs) to aggregate the complete sequences only "
                  "(every table is then labelled PARTIAL).")
            raise SystemExit(2)
    if a.rows:
        agg["status"] = "DRY RUN (CPU validation rows)" + ("" if not failures else "; " + agg["status"])
    (out / "aggregate.json").write_text(json.dumps(agg, indent=1, sort_keys=True) + "\n")
    import report_longctx
    report_longctx.write_md(agg, out / "aggregate.md")
    if not a.headline_only:
        report_longctx.write_response_tables(agg, out / "response_tables.md")
    print("status:", agg["status"])


if __name__ == "__main__":
    main()
