#!/usr/bin/env python3
"""Existing end-to-end timings of results/e2e_r2 (round-1 plan step S45, step 0; CPU only).

For every arm and GPU type (job prefix 9aca = H100 pod A, 484b = H200 pod B; see
code/runpod/ledger_e2e_r2a.json / ledger_e2e_r2b.json and results/e2e_r2/logs_pod{A,B}/) this
extracts median and IQR of

  timing.prefill_s, prefill tokens/s (N / prefill_s), decode time per generated token
  (timing.decode_s / validation.gen_tokens), timing.total_s (with validation.gen_tokens alongside),
  gpu_memory.peak_allocated_bytes and gpu_memory.peak_reserved_bytes,

over all 200 inputs of a model and over the N = 16,384 subset (NIAH/VT/FWE, 120 per arm).

READ THIS BEFORE QUOTING ANY NUMBER: the gated arms ran the fp32 *reference implementation*
(anchor_gate.gate_layer) and, with log_reference=True, additionally computed a bf16 SDPA reference in
every layer (n_layers_logged = number of layers); the exact arm computes no reference
(n_layers_logged = 0).  These are reference-implementation times: not deployable TTFT, not a speed,
not a throughput.  total_s mixes prefill with decode of a different number of generated tokens per
arm; peak memory includes the resident model.

Writes results/efficiency/e2e_timing.json and, with --tex/--md, a table fragment.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
RUNS = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
GPU_OF_JOB = {"9aca": "H100", "484b": "H200"}
ARM_ORDER = ["exact", "fixed_mean_1/4", "fixed_mean_1/4@a4", "fixed_mean_1/8@a4", "fixed_mean_1/32@a4",
             "fixed_drop_1/8@a4", "tail_mean_0.05@a4", "tail_mean_0.1@a4"]
HEADER_NOTE = (
    "Reference-implementation times from the e2e_r2 unit JSONs. Gated arms run the fp32 reference "
    "implementation (anchor_gate.gate_layer) and, with log_reference=True, also compute a bf16 SDPA "
    "reference in every layer; the exact arm computes no reference (n_layers_logged = 0). These numbers "
    "are neither deployable TTFT nor speed nor throughput. total_s includes decode of a per-arm different "
    "number of generated tokens (gen_tokens given alongside); peak memory includes the resident model.")


def q(xs):
    xs = sorted(xs)
    if not xs:
        return None
    if len(xs) == 1:
        return dict(median=xs[0], q1=xs[0], q3=xs[0], iqr=0.0, n=1)
    qq = statistics.quantiles(xs, n=4, method="inclusive")
    return dict(median=statistics.median(xs), q1=qq[0], q3=qq[2], iqr=qq[2] - qq[0], n=len(xs))


def load_units(repo):
    units = []
    for run in RUNS:
        for f in sorted(glob.glob(os.path.join(repo, "results", "e2e_r2", run, "*.json"))):
            if os.path.basename(f) in ("summary.json",):
                continue
            d = json.load(open(f))
            if "arm" not in d or "timing" not in d:
                continue
            units.append((run, f, d))
    return units


def stats_for(ds):
    pre = [d["timing"]["prefill_s"] for d in ds]
    tps = [d["N"] / d["timing"]["prefill_s"] for d in ds]
    gen = [d["validation"]["gen_tokens"] for d in ds]
    dec = [d["timing"]["decode_s"] / d["validation"]["gen_tokens"] for d in ds if d["validation"]["gen_tokens"] > 0]
    tot = [d["timing"]["total_s"] for d in ds]
    pa = [d["gpu_memory"]["peak_allocated_bytes"] for d in ds]
    pr = [d["gpu_memory"]["peak_reserved_bytes"] for d in ds]
    nl = sorted(set(d.get("n_layers_logged") for d in ds))
    lr = sorted(set(bool(d.get("log_reference")) for d in ds))
    return dict(n_units=len(ds), prefill_s=q(pre), prefill_tokens_per_s=q(tps), decode_s_per_token=q(dec),
                n_zero_gen_tokens=sum(1 for g in gen if g == 0), total_s=q(tot), gen_tokens=q(gen),
                peak_allocated_bytes=q(pa), peak_reserved_bytes=q(pr), n_layers_logged=nl, log_reference=lr,
                N=q([d["N"] for d in ds]))


def build(repo=REPO):
    units = load_units(repo)
    h = hashlib.sha256()
    groups = {}
    for run, f, d in units:
        h.update(os.path.relpath(f, repo).encode())
        h.update(open(f, "rb").read())
        gpu = GPU_OF_JOB.get(d["job"][:4])
        if gpu is None:
            raise SystemExit(f"unknown job prefix {d['job']} in {f}")
        for subset in ("all", "N16384"):
            if subset == "N16384" and d["N"] != 16384:
                continue
            for g in (gpu, "pooled"):
                groups.setdefault((run, d["arm"], g, subset), []).append(d)
    rows = []
    for (run, arm, gpu, subset), ds in groups.items():
        rows.append(dict(run=run, model=RUNS[run], arm=arm, gpu=gpu, subset=subset, **stats_for(ds)))
    order = {a: i for i, a in enumerate(ARM_ORDER)}
    rows.sort(key=lambda r: (r["run"], r["subset"], order.get(r["arm"], 99), r["gpu"]))
    # the review's audit numbers (N >= 16K, 120 per arm) for a cross-check
    audit = {}
    for r in rows:
        if r["subset"] == "N16384" and r["arm"] in ("exact", "fixed_mean_1/4@a4"):
            audit[f"{r['model']}|{r['arm']}|{r['gpu']}"] = dict(
                n=r["n_units"], prefill_s_median=r["prefill_s"]["median"],
                peak_allocated_GB=r['peak_allocated_bytes']['median'] / 1e9,
                peak_allocated_GiB=r['peak_allocated_bytes']['median'] / 2 ** 30)
    return dict(
        schema="s45-e2e-timing-v1", generated_by="code/efficiency/e2e_timing_extract.py",
        source="results/e2e_r2/<run>/<seq>.<arm>.json (unit JSONs, archived, read-only)",
        n_units=len(units), units_sha256=h.hexdigest(),
        gpu_of_job_prefix=dict(GPU_OF_JOB, evidence=(
            "9aca jobs log to results/e2e_r2/logs_podA (pod 8qpk6cys76ezyx, NVIDIA H100 80GB HBM3, "
            "code/runpod/ledger_e2e_r2a.json); 484b jobs to logs_podB (pod zccr16s6j2jlpc, NVIDIA H200, "
            "ledger_e2e_r2b.json)")),
        header_note=HEADER_NOTE,
        definitions=dict(prefill_tokens_per_s="N / timing.prefill_s per unit, then median/IQR",
                         decode_s_per_token="timing.decode_s / validation.gen_tokens per unit (units with 0 tokens skipped)",
                         subset_N16384="NIAH/VT/FWE inputs (N = 16,384); LongBench inputs have N = 6,359-15,872",
                         pooled="both GPU types together"),
        rows=rows, audit_crosscheck=audit)


def fmt_s(x):
    return f"{x:.3g}" if x < 10 else f"{x:.1f}"


def tex_table(res, subset="N16384"):
    lines = ["% generated by code/efficiency/e2e_timing_extract.py (S45 step 0); source results/efficiency/e2e_timing.json",
             "% " + HEADER_NOTE,
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Model & Arm & GPU & $n$ & prefill (s) & dec./tok (ms) & peak alloc. (GiB) & peak res. (GiB)\\\\",
             "\\midrule"]
    for r in res["rows"]:
        if r["subset"] != subset or r["gpu"] == "pooled":
            continue
        p = r["prefill_s"]
        dct = r["decode_s_per_token"]
        lines.append(
            f"{r['model'].split('-')[0]} & \\texttt{{{r['arm'].replace('_', chr(92) + '_')}}} & {r['gpu']} & {r['n_units']} & "
            f"{fmt_s(p['median'])} [{fmt_s(p['q1'])}, {fmt_s(p['q3'])}] & "
            f"{dct['median'] * 1e3:.1f} & {r['peak_allocated_bytes']['median'] / 2 ** 30:.1f} & "
            f"{r['peak_reserved_bytes']['median'] / 2 ** 30:.1f}\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def md_table(res):
    out = ["# e2e_r2 reference-implementation timings (S45 step 0)", "", "> " + HEADER_NOTE, ""]
    for subset in ("N16384", "all"):
        out += [f"## subset {subset}", "",
                "| model | arm | GPU | n | prefill_s med [IQR] | prefill tok/s med | decode ms/token med | total_s med | gen_tokens med | peak alloc GiB | peak reserved GiB | n_layers_logged |",
                "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
        for r in res["rows"]:
            if r["subset"] != subset:
                continue
            p = r["prefill_s"]
            out.append(f"| {r['model']} | {r['arm']} | {r['gpu']} | {r['n_units']} | {p['median']:.4g} [{p['q1']:.4g}, {p['q3']:.4g}] | "
                       f"{r['prefill_tokens_per_s']['median']:.4g} | {r['decode_s_per_token']['median'] * 1e3:.2f} | "
                       f"{r['total_s']['median']:.4g} | {r['gen_tokens']['median']:.3g} | "
                       f"{r['peak_allocated_bytes']['median'] / 2 ** 30:.2f} | {r['peak_reserved_bytes']['median'] / 2 ** 30:.2f} | {r['n_layers_logged']} |")
        out.append("")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "efficiency", "e2e_timing.json"))
    ap.add_argument("--tex", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()
    res = build(args.repo)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    if args.tex:
        open(args.tex, "w").write(tex_table(res))
    if args.md:
        open(args.md, "w").write(md_table(res))
    print(f"{res['n_units']} units, sha {res['units_sha256'][:16]}; rows {len(res['rows'])} -> {args.out}")
    for k, v in res["audit_crosscheck"].items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    sys.exit(main())
