#!/usr/bin/env python3
"""Dry run of the Experiment-1 aggregation: turn the CPU validation rows (extended analyser on the ARCHIVED two-head
captures, items 4-7) into the pod output layout OUT/<model>/<collection>/rows/<seq>.jsonl, so aggregate_allhead.py
can be exercised end to end before any pod exists.  The numbers it then prints are the archived fixed heads seen
through the new pipeline (a self-consistency check: archived-vs-'fresh' correlations must be ~1), NOT fresh results.

    python3 code/rebuttal/allhead/dryrun_from_validation.py --rows results/rebuttal/allhead/dryrun/validation_rows.jsonl \
        --out results/rebuttal/allhead/dryrun/pod_out
    python3 code/rebuttal/allhead/aggregate_allhead.py --pod results/rebuttal/allhead/dryrun/pod_out --models llama,qwen \
        --dryrun --reps 200 --out results/rebuttal/allhead/dryrun/aggregate
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="prefix given to validate_archived.py --rows-out")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--collection", default="setA")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for m in a.models.split(","):
        src = Path(a.rows).with_suffix(f".{m}.jsonl")
        by_seq = defaultdict(list)
        for line in src.read_text().splitlines():
            r = json.loads(line)
            sid = f"{r['task']}_{r['seq_index']}"
            kv = r["head"] // ({"llama": 24, "qwen": 32}[m] // 8)
            by_seq[sid].append(dict(model=m, collection=a.collection, task=r["task"], seq_index=r["seq_index"],
                                    cluster=f"{r['task']}:{r['seq_index']}", layer=r["layer"], head=r["head"], kv=kv,
                                    window=r["window"], q_start=r["q_start"], err_mean=r["err_mean"],
                                    scalars=r["scalars"], pred=r["pred"]))
        d = Path(a.out) / m / a.collection / "rows"
        d.mkdir(parents=True, exist_ok=True)
        for sid, rows in sorted(by_seq.items()):
            with open(d / f"{sid}.jsonl", "w") as fh:
                for r in rows:
                    fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            (d / f"{sid}.done.json").write_text(json.dumps(dict(seq_id=sid, rows=len(rows), max_verify_rel_err=0.0,
                                                                 dryrun=True)) + "\n")
        print(m, len(by_seq), "sequences")


if __name__ == "__main__":
    main()
