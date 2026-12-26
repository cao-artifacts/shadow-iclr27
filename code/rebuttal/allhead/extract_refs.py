#!/usr/bin/env python3
"""Copy the archived reference rows of a few archived sequences (default niah_4) into a small archive root, so that the
on-pod CUDA gate (validate_archived.py --archive-root <root>) can compare without shipping the 0.3 GB S36 files.
Only reads the archived files; writes under --out (inside the bundle staging dir)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SOURCES = ("results/round1/S36/allhead/{m}/summary.jsonl", "results/round2/T6/t6a/{m}/summary.jsonl",
           "results/round2/T6/t6b/{m}/summary.jsonl", "results/round1/S22/b6_subspace/test/{m}/summary.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="niah_4")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = set(a.seqs.split(","))
    for m in a.models.split(","):
        for tmpl in SOURCES:
            src = REPO / tmpl.format(m=m)
            dst = Path(a.out) / tmpl.format(m=m)
            dst.parent.mkdir(parents=True, exist_ok=True)
            n = 0
            with open(src) as fh, open(dst, "w") as out:
                for line in fh:
                    r = json.loads(line)
                    if f"{r['task']}_{r['seq_index']}" in want and r.get("split", "test") == "test":
                        out.write(line)
                        n += 1
            print(dst.relative_to(a.out), n)


if __name__ == "__main__":
    main()
