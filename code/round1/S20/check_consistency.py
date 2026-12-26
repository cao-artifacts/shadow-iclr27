"""S20: completeness/consistency check of the test-split b0 sweep output.

For each model directory: every per-window .npz has exactly one summary row (over all
summary_shard*.jsonl files), no row lacks its .npz, no leftover .tmp.npz, and the window count equals the
expected test-split count (Llama 2240, Qwen 2880) and the window set of results/b4_test.
Usage: python check_consistency.py --root results/round1/S20/b0_test --ref results/b4_test [--out FILE.json]
"""
from __future__ import annotations

import argparse, glob, json, os, sys
from collections import Counter

EXPECTED = {"llama": 2240, "qwen": 2880}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    rep, ok = {}, True
    for model, n_exp in EXPECTED.items():
        d = os.path.join(args.root, model)
        npz = {os.path.basename(p)[: -len(".npz")] for p in glob.glob(os.path.join(d, "*.npz")) if not p.endswith(".tmp.npz")}
        tmp = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.tmp.npz")))
        rows = Counter()
        per_file = {}
        for path in sorted(glob.glob(os.path.join(d, "summary_shard*.jsonl"))):
            n = 0
            for line in open(path):
                r = json.loads(line)
                rows[f"{r['unit']}.{r['window']}"] += 1
                n += 1
            per_file[os.path.basename(path)] = n
        ref = set()
        with open(os.path.join(args.ref, model, "summary.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                ref.add(f"{r['unit']}.{r['window']}")
        dup = sorted(k for k, c in rows.items() if c > 1)
        m = dict(npz=len(npz), rows=sum(rows.values()), unique_rows=len(rows), rows_per_file=per_file,
                 duplicates=dup, npz_without_row=sorted(npz - set(rows)), rows_without_npz=sorted(set(rows) - npz),
                 tmp_files=tmp, expected=n_exp, missing_vs_b4_test=sorted(ref - set(rows))[:20],
                 n_missing_vs_b4_test=len(ref - set(rows)), extra_vs_b4_test=sorted(set(rows) - ref)[:20])
        m["pass"] = (len(npz) == len(rows) == sum(rows.values()) == n_exp and not dup and not tmp
                     and not m["npz_without_row"] and not m["rows_without_npz"] and set(rows) == ref)
        ok &= m["pass"]
        rep[model] = m
    rep["pass"] = bool(ok)
    txt = json.dumps(rep, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt + "\n")
    print(txt)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
