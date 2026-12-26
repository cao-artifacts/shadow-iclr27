"""Compare a regenerated results/e2e_r3/causality_tests.json with the S15 archive (round-1 plan step S73).

    python3 code/round1/S73/compare_causality.py OLD.json NEW.json --out compare.json

Walks both JSON trees in parallel.  Keys whose path contains 'sha256', 'created', 'seconds', 'time', 'versions',
'python' or 'host' are provenance and are listed, not compared.  Every other leaf must be identical (bools, strings,
ints) or, for floats, is reported with its absolute difference.  Exit 0 iff the structure, every non-float leaf and
every verdict are identical (float differences are reported, not judged)."""
from __future__ import annotations

import argparse
import json
import sys

SKIP = ("sha256", "created", "seconds", "time", "versions", "python", "host", "run_dir", "path")


def walk(a, b, path, out):
    if any(s in path.lower() for s in SKIP):
        if a != b:
            out["provenance_changed"].append(path)
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["structure"].append(f"{path}/{k} only in {'new' if k in b else 'old'}")
                continue
            walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["structure"].append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            out["n_float"] += 1
            d = abs(float(a) - float(b))
            if d > 0:
                out["float_diffs"].append((path, a, b, d))
        else:
            out["leaf"].append((path, a, b))
    else:
        out["n_other"] += 1
        if a != b:
            out["leaf"].append((path, a, b))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    old, new = json.load(open(args.old)), json.load(open(args.new))
    out = dict(structure=[], leaf=[], float_diffs=[], provenance_changed=[], n_float=0, n_other=0)
    walk(old, new, "", out)
    fd = sorted(out["float_diffs"], key=lambda r: -r[3])
    rep = dict(old=args.old, new=args.new,
               identical_structure=not out["structure"], n_non_float_leaves=out["n_other"],
               non_float_leaf_differences=out["leaf"][:50], n_float_leaves=out["n_float"],
               n_float_leaves_different=len(fd), max_abs_float_diff=(fd[0][3] if fd else 0.0),
               largest_float_diffs=fd[:20], provenance_changed=out["provenance_changed"],
               verdicts_identical=old.get("verdicts") == new.get("verdicts"),
               structure_differences=out["structure"][:50])
    ok = rep["identical_structure"] and not out["leaf"] and rep["verdicts_identical"]
    rep["ok"] = ok
    text = json.dumps(rep, indent=1, default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(json.dumps({k: rep[k] for k in ("ok", "identical_structure", "verdicts_identical", "n_non_float_leaves",
                                          "n_float_leaves", "n_float_leaves_different", "max_abs_float_diff",
                                          "provenance_changed")}, indent=1, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
