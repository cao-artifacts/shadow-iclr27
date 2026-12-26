#!/usr/bin/env python3
"""S56: verify downloaded part directories against the frozen parts and merge them into results/e2e_fresh/<run>/.

  python3 code/round1/S56/collect_units.py --src DIR --parts results/round1/S56/parts.json \
      --binding results/round1/S56/binding.json --dst results/e2e_fresh [--parts-only 0,3] [--dry-run]

DIR/<run>_p<k>/<seq>.<arm>.json (downloaded pod out/confirm).  Checks per part: every expected (seq, arm) unit present
and parses, no .failed file, seq_id belongs to that part, arm in the binding's arms, validation.passed.  Copies (never
overwrites a different file) into dst/<run>/.  Prints a JSON summary; exit 1 on any problem.
"""
import argparse
import glob
import json
import os
import shutil
import sys

MODEL_OF = {"fd_llama3b_16k_fresh": "llama", "fd_qwen8b_16k_fresh": "qwen", "fd_mistral7b_16k_fresh": "mistral"}


def tag(arm):
    return arm.replace("/", "-").replace("@", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--binding", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--parts-only")
    ap.add_argument("--runs", help="comma-separated subset of runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    P = json.load(open(a.parts))
    B = json.load(open(a.binding))
    only = None if not a.parts_only else {int(x) for x in a.parts_only.split(",")}
    rep, bad = {}, []
    for run, info in P["runs"].items():
        if a.runs and run not in a.runs.split(","):
            continue
        m = MODEL_OF[run]
        arms = B["models"][m]["arms"]
        for k in range(P["parts"]):
            if only is not None and k not in only:
                continue
            d = os.path.join(a.src, f"{run}_p{k}")
            seqs = sorted(s for s, kk in info["assign"].items() if kk == k)
            want = {f"{s}.{tag(arm)}.json": (s, arm) for s in seqs for arm in arms}
            have = set(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.json")))
            failed = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.failed")))
            missing = sorted(set(want) - have)
            extra = sorted(have - set(want))
            notpassed = []
            for f in sorted(have & set(want)):
                r = json.load(open(os.path.join(d, f)))
                s, arm = want[f]
                if r.get("seq_id") != s or r.get("arm") != arm or not (r.get("validation") or {}).get("passed"):
                    notpassed.append(f)
            rep[f"{run}_p{k}"] = dict(expected=len(want), present=len(have & set(want)), missing=len(missing),
                                      extra=extra[:5], failed=failed[:5], not_passed=notpassed[:5])
            if missing or extra or failed or notpassed:
                bad.append(f"{run}_p{k}")
                continue
            if not a.dry_run:
                out = os.path.join(a.dst, run)
                os.makedirs(out, exist_ok=True)
                for f in sorted(want):
                    src, dst = os.path.join(d, f), os.path.join(out, f)
                    if os.path.exists(dst):
                        if open(dst, "rb").read() != open(src, "rb").read():
                            bad.append(f"{run}/{f} differs from an existing unit")
                        continue
                    shutil.copy2(src, dst)
    print(json.dumps(dict(ok=not bad, bad=bad, parts=rep), indent=1))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
