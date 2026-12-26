#!/usr/bin/env python3
"""Round-1 plan step S55: split the remaining units of one arm into disjoint helper slices.

Only wall-clock load balancing across pool pods: every helper runs the unchanged runner on a subset
base that lists its own seq_ids (make_subset_base.py format); the unit JSONs are identical in form to
the main worker's, and the analysis reads them all from one directory.  The main worker keeps running
in the runner's order (sorted (arm, seq_id)); helpers take slices from the END of that order, so the
main worker reaches them last (their outputs are copied into its out dir before it gets there).

    python3 helper_subset.py --sel sel/fd_llama3b_64k.json --run fd_llama3b_64k --done-list done.txt \
        --sizes 8,8 --out-prefix sel/help_64k_quarter
Writes <out-prefix>_<k>.json for k = 0.. (slice 0 = the last units).
"""
import argparse, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--done-list", required=True, help="seq_ids already done (one per line)")
    ap.add_argument("--sizes", required=True, help="comma list of slice sizes, taken from the end")
    ap.add_argument("--out-prefix", required=True)
    a = ap.parse_args()
    sel = json.load(open(a.sel))["runs"][a.run]
    done = {l.strip() for l in open(a.done_list) if l.strip()}
    order = sorted(sel["seq_ids"])                       # runner order within one arm
    remaining = [s for s in order if s not in done]
    end = len(remaining)
    for k, n in enumerate(int(x) for x in a.sizes.split(",")):
        part = remaining[max(0, end - n):end]
        end -= len(part)
        doc = {"note": "S55 helper slice (load balancing only)", "runs": {a.run: {"seq_ids": part}}}
        json.dump(doc, open(f"{a.out_prefix}_{k}.json", "w"), indent=1)
        print(k, len(part), part[0] if part else None, part[-1] if part else None)
    print("main worker keeps", end, "units:", remaining[:end][:3], "...", remaining[:end][-3:] if end else [])


if __name__ == "__main__":
    main()
