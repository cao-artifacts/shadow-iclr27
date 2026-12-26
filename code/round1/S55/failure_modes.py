#!/usr/bin/env python3
"""Round-1 plan step S55: descriptive failure modes of the 32K/64K units (NOT a registered endpoint).

    python3 code/round1/S55/failure_modes.py [--out results/round1/S55/failure_modes.json]
NIAH: correct / gold_prefix_truncated (the emitted digits are a proper prefix of the gold number; happens when the
answer restates the question and the 12-token cap of fulldepth.MAX_NEW cuts the number) / other_needle (the value of
another needle in the input) / other_number / no_number; "verbose" = the answer does not start with a digit.
FWE: correct / hits<k> (k gold words among the listed words) x terse/verbose (> 6 words).
Scores are never re-computed here; the registered scores are fulldepth.score's.
"""
import argparse, collections, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = ("fd_llama3b_32k", "fd_qwen8b_32k", "fd_llama3b_64k")
ARMS = {"exact": "exact", "fixed_mean_1/4@a4": "fixed_mean_1-4_a4", "fixed_abs_4096@a4": "fixed_abs_4096_a4"}


def classify(run):
    meta = {m["seq_id"]: m for m in json.load(open(os.path.join(REPO, "data/wl", run, "meta.json")))}
    sel = json.load(open(os.path.join(REPO, "results/round1/S55/sel", run + ".json")))["runs"][run]["seq_ids"]
    out = {}
    for arm, tag in ARMS.items():
        niah, fwe, first = collections.Counter(), collections.Counter(), collections.Counter()
        for sid in sel:
            r = json.load(open(os.path.join(REPO, "results/e2e_long", run, f"{sid}.{tag}.json")))
            m, t = meta[sid], r["gen_text"]
            verbose_n = not t.strip()[:1].isdigit()
            if r["workload"] == "niah":
                g, p = str(m["answer"]), r["pred"]
                others = {str(v) for v in m["needles"].values() if str(v) != g}
                c = ("correct" if r["correct"] else "gold_prefix_truncated" if p and g.startswith(p) and len(p) < len(g)
                     else "other_needle" if p in others else "no_number" if p == "" else "other_number")
                niah[f"{c}|{'verbose' if verbose_n else 'terse'}"] += 1
                first[t.strip().split(" ")[0][:16] if not t.strip()[:1].isdigit() else "<digits>"] += 1
            elif r["workload"] == "fwe":
                c = "correct" if r["correct"] else f"hits{int(round(3 * r['partial']))}"
                fwe[f"{c}|{'verbose' if len(t.split()) > 6 else 'terse'}"] += 1
        out[arm] = dict(niah=dict(sorted(niah.items())), niah_first_word=dict(first.most_common(5)),
                        fwe=dict(sorted(fwe.items())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S55/failure_modes.json"))
    a = ap.parse_args()
    res = {"note": __doc__.split("\n\n")[0].split("\n")[0], "runs": {r: classify(r) for r in RUNS}}
    json.dump(res, open(a.out, "w"), indent=1)
    for run, v in res["runs"].items():
        for arm, c in v.items():
            print(run, arm, json.dumps(c))


if __name__ == "__main__":
    main()
