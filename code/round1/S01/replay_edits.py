"""S01: replay the two harmonized DIRECT edit sets on the archived tex snapshots.

review1: docs/archive/pre_review1_tex  + results/round1/S01/inputs/review1_edits.json (list order)
         -> compared with docs/archive/pre_review2_tex (= repository tex after round 1)
review2: docs/archive/pre_review2_tex  + results/round1/S01/inputs/review2_edits_by_file.json
         (per-file order used by apply_to_repo.py; same 141 edits as review2_edits.json)
         -> compared with the current tex/

Every OLD string must occur exactly once when it is applied (as in the original apply scripts).
The residual differences (snapshot after replay vs. the next repository state) are split into
hunks and written to results/round1/S01/replay_{review1,review2}.json; classify_residuals.py
maps every hunk to a documented verification fix / glossary / consistency / closing edit.

Optional: --scratch-r1 DIR / --scratch-r2 DIR compare the replay with the scratch outputs of the
original harmonize runs (review1/harmonize/work/tex, review2/harmonize/dry/tex), if they still exist.

Usage: python3 code/round1/S01/replay_edits.py [--scratch-r1 DIR] [--scratch-r2 DIR]
"""
import argparse, difflib, hashlib, json, os, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
INP = os.path.join(REPO, "results/round1/S01/inputs")
OUT = os.path.join(REPO, "results/round1/S01")
FILES = ["abstract", "intro", "related", "setup", "paradox", "mechanism", "gated", "e2e",
         "conclusion", "appendix"]


def read_tree(d):
    return {f"tex/{f}.tex": open(os.path.join(d, f + ".tex")).read() for f in FILES}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def line_of(text, idx):
    return text.count("\n", 0, idx) + 1


def apply_list(base, edits):
    """Apply edits in order; return (texts, records). Each record has file, index, ids,
    count at application time, and the 1-based line span of NEW right after it was applied."""
    texts = dict(base)
    recs = []
    for k, e in enumerate(edits):
        f = e["file"]
        t = texts[f]
        c = t.count(e["old"])
        rec = {"k": k, "file": f, "ids": e["ids"], "count": c, "note": e.get("note", ""),
               "step": e.get("step")}
        if c == 1:
            i = t.index(e["old"])
            texts[f] = t[:i] + e["new"] + t[i + len(e["old"]):]
        recs.append(rec)
    return texts, recs


def locate(texts, f, new):
    """1-based line span of NEW in texts[f] if it occurs exactly once, else None."""
    t = texts[f]
    if not new.strip():
        return None
    c = t.count(new)
    if c != 1:
        return None
    i = t.index(new)
    return [line_of(t, i), line_of(t, i + max(len(new) - 1, 0))]


def hunks(a, b, f):
    sm = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False)
    al, bl = a.splitlines(), b.splitlines()
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        out.append({"file": f, "tag": tag, "old_lines": [i1 + 1, i2], "new_lines": [j1 + 1, j2],
                    "old": "\n".join(al[i1:i2]), "new": "\n".join(bl[j1:j2])})
    return out


def compare(replayed, target):
    res = []
    for f in replayed:
        if replayed[f] != target[f]:
            res += hunks(replayed[f], target[f], f)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-r1")
    ap.add_argument("--scratch-r2")
    a = ap.parse_args()

    pre1 = read_tree(os.path.join(REPO, "docs/archive/pre_review1_tex"))
    pre2 = read_tree(os.path.join(REPO, "docs/archive/pre_review2_tex"))
    cur = read_tree(os.path.join(REPO, "tex"))

    # ---------------- review1
    e1 = json.load(open(os.path.join(INP, "review1_edits.json")))
    r1, rec1 = apply_list(pre1, e1)
    for r, e in zip(rec1, e1):
        r["line_after_round1"] = locate(pre2, e["file"], e["new"])
        r["line_now"] = locate(cur, e["file"], e["new"])
    res1 = compare(r1, pre2)
    scratch1 = None
    if a.scratch_r1 and os.path.isdir(a.scratch_r1):
        s = read_tree(a.scratch_r1)
        scratch1 = {f: (s[f] == r1[f]) for f in s}
    out1 = {"edit_source": "results/round1/S01/inputs/review1_edits.json",
            "edit_source_sha256": hashlib.sha256(open(os.path.join(INP, "review1_edits.json"), "rb").read()).hexdigest(),
            "n_edits": len(e1), "n_applied_once": sum(r["count"] == 1 for r in rec1),
            "n_fail": sum(r["count"] != 1 for r in rec1),
            "base": "docs/archive/pre_review1_tex", "target": "docs/archive/pre_review2_tex",
            "replay_sha256": {f: sha(t) for f, t in r1.items()},
            "replay_equals_scratch_work_tex": scratch1,
            "records": rec1, "residual_hunks": res1}
    json.dump(out1, open(os.path.join(OUT, "replay_review1.json"), "w"), indent=1, ensure_ascii=False)

    # ---------------- review2
    by = json.load(open(os.path.join(INP, "review2_edits_by_file.json")))
    e2 = [dict(s, file=f) for f, v in by.items() for s in v]
    r2, rec2 = apply_list(pre2, e2)
    for r, e in zip(rec2, e2):
        r["line_now"] = locate(cur, e["file"], e["new"])
    res2 = compare(r2, cur)
    scratch2 = None
    if a.scratch_r2 and os.path.isdir(a.scratch_r2):
        s = read_tree(a.scratch_r2)
        scratch2 = {f: (s[f] == r2[f]) for f in s}
    out2 = {"edit_source": "results/round1/S01/inputs/review2_edits_by_file.json",
            "edit_source_sha256": hashlib.sha256(open(os.path.join(INP, "review2_edits_by_file.json"), "rb").read()).hexdigest(),
            "n_edits": len(e2), "n_applied_once": sum(r["count"] == 1 for r in rec2),
            "n_fail": sum(r["count"] != 1 for r in rec2),
            "base": "docs/archive/pre_review2_tex", "target": "tex (current)",
            "replay_sha256": {f: sha(t) for f, t in r2.items()},
            "replay_equals_scratch_dry_tex": scratch2,
            "records": rec2, "residual_hunks": res2}
    json.dump(out2, open(os.path.join(OUT, "replay_review2.json"), "w"), indent=1, ensure_ascii=False)

    print("review1: edits %d applied-once %d fail %d residual hunks %d scratch-equal %s" % (
        len(e1), out1["n_applied_once"], out1["n_fail"], len(res1), scratch1))
    print("review2: edits %d applied-once %d fail %d residual hunks %d scratch-equal %s" % (
        len(e2), out2["n_applied_once"], out2["n_fail"], len(res2), scratch2))
    return 0 if out1["n_fail"] == 0 and out2["n_fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
