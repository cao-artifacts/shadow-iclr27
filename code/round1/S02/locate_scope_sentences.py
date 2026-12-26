#!/usr/bin/env python3
"""S02: locate the scope sentences that the positioning decision confirms.

For each scope item of reviews/round1_steps.md S02 (method item 3), find the
current file:line of one or more anchor phrases in tex/ (the spec's line numbers
refer to an older "harmonize" version and must be re-checked), and record the
matched line text plus the sha256 of each tex file, so that downstream writing
steps can tell whether a confirmed sentence has since been edited.

Read-only on tex/. Writes one JSON file (default results/round1/S02/scope_sentences.json).

Usage: python3 code/round1/S02/locate_scope_sentences.py [--repo REPO] [--out OUT]
Exit code 0 if every anchor phrase is found exactly where expected (at least once),
1 otherwise.
"""
import argparse
import hashlib
import json
import os
import re
import sys

# (item id, spec reference, list of (file, anchor phrase)).
# Anchor phrases are matched on whitespace-normalised text, so a phrase may
# span a LaTeX line break; the reported line is the line where it starts.
ITEMS = [
    ("scope1_intro_evidence",
     "intro.tex:132-133 (two models, two heads per layer, key-pair cost not a speedup)",
     [("tex/intro.tex", "The evidence covers two open models, two query heads per layer at the operator level"),
      ("tex/intro.tex", "cost is a key-pair fraction of prefill attention, not a wall-clock speedup"),
      ("tex/intro.tex", "the full KV cache is kept and decoding uses exact attention")]),
    ("scope2_e2e_lookahead",
     "e2e.tex:54 (look-ahead within the block; suits chunked prefill; not strictly causal)",
     [("tex/e2e.tex", "This selector looks ahead within the block."),
      ("tex/e2e.tex", "the operator is not prefix-invariant"),
      ("tex/e2e.tex", "as in chunked prefill, but it is not a strictly causal replacement for attention"),
      ("tex/e2e.tex", "we have not tested a strictly causal multi-row selector end to end")]),
    ("scope3_abstract",
     "abstract.tex:14 (operator error and key-pair cost, not wall-clock; prefill only)",
     [("tex/abstract.tex", "which look ahead within the block"),
      ("tex/abstract.tex", "We report operator-level error and key-pair cost, not wall-clock speedups"),
      ("tex/abstract.tex", "we approximate prefill attention only: the full KV cache is kept and decoding uses exact attention")]),
    ("scope4_paradox_two_taylor",
     "paradox.tex:68 (only the two Taylor polynomials measured)",
     [("tex/paradox.tex", "These measurements concern the two Taylor polynomials above, not every separable realization.")]),
    ("scope5_le16k",
     "<=16K statements (input length bound)",
     [("tex/setup.tex", "with eight sequences of up to 16K tokens each"),
      ("tex/e2e.tex", "Each model processes 200 inputs of up to 16K"),
      ("tex/e2e.tex", "head at 16K tokens"),
      ("tex/appendix.tex", "200 prompts of up to 16K tokens per model"),
      ("tex/appendix.tex", "Per-task end-to-end performance on inputs of up to 16K tokens")]),
]

# Files in which the absence of any explicit length bound is reported (for item 5).
NO_BOUND_CHECK = ["tex/abstract.tex", "tex/intro.tex", "tex/conclusion.tex"]
BOUND_PAT = re.compile(r"16\s*K|16\{,\}384|16,384|16\\,384|128\s*K|32\s*K|64\s*K")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def locate(text, phrase):
    """Return 1-based start lines of phrase in text (whitespace-normalised)."""
    # Build normalised text with a map from normalised index to original line.
    norm_chars, line_of = [], []
    line = 1
    prev_space = False
    for ch in text:
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                line_of.append(line)
            prev_space = True
        else:
            norm_chars.append(ch)
            line_of.append(line)
            prev_space = False
        if ch == "\n":
            line += 1
    norm = "".join(norm_chars)
    target = re.sub(r"\s+", " ", phrase)
    hits, start = [], 0
    while True:
        k = norm.find(target, start)
        if k < 0:
            break
        hits.append(line_of[k])
        start = k + 1
    return hits


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--repo", default=os.path.abspath(os.path.join(here, "..", "..", "..")))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    repo = a.repo
    out = a.out or os.path.join(repo, "results", "round1", "S02", "scope_sentences.json")

    files = sorted({f for _, _, anchors in ITEMS for f, _ in anchors} | set(NO_BOUND_CHECK))
    texts = {}
    for f in files:
        with open(os.path.join(repo, f), encoding="utf-8") as fh:
            texts[f] = fh.read()

    ok = True
    items = []
    for iid, spec_ref, anchors in ITEMS:
        rows = []
        for f, phrase in anchors:
            lines = locate(texts[f], phrase)
            found = bool(lines)
            ok &= found
            src_lines = texts[f].split("\n")
            rows.append({
                "file": f,
                "phrase": phrase,
                "found": found,
                "lines": lines,
                "line_text": [src_lines[l - 1] for l in lines],
            })
        items.append({"id": iid, "spec_ref": spec_ref, "anchors": rows,
                      "all_found": all(r["found"] for r in rows)})

    no_bound = {}
    for f in NO_BOUND_CHECK:
        hits = [i + 1 for i, l in enumerate(texts[f].split("\n")) if BOUND_PAT.search(l)]
        no_bound[f] = {"lines_with_length_token": hits}

    res = {
        "step": "S02",
        "purpose": "current file:line of the scope sentences confirmed by the S02 positioning decision",
        "repo": repo,
        "tex_sha256": {f: sha256(os.path.join(repo, f)) for f in files},
        "items": items,
        "length_bound_mentions_in_front_matter": no_bound,
        "all_found": ok,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    for it in items:
        locs = "; ".join(f"{r['file']}:{','.join(map(str, r['lines'])) or 'MISSING'}" for r in it["anchors"])
        print(f"{it['id']:30s} {'OK' if it['all_found'] else 'MISSING'}  {locs}")
    for f, v in no_bound.items():
        print(f"length tokens in {f}: {v['lines_with_length_token'] or 'none'}")
    print("wrote", out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
