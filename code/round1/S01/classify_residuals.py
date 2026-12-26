"""S01 acceptance (a): every difference between a replayed DIRECT edit set and the next repository
state must be explained by a documented post-harmonize change.

stage 1: docs/archive/pre_review1_tex + review1 edits (111)  vs  docs/archive/pre_review2_tex
stage 2: docs/archive/pre_review2_tex + review2 edits (141)  vs  tex/ (the tree registered by S01;
         with --tree DIR another tree can be checked, e.g. results/round1/S01/tex_at_S01)

The comparison is whitespace-insensitive (re-wrapped lines are not changes); change runs within two
lines of each other are grouped. Each group must match exactly one entry of EXPLAIN below (the
entry's `match` string must occur in the group's new text, or in its old text when `side` is
"old"). Categories:
  verify-fix   verification fix listed in reviews/round1_dispositions.md (3.2 for round 1, 4.4 for
               review2, numbered there)
  glossary     glossary follow-up listed in round1_dispositions.md 3.2
  consistency  per-file read-through edit listed in the "一致性" rows of round1_dispositions.md 4.2
               (or described inside the numbered row given in `source`)
  closing      closing DIRECT edit of 2026-09-25 listed in reviews/round1.md 3.3 and
               docs/provenance/modifications.md sec. 3 ("收尾")
  s01-found    wording or cross-reference change that no document listed; registered by S01
               (no number and no claim changes; see `source` for what it is)
Writes results/round1/S01/residuals.json; exit 1 if any group is unexplained or any entry unused.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s01lib import REPO, OUT, read_tree, load_edits, token_changes, group_changes

D = "reviews/round1_dispositions.md"
EXPLAIN = [
    # ---------------- stage 1 (review1 harmonize -> tex after round 1)
    dict(stage=1, file="intro", match="determined", cat="verify-fix",
         source=D + " 3.2 intro [6]: verification fix 'largely spanned by' -> 'largely determined by' (line 116)"),
    dict(stage=1, file="intro", match="carried", cat="glossary",
         source=D + " 3.2 intro [6]: follow-up 'shadow cast by' -> 'carried by ... rather than being a diffuse property'"),
    dict(stage=1, file="mechanism", match="position, under the experimental scope", side="old", cat="s01-found",
         source="not listed in " + D + " 3; the scope paragraph (mechanism [20]) already cites "
                "\\cref{sec:setup} two lines earlier, and the duplicate clause 'under the experimental "
                "scope of \\cref{sec:setup}' was dropped; wording only"),
    dict(stage=1, file="gated", match="narrows the gap", cat="verify-fix",
         source=D + " 3.2 gated [6]: verification fix, line 40 'comes close to' -> 'narrows the gap to'"),
    dict(stage=1, file="gated", match="separate it from", cat="verify-fix",
         source=D + " 3.2 gated [6]: verification fix, line 55 '... separate it from that reference'"),
    dict(stage=1, file="conclusion", match="and a larger budget", side="old", cat="verify-fix",
         source=D + " 3.2 conclusion [2]: verification fix, deleted 'and a larger budget than at the operator level'"),
    dict(stage=1, file="appendix", match="numbers,", cat="verify-fix",
         source=D + " 3.2 appendix, verification fix: A.5 Centering '$d_v+1$ scalars' -> 'numbers'"),
    dict(stage=1, file="appendix", match="N/128, N/64, N/16", cat="glossary",
         source=D + " 3.2 appendix, glossary append: App E caption (b) m in {N/128, ...}"),
    # ---------------- stage 2 (review2 harmonize -> current tex)
    dict(stage=2, file="intro", match="degree.", cat="consistency",
         source=D + " 4.2 intro 4: figure caption 'polynomial order' -> 'polynomial degree'"),
    dict(stage=2, file="intro", match="exact-exponential", cat="consistency",
         source=D + " 4.2 intro 8: restricted basis 'gives almost the same exact-exponential diagnostic error'"),
    dict(stage=2, file="intro", match="uses exact attention.", cat="verify-fix",
         source=D + " 4.4 fix 1: intro scope sentence 'the full KV cache is kept and decoding uses exact attention'"),
    dict(stage=2, file="related", match="Replacing that remainder by", cat="verify-fix",
         source=D + " 4.4 fix 2: related Scatterbrain paragraph, evidence is the P2 remainder (.0228/.0290)"),
    dict(stage=2, file="setup", match="keys, at most 16352,", cat="consistency",
         source=D + " 4.2 setup 一致性: window sentence states N (at most 16352) and d = 128"),
    dict(stage=2, file="setup", match="averaging). On", cat="s01-found",
         source="not listed in " + D + " 4; setup e2e-error sentence (setup 3): 'against a bf16 SDPA "
                "reference' and the long sentence split in two; wording only"),
    dict(stage=2, file="setup", match="\\emph{low-rank structure}", cat="verify-fix",
         source=D + " 4.4 fix 4 ('low-rank structure'); 'describe the spectrum of the local $J$ of a "
                "block' and '$\\beta = 1$' in the Vandermonde example are described in 4.2 setup 5"),
    dict(stage=2, file="setup", match="of $m$ history keys", cat="consistency",
         source=D + " 4.2 setup 一致性: cost paragraph 'the exact set of $m$ history keys'"),
    dict(stage=2, file="paradox", match="most", cat="consistency",
         source=D + " 4.2 paradox 一致性: 'erases nearly all of it' -> 'erases most of it'"),
    dict(stage=2, file="paradox", match="design choice of replacing", cat="verify-fix",
         source=D + " 4.4 fix 6: 'inherited design choice of replacing the kernel by one surrogate on every key at once'"),
    dict(stage=2, file="mechanism", match="an exact-exponential reference on", cat="consistency",
         source=D + " 4.2 mechanism 一致性: opening sentence rewritten in gap wording"),
    dict(stage=2, file="mechanism", match="comes from", cat="consistency",
         source=D + " 4.2 mechanism 一致性: 'how much of the energy in the leading directions comes from these keys'"),
    dict(stage=2, file="mechanism", match="These terms are low-rank as kernel matrices", cat="verify-fix",
         source=D + " 4.4 fix 3: 5.2 last sentence separates kernel-matrix low rank from the local tilted few directions"),
    dict(stage=2, file="mechanism", match="serves", cat="consistency",
         source=D + " 4.2 mechanism 一致性: 5.3 opening 'how well its key selection serves the queries further into the block'"),
    dict(stage=2, file="mechanism", match="(\\cref{tab:app_decay})", cat="s01-found",
         source="not listed in " + D + " 4; mechanism 5.3 (edit r2:mechanism[9]): pointer to "
                "tab:app_decay added after the row-128-255 sentence; cross-reference only"),
    dict(stage=2, file="mechanism", match="need the projected interaction of every query", cat="verify-fix",
         source=D + " 4.4 fix 5 (Codex 2.1): 'they require full QK evaluation' removed"),
    dict(stage=2, file="gated", match="at the same exact-set size $m$,", cat="s01-found",
         source="not listed in " + D + " 4; edit r2:gated[3] qualifier 'at the same exact-set size $m$' "
                "moved to the head of the first reading; word order only"),
    dict(stage=2, file="e2e", match="narrows", cat="closing",
         source="reviews/round1.md 3.3 closing edits: e2e VT sentence (no difference on Llama, +5 points on Qwen)"),
    dict(stage=2, file="conclusion", match="much", cat="closing",
         source="reviews/round1.md 3.3 closing edits: conclusion 'most of the energy' -> 'much of the energy'"),
    dict(stage=2, file="appendix", match="Our code diagonalizes", cat="closing",
         source="reviews/round1.md 3.3 (a): App A beta-scale sentence (round1_steps.md S01 review2 method 5)"),
    dict(stage=2, file="appendix", match="The twelve features of", cat="consistency",
         source=D + " 4.2 appendix 一致性 (Q1 sentence: twelve features without the true $A_i$) + 4.4 fix 8 "
                "('either mass' -> $\\pi_i$ or $\\pi_i^{hist}$)"),
    dict(stage=2, file="appendix", match="As in \\cref{sec:mechanism}, this is a correlation", cat="consistency",
         source=D + " 4.2 appendix 一致性: App C last sentence descriptive, sources of the correlation not separated"),
    dict(stage=2, file="appendix", match="so that query $q_i$ is row $i-1$,", cat="consistency",
         source=D + " 4.2 appendix 一致性: App D 'so that query $q_i$ is row $i-1$'"),
    dict(stage=2, file="appendix", match="This estimate", cat="consistency",
         source=D + " 4.2 appendix 一致性: App E 'This estimate correlates'"),
    dict(stage=2, file="appendix", match="so the expansion holds for small", cat="consistency",
         source=D + " 4.2 appendix 一致性: App E '$A_i(\\lambda)$ is analytic in $\\lambda$, so the expansion holds for small $\\lambda$'"),
    dict(stage=2, file="appendix", match="is the same to three decimals as", cat="consistency",
         source=D + " 4.2 appendix 一致性: App F '.063 equals that of the 34' -> 'is the same to three decimals as' (.0626/.0634)"),
    dict(stage=2, file="appendix", match="of the listed products", cat="closing",
         source="4.4 fix 7 ('Total MACs of the listed products for the block') + reviews/round1.md 3.3 (d): "
                "'Total' removed (round1_steps.md S01 review2 method 6, first option)"),
    dict(stage=2, file="appendix", match="$32(d + d_v + 1)$ MACs per block", cat="verify-fix",
         source=D + " 4.4 fix 7 (Codex 2.3): the two counts also differ by $32(d+d_v+1)$ per-block MACs"),
    dict(stage=2, file="appendix", match="The extra Qwen record is its 2WikiMQA item 17", cat="verify-fix",
         source=D + " 4.4 fix 9 (LongBench overlap wording per meta_lb.json) + 4.2 appendix 一致性 (overlap sentence split)"),
    dict(stage=2, file="appendix", match="The 120 synthetic end-to-end inputs", cat="closing",
         source="reviews/round1.md 3.3 (b) App H block length $L$ with pointer to App D, (c) e2e input-length "
                "disclosure, and 4.2 appendix 一致性 ('the late window' -> 'the window at the end of the sequence')"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.join(REPO, "tex"),
                    help="tree compared at stage 2 (default: tex/)")
    ap.add_argument("--out", default=os.path.join(OUT, "residuals.json"))
    a = ap.parse_args()
    pre1 = read_tree(os.path.join(REPO, "docs/archive/pre_review1_tex"))
    pre2 = read_tree(os.path.join(REPO, "docs/archive/pre_review2_tex"))
    cur = read_tree(a.tree)

    def replay(base, E):
        t = dict(base)
        for e in E:
            c = t[e["file"]].count(e["old"])
            if c != 1:
                raise SystemExit("edit %s: old occurs %d times" % (e["label"], c))
            t[e["file"]] = t[e["file"]].replace(e["old"], e["new"])
        return t

    stages = {1: (replay(pre1, load_edits("review1")), pre2), 2: (replay(pre2, load_edits("review2")), cur)}
    used = [0] * len(EXPLAIN)
    groups, unexplained = [], 0
    for st, (A, B) in stages.items():
        for f in A:
            fn = f.split("/")[1][:-4]
            for g in group_changes(token_changes(A[f], B[f])):
                hits = [i for i, x in enumerate(EXPLAIN) if x["stage"] == st and x["file"] == fn and
                        x["match"] in (g["old"] if x.get("side") == "old" else g["new"])]
                g.update(stage=st, file=f)
                if len(hits) == 1:
                    used[hits[0]] += 1
                    g.update(category=EXPLAIN[hits[0]]["cat"], source=EXPLAIN[hits[0]]["source"])
                else:
                    unexplained += 1
                    g.update(category="UNEXPLAINED" if not hits else "AMBIGUOUS", source="")
                groups.append(g)
    unused = [EXPLAIN[i]["match"] for i, u in enumerate(used) if u == 0]
    summary = {}
    for g in groups:
        k = "stage%d.%s" % (g["stage"], g["category"])
        summary[k] = summary.get(k, 0) + 1
    res = {"tree_stage2": os.path.relpath(a.tree, REPO), "n_groups": len(groups),
           "n_unexplained": unexplained, "unused_entries": unused, "by_category": summary,
           "groups": groups}
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("groups", len(groups), "unexplained", unexplained, "unused entries", len(unused), summary)
    return 0 if unexplained == 0 and not unused else 1


if __name__ == "__main__":
    sys.exit(main())
