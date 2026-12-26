"""S70: source data of tab:app_related (appendix section app:related_table).

External rows: cells condensed from S06's 8-column comparison (results/round1/S06/comparison_table.json,
which S06 filled from the full text of the arXiv version named per row).  Every external cell ends
with a source tag "[vN <pieces>]"; build_related_table.py checks that N is the version S06 read and
that every comma-separated piece of the tag occurs in S06's source string for the same cell.

Our rows: cells written from code/anchor/anchor_gate.py (the file that produced results/e2e_r2); every
cell ends with a tag "[l.~a--b, ...]" of anchor_gate.py lines (plus paper refs), and CODE_REFS lists,
for every line range used, substrings that must occur in that range (checked by the builder, so the
tags cannot drift silently).

All cell strings are LaTeX.  Column ids follow S06 / review2 D.14.2:
C1 selector, C2 aggregation over the query axis, C3 numerator of the keys not selected,
C4 normalizer, C5 center and order of the approximation of the rest, C6 stage and rebuild/eviction,
C7 strict causality, C8 extra state.  COST is filled for our rows only (S64 adds the others).
"""

COLUMNS = [
    ("C1", "Selector: which queries score the keys"),
    ("C2", "Aggregation over the query axis"),
    ("C3", "Keys not selected: kept in the numerator? (statistic)"),
    ("C4", "Normalizer: kept, in the same softmax?"),
    ("C5", "Approximation of the rest: center and order"),
    ("C6", "Stage; rebuilt or evicted"),
    ("C7", "Strictly causal?"),
    ("C8", "Extra state"),
]

# tex headers (two parts of the table)
HEAD_A = ["Method", "C1 Selector", "C2 Aggregation over queries",
          "C3 Keys not selected in the numerator", "C4 Normalizer"]
HEAD_B = ["Method", "C5 Center and order of the rest", "C6 Stage; rebuild or eviction",
          "C7 Strictly causal", "C8 Extra state", "Cost"]

# ----------------------------------------------------------------------------- our rows
AG = "code/anchor/anchor_gate.py"
RUN = "code/anchor/fd_anchor_run.py"

# (file, first line, last line) -> substrings that must all occur in that range
CODE_REFS = {
    (AG, 62, 62): ['"block": 32'],
    (AG, 71, 71): ['"anchors": [0]', "余项倾斜始终用块首"],
    (AG, 101, 105): ["def _m_for_frac", "clamp(m, min=1)", "minimum(starts)"],
    (AG, 142, 155): ["起点 0 的块", "_dense_block(q[:, :L0]", "末尾不足 block 的块", "_dense_block(q[:, s_t:]"],
    (AG, 173, 182): ["qa = qb[:, :, 0, :]", "hist_ok = colj.unsqueeze(0) < starts.unsqueeze(1)",
                     "A = torch.bmm(qa, kk.transpose(1, 2)) * scale", "p = A.sub_(lse.unsqueeze(-1)).exp_()"],
    (AG, 176, 176): ["块首 anchor 给余项倾斜；多 anchor 只用于选精算集合"],
    (AG, 184, 199): ['anchors = [int(a) for a in (cfg.get("anchors") or [0])]',
                     "Aa = torch.bmm(qb[:, :, a, :].contiguous(), kk.transpose(1, 2)) * scale",
                     "Aa.masked_fill_(~hist_ok.unsqueeze(0), ninf)", "pa = torch.softmax(Aa, dim=-1)",
                     "score = torch.maximum(score, pa)"],
    (AG, 187, 198): ["score = p", "score = torch.maximum(score, pa)"],
    (AG, 208, 208): ["torch.sort(score, dim=-1, descending=True)"],
    (AG, 209, 209): ["csum = p.gather(-1, sidx).cumsum(dim=-1)"],
    (AG, 209, 216): ["csum = p.gather", "KV = torch.cat([kk, vv", "tot = torch.bmm(p, KV)"],
    (AG, 216, 218): ["tot = torch.bmm(p, KV)", "kbar = tot[..., :d]",
                     'c_i = torch.einsum("hbld,hbd->hbl", dq, kbar) * scale'],
    (AG, 217, 217): ["kbar = tot[..., :d]"],
    (AG, 232, 236): ["def sums_at(m):", "mask = rank < mm.unsqueeze(-1)", "tot - torch.bmm(p * mask, KV)"],
    (AG, 235, 235): ["mask = rank < mm.unsqueeze(-1).to(torch.int32)"],
    (AG, 294, 296): ["mu_out = torch.where((T_sel > 0).unsqueeze(-1)", "s_out_sel[..., d:2 * d] / Tc.unsqueeze(-1)"],
    (AG, 294, 297): ["mu_out = torch.where", "logS0 = lse + torch.log(T_sel)"],
    (AG, 297, 297): ["logS0 = lse + torch.log(T_sel)"],
    (AG, 346, 347): ["lC = torch.bmm(qg, kb_f[g].transpose(1, 2)) * scale", "lC.masked_fill_(~tri, ninf)"],
    (AG, 346, 357): ["lC.masked_fill_(~tri, ninf)", "lR = (logS0_f[g].unsqueeze(1) + c_f[g]).unsqueeze(-1)",
                     "logits = torch.cat([lH, lC, lR], dim=-1)",
                     "ob[g] = torch.bmm(w, vals) / w.sum(dim=-1, keepdim=True)"],
    (AG, 432, 434): ['if Nq == 1 or CONFIG["mode"] == "sdpa"', "sdpa_attention_forward"],
    (AG, 447, 449): ["if rep > 1:", "kf = kf.repeat_interleave(rep, dim=0)", "vf = vf.repeat_interleave(rep, dim=0)"],
    (RUN, 81, 81): ["ANCHOR_SETS = {1: [0], 2: [0, 31], 4: [0, 10, 21, 31]"],
}


def _l(*ranges):
    """[l.~a--b, c] tag text for anchor_gate.py line ranges."""
    parts = []
    for a, b in ranges:
        parts.append(f"{a}--{b}" if b != a else f"{a}")
    return "l.~" + ", ".join(parts)


OURS = [
    {
        "id": "ours_a1",
        "method_tex": r"Ours, 1 anchor (block-first row)",
        "arm": "fixed_mean_1/4",
        "cells": {
            "C1": (r"Block-first query $\anchor$ of each 32-query block; its exact softmax row $p_a$ over "
                   r"the history $j<s_b$, per query head",
                   [(AG, 173, 182), (AG, 447, 449)], []),
            "C2": (r"One row: the top $m$ keys of $p_a$, $m=\max(1,\mathrm{round}(f s_b))$",
                   [(AG, 101, 105), (AG, 208, 208), (AG, 235, 235)], [r"\cref{app:protocol}"]),
            "C3": (r"Yes: $S_1=\sum_{j\notin\Hset}e^{s_a(j)}v_j$ and $S_0$, tilted by $\anchor$; value $S_1/S_0$",
                   [(AG, 209, 216), (AG, 232, 236), (AG, 294, 296)], [r"\cref{eq:remainder}"]),
            "C4": (r"Yes: one extra key with logit $\log S_0+c_i$ in the same softmax as \Hset{} and the "
                   r"in-block causal keys",
                   [(AG, 297, 297), (AG, 346, 357)], [r"\cref{sec:gated}"]),
            "C5": (r"Center $\anchor$; value and mass at zero order, mass rescaled per query by $e^{c_i}$, "
                   r"$c_i=\beta(q_i-\anchor)^\top\bar k$ with the full-history tilted mean $\bar k$",
                   [(AG, 216, 218)], [r"\cref{app:bounds}"]),
            "C6": (r"Prefill only; rebuilt for every 32-query block; full KV cache kept, decoding exact; "
                   r"first and final partial block dense",
                   [(AG, 62, 62), (AG, 142, 155), (AG, 432, 434)], [r"\cref{app:protocol}"]),
            "C7": (r"Yes: each row uses $\anchor$, the history $j<s_b$ and the in-block keys up to itself",
                   [(AG, 173, 182), (AG, 346, 347)], [r"\cref{sec:e2e}"]),
            "C8": (r"Per block and query head: $\bar k$, $S_1/S_0$, $\log S_0$ ($d+d_v+1=257$ numbers) "
                   r"and $m$ key indices",
                   [(AG, 217, 217), (AG, 294, 297), (AG, 447, 449)], [r"\cref{sec:gated}"]),
        },
    },
    {
        "id": "ours_a4",
        "method_tex": r"Ours, 4 anchors",
        "arm": "fixed_mean_1/4@a4",
        "cells": {
            "C1": (r"Queries at block positions 0, 10, 21, 31; exact softmax rows over the history $j<s_b$, "
                   r"per query head",
                   [(AG, 184, 199), (RUN, 81, 81)], [r"\cref{sec:e2e}"]),
            "C2": (r"Max over the four rows' own softmax probabilities per key, then the top $m$",
                   [(AG, 187, 198), (AG, 208, 208), (AG, 235, 235)], [r"\cref{sec:e2e}"]),
            "C3": (r"As 1 anchor; the tilt uses row 0 only",
                   [(AG, 71, 71), (AG, 209, 209), (AG, 294, 296)], []),
            "C4": (r"As 1 anchor", [(AG, 297, 297), (AG, 346, 357)], []),
            "C5": (r"As 1 anchor; rows 10, 21 and 31 only select",
                   [(AG, 71, 71), (AG, 176, 176), (AG, 216, 218)], []),
            "C6": (r"As 1 anchor", [(AG, 62, 62), (AG, 142, 155), (AG, 432, 434)], []),
            "C7": (r"No, in-block look-ahead: rows 1--30 use a set chosen with later queries, "
                   r"so the operator is not prefix-invariant",
                   [(AG, 184, 199)], [r"\cref{sec:e2e}"]),
            "C8": (r"As 1 anchor", [(AG, 217, 217), (AG, 294, 297), (AG, 447, 449)], []),
        },
    },
]

# ----------------------------------------------------------------------------- external rows
# group: prefill | decode | fullseq ; order = order in the table
EXTERNAL = [
    {
        "method": "QuoKA", "bib_key": "quoka2026", "arxiv": "2602.08722", "version": "v1", "group": "prefill",
        "cells": {
            "C1": (r"Per prefill chunk (128 queries), the 16 queries least cosine-similar to the chunk's mean "
                   r"query; keys scored by cosine similarity to them", r"\S3.1--3.2, Alg.~1"),
            "C2": (r"Max over the kept queries, mean over the query heads of a KV group; top $B_{SA}$ keys "
                   r"per KV head", r"\S3.3, Alg.~1"),
            "C3": (r"No: keys not selected are not used for the chunk", r"\S3.4, App.~A Alg.~2"),
            "C4": (r"No: softmax over the selected keys and the chunk's own keys", r"\S2.4, App.~A Alg.~2"),
            "C5": (r"None (no remainder)", r"\S3"),
            "C6": (r"Chunked prefill; key set rebuilt for every chunk; full KV cache kept; also used in "
                   r"decoding", r"\S3.4, \S4.4"),
            "C7": (r"Masks causal; a chunk's set depends on all its queries (in-chunk look-ahead)",
                   r"App.~A Alg.~2"),
            "C8": (r"None across chunks; per-chunk selection memory $O(n_{KV}N_Q T)$", r"App.~C"),
        },
    },
    {
        "method": "FlexPrefill", "bib_key": "lai2025flexprefill", "arxiv": "2502.20766", "version": "v1",
        "group": "prefill",
        "cells": {
            "C1": (r"The last 128 prompt queries; per head a query-aware or a vertical-slash pattern, chosen "
                   r"by a divergence test", r"\S3, \S4.1"),
            "C2": (r"Their softmax summed along vertical and slash lines, or pooled query blocks; smallest set "
                   r"reaching cumulative mass $\gamma$", r"\S3 Algs.~3--4, \S4.1"),
            "C3": (r"No: entries outside the index set are masked", r"\S2"),
            "C4": (r"No: softmax over the selected entries only", r"\S2"),
            "C5": (r"None (no remainder)", r"\S3"),
            "C6": (r"Prefill only; pattern and budget chosen online per input and head; decoding dense",
                   r"\S3, \S4.1"),
            "C7": (r"Masks causal; indices estimated from the last 128 prompt queries (look-ahead to the "
                   r"prompt end)", r"\S3, \S4.1"),
            "C8": (r"No persistent state", r"\S3, \S4.1"),
        },
    },
    {
        "method": "MInference", "bib_key": "jiang2024minference", "arxiv": "2407.02490", "version": "v2",
        "group": "prefill",
        "cells": {
            "C1": (r"Offline search assigns each head a pattern; online, vertical-slash heads use the last 64 "
                   r"queries, block-sparse heads pooled 64-query blocks", r"\S3.2, Algs.~1--3"),
            "C2": (r"Softmax of the last 64 queries summed along vertical and slash lines; mean pooling for "
                   r"block-sparse heads", r"\S3.2"),
            "C3": (r"No: masked", r"\S3.1"),
            "C4": (r"No: softmax over the sparse index set only", r"\S3.1"),
            "C5": (r"None (no remainder)", r"\S3"),
            "C6": (r"Prefill only; offline pattern search, online index build per input",
                   r"\S3.2, App.~C.2"),
            "C7": (r"Masks causal; vertical-slash indices from the last 64 prompt queries (look-ahead)",
                   r"\S3.2 Alg.~2"),
            "C8": (r"A pattern configuration per head", r"\S3.2, App.~C.2"),
        },
    },
    {
        "method": "SnapKV", "bib_key": "li2024snapkv", "arxiv": "2404.14469", "version": "v2", "group": "decode",
        "cells": {
            "C1": (r"The last $L_{obs}$ prompt queries (32 in the LongBench runs) vote over the prefix",
                   r"\S4, \S5.3"),
            "C2": (r"Sum of their softmax weights per head, 1-D max pooling (kernel 7), top $k$ per head",
                   r"\S4.1, \S4.3, \S5.3"),
            "C3": (r"No: prefix entries not selected are evicted", r"\S4.1, Listing~1"),
            "C4": (r"No: decoding attends to the compressed cache only", r"\S4.1"),
            "C5": (r"None (no remainder)", r"\S4"),
            "C6": (r"Prefill exact; one-shot compression of the prompt cache for all decoding steps", r"\S4"),
            "C7": (r"Yes for decoding: the window precedes every decoding query", r"\S4"),
            "C8": (r"$k+L_{obs}$ cached entries per head", r"\S4, Listing~1"),
        },
    },
    {
        "method": "MomentKV", "bib_key": "momentkv2026", "arxiv": "2606.01563", "version": "v1", "group": "decode",
        "cells": {
            "C1": (r"Kept set from SnapKV's prefill protocol; in decoding, the entry with the smallest moment "
                   r"residual is evicted", r"\S5.1, \S4.2, Alg.~1"),
            "C2": (r"Window sum at prefill; the current query in decoding", r"\S5.1, Alg.~1"),
            "C3": (r"Yes: count, key sum, value sum and value-key outer-product sum of the evicted entries",
                   r"\S4.1"),
            "C4": (r"Yes: the evicted set enters as one pseudo-entry of mass $n_e e^{\beta q^\top\bar k}$",
                   r"\S4.2"),
            "C5": (r"Center: unweighted mean evicted key $\bar k$; value first order, mass zeroth order",
                   r"\S4.1--4.2, App.~A--B"),
            "C6": (r"Decoding-time eviction; statistics accumulate over evictions, never rebuilt",
                   r"\S2, \S4.1, Alg.~1"),
            "C7": (r"Yes (decoding)", r"\S2"),
            "C8": (r"$O(d^2)$ per head: a count, two $d$-vectors and a $d\times d$ matrix",
                   r"\S4.1, App.~C.1"),
        },
    },
    {
        "method": "ResKV", "bib_key": "reskv2026", "arxiv": "2607.29591", "version": "v1", "group": "decode",
        "cells": {
            "C1": (r"Protected recent window plus the top tokens by the base method's score (SnapKV or AdaKV) "
                   r"on an observation window", r"\S5.2, App.~B.3, Alg.~3"),
            "C2": (r"Inherited from the base method; not stated further", r"\S5.2, Alg.~3"),
            "C3": (r"Yes: $r$ entries, each the mean key, mean value and count of a $k$-means cluster of the "
                   r"evicted keys", r"\S5.3, App.~B.3"),
            "C4": (r"Yes: the entries join the same softmax with logit "
                   r"$\beta q^\top\bar k_c+\log c_c+\log g(q)$", r"\S5.4"),
            "C5": (r"Center: each unweighted cluster centroid; zeroth order in the within-cluster logit "
                   r"deviation", r"\S5.3, App.~A.2"),
            "C6": (r"Decoding; built once after prefill per layer and KV head", r"\S5.5, App.~B.3, Alg.~3"),
            "C7": (r"Yes (decoding)", r"\S3.1"),
            "C8": (r"$r$ of the $b$ cache slots hold residual entries", r"\S5.1, \S5.5, App.~B.3"),
        },
    },
    {
        "method": "COBS", "bib_key": "cobs2026", "arxiv": "2607.09052", "version": "v1", "group": "decode",
        "cells": {
            "C1": (r"No representative query: each decoding query scores every cached key block by "
                   r"$q^\top\bar k_b+\tfrac12 q^\top\Sigma_b q$", r"\S5.2--5.5"),
            "C2": (r"Block masses summed over the $G$ query heads of a KV group; one block set per KV head",
                   r"\S3.4, \S5.2"),
            "C3": (r"Not in the selection branch (top 16 blocks read exactly); a separate compression branch "
                   r"attends to mean-pooled blocks", r"\S2, \S5.2, \S7.1"),
            "C4": (r"No single softmax: selection, compression and window branches are gated and summed",
                   r"\S2"),
            "C5": (r"A selection score, not a remainder: block-key cumulant expansion at $q=0$ to second "
                   r"order; a calibrated center $q_0$ scores lower", r"\S4, \S5.2, \S7.7"),
            "C6": (r"Decoding; block descriptors computed once per filled block and cached; no eviction",
                   r"\S2, \S5.6"),
            "C7": (r"Yes (NSA decoder)", r"\S2"),
            "C8": (r"Per key block: mean key and $r=4$ covariance factors in a query subspace",
                   r"\S5.3--5.6"),
        },
    },
    {
        "method": "MuSe", "bib_key": "muse2025", "arxiv": "2509.10406", "version": "v4", "group": "fullseq",
        "cells": {
            "C1": (r"Queries and keys $k$-means clustered per head over the whole sequence; per query, top key "
                   r"clusters, then top spatial blocks, computed exactly", r"\S3, \S3.2"),
            "C2": (r"None for selection (per query); summaries tilted by the query-cluster centroid",
                   r"\S3.1--3.2"),
            "C3": (r"Yes: every other (cluster, block) pair as a value centroid tilted by the query-cluster "
                   r"centroid, with a log-mass", r"\S3.1"),
            "C4": (r"Yes: summaries and exact parts merged by logsumexp into one normalization", r"\S3.3"),
            "C5": (r"Center: query-cluster centroid (exponential tilt); value zeroth order, log-mass first "
                   r"order; a first-order value term is derived, not used in the main runs",
                   r"\S3.2, App.~B"),
            "C6": (r"Pretraining and drop-in use; clusters and summaries recomputed in every forward pass",
                   r"Abstract, \S3"),
            "C7": (r"Causal at spatial-block granularity; clustering sees the whole sequence", r"\S3, \S3.1"),
            "C8": (r"Key, value and log-mass summaries per cluster pair and spatial block", r"\S3, \S3.1"),
        },
    },
    {
        "method": "ClusterAttention", "bib_key": "clusterattention2026", "arxiv": "2608.26965", "version": "v1",
        "group": "fullseq", "note_tex": "bidirectional",
        "cells": {
            "C1": (r"Query clusters of 64 from recursive PCA splitting; each ranks 128 key clusters by "
                   r"centroid dot product", r"\S3.1--3.3"),
            "C2": (r"Query-cluster centroid (mean query)", r"\S3.3"),
            "C3": (r"Yes: each key cluster not selected, through its key centroid, value centroid and size",
                   r"\S1.2, App.~A"),
            "C4": (r"Yes: in the same numerator and denominator", r"App.~A, \S3.1"),
            "C5": (r"Center: unweighted key-cluster centroids; zeroth order; exact error as a Jensen plus a "
                   r"covariance term", r"\S1.2, App.~A"),
            "C6": (r"One forward pass of bidirectional attention; clustering redone per head and pass",
                   r"Abstract, \S3.1"),
            "C7": (r"No: bidirectional attention only", r"Abstract, \S1.1"),
            "C8": (r"No persistent state", r"\S3.2--3.3"),
        },
    },
]

# Supplementary rows (S05 X04, R12): read by S06, but their bib keys do not exist yet; emitted only with
# --with-supplementary (the builder asserts that the keys are in bib/references.bib).
SUPPLEMENTARY = [
    {
        "method": "Clustered attention", "bib_key": "vyas2020clustered", "arxiv": "2007.04825", "version": "v2",
        "group": "fullseq", "note_tex": "bidirectional encoders",
        "cells": {
            "C1": (r"Queries clustered per head (hashing, then $K$-means); each centroid attends to all keys; "
                   r"top $k$ keys per cluster from the centroid's attention", r"\S3.2--3.3"),
            "C2": (r"Mean query of the cluster (centroid)", r"\S3.2"),
            "C3": (r"Yes: keys outside the top $k$ keep the centroid's weights and their own values",
                   r"\S3.3"),
            "C4": (r"Partly: the split between the top $k$ and the rest is fixed at the centroid's mass",
                   r"\S3.3"),
            "C5": (r"Center: query-cluster centroid; remainder weights taken from the centroid (zeroth order "
                   r"in the query offset)", r"\S3.2--3.3"),
            "C6": (r"Full-sequence forward of encoders; clusters recomputed per forward, head and layer",
                   r"\S3.2, \S4"),
            "C7": (r"Causal masking not stated; experiments on bidirectional encoders", r"\S4"),
            "C8": (r"$C$ centroids per head", r"\S3.2--3.3"),
        },
    },
    {
        "method": "Multipole attention", "bib_key": "hooper2025multipole", "arxiv": "2506.13059", "version": "v2",
        "group": "decode",
        "cells": {
            "C1": (r"No representative query: each decoding query scores $k$-means key-cluster centroids and "
                   r"keeps the top clusters up to a token budget", r"\S3.1, \S5.1"),
            "C2": (r"Estimated attention averaged over the query heads of a KV head", r"\S3.1"),
            "C3": (r"Yes: each cluster not kept contributes its count times the centroid term", r"\S3.2"),
            "C4": (r"Yes: merged with the exact attention of the kept clusters", r"\S3.2, \S4"),
            "C5": (r"Center: unweighted key-cluster centroids; zeroth order", r"\S3.2, \S3.4"),
            "C6": (r"Decoding only; online $k$-means, clusters updated every 128 decoding steps",
                   r"\S3.3, \S5.1, \S7"),
            "C7": (r"Yes (decoding)", r"\S3.3, \S7"),
            "C8": (r"Key and value centroids with counts per cluster", r"\S4, \S5.1"),
        },
    },
]

GROUP_TITLES = {
    "prefill": "Prefill key selection",
    "decode": "Decoding-time cache compression or block selection",
    "fullseq": "Full-sequence clustered attention",
}

# ----------------------------------------------------------------------------- special-case rule (spec 4)
# For each external method: can a parameter setting of that method reproduce one of our two rows in all of
# C1-C4?  Written from the S06 cells; the builder copies it into the JSON and fails if a method is missing.
SPECIAL_CASE = {
    "QuoKA": ("no", "C3/C4: keys not selected are dropped, so no setting yields a remainder in the softmax; "
                    "C1: representative queries are the least cosine-similar to the chunk mean, scored by "
                    "cosine, not the block-first row's softmax."),
    "FlexPrefill": ("no", "C3/C4: masked, no remainder; C1: last 128 prompt queries, pattern-based."),
    "MInference": ("no", "C3/C4: masked, no remainder; C1: offline pattern plus last 64 queries."),
    "SnapKV": ("no", "C3/C4: evicted, no remainder; C1: prompt-end observation window."),
    "MomentKV": ("no", "C3: count-weighted (untilted) sums of evicted entries, no setting tilts them toward a "
                       "query; C1: SnapKV protocol and decode-time eviction, not a block's own rows."),
    "ResKV": ("no", "C3: unweighted cluster means (r = 1 gives one untilted entry, not the tilted S_1/S_0); "
                    "C1: base eviction score on an observation window."),
    "COBS": ("no", "C3/C4: blocks not selected leave the selection branch; separate gated branches, no "
                   "single softmax."),
    "MuSe": ("no", "C3/C4 have the form of our remainder for one key cluster tilted toward a reference query "
                   "(v4 sec. 3.1: tilted k, v and log-mass per query-cluster/key-cluster pair), except that the "
                   "log-mass term is centered at the cluster's own tilted mean (our k_bar_O variant), whereas "
                   "our rows use the full-history tilted mean k_bar; C1/C2 choose exact keys per query from "
                   "k-means key clusters, not one block-shared set from anchor rows; the query-cluster "
                   "centroid is a mean, not the block-first query."),
    "ClusterAttention": ("no", "C3: unweighted key-cluster centroids (no tilt); C1: PCA query clusters; "
                               "bidirectional (C7)."),
    "Clustered attention": ("no", "C4: the split between the top k and the rest is fixed at the centroid's "
                                  "mass, whereas our remainder weight is normalized per query against that "
                                  "query's exact logits; C1: centroid is a cluster mean."),
    "Multipole attention": ("no", "C1: per-query cluster selection at decoding; C3: untilted centroids."),
}

# ----------------------------------------------------------------------------- per-column precedent map
# Which external rows share our choice in each column (the claim of the Positioning pointer sentence).
PRECEDENTS = {
    "C1": (["QuoKA", "FlexPrefill", "MInference", "SnapKV"],
           "a few representative queries choose the keys for a group of queries (QuoKA: per prefill chunk)"),
    "C2": (["QuoKA"], "maximum over the representative queries' scores"),
    "C3": (["MomentKV", "ResKV", "MuSe", "ClusterAttention"],
           "keys not selected kept through summary statistics; tilted toward a reference query in MuSe"),
    "C4": (["MomentKV", "ResKV", "MuSe", "ClusterAttention"], "summary in the same normalization"),
    "C5": (["MuSe", "ResKV", "ClusterAttention"],
           "zeroth-order summary; MuSe centers it by an exponential tilt toward a reference query"),
    "C6": (["QuoKA", "FlexPrefill", "MInference"],
           "prefill-only selection rebuilt per chunk/input with the full KV cache kept (QuoKA per chunk)"),
    "C7": (["QuoKA", "FlexPrefill", "MInference", "SnapKV", "MomentKV", "ResKV", "COBS"],
           "in-chunk look-ahead (QuoKA; FlexPrefill/MInference to the prompt end) for 4 anchors; "
           "strictly causal for 1 anchor (decoding methods)"),
    "C8": (["ResKV", "MuSe"],
           "one entry of mean key, value summary and count/log-mass per summarized group (d + d_v + 1 numbers)"),
}

# ----------------------------------------------------------------------------- novelty-sentence audit
# Sentences in tex/ that state precedent or (non-)novelty of components; each must match the table.
# key: a substring that identifies the sentence; value: (verdict, table columns, note)
NOVELTY_SENTENCES = {
    "belongs to this family, and we do not claim it as a": (
        "consistent", ["C1", "C2", "C6", "C7"], "related.tex Sparse selection: QuoKA row shares C1/C2/C6/C7."),
    "Each component of our representation has precedent": (
        "consistent", ["C3", "C4"], "related.tex Remainder: ResKV and MomentKV rows (C3, C4)."),
    "Our one-state remainder is a simple member of this family": (
        "consistent", ["C3", "C4", "C8"], "related.tex: ResKV/MuSe rows keep one entry per summarized group."),
    "and we claim neither part": (
        "consistent", ["C1", "C2", "C3", "C4"], "related.tex Positioning; S70 pointer follows it."),
    "column of the anchor-gated representation has a precedent there": (
        "consistent", ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"], "S70 pointer sentence (PRECEDENTS map)."),
    "Every component we use has a precedent": (
        "consistent", ["C1", "C2", "C3", "C4"], "intro.tex: SnapKV/QuoKA (C1, C2); ResKV/MomentKV (C3, C4)."),
    "not about a new selector or a new summary": (
        "consistent", ["C1", "C3"], "intro.tex."),
    "selection each have precedents": (
        "consistent", ["C1", "C3", "C4"], "gated.tex: ResKV/MomentKV (C3, C4), SnapKV/QuoKA (C1)."),
    "we do not claim the pairing": (
        "consistent", ["C1", "C3", "C4"], "gated.tex."),
    "The ingredients of the representation have precedent": (
        "consistent", [], "setup.tex, pointer to related."),
    "precedents \\citep{li2024snapkv,quoka2026,reskv2026,momentkv2026}": (
        "consistent", ["C1", "C3", "C4"], "conclusion.tex."),
    "Representative-query key selection has precedent": (
        "consistent", ["C1"], "mechanism.tex §5.3: SnapKV, MInference, FlexPrefill, QuoKA rows (C1)."),
    "moments inside the softmax normalization has precedent": (
        "consistent", ["C3", "C4"], "mechanism.tex §5.4: ResKV, MomentKV, MuSe rows."),
    "We do not claim that every separable realization fails in this way": (
        "n/a (not about components)", [], "intro.tex: scope of the paradox claim, not component novelty."),
    "Local expansions around tilted distributions have precedent": (
        "conflict (description of COBS)", ["C5"],
        "mechanism.tex:67: the COBS row (C5) expands the untilted block-key distribution at q = 0; only MuSe "
        "expands around tilted distributions. S06 sentence audit #9 gives the replacement (owner S67 before "
        "submission, else S38/S64); not a novelty claim about our components."),
}

# Descriptions of other methods in related.tex that the table contradicts until S06's replacement sentences
# land (owner: S67 before submission, otherwise S64; round1.md section 5.4).  Not novelty statements.
DESCRIPTION_CONFLICTS = [
    ("static structural patterns~\\citep{jiang2024minference,lai2025flexprefill}", "C1, C6 of MInference and "
     "FlexPrefill: indices estimated online per input", "S06 sentence_audit #14 (related.tex:6-10)"),
    ("MuSe expands attention around cluster centroids with tilted covariance corrections", "C5 of MuSe v4: the "
     "first-order (dipole) value term is derived but not used in the main runs", "S06 sentence_audit #18 "
     "(related.tex:34-37)"),
    ("evaluated query-centered expansions and found them inferior to", "C5 of COBS: expansion at q = 0; the "
     "calibrated-q_0 variant scores lower; 'block-centered' is not the paper's wording",
     "S06 sentence_audit #22 (related.tex:63-64)"),
]
