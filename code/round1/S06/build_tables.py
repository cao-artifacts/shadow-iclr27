"""S06: single source for the 9x8 component comparison table and the per-sentence citation audit.

Writes (under results/round1/S06/):
  comparison_table.json / comparison_table.md   9 methods x 8 columns (+ this paper, not counted)
  sentence_audit.json   / sentence_audit.md     every tex sentence citing an audited key, verdict,
                                                 evidence and replacement sentence
and checks: every cell carries a version + section tag or 'not stated' / 'abstract only';
every sentence in cite_sites.tsv has a verdict; replacement sentences avoid novel/first/em dash.
Usage: python3 build_tables.py <repo>
"""
import csv, json, os, re, sys

COLS = [
    ("C1", "Selector / representative queries"),
    ("C2", "Aggregation over the query axis"),
    ("C3", "Numerator of dropped keys kept? (statistic)"),
    ("C4", "Normalizer kept? same softmax?"),
    ("C5", "Remainder expansion: center and order"),
    ("C6", "Stage; eviction or per-block rebuild"),
    ("C7", "Strictly causal?"),
    ("C8", "Extra state and cost"),
]

# Every cell: (text, source tag). Tags cite the arXiv version and printed section numbers
# (computed from the LaTeX source by section_map.py).
ROWS = [
    ("QuoKA", "quoka2026", "2602.08722v1", [
        ("Per prefill chunk (B_CP = 128 by default) keeps the N_Q queries (16 by default) with the lowest cosine similarity to the chunk's mean query; keys are scored by cosine similarity to them",
         "v1 §3.1-3.2, Alg. 1, §4 setup"),
        ("Max over the retained queries; mean over the query heads of a GQA group (normalized queries pre-averaged); top-B_SA keys per KV head",
         "v1 §3.3, Alg. 1"),
        ("No: unselected history keys are not used for that chunk", "v1 §3.4, App. A Alg. 2"),
        ("No: softmax over the selected keys and the chunk's own keys only", "v1 §2.4, App. A Alg. 2"),
        ("None (no remainder)", "v1 §3"),
        ("Chunked prefill; key set rebuilt for every chunk, full KV cache kept; also run at decode (Math500)",
         "v1 §3.4, §4.4"),
        ("Attention masks causal; the key set of a chunk depends on all queries of the chunk (in-chunk look-ahead)",
         "v1 App. A Alg. 2"),
        ("No persistent state; selection O(B_CP + N_Q(1 + d n_KV) T) time, O(n_KV N_Q T) memory per chunk",
         "v1 App. C"),
    ]),
    ("SnapKV", "li2024snapkv", "2404.14469v2", [
        ("The last L_obs prompt queries (observation window; 32 in the LongBench runs) vote over prefix positions",
         "v2 §4 (voting), §5.3"),
        ("Sum of softmax weights over the window queries per head, then 1-D max pooling (kernel 7); top-k per head",
         "v2 §4.1, §4.3, §5.3"),
        ("No: unselected prefix KVs are evicted", "v2 §4.1, Listing 1"),
        ("No: decode softmax over the compressed cache only", "v2 §4.1"),
        ("None (no remainder)", "v2 §4"),
        ("Prefill exact; one-shot prompt-KV compression after prefill, used for all decode steps (eviction)",
         "v2 §4"),
        ("Yes for decoding: the window queries precede every decode query", "v2 §4"),
        ("Compressed cache of k + L_obs entries per head; selection reuses the window's attention (L_obs x L_prefix per head)",
         "v2 §4, Listing 1"),
    ]),
    ("MomentKV", "momentkv2026", "2606.01563v1", [
        ("Retained set from SnapKV's prefill protocol (32-token window, sink token, chunks of 4, Ada-KV head budgets); at decode the entry with the lowest alpha_j * ||r_j|| (moment residual) is evicted",
         "v1 §5.1, §4.2, Alg. 1"),
        ("Window sum at prefill (SnapKV protocol); the single current query at decode", "v1 §5.1, Alg. 1"),
        ("Yes: running count n_e, key sum, value sum and value-key outer-product sum of evicted entries; f_E ~ v_bar + S~ q / (n_e sqrt d)",
         "v1 §4.1"),
        ("Yes: output w_R f_R + (1 - w_R) f_E with w_R = Z_R / (Z_R + Z_E), Z_E = n_e exp(q^T k_bar / sqrt d), i.e. one normalization with an evicted pseudo-entry",
         "v1 §4.2"),
        ("Center: unweighted mean evicted key k_bar; value first order (exp(delta) ~ 1 + delta), mass zeroth order (Jensen lower bound)",
         "v1 §4.1-4.2, App. A-B"),
        ("Decode-time eviction (once after prefill or continuously); statistics accumulate over evictions, never rebuilt",
         "v1 §2, §4.1, Alg. 1"),
        ("Yes (decoding)", "v1 §2"),
        ("O(d^2) per head (n_e, two d-vectors, one d x d matrix), independent of context; per-step eviction scoring over the retained cache",
         "v1 §4.1, App. C.1"),
    ]),
    ("ResKV", "reskv2026", "2607.29591v1", [
        ("Main cache = protected recent window + top tokens by the base method's score (SnapKV or AdaKV) on 96 fit queries of a 128-query observation window",
         "v1 §5.2, App. B.3, Alg. 3"),
        ("Inherited from the base method's token score; not stated beyond that", "v1 §5.2, Alg. 3"),
        ("Yes: r residual entries, each the unweighted mean key, mean value and count of a k-means cluster of the evicted keys (4 Lloyd iterations)",
         "v1 §5.3, App. B.3"),
        ("Yes: residual entries enter the same softmax with logit <q, k_j>/sqrt d + log c_j + log g(q)",
         "v1 §5.4"),
        ("Center: each cluster centroid (unweighted); zeroth order in the within-cluster logit deviation, error <= c_j e^{a_j}(e^eta - 1)",
         "v1 §5.3, App. A.2"),
        ("Decode; one-shot construction after prefill per layer and KV head; r chosen from {0, .05, .10, .15, .20} b on 32 validation queries",
         "v1 §5.5, App. B.3, Alg. 3"),
        ("Yes (decoding)", "v1 §3.1"),
        ("r of the b cache slots hold residual entries (same footprint b = m + r); Lloyd iterations per grid value at construction; a per-query gate from the largest main-cache weight (tau = .25) at decode",
         "v1 §5.1, §5.5, App. B.3"),
    ]),
    ("COBS", "cobs2026", "2607.09052v1", [
        ("No representative query: each decode query scores every cached block by q^T k_b + (1/2) q^T Sigma_b q (low-rank, query-subspace, FP4 covariance)",
         "v1 §5.2-5.5"),
        ("GQA: normalized masses summed over the G query heads of a KV group; one block set per KV head",
         "v1 §3.4, §5.2"),
        ("Not in the selection branch (top-16 blocks of 32 keys read exactly); NSA's separate compression branch attends over mean-pooled block representations",
         "v1 §2, §5.2, §7.1"),
        ("No single softmax: selection, compression and sliding-window branches are separate attentions whose outputs are gated and summed",
         "v1 §2"),
        ("Selection score, not a remainder: CGF of the block's unweighted keys expanded at q = 0 to second order; the variant expanded at a calibrated q_0 scores lower (.8238 -> .8100)",
         "v1 §4, §5.2, §7.7"),
        ("Decode (KV read traffic); block descriptors computed once per block as it fills and cached; no eviction",
         "v1 §2, §5.6"),
        ("Yes (NSA decoder; cached summaries independent of the decode query)", "v1 §2"),
        ("Per block: mean key (D, bf16) + r scaled eigenvectors in an s-dim query subspace (r = 4, s ~ 85, FP4); 1.21x NSA-MLP read traffic, 15.15x below dense; per-block Gram-trick eigendecomposition",
         "v1 §5.3-5.6, §7.5, Abstract"),
    ]),
    ("MuSe", "muse2025", "2509.10406v4", [
        ("Queries and keys k-means clustered per head over the whole sequence; per query, score_j = q_res . k_ij + mu_ij picks top-k1 key clusters (8 of 128), then top-k2 spatial blocks (1 of 8), computed exactly",
         "v4 §3, §3.2"),
        ("None for selection (per query); summaries are tilted by the query-cluster centroid", "v4 §3.1-3.2"),
        ("Yes: every non-retrieved (cluster, block) enters as a value centroid tilted by the query-cluster centroid, with log-mass mu_ij",
         "v4 §3.1"),
        ("Yes: approximate and exact parts merged by logsumexp weighting into one normalization", "v4 §3.3"),
        ("Center: query-cluster centroid (exponential tilt); value zeroth order, log-mass first order; a first-order value (dipole) correction is derived but not used in the main runs (v1 used untilted, partially specialized dipoles)",
         "v4 §3.2, App. B; v1 §3"),
        ("Pretraining (full-sequence forward) and drop-in use on pretrained Llama; clusters and summaries recomputed every forward pass",
         "v4 Abstract, §3"),
        ("Causal at spatial-block granularity (exclusive accumulation, exact local block); clustering and query centroids use the whole sequence",
         "v4 §3, §3.1"),
        ("Summary tensor D_Q x D_K x (N/B) of (k, v, mu) plus accumulated copy; O(D_C N D) summaries and one K-means pass per forward",
         "v4 §3, §3.1"),
    ]),
    ("ClusterAttention", "clusterattention2026", "2608.26965v1", [
        ("Fixed-size query clusters (64) from recursive PCA splitting in a transformed metric; each query cluster ranks key clusters (128) by centroid dot product, top-k or mass threshold",
         "v1 §3.1-3.3"),
        ("Query-cluster centroid (mean query), whose logit is the cluster's average logit", "v1 §3.3"),
        ("Yes (striped mean-compensation): each unselected key cluster enters through its key centroid, value centroid and size",
         "v1 §1.2, App. A"),
        ("Yes: same numerator and denominator; the block-sparse kernel is modified to return the denominator",
         "v1 App. A, §3.1"),
        ("Center: unweighted key-cluster centroids; zeroth order (Jensen gap); exact error = Jensen term + covariance term",
         "v1 §1.2, App. A"),
        ("Single forward pass of bidirectional attention (vision, tabular, video); clustering redone per head per pass",
         "v1 Abstract, §3.1"),
        ("No: bidirectional attention only", "v1 Abstract, §1.1"),
        ("Clustering O(nd^2 + d^3), assignment O(d (n/c)^2 + (n/c)^2) per head; no persistent state",
         "v1 §3.2-3.3"),
    ]),
    ("FlexPrefill", "lai2025flexprefill", "2502.20766v1", [
        ("Last block_size = 128 queries as the representative subset: per head, query-aware vs vertical-slash decided by sqrt-JS divergence (tau = 0.1); query-aware heads score every query block with average-pooled Q and K",
         "v1 §3, §4.1"),
        ("Sum of the representative queries' softmax along vertical/slash lines; average pooling of queries per block for query-aware heads; smallest set reaching cumulative attention gamma (.9/.95)",
         "v1 §3 Algs. 3-4, §4.1"),
        ("No: entries outside the index set are masked", "v1 §2"),
        ("No: softmax over the selected entries only", "v1 §2"),
        ("None (no remainder)", "v1 §3"),
        ("Prefill only; pattern and budget chosen online per input and head; decode dense", "v1 §3, §4.1"),
        ("Attention causal; vertical-slash indices estimated from the last 128 prompt queries (look-ahead to the prompt end)",
         "v1 §3, §4.1"),
        ("No persistent state; last-block attention (128 x N) and pooled attention per head; at least 1024 tokens per head, first and last key blocks kept",
         "v1 §3, §4.1"),
    ]),
    ("MInference", "jiang2024minference", "2407.02490v2", [
        ("Offline kernel-aware search assigns each head A-shape, vertical-slash or block-sparse; online, VS heads use the last 64 queries, BS heads mean-pooled 64-blocks",
         "v2 §3.2, Algs. 1-3"),
        ("VS: sums of the last-64-query softmax along vertical and slash lines; BS: mean pooling of queries per block",
         "v2 §3.2"),
        ("No: masked", "v2 §3.1"),
        ("No: softmax over the sparse index set only", "v2 §3.1"),
        ("None (no remainder)", "v2 §3"),
        ("Prefill only; offline pattern search (one 30k-token sample, about 15 min on one A100) plus online index build per input",
         "v2 §3.2, App. C.2"),
        ("Attention causal; VS indices estimated from the last 64 prompt queries (look-ahead)", "v2 §3.2 Alg. 2"),
        ("Per-head pattern configuration; online estimation last_q x N or pooled; target FLOPs = A-shape with 1k global + 4k local tokens",
         "v2 §3.2, App. C.2"),
    ]),
]

# Supplementary rows (not in bib, not counted in the 9): S05 flagged X04 and R12 for S06/S70.
SUPP = [
    ("Clustered Attention [supplementary; not in bib, S05 X04]", "vyas2020clustered", "2007.04825v2", [
        ("Queries clustered per head (LSH sign projections, then K-means in Hamming space); each centroid (mean query) attends to all keys; top-k keys per cluster from the centroid's attention",
         "v2 §3.2-3.3"),
        ("Mean query of the cluster (centroid)", "v2 §3.2"),
        ("Yes: keys outside the top-k keep the centroid's attention weights and their own values", "v2 §3.3"),
        ("Partly: one row-stochastic matrix, but the top-k vs rest split is fixed at the centroid's mass on the top-k; each query's exact top-k weights are rescaled to that mass",
         "v2 §3.3"),
        ("Center: query-cluster centroid; remainder weights taken unchanged from the centroid (zeroth order in the query's offset; error bounded by ||Q_i - Q_c|| ||K||)",
         "v2 §3.2-3.3"),
        ("Full-sequence forward of encoders (training and inference); clusters recomputed per forward, head and layer",
         "v2 §3.2, §4"),
        ("Causal masking not stated; experiments are bidirectional encoders (speech recognition, RoBERTa)", "v2 §4"),
        ("C centroids per head; O(NCD) clustered attention + O(Nk max(D_k, D_v)) top-k correction; hashing + K-means O(NCL + CBL + NDB)",
         "v2 §3.2-3.3"),
    ]),
    ("Multipole Attention [supplementary; not in bib, S05 R12]", "hooper2025multipole", "2506.13059v2", [
        ("No representative query: each decode query scores k-means key-cluster centroids (count-weighted softmax) and keeps top clusters up to a token budget (128 or 512)",
         "v2 §3.1, §5.1"),
        ("GQA: estimated attention averaged over the query heads sharing a KV head", "v2 §3.1"),
        ("Yes: each non-retained cluster contributes N_i exp(q K_c,i) V_c,i (unweighted key and value centroids, count)",
         "v2 §3.2"),
        ("Yes: centroid terms carry no separate denominator and are merged with the exact attention of retained clusters",
         "v2 §3.2, §4"),
        ("Center: unweighted key-cluster centroids; zeroth order; optional two-level hierarchy", "v2 §3.2, §3.4"),
        ("Decode only (prefill not accelerated); blockwise online k-means (W = 8K), clusters updated every 128 decode steps",
         "v2 §3.3, §5.1, §7"),
        ("Yes (decoding)", "v2 §3.3, §7"),
        ("Key and value centroids with counts per cluster, cached; 128-256 recent tokens exact; k-means 10 iterations at prefill, 3 per update",
         "v2 §4, §5.1"),
    ]),
]

OURS = ("This paper (four-anchor, not counted)", None, "tex + code", [
    ("Four query rows per 32-query block (positions 0, 10, 21, 31), exact tilted softmax rows over the history, per query head",
     "e2e.tex four-anchor paragraph; code/anchor/anchor_gate.py:176-209"),
    ("Max over the four tilted distributions; top-m", "e2e.tex"),
    ("Yes: S_1 = sum_{j not in H} e^{s_a(j)} v_j, anchor-tilted", "gated.tex eq:remainder"),
    ("Yes: one extra key in the same softmax, logit log S_0 + beta (q_i - q_a)^T k_bar", "gated.tex"),
    ("Center: block-first query q_a; value zeroth order (S_1/S_0); log-mass shifted to first order with the full-history tilted mean k_bar",
     "gated.tex; appendix.tex 'Centering the remainder'"),
    ("Prefill; rebuilt for every 32-query block; full KV cache kept; decode exact", "e2e.tex, setup.tex"),
    ("Single anchor: yes; four anchors: in-block look-ahead, not prefix-invariant", "e2e.tex"),
    ("Per block and query head: k_bar (d), S_1 (d_v), S_0, m indices; cost = 4 anchor rows + summary + L_b m + in-block causal",
     "anchor_gate.py docstring; app:cost_ledger"),
])

# Candidates for S70 to name: same or stronger than the four-anchor representation on some columns.
S70_NAMES = [
    ("Clustered Attention (Vyas et al. 2020; not in bib, S05 X04)", "C1-C5: a representative query (the cluster centroid) picks the top-k keys, every query attends exactly to them, and the remaining keys keep the representative's weights. This is the selector plus remainder of our single-anchor representation, with the remainder mass fixed at the representative's instead of tilted per query; bidirectional encoders (C7). The strongest precedent for the pairing; S64 should cite it once the reference stage adds the key."),
    ("MuSe", "C3-C5: the same remainder form (tilted value mean, first-order log-mass, one normalization) per (query cluster, key cluster), with exact retrieval chosen per query (C1 finer); differs in C6-C7 (pretraining, clustering sees the whole sequence)."),
    ("ClusterAttention", "C3-C4: centroid compensation of every unselected key cluster in the same softmax, and an exact Jensen + covariance error decomposition akin to prop:decomp (v1 App. A); bidirectional only (C7)."),
    ("ResKV", "C3-C4: r cluster entries instead of one remainder state, same softmax; decode, one-shot (C6)."),
    ("MomentKV", "C5: first-order value correction (value-key covariance), stronger than our zeroth-order value; same normalization (C4); decode eviction (C6)."),
    ("QuoKA", "C1-C2: representative queries per chunk with max aggregation, at the same query ratio (16 of 128 = 4 of 32); drops the remainder (C3)."),
    ("Multipole Attention (Hooper et al. 2025; not in bib, S05 R12)", "C3-C4: exact important clusters plus count-weighted centroid terms in one normalization, like ResKV and ClusterAttention; decode only (C6)."),
]

# Per-sentence audit. key = (file, first_line). verdict: 准确 / 需改 / 准确（可选补充）.
AUDIT = {
    ("tex/conclusion.tex", 21): ("准确（可选补充）",
        "SnapKV v2 §4, QuoKA v1 §3, ResKV v1 §5.4, MomentKV v1 §4 are precedents for the parts. S70 naming would add MuSe (v4 §3.1-3.3), whose tilted monopole has the same remainder form.",
        r"The evidence has limits, set out in \cref{sec:setup}, and the parts of the representation have precedents \citep{li2024snapkv,quoka2026,reskv2026,momentkv2026,muse2025}."),
    ("tex/e2e.tex", 107): ("准确",
        "SnapKV v2 §4: observation window at the end of the prompt; QuoKA v1 §3: representative queries per prefill chunk.", None),
    ("tex/gated.tex", 26): ("准确（可选补充）",
        "ResKV v1 §5.3-5.4 (mean key/value/count, shared softmax), MomentKV v1 §4.1 (moments), SnapKV v2 §4 and QuoKA v1 §3 (representative queries). MuSe v4 §3.1 is the precedent for a state tilted toward a reference query.",
        r"Mean or moment states for discarded keys, including states tilted toward a reference query, and representative-query selection each have precedents \citep{reskv2026,momentkv2026,muse2025,li2024snapkv,quoka2026}, and ResKV already pairs an exact cache with residual summaries in one normalization~\citep{reskv2026}; we do not claim the pairing, and \cref{sec:mechanism} gives evidence for why it fits the structure we measure."),
    ("tex/intro.tex", 10): ("准确",
        "SnapKV v2 §4 selects by accumulated window scores; MInference v2 §3.2 and FlexPrefill v1 §3 select by patterns; all three drop the rest.", None),
    ("tex/intro.tex", 15): ("准确",
        "approxrank v1 Abstract/§1: laws in the temperature (logit scale) and the visible interaction dimension r; also holds for v2 (size kappa(T) and r).", None),
    ("tex/intro.tex", 109): ("准确",
        "SnapKV v2 §4: one selection from the observation window for all decode steps; QuoKA v1 §3.1: N_Q queries per chunk.", None),
    ("tex/intro.tex", 113): ("准确",
        "Scatterbrain v1 Abstract and §3.1: sparse excels at low entropy, low-rank at high entropy, the combination is more accurate.", None),
    ("tex/intro.tex", 145): ("准确",
        "SnapKV v2 §4, QuoKA v1 §3; ResKV v1 §5.4 (same softmax), MomentKV v1 §4.2 (mixing weight Z_R/(Z_R+Z_E), one normalization).", None),
    ("tex/mechanism.tex", 67): ("需改",
        "MuSe v4 §3.1/App. B expands around query-cluster centroids with tilted cumulants (accurate). COBS v1 §4-§5.2 expands the untilted block-key CGF at q = 0; a tilted (query-centered) expansion appears only as the negative result of §7.7.",
        r"Expansions around tilted key distributions have precedent in MuSe, which summarizes key clusters by moments tilted toward query-cluster centroids~\citep{muse2025}, while COBS expands block masses around the query origin and reports that a query-centered expansion does worse~\citep{cobs2026}."),
    ("tex/mechanism.tex", 94): ("准确",
        "Scatterbrain v1 §3.1 (regimes by softmax temperature) and §4 (sparse + low-rank).", None),
    ("tex/mechanism.tex", 143): ("准确",
        "SnapKV v2 §4 (window queries), MInference v2 §3.2 (last 64 queries for VS heads), FlexPrefill v1 §3 ('Representative Query Selection', last 128 queries), QuoKA v1 §3.1.", None),
    ("tex/mechanism.tex", 168): ("准确",
        "top-k TV v1 §5.2 Theorem (exact head-tail identity) states the vector form Attn - Attn_k = tau (mu_tail - mu_head).", None),
    ("tex/mechanism.tex", 190): ("准确",
        "ResKV v1 §5.4, MomentKV v1 §4.2, MuSe v4 §3.3 (logsumexp merge of summaries and exact parts).", None),
    ("tex/related.tex", 6): ("需改",
        "MInference v2 §3.2 builds sparse indices online per input ('dynamic sparse attention'; only the pattern type is offline) and FlexPrefill v1 §3 chooses pattern and budget online per input, so 'static structural patterns' is wrong. SnapKV v2 §4 and QuoKA v1 §3.1 parts are accurate.",
        r"Keys are selected via attention accumulated over past or prompt-window queries~\citep{zhang2023h2o,li2024snapkv}, structured patterns whose indices are estimated online for each input~\citep{jiang2024minference,lai2025flexprefill}, learned gating networks~\citep{gao2024seerattention}, key-side bounding boxes~\citep{tang2024quest}, or representative queries that act on behalf of an entire query block~\citep{quoka2026}; QuoKA, for instance, keeps the queries of each prefill chunk that are least similar to the chunk's mean query and selects the keys most aligned with them."),
    ("tex/related.tex", 18): ("准确",
        "SATA v1 Abstract, §1-§2 (Taylor terms as symmetric feature maps, fixed-size hidden state, constant cost per token); other keys not audited here.", None),
    ("tex/related.tex", 22): ("准确",
        "approxrank v1 Abstract/§1-§3: rank laws in temperature and per-head interaction dimension r (fastrope2025, alman2023fast not audited).", None),
    ("tex/related.tex", 32): ("准确",
        "ResKV v1 §5.4 (shared softmax); MomentKV v1 §4.2 (estimated evicted partition function in the mixing weight).", None),
    ("tex/related.tex", 34): ("需改",
        "MuSe v4 (the latest, 2026-06-30) uses tilted centroids plus exact retrieval; the covariance (dipole) correction is only an appendix alternative (v4 §3.2, App. B), and v1's dipoles used untilted per-cluster covariances (v1 §3). The COBS half is accurate (v1 §4, §5.2).",
        r"In a related spirit, MuSe summarizes key clusters by centroids exponentially tilted toward query-cluster centroids and computes the highest-scoring clusters exactly~\citep{muse2025}, and COBS ranks key blocks by a second-order cumulant expansion of their key statistics~\citep{cobs2026}."),
    ("tex/related.tex", 38): ("准确（可选补充）",
        "top-k TV v1 §5.2 Theorem. ClusterAttention v1 App. A already gives an exact decomposition for centroid-compensated key clusters (Jensen term + covariance term), a bidirectional analogue of prop:decomp.",
        r"Other formulations utilize control variates or value-aware error objectives to target output vector fidelity rather than score accuracy~\citep{gupta2021valueaware,zheng2023eva}, and analytical results have shown that top-$k$ output error equals the dropped tail mass times the distance between the kept and dropped value means~\citep{topk2025theory}; \cref{prop:decomp} extends that identity to a tail reconstructed from block-level statistics, and ClusterAttention gives a related exact decomposition for key clusters compensated through their centroids in bidirectional attention~\citep{clusterattention2026}."),
    ("tex/related.tex", 42): ("准确（可选补充）",
        "ResKV v1 §5.3-5.4 accurate. MomentKV v1 §4.1 keeps count, key and value sums and the value-key outer-product sum of the evicted entries; 'moment statistics of the evicted keys' is true but omits the value side.",
        r"Each component of our representation has precedent in this literature: ResKV keeps an exact cache and reconstructs the omitted contribution inside the same normalization~\citep{reskv2026}, and MomentKV keeps count, mean and value-key covariance statistics of the evicted entries for a first-order correction~\citep{momentkv2026}."),
    ("tex/related.tex", 51): ("准确",
        "Scatterbrain v1 Abstract, §3.1 (entropy used as the proxy for softmax temperature), robust-PCA combination lower error.", None),
    ("tex/related.tex", 63): ("需改",
        "COBS v1 §7.7: expanding the CGF at a calibrated query origin q_0 instead of q = 0 lowers 32k RULER .8238 -> .8100, attributed to tilted moments shared by the G query heads of a KV group and to needle queries far from q_0. 'block-centered expansions' is not the paper's wording; the method expands at the query origin (v1 §4).",
        r"Second, COBS~\citep{cobs2026} ranks key blocks by a second-order cumulant estimate of their attention mass expanded around the query origin, and reports that expanding around a calibrated reference query instead lowers its long-context retrieval score, which it attributes to tilted moments that all query heads of a KV group must share and to needle queries far from the reference point."),
    ("tex/related.tex", 69): ("需改",
        "approxrank v1 (pinned) separates support geometry (worst-case temperature scaling) from softmax-visible interaction geometry (per-head complexity); 'attention concentration' does not appear in v1 or v2. v2 reframes the object as a gauge-invariant intrinsic interaction.",
        r"Third, the Approximation Rank framework~\citep{approxrank2026} separates the support geometry of queries and keys, which sets worst-case temperature scaling, from the softmax-visible query-key interaction dimension, which controls per-head approximation rank, and proves sharp worst-case laws for both."),
}

# Sentences that describe an audited method without a \cite (checked for completeness).
EXTRA = [
    ("tex/related.tex", 53, "Its low-rank component approximates the attention matrix itself with kernel features, whereas our few-direction diagnostic keeps ...",
     "准确", "Scatterbrain v1 Abstract: low-rank via kernel feature map (Performer).", None),
    ("tex/related.tex", 64, "Our anchor is also a reference query, but it is refreshed for every block of 32 queries, selected keys are evaluated exactly, and only the remainder is expanded around it, to zeroth order.",
     "准确（可选补充）", "anchor_gate.py:3-12, block = 32 (line 62): anchor = block-first query per block; the remainder is the zero-order state with the per-query first-order factor e^{c_i} (appendix 'Centering the remainder'). Adding the sharing granularity answers COBS's GQA reason.",
     r"Our anchor is also a reference query, but it is refreshed for every block of 32 queries, each query head keeps its own state, selected keys are evaluated exactly, and only the remainder is expanded around it, to zeroth order."),
    ("tex/related.tex", 70, "We investigate empirical covariation in trained transformer layers rather than worst-case rank laws, and find that ...",
     "准确", "Consistent with the replacement for the preceding sentence (approxrank v1).", None),
    ("tex/mechanism.tex", 107, "These terms are low-rank as kernel matrices, in the sense of Scatterbrain; ...",
     "准确", "Scatterbrain v1 §4: low-rank term phi(Q) phi(K)^T approximates the unnormalized attention matrix.", None),
]

TAG_OK = re.compile(r"(v\d+ (§|App\.|Abstract|Alg)|not stated|abstract only|tex|code|anchor_gate)")
BANNED = re.compile(r"\bnovel\b|\bfirst\b(?!-)|—|---", re.I)


def md_escape(s):
    return s.replace("|", "\\|")


def main():
    repo = sys.argv[1]
    out = os.path.join(repo, "results", "round1", "S06")
    # ---- comparison table
    problems = []
    for name, key, ver, cells in ROWS + SUPP + [OURS]:
        assert len(cells) == 8, name
        for (text, tag), (cid, _) in zip(cells, COLS):
            if not TAG_OK.search(tag):
                problems.append(f"{name} {cid}: tag '{tag}'")
    table = {"columns": [{"id": c, "name": n} for c, n in COLS],
             "rows": [{"method": n, "bib_key": k, "arxiv_version": v,
                       "cells": {c: {"text": t, "source": s} for (c, _), (t, s) in zip(COLS, cells)}}
                      for n, k, v, cells in ROWS],
             "supplementary_rows": [{"method": n, "bib_key": k, "arxiv_version": v,
                                     "cells": {c: {"text": t, "source": s} for (c, _), (t, s) in zip(COLS, cells)}}
                                    for n, k, v, cells in SUPP],
             "this_paper": {"method": OURS[0], "cells": {c: {"text": t, "source": s} for (c, _), (t, s) in zip(COLS, OURS[3])}},
             "s70_naming": [{"method": m, "why": w} for m, w in S70_NAMES],
             "counted_rows": len(ROWS)}
    json.dump(table, open(os.path.join(out, "comparison_table.json"), "w"), indent=1, ensure_ascii=False)
    md = ["| Method (bib key, version read) | " + " | ".join(f"{c} {n}" for c, n in COLS) + " |",
          "|---|" + "---|" * len(COLS)]
    for n, k, v, cells in ROWS + SUPP + [OURS]:
        head = f"**{n}** ({k}, arXiv {v})" if k else f"**{n}**"
        md.append("| " + head + " | " + " | ".join(md_escape(f"{t} [{s}]") for t, s in cells) + " |")
    open(os.path.join(out, "comparison_table.md"), "w").write("\n".join(md) + "\n")
    # ---- sentence audit
    sites = list(csv.DictReader(open(os.path.join(out, "cite_sites.tsv")), delimiter="\t"))
    rows = []
    for s in sites:
        k = (s["file"], int(s["first_line"]))
        if k not in AUDIT:
            problems.append(f"no verdict for {k}")
            continue
        verdict, evidence, repl = AUDIT[k]
        if verdict.startswith("需改") and not repl:
            problems.append(f"{k}: needs a replacement")
        if repl and BANNED.search(repl.replace("block-first", "")):
            problems.append(f"{k}: banned word in replacement")
        rows.append({"file": s["file"], "lines": f'{s["first_line"]}-{s["last_line"]}', "keys": s["keys"],
                     "sentence": s["sentence"], "verdict": verdict, "evidence": evidence, "replacement": repl})
    for f, ln, sent, verdict, ev, repl in EXTRA:
        if repl and BANNED.search(repl.replace("block-first", "")):
            problems.append(f"{f}:{ln}: banned word in replacement")
        rows.append({"file": f, "lines": str(ln), "keys": "(no cite; describes an audited method)",
                     "sentence": sent, "verdict": verdict, "evidence": ev, "replacement": repl})
    extra_keys = set(AUDIT) - {(s["file"], int(s["first_line"])) for s in sites}
    if extra_keys:
        problems.append(f"stale audit entries: {sorted(extra_keys)}")
    json.dump({"n_cited_sentences": len(sites), "rows": rows}, open(os.path.join(out, "sentence_audit.json"), "w"),
              indent=1, ensure_ascii=False)
    md = ["| # | Location | Keys | Sentence (current) | Verdict | Evidence | Replacement (existing bib keys only) |",
          "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        md.append("| " + " | ".join(md_escape(x) for x in [str(i), f'{r["file"]}:{r["lines"]}', r["keys"], r["sentence"],
                                                                r["verdict"], r["evidence"], r["replacement"] or "(none)"]) + " |")
    open(os.path.join(out, "sentence_audit.md"), "w").write("\n".join(md) + "\n")
    n_fix = sum(r["verdict"] == "需改" for r in rows)
    print(f"table rows {len(ROWS)} x {len(COLS)}; cited sentences {len(sites)}; audited rows {len(rows)}; need change {n_fix}")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
