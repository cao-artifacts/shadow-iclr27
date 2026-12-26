#!/usr/bin/env python3
"""S67 (submission-version claims gate): the wording edits S67 makes to the manuscript.

Each edit is (id, file, old, new, basis).  'old' is matched whitespace-insensitively and must occur
exactly once (after earlier edits of the same run); the replacement keeps the file's other text.
Only wording, scope qualifiers, the two titles and the six sentences delegated to S67 by S06 change;
no number is introduced that is not already in the paper or checked by code/tools/claims_check.py.

Usage:
  python3 code/round1/S67/apply_edits.py --root DIR [--check] [--diff OUT]
    --root   repository (or a scratch copy) holding main.tex and tex/
    --check  only verify: every edit is already applied (new present, old absent); exit 1 otherwise
"""
import argparse, difflib, os, re, sys

E = []


def edit(eid, f, old, new, basis):
    E.append(dict(id=eid, file=f, old=old, new=new, basis=basis))


# ------------------------------------------------------------------ titles (S04 3.4 / decisions §4)
edit("title", "main.tex",
     r"\title{Low-Rank Structure in Long-Context Attention Is the Shadow of a Few Shared Keys}",
     r"\title{High-Mass-Key Structure in Anchor-Tilted\\Attention and Its Use in Prefill Approximation}",
     "decisions_round1.md 3.4 / revision_schedule.md 6: submission title = terminal candidate 6' (line break before "
     "'Attention' only to avoid a hyphenated 'At-tention' in the small-caps title), "
     "confirmed by the author delegation of 2026-09-25; the old title violates R0 and uses 'shadow' (T1-T2 not met)")
edit("sec5-title", "tex/mechanism.tex",
     r"\section{Few Directions Come Largely from a Few Shared Keys}",
     r"\section{Few Local Directions Draw Much of Their Energy from a Few High-Mass Keys}",
     "decisions_round1.md 3.4 / §4: unconditional §5 title; 'come from' needs T2 (S38: not met), 'Shared' needs T3")

edit("e2e-title", "tex/e2e.tex",
     r"\section{End-to-End Validation in the Full Model}",
     r"\section{End-to-End Evaluation in the Full Model}",
     "claims gate: the section reports a check that does not establish non-inferiority (e2e.tex: 'we do not claim "
     "non-inferiority'; the causal arm misses the registered margin), so 'Validation' overstated it")

# ------------------------------------------------------------------ S06 sentences delegated to S67
edit("s06-related-selection", "tex/related.tex",
     r"Keys are selected via historical query accumulation~\citep{zhang2023h2o,li2024snapkv}, "
     r"static structural patterns~\citep{jiang2024minference,lai2025flexprefill}, learned gating "
     r"networks~\citep{gao2024seerattention}, key-side bounding boxes~\citep{tang2024quest}, or "
     r"representative queries that act on behalf of an entire query block~\citep{quoka2026}; "
     r"QuoKA, for instance, keeps a few representative queries and selects the keys most aligned with them.",
     "Keys are selected via attention accumulated over past or prompt-window\n"
     r"queries~\citep{zhang2023h2o,li2024snapkv}, structured patterns whose indices are estimated online for"
     "\n"
     r"each input~\citep{jiang2024minference,lai2025flexprefill}, learned gating"
     "\n"
     r"networks~\citep{gao2024seerattention}, key-side bounding boxes~\citep{tang2024quest}, or"
     "\n"
     r"representative queries that act on behalf of an entire query block~\citep{quoka2026};"
     "\n"
     r"QuoKA, for instance, keeps the queries of each prefill chunk that are least similar to the chunk's"
     "\n"
     r"mean query and selects the keys most aligned with them.",
     "S06 sentence_audit (related.tex:6-10, MInference v2 §3.2, FlexPrefill v1 §3, QuoKA v1 §3.1): indices are "
     "estimated online per input, so 'static structural patterns' was wrong")
edit("s06-related-muse", "tex/related.tex",
     r"MuSe expands attention around cluster centroids with tilted covariance corrections~\citep{muse2025}, "
     r"and COBS scores key blocks with a second-order cumulant expansion of their key statistics~\citep{cobs2026}.",
     r"MuSe summarizes key clusters by centroids exponentially tilted toward query-cluster centroids and"
     "\n"
     r"computes the highest-scoring clusters exactly~\citep{muse2025}, and COBS ranks key blocks by a"
     "\n"
     r"second-order cumulant expansion of their key statistics~\citep{cobs2026}.",
     "S06 sentence_audit (related.tex:34-37, MuSe v4 §3.1-3.2 and App. B; COBS v1 §4, §5.2)")
edit("s06-related-cobs", "tex/related.tex",
     r"Second, COBS~\citep{cobs2026} evaluated query-centered expansions and found them inferior to "
     r"block-centered expansions around the origin. Our anchor is also a reference query, but it is "
     r"refreshed for every block of 32 queries, selected keys are evaluated exactly, and only the remainder "
     r"is expanded around it, to zeroth order.",
     r"Second, COBS~\citep{cobs2026} ranks key blocks by a second-order cumulant estimate of their"
     "\n"
     r"attention mass expanded around the query origin, and reports that expanding around a calibrated"
     "\n"
     r"reference query instead lowers its long-context retrieval score, which it attributes to tilted"
     "\n"
     r"moments that all query heads of a KV group must share and to needle queries far from the reference"
     "\n"
     r"point. Our anchor is also a reference query, but it is refreshed for every block of 32 queries, each"
     "\n"
     r"query head keeps its own state, selected keys are evaluated exactly, and only the remainder is"
     "\n"
     r"expanded around it, to zeroth order.",
     "S06 sentence_audit (related.tex:63-64; COBS v1 §4 and §7.7: 32k RULER .8238 -> .8100 with a calibrated q0; "
     "the paper does not state how often q0 is recalibrated, so 'refreshed for every block' describes ours only; "
     "'each query head keeps its own state' = anchor_gate.py:442-449, answers COBS's KV-group reason)")
edit("s06-related-approxrank", "tex/related.tex",
     r"Third, the Approximation Rank framework~\citep{approxrank2026} deliberately decouples key support "
     r"geometry from attention concentration to prove minimax-sharp bounds.",
     r"Third, the Approximation Rank framework~\citep{approxrank2026} separates the support geometry of"
     "\n"
     r"queries and keys, which sets worst-case temperature scaling, from the softmax-visible query-key"
     "\n"
     r"interaction dimension, which controls per-head approximation rank, and proves sharp worst-case laws"
     "\n"
     r"for both.",
     "S06 sentence_audit (related.tex:69-70, approxrank v1 pinned by S05/S06): 'attention concentration' is in "
     "neither v1 nor v2")
edit("s06-mechanism-precedent", "tex/mechanism.tex",
     r"Local expansions around tilted distributions have precedent \citep{muse2025,cobs2026}.",
     r"Expansions around tilted key distributions have precedent in MuSe, which summarizes key clusters by"
     "\n"
     r"moments tilted toward query-cluster centroids~\citep{muse2025}, while COBS expands block masses"
     "\n"
     r"around the query origin and reports that a query-centered expansion does worse~\citep{cobs2026}.",
     "S06 sentence_audit #9 (mechanism.tex:67; COBS expands the untilted CGF at q = 0, §7.7 negative result)")

# ------------------------------------------------------------------ decision #7: pointwise framing
edit("frame-abstract", "tex/abstract.tex",
     r"replace the softmax kernel by a low-rank or separable surrogate that has to hold at every key.",
     r"replace the softmax kernel by a low-rank or separable surrogate that is applied to every key.",
     "decisions_round1.md 1.4 item 1 (round1.md §6 #7): the output error is bounded by the mass-weighted "
     "kernel error (prop:weighted), so the surrogate need not hold at every key")
edit("frame-intro", "tex/intro.tex",
     r"a selector keeps or drops each key, and a separable kernel has to stay close to the true kernel at every key.",
     r"a selector keeps or drops each key, and a separable kernel replaces the true kernel by one"
     "\n"
     r"surrogate on every key, whatever mass the key carries.",
     "decision #7 (as above); matches paradox.tex and related.tex ('a single surrogate kernel ... on every key')")
edit("frame-intro-premise", "tex/intro.tex",
     r"tested polynomials do show is that asking one approximation to hold at every key at once leaves it",
     r"tested polynomials do show is that applying one approximation to every key at once leaves it",
     "decision #7")
edit("frame-fig1-panel", "tex/intro.tex",
     r"(a) Kernel approximation: fit the softmax kernel on every key}",
     r"(a) Kernel approximation: one surrogate kernel for every key}",
     "decision #7 (panel title of fig:teaser)")
edit("frame-fig1-note", "tex/intro.tex",
     r"{one kernel approximation, fitted to hold at all of them}",
     r"{one kernel approximation, applied to all of them}",
     "decision #7 (panel note of fig:teaser)")
edit("frame-fig1-panel-b", "tex/intro.tex",
     r"{(b) Ours: exact on the few keys the block shares, one mean state for the rest}",
     r"{(b) Anchor-gated: exact on a few high-mass keys, one mean state for the rest}",
     "positioning A (decisions 1.1: we claim neither part; S31 removed '(Ours)'); S39: the block shares most, "
     "not all, of its high-mass keys")
edit("frame-fig1-caption", "tex/intro.tex",
     r"\caption{\textbf{Much of the local low-dimensional structure that kernel approximations chase is "
     r"carried by a few keys that a whole query block shares.} (a) A separable kernel approximation has to "
     r"stay close to the softmax kernel at every key, so the state budget buys directions or polynomial "
     r"degree. (b) We buy the identity of a small exact set of keys instead: a handful of QK rows read from "
     r"inside the block selects the keys the block shares, those keys are computed exactly,",
     r"\caption{\textbf{Much of the local low-dimensional structure that kernel approximations chase is"
     "\n"
     r"carried by a few high-mass keys that the queries of a block largely share.} (a) A separable kernel"
     "\n"
     r"approximation applies one surrogate kernel to every key, whatever mass the key carries, so the"
     "\n"
     r"numbers it stores per block buy directions or polynomial degree. (b) We buy the identity of a"
     "\n"
     r"small exact set of keys instead: a handful of QK rows read from inside the block selects high-mass"
     "\n"
     r"keys for the whole block, those keys are computed exactly,",
     "decision #7; S39 ('most, but not all': captured mass median .89/.77, results/round1/S39/rowseg.json); "
     "budget rule (a): 'state budget' now names its unit")

# ------------------------------------------------------------------ mechanism headline wording (S38, S39, S53)
edit("abstract-shared", "tex/abstract.tex",
     r"much of the local low-dimensional structure is carried by a few high-mass keys that the whole block shares.",
     r"much of the local low-dimensional structure is carried by a few high-mass keys that the queries of a"
     "\n"
     r"block largely share.",
     "S39 (T3 holds only with the attention sink; 'most, but not all'); verb 'carry much of' is the unconditional "
     "energy class of decisions §4")
edit("intro-views", "tex/intro.tex",
     r"low-dimensional subspace and the few high-mass keys are two views of the same concentration.",
     r"low-dimensional structure and the few high-mass keys reflect the same concentration of the tilted"
     "\n"
     r"distribution.",
     "S38 key-identity fallback (restricted basis matches in diagnostic error, not in subspace; T2 not met): "
     "'two views' implied equivalence of subspace and keys")
edit("intro-central", "tex/intro.tex",
     r"Much of the local low-dimensional structure is therefore carried by a few high-mass keys that the block "
     r"shares, rather than being a diffuse property of the attention kernel (\cref{fig:teaser}).",
     r"Much of the local low-dimensional structure is therefore carried by a few high-mass keys that the"
     "\n"
     r"queries of a block largely share (\cref{fig:teaser}); the directions are a property of this"
     "\n"
     r"concentrated distribution rather than of the identities of particular keys, since every key set we"
     "\n"
     r"tried that carries most of the anchor mass gives nearly the same diagnostic error (\cref{sec:mechanism}).",
     "S38 fallback sentence (mechanism.tex §5.1 'a property of the concentrated tilted distribution rather than "
     "of the identities of particular keys', results/round1/S38/s38_numbers.json sec51.lev/sec51.mm/sec51.pas); S39")
edit("intro-shared1", "tex/intro.tex",
     r"identify these shared keys and compute them exactly.",
     r"identify high-mass keys and compute them exactly.",
     "S39: unqualified 'shared keys' (intro.tex:133,136 in S39's list); 'high-mass' because the preceding sentence "
     "says the directions do not depend on the identities of particular keys (S38)")
edit("intro-shared2", "tex/intro.tex",
     r"an \emph{exact set} of shared keys is selected once for the",
     r"an \emph{exact set} of high-mass keys is selected once for the",
     "S39")
edit("intro-bullet2", "tex/intro.tex",
     r"much of the local low-dimensional structure is carried by the few high-mass keys a query block shares,",
     r"much of the local low-dimensional structure is carried by the few high-mass keys that the queries of"
     "\n"
     r"a block largely share,",
     "S39")
edit("intro-bullet1", "tex/intro.tex",
     r"directions, which points to approximating the kernel at every key (\cref{sec:paradox}).",
     r"directions, which points to applying one approximation to every key (\cref{sec:paradox}).",
     "decision #7")
edit("concl-traced", "tex/conclusion.tex",
     r"in long-context attention can be traced to a few high-mass keys that the queries inside a block largely share.",
     r"in long-context attention is carried by a few high-mass keys that the queries inside a block"
     "\n"
     r"largely share.",
     "S38/S62 verb rule: 'traced to' is an attribution verb (needs T2, not met); 'carry much of' is unconditional")
edit("concl-geometry", "tex/conclusion.tex",
     r"distribution should behave like one estimated from the entire history, and should beat a basis",
     r"distribution should behave like one estimated from the entire history in diagnostic error, and should beat a basis",
     "S38: the match is in diagnostic error, not in subspace (principal angles, results/round1/S22/aggregate.json angles)")
edit("concl-shared1", "tex/conclusion.tex",
     r"compute the shared keys exactly and",
     r"compute the high-mass keys exactly and",
     "S39 list (conclusion.tex:12)")
edit("concl-shared2", "tex/conclusion.tex",
     r"choosing the shared set, looking ahead within the block,",
     r"choosing the exact set, looking ahead within the block,",
     "S39 list (conclusion.tex:16)")
edit("related-shared", "tex/related.tex",
     r"What we add is evidence for why a block-shared set exists: in the two models we study, the keys shared "
     r"across a block carry much of the energy in the leading local directions (\cref{sec:mechanism}),",
     r"What we add is evidence for why one set can serve a block: in the two models we study, the queries of a"
     "\n"
     r"block largely share their high-mass keys, which carry much of the energy in the leading local"
     "\n"
     r"directions (\cref{sec:mechanism}),",
     "S39 ('most, but not all'; related.tex:14 in S39's list)")
edit("related-positioning", "tex/related.tex",
     r"structure is carried by a few block-shared keys (\cref{sec:mechanism});",
     r"structure is carried by a few high-mass keys that the queries of a block largely share"
     "\n"
     r"(\cref{sec:mechanism});",
     "S39 (related.tex:83 in S39's list)")
edit("gated-shared", "tex/gated.tex",
     r"approximations of the exponential kernel and allocate the compute budget to the shared keys.",
     r"approximations of the exponential kernel and allocate the compute to the high-mass keys that the"
     "\n"
     r"queries of a block largely share.",
     "S39 (gated.tex:5 in S39's list); budget rule: removes a non-comparative 'budget'")
edit("e2e-shared", "tex/e2e.tex",
     r"block-shared set from four of them, with the \emph{four-anchor selector}",
     r"exact set from four of them, with the \emph{four-anchor selector}",
     "S39 (e2e.tex:44 in S39's list)")

# ------------------------------------------------------------------ S43/S75: same exact-set size qualifiers
edit("related-lowrank-m", "tex/related.tex",
     r"summary on a few local directions lowers the error further (\cref{sec:mechanism});",
     r"summary on a few local directions lowers the error further at the same exact-set size"
     "\n"
     r"(\cref{sec:mechanism});",
     "S43 negative branch and S75 (holds at the same m and the same stored numbers, not at equal MACs: "
     "results/round1/S75/aggregate.json judgment.verdict = (ii))")
edit("mech-hybrid-m", "tex/mechanism.tex",
     r"keeps both structures. A richer low-rank term also helps once the exact columns are in place: the",
     r"keeps both structures. A richer low-rank term also helps once the exact columns are in place, at the"
     "\n"
     r"same exact-set size: the",
     "S43/S75 (as above)")
edit("mech-design-rule", "tex/mechanism.tex",
     r"rather than expending the state budget on pointwise polynomial approximations across all keys, one should "
     r"allocate compute to evaluating that exact set directly and summarize the residual tail, most simply by its "
     r"tilted mass and mean; a few-direction term on the tail alone lowers the error further, at the cost of "
     r"forming the local directions (\cref{sec:paradox}).",
     r"rather than spending the numbers stored per block on pointwise polynomial approximations across all"
     "\n"
     r"keys, one should allocate compute to evaluating that exact set directly and summarize the residual"
     "\n"
     r"tail, most simply by its tilted mass and mean; at the same exact-set size a few-direction term on the"
     "\n"
     r"tail alone lowers the error further, at the cost of forming the local directions, which takes about"
     "\n"
     r"as much arithmetic as dense attention (\cref{sec:paradox,sec:gated}).",
     "S43/S75 (same m, not equal MACs); S43 sec6_resources ('forming its local basis alone costs about as much "
     "arithmetic as dense attention', results/cost/cost_ledger.json via s43_numbers); budget rule (a)")

# ------------------------------------------------------------------ S41 (branch C) co-variation paragraph
edit("s41-covariation", "tex/mechanism.tex",
     r"anchor-tilted diagnostics the two errors rise and fall together, which is consistent with both "
     r"depending on the same concentration of the anchor distribution. The correlation has other possible "
     r"sources that we have not separated: some windows are hard for every approximation, for example "
     r"through strong query drift or widely spread values, and both errors are divided by the same "
     r"$\max_j \lVert v_j \rVert$.",
     r"anchor-tilted diagnostics the two errors rise and fall together. Window statistics do not account for"
     "\n"
     r"the pairing: holding fixed the effective support size, entropy and tail mass of the anchor"
     "\n"
     r"distribution, the mean query displacement, the spread of the remainder values, the value scale and"
     "\n"
     r"the layer leaves a partial rank correlation of $.808$ on Llama and $.809$ on Qwen, and measuring both"
     "\n"
     r"errors without the shared $\max_j \lVert v_j \rVert$ divisor gives $.815$ and $.799$, whereas other"
     "\n"
     r"pairs of errors on the same windows correlate at only $.286$ to $.709$. What the two errors share"
     "\n"
     r"beyond these statistics is not identified here.",
     "S41 branch (C), preregistered template (docs/planning/round1/S41.md section 5, with its one-word fix "
     "'Window statistics'); numbers: results/round1/S41/b7_covariation/aggregate.json models.<m>.window"
     "['main|combined'], ['norm:raw|combined'], ['ref:*|none']; the old text said the shared divisor had not "
     "been separated, which S41 has done")
edit("s41-appC", "tex/appendix.tex",
     r"As in \cref{sec:mechanism}, this is a correlation whose sources we have not separated: layers that are "
     r"hard for every approximation and the shared $V_{\max}$ denominator can contribute to it.",
     r"As in \cref{sec:mechanism}, where holding window statistics and the layer fixed leaves a partial"
     "\n"
     r"rank correlation of $.81$ in both models, this is a correlation, and what the two errors share"
     "\n"
     r"beyond those statistics is not identified.",
     "S41 note (App C sentence, suggested replacement); .808/.809 -> .81")

# ------------------------------------------------------------------ budget rule (S65 method 3'')
edit("setup-budget-def", "tex/setup.tex",
     r"Every budget we test is a fixed fraction of $N$,",
     r"Throughout, the \emph{budget} is this exact-set size $m$, reported as the fraction $m/N$ of the history; comparisons at equal cost name their account (key pairs, multiply-accumulates or stored numbers)."
     "\n"
     r"Every budget we test is a fixed fraction of $N$,",
     "S65 method 3'' (b): setup.tex had no definition of 'budget'")
edit("intro-budget", "tex/intro.tex",
     r"once, so its state budget also covers the many keys that carry little mass.",
     r"once, so the numbers it stores per block also cover the many keys that carry little mass.",
     "budget rule (a): 'state budget' names its unit")
edit("gated-state-budget", "tex/gated.tex",
     r"This state budget is compact, independent of any subspace dimension $r$,",
     r"This state of $d + d_v + 1$ numbers is compact, independent of any subspace dimension $r$,",
     "budget rule (a), gated.tex:24 named in S65 3''")
edit("gated-common-budget", "tex/gated.tex",
     r"so we compare them as operators and not at a common budget;",
     r"so we compare them as operators and not at a common budget of stored numbers, exact keys or"
     " multiply-accumulates;",
     "budget rule (a) (S43 block sec6_resources: wording only, no number)")
edit("gated-given-budget", "tex/gated.tex",
     r"The error at a given budget is largely predictable from window statistics.",
     r"The error at a given exact-set size $m$ is largely predictable from window statistics.",
     "budget rule (a)")
edit("gated-given-budget2", "tex/gated.tex",
     r"It concerns the error at a given budget, which is a different task from choosing the smallest budget "
     r"that meets an error target.",
     r"It concerns the error at a given exact-set size $m$, which is a different task from choosing the"
     "\n"
     r"smallest $m$ that meets an error target.",
     "budget rule (a) (S31 holdout #7 paragraph; wording only, S31 claims unaffected)")
edit("mech-every-budget", "tex/mechanism.tex",
     r"although not at every budget and on every task (\cref{app:block_stability}).",
     r"although not at every exact-set size and on every task (\cref{app:block_stability}).",
     "budget rule (a)")
edit("appA-every-budget", "tex/appendix.tex",
     r"lowers the test error at every budget, for both models and both selectors.",
     r"lowers the test error at every exact-set size $m$, for both models and both selectors.",
     "budget rule (a) (S43 block centering_last: wording only)")
edit("appE-every-budget0", "tex/appendix.tex",
     r"Centering at $\bar{k}_{\mathcal{O}}$ lowers the error at every budget and with",
     r"Centering at $\bar{k}_{\mathcal{O}}$ lowers the error at every exact-set size $m$ and with",
     "budget rule (a) (S43 block app_e_ablations; generator updated in step)")
edit("appE-every-budget1", "tex/appendix.tex",
     r"under each measure it holds in all 20 items at every budget and with four anchor rows.",
     r"under each measure it holds in all 20 items at every exact-set size $m$ and with four anchor rows.",
     "budget rule (a) (S43 block app_e_ablations: wording only)")
edit("appE-every-budget2", "tex/appendix.tex",
     r"gives the equal-cost comparison of \cref{sec:gated} at every budget.",
     r"gives the equal-cost comparison of \cref{sec:gated} at every exact-set size $m$.",
     "budget rule (a) (S43 block app_e_ablations: wording only)")
edit("appF-fixed-budget", "tex/appendix.tex",
     r"8-query blocks and a fixed absolute budget, each with the remainder and with drop;",
     r"8-query blocks and a fixed number of exact keys, each with the remainder and with drop;",
     "budget rule (a)")

# ------------------------------------------------------------------ scope, numbers and typography
edit("intro-scope-16k", "tex/intro.tex",
     r"The evidence covers two open models, two query heads per layer for most operator-level results",
     r"The evidence covers two open models, inputs of up to 16K tokens, two query heads per layer for"
     "\n"
     r"most operator-level results",
     "S02 (decisions 1.3 item 5): abstract/intro/conclusion stated no input length; operator and end-to-end "
     "data are <=16K (setup.tex, e2e.tex; S55: end-to-end evidence limited to 16K)")
edit("appC-rho", "tex/appendix.tex",
     r"(Spearman $\rho=.95$ over the 64 layer medians)",
     r"(Spearman $\rho=.94$ over the 64 layer medians)",
     "S07: unrounded layer medians, no ties, rho = .9449 (results/round1/S07/spearman_ties/layer_rho.json)")
edit("dash-mech-heads", "tex/mechanism.tex",
     r"The same comparison over all 1{,}824 query-head--layer pairs of the two models",
     r"The same comparison over all 1{,}824 head-layer pairs of the two models",
     "claims_lint dash rule ('--' only in ranges); 'head-layer pairs' is the setup.tex term")
edit("dash-appC-caption", "tex/appendix.tex",
     r"\caption{\textbf{All 1{,}824 query-head--layer pairs against the two fixed heads}",
     r"\caption{\textbf{All 1{,}824 head-layer pairs against the two fixed heads}",
     "claims_lint dash rule")
edit("dash-e2e-keypairs", "tex/e2e.tex",
     r"The cost column counts the causal key--query pairs the representation keeps:",
     r"The cost column counts the causal key pairs the representation keeps:",
     "claims_lint dash rule; 'key pair' is defined in setup.tex (one query against one key)")


def wsre(s):
    return re.compile(r"\s+".join(re.escape(p) for p in s.split()))


def apply(root, dry=False):
    texts, rep = {}, []
    for e in E:
        p = os.path.join(root, e["file"])
        if e["file"] not in texts:
            texts[e["file"]] = open(p, encoding="utf-8").read()
        t = texts[e["file"]]
        mo = list(wsre(e["old"]).finditer(t))
        mn = list(wsre(e["new"]).finditer(t))
        if len(mn) == 1 and (len(mo) == 0 or e["old"] in e["new"] or wsre(e["old"]).search(e["new"])):
            rep.append((e["id"], "already", t.count("\n", 0, mn[0].start()) + 1))
        elif len(mo) == 1:
            a, b = mo[0].span()
            texts[e["file"]] = t[:a] + e["new"] + t[b:]
            rep.append((e["id"], "applied", t.count("\n", 0, a) + 1))
        else:
            rep.append((e["id"], "ERROR old x%d new x%d" % (len(mo), len(mn)), 0))
    if not dry:
        for f, t in texts.items():
            p = os.path.join(root, f)
            if open(p, encoding="utf-8").read() != t:   # leave unchanged files (and their mtimes) alone
                open(p, "w", encoding="utf-8").write(t)
    return rep, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--diff", default=None)
    a = ap.parse_args()
    before = {}
    for e in E:
        if e["file"] not in before:
            before[e["file"]] = open(os.path.join(a.root, e["file"]), encoding="utf-8").read()
    rep, texts = apply(a.root, dry=a.check)
    bad = [r for r in rep if r[1].startswith("ERROR") or (a.check and r[1] != "already")]
    for r in rep:
        print("%-28s %-22s line %d" % r)
    if a.diff and not a.check:
        with open(a.diff, "w") as f:
            for fn in before:
                f.writelines(difflib.unified_diff(before[fn].splitlines(True), texts[fn].splitlines(True),
                                                  "a/" + fn, "b/" + fn, n=0))
    print("edits: %d, errors/unapplied: %d" % (len(rep), len(bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
