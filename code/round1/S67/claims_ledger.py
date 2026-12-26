#!/usr/bin/env python3
"""S67: claims ledger v1 for the submission version (docs/planning/claims_ledger.md).

Builds the ledger from the manuscript (code/round1/S67/ledger_extract.py lists every sentence the
ledger must cover), attaches the annotation below whose anchor occurs in the sentence, validates
every evidence token, locates the nine reviewer-acknowledged strengths, runs code/tools/claims_lint.py
and code/tools/claims_check.py, and writes
  docs/planning/claims_ledger.md          (human-readable ledger v1; S65 extends it)
  results/round1/S67/claims_ledger.json   (machine-readable)
Exit 0 iff: every extracted sentence has an annotation, no row is 'unsupported', every evidence
token resolves, every strength is located, claims_lint and claims_check pass.

Evidence tokens: 'cc:<id>' (claims_check id, must PASS); 'label:<lab>' (\\label in tex/);
'hook:<Sxx>' (code/round1/repro_hooks/Sxx.sh exists); a repo path (results/..., code/..., docs/...,
data/..., figures/...; must exist; '::a::b' after a JSON path = key path that must resolve);
'claim:<json path>#<id>' (an id in that step's claims list); 'text:<note>' (no data needed:
definition, method description or structure).
Status: supported | narrowed (wording changed by S67, now supported) | descriptive | removed |
unsupported (must be 0).
"""
import argparse, glob, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import ledger_extract  # noqa: E402

E2E = "results/e2e_r2/fd_llama3b_16k/summary.json"
E2EQ = "results/e2e_r2/fd_qwen8b_16k/summary.json"
A2P = "results/diag/A2_paired.json"
B4 = "results/b4_test/aggregate.json"
S11 = "results/round1/S11/null_energy_mass.json"
S51 = "results/round1/S51/s51_numbers.json"
S53 = "results/round1/S53/numbers.json"

# (anchor, cls or None, scope qualifiers, evidence tokens, status, note)
A = []


def a(anchor, cls, scope, ev, status, note=""):
    A.append(dict(anchor=anchor, cls=cls, scope=scope, evidence=ev, status=status, note=note))


# ------------------------------------------------------------------------------------------ titles
a("High-Mass-Key Structure in Anchor-Tilted", "title", "structure is anchor-tilted; use in prefill only",
  ["docs/planning/decisions_round1.md", "results/round1/S02/title_rules_registration.json", "cc:mech.energy_mass"],
  "narrowed", "terminal candidate 6' (decisions 3.4); R0 satisfied, no T needed; replaces the 'Shadow of a Few Shared Keys' title")
a("Introduction", "title", "", ["text:section heading"], "descriptive")
a("Related Work", "title", "", ["text:section heading"], "descriptive")
a("Setting and Notation", "title", "", ["text:section heading"], "descriptive")
a("A Paradox: Right Directions, Little Gain", "title", "tested Taylor realizations, test split",
  ["cc:op.a2_paired", "cc:op.a2_means"], "supported", "P2 falls .0111/.0158, diagnostic .0496/.0481 (S69 branch A)")
a("Few Local Directions Draw Much of Their Energy from a Few High-Mass Keys", "title", "local directions; energy verb",
  ["cc:mech.energy_mass", "cc:mech.allhead", "docs/planning/decisions_round1.md"], "narrowed",
  "unconditional section-5 title (decisions §4); was 'Few Directions Come Largely from a Few Shared Keys' (T2 not met)")
a("The Anchor-Gated Representation at the Operator Level", "title", "", ["text:section heading"], "descriptive")
a("End-to-End Evaluation in the Full Model", "title", "", ["text:section heading"], "narrowed",
  "was 'Validation'; the section establishes no non-inferiority (e2e.tex)")
a("Conclusion", "title", "", ["text:section heading"], "descriptive")

# ------------------------------------------------------------------------------------------ abstract
a("In long-context prefill the cost of attention grows quadratically", "abstract", "prefill; two compression lines",
  ["label:prop:weighted", "text:background; cited in intro.tex"], "narrowed",
  "decision #7: 'applied to every key' instead of 'has to hold at every key'")
a("We built a careful version of the second program", "abstract", "second-order Taylor summary on locally tilted directions",
  ["text:method, setup.tex Few-direction summary"], "descriptive")
a("Across two models, 128 attention heads and thousands of query windows, we find a paradox", "abstract",
  "two models, 128 head-layer pairs, 5120 test windows", ["cc:setup.heads", "results/b4_test/aggregate.json::windows"], "supported")
a("The directions are right, yet the summary barely benefits from them", "abstract",
  "test split, global r=1 -> local r=8, P2 against the exact-exponential diagnostic",
  ["cc:op.a2_paired", "cc:op.a2_means", "results/diag/A2_decomposition.json::main_table_test"], "supported",
  "P2 improves .0111/.0158 while the diagnostic improves .0496/.0481; gap .0105 -> .0490 (Llama)")
a("In most of the 1{,}824 attention heads of the two models", "abstract",
  "most heads (all-head audit), two models; energy verb 'carry much of'; 'largely share' (S39)",
  ["cc:mech.allhead", "cc:mech.energy_mass", "results/round1/S39/rowseg.json", "results/round1/S25/b7_shared/relative_capture_test.json"],
  "narrowed", "'the whole block shares' -> 'the queries of a block largely share' (captured mass median .89/.77, most but not all)")
a("We therefore compute those keys exactly and replace the rest of the history by one state", "abstract",
  "method", ["label:eq:remainder", "label:eq:anchor"], "descriptive")
a("Inside both full models, on five long-context tasks, keeping a quarter of the history", "abstract",
  "both full models, five tasks, m=N/4, four look-ahead rows, 32-query prefill blocks, key-pair cost",
  ["cc:e2e.gap4", "cc:e2e.ci_low", "cc:e2e.gap1", "cc:e2e.cost", "hook:S51"], "supported")
a("A strictly causal selector with the same four rows recovers", "abstract",
  "registered runs; chunked prefill scope; drop comparison at m=N/4",
  ["cc:e2e.causal_recovered", S51 + "::numbers", "results/round1/S33/s33_analysis.json", "hook:S51"], "supported",
  "misses the 5-point margin (-5.1/-8.0, lower bounds -11.4/-12.5); drop at N/4: none of four intervals excludes 0")
a("We report operator-level error and key-pair cost, not wall-clock speedups", "abstract", "scope disclosure; measured unfused times",
  ["label:app:timing", "results/round1/S54/s54_numbers.json::decision::operating_point_min_layer_over_dense", "hook:S54"], "supported",
  "S54 added '(our unfused implementation is slower than dense attention)': every L=32, m=N/4 configuration of S45 is 11-66x dense (App. G.2)")

# ------------------------------------------------------------------------------------------ contributions
a("A paradox and its diagnosis", "contribution", "Taylor-polynomial summary; same directions",
  ["cc:op.a2_paired", "label:prop:weighted"], "narrowed", "'approximating the kernel at every key' -> 'applying one approximation to every key' (decision #7)")
a("A mechanism and four lines of evidence for it", "contribution",
  "most heads, two models; energy verb; co-variation across layers and windows",
  ["cc:mech.energy_mass", "cc:mech.allhead", "cc:mech.covar", "cc:mech.partial", "label:prop:decomp", "hook:S39"], "narrowed",
  "'a query block shares' -> 'the queries of a block largely share' (S39)")
a("The anchor-gated representation and its operator-level accuracy", "contribution", "operator level, test split",
  ["cc:op.gate", "hook:S43", "label:tab:operator"], "supported")
a("An end-to-end check inside two full models", "contribution", "look-ahead within the block stated; registered causal runs",
  ["cc:e2e.gap4", "cc:e2e.gap1", "cc:e2e.causal_recovered", "hook:S51"], "supported")

# ------------------------------------------------------------------------------------------ captions
a("Much of the local low-dimensional structure that kernel approximations chase", "caption",
  "energy verb; 'largely share'; exact set 1/128 (operator) and 1/4 (end to end)",
  ["cc:mech.energy_mass", "results/round1/S39/rowseg.json", "label:prop:weighted"], "narrowed",
  "decision #7 in (a); 'state budget' -> numbers stored per block; 'whole query block shares' -> 'queries of a block largely share'")
a("Better directions pay off mainly when the exponential is taken exactly", "caption", "development split, both models",
  ["figures/make_figures.py", "results/b0/aggregate.json", "cc:op.a2_paired", "hook:S29"], "supported", "whitelist W17")
a("Few-direction error and few-key error rise and fall together across all 64 layers", "caption",
  "64 layers; dev (a), test (b), dev (c)",
  ["figures/make_figures.py", "results/round1/S07/spearman_ties/layer_rho.json", "cc:mech.covar", S11, "hook:S29"], "supported",
  "layer-level rho .94 (S07); whitelist W12")
a("Operator-level error (L2/Vmax) on the test split, cluster means", "caption", "test split; resources at N=16,352",
  ["results/round1/S43/s43_numbers.json", "results/cost/cost_ledger.json", "hook:S43"], "supported")
a("End-to-end task scores in the full model", "caption", "m=N/4; dagger = look-ahead; registered arms",
  [S51, "hook:S51", E2E, E2EQ], "supported")
a("End-to-end results, both models. (a) Task score against the key-pair cost account", "caption", "",
  ["figures/make_figures.py", S51, "hook:S31", "hook:S51"], "supported")
a("on the test split} at $m = N/128$ and $r = 8$: median [10th, 90th percentile]", "caption", "test split, m=N/128, r=8",
  ["results/round1/S52/s52_variance.json", "label:prop:restricted", "hook:S52"], "supported")
a("Subspace dimension sweep across $r", "caption", "development split, 5120 windows",
  ["results/b0/aggregate.json", "figures/make_appendix_figures.py", "results/diag/A2_paired.json::dev"], "supported",
  "'barely better than a P2 summary on the global basis': local vs global P2 within 1% (Llama) and 4-8% (Qwen), S01 ledger d.r_sweep_p2")
a("Subspace dimension sweep on the development split.} Error is mean", "caption", "development split",
  ["results/b0/aggregate.json", "results/round1/S01/number_ledger.json"], "supported")
a("Separable realizations on the local $r=8$ coordinates, test split", "caption", "tested realizations, test split",
  ["results/round1/S40/s40_numbers.json", "results/round1/S21/e3_kernels/aggregate.json", "hook:S40"], "supported")
a("Pointwise error of the positive polynomials, and where $t$ falls", "caption", "test windows, local r=8",
  ["results/round1/S40/s40_numbers.json", "figures/make_appendix_figures.py", "hook:S40"], "supported")
a("Error against the floats kept per block, test split", "caption", "test split, quarter and final windows",
  ["results/round1/S40/frontier.json", "hook:S40"], "supported")
a("What a pointwise guarantee costs, and the weighted error of the Taylor polynomials", "caption", "r=8, 10% relative error",
  ["results/round1/S50/s50_numbers.json", "results/round1/S50/degree_table.json"], "supported")
a("Architecture-wide attention geometry across network depth", "caption", "dev layer medians, 64 layers",
  ["results/b0/aggregate.json::layer_table", "results/round1/S07/spearman_ties/layer_rho.json"], "supported")
a("Representative layer statistics across network depth", "caption", "dev layer medians",
  ["results/b0/aggregate.json::layer_table"], "descriptive")
a("Restricted basis: energy against mass, and dependence on the dimension", "caption", "dev (a), test (b-d)",
  [S11, "results/round1/S22/aggregate.json", "hook:S38"], "supported")
a("Restricted, full-history and global bases per head-layer pair", "caption", "128 fixed head-layer pairs, test",
  ["results/round1/S12/aggregate.json", "hook:S38"], "descriptive")
a("Restricted basis and equal-$m$ controls", "caption", "test, m=N/128, r=8",
  ["results/round1/S22/aggregate.json", "claim:results/round1/S38/s38_numbers.json#sec51.lev", "hook:S38"], "supported")
a("Head-layer pairs where the restricted basis loses most", "caption", "test, per pair", ["results/round1/S12/aggregate.json", "hook:S38"], "descriptive")
a("All 1{,}824 head-layer pairs against the two fixed heads", "caption", "all query heads, test",
  [S53, "hook:S53"], "supported", "'query-head--layer' -> 'head-layer' (dash rule)")
a("All query heads against the two fixed heads", "caption", "criteria fixed before the run", [S53, "results/round1/S53/prereg.json", "hook:S53"], "supported")
a("Within-block error and key overlap by distance from the anchor (development split", "caption", "dev, L=256",
  ["results/round1/S13", "results/b1/aggregate.json", "hook:S29"], "supported")
a("Within-block error by distance from the anchor.} Rows of the", "caption", "quarter position, m=N/64",
  ["results/round1/S39/rowseg.json", "hook:S39"], "supported")
a("Captured history mass, persistence of the anchor's keys", "caption", "test, 32-query blocks, m=N/128",
  ["results/round1/S39/figure_data.json", "results/round1/S25/b7_shared/relative_capture_test.json", "hook:S39"], "supported")
a("Analytical decomposition of remainder error and tail amplification", "caption", "dev, 5120 windows",
  ["results/b2/aggregate.json", "label:prop:decomp", "results/round1/S01/number_ledger.json"], "supported")
a("Counterfactual remainder decomposition across budgets", "caption", "dev; diagnostic is a projection-only reference",
  ["results/b2/aggregate.json"], "descriptive")
a("Bounds and estimates against measured values", "caption", "test, rows after the first of each block",
  ["results/round1/S59/s59_numbers.json", "results/round1/S42", "hook:S59"], "supported")
a("Centering the remainder (test split)", "caption", "test; diagnostics costed", ["results/round1/S43/s43_numbers.json", "hook:S43"], "supported")
a("The remainder against dropping under four error measures", "caption", "test, m=N/128, same exact set",
  ["results/round1/S43/s43_numbers.json", "results/round1/S24", "hook:S43"], "supported")
a("The remainder against dropping at equal cost", "caption", "test; kp and MAC accounts", ["results/round1/S43/s43_numbers.json", "hook:S43"], "supported")
a("Per-task end-to-end evaluation across five benchmark tasks", "caption", "200 inputs <=16K per model",
  ["results/round1/S08/pertask_stats.json", "figures/make_appendix_figures.py", "hook:S31"], "supported")
a("All eight arms of the reported run, on inputs of up to 16K tokens", "caption", "e2e_r2 run",
  ["results/round1/S31/s31_numbers.json", E2E, E2EQ, "hook:S31"], "supported")
a("Same exact-set size, zero-order remainder minus drop", "caption", "same m; first run and e2e_r2",
  ["results/round1/S08/remainder_vs_drop.json", "hook:S31"], "supported")
a("Arms of the registered runs", "caption", "registered runs", [S51, "hook:S51"], "supported")
a("Zero-order remainder minus drop at $m = N/4$", "caption", "registered runs", [S51, "hook:S51"], "supported")
a("Strictly causal selectors} (registered run", "caption", "registered run; cost .393/.392", [S51, "results/round1/S33/s33_analysis.json", "hook:S51"], "supported")
a("Arithmetic cost across lengths $N$", "caption", "m=N/4, d=d_v=128", ["results/cost/cost_ledger.json", "code/tools/cost_ledger.py", "hook:S09"], "supported")
a("Measured times of one gated layer in our unfused implementation", "caption", "unfused reference, one H100, L=32, m=N/4; not a deployable kernel",
  ["results/efficiency/microbench.json", "results/round1/S54/s54_numbers.json::tables::tab_app_microbench", "hook:S54", "hook:S45"], "supported")
a("Prefill times recorded with the end-to-end run", "caption", "e2e_r2 fp32 reference implementation; not a time to first token",
  ["results/efficiency/e2e_timing.json", "results/round1/S54/s54_numbers.json::tables::tab_app_e2e_timing", "hook:S54", "hook:S45"], "supported")
a("Exponent $\\alpha$ of $m_\\varepsilon(N) \\propto N^{\\alpha}$ on long synthetic inputs", "caption", "operator level, synthetic, 24 inputs, <=128K (Qwen 32K)",
  ["results/round1/S37/aggregate.json", "results/round1/S54/s54_numbers.json::tables::tab_app_budget_long", "hook:S54", "hook:S37"], "supported")
a("Exact budget, its cost and the error at a fixed $m$ on long synthetic inputs", "caption", "operator level, synthetic, relative L2 .05; m = 1024",
  ["results/round1/S37/aggregate.json", "results/cost/cost_ledger.json", "figures/make_appendix_figures.py", "hook:S54"], "supported")
a("Exact budget for a fixed operator error against history length", "caption", "<=16K, relative L2 .05",
  ["results/round1/S27/aggregate.json", "results/round1/S46/app_g_numbers.json", "hook:S46"], "supported")
a("Paired comparisons of \\cref{sec:gated} on the 20 test items", "caption", "20 test items", ["results/round1/S43/s43_numbers.json", "hook:S43"], "supported")
a("Per-item differences behind the paired comparisons", "caption", "test", ["results/round1/S43/item_dots.json", "hook:S43"], "descriptive")
a("Component-by-component comparison, part 1", "caption", "versions and sections of each paper",
  ["results/round1/S70/related_table.json", "docs/planning/baseline_specs.md", "hook:S70"], "supported")
a("Component-by-component comparison, part 2", "caption", "cost .300/.393 from e2e_r2", ["results/round1/S70/table_core.json", "cc:e2e.cost", "hook:S70"], "supported")

# ------------------------------------------------------------------------------------------ section first / last
a("In long-context prefill the cost of attention grows quadratically with the prompt length, and compression starts",
  "sec-first", "", ["text:background"], "descriptive")
a("Our claim is about which components the structure calls for", "sec-last", "positioning A",
  ["docs/planning/decisions_round1.md"], "supported")
a("One established line of work reduces attention cost", "sec-first", "", ["text:background"], "descriptive")
a("Our contributions are diagnostic and explanatory", "sec-last", "two models; energy verb; 'largely share'",
  ["cc:mech.energy_mass", "label:prop:decomp", "results/round1/S70/related_table.json"], "narrowed", "'block-shared keys' -> high-mass keys largely shared (S39)")
a("We study two open-weight decoder models", "sec-first", "", ["data/structure_campaign_20260910/models/llama.json", "cc:setup.heads"], "descriptive")
a("The ingredients of the representation have precedent", "sec-last", "", ["results/round1/S70/related_table.json"], "supported")
a("The few-direction summary of \\cref{sec:setup} makes two separate bets", "sec-first", "test split", ["text:method"], "descriptive")
a("The output error is bounded by the kernel error weighted by anchor mass", "sec-last",
  "median window; 10% relative error; exact realizations",
  ["label:prop:weighted", "label:rem:pointwise", "results/round1/S50/s50_numbers.json"], "supported")
a("\\Cref{sec:paradox} shows that an exact-exponential reference on a few local directions has low error", "sec-first",
  "tested realizations with <=495 block states", ["results/round1/S40/s40_numbers.json", "hook:S40"], "supported")
a("Second, the exact-exponential diagnostics are projection-only references", "sec-last", "<=495 block states",
  ["results/round1/S40/s40_numbers.json", "hook:S40"], "supported")
a("Following the evidence of \\cref{sec:mechanism}, we drop pointwise polynomial approximations", "sec-first",
  "'largely share'", ["results/round1/S39/rowseg.json"], "narrowed", "'shared keys' -> high-mass keys largely shared; non-comparative 'budget' removed")
a("tests the representation inside the full model, where a single anchor row turns out", "sec-last",
  "strictly causal reading stated", ["cc:e2e.gap1", "cc:e2e.causal_recovered"], "supported")
a("measures one head and one query window at a time", "sec-first", "", ["text:structure"], "descriptive")
a("Representative queries already drive prompt-window and prefill key selection", "sec-last",
  "most but not all; sink on Llama; final block", ["results/round1/S39/rowseg.json", "hook:S39"], "supported")
a("In the two models, and in most of their query heads, much of the local low-dimensional structure", "sec-first",
  "most heads; energy verb; 'largely share'", ["cc:mech.allhead", "cc:mech.energy_mass", "results/round1/S39/rowseg.json"], "narrowed",
  "'can be traced to' (attribution, needs T2) -> 'is carried by' (energy class)")
a("Four steps follow: a matched comparison with those methods", "sec-last", "future work", ["text:future work"], "descriptive")
a("We fix a single attention head with queries and keys", "sec-first", "", ["text:definitions"], "descriptive")
a("only as a sufficient condition", "sec-last", "", ["label:prop:bounded", "results/round1/S59/s59_numbers.json"], "supported")
a("showed that at subspace dimension $r=8$, local covariance directions carry strong structural signal", "sec-first",
  "exact exponential vs P2", ["results/b0/aggregate.json", "results/diag/A2_decomposition.json"], "supported")
a("Finally, a small output error does not require a pointwise guarantee", "sec-last", "test, m=N/128",
  ["label:prop:weighted", "results/round1/S50/s50_numbers.json"], "supported")
a("sorts all 64 layers by effective support size", "sec-first", "", ["results/b0/aggregate.json::layer_table"], "descriptive")
a("Finally, the ratio between the history mass that the anchor's top $N/128$ keys capture", "sec-last", "",
  [S53, "hook:S53"], "supported")
a("Key selection for a block of $L$ queries is guided by a single anchor query", "sec-first", "", ["text:setting"], "descriptive")
a("A strictly causal anchor, the query just before the block, leaves about the same mass", "sec-last", "dev, N/128 and N/64",
  ["results/round1/S13", "hook:S39"], "supported")
a("decomposed the output error into a value mean error term", "sec-first", "", ["label:prop:decomp"], "descriptive")
a("FWE items carry a large part of the advantage of the remainder there", "sec-last", "equal cost, single anchor",
  ["results/round1/S43/s43_numbers.json", "hook:S43"], "supported")
a("reported overall task scores and relative question errors", "sec-first", "", ["text:structure"], "descriptive")
a("The generated answers were not part of this test", "sec-last", "", [S51, "results/e2e_r3/causality_tests.json"], "descriptive")
a("We count the multiply-accumulates (MACs) of the matrix products per block", "sec-first", "", ["code/tools/cost_ledger.py"], "descriptive")
a("They do not show that a given fraction of the history preserves task scores at these lengths", "sec-last",
  "operator level, synthetic inputs; S54 appended app:budget_long, so this is now the last sentence of App. G",
  ["label:app:budget_long", "text:scope statement"], "descriptive")
a("All operator and end-to-end experiments were executed on open-weight foundation models", "sec-first", "",
  ["data/structure_campaign_20260910/models/llama.json", "data/structure_campaign_20260910/models/qwen.json"], "descriptive")
a("All these intervals and tests describe the 20 items we have", "sec-last", "20 items", ["results/round1/S43/s43_numbers.json"], "supported")
a("compares the two selectors of this paper, the block-first row alone", "sec-first", "", ["results/round1/S70/related_table.json"], "descriptive")
a("Distance from the reference point does apply to us", "sec-last", "e2e single anchor", [S51, "cc:e2e.relq"], "supported")

# ------------------------------------------------------------------------------------------ conclusion
a("In the two models, and in most of their query heads, much of the local low-dimensional structure", "conclusion",
  "most heads; energy verb; 'largely share'", ["cc:mech.allhead", "cc:mech.energy_mass", "results/round1/S39/rowseg.json"], "narrowed",
  "'can be traced to' (attribution, needs T2) -> 'is carried by' (energy class); same sentence as sec-first of the conclusion")
a("Four steps follow: a matched comparison with those methods", "conclusion", "future work", ["text:future work"], "descriptive")
a("The anchor distribution concentrates on them, and they carry much of the energy", "conclusion", "energy verb",
  ["cc:mech.energy_mass"], "supported")
a("This statement makes two predictions that the data could have contradicted", "conclusion", "", ["text:structure"], "descriptive")
a("The first is about geometry", "conclusion", "diagnostic error (not subspace)",
  ["results/b4_test/aggregate.json::levels", "cc:op.restricted"], "narrowed", "added 'in diagnostic error' (S38: T2 not met)")
a("It does, on the test split, for both models, and over all 1{,}824 query heads", "conclusion", "all query heads, test",
  ["cc:mech.allhead", "hook:S53"], "supported")
a("The second is about what to build", "conclusion", "", ["text:design statement"], "narrowed", "'the shared keys' -> 'the high-mass keys'")
a("That representation reaches an operator error far below that of the few-direction summary", "conclusion", "operator level, m=N/128",
  ["cc:op.gate"], "supported")
a("Inside the full models we test it with a stronger selector than at the operator level", "conclusion",
  "look-ahead; m=N/4; key-pair cost", ["cc:e2e.gap4", "cc:e2e.gap1", "cc:e2e.cost"], "narrowed", "'choosing the shared set' -> 'choosing the exact set'")
a("With the same selector and an eighth of the history kept exactly, the loss grows", "conclusion", "m=N/8",
  ["cc:e2e.gap_n8"], "supported", "whitelist W15")
a("A strictly causal selector with the same four rows recovers 8.7 and 15.8 of the 12.3", "conclusion", "registered runs",
  ["cc:e2e.causal_recovered"], "supported")
a("At a quarter of the history, dropping the unselected keys instead of keeping the mean state", "conclusion",
  "m=N/4, registered runs, same m and equal MACs", [S51, "hook:S51"], "supported")
a("The cost we report counts key pairs", "conclusion", "key-pair count; unfused reference slower than dense; order unchanged",
  ["label:app:timing", "results/round1/S54/s54_numbers.json::decision::operating_point_min_layer_over_dense", "label:app:cost_ledger", "hook:S54"],
  "supported", "S54: S45 microbenchmark, every L=32, m=N/4 configuration slower than the fastest dense kernel")
a("At a fixed operator error the exact-set size grew more slowly than the history", "conclusion",
  "operator level, synthetic inputs <=128K (Qwen 32K), relative L2 .05; per-layer error, not a task score",
  ["results/round1/S37/aggregate.json::decision", "results/round1/S54/s54_numbers.json::decision::alpha_main_all_upper_below_0.9",
   "label:app:budget_long", "hook:S54"], "supported", "S37 decision 'sublinear' (every main-fit CI upper end < 0.9); Llama 1K-16K slope 0.96 [0.94, 0.97]")
a("The evidence has limits, set out in \\cref{sec:setup}, and the parts of the representation have precedents", "conclusion",
  "", ["results/round1/S70/related_table.json"], "supported")

# ------------------------------------------------------------------------------------------ P2 across directions (S65 3''')
a("Keeping only those leading directions, but exponentiating the projected interaction exactly, is accurate", "p2-direction",
  "local r=8 vs global basis", ["cc:op.p2_diag", "results/diag/A2_decomposition.json::main_table_test"], "supported",
  "median 4.06% local vs 4.48% global P2 (paradox.tex)")
a("The better the directions, the wider the gap", "p2-direction", "global r=1 -> local r=8, test",
  [A2P + "::test::pairs::global.r1->local_tilted.r8::llama::with_anchor::mean_dE_P2::ci95", "cc:op.a2_paired"], "supported",
  "the gap grows; P2 still falls on average (CI < 0)")
a("Better directions capture larger interaction magnitudes", "p2-direction", "truncation-term growth with r",
  ["results/diag/A2_decomposition.json::candidate_residual_medians_test"], "supported", "whitelist W16")
a("The directions are right, yet the summary barely benefits from them", "p2-direction", "as abstract:4",
  ["cc:op.a2_paired", A2P + "::test::pairs::global.r1->local_tilted.r8::qwen::with_anchor::mean_dE_P2::ci95"], "supported")
a("It isolates the error caused by the omitted directions, but it is a projection-only reference", "p2-direction",
  "10.2% of test rows at local r=8", ["results/round1/S01/number_ledger.json", "label:app:r_sweep"], "supported")
a("The gap, not the operator's error, grows with the quality of the directions", "p2-direction", "test, global r=1 -> local r=8",
  ["cc:op.a2_means", "cc:op.p2_diag"], "supported")
a("Rows whose directions suffice under the diagnostic but whose delivered error exceeds", "p2-direction", "test",
  ["results/diag/A2_decomposition.json::direction_ok_poly_kills_test"], "supported")
a("Both numbers rise because the diagnostic improves much faster than the operator", "p2-direction", "negation (branch A)",
  ["cc:op.a2_paired", A2P + "::branch::branch"], "supported", "whitelist W18")
a("On the same rows, moving from global $r=1$ to local $r=8$ lowers the error of $P_2$", "p2-direction",
  "test, with-anchor means; row shares over rows 1-31",
  [A2P + "::test::pairs::global.r1->local_tilted.r8::llama::row_fractions_rows_1_31::p_diag_falls_P2_rises", "cc:op.a2_paired"], "supported")
a("The smaller steps on the test split behave like the step from global", "p2-direction", "test descriptive pairs",
  [A2P + "::test::pairs::local_tilted.r4->local_tilted.r8", "hook:S69"], "supported")
a("the mean error of $P_2$ falls by $.0043$", "p2-direction", "test descriptive pairs",
  [A2P + "::test::pairs::local_tilted.r1->local_tilted.r8", "hook:S69"], "supported")
a("For each of these steps the diagnostic error falls while the error of $P_2$ rises on", "p2-direction", "rows 1-31",
  [A2P + "::test::pairs::global.r8->local_tilted.r8", "hook:S69"], "supported")
a("On the development split, from local $r=1$ to $r=16$", "p2-direction", "dev, b0 windows", [A2P + "::dev", "hook:S69"], "supported")

# ------------------------------------------------------------------------------------------ DIRECT sentences (S47 note, S75)
a("Replacing that remainder by a $P_2$ summary on a few local directions lowers the error further at the same exact-set size",
  "direct-s75", "same exact-set size (not equal MACs)",
  ["results/round1/S75/aggregate.json::judgment::verdict", "cc:op.remainder_variants"], "narrowed",
  "added 'at the same exact-set size' (S75 verdict (ii): holds at same m and same stored numbers, not at equal MACs)")
a("A richer low-rank term also helps once the exact columns are in place, at the same exact-set size", "direct-s75",
  "same exact-set size", ["results/round1/S75/aggregate.json::same_m", "cc:op.remainder_variants"], "narrowed", "as above")
a("Our results therefore agree with the complementarity of sparse and low-rank terms", "direct-s75",
  "the low-rank term on every key loses", ["results/round1/S75/aggregate.json::judgment", "cc:op.p2_diag"], "supported",
  "S75 standalone_vs_gate: standalone P2 worse than the gate in all 16 combinations at equal storage and equal MACs")
a("This suggests a design rule", "direct-s75", "same exact-set size; cost of forming the directions stated",
  ["results/round1/S75/aggregate.json::judgment::verdict", "results/round1/S43/s43_numbers.json"], "narrowed",
  "added 'at the same exact-set size' and the cost of the local directions; 'state budget' -> numbers stored per block")


# ------------------------------------------------------------------------------------------ reviewer strengths (9)
STRENGTHS = [
    ("1 separation of the diagnostic from its realization (Sec. 4) and the r sweep", "tex/paradox.tex",
     "We call this the \\emph{exact-exponential diagnostic}", "tex/appendix.tex", "\\label{tab:app_r_sweep}"),
    ("2 float64 re-check of the stored errors", "tex/paradox.tex", "in float64 for four windows", None, None),
    ("3 Prop. 1 decomposition (pi under the full causal softmax, C1)", "tex/mechanism.tex", "\\label{prop:decomp}",
     "tex/mechanism.tex", "All masses below are taken under the full causal softmax"),
    ("4 Table 1 ablation at the same H and m: drop, zero-order, exact-exponential remainder", "tex/gated.tex",
     "gate $1/128$ $+$ drop", "tex/gated.tex", "gate $1/128$ $+$ local $r=8$ exact remainder (diagnostic)"),
    ("5 all layers and heads end to end, with question-row errors", "tex/e2e.tex",
     "We now run the anchor-gated", "tex/e2e.tex", "The question rows explain the difference"),
    ("6 paired cluster bootstrap within task, by item", "tex/setup.tex", "cluster bootstrap that resamples items within a task",
     "tex/appendix.tex", "\\label{app:item_sensitivity}"),
    ("7 disclosure of the single-anchor failure (Table 2)", "tex/e2e.tex", "With one anchor and $m$ equal to a quarter of the history",
     "tex/abstract.tex", "against losses of 12.3 and 21.2 points"),
    ("8 prefill only, full KV cache kept, no GPU timing, and the limits paragraph", "tex/e2e.tex",
     "it keeps the full KV cache and saves neither cache memory nor decoding work", "tex/e2e.tex", "Finally, we timed no optimized kernel"),
    ("9 reproduction details of App H", "tex/appendix.tex", "\\label{app:protocol}", "tex/appendix.tex", "Model checkpoints and hardware environment"),
]


# ------------------------------------------------------------------------------------------ S06 sentences (landed by S67)
S06_SENT = [
    ("COBS first sentence (related.tex, 'Second, COBS')", "tex/related.tex", "ranks key blocks by a second-order cumulant estimate of their",
     "COBS v1 (arXiv, pinned by S06) \u00a74 (expansion at the query origin q = 0), \u00a77.7 (calibrated reference query: 32k RULER .8238 -> .8100; reasons: tilted moments shared by the G query heads of a KV group, needle queries far from q0); refresh frequency of q0 not stated in the paper, so 'refreshed for every block' describes only our anchor; per-head state: anchor_gate.py:442-449",
     "results/round1/S06/sentence_audit.json"),
    ("MInference/FlexPrefill clause (related.tex)", "tex/related.tex", "structured patterns whose indices are estimated online for",
     "MInference v2 \u00a73.2 (online index build per input), FlexPrefill v1 \u00a73 (pattern and budget chosen per input); QuoKA v1 \u00a73.1", "results/round1/S06/sentence_audit.json"),
    ("MuSe/COBS sentence (related.tex)", "tex/related.tex", "MuSe summarizes key clusters by centroids exponentially tilted",
     "MuSe v4 \u00a73.1-3.2 and App. B (dipole only an alternative); COBS v1 \u00a74, \u00a75.2", "results/round1/S06/sentence_audit.json"),
    ("Approximation Rank sentence (related.tex)", "tex/related.tex", "separates the support geometry of",
     "approxrank2026 pinned to v1 (S05 1.1 / S06): support geometry vs softmax-visible interaction dimension", "results/round1/S06/sentence_audit.json"),
    ("precedent sentence (mechanism.tex, section 5.1 end)", "tex/mechanism.tex", "Expansions around tilted key distributions have precedent in MuSe",
     "MuSe v4 \u00a73.1 / App. B; COBS v1 \u00a74-\u00a75.2 and \u00a77.7", "results/round1/S06/sentence_audit.json"),
]

# ------------------------------------------------------------------------------------------ open items of round1.md 3.5 in the submission version
OPEN = [
    ("App H conditional clause on the supplementary material ('which we provide as anonymized supplementary material together with the frozen inputs, the per-input result files and the aggregation scripts')",
     "holds: S17 built v0 (results/round1/S17/package_record.json), which contains the scoring code, the frozen inputs, both end-to-end runs' unit JSONs and the aggregation scripts; clause kept",
     "results/round1/S17/package_record.json"),
    ("Other supplementary-material clauses: App A unit tests ('the tests are part of the supplementary material'), App F/e2e registration note, SHA-256 and analysis code, App G cost_propE.py",
     "NOT in v0 (v0 holds only archived code; round-1 code is S66's): they hold only once S66 builds the final package with code/anchor/tests_theory_identities.py, docs/research_notes/17a,17b + code/round1/S18/prereg_analysis.py + run bindings + results/e2e_r3/causality_tests.json, code/tools/cost_propE.py/cost_ledger.py/propE_bruteforce.py; if the paper is submitted with v0 only, delete these clauses (fallback of the S67 spec)",
     "results/round1/S17/package_record.json"),
    ("In-figure titles (S29: fig_layers, fig_gating, fig_app_r_sweep, fig_app_block_stability; S31/S51: fig_e2e, fig_app_e2e_tasks)",
     "landed by S29/S31/S51; claims_lint scans every set_title/xlabel/ylabel/suptitle/text string of figures/*.py: 0 violations (one whitelisted title, W17)",
     "hook:S29"),
    ("related.tex method descriptions (COBS, QuoKA, MuSe, MInference/FlexPrefill, approxrank) and mechanism.tex precedent sentence",
     "landed by S67 from S06 sentence_audit (table below)", "results/round1/S06/sentence_audit.json"),
    ("Pointwise framing sentences (round1.md section 6 item 7)", "landed by S67: abstract, intro (twice), Fig. 1 panel (a), note and caption, contribution 1", "docs/planning/decisions_round1.md"),
    ("Submission title and section-5 title", "landed by S67 (decisions 3.4): 6' and the unconditional section-5 title", "docs/planning/decisions_round1.md"),
    ("Intro Hybrid / co-vary sentence", "unchanged ('co-vary', not one resource); section 5.2 now carries the S41 branch (C) result (partial rank correlation .808/.809)", "results/round1/S41/b7_covariation/aggregate.json"),
    ("App C layer rho", "S07: .95 -> .94 (unrounded medians, no ties, .9449)", "results/round1/S07/spearman_ties/layer_rho.json"),
    ("'high-probability keys' terminology (mechanism.tex, related)", "already 'high-mass keys' everywhere (0 hits for 'high-probability' in tex/)", "text:grep"),
    ("TODO-verify references (user rule: bibliography later)", "see section 5 (counts); bib/references.bib not edited", "docs/planning/references_to_add.md"),
]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def resolve_json(path, keys):
    d = json.load(open(os.path.join(REPO, path)))
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and k.isdigit():
            d = d[int(k)]
        else:
            raise KeyError(k)
    return d


def check_token(tok, labels, cc_status, texall):
    if tok.startswith("text:"):
        return True, ""
    if tok.startswith("cc:"):
        st = cc_status.get(tok[3:])
        return st == "PASS", "claims_check %s" % st
    if tok.startswith("label:"):
        return tok[6:] in labels, ""
    if tok.startswith("hook:"):
        return os.path.exists(os.path.join(REPO, "code/round1/repro_hooks/%s.sh" % tok[5:])), ""
    if tok.startswith("claim:"):
        path, cid = tok[6:].split("#")
        d = json.load(open(os.path.join(REPO, path)))
        cl = d.get("claims", []) if isinstance(d, dict) else d
        return any(isinstance(c, dict) and c.get("id") == cid for c in cl), ""
    parts = tok.split("::")
    path = parts[0]
    if not glob.glob(os.path.join(REPO, path)):
        return False, "missing file"
    if len(parts) > 1:
        try:
            resolve_json(path, parts[1:])
        except Exception as e:  # noqa
            return False, "key %s" % e
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-root", default=REPO)
    ap.add_argument("--md", default=os.path.join(REPO, "docs/planning/claims_ledger.md"))
    ap.add_argument("--json", default=os.path.join(REPO, "results/round1/S67/claims_ledger.json"))
    ap.add_argument("--no-write", action="store_true", help="do not write the ledger md/json")
    ap.add_argument("--lint-dir", default=None, help="where claims_lint writes its json/md and the budget report "
                    "(default results/round1/S67)")
    a_ = ap.parse_args()
    items = ledger_extract.extract(a_.tex_root)
    texall = {os.path.relpath(p, a_.tex_root): open(p, encoding="utf-8").read()
              for p in glob.glob(os.path.join(a_.tex_root, "tex", "*.tex"))}
    texall["main.tex"] = open(os.path.join(a_.tex_root, "main.tex"), encoding="utf-8").read()
    labels = set(re.findall(r"\\label\{([^}]*)\}", "\n".join(texall.values())))
    # claims_check and claims_lint
    import claims_check  # noqa: E402
    cc_out, cc_fail = claims_check.run(REPO, quiet=True, texroot=a_.tex_root)
    cc_status = {r["id"]: r["status"] for r in cc_out}
    ldir = a_.lint_dir or os.path.join(REPO, "results/round1/S67")
    os.makedirs(ldir, exist_ok=True)
    lint_json = os.path.join(ldir, "claims_lint.json")
    lint_rc = subprocess.call([sys.executable, os.path.join(REPO, "code/tools/claims_lint.py"), "--repo", a_.tex_root,
                               "--words", os.path.join(REPO, "code/tools/claims_lint_words.txt"),
                               "--whitelist", os.path.join(REPO, "code/tools/claims_lint_whitelist.tsv"),
                               "--json", lint_json, "--md", os.path.join(ldir, "claims_lint.md"),
                               "--budget-json", os.path.join(ldir, "budget_report.json"), "--quiet"],
                              stdout=subprocess.DEVNULL)
    lint = json.load(open(lint_json))["summary"]
    rows, uncovered, bad_ev, used = [], [], [], set()
    for it in items:
        txt = norm(it["text"])
        hit = None
        for k, an in enumerate(A):
            if (an["cls"] in (None, it["cls"])) and norm(an["anchor"]) in txt:
                hit = (k, an)
                break
        if hit is None:
            uncovered.append(it)
            continue
        used.add(hit[0])
        an = hit[1]
        evs = []
        for tok in an["evidence"]:
            ok, why = check_token(tok, labels, cc_status, texall)
            evs.append(dict(token=tok, ok=ok, why=why))
            if not ok:
                bad_ev.append((it["id"], tok, why))
        rows.append(dict(item=it, scope=an["scope"], evidence=evs, status=an["status"], note=an["note"]))
    unsupported = [r for r in rows if r["status"] == "unsupported"]
    unused = [A[k]["anchor"] for k in range(len(A)) if k not in used]
    # strengths
    st_rows, st_missing = [], []
    for name, f1, an1, f2, an2 in STRENGTHS:
        locs = []
        for f, an in ((f1, an1), (f2, an2)):
            if not f:
                continue
            t = texall.get(f, "")
            i = t.find(an)
            if i < 0:
                mm = re.search(r"\s+".join(re.escape(x) for x in an.split()), t)
                i = mm.start() if mm else -1
            if i < 0:
                st_missing.append((name, f, an))
            else:
                locs.append("%s:%d" % (f, t[:i].count("\n") + 1))
        st_rows.append(dict(strength=name, locations=locs))
    s06_rows = []
    for name, f, an, src, ev in S06_SENT:
        t = texall.get(f, "")
        mm = re.search(r"\s+".join(re.escape(x) for x in an.split()), t)
        s06_rows.append(dict(sentence=name, location=("%s:%d" % (f, t[:mm.start()].count("\n") + 1)) if mm else None,
                             source=src, evidence=ev))
        if not mm:
            st_missing.append((name, f, an))
    todo = None
    bbl = os.path.join(a_.tex_root, "build", "main.bbl")
    if os.path.exists(bbl):
        items_b = re.split(r"\\bibitem", open(bbl).read())[1:]
        keys = []
        for itb in items_b:
            m_ = re.search(r"\{([^}]+)\}", itb[itb.index("]") + 1:] if itb.startswith("[") else itb)
            if "TODO" in itb and m_:
                keys.append(m_.group(1))
        bibtxt = open(os.path.join(REPO, "bib", "references.bib")).read()
        bib_entries = [k for k, body in re.findall(r"@\w+\{([^,]+),(.*?)(?=\n@|\Z)", bibtxt, re.S)
                       if any("TODO" in ln for ln in body.split("\n") if not ln.strip().startswith("%"))]
        todo = dict(printed_entries=len(keys), printed_keys=keys, bib_entries_with_todo=len(bib_entries),
                    registered_S05=dict(bib_entries=12, printed_entries=8, source="docs/planning/references_to_add.md 1.3"))
    ok = not uncovered and not unsupported and not bad_ev and not st_missing and cc_fail == 0 and lint_rc == 0
    summary = dict(items=len(items), rows=len(rows), uncovered=len(uncovered), unsupported=len(unsupported),
                   bad_evidence=len(bad_ev), unused_annotations=len(unused), strengths_located=len(st_rows) - len(st_missing),
                   strengths_missing=len(st_missing), claims_check_fail=cc_fail, claims_lint_rc=lint_rc,
                   by_status={s: sum(r["status"] == s for r in rows) for s in ("supported", "narrowed", "descriptive", "removed", "unsupported")},
                   by_class={c: sum(r["item"]["cls"] == c for r in rows) for c in sorted({i["cls"] for i in items})},
                   lint=lint, pass_=ok)
    for u in uncovered:
        print("UNCOVERED %s %s: %s" % (u["cls"], u["file"], u["text"][:120]))
    for b in bad_ev:
        print("BAD EVIDENCE %s %s %s" % b)
    for s in st_missing:
        print("STRENGTH NOT FOUND %s %s %s" % s)
    for u in unused:
        print("WARN unused annotation: %s" % u[:90])
    print(json.dumps({k: v for k, v in summary.items() if k != "lint"}))
    if not a_.no_write:
        json.dump(dict(summary=summary, rows=rows, strengths=st_rows, s06=s06_rows, todo=todo, claims_check=cc_out,
                       unused_annotations=unused), open(a_.json, "w"), indent=1, ensure_ascii=False)
        write_md(a_.md, summary, rows, st_rows, cc_out, lint, s06_rows, todo)
    sys.exit(0 if ok else 1)


def esc(s):
    return s.replace("|", "\\|").replace("\n", " ")


def write_md(path, summary, rows, st_rows, cc_out, lint, s06_rows, todo):
    L = []
    L.append("# Claims ledger v1 (submission version; S67)\n")
    L.append("Generated by `code/round1/S67/claims_ledger.py` from the manuscript after the S67 edits; do not edit by hand "
             "(S65 extends the annotations in that script and regenerates). Machine-readable copy: "
             "`results/round1/S67/claims_ledger.json`. Tools: `code/tools/claims_lint.py` (word list "
             "`code/tools/claims_lint_words.txt`, whitelist `code/tools/claims_lint_whitelist.tsv`), "
             "`code/tools/claims_check.py`.\n")
    L.append("## 0. Summary\n")
    L.append("| item | value |\n|---|---|")
    for k in ("items", "rows", "uncovered", "unsupported", "bad_evidence", "strengths_located", "strengths_missing",
              "claims_check_fail", "claims_lint_rc"):
        L.append("| %s | %s |" % (k, summary[k]))
    L.append("| status counts | %s |" % ", ".join("%s %d" % kv for kv in summary["by_status"].items()))
    L.append("| rows per class | %s |" % ", ".join("%s %d" % kv for kv in summary["by_class"].items()))
    L.append("| claims_lint | %d hits: %d exempt by allow-rule, %d whitelisted, %d violations; dashes %d violations; budget %d comparative + %d other uses, %d violations |" % (
        lint["words_hits"], lint["words_exempt"], lint["words_whitelisted"], lint["words_violations"], lint["dash_violations"],
        lint["budget_comparative"], lint["budget_other"], lint["budget_violations"]))
    L.append("")
    L.append("Status: supported = the sentence holds with the evidence listed; narrowed = S67 changed the wording "
             "(scope qualifier, verb class or unit) and the new wording holds; descriptive = definition, method "
             "description or structure, no data claim; unsupported = none allowed.\n")
    L.append("## 1. Ledger\n")
    L.append("| # | class | file:line | sentence (start) | scope qualifiers | evidence | status | note |\n|---|---|---|---|---|---|---|---|")
    for k, r in enumerate(rows, 1):
        it = r["item"]
        ev = "; ".join(("`%s`" % e["token"]) + ("" if e["ok"] else " (FAILED)") for e in r["evidence"])
        L.append("| %d | %s | %s:%s | %s | %s | %s | %s | %s |" % (k, it["cls"], it["file"], it["line"], esc(it["text"][:160]) + ("..." if len(it["text"]) > 160 else ""),
                                                          esc(r["scope"]), esc(ev), r["status"], esc(r["note"])))
    L.append("\n## 2. Reviewer-acknowledged strengths (9 points, S65 5')\n")
    L.append("| strength | location(s) |\n|---|---|")
    for s in st_rows:
        L.append("| %s | %s |" % (esc(s["strength"]), ", ".join(s["locations"])))
    L.append("\n## 3. claims_check (headline numbers against results/)\n")
    L.append("| id | status | quantity | source |\n|---|---|---|---|")
    for r in cc_out:
        L.append("| %s | %s | %s | %s |" % (r["id"], r["status"], esc(r["desc"]), esc(r["sources"])))
    L.append("\n## 4. Sentences delegated to S67 by S06 (method descriptions; version and section of each source)\n")
    L.append("| sentence | location | S06 record (version, section) | evidence |\n|---|---|---|---|")
    for r in s06_rows:
        L.append("| %s | %s | %s | `%s` |" % (esc(r["sentence"]), r["location"], esc(r["source"]), r["evidence"]))
    L.append("\n## 5. Open items of round1.md 3.5 in the submission version\n")
    L.append("| item | status | evidence |\n|---|---|---|")
    for it, st, ev in OPEN:
        L.append("| %s | %s | `%s` |" % (esc(it), esc(st), ev))
    if todo:
        L.append("\nTODO-verify in the reference list (build/main.bbl): %d printed entries (%s); bib entries with TODO: %d. "
                 "Registered by S05: %d bib entries, %d printed. The printed count exceeds the S05 count by one because S70's "
                 "tab:app_related cites clusterattention2026 again; its corrected title and authors are in S05's correction "
                 "section, so the reference stage clears all of them; no new TODO entry was added to the bib."
                 % (todo["printed_entries"], ", ".join(todo["printed_keys"]), todo["bib_entries_with_todo"],
                    todo["registered_S05"]["bib_entries"], todo["registered_S05"]["printed_entries"]))
    L.append("\n## 6. Whitelisted wording (code/tools/claims_lint_whitelist.tsv)\n")
    L.append("Every word-list hit that is not exempted by a documented allow-rule of the word list is whitelisted by file, line "
             "and anchor with its reason; the full hit list with contexts is `results/round1/S67/claims_lint.md`. Budget report "
             "(every comparative use of 'budget' with its unit, and the setup definition): `results/round1/S67/budget_report.json`.\n")
    wl = os.path.join(REPO, "code/tools/claims_lint_whitelist.tsv")
    if os.path.exists(wl):
        L.append("| file:line | pattern | anchor | reason | ledger |\n|---|---|---|---|---|")
        for k, ln in enumerate(open(wl)):
            if k == 0 or not ln.strip():
                continue
            c = ln.rstrip("\n").split("\t")
            L.append("| %s:%s | %s | %s | %s | %s |" % (c[0], c[1], esc(c[2]), esc(c[3]), esc(c[4]), esc(c[5])))
    open(path, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
