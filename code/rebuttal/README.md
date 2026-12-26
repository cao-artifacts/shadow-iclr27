# code/rebuttal/

Code for Appendix M of the paper (replication of the operator-level analyses) and for the analyses added in Appendices G.4,
G.5 and Section 6. The archived code in `code/anchor/`, `code/round1/` and `code/round2/` is imported unchanged; the files here
add drivers, analyzers and aggregation. Input selection and decision rules were frozen before the first new capture
(`fresh_struct/prereg.json`, `allhead/prereg_allhead.json` and its `.sha256`).

| Folder | What it does | Paper |
|---|---|---|
| `setb/` | Builds the 48 synthetic inputs per model whose NIAH and VT filler text comes from three books not used elsewhere, one segment per input (`build_setb.py`; `fetch_sources.py` downloads the books and the pinned tokenizer files) | M.1 |
| `fresh_struct/` | Capture and analysis of the fresh inputs, the unseen-filler inputs and Mistral-7B-v0.3 with the archived analyzers (`pod_driver.py`, `runpod_capture_r3m.py`, `fit_geometry_fresh.py`; `pipeline.json` lists the stages) | M.2, M.3 |
| `allhead/` | All query heads of every layer on 20 fresh inputs per model, and the frozen-threshold prediction test (`fit_thresholds.py`) | M.4, M.5 |
| `agg/` | Aggregation of the per-window rows into the reported quantities, per input, per task and per model (`agg_fresh.py`, `response_tables.py`, `stability.py`) | M.2-M.5 |
| `offline/` | CPU analyzers on archived and fresh captures: error measures (`norms128.py`), question-row error against the budget up to m = N (`qrow_budget.py`), 128- versus 32-query blocks (`fastcfg.py`), with aggregation scripts | M.6, M.7, M.8 |
| `longctx/` | Operator error of the configuration that ran faster than dense attention, at 128K tokens | M.8 |
| `revision_figs/` | `make_fresh_tables.py` writes the Appendix M tables from the result files; `make_gap_fixedrank.py` and `make_replication_figure.py` draw Figures 2 and 21 | M, Fig. 2, Fig. 21 |

Most folders have `tests_*.py` files that check the new code against the archived analyzers. GPU stages need the raw captures and
model snapshots, which are not included; the aggregation outputs they produced are under `results/rebuttal/`. Some docstrings
and messages are in Chinese.
