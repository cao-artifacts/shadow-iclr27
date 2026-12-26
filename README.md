# The Shadow of a Few Keys: Local Low-Dimensional Structure in Long-Context Attention

Code and result summaries for the paper

> Charles Cao. *The Shadow of a Few Keys: Local Low-Dimensional Structure in Long-Context Attention.*
> International Conference on Learning Representations (ICLR), 2027.

This repository is an archived research artifact. It is not actively maintained.

## Summary

Work on efficient long-context attention often assumes a chain: query-key interactions are low-dimensional, so a small
separable representation exists, so attention can be computed cheaply and accurately, so the model's answers are preserved.
The paper tests this chain link by link in frozen language models (Llama-3.2-3B, Qwen3-8B-Base and, for the replication,
Mistral-7B-v0.3). Better local directions reduce the error of an exact-exponential diagnostic far more than the error of a
finite-state kernel summary on the same coordinates. The difference sits on a few high-mass keys: the top 1/128 of the history
rebuilds nearly all of the useful local basis, and computing exactly on those keys closes most of the gap. A low-dimensional
remainder often helps at matched storage but not at matched arithmetic, and the tested representation does not preserve task
accuracy within a five-point margin on fresh inputs.

## Contents

| Path | What it holds | Paper |
|---|---|---|
| `code/anchor/` | Operator-level pipeline: `capsweep.py` runner, `h2lab.py` primitives, `b*_*.py` analyzers | Sections 3-5 |
| `code/round1/S*/`, `code/round2/T6/` | Per-experiment analyzers, aggregation and report scripts (S21 kernel realizations, S22 restricted bases, S27 budget scaling, S36 all-head sweep, S75 resource matching, T6 controls for the exact-set intervention) | Appendices C-H |
| `code/main_campaign/` | Capture of queries, keys and values; full-model prefill replacement | Section 6, Appendix I |
| `code/fresh/`, `scripts/analysis/` | Frozen fresh-input evaluation and its registered analysis | Appendix K |
| `code/efficiency/` | Timing microbenchmarks | Appendix G.4 |
| `code/tools/` | CPU helpers, including the traffic model (`cost_propE.py`, `propE_bruteforce.py`) | Appendix G.3 |
| `code/rebuttal/` | Replication on fresh inputs, inputs with unseen filler text, all query heads and a third model; question-row budget, fast configuration and error-measure analyses; generator of the Appendix M tables | Appendix M |
| `scripts/plots/` | The main-text figures as submitted; `plot_values.json` lists every plotted value and its source file | Figures 1-5 |
| `results/` | Summary-level result files that the paper's numbers are read from, pre-registration and frozen-rule files, reproduction checks | all |

## What is not included

- Raw captures (queries, keys and values of the captured heads; tens of GB) and per-window arrays.
- Per-input generation files of the full-model runs (about 1.1 GB of JSON). Their SHA-256 values are in
  `results/shadow_fresh/unit_manifest.json` and in the run manifests.
- Result files above 5 MB (eight `aggregate.json` files of development sweeps that the paper does not quote directly).
- Scripts that controlled the cloud GPU machines.

Commands that need the omitted files say so below.

## Dependencies

Python 3.12. GPU runs used `torch==2.13.0` (CUDA 12.9 build), `transformers==4.57.6`, `huggingface-hub==0.36.2`,
`numpy==2.5.2`; see `code/requirements.txt`. The analysis, table and figure scripts run on CPU; the table generator needs
the standard library only, the figure script needs `matplotlib` (tested with 3.10.8).

## Reproducing the numbers

Run from the repository root.

```bash
source code/env.sh

# Appendix M tables (Tables 47-63): reads results/rebuttal/** and results/round1/S36, writes revision/tex/generated/fs_*.tex
python3 code/rebuttal/revision_figs/make_fresh_tables.py

# Figures 1, 3, 4 and 5 of the main text, from results/ (writes figures/). Its Figure 2 is the submitted version;
# the published Figure 2, whose panel (a) compares bases at a fixed rank of eight, comes from the next command.
python3 scripts/plots/make_shadow_figures.py

# Figure 2 and Figure 21 (Appendix M), from results/ (writes revision/figures/)
python3 code/rebuttal/revision_figs/make_gap_fixedrank.py
python3 code/rebuttal/revision_figs/make_replication_figure.py

# Traffic model grid (Appendix G.3). --no-e2e skips a cross-check that needs the omitted per-input files.
python3 code/tools/cost_propE.py --no-e2e

# Appendix K registered analysis; needs the omitted per-input files under results/shadow_fresh/units/
python3 scripts/analysis/analyze_fresh.py

# Appendix C.2 controls (T6); needs the omitted raw captures
bash code/round2/T6/run_sweep.sh fullA
```

The first five commands were run on the contents of this repository before release: the table generator reproduces the
Appendix M tables of the paper byte for byte, and the figure scripts reproduce Figures 1-5 and 21 pixel for pixel. The source of each number in the paper is also recorded in comments at the end
of the corresponding LaTeX section.

Some code comments and the pre-registration notes under `results/round1/S56/pod_pull/*/prereg/` are written in Chinese. The
notes are kept verbatim because the runs recorded their hashes.

## Citation

```bibtex
@inproceedings{cao2027shadow,
  title     = {The Shadow of a Few Keys: Local Low-Dimensional Structure in Long-Context Attention},
  author    = {Cao, Charles},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

MIT License; see `LICENSE`.
