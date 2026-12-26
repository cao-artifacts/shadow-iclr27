# code/

`anchor/`: the operator-level pipeline (`capsweep.py` runner, `h2lab.py` primitives, `b*_*.py` analyzers). `round1/S*/` and
`round2/T6/`: the per-experiment analyzers, aggregation and report scripts named in the appendix. `main_campaign/`: capture of
queries, keys and values and the full-model prefill replacement. `fresh/`: the frozen fresh-input evaluation. `efficiency/`: timing
microbenchmarks. `rebuttal/`: Appendix M (see its README). `tools/`: CPU reproduction helpers, including `cost_propE.py` and `propE_bruteforce.py` (Appendix G.3).
Files under `anchor/`, `main_campaign/`, `fresh/` and `round*/` are the versions that produced the archived results; `code_sha256*.txt`
files in `results/` record their hashes. `env.sh` sets the import paths; `requirements.txt` lists the pinned dependencies.
