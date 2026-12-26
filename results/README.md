# results/

Summary-level result files that the paper reads: `paper_numbers.json` (the numbers quoted in the text), per-experiment
`aggregate.json` / `summary.json` / `*_stats.json`, pre-registration and frozen-rule files (`prereg*.json`, `binding*.json`,
`rules.frozen.json`, `PLAN.json`), reproduction checks (`repro*.json`), and the registered fresh-input analysis under
`shadow_fresh/`. Experiment folders are named as in the appendix (`round1/S21` kernel realizations, `round1/S22` restricted bases,
`round1/S27` budget scaling, `round1/S36` all-head sweep, `round1/S75` resource matching, `round2/T6` controls for the exact-set
intervention, `round1/S56` and `shadow_fresh` the frozen fresh-input evaluation, `rebuttal/` the results of Appendix M). Raw per-window arrays and per-input generation
files are omitted for size; their SHA-256 values are recorded in the manifests. The pre-registration notes
(`round1/S56/pod_pull/*/prereg/*.md`) are included verbatim because the runs recorded their hashes; they are written in Chinese.
