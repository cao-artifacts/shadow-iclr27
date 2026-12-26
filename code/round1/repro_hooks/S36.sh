#!/bin/bash
# Regression hook for round-1 step S36 (all-head audit). Called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set.
#  1. re-runs code/round1/S36/s36_aggregate.py on the downloaded pod rows (results/round1/S36/pod_out) into $OUT and
#     requires aggregate.json, aggregate.md and allhead/<model>/{summary,pairs}.jsonl to be byte-identical to the repo;
#  2. runs the CPU analyser tests (tests_s36.py: batched analyser vs b4_confirm/b2_mechanism, archived rows, S22, S25).
# Writes only under $OUT. Exit 0 = PASS. Skips step 1 (with a note) when the pod rows are not present.
set -uo pipefail
REPO=${REPO:?}; OUT=${OUT:?}
mkdir -p "$OUT/S36"
cd "$REPO" || exit 1
source code/env.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} PYTHONDONTWRITEBYTECODE=1
rc=0
if [ -d results/round1/S36/pod_out/llama/rows ] && [ -d results/round1/S36/pod_out/qwen/rows ]; then
    python3 code/round1/S36/s36_aggregate.py --pod results/round1/S36/pod_out --out "$OUT/S36" > "$OUT/S36/aggregate.log" 2>&1 || rc=1
    for f in aggregate.json aggregate.md allhead/llama/summary.jsonl allhead/qwen/summary.jsonl allhead/llama/pairs.jsonl allhead/qwen/pairs.jsonl; do
        if cmp -s "$OUT/S36/$f" "results/round1/S36/$f"; then echo "S36 PASS identical $f"; else echo "S36 FAIL differs $f"; rc=1; fi
    done
else
    echo "S36 NOTE pod rows absent; aggregate re-run skipped"
fi
python3 code/round1/S36/tests_s36.py --threads "${OMP_NUM_THREADS}" --out "$OUT/S36/tests_cpu.json" > "$OUT/S36/tests.log" 2>&1 \
    && echo "S36 PASS analyser tests" || { echo "S36 FAIL analyser tests"; rc=1; }
exit $rc
