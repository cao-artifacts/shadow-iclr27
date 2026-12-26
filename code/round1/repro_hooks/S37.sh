#!/bin/bash
# Regression hook for plan step S37 (long-history budget scaling), run by code/tools/reproduce_cpu.sh.
# Env: REPO, RES, OUT, T (set by reproduce_cpu.sh). Writes only under $OUT. Exit 0 = PASS.
# Checks (CPU only; the GPU captures are not re-run):
#   1. tests_s37.py: analyser == S27 rows bit for bit on archived captures (1 thread), S37 grid agrees on
#      common budgets, window plans valid for every S16 input, sink path == persisted capture (tiny model).
#   2. s37_consistency.py re-run on the downloaded pod rows -> consistency.json byte-identical, PASS.
#   3. s37_aggregate.py re-run -> aggregate.json and curves.json byte-identical to results/round1/S37.
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
OUT=${OUT:-$(mktemp -d)}
S=$REPO/results/round1/S37
C=$REPO/code/round1/S37
mkdir -p "$OUT/S37"
cd "$REPO" && source code/env.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
fail=0
if [ ! -d "$S/pod_out" ]; then echo "S37: results/round1/S37/pod_out missing"; exit 1; fi
if ! python3 "$C/tests_s37.py" --json "$OUT/S37/tests.json" > "$OUT/S37/tests.log" 2>&1; then
    echo "S37 FAIL: tests_s37.py (see $OUT/S37/tests.log)"; fail=1
fi
if python3 "$C/s37_consistency.py" --pod-out "$S/pod_out" --out "$OUT/S37/consistency.json" > "$OUT/S37/consistency.log" 2>&1; then
    cmp -s "$OUT/S37/consistency.json" "$S/consistency.json" || { echo "S37 FAIL: consistency.json differs"; fail=1; }
    python3 -c "import json,sys; sys.exit(0 if json.load(open('$OUT/S37/consistency.json'))['pass'] else 1)" \
        || { echo "S37 FAIL: consistency check does not pass"; fail=1; }
else
    echo "S37 FAIL: s37_consistency.py"; fail=1
fi
if python3 "$C/s37_aggregate.py" --pod-out "$S/pod_out" --out "$OUT/S37" --skip-per-window > "$OUT/S37/aggregate.log" 2>&1; then
    for f in aggregate.json curves.json; do
        cmp -s "$OUT/S37/$f" "$S/$f" || { echo "S37 FAIL: $f differs"; fail=1; }
    done
else
    echo "S37 FAIL: s37_aggregate.py"; fail=1
fi
[ $fail = 0 ] && echo "S37 PASS"
exit $fail
