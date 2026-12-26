#!/bin/bash
# Regression hook for plan step S55 (32K/64K end-to-end), run by code/tools/reproduce_cpu.sh.
# Env: REPO, RES, OUT, T (set by reproduce_cpu.sh). Writes only under $OUT. Exit 0 = PASS.
# Checks (CPU only; the GPU units are not re-run):
#   1. tests_s55.py (selection rule, decision categories, analysis pipeline on synthetic units).
#   2. sha256 of the 840 downloaded unit JSONs in results/e2e_long/ == results/round1/S55/units_sha256.txt.
#   3. s55_analyze.py re-run into $OUT -> analysis.json byte-identical to results/round1/S55/analysis.json, and the
#      S08 outputs (summary.json, pertask_stats.json) byte-identical to results/e2e_long/<run>/.
set -uo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
OUT=${OUT:-$(mktemp -d)}
S=$REPO/results/round1/S55
C=$REPO/code/round1/S55
mkdir -p "$OUT/S55"
cd "$REPO" && source code/env.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} PYTHONDONTWRITEBYTECODE=1
fail=0
python3 "$C/tests_s55.py" > "$OUT/S55/tests.log" 2>&1 || { echo "S55 FAIL: tests_s55.py (see $OUT/S55/tests.log)"; fail=1; }
( cd "$REPO/results/e2e_long" && sha256sum -c --quiet "$S/units_sha256.txt" ) > "$OUT/S55/units_sha.log" 2>&1 \
    || { echo "S55 FAIL: unit JSON sha256 (see $OUT/S55/units_sha.log)"; fail=1; }
if python3 "$C/s55_analyze.py" --out "$OUT/S55" --s08-out "$OUT/S55/s08" > "$OUT/S55/analyze.log" 2>&1; then
    cmp -s "$OUT/S55/analysis.json" "$S/analysis.json" || { echo "S55 FAIL: analysis.json differs"; fail=1; }
    for run in fd_llama3b_32k fd_qwen8b_32k fd_llama3b_64k; do
        for f in summary.json pertask_stats.json; do
            cmp -s "$OUT/S55/s08/$run/$f" "$REPO/results/e2e_long/$run/$f" || { echo "S55 FAIL: $run/$f differs"; fail=1; }
        done
    done
else
    echo "S55 FAIL: s55_analyze.py (see $OUT/S55/analyze.log)"; fail=1
fi
[ $fail = 0 ] && echo "S55 PASS"
exit $fail
