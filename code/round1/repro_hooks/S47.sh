#!/usr/bin/env bash
# S47 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S47).
#  1. tests_b6_baselines.py --quick: every error key of the b6_baselines analyzer equals an independent direct per-key
#     float64 implementation (all selectors, remainders, budgets, equal-cost drop arms, equal-storage arms); the unit
#     tests of the specification (ResKV r=|O| exact, MomentKV first order exact / O(sigma^2), QuoKA one-query
#     degeneracy, COBS rank-0 / identical-key / 1-key-block degeneracies); costs vs cost_ledger (S09) and budget_map
#     (S72); real test windows vs results/b4_test, S20, S24 and dev windows vs results/b1 (<= 1e-6).
#  2. capsweep sample of 8 test windows: every err_mean key and equal-storage / equal-cost scalar within 1e-5 of the
#     archived sweep results/round1/S47/b6_baselines (skipped with a note if data/captures is absent).
#  3. results/round1/S47/aggregate.{json,md} recomputed from the archived rows must be byte-identical.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
export FD_CODE_DIR="$REPO/code/main_campaign/code"
O="$OUT/S47"
mkdir -p "$O"
rc=0

TARGS="--quick"
[ -d "$REPO/data/captures/llama" ] || TARGS="--quick --no-real"
if python3 "$REPO/code/round1/S47/tests_b6_baselines.py" $TARGS > "$O/tests_b6_baselines.log" 2>&1; then
  echo "S47 tests_b6_baselines: $(tail -n 1 "$O/tests_b6_baselines.log") -> PASS"
else
  echo "S47 tests_b6_baselines: $(grep -c '^FAIL' "$O/tests_b6_baselines.log") failed checks (see log) -> FAIL"; rc=1
fi

if [ -d "$REPO/data/captures/llama" ]; then
  if python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b6_baselines=b6_baselines:analyze --split test --sample-windows 8 \
       --sample-seed 20260925 --threads "$OMP_NUM_THREADS" --progress 0 --out "$O/sample" > "$O/sample.log" 2>&1; then
    python3 "$REPO/code/round1/S47/hook_check.py" sample --new "$O/sample" --tol 1e-5 || rc=1
  else
    echo "S47 sample sweep: capsweep failed (see log) -> FAIL"; rc=1
  fi
else
  echo "S47 sample sweep: data/captures absent -> skipped"
fi

python3 "$REPO/code/round1/S47/hook_check.py" agg --new "$O/agg" > "$O/agg.log" 2>&1 && tail -n 1 "$O/agg.log" || { tail -n 3 "$O/agg.log"; rc=1; }
exit $rc
