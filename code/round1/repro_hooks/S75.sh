#!/usr/bin/env bash
# S75 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S75).
#  1. tests_b6_lowrank.py --quick: every error key of the b6_lowrank analyzer equals a direct per-key float64
#     implementation (both selectors, all budgets, drop / zero-order / P2 on the exact-set, global and local bases,
#     standalone P2); matched zero-order arms; r = d identity basis == full-dimensional P2; the explicit M_r-state form;
#     cost closed forms vs results/cost/cost_ledger.json (S09); solve_m; real windows vs results/b4_test and S24.
#  2. capsweep sample of 8 test windows: every err_mean key and matched-arm scalar within 1e-5 of the archived sweep
#     results/round1/S75/b6_lowrank (skipped with a note if data/captures is absent).
#  3. results/round1/S75/aggregate.{json,md} recomputed from the archived rows must be byte-identical.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
export FD_CODE_DIR="$REPO/code/main_campaign/code"
O="$OUT/S75"
mkdir -p "$O"
rc=0

if python3 "$REPO/code/round1/S75/tests_b6_lowrank.py" --quick > "$O/tests_b6_lowrank.log" 2>&1; then
  echo "S75 tests_b6_lowrank: $(tail -n 1 "$O/tests_b6_lowrank.log") -> PASS"
else
  echo "S75 tests_b6_lowrank: $(grep -c '^FAIL' "$O/tests_b6_lowrank.log") failed checks (see log) -> FAIL"; rc=1
fi

if [ -d "$REPO/data/captures/llama" ]; then
  if python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b6_lowrank=b6_lowrank:analyze --split test --sample-windows 8 \
       --sample-seed 20260925 --threads "$OMP_NUM_THREADS" --progress 0 --out "$O/sample" > "$O/sample.log" 2>&1; then
    python3 "$REPO/code/round1/S75/hook_check.py" sample --new "$O/sample" --tol 1e-5 || rc=1
  else
    echo "S75 sample sweep: capsweep failed (see log) -> FAIL"; rc=1
  fi
else
  echo "S75 sample sweep: data/captures absent -> skipped"
fi

python3 "$REPO/code/round1/S75/hook_check.py" agg --new "$O/agg" > "$O/agg.log" 2>&1 && tail -n 1 "$O/agg.log" || { tail -n 3 "$O/agg.log"; rc=1; }
exit $rc
