#!/usr/bin/env bash
# S24 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S24).
#  1. tests_b6_center.py --real: compact variant with a complete basis equals the full M1/Sigma variants; variants
#     (1)-(5) equal the pilot formulas; sorted-tail implementation equals the direct reference b6_center_v1;
#     Jensen rho >= 0 and delta = log-mass error of the k-bar centre; the 4-anchor selector matches
#     anchor_gate.gate_layer; m_kp / m_mac match results/cost/cost_ledger.json; question rows; one real window
#     against b4_confirm (drop / anchor_only) and against the reference implementation.
#  2. capsweep sample of 8 test windows with the b6_center analyzer: every err_mean key within 1e-5 of the archived
#     sweep results/round1/S24/b6_center/test (fp32 CPU; thread count moves values by ~1e-6).
#  3. the headline statistics of results/round1/S24/b6_center/aggregate.json (levels, paired CIs, equal-cost CIs,
#     acceptance (ii)) recomputed from the archived test rows must be identical.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code:$REPO/code/round1/S24${PYTHONPATH:+:$PYTHONPATH}"
export FD_CODE_DIR="$REPO/code/main_campaign/code"
O="$OUT/S24"
mkdir -p "$O"
rc=0

if python3 "$REPO/code/round1/S24/tests_b6_center.py" --real > "$O/tests_b6_center.log" 2>&1; then
  echo "S24 tests_b6_center: $(tail -n 1 "$O/tests_b6_center.log") -> PASS"
else
  echo "S24 tests_b6_center: $(grep -c '^FAIL' "$O/tests_b6_center.log") failed checks (see log) -> FAIL"; rc=1
fi

if python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b6=b6_center:analyze --split test --sample-windows 8 \
     --sample-seed 20260925 --threads "$OMP_NUM_THREADS" --progress 0 --out "$O/sample" > "$O/sample.log" 2>&1; then
  python3 "$REPO/code/round1/S24/hook_check.py" sample --new "$O/sample" --tol 1e-5 || rc=1
else
  echo "S24 sample sweep: capsweep failed (see log) -> FAIL"; rc=1
fi

python3 "$REPO/code/round1/S24/hook_check.py" agg > "$O/agg.log" 2>&1 && tail -n 1 "$O/agg.log" || { tail -n 1 "$O/agg.log"; rc=1; }
exit $rc
