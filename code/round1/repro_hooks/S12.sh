#!/usr/bin/env bash
# S12 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# Re-runs the per head-layer breakdown from the archived per-window summaries and redraws
# fig_app_head_spread from the regenerated aggregate.json; every output must be byte-identical to
# results/round1/S12/. The script's own cross-checks against b4_test/b2/b1/b0 aggregates must all pass.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S12"
ref="$RES/round1/S12"
mkdir -p "$o"
rc=0
python3 "$REPO/code/anchor/mech_head_breakdown.py" --results "$RES" --out "$o" || { echo "mech_head_breakdown cross-checks -> FAIL"; rc=1; }
python3 "$REPO/code/round1/S12/fig_app_head_spread.py" --agg "$o/aggregate.json" --out "$o" > /dev/null || rc=1
for f in aggregate.json aggregate.md fig_app_head_spread.pdf fig_app_head_spread.png; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S12 $f byte-identical -> PASS"; else echo "S12 $f differs -> FAIL"; rc=1; fi
done
exit $rc
