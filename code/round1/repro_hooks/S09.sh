#!/usr/bin/env bash
# S09 hook for code/tools/reproduce_cpu.sh: regenerate the executable cost ledger
# (code/tools/cost_ledger.py) and run its test suite (code/tools/tests_cost_ledger.py):
#   (a) closed-form cost_frac of all 2000 fixed-selector unit JSONs of results/e2e_r2 (<= 1e-12,
#       cost_pairs bit-exact, arm means = summary.json), (b) eq:app_cost_ours and the tab:app_cost
#       LaTeX rows verbatim vs tex/appendix.tex, (c) tab:operator resource rows, (d) fixed-m share,
#       (e) prefill MAC share, (f) equal-cost m', (g) itemized sums / prose numbers / ledger naming,
#       (h) anchor_gate.gate_layer cost_pairs == closed form on small CPU tensors (needs torch),
#       (i) regenerated JSON byte-identical to results/cost/cost_ledger.json and
#           results/round1/S09/cost_ledger.json, (j) e2e cost columns of tab:e2e / tab:app_e2e_breakdown.
# Checks on manuscript prose or row labels run with --soft-tex (WARN, not FAIL, when a later writing
# step rewords them); numeric checks and the tab:app_cost rows stay strict.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S09. ~20 s.
set -uo pipefail
mkdir -p "$OUT/S09"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
extra=()
if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo "S09: torch not importable -> gate_layer test (h) skipped"
  extra+=(--no-torch)
fi
python3 "$REPO/code/tools/tests_cost_ledger.py" --repo "$REPO" --soft-tex "${extra[@]}" \
  --write "$OUT/S09" --against "$RES/cost/cost_ledger.json" "$RES/round1/S09/cost_ledger.json" \
  > "$OUT/S09/tests_cost_ledger.log" 2>&1
rc=$?
grep -E "FAIL|WARN" "$OUT/S09/tests_cost_ledger.log" | grep -v "^ALL PASS" || true
last=$(tail -n 1 "$OUT/S09/tests_cost_ledger.log")
echo "S09: cost ledger tests: $(grep -c -- '-> PASS$' "$OUT/S09/tests_cost_ledger.log") PASS; $last"
exit $rc
