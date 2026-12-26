#!/usr/bin/env bash
# S30 hook for code/tools/reproduce_cpu.sh: Proposition E cost model (code/tools/cost_propE.py).
# Runs code/tools/tests_cost_propE.py, which
#   (1)/(6) executes the two-pass design in code/tools/propE_bruteforce.py on 1540 small configurations
#           and checks every counted item (MACs, HBM bytes, exponentials, temporary memory, selection
#           passes, GQA gather) against the closed forms; the printed per-block formulas; the GQA
#           interval ends; the simulated output == anchor_gate.gate_layer (needs torch)
#   (2)/(7) eq:app_cost_ours / tab:app_cost bit-exact (45,768,736), reuse and two-pass rows separate
#   (3)     key-pair conversion reproduces the e2e cost column .300/.393 from results/e2e_r2
#   (4)/(8) roofline JSON assumptions and item ledgers; (5)/(9) numbers of results/round1/S30/propE_draft.tex
#   (i)     regenerated JSON byte-identical to results/efficiency/roofline.json and results/round1/S30/roofline.json
# The tab:app_cost rows of tex/appendix.tex are checked with --soft-tex (WARN if a later step rewrites them).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S30. About 3 minutes.
set -uo pipefail
mkdir -p "$OUT/S30"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
extra=()
if ! python3 -c "import torch" >/dev/null 2>&1; then
  echo "S30: torch not importable -> gate_layer output test skipped"
  extra+=(--no-torch)
fi
python3 "$REPO/code/tools/tests_cost_propE.py" --repo "$REPO" --soft-tex "${extra[@]}" \
  --draft "$RES/round1/S30/propE_draft.tex" --write "$OUT/S30" \
  --against "$RES/efficiency/roofline.json" "$RES/round1/S30/roofline.json" \
  > "$OUT/S30/tests_cost_propE.log" 2>&1
rc=$?
grep -E "FAIL|WARN" "$OUT/S30/tests_cost_propE.log" | grep -v "^ALL PASS" || true
echo "S30: Prop E tests: $(grep -c -- '-> PASS$' "$OUT/S30/tests_cost_propE.log") PASS; $(tail -n 1 "$OUT/S30/tests_cost_propE.log")"
exit $rc
