#!/usr/bin/env bash
# S70 hook for code/tools/reproduce_cpu.sh (component-by-component table tab:app_related, 0 GPU):
#   (1) build_related_table.py rebuilds the table into $OUT/S70 with all hard checks: every external
#       cell traced to S06's comparison_table.json (version + section), 23 anchor_gate.py line ranges
#       contain the cited code, cost column = e2e_r2 summary.json cost_frac (.300/.393), four-anchor
#       causal cell says look-ahead, no novelty wording, special-case rule recorded for every method;
#   (2) table_core.json and app_related_table.tex byte-identical to results/round1/S70;
#   (3) soft (WARN, not FAIL): tex/appendix.tex still holds the generated block, related.tex the pointer
#       sentence, and every precedent/non-novelty sentence of tex/ has a registered verdict
#       (later writing steps may rewrite these; rerun the builder to re-audit);
#   (4) docs/planning/baseline_specs.md holds the current S70 section 12 (read-only check).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S70. ~2 s.
set -uo pipefail
mkdir -p "$OUT/S70"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D="$REPO/code/round1/S70"; S="$RES/round1/S70"; rc=0
python3 "$D/build_related_table.py" --check --soft-tex --out "$OUT/S70" > "$OUT/S70/build.log" 2>&1 || rc=1
grep -E "^(FAIL|WARN)|traced|S70 build" "$OUT/S70/build.log" | sed 's/^/S70: /'
for f in table_core.json app_related_table.tex; do
  if cmp -s "$OUT/S70/$f" "$S/$f"; then echo "S70: $f identical"; else echo "S70: FAIL $f differs"; rc=1; fi
done
python3 "$D/append_specs_section.py" --check | sed 's/^/S70: /' || rc=1
[ $rc -eq 0 ] && echo "S70: ALL PASS"
exit $rc
