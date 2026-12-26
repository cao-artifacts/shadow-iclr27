#!/usr/bin/env bash
# S67 hook for code/tools/reproduce_cpu.sh (submission-version claims gate, 0 GPU):
#   (1) code/tools/claims_lint.py: word list + whitelist, dash rule, budget rule, label/file-name
#       regression cases -> exit 0 required;
#   (2) code/tools/claims_check.py: headline numbers against results/ at every occurrence -> exit 0;
#   (3) code/round1/S67/claims_ledger.py: every ledger sentence of the current manuscript (abstract,
#       titles, contributions, captions, first/last sentence of every section, conclusion, P2-direction
#       sentences, the two S75 DIRECT sentences) has an annotation, none is unsupported, every evidence
#       token resolves, the nine reviewer strengths are located -> exit 0 (writes only under $OUT);
#   (4) soft (WARN, not FAIL): the S67 edits (code/round1/S67/apply_edits.py) are still in place (later writing steps may rewrite
#       these sentences on purpose; they then add ledger rows, see docs/planning/round1/S67.md).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S67. ~10 s.
set -uo pipefail
mkdir -p "$OUT/S67"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
rc=0
python3 "$REPO/code/tools/claims_lint.py" --repo "$REPO" --json "$OUT/S67/claims_lint.json" \
    --md "$OUT/S67/claims_lint.md" --budget-json "$OUT/S67/budget_report.json" > "$OUT/S67/claims_lint.log" 2>&1 \
  && echo "S67: claims_lint PASS" || { echo "S67: FAIL claims_lint"; tail -n 5 "$OUT/S67/claims_lint.log"; rc=1; }
python3 "$REPO/code/tools/claims_check.py" --repo "$REPO" --json "$OUT/S67/claims_check.json" > "$OUT/S67/claims_check.log" 2>&1 \
  && echo "S67: claims_check PASS ($(tail -n 1 "$OUT/S67/claims_check.log"))" || { echo "S67: FAIL claims_check"; grep -v '^PASS' "$OUT/S67/claims_check.log" | head; rc=1; }
python3 "$REPO/code/round1/S67/claims_ledger.py" --md "$OUT/S67/claims_ledger.md" --json "$OUT/S67/claims_ledger.json" \
    --lint-dir "$OUT/S67/ledger_lint" > "$OUT/S67/claims_ledger.log" 2>&1 \
  && echo "S67: claims ledger PASS" || { echo "S67: FAIL claims ledger"; grep -E "UNCOVERED|BAD EVIDENCE|STRENGTH" "$OUT/S67/claims_ledger.log" | head; rc=1; }
if python3 "$REPO/code/round1/S67/apply_edits.py" --root "$REPO" --check > "$OUT/S67/edits_check.log" 2>&1; then
  echo "S67: all S67 edits in place ($(tail -n 1 "$OUT/S67/edits_check.log"))"
else
  echo "S67: WARN some S67 edits were rewritten later: $(grep -v already "$OUT/S67/edits_check.log" | head -n 3 | tr '\n' ' ')"
fi
[ $rc -eq 0 ] && echo "S67: ALL PASS"
exit $rc
