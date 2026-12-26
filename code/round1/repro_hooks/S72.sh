#!/usr/bin/env bash
# S72 hook for code/tools/reproduce_cpu.sh (baseline reproduction specification, 0 GPU):
#   (1) budget_map.py self-test (equal-budget conversion of the baselines into the S09 ledgers;
#       ours reproduces cost_ledger.py exactly, QuoKA-style within 1% of fixed_mean_1/4@a4, ...);
#   (2) budget_map.json / budget_map.md regenerated under $OUT and byte-identical to results/round1/S72;
#   (3) repro_specs.json regenerated under $OUT from the stored probes and byte-identical;
#   (4) docs/planning/baseline_specs.md contains the current section 11 (read-only check).
# The repository probe and the FlexPrefill Triton-interpreter probe need network clones and are not
# rerun here (commands in baseline_specs.md 11.12).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S72. ~10 s.
set -uo pipefail
mkdir -p "$OUT/S72"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D="$REPO/code/round1/S72"; S="$RES/round1/S72"; rc=0
python3 "$D/budget_map.py" --selftest > "$OUT/S72/budget_map_selftest.log" 2>&1 || rc=1
echo "S72: budget_map self-test: $(grep -c '^PASS' "$OUT/S72/budget_map_selftest.log") PASS, $(grep -c '^FAIL' "$OUT/S72/budget_map_selftest.log") FAIL"
python3 "$D/budget_map.py" --out "$OUT/S72/budget_map.json" --md "$OUT/S72/budget_map.md" || rc=1
for f in budget_map.json budget_map.md; do
  if cmp -s "$OUT/S72/$f" "$S/$f"; then echo "S72: $f identical"; else echo "S72: FAIL $f differs"; rc=1; fi
done
python3 "$D/build_repro_specs.py" --out "$OUT/S72/repro_specs.json" > /dev/null || rc=1
if cmp -s "$OUT/S72/repro_specs.json" "$S/repro_specs.json"; then echo "S72: repro_specs.json identical"; else echo "S72: FAIL repro_specs.json differs"; rc=1; fi
python3 "$D/append_repro_section.py" --check || rc=1
[ $rc -eq 0 ] && echo "S72: ALL PASS"
exit $rc
