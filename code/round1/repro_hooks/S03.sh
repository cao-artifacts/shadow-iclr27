#!/usr/bin/env bash
# S03 hook for code/tools/reproduce_cpu.sh (disclosure decision for the already-run e2e arms).
#   (1) PASS/FAIL: code/round1/S03/s03_disclosure_numbers.py, re-run from the archived unit JSONs,
#       results/e2e_r2/*/summary.json, results/context/e2e_round1/* and results/b4_test/aggregate.json,
#       reproduces results/round1/S03/s03_numbers.{json,md} byte for byte (8 e2e_r2 arms, the six same-m
#       remainder-minus-drop bootstrap pairs, tail-mass fallback shares, P1-P4, holdout #7 budget rule,
#       the 12 round-1 arms).
#   (2) PASS/FAIL: code/round1/S03/check_decisions_numbers.py -- the inputs recorded in
#       results/round1/S03/decisions_S03.json are unchanged; every number quoted in
#       docs/planning/decisions_round1.md section 2 (arm table, sentences A1-A4/F1/F3/F4, holdout #7
#       table and sentence) equals the archived value at the quoted precision; the four wording
#       requirements of the S03 acceptance criteria are present; no candidate sentence quotes the
#       retracted context/b3 97%/94% or the all-window .967/.943; P1-P4 verdicts agree with the data;
#       and, when results/round1/S08/remainder_vs_drop.json exists, the six pairs agree with S08's
#       authoritative intervals to 1e-9.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S03. Runtime about 20 s on CPU.
set -uo pipefail
S03="$REPO/code/round1/S03"
mkdir -p "$OUT/S03"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
# shellcheck disable=SC1091
source "$REPO/code/env.sh" >/dev/null 2>&1 || true

for f in "$RES/round1/S03/s03_numbers.json" "$RES/round1/S03/s03_numbers.md" "$RES/round1/S03/decisions_S03.json"; do
  if [ ! -f "$f" ]; then echo "S03: missing ${f#"$REPO"/} -> FAIL"; exit 1; fi
done

python3 "$S03/s03_disclosure_numbers.py" --out "$OUT/S03" > "$OUT/S03/generate.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "S03: s03_disclosure_numbers.py exit $rc -> FAIL"; tail -20 "$OUT/S03/generate.log"; exit 1
fi
for name in s03_numbers.json s03_numbers.md; do
  if cmp -s "$OUT/S03/$name" "$RES/round1/S03/$name"; then
    echo "S03: regenerated $name is byte-identical to results/round1/S03/$name"
  else
    echo "S03: regenerated $name differs from results/round1/S03/$name -> FAIL"
    diff "$RES/round1/S03/$name" "$OUT/S03/$name" | head -20
    exit 1
  fi
done

python3 "$S03/check_decisions_numbers.py" --repo "$REPO" --report "$OUT/S03/check_decisions.json" > "$OUT/S03/check_decisions.log" 2>&1
rc=$?
tail -1 "$OUT/S03/check_decisions.log"
if [ $rc -ne 0 ]; then
  echo "S03: check_decisions_numbers.py exit $rc -> FAIL"; grep "FAIL" "$OUT/S03/check_decisions.log" | head -20; exit 1
fi
exit 0
