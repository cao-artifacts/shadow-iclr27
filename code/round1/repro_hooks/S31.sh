#!/usr/bin/env bash
# S31 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#   1. rebuilds every number of the S31 edits and the two App F tables with code/round1/S31/s31_numbers.py
#      (from results/round1/S08, results/round1/S03, results/e2e_r2 and results/b4_test) into $OUT/S31 and
#      compares all outputs byte for byte with results/round1/S31/;
#   2. checks that every number (claims.json: file + exact text) is in the tex files and that the block
#      between the S31 table markers of tex/appendix.tex equals the generated tables;
#   3. checks that the phrases the plan retired ('closely matches', 'near-exact', 'within a few points',
#      intervals containing zero used as support, 'did worse at higher cost') and the banned numbers
#      (97%/94%, .967/.943) do not occur in tex/ or the figure scripts.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
o="$OUT/S31"
mkdir -p "$o"
rc=0
if python3 "$REPO/code/round1/S31/s31_numbers.py" --repo "$REPO" --out "$o" --check-tex > "$o/s31_numbers.log" 2>&1; then
  echo "s31_numbers.py: $(grep -E '^claims:' "$o/s31_numbers.log") -> PASS"
else
  echo "s31_numbers.py -> FAIL"; tail -15 "$o/s31_numbers.log"; rc=1
fi
n=0; ok=0
for f in s31_numbers.json s31_numbers.md claims.json tab_app_e2e_breakdown.tex tab_app_e2e_same_m.tex; do
  n=$((n + 1))
  if cmp -s "$o/$f" "$RES/round1/S31/$f"; then ok=$((ok + 1)); else echo "$f differs from results/round1/S31/$f"; rc=1; fi
done
echo "$ok/$n outputs byte-identical to results/round1/S31"
hits="$(grep -n -i -E "closely match|near-exact|near exact|within a few points|intervals contain zero|both intervals contain|did worse at higher cost|97\\\\?%/94|\.967|\.943" \
        "$REPO"/tex/*.tex "$REPO"/figures/make_figures.py "$REPO"/figures/make_appendix_figures.py || true)"
if [ -n "$hits" ]; then echo "retired phrase or banned number found:"; echo "$hits" | head; rc=1
else echo "no retired phrase or banned number in tex/ and the figure scripts -> PASS"; fi
exit $rc
