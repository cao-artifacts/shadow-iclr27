#!/usr/bin/env bash
# S14 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Re-runs the cluster-sensitivity analysis of the test-split paired comparisons into $OUT/S14 and
# requires (1) its internal checks to pass (b4_aggregate T2 estimates/intervals and T1 levels
# reproduced) and (2) cluster_sensitivity.{json,md} to be byte-identical to results/round1/S14/.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/S14"
python3 "$REPO/code/anchor/b4_cluster_sensitivity.py" --root "$RES/b4_test" --seqs 4,5,6,7 \
  --check-aggregate "$RES/b4_test/aggregate.json" \
  --out "$OUT/S14/cluster_sensitivity.json" > "$OUT/S14/cluster_sensitivity.md" \
  || { echo "b4_cluster_sensitivity.py failed or its checks failed -> FAIL"; exit 1; }
rc=0
for f in cluster_sensitivity.json cluster_sensitivity.md; do
  if cmp -s "$OUT/S14/$f" "$RES/round1/S14/$f"; then echo "S14 $f: byte-identical -> PASS"
  else echo "S14 $f: DIFFERS from results/round1/S14/$f -> FAIL"; rc=1; fi
done
exit $rc
