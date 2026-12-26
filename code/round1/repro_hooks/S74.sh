#!/usr/bin/env bash
# S74 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S74).
#  1. tests_b7_offset.py --quick: batched analyzer == per-combination implementation; 'first' at o_cur == archived
#     b4_test late rows (6 windows); every selector == anchor_gate_r3.gate_layer (full and truncated blocks);
#     anchor-row identities at o = 0.
#  2. capsweep re-run of the b7_offset analyzer on 4 sampled test windows (2 per model): every per-row array
#     within 1e-6 of the archived npz in results/round1/S74/sweep_test.
#  3. b7_offset_aggregate.py on the archived sweep: aggregate.json (both models) and decision.json byte-identical
#     to results/round1/S74/b7_offset/.
# Steps 2-3 need the bulk sweep files (results/round1/S74/sweep_test/{llama,qwen}/); without them they SKIP.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO/code/round1/S74:$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
export FD_CODE_DIR="$REPO/code/main_campaign/code"
O="$OUT/S74"
S="$RES/round1/S74"
mkdir -p "$O"
rc=0

if python3 -u "$REPO/code/round1/S74/tests_b7_offset.py" --quick > "$O/tests.log" 2>&1; then
  echo "S74 tests_b7_offset --quick: $(tail -n 1 "$O/tests.log") -> PASS"
else
  echo "S74 tests_b7_offset --quick: $(grep -c '^FAIL' "$O/tests.log") failed checks -> FAIL"; rc=1
fi

if [ ! -s "$S/sweep_test/llama/summary.jsonl" ] || [ ! -s "$S/sweep_test/qwen/summary.jsonl" ]; then
  echo "S74: archived sweep results/round1/S74/sweep_test not present -> steps 2-3 SKIP"
  exit $rc
fi

if python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b7=b7_offset:analyze --split test --tasks niah,fwe,vt \
     --windows late --geometry none --threads 1 --save-npz --sample-windows 4 --sample-seed 20260925 --progress 0 \
     --out "$O/resweep" > "$O/resweep.log" 2>&1; then
  python3 - "$O/resweep" "$S/sweep_test" <<'PY' || rc=1
import glob, os, sys
import numpy as np
new, old = sys.argv[1:3]
files = sorted(glob.glob(os.path.join(new, "*", "*.npz")))
worst, n = 0.0, 0
for f in files:
    ref = os.path.join(old, os.path.basename(os.path.dirname(f)), os.path.basename(f))
    a, b = np.load(f), np.load(ref)
    for k in a.files:
        worst = max(worst, float(np.max(np.abs(a[k] - b[k]))))
    n += 1
ok = n == 4 and worst <= 1e-6
print(f"S74 resweep: {n} windows re-run, max |d| over all per-row arrays {worst:.1e} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S74 resweep: capsweep failed (see $O/resweep.log) -> FAIL"; rc=1
fi

if python3 "$REPO/code/round1/S74/b7_offset_aggregate.py" --sweep "$S/sweep_test" --out "$O/b7_offset" --split test \
     > "$O/aggregate.log" 2>&1; then
  same=1
  for f in llama/aggregate.json qwen/aggregate.json decision.json; do
    cmp -s "$O/b7_offset/$f" "$S/b7_offset/$f" || { echo "S74 aggregate: $f differs from results/round1/S74/b7_offset"; same=0; }
  done
  if [ $same -eq 1 ]; then echo "S74 aggregate: aggregate.json x2 and decision.json byte-identical -> PASS"; else rc=1; fi
else
  echo "S74 aggregate: failed (see $O/aggregate.log) -> FAIL"; rc=1
fi
exit $rc
