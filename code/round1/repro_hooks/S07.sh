#!/usr/bin/env bash
# S07 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S07).
#  1. tests_capsweep.py: softmax_output/topk_mask, window specs (custom window at the quarter start is bitwise the
#     quarter window), driver == b4_confirm.analyze, process pool, resume, geometry_builder hook, rankstats, capagg.
#  2. spearman_ties_recheck.py: the archived b0/b1/b2/b4 aggregates and a2_analyze re-run unchanged (must reproduce
#     the archive) and with an average-rank Spearman; ties_recheck.json must be byte-identical to
#     results/round1/S07/spearman_ties/ties_recheck.json (b2/b4 unchanged; b0 T3 max +.025, b1 T4 max +.019).
#  3. capsweep repro-b4 on 8 sampled test windows (4 per model): every err_mean key within 1e-6 of results/b4_test.
#  4. layer_rho_check.py: App C layer-level Spearman from results/b0 (no ties in the raw layer medians, .9449 under
#     both rules); layer_rho.json must be byte-identical to results/round1/S07/spearman_ties/layer_rho.json.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
O="$OUT/S07"
mkdir -p "$O"
rc=0

if python3 "$REPO/code/anchor/tests_capsweep.py" > "$O/tests_capsweep.log" 2>&1; then
  echo "S07 tests_capsweep: $(tail -n 1 "$O/tests_capsweep.log") -> PASS"
else
  echo "S07 tests_capsweep: $(grep -c '^FAIL' "$O/tests_capsweep.log") failed checks -> FAIL"; rc=1
fi

if python3 "$REPO/code/round1/S07/spearman_ties_recheck.py" --out "$O/spearman_ties" > "$O/spearman_ties.log" 2>&1; then
  if cmp -s "$O/spearman_ties/ties_recheck.json" "$RES/round1/S07/spearman_ties/ties_recheck.json"; then
    echo "S07 spearman_ties_recheck: archive reproduced, ties_recheck.json byte-identical -> PASS"
  else
    echo "S07 spearman_ties_recheck: ties_recheck.json DIFFERS from results/round1/S07/spearman_ties -> FAIL"; rc=1
  fi
else
  echo "S07 spearman_ties_recheck: unchanged aggregates did not reproduce the archive (see log) -> FAIL"; rc=1
fi

if python3 "$REPO/code/anchor/capsweep.py" repro-b4 --split test --sample 8 --sample-seed 20260925 --no-capagg \
     --threads "$OMP_NUM_THREADS" --progress 0 --out "$O/repro_b4_sample" > "$O/repro_b4_sample.log" 2>&1; then
  python3 - "$O/repro_b4_sample/repro_b4_test.json" <<'PY' || rc=1
import json, sys
r = json.load(open(sys.argv[1]))
e = r["err_mean"]
ok = r["windows_compared"] == 8 and e["le_1e6"] == 8 and r["windows_missing_in_ref"] == 0
print(f"S07 repro-b4 sample: {e['le_1e6']}/{r['windows_compared']} windows within 1e-6 of results/b4_test, "
      f"max |d err_mean| {e['max_abs']:.1e} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S07 repro-b4 sample: capsweep failed (see log) -> FAIL"; rc=1
fi
if python3 "$REPO/code/round1/S07/layer_rho_check.py" --out "$O/layer_rho.json" > "$O/layer_rho.log" 2>&1 \
     && cmp -s "$O/layer_rho.json" "$RES/round1/S07/spearman_ties/layer_rho.json"; then
  echo "S07 layer_rho_check: $(tail -n 1 "$O/layer_rho.log" | cut -c1-80)... -> PASS"
else
  echo "S07 layer_rho_check: failed or layer_rho.json differs from results/round1/S07/spearman_ties -> FAIL"; rc=1
fi
exit $rc
