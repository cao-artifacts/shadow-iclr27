#!/usr/bin/env bash
# S21 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S21).
#  1. tests_e3_kernels.py --real: Taylor minima, FAVOR+ formula/unbiasedness, quantiles, histograms, Chebyshev,
#     prop:weighted on random rows, sign-split +-inf identity; one real window: p2/diag/gate columns bitwise equal
#     b4_confirm (float64), p2s2 = h2lab local.r8.p4, split check, zero weighted-bound violations.
#  2. fixed_interval.py --check: the pinned Chebyshev interval B equals the p99 recomputed from results/b0.
#  3. capsweep with the e3 analyzer on 4 sampled test windows (float64, 1 thread): every err_mean and vec_mean key
#     within 1e-10 (relative) of results/round1/S21/e3_kernels/*/summary.jsonl; wls_oracle* within 1e-6 (the per-window
#     least-squares solve is not bitwise reproducible across processes; observed 4.7e-9).
#  4. aggregate.py re-run on the archived sweep into $OUT: aggregate.json equal to the archived one (elapsed_s aside).
#  5. fig_app_kernels re-drawn from the archived aggregate: PNG pixels identical to results/round1/S21/fig_app_kernels.png.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
O="$OUT/S21"
S="$REPO/code/round1/S21"
A="$RES/round1/S21/e3_kernels"
mkdir -p "$O"
rc=0

if OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 "$S/tests_e3_kernels.py" --real > "$O/tests_e3_kernels.log" 2>&1; then
  echo "S21 tests_e3_kernels: $(tail -n 1 "$O/tests_e3_kernels.log") -> PASS"
else
  echo "S21 tests_e3_kernels: $(grep -c '^FAIL' "$O/tests_e3_kernels.log") failed checks -> FAIL"; rc=1
fi

if python3 "$S/fixed_interval.py" --check > "$O/fixed_interval.log" 2>&1; then
  echo "S21 fixed_interval: pinned B equals the results/b0 p99 -> PASS"
else
  echo "S21 fixed_interval: pinned B differs (see log) -> FAIL"; rc=1
fi

if OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 "$REPO/code/anchor/capsweep.py" sweep \
     --analyzer "e3=$S/e3_kernels.py:analyze" --split test --windows quarter,late --dtype float64 --threads 1 \
     --sample-windows 4 --sample-seed 20260925 --progress 0 --out "$O/sample_sweep" > "$O/sample_sweep.log" 2>&1; then
  python3 - "$O/sample_sweep" "$A" <<'PY' || rc=1
import json, math, sys, glob, os
new = [json.loads(l) for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "summary.jsonl"))) for l in open(p)]
ref = {(r["unit"], r["window"]): r for p in sorted(glob.glob(os.path.join(sys.argv[2], "*", "summary.jsonl"))) for l in open(p) for r in [json.loads(l)]}
worst, worst_wls, nkeys, missing = 0.0, 0.0, 0, 0
for r in new:
    o = ref.get((r["unit"], r["window"]))
    if o is None:
        missing += 1
        continue
    for fld in ("err_mean", "vec_mean"):
        for k, v in r[fld].items():
            w = o[fld][k]
            if (isinstance(v, float) and math.isnan(v)) or (isinstance(w, float) and math.isnan(w)):
                d = 0.0 if (math.isnan(v) and math.isnan(w)) else float("inf")
            else:
                d = abs(v - w) / max(1.0, abs(w))
            if k.startswith("wls_oracle"):          # lstsq (LAPACK) is not bitwise reproducible across processes; signed mixture amplifies
                worst_wls = max(worst_wls, d)
            else:
                worst = max(worst, d)
            nkeys += 1
ok = len(new) == 4 and missing == 0 and worst <= 1e-10 and worst_wls <= 1e-6
print(f"S21 sample re-run: {len(new)} windows, {nkeys} err/vec keys, max rel diff {worst:.1e} (wls_oracle* {worst_wls:.1e}, tol 1e-6) vs archived sweep -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S21 sample re-run: capsweep failed (see log) -> FAIL"; rc=1
fi

mkdir -p "$O/agg"
cp "$A/aggregate.json" "$O/agg/aggregate.archived.json"
if python3 "$S/aggregate.py" --root "$A" --out-dir "$O/agg" > "$O/aggregate.log" 2>&1; then
  python3 - "$O/agg/aggregate.json" "$O/agg/aggregate.archived.json" <<'PY' || rc=1
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
a.pop("elapsed_s", None); b.pop("elapsed_s", None)
ok = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
print(f"S21 aggregate re-run: aggregate.json {'identical to' if ok else 'DIFFERS from'} results/round1/S21/e3_kernels/aggregate.json -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S21 aggregate re-run: aggregate.py failed (see log) -> FAIL"; rc=1
fi

if python3 "$S/make_fig_app_kernels.py" --out-dir "$O/fig" > "$O/fig.log" 2>&1; then
  python3 - "$O/fig/fig_app_kernels.png" "$RES/round1/S21/fig_app_kernels.png" <<'PY' || rc=1
import sys
import numpy as np
from matplotlib.image import imread
a, b = imread(sys.argv[1]), imread(sys.argv[2])
ok = a.shape == b.shape and np.array_equal(a, b)
print(f"S21 fig_app_kernels: PNG {'pixel-identical' if ok else 'DIFFERS'} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S21 fig_app_kernels: drawing failed (see log) -> FAIL"; rc=1
fi
exit $rc
