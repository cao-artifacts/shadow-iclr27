#!/usr/bin/env bash
# S23 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# (1) unit tests of code/round1/S23/b6_theory_diag.py (synthetic brute-force checks, bounds, one real
#     window against b4_confirm.analyze);
# (2) re-runs theory_aggregate.py on the archived rows_<model>.npz and requires aggregate.json to equal
#     results/round1/S23/theory_diag/aggregate.json (byte-identical, or every number within 1e-9 relative);
# (3) re-sweeps the first capture file of each model (both heads, both windows = 8 windows) with the
#     float64 analyzer and compares every per-row array with rows_<model>.npz (max |diff| <= 1e-9 relative);
# (4) re-runs lambda_rate.py (float64, 1 thread) and compares lambda_rate.json the same way.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
cd "$REPO" || exit 1
source code/env.sh
o="$OUT/S23"
ref="$RES/round1/S23/theory_diag"
mkdir -p "$o"
rc=0
python3 code/round1/S23/tests_b6_theory_diag.py > "$o/tests.log" 2>&1 \
  && echo "S23 unit tests -> PASS" || { echo "S23 unit tests -> FAIL (see $o/tests.log)"; rc=1; }
python3 code/round1/S23/theory_aggregate.py --dir "$ref" --out "$o/agg" > "$o/agg.log" 2>&1 \
  || { echo "S23 theory_aggregate.py failed -> FAIL"; rc=1; }
# numeric JSON comparison (relative 1e-9 on every number, strings/structure identical); byte identity reported as info
jcmp() {
python3 - "$1" "$2" <<'PYEOF'
import json, math, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
worst = [0.0]
def walk(x, y, path):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y): raise SystemExit(f"keys differ at {path}")
        for k in x: walk(x[k], y[k], f"{path}/{k}")
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): raise SystemExit(f"length differs at {path}")
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if math.isnan(x) and math.isnan(y): return
        if math.isinf(x) or math.isinf(y):
            if x != y: raise SystemExit(f"inf differs at {path}")
            return
        worst[0] = max(worst[0], abs(x - y) / max(1.0, abs(y)))
    elif x != y:
        raise SystemExit(f"value differs at {path}: {x!r} vs {y!r}")
print(f"{worst[0]:.1e}")
sys.exit(0 if worst[0] <= 1e-9 else 1)
PYEOF
}
if cmp -s "$o/agg/aggregate.json" "$ref/aggregate.json"; then echo "S23 aggregate.json byte-identical -> PASS"
elif d=$(jcmp "$o/agg/aggregate.json" "$ref/aggregate.json"); then echo "S23 aggregate.json numerically identical (max rel diff $d) -> PASS"
else echo "S23 aggregate.json differs ($d) -> FAIL"; rc=1; fi
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep \
  --analyzer b6_theory_diag=code/round1/S23/b6_theory_diag.py:analyze --split test --windows quarter,late \
  --dtype float64 --workers 2 --threads 2 --save-npz --progress 0 --limit-files 1 --models llama \
  --out "$o/spot_llama" > "$o/spot.log" 2>&1 || { echo "S23 spot sweep (llama) failed -> FAIL"; rc=1; }
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep \
  --analyzer b6_theory_diag=code/round1/S23/b6_theory_diag.py:analyze --split test --windows quarter,late \
  --dtype float64 --workers 2 --threads 2 --save-npz --progress 0 --limit-files 1 --models qwen \
  --out "$o/spot_qwen" >> "$o/spot.log" 2>&1 || { echo "S23 spot sweep (qwen) failed -> FAIL"; rc=1; }
python3 - "$o" "$ref" <<'EOF' || rc=1
import glob, json, os, sys
import numpy as np
o, ref = sys.argv[1], sys.argv[2]
worst, n = 0.0, 0
for m in ("llama", "qwen"):
    z = np.load(os.path.join(ref, f"rows_{m}.npz"))
    ids = {f"{u}.{w}": i for i, (u, w) in enumerate(zip(z["meta.unit"], z["meta.window"]))}
    for p in sorted(glob.glob(os.path.join(o, f"spot_{m}", m, "*.npz"))):
        new = np.load(p)
        i = ids[os.path.basename(p)[:-4]]
        for k in new.files:
            a, b = new[k], z[k][i]
            d = np.abs(a - b) / np.maximum(1.0, np.abs(b))
            d = d[np.isfinite(d)]
            worst = max(worst, float(d.max()) if d.size else 0.0)
        n += 1
ok = n == 8 and worst <= 1e-9
print(f"S23 spot re-sweep vs rows npz ({n} windows, max rel diff {worst:.1e}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 code/round1/S23/lambda_rate.py --out "$o/lambda_rate.json" --threads 1 > "$o/lambda.log" 2>&1 \
  || { echo "S23 lambda_rate.py failed -> FAIL"; rc=1; }
if cmp -s "$o/lambda_rate.json" "$ref/lambda_rate.json"; then echo "S23 lambda_rate.json byte-identical -> PASS"
elif d=$(jcmp "$o/lambda_rate.json" "$ref/lambda_rate.json"); then echo "S23 lambda_rate.json numerically identical (max rel diff $d) -> PASS"
else echo "S23 lambda_rate.json differs ($d) -> FAIL"; rc=1; fi
exit $rc
