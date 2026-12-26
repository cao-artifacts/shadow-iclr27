#!/usr/bin/env bash
# S25 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. code/round1/S25/tests_b7_shared_set.py: fast analyzer path == explicit b1-style path, persistence == brute
#     force, archived GPU b1 / b4_test arrays reproduced, (vi) identities, window bookkeeping (about 1 min).
#  2. code/round1/S25/b1_late.py re-run into $OUT: byte-identical to results/round1/S25/b1_late/ and the quoted
#     late-window quartiles (.0176/.0229/.0286/.0282, .0222/.0308/.0395/.0326) reproduced.
#  3. capsweep + b7_shared_set on 4 capture files (fwe_5, lb_hotpotqa_5; layer 11; both models) x 2 heads, test windows: every per-row array equal to the
#     archived results/round1/S25/b7_shared/test npz within 1e-5 (CPU fp32; thread count moves the last bits).
#  4. The pre-registered readings recorded in results/round1/S25/b7_shared/aggregate_test.json are re-derived
#     from the archived per-model aggregates (reading functions of aggregate_b7.py) and must be identical.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dst="$OUT/S25"
mkdir -p "$dst"
source "$REPO/code/env.sh"
export PYTHONPATH="$REPO/code/round1/S25:$PYTHONPATH"
cd "$REPO"
python3 code/round1/S25/tests_b7_shared_set.py > "$dst/tests.txt" 2>&1 || { tail -n 20 "$dst/tests.txt"; echo "S25: tests_b7_shared_set FAIL"; exit 1; }
python3 code/round1/S25/b1_late.py --out "$dst/b1_late" --workers 4 > "$dst/b1_late.txt" 2>&1
for f in b1_late.json b1_late.md; do
  cmp "$dst/b1_late/$f" "$REPO/results/round1/S25/b1_late/$f" || { echo "S25: b1_late/$f differs -> FAIL"; exit 1; }
done
grep -q "test_late_zo_1/64_llama: .* -> PASS" "$dst/b1_late/b1_late.md" && grep -q "test_late_zo_1/64_qwen: .* -> PASS" "$dst/b1_late/b1_late.md" \
  || { echo "S25: quoted late quartiles not reproduced -> FAIL"; exit 1; }
python3 code/anchor/capsweep.py sweep --analyzer b7=b7_shared_set:analyze --seqs 5 --tasks fwe,lb_hotpotqa --layers 11 \
  --windows "quarter:32,quarter:256,late:32,late:256,start=16288:32,start=16064:256" --threads 1 --save-npz --progress 0 \
  --out "$dst/sweep" > "$dst/sweep.txt" 2>&1
python3 - "$dst" "$REPO" <<'EOF'
import glob, json, os, sys
import numpy as np
dst, repo = sys.argv[1], sys.argv[2]
arch = os.path.join(repo, "results", "round1", "S25", "b7_shared", "test")
worst, n = 0.0, 0
for p in sorted(glob.glob(os.path.join(dst, "sweep", "*", "*.npz"))):
    q = os.path.join(arch, os.path.basename(os.path.dirname(p)), os.path.basename(p))
    a, b = np.load(p), np.load(q)
    if sorted(a.files) != sorted(b.files):
        print("S25: key sets differ for", os.path.basename(p)); sys.exit(1)
    for k in a.files:
        x, y = a[k].astype(np.float64), b[k].astype(np.float64)
        ok = np.isfinite(y)
        if not np.array_equal(np.isfinite(x), ok):
            print("S25: NaN pattern differs", os.path.basename(p), k); sys.exit(1)
        if ok.any():
            worst = max(worst, float(np.abs(x[ok] - y[ok]).max()))
    n += 1
expected = sum(len(glob.glob(os.path.join(arch, m, f"{m}.{t}_5.L11.h*.npz"))) for m in ("llama", "qwen") for t in ("fwe", "lb_hotpotqa"))
if n != expected or n == 0 or worst > 1e-5:
    print(f"S25: sweep sample {n} windows (expected {expected}), max|diff| {worst:.2e} -> FAIL"); sys.exit(1)
sys.path.insert(0, os.path.join(repo, "code", "round1", "S25"))
import aggregate_b7 as ag
res = {m: json.load(open(os.path.join(arch, m, "aggregate.json"))) for m in ("llama", "qwen")}
rec = json.load(open(os.path.join(repo, "results", "round1", "S25", "b7_shared", "aggregate_test.json")))["readings"]
got = json.loads(json.dumps(dict(a=ag.reading_a(res), b=ag.reading_b(res), c_prime=ag.reading_c(res))))
if got != rec:
    print("S25: readings re-derived from the per-model aggregates differ from aggregate_test.json -> FAIL"); sys.exit(1)
print(f"S25: tests pass; b1_late byte-identical; sweep sample {n} windows max|diff| {worst:.1e}; readings reproduced -> PASS")
EOF
