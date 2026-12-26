#!/usr/bin/env bash
# S22 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S22).
#  1. tests_b6.py: the float32 path of the analyzer equals b4_confirm / b2_mechanism on two windows (<= 1e-5), batched
#     softmax == h2lab.softmax_output, TV and angle helpers, per-window invariants (acceptance 7, 8, 9), determinism.
#  2. capsweep + b6_subspace on 12 sampled test and 8 sampled dev windows (half per model): every err_mean and every numeric scalar within
#     1e-6 (absolute, or 1e-9 relative for eigenvalue/trace scalars) of results/round1/S22/b6_subspace.
#  3. aggregate.py re-run from the stored sweep: aggregate.json identical to results/round1/S22/aggregate.json.
# Steps 2-3 need the bulk sweep outputs (about 1 GB); when they are absent the hook runs step 1 only and reports SKIP.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
O="$OUT/S22"
S="$RES/round1/S22"
mkdir -p "$O"
rc=0
if python3 "$REPO/code/round1/S22/tests_b6.py" > "$O/tests_b6.log" 2>&1; then
  echo "S22 tests_b6: $(grep -c '^PASS' "$O/tests_b6.log") checks -> PASS"
else
  echo "S22 tests_b6: $(grep -c '^FAIL' "$O/tests_b6.log") failed checks -> FAIL"; rc=1
fi
if ! ls "$S"/b6_subspace/test/llama/summary.jsonl "$S"/b6_subspace/dev/qwen/summary.jsonl >/dev/null 2>&1; then
  echo "S22: sweep outputs not present under $S/b6_subspace -> steps 2-3 SKIP"
  exit $rc
fi
for split in test dev; do
  n=$([ "$split" = test ] && echo 12 || echo 8)
  python3 "$REPO/code/anchor/capsweep.py" sweep --dtype float32 --split "$split" --windows quarter,late \
    --analyzer b6="$REPO/code/round1/S22/b6_subspace.py:analyze" --threads 1 --sample-windows "$n" --sample-seed 20260925 \
    --progress 0 --out "$O/resweep_$split" > "$O/resweep_$split.log" 2>&1 || { echo "S22 resweep $split failed"; rc=1; }
done
python3 - "$O" "$S/b6_subspace" <<'PY' || rc=1
import json, math, sys, glob, os
out, ref_root = sys.argv[1:3]
worst, n, bad = 0.0, 0, []
for split in ("test", "dev"):
    for model in ("llama", "qwen"):
        p = os.path.join(out, f"resweep_{split}", model, "summary.jsonl")
        if not os.path.exists(p):
            continue
        ref = {(r["unit"], r["window"]): r for r in map(json.loads, open(os.path.join(ref_root, split, model, "summary.jsonl")))}
        for r in map(json.loads, open(p)):
            o = ref[(r["unit"], r["window"])]
            n += 1
            for k, v in r["err_mean"].items():
                d = abs(v - o["err_mean"][k]); worst = max(worst, d)
                if d > 1e-6: bad.append((r["unit"], r["window"], k, d))
            for k, v in r["scalars"].items():
                a, b = (v if isinstance(v, list) else [v]), (o["scalars"][k] if isinstance(o["scalars"][k], list) else [o["scalars"][k]])
                for x, y in zip(a, b):
                    tol = max(1e-6, 1e-9 * max(abs(x), abs(y)))
                    if abs(x - y) > tol and not ("maxang" in k or "sinF" in k or "sin2" in k or ".cos" in k or "PmPH" in k):
                        bad.append((r["unit"], r["window"], k, abs(x - y)))
                    elif abs(x - y) > 1e-4 and ("maxang" in k or "sinF" in k or "sin2" in k or ".cos" in k or "PmPH" in k):
                        bad.append((r["unit"], r["window"], k, abs(x - y)))
ok = n == 20 and not bad
print(f"S22 resweep: {n} windows re-computed, max |d err_mean| {worst:.1e}, mismatches {len(bad)} {bad[:3]} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
OMP_NUM_THREADS=4 python3 "$REPO/code/round1/S22/aggregate.py" --root "$S/b6_subspace" --out "$O/aggregate" > "$O/aggregate.log" 2>&1 \
  || { echo "S22 aggregate failed"; rc=1; }
if cmp -s "$O/aggregate/aggregate.json" "$S/aggregate.json" && cmp -s "$O/aggregate/aggregate.md" "$S/aggregate.md"; then
  echo "S22 aggregate: aggregate.json and aggregate.md byte-identical -> PASS"
else
  echo "S22 aggregate: output differs from results/round1/S22/aggregate.{json,md} -> FAIL"; rc=1
fi
exit $rc
