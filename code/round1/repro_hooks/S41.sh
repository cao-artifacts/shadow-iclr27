#!/usr/bin/env bash
# S41 regression hook (called by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S41).
#  1. part 1b analyzer (code/anchor/b7_covariation_norms.py) through capsweep on 8 sampled test windows: the vmax.*
#     errors must be within 1e-6 of results/b4_test err_mean, and every error key within 1e-5 (relative) of the
#     archived S41 rows in results/round1/S41/norms_test.
#  2. code/anchor/b7_covariation.py on the archived inputs with 200 resamples: every point estimate must equal
#     results/round1/S41/b7_covariation/aggregate.json (point estimates do not depend on the resamples; |d| <= 1e-9),
#     the raw Spearman must reproduce .895/.861 within .001, and the pre-registered branch must be the archived one
#     (single-threaded BLAS: the design matrices are small, and 8 threads only add contention on a shared machine).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
O="$OUT/S41"
mkdir -p "$O"
rc=0

if python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer norms=b7_covariation_norms:analyze --split test \
     --windows quarter,late --sample-windows 8 --sample-seed 20260925 --threads "$OMP_NUM_THREADS" --progress 0 \
     --out "$O/norms_sample" > "$O/norms_sample.log" 2>&1; then
  python3 - "$O/norms_sample" "$RES" <<'PY' || rc=1
import glob, json, sys
out, res = sys.argv[1], sys.argv[2]
def rows(pattern):
    d = {}
    for p in glob.glob(pattern):
        for line in open(p):
            r = json.loads(line); d[(r["unit"], r["window"])] = r
    return d
new = rows(f"{out}/*/summary.jsonl")
b4 = rows(f"{res}/b4_test/*/summary.jsonl")
arc = rows(f"{res}/round1/S41/norms_test/*/summary.jsonl")
worst_b4 = worst_arc = 0.0
for k, r in new.items():
    for key, v in r["err_mean"].items():
        a = arc[k]["err_mean"][key]
        worst_arc = max(worst_arc, abs(v - a) / max(abs(a), 1e-12))
        if key.startswith("vmax."):
            worst_b4 = max(worst_b4, abs(v - b4[k]["err_mean"][key[5:]]))
ok = len(new) == 8 and worst_b4 <= 1e-6 and worst_arc <= 1e-5
print(f"S41 norms analyzer: {len(new)} windows, vmax.* vs results/b4_test max |d| {worst_b4:.1e}, "
      f"all keys vs results/round1/S41/norms_test max rel {worst_arc:.1e} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S41 norms analyzer: capsweep failed (see $O/norms_sample.log) -> FAIL"; rc=1
fi

if OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 "$REPO/code/anchor/b7_covariation.py" --norms "$RES/round1/S41/norms_test" --reps 200 \
     --out "$O/b7_covariation" > "$O/b7_covariation.log" 2>&1; then
  python3 - "$O/b7_covariation/aggregate.json" "$RES/round1/S41/b7_covariation/aggregate.json" <<'PY' || rc=1
import json, sys
new, arc = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
worst, n = 0.0, 0
for m in ("llama", "qwen"):
    for k, v in arc["models"][m]["window"].items():
        worst = max(worst, abs(new["models"][m]["window"][k]["estimate"] - v["estimate"])); n += 1
for k, v in arc["layer_level"].items():
    worst = max(worst, abs(new["layer_level"][k]["estimate"] - v["estimate"])); n += 1
rep = new["decision"]["reproduce_paper_rho"]
ok = worst <= 1e-9 and all(v["within_001"] for v in rep.values()) and new["decision"]["branch"] == arc["decision"]["branch"]
print(f"S41 b7_covariation: {n} point estimates, max |d| {worst:.1e}; rho {rep['llama']['rho']:.4f}/{rep['qwen']['rho']:.4f}; "
      f"branch {new['decision']['branch']} (archived {arc['decision']['branch']}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
else
  echo "S41 b7_covariation: script failed (see $O/b7_covariation.log) -> FAIL"; rc=1
fi
exit $rc
