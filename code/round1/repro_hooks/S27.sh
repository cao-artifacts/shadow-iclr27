#!/usr/bin/env bash
# S27 hook for code/tools/reproduce_cpu.sh (budget scaling m_eps(N) and the matched question-row target).
#   (1) code/round1/S27/tests_b6_budget_scaling.py: the sorted-prefix gate equals the masked softmax of
#       h2lab/b4 for every selector x remainder x budget (float64, random data and 3 capture windows);
#   (2) re-sweep 4 archived windows (Qwen niah_5 L11, both heads, N = 2048 and the question block) and
#       compare every per-window field with results/round1/S27/sweep (relative 1e-6);
#   (3) re-run code/round1/S27/b6_aggregate.py from the archived sweep into $OUT/S27 and require an
#       aggregate.json identical to results/round1/S27/aggregate.json (the bootstrap is seeded);
#   (4) re-run code/round1/S27/check_b4.py and require the archived check_b4.json.
# The sweep summaries are bulk files (gitignored); without them (2)-(4) are SKIP.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S27.
set -uo pipefail
S27="$RES/round1/S27"
mkdir -p "$OUT/S27"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONPATH="$REPO/code/round1/S27:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$REPO/code/round1/S27/tests_b6_budget_scaling.py" > "$OUT/S27/tests.log" 2>&1 \
  || { echo "S27: unit tests failed (see $OUT/S27/tests.log)"; exit 1; }
echo "S27: $(tail -1 "$OUT/S27/tests.log")"
if ! ls "$S27"/sweep/llama/summary.jsonl "$S27"/sweep/qwen/summary.jsonl >/dev/null 2>&1; then
  echo "S27: sweep summaries not present under $S27/sweep -> (2)-(4) SKIP (PASS)"
  exit 0
fi
python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b6=b6_budget_scaling:analyze --models qwen --tasks niah \
  --seqs 5 --layers 11 --dtype float64 --threads 1 --progress 0 --windows start=2048,start=16352 \
  --out "$OUT/S27/resweep" > "$OUT/S27/resweep.log" 2>&1 || { echo "S27: re-sweep failed"; exit 1; }
python3 - "$OUT/S27/resweep/qwen/summary.jsonl" "$S27/sweep/qwen/summary.jsonl" <<'PY' || exit 1
import json, sys, math
new = [json.loads(l) for l in open(sys.argv[1])]
old = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    if r["unit"].startswith("qwen.niah_5.L11."):
        old[(r["unit"], r["window"])] = r
worst, n = 0.0, 0
for r in new:
    o = old[(r["unit"], r["window"])]
    for k, v in r["scalars"].items():
        ov = o["scalars"][k]
        a = v if isinstance(v, list) else [v]
        b = ov if isinstance(ov, list) else [ov]
        if isinstance(a[0], str):
            assert a == b, k
            continue
        for x, y in zip(a, b):
            worst = max(worst, abs(x - y) / max(abs(y), 1e-12))
            n += 1
ok = len(new) == 4 and worst <= 1e-6
print(f"S27: re-sweep {len(new)} windows, {n} values, max relative diff {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
python3 "$REPO/code/round1/S27/b6_aggregate.py" --sweep "$S27/sweep" --out "$OUT/S27/agg" > "$OUT/S27/agg.log" 2>&1 \
  || { echo "S27: aggregate failed"; exit 1; }
cmp -s "$OUT/S27/agg/aggregate.json" "$S27/aggregate.json" || { echo "S27: aggregate.json differs from the archived copy"; exit 1; }
cmp -s "$OUT/S27/agg/per_window.jsonl" "$S27/per_window.jsonl" || { echo "S27: per_window.jsonl differs from the archived copy"; exit 1; }
python3 "$REPO/code/round1/S27/check_b4.py" --per-window "$OUT/S27/agg/per_window.jsonl" --out "$OUT/S27/check_b4.json" > /dev/null \
  || { echo "S27: check_b4 failed"; exit 1; }
cmp -s "$OUT/S27/check_b4.json" "$S27/check_b4.json" || { echo "S27: check_b4.json differs from the archived copy"; exit 1; }
echo "S27: aggregate.json, per_window.jsonl and check_b4.json reproduced byte-identically"
exit 0
