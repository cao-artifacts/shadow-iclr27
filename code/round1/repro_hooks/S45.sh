#!/bin/bash
# Round-1 plan step S45 regression hook (CPU only; run by code/tools/reproduce_cpu.sh).
# Env: REPO, RES, OUT, T set by the caller; writes only under $OUT/S45. exit 0 = PASS.
#  (1) step 0: code/efficiency/e2e_timing_extract.py over results/e2e_r2 reproduces
#      results/efficiency/e2e_timing.json byte for byte (also checks the audit numbers).
#  (2) step 1-2 assembly: code/efficiency/microbench_report.py over the archived raw GPU records
#      (results/round1/S45/raw/) reproduces results/efficiency/microbench.json byte for byte.
#  (3) sha256 of the raw records archive against results/round1/S45/raw/SHA256SUMS.
#  (4) optional (S45_SELFTEST=1): microbench.py --selftest-cpu (pipeline vs anchor_gate_r3.gate_layer).
set -u
REPO=${REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
OUT=${OUT:-/tmp/s45_hook}
D="$OUT/S45"
mkdir -p "$D"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
source "$REPO/code/env.sh"
fail=0
python3 "$REPO/code/efficiency/e2e_timing_extract.py" --repo "$REPO" --out "$D/e2e_timing.json" > "$D/e2e.log" 2>&1 || fail=1
if cmp -s "$D/e2e_timing.json" "$REPO/results/efficiency/e2e_timing.json"; then echo "[PASS] S45 e2e_timing.json reproduced"; else echo "[FAIL] S45 e2e_timing.json differs"; fail=1; fi
python3 - "$D/e2e_timing.json" <<'PY' || fail=1
import json, sys
a = json.load(open(sys.argv[1]))["audit_crosscheck"]
want = {"Llama-3.2-3B|exact|H100": 0.291, "Llama-3.2-3B|fixed_mean_1/4@a4|H100": 9.78, "Llama-3.2-3B|fixed_mean_1/4@a4|H200": 9.03,
        "Qwen3-8B-Base|exact|H100": 0.63, "Qwen3-8B-Base|fixed_mean_1/4@a4|H100": 17.0, "Qwen3-8B-Base|fixed_mean_1/4@a4|H200": 15.6}
bad = [k for k, v in want.items() if abs(a[k]["prefill_s_median"] - v) > 0.006 * max(1, v)]
print("[PASS] S45 audit prefill medians" if not bad else f"[FAIL] S45 audit prefill medians {bad}")
sys.exit(1 if bad else 0)
PY
if [ -f "$REPO/results/round1/S45/raw/SHA256SUMS" ]; then
  if (cd "$REPO/results/round1/S45/raw" && sha256sum -c --quiet SHA256SUMS); then echo "[PASS] S45 raw records sha256"; else echo "[FAIL] S45 raw records sha256"; fail=1; fi
  python3 "$REPO/code/efficiency/microbench_report.py" --records "$REPO/results/round1/S45/raw/records.jsonl" \
      --env "$REPO/results/round1/S45/raw/env_*.json" --probe "$REPO/results/round1/S45/probe.json" \
      --out "$D/microbench.json" --tex "$D/microbench_table.tex" > "$D/report.log" 2>&1 || fail=1
  if cmp -s "$D/microbench.json" "$REPO/results/efficiency/microbench.json"; then echo "[PASS] S45 microbench.json reproduced"; else echo "[FAIL] S45 microbench.json differs"; fail=1; fi
fi
if [ "${S45_SELFTEST:-0}" = 1 ]; then
  python3 "$REPO/code/efficiency/microbench.py" --selftest-cpu > "$D/selftest.log" 2>&1 && echo "[PASS] S45 selftest" || { echo "[FAIL] S45 selftest"; fail=1; }
fi
exit $fail
