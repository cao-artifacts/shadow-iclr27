#!/usr/bin/env bash
# S32 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. tests_contrast.py: the S32 linear-contrast mode reproduces prereg_analysis.endpoint, S08 pair()
#     and S08 interaction_2x2 on synthetic data.
#  2. s32_analysis.py re-run from the unit JSONs (results/e2e_r3 new drop arms + results/e2e_r2 references):
#     s32_stats.json, judgment.json, validation.json, summary.json, cost_check.json, summary.md and
#     relq_per_input.json must be
#     byte-identical to results/round1/S32/.
#  3. cost precheck (closed-form cost_frac of the S32 arms) byte-identical.
#  4. every S32 arm: 400 units, all validation.passed, cost_frac within 1e-4 of the closed form
#     (read from the recomputed validation.json).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S32"
ref="$RES/round1/S32"
mkdir -p "$o"
rc=0
source "$REPO/code/env.sh" 2>/dev/null || true
python3 "$REPO/code/round1/S32/tests_contrast.py" > "$o/tests_contrast.log" 2>&1 \
  && echo "tests_contrast.py $(tail -1 "$o/tests_contrast.log") -> PASS" \
  || { echo "tests_contrast.py -> FAIL"; tail -5 "$o/tests_contrast.log"; rc=1; }
python3 "$REPO/code/round1/S32/s32_analysis.py" --out "$o" > "$o/analysis.log" 2>&1 \
  || { echo "s32_analysis.py -> FAIL"; tail -5 "$o/analysis.log"; rc=1; }
for f in s32_stats.json judgment.json validation.json summary.json cost_check.json summary.md relq_per_input.json; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S32 $f byte-identical -> PASS"
  else echo "S32 $f differs -> FAIL"; rc=1; fi
done
python3 "$REPO/code/round1/S32/cost_check.py" precheck --out "$o/cost_precheck.json" > /dev/null 2>&1
if cmp -s "$o/cost_precheck.json" "$ref/cost_precheck.json"; then echo "S32 cost_precheck.json byte-identical -> PASS"
else echo "S32 cost_precheck.json differs -> FAIL"; rc=1; fi
python3 - "$o/validation.json" <<'EOF' || rc=1
import json, sys
v = json.load(open(sys.argv[1]))
ok = True
for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
    for arm, r in v[run].items():
        good = r["ok"]
        ok &= good
        print(f"S32 {run} {arm}: {r['n_passed']}/{r['n_json']} passed, failed files {r['n_failed_files']}, "
              f"input sha match {r['n_input_sha_match_e2e_r2']}/200 -> {'PASS' if good else 'FAIL'}")
cc = v["cost_check"]
print(f"S32 cost_frac within {cc['tolerance']} of the closed form for every unit -> {'PASS' if cc['all_passed'] else 'FAIL'}")
ok &= cc["all_passed"]
sys.exit(0 if ok else 1)
EOF
exit $rc
