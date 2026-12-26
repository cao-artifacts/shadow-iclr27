#!/usr/bin/env bash
# S18 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. tests_prereg_analysis.py: the registered analysis reproduces the S08 endpoints bit for bit on e2e_r2
#     (five-task total and the four-task no-floor endpoint), registered task sets, decision functions.
#  2. power_table.py re-run into $OUT/S18: power_table.json and .md byte-identical to results/round1/S18/
#     (power table recomputed from the S08 output; lb_fresh_counts.json is an input, not recomputed here).
#  3. prereg_stamp.py verify: 17a/17b/17c sha256 equal to the registration (FAIL if a frozen note changed);
#     registered analysis code: WARN only (a later fix is allowed when recorded in the run bindings);
#     code/runpod/prereg_r3.json and results/e2e_r3/PLAN.json carry the registered note hashes.
#  4. docs/planning/decisions_round1.md section 5 quotes the registered 17a/17b/17c sha256.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S18"
ref="$REPO/results/round1/S18"
mkdir -p "$o"
rc=0
python3 "$REPO/code/round1/S18/tests_prereg_analysis.py" > "$o/tests.log" 2>&1 \
  && echo "S18 tests_prereg_analysis.py $(tail -1 "$o/tests.log") -> PASS" \
  || { echo "S18 tests_prereg_analysis.py -> FAIL"; grep FAIL "$o/tests.log" | head -5; rc=1; }
python3 "$REPO/code/round1/S18/power_table.py" --out "$o" > "$o/power_table.log" 2>&1 \
  || { echo "S18 power_table.py -> FAIL"; tail -5 "$o/power_table.log"; rc=1; }
for ext in json md; do
  if cmp -s "$o/power_table.$ext" "$ref/power_table.$ext"; then echo "S18 power_table.$ext byte-identical -> PASS"
  else echo "S18 power_table.$ext differs -> FAIL"; rc=1; fi
done
python3 "$REPO/code/round1/S18/prereg_stamp.py" verify > "$o/verify.log" 2>&1
vrc=$?
grep -E "^(FAIL|WARN)" "$o/verify.log" | sed 's/^/S18 prereg verify: /'
if [ $vrc -eq 0 ]; then echo "S18 prereg verify (17a/17b/17c frozen, ledger and PLAN carry them) -> PASS"
else echo "S18 prereg verify -> FAIL"; rc=1; fi
python3 - "$REPO" <<'EOF' || rc=1
import json, os, sys
repo = sys.argv[1]
reg = json.load(open(os.path.join(repo, "results/round1/S18/prereg_registration.json")))
dec = open(os.path.join(repo, "docs/planning/decisions_round1.md"), encoding="utf-8").read()
sec = dec.split("## 第 5 节", 1)[1] if "## 第 5 节" in dec else ""
miss = [k for k, v in reg["notes"].items() if v["sha256"] not in sec]
print(f"S18 decisions_round1.md section 5 quotes the registered sha256 of 17a/17b/17c -> {'PASS' if not miss else 'FAIL ' + str(miss)}")
sys.exit(1 if miss else 0)
EOF
exit $rc
