#!/usr/bin/env bash
# S34 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. s34_analysis.py re-run from the unit JSONs (results/e2e_r3_center S34 arm + results/e2e_r2 references +
#     results/e2e_r3 S32 drop arms + results/round1/S34/podcheck_units): s34_stats.json, judgment.json,
#     validation.json, regress.json, sensitivity.json, summary.md and results/e2e_r3_center/summary.json must be
#     byte-identical to the archive.
#  2. validation: 200 + 200 units of fixed_mean_1/4_ctr@a4, all validation.passed, cost identical to the @a4 units,
#     provenance = the bound r3 code; pod regression passes the S19 (d) criteria on 40/40 units.
#  3. the S34 stamp in results/e2e_r3/PLAN.json and results/round1/S34/binding.json carries the registered 17a hash.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S34"
ref="$RES/round1/S34"
mkdir -p "$o"
rc=0
source "$REPO/code/env.sh" 2>/dev/null || true
python3 "$REPO/code/round1/S34/s34_analysis.py" --out "$o" --summary "$o/e2e_r3_center_summary.json" > "$o/analysis.log" 2>&1 \
  || { echo "s34_analysis.py -> FAIL"; tail -5 "$o/analysis.log"; rc=1; }
for f in s34_stats.json judgment.json validation.json regress.json sensitivity.json summary.md; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S34 $f byte-identical -> PASS"
  else echo "S34 $f differs -> FAIL"; rc=1; fi
done
if cmp -s "$o/e2e_r3_center_summary.json" "$RES/e2e_r3_center/summary.json"; then echo "S34 e2e_r3_center/summary.json byte-identical -> PASS"
else echo "S34 e2e_r3_center/summary.json differs -> FAIL"; rc=1; fi
python3 - "$o/validation.json" "$o/regress.json" <<'EOF' || rc=1
import json, sys
v, r = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
ok = True
for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
    x = v[run]
    ok &= x["ok"]
    print(f"S34 {run} {x['arm']}: {x['n_passed']}/{x['n_json']} passed, failed files {x['n_failed_files']}, input sha "
          f"{x['n_input_sha_match_e2e_r2']}/200, cost_frac identical to @a4 {x['cost_frac_identical_to_a4_units']}/200, "
          f"mean {x['mean_cost_frac_4dp']} (@a4 {x['mean_cost_frac_a4_4dp']}), provenance bound {x['provenance_matches_binding']} "
          f"-> {'PASS' if x['ok'] else 'FAIL'}")
print(f"S34 pod regression {r['n']} units, S19 (d) all pass {r['all_pass_S19_d']} (gen_ids equal {r['gen_ids_equal']}/{r['n']}) "
      f"-> {'PASS' if r['all_pass_S19_d'] else 'FAIL'}")
ok &= r["all_pass_S19_d"]
sys.exit(0 if ok else 1)
EOF
python3 "$REPO/code/round1/S18/prereg_stamp.py" check --step S34 --json "$RES/e2e_r3/PLAN.json" \
    --json "$RES/round1/S34/binding.json" > "$o/prereg_check.log" 2>&1 \
  && echo "S34 prereg stamp (17a hash) in PLAN.json and binding.json -> PASS" \
  || { echo "S34 prereg stamp -> FAIL"; cat "$o/prereg_check.log"; rc=1; }
exit $rc
