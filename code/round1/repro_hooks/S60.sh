#!/usr/bin/env bash
# S60 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. s60_analysis.py re-run from the unit JSONs (results/e2e_r3 S60 arms quoka_mean_1/4, quoka_drop_1/4,
#     fixed_rk16off_1/4@a4 + S32 fixed_drop_1/4@a4, results/e2e_r2 exact and fixed_mean_1/4@a4, and
#     results/round1/S60/podcheck_units): s60_stats.json, judgment.json, validation.json, regress.json, gate.json,
#     pertask_stats.json, summary.json and summary.md must be byte-identical to the archive.
#  2. validation: 200 + 200 units per S60 arm, all validation.passed, input sha = e2e_r2, prereg sha256 = registered
#     17a/17b + the binding, source sha = bound r3b code, cost_frac = S09/S72 closed form and within 1% of the @a4 unit;
#     pod regression passes on every pod; first-GPU gate < 70 GB.
#  3. the S60 stamp in results/e2e_r3/PLAN.json, code/runpod/ledger_r3_S60.json and the binding carries 17a and 17b.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S60"
ref="$RES/round1/S60"
mkdir -p "$o/tmp"
rc=0
source "$REPO/code/env.sh" 2>/dev/null || true
TMPDIR="$o/tmp" python3 "$REPO/code/round1/S60/s60_analysis.py" --out "$o" > "$o/analysis.log" 2>&1 \
  || { echo "s60_analysis.py -> FAIL"; tail -5 "$o/analysis.log"; rc=1; }
for f in s60_stats.json judgment.json validation.json regress.json gate.json pertask_stats.json summary.json summary.md; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S60 $f byte-identical -> PASS"
  else echo "S60 $f differs -> FAIL"; rc=1; fi
done
python3 - "$o/validation.json" "$o/regress.json" "$o/gate.json" "$o/judgment.json" <<'EOF' || rc=1
import json, sys
v, r, g, j = (json.load(open(p)) for p in sys.argv[1:5])
ok = True
for run, arms in v.items():
    for arm, x in arms.items():
        ok &= x["ok"]
        print(f"S60 {run} {arm}: {x['n_passed']}/{x['n_json']} passed, failed files {x['n_failed_files']}, input sha "
              f"{x['n_input_sha_match_e2e_r2']}/200, prereg sha {x['n_prereg_sha_as_registered']}/200, code sha "
              f"{x['n_source_sha_as_bound']}/200, cost = closed form {x['n_cost_frac_equal_closed_form']}/200, within 1% of "
              f"{x['cost_ref_arm']} {x['n_cost_within_1pct_of_ref_unit']}/200 -> {'PASS' if x['ok'] else 'FAIL'}")
print(f"S60 pod regression {r['n']} units, all pods pass {r['all_pass']} (gen_ids equal {r['gen_ids_equal']}/{r['n']}) "
      f"-> {'PASS' if r['all_pass'] else 'FAIL'}")
print(f"S60 first-GPU gate {g['n']} units, max peak {g['max_peak_allocated_GB']:.2f} GB < 70 -> {'PASS' if g['all_below_70GB'] else 'FAIL'}")
print("S60 registered branch per model:", j["branch_per_model"])
ok &= r["all_pass"] and g["all_below_70GB"]
sys.exit(0 if ok else 1)
EOF
python3 "$REPO/code/round1/S18/prereg_stamp.py" check --step S60 --json "$RES/e2e_r3/PLAN.json" \
    --json "$REPO/code/runpod/ledger_r3_S60.json" --json "$RES/e2e_r3/prereg_binding_S60.json" > "$o/prereg_check.log" 2>&1 \
  && echo "S60 prereg stamp (17a, 17b hashes) in PLAN.json, ledger and binding -> PASS" \
  || { echo "S60 prereg stamp -> FAIL"; cat "$o/prereg_check.log"; rc=1; }
exit $rc
