#!/usr/bin/env bash
# S08 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
#  1. Re-runs code/anchor/fd_anchor_pertask.py all (per-task pairs, remainder vs drop, failures, qrows,
#     verify_rel) from the archived unit JSONs; every output must be byte-identical to results/round1/S08/,
#     and the total rows must equal results/e2e_r2/<run>/summary.json bit for bit (the tool's own check).
#  2. Runs the unit tests (tests_fd_anchor_pertask.py, synthetic data incl. the 2x2 interaction test).
#  3. paper_numbers.json key e2e_r2_verify_rel: rebuilt from the freshly recomputed verify_rel.json it must
#     be JSON-equal to results/paper_numbers.json (this also checks the copy stored in build_paper_numbers.py).
#  4. Current manuscript: the verify_rel range quoted in tex/setup.tex ("relative Frobenius norm of $a$ to
#     $b$") must equal the recomputed min/max rounded to 4 decimals (skipped if the sentence is gone).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S08"
ref="$RES/round1/S08"
mkdir -p "$o"
rc=0
python3 "$REPO/code/anchor/fd_anchor_pertask.py" all --repo "$REPO" --out "$o" \
  || { echo "fd_anchor_pertask all (incl. bitwise summary.json check) -> FAIL"; rc=1; }
for f in pertask_stats remainder_vs_drop failures qrows verify_rel; do
  for ext in json md; do
    if cmp -s "$o/$f.$ext" "$ref/$f.$ext"; then echo "S08 $f.$ext byte-identical -> PASS"
    else echo "S08 $f.$ext differs -> FAIL"; rc=1; fi
  done
done
python3 "$REPO/code/anchor/tests_fd_anchor_pertask.py" > "$o/tests.log" 2>&1 \
  && echo "tests_fd_anchor_pertask.py $(tail -1 "$o/tests.log") -> PASS" \
  || { echo "tests_fd_anchor_pertask.py -> FAIL"; tail -5 "$o/tests.log"; rc=1; }
if python3 "$T/build_paper_numbers.py" --results "$RES" --verify-rel-json "$o/verify_rel.json" > "$o/paper_numbers.check.txt"; then
  echo "paper_numbers e2e_r2_verify_rel from recomputed verify_rel.json: $(grep 'json-equal' "$o/paper_numbers.check.txt") -> PASS"
else echo "paper_numbers with recomputed verify_rel -> FAIL"; tail -5 "$o/paper_numbers.check.txt"; rc=1; fi
python3 - "$o/verify_rel.json" "$REPO/tex/setup.tex" <<'EOF' || rc=1
import json, re, sys
v = json.load(open(sys.argv[1]))
tex = open(sys.argv[2], encoding="utf-8").read()
m = re.search(r"relative Frobenius\s+norm\s+of\s+\$?([0-9.]+)\$?\s+to\s+\$?([0-9.]+)\$?", tex)
if not m:
    print("tex/setup.tex no longer quotes the verify_rel range -> SKIP (PASS)")
    sys.exit(0)
want = (f"{v['min']:.4f}", f"{v['max']:.4f}")
got = (m.group(1), m.group(2))
ok = got == want
print(f"tex/setup.tex verify_rel range {got[0]}-{got[1]} vs recomputed {want[0]}-{want[1]} -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
exit $rc
