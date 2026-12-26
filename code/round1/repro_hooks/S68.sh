#!/usr/bin/env bash
# S68 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Runs code/anchor/tests_theory_identities.py (appendix identities, bounds and gate_layer boundary
# conventions) through compat_layout.sh, writes $OUT/S68/unit_tests.json, and compares every test's
# pass flag, known-defect flag and tolerance with the archived results/round1/S68/unit_tests.json.
# Deviations are not compared byte for byte (they depend on BLAS/thread count); the test set, the
# verdicts and the thresholds must be identical, the run must pass, and the coverage map must be complete.
set -euo pipefail
: "${REPO:?}" "${OUT:?}" "${T:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
dst="$OUT/S68"
mkdir -p "$dst"
if ! "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/tests_theory_identities.py \
      --out "$dst/unit_tests.json" > "$dst/stdout.txt" 2>&1; then
  tail -n 20 "$dst/stdout.txt"
  echo "S68: tests_theory_identities.py exited non-zero -> FAIL"
  exit 1
fi
python3 - "$dst/unit_tests.json" "$REPO/results/round1/S68/unit_tests.json" <<'EOF'
import json, sys
new, ref = (json.load(open(p)) for p in sys.argv[1:3])
N = {t["name"]: t for t in new["tests"]}
R = {t["name"]: t for t in ref["tests"]}
bad = []
if set(N) != set(R):
    bad.append(("test set", sorted(set(N) ^ set(R))))
for name, r in R.items():
    n = N.get(name)
    if n is None:
        continue
    for key in ("pass", "known_defect", "tol", "labels"):
        if n[key] != r[key]:
            bad.append((name, key, n[key], r[key]))
if not new["summary"]["all_pass"]:
    bad.append(("summary.all_pass", False))
if new["coverage"]["missing"]:
    bad.append(("coverage.missing", new["coverage"]["missing"]))
if [d["id"] for d in new["known_defects"]] != [d["id"] for d in ref["known_defects"]]:
    bad.append(("known_defects", [d["id"] for d in new["known_defects"]]))
if bad:
    print("S68 mismatch vs results/round1/S68/unit_tests.json:", bad)
    sys.exit(1)
s = new["summary"]
print("S68: %d tests, %d pass, %d known defect(s); verdicts, tolerances and coverage identical to archive -> PASS"
      % (s["n_tests"], s["n_pass"], s["n_known_defect"]))
EOF
