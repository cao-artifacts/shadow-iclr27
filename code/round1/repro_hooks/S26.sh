#!/usr/bin/env bash
# S26 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# 1. tests_set_overlap.py: brute-force float64 set/mass recomputation, gate-selector equality on a real capture,
#    layouts, invariants and the capsweep analyzer path.
# 2. Re-aggregates the consolidated per-unit arrays (dev and test) and requires byte-identical
#    set_overlap_{dev,test}.{json,md}.
#    headline.py regenerates set_overlap.json and propE_union_rows.py (S30's cost_propE with the measured union)
#    regenerates propE_union_rows.{json,md} byte-identically.
# 3. Recomputes 6 random test units from the captures and compares with the stored per-unit array
#    (set statistics exact, masses <= 1e-6).
# 4. Checks the frozen protocol hash and the reported decision branch.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
export FD_CODE_DIR="$REPO/code/main_campaign/code"
R="$REPO/results/round1/S26"
C="$REPO/code/round1/S26"
dst="$OUT/S26"
mkdir -p "$dst"
python3 "$C/tests_set_overlap.py" > "$dst/tests.txt" || { tail -20 "$dst/tests.txt"; echo "S26: unit tests FAIL"; exit 1; }
for split in dev test; do
  python3 "$C/set_overlap.py" aggregate --units "$R/units_$split.npz" --split "$split" \
      --out "$dst/set_overlap_$split.json" > /dev/null
  # the "source" field records the input path; compare with it normalised
  python3 - "$dst/set_overlap_$split.json" "$R/set_overlap_$split.json" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
a.pop("source"); b.pop("source")
if a != b:
    sys.exit(f"S26: {sys.argv[2]} differs from the re-aggregation -> FAIL")
EOF
  diff <(grep -v '^Units' "$dst/set_overlap_$split.md") <(grep -v '^Units' "$R/set_overlap_$split.md") > /dev/null \
    || { echo "S26: set_overlap_$split.md differs -> FAIL"; exit 1; }
done
python3 "$C/headline.py" "$dst/set_overlap.json" > /dev/null
cmp "$dst/set_overlap.json" "$R/set_overlap.json" || { echo "S26: set_overlap.json differs -> FAIL"; exit 1; }
python3 "$C/propE_union_rows.py" "$dst" > /dev/null
for f in propE_union_rows.json propE_union_rows.md; do
  cmp "$dst/$f" "$R/$f" || { echo "S26: $f differs -> FAIL"; exit 1; }
done
python3 "$C/set_overlap.py" recheck --units "$R/units_test.npz" --sample 6 --threads 1 --out "$dst/recheck.json" > /dev/null \
  || { echo "S26: recheck of 6 test units FAIL"; cat "$dst/recheck.json"; exit 1; }
python3 - "$R" <<'EOF'
import hashlib, json, os, sys
R = sys.argv[1]
prot = json.load(open(os.path.join(R, "protocol_frozen.json")))
body = json.dumps(prot["protocol"], sort_keys=True).encode()
if hashlib.sha256(body).hexdigest() != prot["sha256"]:
    sys.exit("S26: protocol_frozen.json hash mismatch -> FAIL")
t = json.load(open(os.path.join(R, "set_overlap_test.json")))
if t["decision"]["branch"] != prot["reported_branch_test"]:
    sys.exit("S26: decision branch differs from the reported one -> FAIL")
EOF
echo "S26: PASS"
