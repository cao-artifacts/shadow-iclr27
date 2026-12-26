#!/usr/bin/env bash
# S51 hook for code/tools/reproduce_cpu.sh (CPU only; env REPO, RES, OUT, T; writes only under $OUT/S51).
#   (1) row0_tolerance.py re-runs the look-ahead cases of the S15 single-layer causality matrix and must
#       reproduce the archived absolute row-0 changes bit for bit; its numbers must equal
#       results/round1/S51/row0_tolerance.json (sha fields aside: a later r3 change only WARNs);
#   (2) s51_numbers.py recomputes every S51 number from the unit JSONs (S08 tool + registered S18 functions),
#       asserts equality with the archived S32/S33 outputs, and --check-tex checks every claimed snippet (claims.json),
#       the two generated table blocks, the retired placeholder sentences and the banned wording; its five
#       outputs must equal results/round1/S51/ byte for byte;
#   (3) causal_audit.py lists every 'causal' in tex/ and main.tex; an UNCLASSIFIED occurrence is a WARN.
# ~20 s.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S51"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
rc=0
if python3 code/round1/S51/row0_tolerance.py --out "$dst/row0_tolerance.json" > "$dst/row0.log" 2>&1; then
  python3 - "$dst/row0_tolerance.json" "$RES/round1/S51/row0_tolerance.json" <<'EOF' || rc=1
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
shas = [k for k in ("gate_module_sha256", "tests_module_sha256", "torch") if a.get(k) != b.get(k)]
for k in ("gate_module_sha256", "tests_module_sha256", "torch"):
    a.pop(k, None); b.pop(k, None)
if a != b:
    print("S51: row0_tolerance numbers differ from results/round1/S51/row0_tolerance.json -> FAIL"); sys.exit(1)
print("S51: row0_tolerance reproduced (rel max %.3e)" % max(c["row0_rel_max"] for c in a["configs"].values()
                                                           if c["remainder"] == "zero-order")
      + (" -- WARN: changed since S51: " + ", ".join(shas) if shas else ""))
EOF
else
  echo "S51: row0_tolerance.py FAIL"; tail -5 "$dst/row0.log"; rc=1
fi
if python3 code/round1/S51/s51_numbers.py --repo "$REPO" --out "$dst" --check-tex > "$dst/s51_numbers.log" 2>&1; then
  echo "S51: s51_numbers.py $(grep -E '^claims:' "$dst/s51_numbers.log") -> PASS"
else
  echo "S51: s51_numbers.py -> FAIL"; tail -15 "$dst/s51_numbers.log"; rc=1
fi
n=0; ok=0
for f in s51_numbers.json s51_numbers.md claims.json tab_e2e.tex tab_app_e2e_r3.tex; do
  n=$((n + 1))
  if cmp -s "$dst/$f" "$RES/round1/S51/$f"; then ok=$((ok + 1)); else echo "S51: $f differs from results/round1/S51/$f"; rc=1; fi
done
echo "S51: $ok/$n outputs byte-identical to results/round1/S51"
python3 code/round1/S51/causal_audit.py --repo "$REPO" --out "$dst" > "$dst/causal_audit.log" 2>&1
if grep -q "unclassified: 0" "$dst/causal_audit.log"; then
  echo "S51: causal audit $(head -1 "$dst/causal_audit.log")"
else
  echo "S51: WARN causal audit: $(head -1 "$dst/causal_audit.log") (see $dst/causal_audit.md)"
fi
exit $rc
