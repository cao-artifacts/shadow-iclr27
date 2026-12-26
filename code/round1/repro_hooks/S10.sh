#!/usr/bin/env bash
# S10 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# (1) unit tests of code/anchor/diag/{prop1_terms_dev,fullmass_corr_dev}.py (synthetic data);
# (2) re-runs fullmass_corr_dev.py and the prop1_terms_dev.py report (from the B2 npz files and the
#     archived direct recomputation) and requires byte-identical JSON/MD to results/round1/S10/;
# (3) spot-checks the archived direct recomputation: recomputes the first 2 Llama capture files
#     (8 windows) and compares every stored field (atol 1e-6 in V_max units / mass units).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
cd "$REPO" || exit 1
source code/env.sh
o="$OUT/S10"
ref="$RES/round1/S10"
mkdir -p "$o/direct_spot"
rc=0
python3 code/anchor/diag/tests_prop1_terms_dev.py > "$o/tests.log" 2>&1 \
  && echo "S10 unit tests -> PASS" || { echo "S10 unit tests -> FAIL (see $o/tests.log)"; rc=1; }
python3 code/anchor/diag/fullmass_corr_dev.py --b2-root results/pod_results/b2 \
  --out "$o/fullmass_corr_dev.json" --check-aggregate results/b2/aggregate.json \
  --check-prototype results/round1/S10/prototype/h_check.json > /dev/null 2>&1 || { echo "S10 fullmass_corr_dev.py failed -> FAIL"; rc=1; }
python3 code/anchor/diag/prop1_terms_dev.py report --b2-root results/pod_results/b2 \
  --direct-dir results/round1/S10/direct --prototypes results/round1/S10/prototype \
  --out "$o/prop1_terms_dev.json" > /dev/null 2>&1 || { echo "S10 prop1_terms_dev.py report failed -> FAIL"; rc=1; }
for f in fullmass_corr_dev.json fullmass_corr_dev.md prop1_terms_dev.json prop1_terms_dev.md; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S10 $f byte-identical -> PASS"; else echo "S10 $f differs -> FAIL"; rc=1; fi
done
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 code/anchor/diag/prop1_terms_dev.py direct --captures data/captures \
  --b2-root results/pod_results/b2 --out-dir "$o/direct_spot" --models llama --workers 1 --limit 2 > /dev/null 2>&1 \
  || { echo "S10 direct spot run failed -> FAIL"; rc=1; }
python3 - "$o/direct_spot/direct_llama.npz" "$ref/direct/direct_llama.npz" <<'EOF' || rc=1
import sys, numpy as np
new, old = np.load(sys.argv[1]), np.load(sys.argv[2])
ids = [str(x) for x in old["window_ids"]]
idx = [ids.index(str(w)) for w in new["window_ids"]]
worst = max(float(np.nanmax(np.abs(new[k] - old[k][idx]))) for k in new.files
            if k.startswith(("r32.", "r64.")))
ok = len(idx) == 8 and worst <= 1e-6
print(f"S10 direct spot check ({len(idx)} windows, max abs diff {worst:.1e}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
exit $rc
