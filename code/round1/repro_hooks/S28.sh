#!/usr/bin/env bash
# S28 hook for code/tools/reproduce_cpu.sh: extended capture pipeline (code/round1/S28).
#   (1) code/round1/S28/tests_runpod_capture_r3.py: the archived tests_runpod_capture.py suite run against
#       runpod_capture_r3 + the S28 tests (head plans, --dedup-kv, byte identity of default outputs with the
#       archived tool, persist=False sinks, synthetic-only inputs, plan hashing, geometry, pod-check rules);
#   (2) real data: build_h2_manifest + structure_h2.fit_geometry on the archived Llama captures, layer 0,
#       items 0-1, must reproduce data/geometry_compact.npz bit for bit (llama.L0.h0/h1, 4 fields).
# A sha256 change of the S28 modules against results/round1/S28/source_sha256.json is reported as WARN.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T.  Writes only under $OUT/S28.  ~1 min.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S28"
mkdir -p "$dst/tmp"
export TMPDIR="$dst/tmp"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
rc=0
python3 code/round1/S28/tests_runpod_capture_r3.py --json "$dst/tests.json" > "$dst/tests.log" 2>&1 || rc=1
grep -E "^(FAIL|ERROR):" "$dst/tests.log" | head -n 20 || true
python3 - "$REPO" "$dst" "$RES/round1/S28/source_sha256.json" <<'EOF' || rc=1
import hashlib, json, os, sys
repo, dst, sha_path = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "code/round1/S28"))
import numpy as np
import capture_io as cio
m = cio.build_h2_manifest(os.path.join(repo, "data/captures/llama"), "llama", items=(0, 1), layers=(0,))
fit = cio.fit_geometry(m, legacy_keys=True)
compact = np.load(os.path.join(repo, "data/geometry_compact.npz"))
bad = [f"{k}.{f}" for k in ("llama.L0.h0", "llama.L0.h1") for f in cio.FIELDS
       if not np.array_equal(np.asarray(fit[k][f], dtype=np.float64), compact[f"{k}.{f}"])]
json.dump(dict(units=len(m["units"]), keys=sorted(fit), not_bitwise=bad), open(os.path.join(dst, "geometry_L0.json"), "w"), indent=1)
if bad or len(m["units"]) != 20:
    print("S28: geometry refit differs from geometry_compact.npz:", bad, len(m["units"])); sys.exit(1)
if os.path.exists(sha_path):
    rec = json.load(open(sha_path))
    for name, h in rec.items():
        cur = hashlib.sha256(open(os.path.join(repo, "code/round1/S28", name), "rb").read()).hexdigest()
        if cur != h:
            print(f"S28: WARN {name} sha256 changed since S28 ({h[:12]} -> {cur[:12]}); rerun run_s28_tests.sh")
print("S28: geometry refit L0 bitwise OK")
EOF
python3 -c "import json,sys; d=json.load(open('$dst/tests.json')); print('S28 tests', d['total'], 'ok' if d['ok'] else 'FAIL'); sys.exit(0 if d['ok'] else 1)" || rc=1
exit $rc
