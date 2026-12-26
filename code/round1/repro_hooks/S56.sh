#!/usr/bin/env bash
# S56 hook for code/tools/reproduce_cpu.sh (CPU only; env REPO, RES, OUT, T; writes only under $OUT/S56).
#   (1) step-0 patch: code/round1/S56/tests_s56_patch.py (tiny random Llama / Qwen3 / Mistral; r3 == r3f golden,
#       whitelist, sliding-window criterion, Mistral exact == sdpa, fresh-task registration) must pass every check;
#   (2) golden regression: compare_golden.py on the archived pod units reproduces results/round1/S56/golden_regress.json;
#   (3) design: timing_model.py and s56_design.py (pilot units, archived H100 units) reproduce timing.json and
#       design.json (task sets, n, cut factor, power) and the alloc files;
#   (4) preregistration: prereg_stamp.py check --step S56 on PLAN.json and binding.json; addendum sha256 = binding;
#   (5) main analysis: analyze_s56.py on results/e2e_fresh + binding.json reproduces s56_analysis.json byte for byte.
# ~2 min.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S56"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
rc=0
python3 code/round1/S56/tests_s56_patch.py --json "$dst/tests.json" > "$dst/tests.log" 2>&1 || { echo "S56: patch tests FAIL"; rc=1; }
python3 code/round1/S56/compare_golden.py --units "$RES/round1/S56/golden/out/golden" --out "$dst/golden_regress.json" \
    > "$dst/golden.log" 2>&1 || rc=1
python3 code/round1/S56/timing_model.py --out "$dst/timing.json" --mistral-smoke "$RES/round1/S56/smoke/smoke_mistral.json" \
    > "$dst/timing.log" 2>&1 || rc=1
BUD=$(python3 -c "import json;print(json.load(open('$RES/round1/S56/design.json'))['budget']['gpu_h_available'])")
python3 code/round1/S56/s56_design.py --pilot "$RES/e2e_fresh/pilot" --timing "$RES/round1/S56/timing.json" \
    --budget-gpu-h "$BUD" --out "$dst/design.json" --alloc-dir "$dst/alloc" > "$dst/design.log" 2>&1 || rc=1
python3 code/round1/S18/prereg_stamp.py check --step S56 --json "$RES/e2e_r3/PLAN.json" \
    --json "$RES/round1/S56/binding.json" > "$dst/stamp.log" 2>&1 || rc=1
if [ -f "$RES/round1/S56/s56_analysis.json" ]; then
    python3 code/round1/S56/analyze_s56.py --units "$RES/e2e_fresh" --binding "$RES/round1/S56/binding.json" \
        --out "$dst/analysis" > "$dst/analysis.log" 2>&1 || rc=1
fi
python3 - "$dst" "$RES" "$REPO" <<'EOF' || rc=1
import hashlib, json, os, sys
dst, res, repo = sys.argv[1:4]
bad = []
t = json.load(open(os.path.join(dst, "tests.json")))
if t["passed"] != t["n"]:
    bad.append(f"patch tests {t['passed']}/{t['n']}")
for name in ("golden_regress.json", "timing.json", "design.json"):
    a = json.load(open(os.path.join(dst, name)))
    b = json.load(open(os.path.join(res, "round1/S56", name)))
    if a != b:
        bad.append(f"{name} not reproduced")
for f in os.listdir(os.path.join(res, "round1/S56/alloc")):
    if json.load(open(os.path.join(dst, "alloc", f))) != json.load(open(os.path.join(res, "round1/S56/alloc", f))):
        bad.append(f"alloc {f} not reproduced")
b = json.load(open(os.path.join(res, "round1/S56/binding.json")))
add = os.path.join(repo, b["prereg"]["extra"]["addendum"])      # prereg block written by prereg_stamp.py stamp
if hashlib.sha256(open(add, "rb").read()).hexdigest() != b["prereg_sha256_in_units"]["17a_S56_addendum.md"] \
        or b["prereg"]["extra"]["addendum_sha256"] != b["prereg_sha256_in_units"]["17a_S56_addendum.md"]:
    bad.append("addendum sha256 differs from the binding")
arch = os.path.join(res, "round1/S56/s56_analysis.json")
if os.path.exists(arch):
    new = os.path.join(dst, "analysis", "s56_analysis.json")
    if not os.path.exists(new) or open(new, "rb").read() != open(arch, "rb").read():
        bad.append("s56_analysis.json not reproduced byte for byte")
if bad:
    print("S56: FAIL", bad)
    sys.exit(1)
print(f"S56: patch tests {t['passed']}/{t['n']}, golden/timing/design/alloc reproduced, stamp check PASS, addendum sha ok"
      + (", s56_analysis.json byte-identical" if os.path.exists(arch) else ", (main analysis not archived yet)") + " -> PASS")
EOF
grep -q "^PASS" "$dst/stamp.log" || { echo "S56: stamp check FAIL"; rc=1; }
exit $rc
