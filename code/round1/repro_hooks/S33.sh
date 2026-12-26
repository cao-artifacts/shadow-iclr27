#!/usr/bin/env bash
# S33 hook for code/tools/reproduce_cpu.sh (CPU only; env REPO, RES, OUT, T; writes only under $OUT/S33).
#   (1) 0a: code/anchor/prefix_invariance_real.py --tiny (tiny random Llama / Qwen3, recomputed selection sets
#       vs the gate) must pass every check;
#   (2) 0b: the real_model section rebuilt from the archived pod records (results/round1/S33/prefix_real/*.json)
#       equals results/round1/S33/real_model_section.json (timestamp aside) and results/e2e_r3/causality_tests.json
#       carries it as `real_model`;
#   (3) r3 GPU regression: compare_regress.py on the archived units reproduces results/round1/S33/r3_regress.json;
#   (4) main analysis: analyze_s33.py on results/e2e_r3 + results/e2e_r2 reproduces s33_analysis.json byte for byte
#       (registered bootstrap is deterministic).
# ~2-3 min.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S33"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
rc=0
python3 code/anchor/prefix_invariance_real.py --tiny --out "$dst/tiny.json" > "$dst/tiny.log" 2>&1 || { echo "S33: 0a tiny FAIL"; rc=1; }
python3 code/round1/S33/build_real_model_section.py --no-timestamp --out "$dst/real_model_section.json" > "$dst/rms.log" 2>&1 || rc=1
python3 code/round1/S33/compare_regress.py --regress "$RES/round1/S33/regress/out" --out "$dst/r3_regress.json" > "$dst/regress.log" 2>&1 || rc=1
if [ -f "$RES/round1/S33/s33_analysis.json" ]; then
    python3 code/round1/S33/analyze_s33.py --out "$dst/analysis" --scratch "$dst/merged" \
        --r3-root "$RES/e2e_r3" --r2-root "$RES/e2e_r2" --binding "$RES/round1/S33/binding.json" \
        $( [ -n "$(ls "$RES"/e2e_r3/fd_llama3b_16k/*.fixed_mean_13-64_b8.json 2>/dev/null)" ] && echo --arms-extra fixed_mean_13/64@b8 ) \
        > "$dst/analysis.log" 2>&1 || rc=1
fi
python3 - "$dst" "$RES" <<'EOF' || rc=1
import json, os, sys
dst, res = sys.argv[1:3]
bad = []
t = json.load(open(os.path.join(dst, "tiny.json")))
if not t["ok"]:
    bad.append(f"0a tiny {t['passed']}/{t['total']}")
a = json.load(open(os.path.join(dst, "real_model_section.json")))
b = json.load(open(os.path.join(res, "round1/S33/real_model_section.json")))
a.pop("created_utc", None); b.pop("created_utc", None)
if a != b:
    bad.append("real_model section differs from the archive")
c = json.load(open(os.path.join(res, "e2e_r3/causality_tests.json")))
if (c.get("real_model") or {}).get("verdicts") != b["verdicts"]:
    bad.append("causality_tests.json real_model verdicts missing or different")
r = json.load(open(os.path.join(dst, "r3_regress.json")))
r0 = json.load(open(os.path.join(res, "round1/S33/r3_regress.json")))
if r != r0:
    bad.append("r3 regression comparison differs")
arch = os.path.join(res, "round1/S33/s33_analysis.json")
if os.path.exists(arch):
    new = os.path.join(dst, "analysis", "s33_analysis.json")
    if not os.path.exists(new) or open(new, "rb").read() != open(arch, "rb").read():
        bad.append("s33_analysis.json not reproduced byte for byte")
if bad:
    print("S33: FAIL", bad)
    sys.exit(1)
print(f"S33: 0a tiny {t['passed']}/{t['total']}, real_model section == archive, r3 regression == archive"
      + (", s33_analysis.json byte-identical" if os.path.exists(arch) else ", (main analysis not archived yet)") + " -> PASS")
EOF
exit $rc
