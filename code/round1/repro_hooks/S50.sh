#!/usr/bin/env bash
# S50 hook for code/tools/reproduce_cpu.sh (env REPO, RES, OUT, T; writes only under $OUT/S50).
#  1. Unit tests of rem:pointwise (code/round1/S50/tests_s50.py): rank count of part (a), Chebyshev bound <= minimax
#     degree, continuous (stationary-point) check, degree-1 closed form, shift invariance, Taylor endpoint property and
#     the finite-keys-vs-uniform scope example of part (b), Monte Carlo variance of part (c), prop:weighted corollary of
#     part (d), threshold sides, and consistency of results/round1/S50/degree_table.json.
#  2. Spot recomputation of degree thresholds, both bisection sides (eps = .1, n = 4, 6, 9, 12), against
#     degree_table.json (|dH| <= 1e-5).
#  3. Re-runs code/round1/S50/s50_numbers.py into $OUT/S50 and requires s50_numbers.json and tab_app_pointwise.tex to be
#     byte-identical to results/round1/S50/, then --check-tex on the manuscript (table block, every S50 claim with its
#     numbers, \cref{prop:weighted} exactly once in paradox.tex, labels present). SKIP of the recomputation (but not of
#     the manuscript check, done from the stored claims) if the S21 per-window files (gitignored) are absent.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
o="$OUT/S50"
ref="$RES/round1/S50"
mkdir -p "$o"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
rc=0
if python3 "$REPO/code/round1/S50/tests_s50.py" > "$o/tests.log" 2>&1; then
  echo "S50: tests_s50.py -> PASS ($(grep -c '^PASS' "$o/tests.log") checks)"
else
  grep '^FAIL' "$o/tests.log" | sed 's/^/S50: /'; echo "S50: tests_s50.py -> FAIL"; rc=1
fi
python3 - "$REPO/code/round1/S50" "$ref/degree_table.json" <<'PY' || rc=1
import json, sys
sys.path.insert(0, sys.argv[1])
import pointwise_degree as PD
d = json.load(open(sys.argv[2]))
row = {(r["n"], r["eps"]): r for r in d["rows"]}
bad = []
for n in (4, 6, 9, 12):
    r = row[(n, 0.1)]
    H, Hhi, _ = PD.threshold(n, 0.1, h_lo=min(r["H_taylor"], r["H_cheb"]), h_hi=r["H_cheb"])
    if abs(H - r["H_grid"]) > 1e-5 or abs(Hhi - r["H_grid_hi"]) > 1e-5:
        bad.append((n, H, r["H_grid"], Hhi, r["H_grid_hi"]))
print(f"S50: degree thresholds recomputed (eps=.1, n=4,6,9,12) -> {'PASS' if not bad else 'FAIL ' + str(bad)}")
sys.exit(1 if bad else 0)
PY
s21="$RES/round1/S21/e3_kernels"
if [ -s "$s21/llama/summary.jsonl" ] && [ -s "$s21/qwen/summary.jsonl" ]; then
  if python3 "$REPO/code/round1/S50/s50_numbers.py" --degree "$ref/degree_table.json" --bracket "$ref/degree_bracket.json" \
       --s21 "$s21" --agg "$s21/aggregate.json" --s40 "$RES/round1/S40/s40_numbers.json" --out "$o" \
       --tex-dir "$REPO/tex" --check-tex > "$o/check_tex.log" 2>&1; then
    sed 's/^/S50: /' "$o/check_tex.log"
  else
    sed 's/^/S50: /' "$o/check_tex.log"; echo "S50: s50_numbers.py --check-tex -> FAIL"; rc=1
  fi
  for f in s50_numbers.json tab_app_pointwise.tex; do
    if cmp -s "$o/$f" "$ref/$f"; then echo "S50: $f byte-identical -> PASS"
    else echo "S50: $f differs from results/round1/S50/$f -> FAIL"; rc=1; fi
  done
else
  echo "S50: S21 per-window files not present -> recomputation SKIP; checking the manuscript from the stored claims"
  python3 - "$ref" "$REPO/tex" <<'PY' || rc=1
import json, re, sys, os
ref, tex = sys.argv[1], sys.argv[2]
norm = lambda s: re.sub(r"\s+", " ", s)
T = {f: open(os.path.join(tex, f), encoding="utf-8").read() for f in os.listdir(tex) if f.endswith(".tex")}
C = json.load(open(os.path.join(ref, "s50_numbers.json")))["claims"]
miss = [c for c in C if norm(c["text"]) not in norm(T[c["file"]])]
tab = open(os.path.join(ref, "tab_app_pointwise.tex"), encoding="utf-8").read()
ok = not miss and tab in T["appendix.tex"] and T["paradox.tex"].count("\\cref{prop:weighted}") == 1
print(f"S50: stored claims {len(C) - len(miss)}/{len(C)}, table block, prop:weighted once -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
fi
exit $rc
