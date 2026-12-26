#!/usr/bin/env bash
# S40 hook for code/tools/reproduce_cpu.sh (env REPO, RES, OUT, T; writes only under $OUT/S40).
#  1. Re-runs code/round1/S40/frontier.py (quarter/late aggregation of the S21 per-window summaries and of
#     results/b4_test) into $OUT/S40 and requires JSON equality (floats within 1e-12) with
#     results/round1/S40/frontier.json; the script itself checks that the all-window levels reproduce
#     results/round1/S21/e3_kernels/aggregate.json. SKIP if the S21 per-window summaries (gitignored) are absent.
#  2. Re-runs code/round1/S40/s40_text.py --check-tex on the manuscript: the generated table block of
#     app:other_separable equals the one in tex/appendix.tex, every S40 sentence with its numbers rebuilt from the
#     JSON is present, the retired phrases ('positive random features ... not tested', 'is not tested here' for the
#     degree-four Taylor polynomial, 'not separated here', 'within 1.25x', ...) are absent, and every derived
#     condition behind a sentence holds; tab_app_other_separable.tex and s40_numbers.json must be byte-identical
#     to results/round1/S40/.
# The two figures (fig_app_kernels, fig_app_kernel_frontier) are regenerated and compared by the figures step
# of reproduce_cpu.sh (figures/make_appendix_figures.py).
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
o="$OUT/S40"
ref="$RES/round1/S40"
mkdir -p "$o"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
rc=0
s21="$RES/round1/S21/e3_kernels"
if [ -s "$s21/llama/summary.jsonl" ] && [ -s "$s21/qwen/summary.jsonl" ]; then
  if python3 "$REPO/code/round1/S40/frontier.py" --s21-root "$s21" --b4-root "$RES/b4_test" \
       --out "$o/frontier.json" > "$o/frontier.log" 2>&1; then
    python3 - "$o/frontier.json" "$ref/frontier.json" <<'PY' || rc=1
import json, sys
def eq(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-12
    return a == b
ok = eq(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
print(f"S40: frontier.json recomputed from the S21 per-window summaries and b4_test -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
  else
    echo "S40: frontier.py failed (see $o/frontier.log) -> FAIL"; tail -3 "$o/frontier.log"; rc=1
  fi
else
  echo "S40: S21 per-window summaries not present -> frontier recomputation SKIP (PASS)"
fi
if python3 "$REPO/code/round1/S40/s40_text.py" --agg "$s21/aggregate.json" --frontier "$ref/frontier.json" \
     --b0 "$RES/b0/aggregate.json" --out "$o" --tex-dir "$REPO/tex" --check-tex > "$o/check_tex.log" 2>&1; then
  sed 's/^/S40: /' "$o/check_tex.log"
else
  sed 's/^/S40: /' "$o/check_tex.log"; echo "S40: s40_text.py --check-tex -> FAIL"; rc=1
fi
for f in tab_app_other_separable.tex s40_numbers.json; do
  if cmp -s "$o/$f" "$ref/$f"; then echo "S40: $f byte-identical -> PASS"
  else echo "S40: $f differs from results/round1/S40/$f -> FAIL"; rc=1; fi
done
exit $rc
