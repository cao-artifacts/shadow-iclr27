#!/usr/bin/env bash
# S59 hook for code/tools/reproduce_cpu.sh (round-1 step S59: theory appendix -- tightness of the bounds in
# app:bounds, App. E.1 terms of Prop. 1, App. E.2 full-mass correlations and calibration of the Gaussian
# estimate, new App. E subsection app:theory_links with fig_app_theory_links).
#   (1) regenerate every S59 number, wording decision and LaTeX block from the S10 / S23 / S42 JSONs
#       (code/round1/S59/s59_numbers.py) and require byte-identical s59_numbers.json and tex/*.tex;
#   (2) --check-tex: each '% S59:BEGIN/END' block of tex/appendix.tex equals the generated block (PASS), or was
#       reworded by a later writing step but holds only generated numbers (WARN), otherwise FAIL; the
#       mechanism.tex sentence follows the S59 method-4 rule;
#   (3) results/paper_numbers.json key theory_appendix_S59 equals the regenerated entry and the copy stored
#       in code/tools/build_paper_numbers.py;
#   (4) redraw fig_app_theory_links alone (figures/make_appendix_figures.py) from $RES and require a
#       byte-identical PNG.
# A step that changes a number in the S59 blocks edits s59_numbers.py and re-runs it with --apply-tex.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S59. About 30 s.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
mkdir -p "$OUT/S59"
S59="$RES/round1/S59"
rc=0
# (1) + (2)
python3 "$REPO/code/round1/S59/s59_numbers.py" --out "$OUT/S59/gen" --check-tex > "$OUT/S59/check_tex.log" 2>&1 || rc=1
grep -E "acceptance|FAIL|WARN|PASS" "$OUT/S59/check_tex.log" | sed 's/^/S59: /'
n=0; ok=0
for f in s59_numbers.json $(cd "$S59/tex" && ls *.tex | sed 's|^|tex/|'); do
  n=$((n + 1))
  if cmp -s "$OUT/S59/gen/$f" "$S59/$f"; then ok=$((ok + 1)); else echo "S59: $f differs from results/round1/S59/$f"; rc=1; fi
done
echo "S59: (1) $ok/$n generated files byte-identical to results/round1/S59"
# (3)
if python3 "$T/build_paper_numbers.py" --results "$RES" --s59-json "$OUT/S59/gen/s59_numbers.json" \
     > "$OUT/S59/paper_numbers_file.txt" 2>&1 \
   && python3 "$T/build_paper_numbers.py" --results "$RES" > "$OUT/S59/paper_numbers_inline.txt" 2>&1; then
  echo "S59: (3) paper_numbers theory_appendix_S59 = regenerated entry = stored copy -> PASS"
else
  echo "S59: (3) paper_numbers theory_appendix_S59 differs -> FAIL"; tail -4 "$OUT/S59/paper_numbers_file.txt"; rc=1
fi
# (4)
F="$OUT/S59/fig/figures"
mkdir -p "$F"
cp -a "$REPO/figures/make_appendix_figures.py" "$REPO/figures/style" "$F/"
ln -sfn "$RES" "$OUT/S59/fig/results"
if (cd "$F" && python3 -c "import make_appendix_figures as m; m.fig_app_theory_links()" > "$OUT/S59/fig.log" 2>&1) \
    && cmp -s "$F/fig_app_theory_links.png" "$REPO/figures/fig_app_theory_links.png"; then
  echo "S59: (4) fig_app_theory_links.png redrawn byte-identical -> PASS"
else
  echo "S59: (4) fig_app_theory_links.png differs or the script failed -> FAIL"; rc=1
fi
exit $rc
