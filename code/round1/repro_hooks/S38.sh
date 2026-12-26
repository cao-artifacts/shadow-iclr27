#!/usr/bin/env bash
# S38 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# 1. Recomputes every number S38 wrote into Sec. 5.1, the fig. 3 caption, App. C and App. H from the
#    result files of S11, S12 and S22 (code/round1/S38/s38_numbers.py, output under $OUT only), requires
#    s38_numbers.json and the two App. C tables to be byte-identical to results/round1/S38/, and checks the
#    manuscript (--check-tex): every snippet present, both tables verbatim between their S38 markers,
#    retired phrases absent, no subspace claim while S22 rule (2) fails.
# 2. Redraws fig_app_restricted and fig_app_head_spread from the repository's figure script into $OUT
#    and requires the PNGs to be byte-identical to figures/ (reproduce_cpu.sh's own figures step compares
#    all figures, PDFs included).
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
dst="$OUT/S38"
mkdir -p "$dst/figures"
rc=0
python3 "$REPO/code/round1/S38/s38_numbers.py" --repo "$REPO" --out "$dst" --check-tex > "$dst/check.txt" 2>&1 || rc=1
tail -n 3 "$dst/check.txt"
for f in s38_numbers.json tab_app_restricted_controls.tex tab_app_head_pairs.tex; do
  if cmp -s "$dst/$f" "$REPO/results/round1/S38/$f"; then echo "$f: byte-identical"
  else echo "$f: DIFFERS"; rc=1; fi
done
cp -a "$REPO/figures/make_appendix_figures.py" "$REPO/figures/style" "$dst/figures/"
ln -sfn "$REPO/results" "$dst/results"
( cd "$dst/figures" && python3 -c "
import make_appendix_figures as f
f.fig_app_restricted(); f.fig_app_head_spread()
" ) > "$dst/figures.txt" 2>&1 || rc=1
for f in fig_app_restricted fig_app_head_spread; do
  if cmp -s "$dst/figures/$f.png" "$REPO/figures/$f.png"; then echo "$f.png: byte-identical"
  else echo "$f.png: DIFFERS or missing"; rc=1; fi
done
if [ $rc -eq 0 ]; then echo "S38 -> PASS"; else echo "S38 -> FAIL"; fi
exit $rc
