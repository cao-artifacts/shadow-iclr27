#!/usr/bin/env bash
# S53 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT/S53).
# 1. The decision rule results/round1/S53/prereg.json still has the sha256 registered before the verdict was computed.
# 2. code/round1/S53/s53_allhead.py recomputes, from the S36 per-pair and per-window files, the verdict of the three
#    relative criteria, every number S53 wrote into the manuscript, the table tab:app_allhead and the figure data
#    (all asserted against results/round1/S36/aggregate.json inside the script); its four outputs must be
#    byte-identical to results/round1/S53/, and --check-tex requires every snippet in its tex file, the table verbatim
#    between its S53 markers and the retired two-head phrases absent.
# 3. fig_app_allhead is redrawn from the repository's figure script into $OUT; the PNG must be byte-identical to
#    figures/fig_app_allhead.png (reproduce_cpu.sh's figures step compares the PDFs as well).
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
# shellcheck disable=SC1091
source "$REPO/code/env.sh" > /dev/null 2>&1 || true
dst="$OUT/S53"
mkdir -p "$dst/figures"
rc=0
python3 "$REPO/code/round1/S53/write_prereg.py" --verify > "$dst/prereg_verify.txt" 2>&1 || rc=1
cat "$dst/prereg_verify.txt"
python3 "$REPO/code/round1/S53/s53_allhead.py" --repo "$REPO" --out "$dst" --check-tex > "$dst/check.txt" 2>&1 || rc=1
head -n 1 "$dst/check.txt"; tail -n 1 "$dst/check.txt"
for f in verdict.json numbers.json figure_data.json tab_app_allhead.tex; do
  if cmp -s "$dst/$f" "$REPO/results/round1/S53/$f"; then echo "$f: byte-identical"
  else echo "$f: DIFFERS"; rc=1; fi
done
cp -a "$REPO/figures/make_appendix_figures.py" "$REPO/figures/style" "$dst/figures/"
ln -sfn "$REPO/results" "$dst/results"
( cd "$dst/figures" && python3 -c "
import make_appendix_figures as f
f.fig_app_allhead()
" ) > "$dst/figures.txt" 2>&1 || rc=1
if cmp -s "$dst/figures/fig_app_allhead.png" "$REPO/figures/fig_app_allhead.png"; then echo "fig_app_allhead.png: byte-identical"
else echo "fig_app_allhead.png: DIFFERS or missing"; rc=1; fi
if [ $rc -eq 0 ]; then echo "S53 -> PASS"; else echo "S53 -> FAIL"; fi
exit $rc
