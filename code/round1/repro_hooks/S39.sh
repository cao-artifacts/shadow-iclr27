#!/usr/bin/env bash
# S39 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Reruns code/round1/S39/s39_rowseg.py (row-offset statistics of the anchor's exact set for Section 5.3 and
# App D, from the b1 and S25 per-row arrays) into $OUT/S39/rerun and checks, via code/round1/S39/check_s39.py:
# the outputs are byte-identical to results/round1/S39; every qualitative claim of the S39 text holds on the
# data; the generated tab:app_decay block and all S39 paper numbers are in tex/; fig_app_shared_capture plots
# exactly results/round1/S39/figure_data.json; the S39 paragraphs contain no retired wording. About 4 min.
# The byte-level comparison of the regenerated figure files is reproduce_cpu.sh's own figures step.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
dst="$OUT/S39"
mkdir -p "$dst"
if python3 "$REPO/code/round1/S39/check_s39.py" --repo "$REPO" --out "$dst" --workers 4 > "$dst/stdout.txt" 2>&1; then
  cat "$dst/stdout.txt"
else
  cat "$dst/stdout.txt"
  echo "S39: see $dst/stdout.txt -> FAIL"
  exit 1
fi
