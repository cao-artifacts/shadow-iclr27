#!/usr/bin/env bash
# S29 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Builds fig_layers, fig_gating, fig_app_r_sweep and fig_app_block_stability in memory from the
# repository's figure scripts (nothing is written to the repository) and checks, via
# code/round1/S29/check_s29.py: the in-figure titles set by S29; that no visible figure text and no
# caption of these figures uses a phrase the review retired; that no two text boxes overlap; that
# every plotted value equals its source (b2/b0 aggregates, paper_numbers, S11 median_M, S13
# segment_table) and the App D caption numbers, recomputed independently from the b1 npz rows.
# The byte-level comparison of all 8 figures with their regenerated versions is reproduce_cpu.sh's
# own figures step. A later step that changes these titles or panels must update check_s29.py.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
dst="$OUT/S29"
mkdir -p "$dst"
if python3 "$REPO/code/round1/S29/check_s29.py" --repo "$REPO" --out "$dst" > "$dst/stdout.txt" 2>&1; then
  cat "$dst/stdout.txt"
else
  cat "$dst/stdout.txt"
  echo "S29: see $dst/checks.md -> FAIL"
  exit 1
fi
