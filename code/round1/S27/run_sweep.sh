#!/usr/bin/env bash
# S27 sweep: b6_budget_scaling over all captures (seqs 0-7, both models, all layers, 2 heads),
# 6 scaling windows + the synthetic question block, float64 on CPU, 8 single-thread workers
# (multi-threaded BLAS is slower than single-thread workers on the shared 16-core host).
# Usage: bash code/round1/S27/run_sweep.sh [OUT]   (default results/round1/S27/sweep; add RESUME=1 to resume)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="${1:-$REPO/results/round1/S27/sweep}"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONPATH="$REPO/code/round1/S27:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
EXTRA=()
[ "${RESUME:-0}" = 1 ] && EXTRA+=(--resume)
python3 "$REPO/code/anchor/capsweep.py" sweep --analyzer b6=b6_budget_scaling:analyze \
  --split all --dtype float64 --threads 8 --workers 8 --progress 40 \
  --windows start=1024,start=2048,start=4096,start=8192,start=12288,start=16320,start=16352 \
  --out "$OUT" "${EXTRA[@]}"
