#!/usr/bin/env bash
# S22 full sweep: b6_subspace over all dev and test windows (5120 each), float32 attention path + float64 spectra.
# 8 single-thread worker processes (single-thread LAPACK eigh is ~10x faster than threaded on a shared machine).
# Usage: bash code/round1/S22/run_sweep.sh [test|dev ...]   (default: test dev). Resumable (--resume).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT="$REPO/results/round1/S22/b6_subspace"
for split in "${@:-test dev}"; do
  for s in $split; do
    mkdir -p "$OUT/$s"
    python3 code/anchor/capsweep.py sweep --dtype float32 --split "$s" --windows quarter,late \
      --analyzer b6=code/round1/S22/b6_subspace.py:analyze --save-npz --workers 8 --threads 8 \
      --progress 20 --resume --out "$OUT/$s"
    date -u +%FT%TZ > "$OUT/$s/DONE"
  done
done
