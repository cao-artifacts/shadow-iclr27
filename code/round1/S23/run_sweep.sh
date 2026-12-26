#!/usr/bin/env bash
# S23 main sweep: b6_theory_diag on all 5120 test windows (seq 4-7, quarter + late, heads 0/1), float64,
# 8 single-thread worker processes.  Usage: bash code/round1/S23/run_sweep.sh OUTDIR [extra capsweep args]
# The per-window npz files go to OUTDIR/<model>/; consolidate_rows.py packs them into rows_<model>.npz.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
OUT="$1"; shift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 code/anchor/capsweep.py sweep \
  --analyzer b6_theory_diag=code/round1/S23/b6_theory_diag.py:analyze \
  --split test --windows quarter,late --heads 0,1 --dtype float64 \
  --workers 8 --threads 8 --save-npz --progress 40 --out "$OUT" "$@"
