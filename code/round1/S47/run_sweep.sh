#!/usr/bin/env bash
# S47 full sweep of the b6_baselines analyzer (code/anchor/b6_baselines.py) on the test split (seqs 4-7, the split of
# Table 1), both windows, CPU fp32, all 5120 windows, per-window npz, 16 float64 spot checks.
# usage: bash code/round1/S47/run_sweep.sh [workers] [threads]      (threads = total; each worker gets threads/workers)
set -euo pipefail
WORKERS="${1:-4}"; THREADS="${2:-8}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
export OMP_NUM_THREADS=$((THREADS / WORKERS)) MKL_NUM_THREADS=$((THREADS / WORKERS)) OPENBLAS_NUM_THREADS=$((THREADS / WORKERS))
OUT="results/round1/S47/b6_baselines"
mkdir -p "$OUT"
sha256sum code/anchor/b6_baselines.py code/anchor/capsweep.py code/anchor/h2lab.py code/tools/cost_ledger.py \
  code/round1/S72/budget_map.py > "$OUT/code_sha256.txt"
python3 code/anchor/capsweep.py sweep --analyzer b6_baselines=b6_baselines:analyze --split test --windows quarter,late \
  --threads "$THREADS" --workers "$WORKERS" --save-npz --f64-spotcheck 16 --progress 40 --resume --out "$OUT"
touch "$OUT/DONE"
