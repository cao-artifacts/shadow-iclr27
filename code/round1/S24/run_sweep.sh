#!/usr/bin/env bash
# S24 full sweep of the b6_center analyzer on one split (dev or test), CPU fp32, all 5120 windows.
# usage: bash code/round1/S24/run_sweep.sh <dev|test> [workers] [threads]
set -euo pipefail
SPLIT="$1"; WORKERS="${2:-2}"; THREADS="${3:-4}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
export PYTHONPATH="$PYTHONPATH:$REPO/code/round1/S24"
export OMP_NUM_THREADS=$((THREADS / WORKERS)) MKL_NUM_THREADS=$((THREADS / WORKERS))
OUT="results/round1/S24/b6_center/$SPLIT"
mkdir -p "$OUT"
python3 code/anchor/capsweep.py sweep --analyzer b6=b6_center:analyze --split "$SPLIT" --windows quarter,late \
  --threads "$THREADS" --workers "$WORKERS" --save-npz --f64-spotcheck 16 --progress 10 --resume --out "$OUT"
sha256sum code/round1/S24/b6_center.py code/round1/S24/b6_center_v1.py code/anchor/capsweep.py code/anchor/h2lab.py > "$OUT/code_sha256.txt"
touch "$OUT/DONE"
