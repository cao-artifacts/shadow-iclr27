#!/usr/bin/env bash
# S57: operator-level sweep of the prefix-fit ResKV-style port (code/round1/S57/s57_prefix_rk.py) on the test split
# (seqs 4-7, both windows, all 5120 windows, CPU fp32), the same grid as S47.  ~5 min with 4 workers x 2 threads.
# usage: bash code/round1/S57/run_prefix_rk.sh [workers] [threads]
set -euo pipefail
WORKERS="${1:-4}"; THREADS="${2:-8}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
export OMP_NUM_THREADS=$((THREADS / WORKERS)) MKL_NUM_THREADS=$((THREADS / WORKERS)) OPENBLAS_NUM_THREADS=$((THREADS / WORKERS))
OUT="results/round1/S57/prefix_rk"
mkdir -p "$OUT"
sha256sum code/round1/S57/s57_prefix_rk.py code/anchor/anchor_gate_r3b.py code/anchor/b6_baselines.py \
  code/anchor/capsweep.py code/anchor/h2lab.py > "$OUT/code_sha256.txt"
python3 code/anchor/capsweep.py sweep --analyzer s57_prefix_rk=code/round1/S57/s57_prefix_rk.py:analyze --split test \
  --windows quarter,late --threads "$THREADS" --workers "$WORKERS" --progress 40 --resume --out "$OUT"
touch "$OUT/DONE"
