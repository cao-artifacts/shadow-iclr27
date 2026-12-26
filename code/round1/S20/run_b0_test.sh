#!/usr/bin/env bash
# S20: run the verbatim dev-split B0 sweep (code/anchor/b0_sweep.py + h2lab.py, unmodified) on the test split (seqs 4-7), CPU float32.
# One process per model, 4 threads each (8 threads total). Resumable: existing per-window .npz are skipped.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
OUT="${OUT:-results/round1/S20/b0_test}"
LOG="${LOG:-results/round1/S20/logs}"
mkdir -p "$OUT" "$LOG"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
for model in llama qwen; do
  ( python code/anchor/b0_sweep.py --captures data/captures --geometry data/geometry_compact.npz \
      --out "$OUT/$model" --models "$model" --seqs 4,5,6,7 --device cpu --dtype float32 \
      > "$LOG/b0_test_$model.log" 2>&1 && touch "$LOG/b0_test_$model.done" ) &
done
wait
