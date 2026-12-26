#!/usr/bin/env bash
# S20 speed-up (2026-09-25 03:35), generic form of run_b0_test_qwen_split.sh: usage run_b0_test_split.sh MODEL.
# 4-thread process per model ran at ~23-27 windows/min. It was stopped and the remaining windows resumed as two
# disjoint file shards of the same verbatim b0_sweep.py (2 threads each; S20 total 8 threads). Measured ~85 windows/min per model.
# b0_sweep.py skips windows whose .npz exists; shard k appends to summary_shard{k}.jsonl. Afterwards
# check_consistency.py verifies every .npz has exactly one summary row (a window killed between os.replace
# and the summary write would be re-run after deleting its .npz).
set -euo pipefail
MODEL="${1:?usage: run_b0_test_split.sh MODEL}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
OUT="${OUT:-results/round1/S20/b0_test}"
LOG="${LOG:-results/round1/S20/logs}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for k in 0 1; do
  ( python code/anchor/b0_sweep.py --captures data/captures --geometry data/geometry_compact.npz \
      --out "$OUT/$MODEL" --models "$MODEL" --seqs 4,5,6,7 --device cpu --dtype float32 \
      --shard-index "$k" --shard-count 2 \
      > "$LOG/b0_test_${MODEL}_shard$k.log" 2>&1 && touch "$LOG/b0_test_${MODEL}_shard$k.done" ) &
done
wait
