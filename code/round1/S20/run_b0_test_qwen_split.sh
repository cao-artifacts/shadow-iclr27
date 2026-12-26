#!/usr/bin/env bash
# S20 speed-up (2026-09-25 03:30): the machine was oversubscribed (load ~29 on 16 cores) and the single
# 4-thread Qwen process ran at ~23 windows/min. It was stopped and the remaining Qwen windows resumed as two
# disjoint file shards of the same verbatim b0_sweep.py (2 threads each, so S20 stays at 8 threads with Llama).
# b0_sweep.py skips windows whose .npz exists; shard k appends to summary_shard{k}.jsonl. Afterwards
# check_consistency.py verifies every .npz has exactly one summary row (a window killed between os.replace
# and the summary write would be re-run after deleting its .npz).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
source code/env.sh
OUT="${OUT:-results/round1/S20/b0_test}"
LOG="${LOG:-results/round1/S20/logs}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for k in 0 1; do
  ( python code/anchor/b0_sweep.py --captures data/captures --geometry data/geometry_compact.npz \
      --out "$OUT/qwen" --models qwen --seqs 4,5,6,7 --device cpu --dtype float32 \
      --shard-index "$k" --shard-count 2 \
      > "$LOG/b0_test_qwen_shard$k.log" 2>&1 && touch "$LOG/b0_test_qwen_shard$k.done" ) &
done
wait
