#!/usr/bin/env bash
# W5: norms128 analyzer (gate vs P2 and vs per-query selection under four error measures).
# Defaults = the archived test split: items 4-7, both models, all layers, heads 0,1, windows quarter+late (5120 windows),
# float32 (the precision of results/b4_test and results/round1/S41/norms_test).
# Override for new captures:  CAPTURES=<root> GEOMETRY=<npz> MODELS=llama,qwen,mistral SEQS=1,2,4,5,6,8,9,11 OUT=<dir>
#   bash code/rebuttal/offline/run_norms128.sh
source "$(cd "$(dirname "$0")" && pwd)/_guard.sh"
CAPTURES="${CAPTURES:-$R/data/captures}"
GEOMETRY="${GEOMETRY:-$R/data/geometry_compact.npz}"
MODELS="${MODELS:-llama,qwen}"
SEQS="${SEQS:-4,5,6,7}"
OUT="${OUT:-$S/results/rebuttal/offline/norms128/sweep}"
guard_out "$OUT" "$CAPTURES"
mkdir -p "$OUT"
$NICE python3 "$S/code/anchor/capsweep.py" sweep --analyzer "norms128=$OFFLINE/norms128.py:analyze" \
  --captures "$CAPTURES" --geometry "$GEOMETRY" --models "$MODELS" --seqs "$SEQS" --heads 0,1 \
  --windows quarter,late --device "$DEVICE" --dtype float32 --threads "$WORKERS" --workers "$WORKERS" \
  --f64-spotcheck "${SPOTCHECK:-16}" --progress 100 --out "$OUT" $(resume_flag)
