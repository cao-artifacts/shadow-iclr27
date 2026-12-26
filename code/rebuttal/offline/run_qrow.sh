#!/usr/bin/env bash
# W1: qrow_budget analyzer (question-row error vs exact budget up to m = N) on the final block of the synthetic inputs.
# Defaults = the archived 24 synthetic sequences (items 0-7 x fwe/niah/vt), both models, all layers, heads 0,1, the
# `late` window (= the question block [16352, 16384) of S27), float64.
# question_start comes only from QROW_META (model=meta.json pairs); the default points at the archived frozen inputs of
# these captures and the preflight compares their input_sha256 with the captures before the sweep.
# Override for new captures:
#   CAPTURES=<root> MODELS=llama,qwen,mistral SEQS=1,2,4,5,6,8,9,11 OUT=<dir> \
#   QROW_META=llama=<wl>/meta.json,qwen=<wl>/meta.json,mistral=<wl>/meta.json bash code/rebuttal/offline/run_qrow.sh
source "$(cd "$(dirname "$0")" && pwd)/_guard.sh"
CAPTURES="${CAPTURES:-$R/data/captures}"
MODELS="${MODELS:-llama,qwen}"
SEQS="${SEQS:-0,1,2,3,4,5,6,7}"
TASKS="${TASKS:-fwe,niah,vt}"
WINDOWS="${WINDOWS:-late}"
export QROW_META="${QROW_META:-llama=$R/data/wl/fd_llama3b_16k/meta.json,qwen=$R/data/wl/fd_qwen8b_16k/meta.json}"
OUT="${OUT:-$S/results/rebuttal/offline/qrow_budget/sweep}"
guard_out "$OUT" "$CAPTURES"
mkdir -p "$OUT"
$NICE python3 "$OFFLINE/qrow_budget.py" preflight --captures "$CAPTURES" --models "$MODELS" --seqs "$SEQS" \
  --tasks "$TASKS" --out "$OUT/preflight.json"
$NICE python3 "$S/code/anchor/capsweep.py" sweep --analyzer "qrow=$OFFLINE/qrow_budget.py:analyze" \
  --captures "$CAPTURES" --geometry none --models "$MODELS" --seqs "$SEQS" --tasks "$TASKS" --heads 0,1 \
  --windows "$WINDOWS" --device "$DEVICE" --dtype float64 --threads "$WORKERS" --workers "$WORKERS" \
  --progress 50 --out "$OUT" $(resume_flag)
