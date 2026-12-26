#!/usr/bin/env bash
# W3: fastcfg analyzer (L = 128 blocks, one / four anchor rows, fixed m in {256..4096} and N/4; same rows in 32-query
# blocks), float64. Two sweeps by default:
#   test      items 4-7, all five tasks, windows quarter:128 and late:128           -> $OUT_ROOT/test
#   question  items 0-3 of the synthetic tasks, late:128 (the final block, which    -> $OUT_ROOT/question_dev
#             holds the question); with the test sweep's synthetic late windows this gives the 24 synthetic sequences
# QROW_META (model=meta.json) adds question-row metrics; default = the archived frozen inputs of these captures.
# On 128K captures: CAPTURES=<root> MODELS=llama SEQS=0,...,7 TASKS=fwe,niah,vt PART=test QROW_META=llama=<128k meta>
source "$(cd "$(dirname "$0")" && pwd)/_guard.sh"
CAPTURES="${CAPTURES:-$R/data/captures}"
MODELS="${MODELS:-llama,qwen}"
export QROW_META="${QROW_META:-llama=$R/data/wl/fd_llama3b_16k/meta.json,qwen=$R/data/wl/fd_qwen8b_16k/meta.json}"
OUT_ROOT="${OUT_ROOT:-$S/results/rebuttal/offline/fastcfg}"
PART="${PART:-both}"
run() {   # run OUT SEQS TASKS WINDOWS
    guard_out "$1" "$CAPTURES"
    mkdir -p "$1"
    $NICE python3 "$S/code/anchor/capsweep.py" sweep --analyzer "fastcfg=$OFFLINE/fastcfg.py:analyze" \
      --captures "$CAPTURES" --geometry none --models "$MODELS" --seqs "$2" --tasks "$3" --heads 0,1 \
      --windows "$4" --device "$DEVICE" --dtype float64 --threads "$WORKERS" --workers "$WORKERS" \
      --progress 100 --out "$1" $(resume_flag)
}
if [ "$PART" = both ] || [ "$PART" = test ]; then
    run "$OUT_ROOT/test" "${SEQS:-4,5,6,7}" "${TASKS:-}" "${WINDOWS:-quarter:128,late:128}"
fi
if [ "$PART" = both ] || [ "$PART" = question ]; then
    run "$OUT_ROOT/question_dev" "${QSEQS:-0,1,2,3}" fwe,niah,vt late:128
fi
