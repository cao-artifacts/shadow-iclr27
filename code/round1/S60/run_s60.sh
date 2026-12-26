#!/bin/bash
# Round-1 plan step S60: the end-to-end queue of one GPU worker (runs ON THE POD inside tmux, after pod_prep.sh).
#   [SHARD=k NSHARDS=n GPU=g TAG=w WAIT_FOR=<file>] bash run_s60.sh <phase> [<phase> ...]
# phases, run in the order given:
#   gate     first GPU contact of the S57 arms (S57 hand-off): every new arm on 2 inputs of 16K tokens per model
#            (--tasks niah --limit 2: niah_0, niah_1), to read gpu_memory.peak_allocated_bytes (< 70 GB) and timing
#   regress  archived arm fixed_mean_1/4@a4 with the r3b runner on the 40 S19 smoke inputs (20 per model), sharded:
#            the pod-level reproduction check of 17b sec. 1.2 against the e2e_r2 units, before any main unit
#   main     the S60 arms on all 200 inputs per model, sharded (static: sorted (arm, seq_id), index % NSHARDS):
#            quoka_mean_1/4, quoka_drop_1/4 (registered, 17b 1.1) and fixed_rk16off_1/4@a4 (ResKV-style,
#            descriptive, decisions_round1.md sec. 6.2; see the binding record)
#   ours     (only if the pod regression fails 17b 1.2) exact, fixed_mean_1/4@a4, fixed_drop_1/4@a4 rerun in r3b
# Runner: fd_anchor_run_r3b.py (default gate module anchor_gate_r3b), log_reference on, no teacher forcing,
# predictor_e2e.json, and --prereg for 17a, 17b and the S60 binding record (sha256 into every unit).
# Units: s60/out/<phase>/<run>/<seq>.<arm tag>.json.  Status lines in s60/logs/queue.<TAG>.status; per-phase
# marker s60/logs/<phase>.<TAG>.done; queue marker s60/logs/queue.<TAG>.done.  WAIT_FOR: start only after that
# file exists (e.g. the regress marker of the same worker).
set -uo pipefail
S=/runpod-volume/iclr_rank/s60
SHARD=${SHARD:-0}; NSHARDS=${NSHARDS:-1}; TAG=${TAG:-w$SHARD}
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
mkdir -p "$S/logs" "$S/out"
ST="$S/logs/queue.$TAG.status"
[ -e "$S/logs/queue.$TAG.done" ] && unlink "$S/logs/queue.$TAG.done"
if [ -n "${WAIT_FOR:-}" ]; then
    echo "WAIT $WAIT_FOR $(date -u +%FT%TZ)" >> "$ST"
    while [ ! -e "$WAIT_FOR" ]; do sleep 20; done
fi
cd "$S/code"
PRE=(--prereg docs/research_notes/17a_e2e_preregistration.md --prereg docs/research_notes/17b_baseline_addendum.md
     --prereg results/e2e_r3/prereg_binding_S60.json)
NEW_ARMS='quoka_mean_1/4,quoka_drop_1/4,fixed_rk16off_1/4@a4'
run1() {   # phase run base arms extra-args...
    local phase=$1 run=$2 base=$3 arms=$4; shift 4
    echo "START $phase $run $arms shard $SHARD/$NSHARDS $(date -u +%FT%TZ)" >> "$ST"
    python fd_anchor_run_r3b.py --base "$base" --run "$run" --out "$S/out/$phase/$run" --arms "$arms" \
        --predictor predictor_e2e.json --device cuda "${PRE[@]}" "$@" >> "$S/logs/$phase.$run.$TAG.log" 2>&1
    echo "EXIT $phase $run $? $(date -u +%FT%TZ)" >> "$ST"
}
for phase in "$@"; do
    for run in fd_llama3b_16k fd_qwen8b_16k; do
        case "$phase" in
            gate)    for arm in ${NEW_ARMS//,/ }; do
                         run1 gate "$run" /runpod-volume/h2e2e/exp "$arm" --tasks niah --limit 2
                     done ;;
            regress) run1 regress "$run" "$S/smoke_base" 'fixed_mean_1/4@a4' --shard "$SHARD" --nshards "$NSHARDS" ;;
            main)    run1 main "$run" /runpod-volume/h2e2e/exp "$NEW_ARMS" --shard "$SHARD" --nshards "$NSHARDS" ;;
            ours)    run1 ours "$run" /runpod-volume/h2e2e/exp 'exact,fixed_mean_1/4@a4,fixed_drop_1/4@a4' \
                         --shard "$SHARD" --nshards "$NSHARDS" ;;
            *) echo "unknown phase $phase" >> "$ST" ;;
        esac
    done
    touch "$S/logs/$phase.$TAG.done"
done
touch "$S/logs/queue.$TAG.done"
