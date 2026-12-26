#!/bin/bash
# Round-1 plan step S34: the end-to-end queue on one GPU (runs ON THE POD inside tmux, after pod_prep.sh).
#   bash run_s34.sh <phase> [<phase> ...]      phases, run in the order given:
#     regress  r3 runner, archived arm fixed_mean_1/4@a4, on the 40 S19 smoke inputs (20 per model): the
#              pod-level r3 regression against the e2e_r2 units (S19 spec item 7) before any new unit
#     main     the registered S34 arm fixed_mean_1/4_ctr@a4 (17a sec. 5.3) on all 200 inputs per model
#     sens     descriptive T-form sensitivity: fixed_mean_1/4_ctr_dsum@a4 (S73 direct-sum T and mu_out) on
#              the same 40 smoke inputs; not registered, never enters s34_rule
# Same invocation as the S33 worker (fd_anchor_run_r3.py, default gate module anchor_gate_r3, log_reference
# on, no teacher forcing, predictor_e2e.json).  Units: s34/out/<phase>/<run>/<seq>.<arm tag>.json.
# Status lines in s34/logs/queue.status; per-phase marker s34/logs/<phase>.done; queue marker queue.done.
set -uo pipefail
S=/runpod-volume/iclr_rank/s34
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$S/logs" "$S/out"
[ -e "$S/logs/queue.done" ] && unlink "$S/logs/queue.done"
cd "$S/code"
for phase in "$@"; do
    case "$phase" in
        regress) BASE="$S/smoke_base"; ARMS='fixed_mean_1/4@a4' ;;
        main)    BASE=/runpod-volume/h2e2e/exp; ARMS='fixed_mean_1/4_ctr@a4' ;;
        sens)    BASE="$S/smoke_base"; ARMS='fixed_mean_1/4_ctr_dsum@a4' ;;
        *) echo "unknown phase $phase" >> "$S/logs/queue.status"; continue ;;
    esac
    for run in fd_llama3b_16k fd_qwen8b_16k; do
        echo "START $phase $run $(date -u +%FT%TZ)" >> "$S/logs/queue.status"
        python fd_anchor_run_r3.py --base "$BASE" --run "$run" --out "$S/out/$phase/$run" --arms "$ARMS" \
            --predictor predictor_e2e.json --device cuda >> "$S/logs/$phase.$run.log" 2>&1
        echo "EXIT $phase $run $? $(date -u +%FT%TZ)" >> "$S/logs/queue.status"
    done
    touch "$S/logs/$phase.done"
done
touch "$S/logs/queue.done"
