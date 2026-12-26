#!/bin/bash
# Round-1 plan step S56: one GPU slot of the confirmation run (runs ON THE POD inside tmux).
#   bash run_slot.sh <gpu> <part k>
# Runs, in this order, the part-k views of Qwen3-8B-Base, Llama-3.2-3B and Mistral-7B-v0.3 (all arms of an input in one
# process; worker.sh = fd_anchor_run_r3f.py with gold teacher forcing and the two preregistration files recorded in
# every unit's provenance.prereg).  Units: /runpod-volume/s56/out/confirm/<run>_p<k>/.
set -uo pipefail
GPU=${1:?gpu}; K=${2:?part}
S=/runpod-volume/s56
W=$S/code/round1/S56/worker.sh
B=$S/views/confirm
P1=$S/prereg/17a_e2e_preregistration.md
P2=$S/prereg/17a_S56_addendum.md
A3="exact,fixed_mean_1/4@a4,fixed_mean_1/4@prog4"
A4="exact,fixed_mean_1/4@a4,fixed_mean_1/4@prog4,fixed_mean_1/4"
bash $W "$GPU" $B fd_qwen8b_16k_fresh_p$K confirm 0 1 "$A3" "$P1" "$P2"
bash $W "$GPU" $B fd_llama3b_16k_fresh_p$K confirm 0 1 "$A3" "$P1" "$P2"
bash $W "$GPU" $B fd_mistral7b_16k_fresh_p$K confirm 0 1 "$A4" "$P1" "$P2"
touch "$S/logs/slot$K.alldone"
