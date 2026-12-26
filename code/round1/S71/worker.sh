#!/bin/bash
# Round-1 plan step S71: one end-to-end worker (runs ON THE POD inside tmux).
#   bash worker.sh <gpu> <shard> <nshards>
# Phase R (regression, 6 units per shard): the r3 runner on 8 original Llama inputs (niah_0-3, fwe_0-3):
#   shard 0 runs exact + fixed_mean_1/4@a4 on niah_0-3 / fwe_0-1 ... (static sharding over (arm, seq_id));
#   compared locally with the archived e2e_r2 / e2e_r3 (S33) units by compare_regress.py.
# Phase M (main): the registered S71 arms (results/e2e_r3_offset/PLAN.json binding) on the two variants,
#   static shard <shard>/<nshards> over sorted (arm, seq_id), inputs /runpod-volume/h2e2e/exp/wl/<run>.
# Same runner invocation as S33 (fd_anchor_run_r3.py, default gate module anchor_gate_r3, log_reference on,
# no teacher forcing).  Units: s71/out/<run>/<seq>.<arm>.json.
set -uo pipefail
GPU=${1:?gpu}; SH=${2:?shard}; NS=${3:?nshards}
S=/runpod-volume/iclr_rank/s71
B=/runpod-volume/iclr_rank
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$S/logs" "$S/out" "$S/regress/out"
TAG="s${SH}of${NS}"
[ -e "$S/logs/worker.$TAG.done" ] && unlink "$S/logs/worker.$TAG.done"
cd /runpod-volume/h2e2e/code
echo "START $TAG gpu=$GPU $(date -u +%FT%TZ)" >> "$S/logs/status"
# phase R
python fd_anchor_run_r3.py --base "$S/regress_base" --run fd_llama3b_16k --out "$S/regress/out/fd_llama3b_16k" \
    --arms "exact,fixed_mean_1/4@a4,fixed_mean_1/4@prog4" --shard "$SH" --nshards "$NS" \
    --predictor predictor_e2e.json --device cuda > "$S/logs/regress.$TAG.log" 2>&1
echo "EXIT regress $TAG $? $(date -u +%FT%TZ)" >> "$S/logs/status"
# phase M
python fd_anchor_run_r3.py --base /runpod-volume/h2e2e/exp --run fd_llama3b_16k_off0 --out "$S/out/fd_llama3b_16k_off0" \
    --arms "exact,fixed_mean_1/4@a4,fixed_mean_1/4@prog4,fixed_mean_1/4" --shard "$SH" --nshards "$NS" \
    --predictor predictor_e2e.json --device cuda > "$S/logs/main.off0.$TAG.log" 2>&1
echo "EXIT off0 $TAG $? $(date -u +%FT%TZ)" >> "$S/logs/status"
python fd_anchor_run_r3.py --base /runpod-volume/h2e2e/exp --run fd_llama3b_16k_off25 --out "$S/out/fd_llama3b_16k_off25" \
    --arms "exact,fixed_mean_1/4@a4,fixed_mean_1/4@prog4" --shard "$SH" --nshards "$NS" \
    --predictor predictor_e2e.json --device cuda > "$S/logs/main.off25.$TAG.log" 2>&1
echo "EXIT off25 $TAG $? $(date -u +%FT%TZ)" >> "$S/logs/status"
touch "$S/logs/worker.$TAG.done"
