#!/bin/bash
# Round-1 plan step S32: run the archived round-2 runner (fd_anchor_run.py 50d1b854 + anchor_gate.py
# 80b25fcc, unchanged, flattened in /runpod-volume/h2e2e/code by code/round1/S19/pod_setup.sh) on the
# 200 data/wl inputs per model for the S32 drop arms. Runs ON THE POD, inside tmux.
#   bash run_s32.sh <tag> <gpu> <shard> <nshards> <arms> [runs]
#     tag     queue label (log names), e.g. p0_s0
#     gpu     CUDA device index on this pod
#     shard/nshards  static shard of the sorted (arm, seq_id) list (fd_anchor_run.unit_list)
#     arms    comma-separated arm list, e.g. fixed_drop_1/4@a4,fixed_drop_71/256@a4
#     runs    default fd_llama3b_16k,fd_qwen8b_16k
# Inputs: /runpod-volume/h2e2e/exp/wl -> /runpod-volume/iclr_rank/data/wl (sha-checked bundle).
# Outputs: /runpod-volume/iclr_rank/s32/out/<run>/*.json; logs s32/logs/<tag>.<run>.log;
# exit codes in s32/logs/<tag>.status; marker s32/logs/<tag>.done.
set -uo pipefail
TAG=${1:?tag}; GPU=${2:?gpu}; SHARD=${3:?shard}; NSH=${4:?nshards}; ARMS=${5:?arms}
RUNS=${6:-fd_llama3b_16k,fd_qwen8b_16k}
S=/runpod-volume/iclr_rank/s32
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$S/logs" "$S/out"
rm -f "$S/logs/$TAG.done"
cd /runpod-volume/h2e2e/code
for run in ${RUNS//,/ }; do
    echo "START $TAG $run gpu=$GPU shard=$SHARD/$NSH arms=$ARMS $(date -u +%FT%TZ)" >> "$S/logs/$TAG.status"
    python fd_anchor_run.py --base /runpod-volume/h2e2e/exp --run "$run" --out "$S/out/$run" --arms "$ARMS" \
        --shard "$SHARD" --nshards "$NSH" --predictor predictor_e2e.json --device cuda \
        >> "$S/logs/$TAG.$run.log" 2>&1
    echo "EXIT $TAG $run $? $(date -u +%FT%TZ)" >> "$S/logs/$TAG.status"
done
touch "$S/logs/$TAG.done"
