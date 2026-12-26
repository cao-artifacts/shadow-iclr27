#!/bin/bash
# Round-1 plan step S33: one end-to-end worker for the registered arms (runs ON THE POD inside tmux).
#   bash worker.sh <gpu> <run> <shard> <nshards> <arms>
# Same invocation as the e2e_r2 workers (code/runpod/worker_r2.sh) except the runner: fd_anchor_run_r3.py
# (default gate module anchor_gate_r3), inputs /runpod-volume/h2e2e/exp/wl/<run>, log_reference on (default),
# no teacher forcing.  Units: s33/out/<run>/<seq>.<arm>.json; static sharding over sorted (arm, seq_id).
set -uo pipefail
GPU=${1:?gpu}; RUN=${2:?run}; SH=${3:?shard}; NS=${4:?nshards}; ARMS=${5:?arms}
S=/runpod-volume/iclr_rank/s33
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$S/logs" "$S/out/$RUN"
TAG="$RUN.s${SH}of${NS}"
[ -e "$S/logs/main.$TAG.done" ] && unlink "$S/logs/main.$TAG.done"
cd /runpod-volume/h2e2e/code
echo "START $TAG gpu=$GPU $(date -u +%FT%TZ)" >> "$S/logs/main.status"
python fd_anchor_run_r3.py --base /runpod-volume/h2e2e/exp --run "$RUN" --out "$S/out/$RUN" --arms "$ARMS" \
    --shard "$SH" --nshards "$NS" --predictor predictor_e2e.json --device cuda > "$S/logs/main.$TAG.log" 2>&1
echo "EXIT $TAG $? $(date -u +%FT%TZ)" >> "$S/logs/main.status"
touch "$S/logs/main.$TAG.done"
