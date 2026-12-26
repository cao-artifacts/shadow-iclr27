#!/bin/bash
# Round-1 plan step S56: one end-to-end worker (runs ON THE POD inside tmux).
#   bash worker.sh <gpu> <base> <run> <out_tag> <shard> <nshards> <arms> [prereg files ...]
# Runner: fd_anchor_run_r3f.py (default gate anchor_gate_r3f), log_reference on (default), gold teacher forcing on
# (17a 3.2 item 5: S56 must record the gold-answer log-likelihood); units: /runpod-volume/s56/out/<out_tag>/<run>/.
# Static sharding over sorted (arm, seq_id) as in every e2e run.
set -uo pipefail
GPU=${1:?gpu}; BASE=${2:?base}; RUN=${3:?run}; TAG=${4:?out_tag}; SH=${5:?shard}; NS=${6:?nshards}; ARMS=${7:?arms}
shift 7
S=/runpod-volume/s56
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 PYTHONPATH=$S/nokernels   # see pod_prep.sh
PRE=()
for f in "$@"; do PRE+=(--prereg "$f"); done
mkdir -p "$S/logs" "$S/out/$TAG/$RUN"
NAME="$TAG.$RUN.s${SH}of${NS}"
[ -e "$S/logs/$NAME.done" ] && unlink "$S/logs/$NAME.done"
cd "$S/code_flat"
echo "START $NAME gpu=$GPU $(date -u +%FT%TZ)" >> "$S/logs/status"
python fd_anchor_run_r3f.py --base "$BASE" --run "$RUN" --out "$S/out/$TAG/$RUN" --arms "$ARMS" \
    --shard "$SH" --nshards "$NS" --teacher-force gold --device cuda "${PRE[@]}" > "$S/logs/$NAME.log" 2>&1
echo "EXIT $NAME $? $(date -u +%FT%TZ)" >> "$S/logs/status"
touch "$S/logs/$NAME.done"
