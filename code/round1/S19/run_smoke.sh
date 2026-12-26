#!/bin/bash
# Round-1 plan step S19: run the archived round-2 runner (fd_anchor_run.py + anchor_gate.py,
# unchanged, flattened in /runpod-volume/h2e2e/code exactly as on the e2e_r2 pods) on the smoke
# subset. Runs ON THE POD, normally inside tmux.
#   bash run_smoke.sh <tag> <arms> [runs]
#     tag   output sub-directory, e.g. main, noise, rerun1
#     arms  comma-separated arm list, e.g. exact,fixed_mean_1/4@a4,fixed_mean_1/4
#     runs  comma-separated runs (default fd_llama3b_16k,fd_qwen8b_16k)
# Inputs: /runpod-volume/iclr_rank/s19/base/<tag-independent>/wl/<run>/ (built by make_subset_base.py,
# symlinks to the uploaded, sha-checked data/wl files). Outputs: s19/out/<tag>/<run>/*.json,
# logs in s19/logs/<tag>.<run>.log, exit codes in s19/logs/<tag>.status, marker s19/logs/<tag>.done.
set -uo pipefail
TAG=${1:?tag}; ARMS=${2:?arms}; RUNS=${3:-fd_llama3b_16k,fd_qwen8b_16k}
BASE=${S19_BASE:-/runpod-volume/iclr_rank/s19/base}
S=/runpod-volume/iclr_rank/s19
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$S/logs" "$S/out/$TAG"
rm -f "$S/logs/$TAG.done"
cd /runpod-volume/h2e2e/code
for run in ${RUNS//,/ }; do
    echo "START $TAG $run $(date -u +%FT%TZ)" >> "$S/logs/$TAG.status"
    python fd_anchor_run.py --base "$BASE" --run "$run" --out "$S/out/$TAG/$run" --arms "$ARMS" \
        --predictor predictor_e2e.json --device cuda > "$S/logs/$TAG.$run.log" 2>&1
    echo "EXIT $TAG $run $? $(date -u +%FT%TZ)" >> "$S/logs/$TAG.status"
done
touch "$S/logs/$TAG.done"
