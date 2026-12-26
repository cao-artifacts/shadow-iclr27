#!/bin/bash
# Round-1 plan step S33, part 0b: token-level prefix-invariance test on the real models.
# Runs ON THE POD (inside tmux) after code/round1/S19/pod_setup.sh has rebuilt the flattened code dir
# /runpod-volume/h2e2e/code (it copies code/anchor/*.py, so prefix_invariance_real.py and the current
# anchor_gate_r3.py / fd_anchor_run_r3.py are there).
#   bash run_0b.sh            (RUNS="fd_llama3b_16k fd_qwen8b_16k" by default; SEQS=niah_0,niah_1)
# Output: /runpod-volume/iclr_rank/s33/prefix_real/<run>.json, logs in s33/logs/0b.<run>.log,
# exit codes in s33/logs/0b.status, marker s33/logs/0b.done.
set -uo pipefail
S=/runpod-volume/iclr_rank/s33
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$S/logs" "$S/prefix_real"
[ -e "$S/logs/0b.done" ] && unlink "$S/logs/0b.done"
cd /runpod-volume/h2e2e/code
for run in ${RUNS:-fd_llama3b_16k fd_qwen8b_16k}; do
    echo "START $run $(date -u +%FT%TZ)" >> "$S/logs/0b.status"
    python prefix_invariance_real.py --real --base /runpod-volume/h2e2e/exp --run "$run" \
        --seqs "${SEQS:-niah_0,niah_1}" --out "$S/prefix_real/$run.json" --device cuda > "$S/logs/0b.$run.log" 2>&1
    echo "EXIT $run $? $(date -u +%FT%TZ)" >> "$S/logs/0b.status"
done
touch "$S/logs/0b.done"
