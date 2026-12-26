#!/bin/bash
# Round-1 plan step S32: same-pod reproducibility check for a NEW pod used by S32 (runs ON THE POD).
# Re-runs the archived arm fixed_mean_1/4@a4 on the 20+20 inputs of the S19 smoke selection
# (results/round1/S19/smoke_selection.json, uploaded next to this script) with the archived runner, so the
# units can be compared with results/e2e_r2 (gen_text, cost_frac, rel_question_mean) exactly as S19 did on
# pod y46h0y5dlsciei.
#   bash podcheck_s32.sh <gpu> <run>
set -uo pipefail
GPU=${1:?gpu}; RUN=${2:?run}
B=/runpod-volume/iclr_rank
S=$B/s32
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p "$S/logs" "$S/podcheck"
if [ ! -d "$S/podcheck_base/wl/$RUN" ]; then
    python "$B/code/round1/S19/make_subset_base.py" --selection "$B/code/round1/S32/smoke_selection.json" \
        --src "$B/data" --base "$S/podcheck_base" >> "$S/logs/podcheck.$RUN.log" 2>&1
fi
cd /runpod-volume/h2e2e/code
echo "START podcheck $RUN $(date -u +%FT%TZ)" >> "$S/logs/podcheck.status"
python fd_anchor_run.py --base "$S/podcheck_base" --run "$RUN" --out "$S/podcheck/$RUN" \
    --arms 'fixed_mean_1/4@a4' --predictor predictor_e2e.json --device cuda >> "$S/logs/podcheck.$RUN.log" 2>&1
echo "EXIT podcheck $RUN $? $(date -u +%FT%TZ)" >> "$S/logs/podcheck.status"
touch "$S/logs/podcheck.$RUN.done"
