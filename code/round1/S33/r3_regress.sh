#!/bin/bash
# Round-1 plan step S33, first step on the pod: GPU regression check of the r3 code (S19 spec item 7:
# "S15 新代码的回归检查放到 S33/S34 的第一步").  Runs ON THE POD inside tmux.
#   bash r3_regress.sh
# (1) the r3 CPU suites on the pod's stack (transformers 4.57.6):  tests_anchor_gate_r3.py --quick and
#     tests_fd_anchor_run_r3.py (logs + rc in s33/regress/);
# (2) the r3 runner on 10 archived inputs (one per task and model, the first of each task in S19's smoke
#     selection) for the two archived arms fixed_mean_1/4@a4 and fixed_mean_1/4; compared locally with the
#     e2e_r2 units (gen_ids, cost_frac, rel_question_mean, per-layer eps_del) by compare_regress.py.
set -uo pipefail
S=/runpod-volume/iclr_rank/s33
B=/runpod-volume/iclr_rank
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
mkdir -p "$S/regress" "$S/logs"
[ -e "$S/logs/regress.done" ] && unlink "$S/logs/regress.done"
cd /runpod-volume/h2e2e/code
ONLY="fd_llama3b_16k:fwe_27,fd_llama3b_16k:niah_3,fd_llama3b_16k:vt_15,fd_llama3b_16k:lb_hotpotqa_37,fd_llama3b_16k:lb_2wikimqa_22,fd_qwen8b_16k:fwe_23,fd_qwen8b_16k:niah_23,fd_qwen8b_16k:vt_31,fd_qwen8b_16k:lb_hotpotqa_17,fd_qwen8b_16k:lb_2wikimqa_24"
python "$B/code/round1/S19/make_subset_base.py" --selection "$B/code/round1/S33/smoke_selection.json" \
    --src /runpod-volume/h2e2e/exp --base "$S/regress_base" --only "$ONLY" > "$S/regress/subset.log" 2>&1
for run in fd_llama3b_16k fd_qwen8b_16k; do
    python fd_anchor_run_r3.py --base "$S/regress_base" --run "$run" --out "$S/regress/out/$run" \
        --arms "fixed_mean_1/4@a4,fixed_mean_1/4" --predictor predictor_e2e.json --device cuda \
        > "$S/regress/gpu.$run.log" 2>&1
    echo "EXIT gpu $run $?" >> "$S/regress/rc.txt"
done
touch "$S/logs/regress.done"
