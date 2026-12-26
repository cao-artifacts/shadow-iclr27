#!/bin/bash
# Experiment 2 stages, run ON THE POD after the bundle was unpacked to $VOL/lc/repo (see README.md "Pod commands").
#   VOL=/runpod-volume bash $VOL/lc/repo/code/rebuttal/longctx/pod_stage.sh <stage>
# stages
#   setup     venv /workspace/envs/compress via the archived e2e_setup.sh unless it exists; Llama/Qwen identity check
#   ctrl      16K controls (archived items 4-7, niah/vt/fwe) for both models, --fingerprint; then the S37 reproduction
#             gate: the 32-query sub-blocks at S37's windows vs results/round1/S37/pod_out/*_16k_ctrl (max rel diff <= 1e-6)
#   smoke     llama_128k, first sequence only (all layers), into out/llama_128k_smoke: records peak memory on this GPU
#   llama     llama_128k (24 sequences)          -- run alone on an H100 80GB (S37 peak 59.97 GiB allocated)
#   qwen      qwen_32k (24 sequences)
#   gate_long the S37 reproduction on the 128K / 32K rows (same rule)
#   pack      tar of out/ + logs, SHA256SUMS
set -euo pipefail
VOL=${VOL:-/runpod-volume}
A=$VOL/lc
B=$A/repo
OUT=$A/out
LOGS=$A/logs
PY=/workspace/envs/compress/bin/python
D=code/rebuttal/longctx
mkdir -p "$OUT" "$LOGS"
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0
# allocator only (no numerical effect); the H200 pod showed 87 GiB RESERVED (59.97 GiB allocated) for the 128K run
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$B"
source code/env.sh
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOGS/stages.log"; }
# run_py LOG CMD...: tee the output and fail on the Python exit status (PIPESTATUS[0]); rc recorded in stages.log.
# The driver returns 2 when it stopped on the time budget: that is a failure here too (the run is partial).
run_py() {
    local logf=$1; shift
    set +e
    "$@" 2>&1 | tee -a "$logf"
    local rc=${PIPESTATUS[0]}
    set -e
    log "rc=$rc: $(basename "$2") ${*:3}"
    if [ "$rc" -ne 0 ]; then log "FAILED (rc=$rc; 2 = time budget / incomplete); see $logf"; exit "$rc"; fi
}
complete() {   # every registered sequence of the run(s) present and consistent (check_outputs.py)
    run_py "$LOGS/check_$1.log" "$PY" "$D/check_outputs.py" --pod "$OUT" --runs "$1" --bundle-manifest "$B/BUNDLE.sha256"
}
repro() {   # $1 = comma list of runs present in out/
    "$PY" "$D/aggregate_longctx.py" --pod "$OUT" --runs "$1" --headline-only --reps 200 --out "$OUT/agg_$2" > "$LOGS/agg_$2.log" 2>&1
    "$PY" - "$OUT/agg_$2/aggregate.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok = True
for run, v in d["runs"].items():
    rep = v["reproduction_vs_s37"]
    print(run, rep)
    ok &= bool(rep and rep["pass_"])
sys.exit(0 if ok else 1)
PY
}

case "${1:?stage}" in
setup)
    if [ ! -x "$PY" ]; then
        bash iclr.rank/code/runpod/e2e_setup.sh "$A/setup" || log "e2e_setup.sh returned non-zero; checking"
        [ -f "$A/setup/setup.json" ] || { log "SETUP FAILED"; exit 1; }
    else
        log "venv exists: reusing $PY"
    fi
    "$PY" -c 'import torch, transformers; assert torch.__version__.split("+")[0] == "2.13.0" and transformers.__version__ == "4.57.6"; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
    HF_HUB_OFFLINE=0 "$PY" code/rebuttal/fresh_struct/pod/download_models.py --repo "$B" --config "$D/models_download.json" \
        --report "$OUT/models.json" || { log "SETUP FAILED: models"; exit 1; }
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOGS/stages.log"
    log "setup done"
    ;;
ctrl)
    export HF_HUB_OFFLINE=1
    for run in llama_16k_ctrl qwen_16k_ctrl; do
        log "ctrl $run"
        run_py "$LOGS/$run.log" "$PY" "$D/longctx_pod_run.py" --run "$run" --repo "$B" --out "$OUT/$run" --fingerprint
    done
    complete llama_16k_ctrl,qwen_16k_ctrl
    repro llama_16k_ctrl,qwen_16k_ctrl ctrl && log "CTRL GATE PASS" || { log "CTRL GATE FAILED (see $OUT/agg_ctrl)"; exit 1; }
    ;;
smoke)
    export HF_HUB_OFFLINE=1
    run_py "$LOGS/llama_128k_smoke.log" "$PY" "$D/longctx_pod_run.py" --run llama_128k --repo "$B" --out "$OUT/llama_128k_smoke" --max-seqs 1
    cat "$OUT"/llama_128k_smoke/rows/*.done.json | grep -E 'peak_mem_gb|elapsed_s|analysis_s' | tee -a "$LOGS/stages.log"
    ;;
llama)
    export HF_HUB_OFFLINE=1
    run_py "$LOGS/llama_128k.log" "$PY" "$D/longctx_pod_run.py" --run llama_128k --repo "$B" --out "$OUT/llama_128k" --budget-hours 3
    complete llama_128k
    ;;
qwen)
    export HF_HUB_OFFLINE=1
    run_py "$LOGS/qwen_32k.log" "$PY" "$D/longctx_pod_run.py" --run qwen_32k --repo "$B" --out "$OUT/qwen_32k" --budget-hours 2
    complete qwen_32k
    ;;
gate_long)
    repro llama_128k,qwen_32k long && log "LONG REPRODUCTION PASS" || log "LONG REPRODUCTION FAILED (see $OUT/agg_long)"
    ;;
pack)
    cd "$A"
    tar -czf longctx_out.tgz out logs
    sha256sum longctx_out.tgz > SHA256SUMS
    cat SHA256SUMS; du -h longctx_out.tgz
    ;;
*)
    echo "unknown stage" >&2; exit 1 ;;
esac
