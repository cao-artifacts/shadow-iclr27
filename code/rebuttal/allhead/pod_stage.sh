#!/bin/bash
# Experiment 1 stages, run ON THE POD after the bundle was unpacked to $VOL/ah/repo (see README.md "Pod commands").
#   VOL=/runpod-volume bash $VOL/ah/repo/code/rebuttal/allhead/pod_stage.sh <stage> [model]
# stages
#   setup        venv /workspace/envs/compress (archived e2e_setup.sh: torch 2.13.0 of the image, transformers 4.57.6,
#                hub 0.36.2, Llama/Qwen snapshots) unless it exists; Mistral snapshot + identity check of all three
#                (fresh_struct pod/download_models.py with this experiment's config); skipped parts are reported.
#   gate         extended analyser on CUDA on the archived niah_4 captures (heads 0 / Hq/2, every layer) vs the archived
#                S36 / T6 / S22 rows (refs/): must PASS before anything else runs
#   chain <m>    geom (+ geometry gate) -> setA -> [archived_test for llama/qwen] for one model (run the three chains concurrently)
#   setA8 <m>    optional extension to items 6, 8, 9, 11
#   pack         tar of out/ (rows, plans, checks, logs) + SHA256SUMS
set -euo pipefail
VOL=${VOL:-/runpod-volume}
A=$VOL/ah
B=$A/repo
OUT=$A/out
LOGS=$A/logs
PY=/workspace/envs/compress/bin/python
D=code/rebuttal/allhead
mkdir -p "$OUT" "$LOGS"
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0
# allocator only (no numerical effect): less fragmentation when several chains share one GPU
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$B"
source code/env.sh
stage=${1:?stage}
m=${2:-}
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOGS/stages.log"; }
# run_py LOG CMD...: tee the output and fail on the Python exit status (PIPESTATUS[0]), never on tee's;
# the rc is written to stages.log so a crash can no longer look like rc=0
run_py() {
    local logf=$1; shift
    set +e
    "$@" 2>&1 | tee -a "$logf"
    local rc=${PIPESTATUS[0]}
    set -e
    log "rc=$rc: $(basename "$2") ${*:3}"
    if [ "$rc" -ne 0 ]; then log "FAILED (rc=$rc); see $logf"; exit "$rc"; fi
}
# complete M C: the collection must hold every registered sequence (check_outputs.py, absolute expectations)
complete() {
    run_py "$LOGS/check_$1_$2.log" "$PY" "$D/check_outputs.py" --pod "$OUT" --models "$1" --collections "$2" \
        --bundle-manifest "$B/BUNDLE.sha256"
}

case "$stage" in
setup)
    if [ ! -x "$PY" ]; then
        bash iclr.rank/code/runpod/e2e_setup.sh "$A/setup" || log "e2e_setup.sh returned non-zero (its last df line fails without /runpod-volume); checking"
        [ -f "$A/setup/setup.json" ] || { log "SETUP FAILED: no setup.json"; exit 1; }
    else
        log "venv exists (fresh_struct P2 or an earlier setup): reusing $PY"
    fi
    "$PY" -c 'import torch, transformers, huggingface_hub as h; assert torch.__version__.split("+")[0] == "2.13.0"; assert transformers.__version__ == "4.57.6" and h.__version__ == "0.36.2"; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))'
    [ -s "$HF_HOME/token" ] || log "WARNING: no $HF_HOME/token (the Mistral download needs it)"
    HF_HUB_OFFLINE=0 "$PY" code/rebuttal/fresh_struct/pod/download_models.py --repo "$B" --config "$D/allhead_config.json" \
        --report "$OUT/models.json" || { log "SETUP FAILED: model download/verification"; exit 1; }
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$LOGS/stages.log"
    log "nproc=$(nproc); setup done"
    ;;
gate)
    export HF_HUB_OFFLINE=1
    mkdir -p "$OUT/gate"   # 2026-11-12: validate_archived.py does not create the parent of --rows-out (first real pod run failed here)
    run_py "$LOGS/gate.log" "$PY" "$D/validate_archived.py" --device cuda --workers 1 --items 4 --tasks niah \
        --captures "$B/iclr.rank/data/captures" --geometry "$B/iclr.rank/data/geometry_compact.npz" \
        --archive-root "$B/refs" --rows-out "$OUT/gate/rows.jsonl" --out "$OUT/gate/validation_cuda.json"
    "$PY" -c "import json,sys; d=json.load(open('$OUT/gate/validation_cuda.json')); sys.exit(0 if d['pass_'] else 1)" \
        && log "GATE PASS" || { log "GATE FAILED: see $OUT/gate/validation_cuda.json"; exit 1; }
    ;;
chain)
    [ -n "$m" ] || { echo "chain needs a model" >&2; exit 1; }
    export HF_HUB_OFFLINE=1
    log "chain $m: geom"
    run_py "$LOGS/${m}_geom.log" "$PY" "$D/allhead_pod_run.py" geom --model "$m" --repo "$B" --out "$OUT"
    "$PY" -c "import json,sys; d=json.load(open('$OUT/$m/geometry/check_geom.json')); print(json.dumps({k: d[k] for k in d if k != 'worst'})[:600]); sys.exit(0 if d['pass_'] else 1)" \
        || { log "chain $m: GEOMETRY CHECK FAILED (see $OUT/$m/geometry/check_geom.json); stopping this chain"; exit 1; }
    log "chain $m: setA (items 1,2,4,5, every head)"
    run_py "$LOGS/${m}_setA.log" "$PY" "$D/allhead_pod_run.py" analyze --model "$m" --repo "$B" --out "$OUT" --collection setA
    complete "$m" setA
    if [ "$m" != mistral ]; then
        log "chain $m: archived_test (items 4-7, every head; control, after the primary set)"
        run_py "$LOGS/${m}_archived.log" "$PY" "$D/allhead_pod_run.py" analyze --model "$m" --repo "$B" --out "$OUT" --collection archived_test
        complete "$m" archived_test
    fi
    log "chain $m: done"
    ;;
setA8)
    [ -n "$m" ] || { echo "setA8 needs a model" >&2; exit 1; }
    export HF_HUB_OFFLINE=1
    run_py "$LOGS/${m}_setA8.log" "$PY" "$D/allhead_pod_run.py" analyze --model "$m" --repo "$B" --out "$OUT" --collection setA8
    complete "$m" setA8
    ;;
pack)
    cd "$A"
    tar --exclude='*.npz' -czf allhead_out.tgz out logs
    tar -czf allhead_geometry.tgz out/*/geometry/geometry_allhead.npz 2>/dev/null || true
    sha256sum allhead_out.tgz allhead_geometry.tgz > SHA256SUMS 2>/dev/null || sha256sum allhead_out.tgz > SHA256SUMS
    cat SHA256SUMS; du -h allhead_out.tgz allhead_geometry.tgz 2>/dev/null
    ;;
*)
    echo "unknown stage $stage" >&2; exit 1 ;;
esac
