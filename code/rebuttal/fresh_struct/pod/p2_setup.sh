#!/bin/bash
# fresh_struct P2 (runs ON THE POD, after the bundle is unpacked to $VOL/fs/repo and the HF token was written to
# $VOL/hf/token by the RUNBOOK command; the token is never printed).
#
#   VOL=/runpod-volume bash $VOL/fs/repo/code/rebuttal/fresh_struct/pod/p2_setup.sh [--fallback-pip]
#
# 1. Guards: $VOL exists (network volume; VOL=/workspace if the pod has no network volume), free space,
#    HF cache redirection /workspace/hf -> $VOL/hf (env vars given at pod creation do not reach SSH sessions, so
#    every fresh_struct script exports HF_HOME=/workspace/hf itself and checks this link).
# 2. Environment = the S19 environment of the archived runs:
#      default        : the archived code/runpod/e2e_setup.sh (bundle copy, unchanged): venv /workspace/envs/compress
#                       with the image's torch (asserts torch 2.13.0) + transformers 4.57.6, huggingface-hub 0.36.2,
#                       and the Llama/Qwen snapshots at the pinned revisions.
#      --fallback-pip : when the pinned image runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster is not
#                       available: create the same venv and install requirements_pod_fallback.txt (torch 2.13.0+cu129
#                       from download.pytorch.org, transformers 4.57.6, huggingface-hub 0.36.2, numpy 2.5.2, ...).
# 3. Mistral-7B-v0.3 (gated) and a verification of all three snapshots (pod/download_models.py, which also runs
#    fulldepth_models.verify_cached_manifest = the loader's own identity check).
# 4. kernels stub (S36/S56 workaround) and the driver's env stage (hard pins, CUDA, GPU, TF32, HF link).
set -euo pipefail
VOL=${VOL:-/runpod-volume}
F=$VOL/fs
B=$F/repo
ENV=/workspace/envs/compress
ENVPY=$ENV/bin/python
MODE=${1:-default}
mkdir -p "$F/logs" "$F/reports"
LOG=$F/logs/p2_setup.log
exec > >(tee -a "$LOG") 2>&1
echo "=== p2_setup $(date -u +%FT%TZ) VOL=$VOL MODE=$MODE"
die() { echo "P2 FAILED: $*" >&2; exit 1; }

[ -d "$VOL" ] || die "$VOL does not exist (no network volume? rerun with VOL=/workspace)"
[ -f "$B/BUNDLE.sha256" ] || die "bundle not unpacked at $B"
if [ "$VOL" != /workspace ] && ! mountpoint -q "$VOL"; then
    echo "WARNING: $VOL is not a mount point (container disk?); captures need ~300 GB"
fi
FREE_GB=$(df -P -B1G "$VOL" | awk 'NR==2 {print $4}')
echo "free on $VOL: ${FREE_GB} GB"
[ "$FREE_GB" -ge 120 ] || die "less than 120 GB free on $VOL"

# --- HF cache redirection guard
mkdir -p "$VOL/hf"
if [ "$VOL" != /workspace ]; then
    if [ -e /workspace/hf ] && [ ! -L /workspace/hf ]; then
        mv /workspace/hf "/workspace/hf.before-fs-$(date +%s)"
    fi
    mkdir -p /workspace
    ln -sfn "$VOL/hf" /workspace/hf
fi
[ "$(readlink -f /workspace/hf)" = "$(readlink -f "$VOL/hf")" ] || die "/workspace/hf does not resolve to $VOL/hf"
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
if [ -s "$HF_HOME/token" ]; then chmod 600 "$HF_HOME/token"; echo "HF token file present (not shown)"; else echo "WARNING: no HF token file (Mistral download will fail)"; fi

# --- environment
if [ "$MODE" = "--fallback-pip" ]; then
    PYBIN=$(command -v python3.12 || command -v python3)
    "$PYBIN" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' || die "fallback needs Python 3.12"
    [ -x "$ENVPY" ] || "$PYBIN" -m venv "$ENV"
    "$ENVPY" -m pip install --disable-pip-version-check -q -r "$B/code/rebuttal/fresh_struct/pod/requirements_pod_fallback.txt"
    if ! command -v tmux >/dev/null || ! command -v rsync >/dev/null; then apt-get update -qq && apt-get install -y -qq tmux rsync; fi
    "$ENVPY" "$B/code/rebuttal/fresh_struct/pod/download_models.py" --repo "$B" --models llama,qwen --report "$F/reports/models_llama_qwen.json"
else
    # archived S19 path; its last line (df -h / /runpod-volume) fails when /runpod-volume is absent -> judge by setup.json
    bash "$B/code/runpod/e2e_setup.sh" "$F/setup" || echo "e2e_setup.sh returned non-zero; checking its report"
    [ -f "$F/setup/setup.json" ] || die "e2e_setup.sh did not complete (no $F/setup/setup.json)"
fi
[ -x "$ENVPY" ] || die "venv $ENV missing"
"$ENVPY" - <<'PY' || die "pinned versions not satisfied"
import torch, transformers, huggingface_hub, numpy
print("versions:", torch.__version__, transformers.__version__, huggingface_hub.__version__, numpy.__version__, torch.version.cuda)
assert torch.__version__.split("+")[0] == "2.13.0", torch.__version__
assert transformers.__version__ == "4.57.6" and huggingface_hub.__version__ == "0.36.2"
assert torch.cuda.is_available(), "CUDA not available"
print("gpu:", torch.cuda.get_device_name(0))
PY

# --- Mistral + verification of all three snapshots
"$ENVPY" "$B/code/rebuttal/fresh_struct/pod/download_models.py" --repo "$B" --report "$F/reports/models.json" \
    || die "model download/verification failed (see $F/reports/models.json)"

# --- kernels stub + driver env stage (hard)
mkdir -p "$F/nokernels/kernels"
echo 'raise ImportError("kernels disabled for the fresh_struct runs (S36/S56 workaround)")' > "$F/nokernels/kernels/__init__.py"
VOL=$VOL bash "$B/code/rebuttal/fresh_struct/pod/run_stage.sh" env
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv,noheader
echo "nproc=$(nproc) mem=$(free -g | awk '/Mem:/ {print $2}') GB"
echo "=== P2 DONE $(date -u +%FT%TZ)"
