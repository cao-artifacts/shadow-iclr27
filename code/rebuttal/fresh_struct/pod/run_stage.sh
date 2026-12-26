#!/bin/bash
# Run one pod_driver stage ON THE POD with the fixed fresh_struct environment.
#   VOL=/runpod-volume bash $VOL/fs/repo/code/rebuttal/fresh_struct/pod/run_stage.sh STAGE [extra pod_driver args]
# STAGE: env | control | capture | geometry | gate | sweep | check | pack | all
# Every SSH session starts without the pod-creation env vars, so this wrapper sets them and re-checks the HF link.
set -euo pipefail
VOL=${VOL:-/runpod-volume}
F=$VOL/fs
B=$F/repo
ENVPY=/workspace/envs/compress/bin/python
STAGE=${1:?stage}; shift || true
[ -x "$ENVPY" ] || { echo "venv missing: run pod/p2_setup.sh first" >&2; exit 3; }
if [ "$VOL" != /workspace ]; then
    [ "$(readlink -f /workspace/hf)" = "$(readlink -f "$VOL/hf")" ] || { echo "HF cache not redirected to $VOL/hf (run p2_setup.sh)" >&2; exit 3; }
fi
export VOL HF_HOME=/workspace/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0
cd "$B"
exec "$ENVPY" "$B/code/rebuttal/fresh_struct/pod_driver.py" --repo "$B" --root "$F" --pod --vol "$VOL" --nice 0 \
    --python "$ENVPY" --stage "$STAGE" "$@"
