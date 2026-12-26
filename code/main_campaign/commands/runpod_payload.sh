#!/usr/bin/env bash
# 仅执行已部署的载荷；不创建云资源，不安装未固定的软件版本，不显示任何凭据。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-/runpod-volume/hf}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
exec "${PYTHON:-python3}" "$ROOT/code/runpod_stage.py" "$@"
