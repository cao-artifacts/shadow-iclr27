#!/bin/bash
# S36: upload bundle = the S19 bundle list (archived anchor + main_campaign code, runpod launch files, S19
# scripts, data/wl/fd_*_16k) + code/round1/S28 + code/round1/S36 + data/geometry_compact.npz.
#   bash code/round1/S36/make_bundle.sh <out_dir>   ->  <out_dir>/s36_bundle.tar + bundle.sha256
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:?out_dir}
mkdir -p "$OUT"
cd "$REPO"
LIST="$OUT/bundle.list"
{
    ls code/anchor/*.py
    ls code/anchor/frozen_r2/*
    ls code/main_campaign/code/*.py
    ls code/runpod/e2e_setup.sh code/runpod/worker_r2.sh code/runpod/e2e_r2_arms.txt
    ls code/round1/S19/*
    ls code/round1/S28/*.py
    ls code/round1/S36/*.py code/round1/S36/*.sh
    ls results/predictor_e2e.json
    ls data/geometry_compact.npz
    find data/wl/fd_llama3b_16k data/wl/fd_qwen8b_16k -type f | sort
} > "$LIST"
tar -cf "$OUT/s36_bundle.tar" -T "$LIST"
xargs -a "$LIST" -d '\n' sha256sum > "$OUT/bundle.sha256"
echo "bundle: $(wc -l < "$LIST") files, $(du -h "$OUT/s36_bundle.tar" | cut -f1)"
sha256sum "$OUT/s36_bundle.tar"
