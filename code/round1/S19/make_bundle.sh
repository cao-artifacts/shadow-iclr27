#!/bin/bash
# Round-1 plan step S19: build the upload bundle for a GPU pod (runs locally, CPU only).
#   bash code/round1/S19/make_bundle.sh <out_dir>
# Produces <out_dir>/iclr_rank_bundle.tar (repo-relative paths) and <out_dir>/bundle.sha256
# (sha256 of every file inside, repo-relative). Unpack on the pod into /runpod-volume/iclr_rank.
# Contents: archived r2/r3 anchor code (top level + frozen_r2), main_campaign code, the archived
# runpod launch files, the S19 scripts, results/predictor_e2e.json and data/wl/fd_*_16k.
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
    ls results/predictor_e2e.json
    find data/wl/fd_llama3b_16k data/wl/fd_qwen8b_16k -type f | sort
} > "$LIST"
tar -cf "$OUT/iclr_rank_bundle.tar" -T "$LIST"
xargs -a "$LIST" -d '\n' sha256sum > "$OUT/bundle.sha256"
echo "bundle: $(wc -l < "$LIST") files, $(du -h "$OUT/iclr_rank_bundle.tar" | cut -f1)"
sha256sum "$OUT/iclr_rank_bundle.tar"
