#!/bin/bash
# Round-1 plan step S56: build the upload bundle (runs locally, CPU only).
#   bash code/round1/S56/make_bundle.sh <out_dir> <views_dir> [<views_dir> ...]
# <out_dir>/s56_bundle.tar: code/anchor/*.py, code/main_campaign/code/*.py, code/fresh/fresh_tasks.py,
# code/round1/S56/*, the model manifests of data/wl_fresh, and every <views_dir>/wl/<run>/ (inputs selected with
# build_fresh.py view or make_regress_view.py) under views/<name>/wl/<run>/; <out_dir>/bundle.sha256 lists the
# sha256 of every file.  A second tar s19_bundle.tar (code/round1/S19/make_bundle.sh without data/wl) is added
# so that a fresh pod can run the S19 setup.  Unpack on the pod into /runpod-volume/s56.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:?out_dir}; shift
mkdir -p "$OUT/stage/code" "$OUT/stage/model_manifests" "$OUT/stage/views"
cd "$REPO"
ST="$OUT/stage"
mkdir -p "$ST/code/anchor" "$ST/code/main_campaign/code" "$ST/code/fresh" "$ST/code/round1/S56"
cp -p code/anchor/*.py "$ST/code/anchor/"
cp -p code/main_campaign/code/*.py "$ST/code/main_campaign/code/"
cp -p code/fresh/fresh_tasks.py "$ST/code/fresh/"
cp -p code/round1/S56/*.py code/round1/S56/*.sh "$ST/code/round1/S56/"
for r in data/wl_fresh/fd_*; do cp -p "$r/model_manifest.json" "$ST/model_manifests/$(basename "$r").json"; done
for v in "$@"; do
    name=$(basename "$v")
    mkdir -p "$ST/views/$name"
    cp -rp "$v/wl" "$ST/views/$name/"
done
# S19 setup files for a fresh pod (no data)
S19L="$OUT/s19.list"
{ ls code/anchor/*.py; ls code/anchor/frozen_r2/*; ls code/main_campaign/code/*.py
  ls code/runpod/e2e_setup.sh code/runpod/worker_r2.sh code/runpod/e2e_r2_arms.txt
  ls code/round1/S19/*; ls results/predictor_e2e.json
  ls data/wl/fd_llama3b_16k/model_manifest.json data/wl/fd_qwen8b_16k/model_manifest.json; } > "$S19L"
tar -cf "$ST/s19_bundle.tar" -T "$S19L"
(cd "$ST" && find . -type f | sort | sed 's|^\./||' | xargs -d '\n' sha256sum > ../bundle.sha256)
tar -cf "$OUT/s56_bundle.tar" -C "$ST" .
echo "bundle: $(wc -l < "$OUT/bundle.sha256") files, $(du -h "$OUT/s56_bundle.tar" | cut -f1)"
sha256sum "$OUT/s56_bundle.tar"
