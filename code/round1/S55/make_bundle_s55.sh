#!/bin/bash
# Round-1 plan step S55: build the upload bundle (runs locally, CPU only).
#   bash code/round1/S55/make_bundle_s55.sh <out_dir>
# <out_dir>/s55_bundle.tar (repo-relative paths) + <out_dir>/s55_bundle.sha256 (sha256 of every file).
# Contents: the r3 runner and gate as registered (code_versions.md sec. 6.1), main_campaign code
# (fulldepth* imports), the S19 subset-base builder, the S55 scripts, and the S16 inputs
# data/wl/fd_llama3b_32k, fd_llama3b_64k, fd_qwen8b_32k.  Unpack on the pod with pod_unpack_s55.sh.
# (A fresh pod first gets the S19 environment: code/round1/S19/make_bundle.sh + pod_setup.sh.)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:?out_dir}
mkdir -p "$OUT"
cd "$REPO"
LIST="$OUT/s55_bundle.list"
{
    ls code/anchor/fd_anchor_run_r3.py code/anchor/anchor_gate_r3.py
    ls code/main_campaign/code/*.py
    ls code/round1/S19/make_subset_base.py
    ls code/round1/S55/*.py code/round1/S55/*.sh
    find data/wl/fd_llama3b_32k data/wl/fd_llama3b_64k data/wl/fd_qwen8b_32k -type f | sort
} > "$LIST"
tar -cf "$OUT/s55_bundle.tar" -T "$LIST"
xargs -a "$LIST" -d '\n' sha256sum > "$OUT/s55_bundle.sha256"
echo "bundle: $(wc -l < "$LIST") files, $(du -h "$OUT/s55_bundle.tar" | cut -f1)"
sha256sum "$OUT/s55_bundle.tar"
