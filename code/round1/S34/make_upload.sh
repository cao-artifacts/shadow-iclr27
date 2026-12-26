#!/bin/bash
# Round-1 plan step S34: build the small upload tar for a pod that already has the S19 environment
# (runs locally).  bash code/round1/S34/make_upload.sh <out_dir>
# Contents (repo-relative): the current r3 files (S73 versions), the S34 pod scripts, S19's
# make_subset_base.py, the S19 smoke selection; plus code_sha256.txt = sha256 of every file the runner uses,
# named as in the flattened pod code dir (checked on the pod by pod_prep.sh).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:?out_dir}
mkdir -p "$OUT/stage/code/anchor" "$OUT/stage/code/round1/S34" "$OUT/stage/code/round1/S19"
cd "$REPO"
cp -p code/anchor/anchor_gate_r3.py code/anchor/fd_anchor_run_r3.py "$OUT/stage/code/anchor/"
cp -p code/round1/S34/pod_prep.sh code/round1/S34/run_s34.sh "$OUT/stage/code/round1/S34/"
cp -p code/round1/S19/make_subset_base.py "$OUT/stage/code/round1/S19/"
cp -p results/round1/S19/smoke_selection.json "$OUT/stage/smoke_selection.json"
{
    for f in code/anchor/anchor_gate_r3.py code/anchor/fd_anchor_run_r3.py code/main_campaign/code/fulldepth.py \
             code/main_campaign/code/fulldepth_models.py results/predictor_e2e.json; do
        echo "$(sha256sum "$f" | cut -d' ' -f1)  $(basename "$f")"
    done
} > "$OUT/stage/code_sha256.txt"
tar -C "$OUT/stage" -cf "$OUT/s34_upload.tar" .
sha256sum "$OUT/s34_upload.tar" | tee "$OUT/s34_upload.tar.sha256"
cat "$OUT/stage/code_sha256.txt"
