#!/bin/bash
# Round-1 plan step S60: build the small upload tar for a pod that already has the S19 environment
# (runs locally).  bash code/round1/S60/make_upload.sh <out_dir>
# Contents (repo-relative paths kept): the S57 runner/gate (fd_anchor_run_r3b.py, anchor_gate_r3b.py), the S60 pod
# scripts, S19's make_subset_base.py and smoke selection, and the three preregistration files that every unit
# records in provenance.prereg (17a, 17b, the S60 binding record).  code_sha256.txt = sha256 of every file the
# runner uses, named as in the flattened pod code dir (checked on the pod by pod_prep.sh); prereg_sha256.txt =
# sha256 of the three preregistration files at their repo-relative paths (checked on the pod as well).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:?out_dir}
rm -rf "$OUT/stage"
mkdir -p "$OUT/stage/code/anchor" "$OUT/stage/code/round1/S60" "$OUT/stage/code/round1/S19" \
         "$OUT/stage/prereg/docs/research_notes" "$OUT/stage/prereg/results/e2e_r3"
cd "$REPO"
cp -p code/anchor/anchor_gate_r3b.py code/anchor/fd_anchor_run_r3b.py "$OUT/stage/code/anchor/"
cp -p code/round1/S60/pod_prep.sh code/round1/S60/run_s60.sh "$OUT/stage/code/round1/S60/"
cp -p code/round1/S19/make_subset_base.py "$OUT/stage/code/round1/S19/"
cp -p results/round1/S19/smoke_selection.json "$OUT/stage/smoke_selection.json"
PREREG="docs/research_notes/17a_e2e_preregistration.md docs/research_notes/17b_baseline_addendum.md results/e2e_r3/prereg_binding_S60.json"
for f in $PREREG; do cp -p "$f" "$OUT/stage/prereg/$f"; done
{
    for f in code/anchor/anchor_gate_r3b.py code/anchor/fd_anchor_run_r3b.py code/main_campaign/code/fulldepth.py \
             code/main_campaign/code/fulldepth_models.py results/predictor_e2e.json; do
        echo "$(sha256sum "$f" | cut -d' ' -f1)  $(basename "$f")"
    done
} > "$OUT/stage/code_sha256.txt"
(for f in $PREREG; do sha256sum "$f"; done) > "$OUT/stage/prereg_sha256.txt"
tar -C "$OUT/stage" -cf "$OUT/s60_upload.tar" .
sha256sum "$OUT/s60_upload.tar" | tee "$OUT/s60_upload.tar.sha256"
cat "$OUT/stage/code_sha256.txt" "$OUT/stage/prereg_sha256.txt"
