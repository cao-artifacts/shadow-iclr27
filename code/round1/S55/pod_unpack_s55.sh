#!/bin/bash
# Round-1 plan step S55: unpack the bundle on the pod and build the flattened layout.
#   bash pod_unpack_s55.sh /runpod-volume/s55/upload/s55_bundle.tar /runpod-volume/s55/upload/s55_bundle.sha256
# Result: /runpod-volume/s55/repo (repo layout), /runpod-volume/s55/code (flattened code),
#         /runpod-volume/s55/data/wl/<run> (inputs); every file's sha256 is checked against the list.
set -euo pipefail
TAR=${1:?tar}; SHA=${2:?sha256 list}
S=/runpod-volume/s55
mkdir -p "$S/repo" "$S/code" "$S/data"
tar --no-same-owner -xf "$TAR" -C "$S/repo"
( cd "$S/repo" && sha256sum -c --quiet "$SHA" ) && echo "S55 bundle sha256 OK ($(wc -l < "$SHA") files)"
cp -p "$S"/repo/code/main_campaign/code/*.py "$S/code/"
cp -p "$S"/repo/code/anchor/fd_anchor_run_r3.py "$S"/repo/code/anchor/anchor_gate_r3.py "$S/code/"
cp -p "$S"/repo/code/round1/S19/make_subset_base.py "$S"/repo/code/round1/S55/select_units.py "$S/code/"
ln -sfn "$S/repo/data/wl" "$S/data/wl"
( cd "$S/code" && sha256sum fd_anchor_run_r3.py anchor_gate_r3.py fulldepth.py fulldepth_models.py ) | tee "$S/code_sha256.txt"
