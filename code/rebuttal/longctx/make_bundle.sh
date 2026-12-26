#!/bin/bash
# Experiment 2 (long contexts, 128-query blocks) upload bundle.  Runs HERE (read-only on archived files).
#   bash code/rebuttal/longctx/make_bundle.sh [OUT]   (default results/rebuttal/longctx/bundle)
#   -> OUT/longctx_bundle.tar, .sha256, OUT/BUNDLE.sha256, OUT/bundle.list ; paths mirror the repo root S.
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:-$S/results/rebuttal/longctx/bundle}
case "$(readlink -f "$OUT")" in "$(readlink -f "$S/iclr.rank")"*) echo "refusing to write into iclr.rank" >&2; exit 1;; esac
[ -e "$OUT/longctx_bundle.tar" ] && { echo "$OUT already holds a bundle; use a new OUT" >&2; exit 1; }
mkdir -p "$OUT"
cd "$S"
for f in code/rebuttal/offline/fastcfg.py code/rebuttal/offline/gatecore.py code/rebuttal/offline/common.py; do
    [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
LIST="$OUT/bundle.list"
{
    ls code/env.sh
    ls code/rebuttal/longctx/*.py code/rebuttal/longctx/*.json code/rebuttal/longctx/*.sh
    ls code/rebuttal/allhead/ahstats.py
    ls code/rebuttal/offline/fastcfg.py code/rebuttal/offline/gatecore.py code/rebuttal/offline/common.py
    ls code/rebuttal/fresh_struct/pod/download_models.py
    ls code/round1/S28/*.py
    ls code/anchor/*.py
    ls code/main_campaign/code/*.py
    find iclr.rank/data/wl/fd_llama3b_128k iclr.rank/data/wl/fd_qwen8b_32k iclr.rank/data/wl/fd_llama3b_16k \
         iclr.rank/data/wl/fd_qwen8b_16k -type f | sort
    ls iclr.rank/code/runpod/e2e_setup.sh
    ls results/round1/S37/archive_fingerprints.jsonl
    for r in llama_16k_ctrl qwen_16k_ctrl llama_128k qwen_32k; do
        find results/round1/S37/pod_out/$r/rows -name '*.jsonl' ! -name '*.fingerprint.jsonl' | sort
    done
} > "$LIST"
while read -r f; do [ -L "$f" ] && { echo "symlink in bundle: $f" >&2; exit 1; }; done < "$LIST"
tar -cf "$OUT/longctx_bundle.tar" -T "$LIST"
xargs -a "$LIST" -d '\n' sha256sum > "$OUT/BUNDLE.sha256"
tar -rf "$OUT/longctx_bundle.tar" -C "$OUT" BUNDLE.sha256
(cd "$OUT" && sha256sum longctx_bundle.tar > longctx_bundle.tar.sha256)
echo "bundle: $(wc -l < "$LIST") files, $(du -h "$OUT/longctx_bundle.tar" | cut -f1)"
cat "$OUT/longctx_bundle.tar.sha256"
