#!/bin/bash
# Experiment 1 (all heads) upload bundle.  Runs HERE (read-only on archived files; writes only under OUT).
#   bash code/rebuttal/allhead/make_bundle.sh [OUT] [--no-gate-captures]
#   -> OUT/allhead_bundle.tar, OUT/allhead_bundle.tar.sha256, OUT/BUNDLE.sha256 (per file, paths as in the tar), OUT/bundle.list
# Default OUT = results/rebuttal/allhead/bundle.  Paths in the tar mirror the repo root S (archived inputs keep their
# iclr.rank/... prefix); the reference-row subset for the on-pod gate goes to refs/.
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
OUT=${1:-$S/results/rebuttal/allhead/bundle}
GATE_CAPS=1
[ "${2:-}" = "--no-gate-captures" ] && GATE_CAPS=0
case "$(readlink -f "$OUT")" in "$(readlink -f "$S/iclr.rank")"*) echo "refusing to write into iclr.rank" >&2; exit 1;; esac
mkdir -p "$OUT"
cd "$S"
export PYTHONDONTWRITEBYTECODE=1
[ -f code/rebuttal/fresh_struct/runpod_capture_r3m.py ] || { echo "missing code/rebuttal/fresh_struct/runpod_capture_r3m.py" >&2; exit 1; }
[ -f code/rebuttal/allhead/prereg_allhead.json ] || { echo "missing prereg_allhead.json (run fit_thresholds.py first)" >&2; exit 1; }
if [ -e "$OUT/refs" ] || [ -e "$OUT/allhead_bundle.tar" ]; then
    echo "$OUT already holds a bundle; use a new OUT (or move the old one to the trash)" >&2; exit 1
fi
python3 code/rebuttal/allhead/extract_refs.py --seqs niah_4 --out "$OUT/refs" > "$OUT/refs.log"
LIST="$OUT/bundle.list"
{
    ls code/env.sh
    ls code/rebuttal/allhead/*.py code/rebuttal/allhead/*.json code/rebuttal/allhead/*.sh code/rebuttal/allhead/*.sha256
    ls code/rebuttal/fresh_struct/runpod_capture_r3m.py code/rebuttal/fresh_struct/pod/download_models.py
    ls code/round1/S36/allhead_analyzer.py
    ls code/round1/S28/*.py
    ls code/round2/T6/t6a_projected.py code/round2/T6/t6b_basis.py
    ls code/anchor/*.py
    ls code/main_campaign/code/*.py
    ls data/wl_fresh/MANIFEST.json data/wl_fresh/SHA256SUMS
    find data/wl_fresh/fd_llama3b_16k_fresh data/wl_fresh/fd_qwen8b_16k_fresh data/wl_fresh/fd_mistral7b_16k_fresh -type f | sort
    find iclr.rank/data/wl/fd_llama3b_16k iclr.rank/data/wl/fd_qwen8b_16k -type f | sort
    ls iclr.rank/data/geometry_compact.npz
    ls iclr.rank/results/round1/S36/pod_out/llama/geometry_allhead.npz iclr.rank/results/round1/S36/pod_out/qwen/geometry_allhead.npz
    ls iclr.rank/code/runpod/e2e_setup.sh
    ls results/round1/S36/archive_fingerprints.jsonl
    if [ "$GATE_CAPS" = 1 ]; then
        ls iclr.rank/data/captures/llama/niah_4.L*.pt iclr.rank/data/captures/llama/niah_4.L*.ok.json
        ls iclr.rank/data/captures/qwen/niah_4.L*.pt iclr.rank/data/captures/qwen/niah_4.L*.ok.json
    fi
} > "$LIST"
# no symlinks may enter the bundle
while read -r f; do [ -L "$f" ] && { echo "symlink in bundle: $f" >&2; exit 1; }; done < "$LIST"
tar -cf "$OUT/allhead_bundle.tar" -T "$LIST"
tar -rf "$OUT/allhead_bundle.tar" -C "$OUT" refs
{ xargs -a "$LIST" -d '\n' sha256sum; (cd "$OUT" && find refs -type f | sort | xargs sha256sum); } > "$OUT/BUNDLE.sha256"
tar -rf "$OUT/allhead_bundle.tar" -C "$OUT" BUNDLE.sha256
(cd "$OUT" && sha256sum allhead_bundle.tar > allhead_bundle.tar.sha256)
echo "bundle: $(wc -l < "$LIST") files + refs, $(du -h "$OUT/allhead_bundle.tar" | cut -f1)"
cat "$OUT/allhead_bundle.tar.sha256"
