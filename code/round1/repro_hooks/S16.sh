#!/usr/bin/env bash
# S16 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# Checks the frozen long-context inputs data/wl/fd_{llama3b_{4k,8k,32k,64k,128k},qwen8b_{4k,8k,32k}}:
#   1. every file matches results/round1/S16/data_wl_sha256.txt and no directory has extra files;
#   2. `build_longctx_wl.py check` (validate_manifest, read_model_manifest, lengths == seq_len,
#      seq_len + 32 <= max_position_embeddings, every item scored correct on its gold answer, filler /
#      builder / tokenizer identity equal to the 16K inputs) passes on every run, and its manifest
#      hashes and sizes equal the archived report results/round1/S16/check_data_wl.json.
# No rebuild (that needs the pinned tokenizer venv and network); see code/tools/README.md.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S16"
ref="$RES/round1/S16"
mkdir -p "$o/tmp"
runs="fd_llama3b_4k fd_llama3b_8k fd_llama3b_32k fd_llama3b_64k fd_llama3b_128k fd_qwen8b_4k fd_qwen8b_8k fd_qwen8b_32k"
missing=0
for r in $runs; do [ -d "$REPO/data/wl/$r" ] || missing=$((missing + 1)); done
if [ "$missing" -eq 8 ]; then echo "S16 long-context inputs not present -> SKIP"; exit 0; fi
rc=0
if (cd "$REPO/data/wl" && sha256sum -c --quiet "$ref/data_wl_sha256.txt"); then
  echo "S16 sha256 of $(wc -l < "$ref/data_wl_sha256.txt") files -> PASS"
else
  echo "S16 sha256 list -> FAIL"; rc=1
fi
(cd "$REPO/data/wl" && for r in $runs; do find "$r" -type f; done | sort) > "$o/files_now.txt"
awk '{print $2}' "$ref/data_wl_sha256.txt" | sort > "$o/files_ref.txt"
if cmp -s "$o/files_now.txt" "$o/files_ref.txt"; then echo "S16 file set exact -> PASS"; else echo "S16 file set differs -> FAIL"; rc=1; fi
TMPDIR="$o/tmp" python3 "$REPO/code/tools/build_longctx_wl.py" check --wl-root "$REPO/data/wl" \
  --report "$o/check_data_wl.json" > "$o/check.log" 2>&1 || { echo "S16 check -> FAIL (see $o/check.log)"; rc=1; }
python3 - "$o/check_data_wl.json" "$ref/check_data_wl.json" <<'EOF' || rc=1
import json, sys
new, ref = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("verdict", "workload_manifest_sha256", "meta_sha256", "bytes_apparent", "files", "question_start_range")
bad = [(run, k) for run in ref["runs"] for k in keys
       if new["runs"].get(run, {}).get(k) != ref["runs"][run].get(k)]
ok = new.get("verdict") == "PASS" and not bad and set(new["runs"]) == set(ref["runs"])
print(f"S16 check report vs archived ({len(ref['runs'])} runs) -> {'PASS' if ok else 'FAIL ' + str(bad[:5])}")
sys.exit(0 if ok else 1)
EOF
rm -rf "$o/tmp"
exit $rc
