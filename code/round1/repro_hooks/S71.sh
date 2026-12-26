#!/usr/bin/env bash
# S71 hook for code/tools/reproduce_cpu.sh (CPU only; env REPO, RES, OUT, T; writes only under $OUT/S71).
#   (1) input variants: every data/wl/fd_llama3b_16k_off{0,25}/*.npy matches its workload_manifest.json, and the
#       manifests match the S71 binding (results/e2e_r3_offset/PLAN.json); if the pinned Llama tokenizer snapshot
#       is found (env S71_TOKENIZER, or the HF cache), the builder rebuilds both variants in memory
#       (--check-only) and must reproduce them byte for byte; otherwise this sub-check is reported as SKIP;
#   (2) the 17c binding: prereg_stamp.py check --step S71 on the binding and the ledger;
#   (3) on-pod regression: compare_regress.py on the archived regression units reproduces regress_compare.json;
#   (4) main analysis: analyze_s71.py on the archived units reproduces s71_analysis.json and structure_checks.json
#       byte for byte (the registered bootstrap is deterministic).
# ~1 min.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S71"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
rc=0
python3 - "$REPO" <<'EOF' > "$dst/variants.log" 2>&1 || { echo "S71: variant sha check FAIL"; rc=1; }
import hashlib, json, os, sys
repo = sys.argv[1]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
bind = json.load(open(os.path.join(repo, "results/e2e_r3_offset/PLAN.json")))["binding"]["sha256"]
bad = []
for r in (0, 25):
    d = os.path.join(repo, "data/wl", f"fd_llama3b_16k_off{r}")
    for f, h in json.load(open(os.path.join(d, "workload_manifest.json")))["files"].items():
        if sha(os.path.join(d, f)) != h:
            bad.append(f"off{r}/{f}")
    for k in ("meta.json", "variant_manifest.json", "workload_manifest.json"):
        if sha(os.path.join(d, k)) != bind[f"off{r}/{k}"]["sha256"]:
            bad.append(f"off{r}/{k} != binding")
for k in ("build_offset_variants.py", "addendum_17c_S71"):
    if sha(os.path.join(repo, bind[k]["path"])) != bind[k]["sha256"]:
        bad.append(f"{k} != binding")
print("bad", bad)
sys.exit(1 if bad else 0)
EOF
TOK="${S71_TOKENIZER:-}"
if [ -z "$TOK" ]; then
    for c in "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--unsloth--Llama-3.2-3B/snapshots/d4446454d87d51aa42e1fb174f25acc5f8762331" \
             /tmp/claude-1000/*/*/scratchpad/exec/S16/hf/hub/models--unsloth--Llama-3.2-3B/snapshots/d4446454d87d51aa42e1fb174f25acc5f8762331; do
        [ -f "$c/tokenizer.json" ] && { TOK="$c"; break; }
    done
fi
if [ -n "$TOK" ]; then
    python3 code/tools/build_offset_variants.py --run fd_llama3b_16k --targets 0,25 --tokenizer "$TOK" --check-only \
        > "$dst/builder_check.log" 2>&1 || { echo "S71: builder --check-only FAIL"; rc=1; }
    bstat="builder rebuild identical"
else
    bstat="builder rebuild SKIP (tokenizer snapshot not found; set S71_TOKENIZER)"
fi
python3 code/round1/S18/prereg_stamp.py check --step S71 --json results/e2e_r3_offset/PLAN.json \
    --json code/runpod/ledger_r3_S71.json > "$dst/stamp.log" 2>&1 || { echo "S71: prereg stamp check FAIL"; rc=1; }
python3 code/round1/S71/compare_regress.py --regress "$RES/round1/S71/regress/out/fd_llama3b_16k" \
    --out "$dst/regress_compare.json" > "$dst/regress.log" 2>&1 || rc=1
python3 code/round1/S71/analyze_s71.py --out-dir "$dst/analysis" --offset-root "$RES/e2e_r3_offset" \
    --no-write-offset-root > "$dst/analysis.log" 2>&1 || { echo "S71: analysis FAIL"; rc=1; }
python3 - "$dst" "$RES" "$bstat" <<'EOF' || rc=1
import os, sys
dst, res, bstat = sys.argv[1:4]
bad = []
for new, old in (("regress_compare.json", "round1/S71/regress_compare.json"),
                 ("analysis/s71_analysis.json", "round1/S71/s71_analysis.json"),
                 ("analysis/structure_checks.json", "round1/S71/structure_checks.json")):
    a, b = os.path.join(dst, new), os.path.join(res, old)
    if not os.path.exists(a) or open(a, "rb").read() != open(b, "rb").read():
        bad.append(f"{new} differs from {old}")
if bad:
    print("S71: FAIL", bad)
    sys.exit(1)
print(f"S71: variants match manifests and binding; {bstat}; 17c stamp PASS; regression compare, s71_analysis.json "
      "and structure_checks.json byte-identical -> PASS")
EOF
exit $rc
