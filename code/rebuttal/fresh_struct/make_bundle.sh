#!/usr/bin/env bash
# fresh_struct upload bundle (runs on THIS server, read-only on iclr.rank; writes only under results/rebuttal/bundle).
#
#   bash code/rebuttal/fresh_struct/make_bundle.sh [OUT_DIR]      (default results/rebuttal/bundle)
#
# -> OUT_DIR/fs_bundle.tar      repo-relative layout, unpacked on the pod into $VOL/fs/repo
#    OUT_DIR/BUNDLE.sha256      sha256 of every file in the tar (also inside the tar); `sha256sum -c` on the pod
#    OUT_DIR/BUNDLE_INFO.json   what is inside (optional parts: Set B wl dirs, offline analyzers), sizes, sources
#    OUT_DIR/fs_bundle.tar.sha256
# Contents
#   from this workspace (S):  code/anchor, code/main_campaign/{code,commands}, code/round1/{S22,S28}, code/round2/T6,
#                             code/rebuttal/fresh_struct, code/rebuttal/offline (if present), code/env.sh,
#                             data/wl_fresh/{fd_llama3b,fd_qwen8b,fd_mistral7b}_16k_fresh + MANIFEST.json + SHA256SUMS,
#                             data/wl_rebuttal/setb/fd_*_16k_setb (if present)
#   from iclr.rank (R, read): code/runpod/e2e_setup.sh, code/round1/S19/pod_setup.sh (reference),
#                             data/geometry_compact.npz, data/wl/fd_{llama3b,qwen8b}_16k (control re-capture),
#                             data/captures/{llama,qwen}/{capture_plan.json, niah_4.*} (control + gate captures)
#   generated:                gate_ref/<analyzer>/<model>.jsonl  (pod_driver --stage refs on the archived results)
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
R="$S/iclr.rank"
OUT="${1:-$S/results/rebuttal/bundle}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
case "$OUT" in "$R"*) echo "refusing to write into iclr.rank" >&2; exit 2;; esac
STAGE="$OUT/stage"
mkdir -p "$STAGE"
export PYTHONDONTWRITEBYTECODE=1
cd "$S"

# 1. gate reference rows (archived per-window rows of niah_4), generated into the staging dir
python3 code/rebuttal/fresh_struct/pod_driver.py --repo "$S" --root "$STAGE" --stage refs --local > "$OUT/refs.log" 2>&1 \
    || { echo "refs stage failed (see $OUT/refs.log)" >&2; exit 1; }

# 2. file lists (relative paths)
LS="$OUT/list_S.txt"; LR="$OUT/list_R.txt"; LG="$OUT/list_G.txt"
{
    find code/anchor -maxdepth 1 -type f -name '*.py'
    find code/anchor/frozen_r2 -type f 2>/dev/null || true
    find code/main_campaign/code code/main_campaign/commands -type f
    find code/round1/S22 code/round1/S28 code/round2/T6 -maxdepth 1 -type f \( -name '*.py' -o -name '*.sh' -o -name '*.json' \)
    find code/rebuttal/fresh_struct -type f ! -name '*.pyc' ! -path '*/__pycache__/*'
    [ -d code/rebuttal/offline ] && find code/rebuttal/offline -type f \( -name '*.py' -o -name '*.sh' -o -name 'README.md' \) ! -path '*/__pycache__/*'
    echo code/env.sh
    for run in fd_llama3b_16k_fresh fd_qwen8b_16k_fresh fd_mistral7b_16k_fresh; do find "data/wl_fresh/$run" -type f; done
    echo data/wl_fresh/MANIFEST.json
    echo data/wl_fresh/SHA256SUMS
    for run in fd_llama3b_16k_setb fd_qwen8b_16k_setb fd_mistral7b_16k_setb; do
        [ -d "data/wl_rebuttal/setb/$run" ] && find "data/wl_rebuttal/setb/$run" -type f
    done
    for f in MANIFEST.json SHA256SUMS VERIFY.json; do [ -f "data/wl_rebuttal/setb/$f" ] && echo "data/wl_rebuttal/setb/$f"; done
    true
} | sort -u > "$LS"
(
    cd "$R"
    echo code/runpod/e2e_setup.sh
    echo code/round1/S19/pod_setup.sh
    echo data/geometry_compact.npz
    find data/wl/fd_llama3b_16k data/wl/fd_qwen8b_16k -type f
    for m in llama qwen; do
        echo "data/captures/$m/capture_plan.json"
        find "data/captures/$m" -maxdepth 1 -type f -name 'niah_4.*'
    done
) | sort -u > "$LR"
(cd "$STAGE" && find gate_ref -type f | sort) > "$LG"

# no symlinks anywhere (the capturer and the loaders refuse them)
for spec in "$S:$LS" "$R:$LR" "$STAGE:$LG"; do
    base="${spec%%:*}"; list="${spec#*:}"
    while read -r f; do
        [ -L "$base/$f" ] && { echo "symlink in bundle: $base/$f" >&2; exit 1; }
        [ -f "$base/$f" ] || { echo "missing: $base/$f" >&2; exit 1; }
    done < "$list"
done
# no path may come from two sources
dups=$(cat "$LS" "$LR" "$LG" | sort | uniq -d | head -5)
[ -z "$dups" ] || { echo "duplicate paths: $dups" >&2; exit 1; }

# 3. checksums of the sources (verified again on the pod after unpacking)
: > "$OUT/BUNDLE.sha256"
(cd "$S" && xargs -a "$LS" -d '\n' sha256sum) >> "$OUT/BUNDLE.sha256"
(cd "$R" && xargs -a "$LR" -d '\n' sha256sum) >> "$OUT/BUNDLE.sha256"
(cd "$STAGE" && xargs -a "$LG" -d '\n' sha256sum) >> "$OUT/BUNDLE.sha256"

# 4. info
python3 - "$S" "$R" "$OUT" <<'PY'
import hashlib, json, os, sys, time
S, R, OUT = sys.argv[1:4]
def count(list_file, base):
    files = [l.strip() for l in open(list_file) if l.strip()]
    return dict(files=len(files), bytes=sum(os.path.getsize(os.path.join(base, f)) for f in files))
info = dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            from_workspace=count(f"{OUT}/list_S.txt", S), from_iclr_rank=count(f"{OUT}/list_R.txt", R),
            generated=count(f"{OUT}/list_G.txt", f"{OUT}/stage"),
            optional=dict(setb=[r for r in ("fd_llama3b_16k_setb", "fd_qwen8b_16k_setb", "fd_mistral7b_16k_setb")
                                 if os.path.isdir(f"{S}/data/wl_rebuttal/setb/{r}")],
                          offline_analyzers=sorted(f for f in os.listdir(f"{S}/code/rebuttal/offline") if f.endswith(".py"))
                          if os.path.isdir(f"{S}/code/rebuttal/offline") else []),
            key_sha256={p: hashlib.sha256(open(os.path.join(S, p), "rb").read()).hexdigest() for p in (
                "code/rebuttal/fresh_struct/pipeline.json", "code/rebuttal/fresh_struct/prereg.json",
                "code/rebuttal/fresh_struct/pod_driver.py", "code/rebuttal/fresh_struct/runpod_capture_r3m.py",
                "code/rebuttal/fresh_struct/fit_geometry_fresh.py") if os.path.exists(os.path.join(S, p))})
json.dump(info, open(f"{OUT}/BUNDLE_INFO.json", "w"), indent=1)
print(json.dumps(info["optional"]), info["from_workspace"], info["from_iclr_rank"], info["generated"])
PY
cp "$OUT/BUNDLE.sha256" "$OUT/BUNDLE_INFO.json" "$STAGE/"

# 5. tar (plain, numeric owner 0); three sources appended into one archive
TAR="$OUT/fs_bundle.tar"
TMP="$TAR.tmp"
tar --owner=0 --group=0 --numeric-owner -cf "$TMP" -C "$S" -T "$LS"
tar --owner=0 --group=0 --numeric-owner -rf "$TMP" -C "$R" -T "$LR"
tar --owner=0 --group=0 --numeric-owner -rf "$TMP" -C "$STAGE" -T "$LG" BUNDLE.sha256 BUNDLE_INFO.json
n_tar=$(tar -tf "$TMP" | wc -l)
n_exp=$(( $(wc -l < "$LS") + $(wc -l < "$LR") + $(wc -l < "$LG") + 2 ))
[ "$n_tar" -eq "$n_exp" ] || { echo "tar has $n_tar members, expected $n_exp" >&2; exit 1; }
mv "$TMP" "$TAR"
(cd "$OUT" && sha256sum fs_bundle.tar > fs_bundle.tar.sha256)
echo "bundle: $n_tar files, $(du -h "$TAR" | cut -f1), sha256 $(cut -c1-16 "$OUT/fs_bundle.tar.sha256")..."
