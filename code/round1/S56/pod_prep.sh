#!/bin/bash
# Round-1 plan step S56: prepare a pod (runs ON THE POD after the S56 bundle is unpacked to /runpod-volume/s56).
#   bash /runpod-volume/s56/code/round1/S56/pod_prep.sh [mistral|llama31|none]
# 1. Requires the S19 environment (/workspace/.setup_done, venv /workspace/envs/compress, weights of the two
#    development models under /runpod-volume/hf); if missing, runs the S19 pod_setup.sh from the bundle.
# 2. Flattened code dir /runpod-volume/s56/code_flat = code/anchor/*.py + code/main_campaign/code/*.py +
#    code/fresh/fresh_tasks.py + code/round1/S56/*.py (sha256 list in code_flat.sha256).
# 3. Downloads the pinned new-model snapshot (only config, generation config, index, the sharded safetensors and
#    the tokenizer files; never consolidated.safetensors) into HF_HOME=/workspace/hf and checks the config and
#    tokenizer files against the data/wl_fresh model manifest (sha256).
set -euo pipefail
S=/runpod-volume/s56
WHICH=${1:-mistral}
ENVPY=/workspace/envs/compress/bin/python
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false
[ -f /etc/rp_environment ] && source /etc/rp_environment || true
mkdir -p "$S/logs"
if [ ! -f /workspace/.setup_done ] || [ ! -x "$ENVPY" ]; then
    echo "S19 environment missing: running pod_setup.sh"
    mkdir -p /runpod-volume/iclr_rank
    tar --no-same-owner -xf "$S/s19_bundle.tar" -C /runpod-volume/iclr_rank
    bash /runpod-volume/iclr_rank/code/round1/S19/pod_setup.sh
fi
F=$S/code_flat
mkdir -p "$F"
# Some pool pods carry a system-wide `kernels` package (0.17.1, /usr/local/lib/python3.12/dist-packages, visible through
# the venv's system site-packages) that is incompatible with huggingface-hub 0.36.2: importing it raises a
# StrictDataclassFieldValidationError, which transformers' hub_kernels does not catch (it only catches ImportError).
# The S56 processes put this stub first on PYTHONPATH: `import kernels` raises ImportError and transformers falls back
# to _kernels_available = False (hub kernels are never used here: attention is sdpa or the anchor gate).
mkdir -p "$S/nokernels/kernels"
echo 'raise ImportError("kernels disabled for the S56 runs (incompatible system package on some pool pods)")' > "$S/nokernels/kernels/__init__.py"
cp -p "$S"/code/anchor/*.py "$S"/code/main_campaign/code/*.py "$S"/code/fresh/fresh_tasks.py "$S"/code/round1/S56/*.py "$F"/
(cd "$F" && sha256sum *.py > ../code_flat.sha256)
if [ "$WHICH" != none ]; then
    case "$WHICH" in
        mistral) RUN=fd_mistral7b_16k_fresh ;;
        llama31) RUN=fd_llama31_8b_16k_fresh ;;
        *) echo "unknown model $WHICH"; exit 2 ;;
    esac
    "$ENVPY" - "$S/model_manifests/$RUN.json" "$S/logs/download_$WHICH.json" <<'PY'
import hashlib, json, os, sys, time
from huggingface_hub import snapshot_download
man = json.load(open(sys.argv[1]))
t0 = time.time()
pats = ["config.json", "generation_config.json", "model.safetensors.index.json", "model-*.safetensors",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]
path = snapshot_download(man["model"], revision=man["model_revision"], allow_patterns=pats,
                         token=os.environ.get("HF_TOKEN") or None)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
checks, ok = {}, True
for group in ("model_files_sha256", "tokenizer_files_sha256"):
    for fn, want in man.get(group, {}).items():
        p = os.path.join(path, fn)
        got = sha(p) if os.path.exists(p) else None
        checks[fn] = dict(want=want, got=got, ok=(got == want))
        ok &= got == want
idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))
shards = sorted(set(idx["weight_map"].values()))
missing = [s for s in shards if not os.path.exists(os.path.join(path, s))]
rep = dict(model=man["model"], revision=man["model_revision"], snapshot=path, file_checks=checks,
           shards=shards, missing_shards=missing,
           shard_bytes=sum(os.path.getsize(os.path.join(path, s)) for s in shards if s not in missing),
           ok=bool(ok and not missing), seconds=round(time.time() - t0, 1))
json.dump(rep, open(sys.argv[2], "w"), indent=1)
print("download", "OK" if rep["ok"] else "FAIL", rep["shard_bytes"], rep["seconds"])
sys.exit(0 if rep["ok"] else 1)
PY
fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv,noheader
echo "S56 PREP DONE"
