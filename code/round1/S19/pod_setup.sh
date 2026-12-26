#!/bin/bash
# Round-1 plan step S19: pinned environment for every GPU step that needs model weights.
#
# Runs ON THE POD after the bundle (make_bundle.sh) has been unpacked to /runpod-volume/iclr_rank.
#   bash /runpod-volume/iclr_rank/code/round1/S19/pod_setup.sh
#
# What it does
#   1. Weights live on the pod volume: /workspace/hf is made a symlink to /runpod-volume/hf, so the
#      archived code/runpod/e2e_setup.sh (unchanged; it hard-codes HF_HOME=/workspace/hf) downloads
#      the two pinned snapshots into /runpod-volume/hf.
#   2. Runs the archived e2e_setup.sh (venv /workspace/envs/compress; asserts torch 2.13.0 and
#      transformers 4.57.6; pins huggingface-hub 0.36.2; downloads
#      unsloth/Llama-3.2-3B@d4446454... and Qwen/Qwen3-8B-Base@49e3418f...).
#   3. Checks the downloaded config/tokenizer files against data/wl/<run>/model_manifest.json.
#   4. Rebuilds the flattened round-2 code dir /runpod-volume/h2e2e/code (the code_dir recorded in
#      every e2e_r2 unit) from code/anchor/*.py + code/main_campaign/code/*.py + predictor_e2e.json.
#   5. Writes versions (python, torch, CUDA, cuDNN, transformers, hub, numpy, driver, GPU) to
#      $PHASE_ROOT/env_versions.json and to the marker /workspace/.setup_done.
# Skips steps 1-3 when /workspace/.setup_done exists and the installed versions still match.
set -euo pipefail
B=/runpod-volume/iclr_rank
PHASE_ROOT=${1:-$B/setup}
MARK=/workspace/.setup_done
ENVPY=/workspace/envs/compress/bin/python
mkdir -p "$PHASE_ROOT"

need_setup=1
if [ -f "$MARK" ] && [ -x "$ENVPY" ]; then
    if "$ENVPY" - <<'PY'
import json, sys, torch, transformers, huggingface_hub
m = json.load(open('/workspace/.setup_done'))
ok = (torch.__version__.split('+')[0] == '2.13.0' and transformers.__version__ == '4.57.6'
      and huggingface_hub.__version__ == '0.36.2' and m.get('torch') == torch.__version__
      and m.get('transformers') == transformers.__version__ and m.get('models_ok') is True)
sys.exit(0 if ok else 1)
PY
    then need_setup=0; echo "S19 setup: marker present and versions match; skipping install/download"; fi
fi

if [ "$need_setup" = 1 ]; then
    mkdir -p /runpod-volume/hf
    if [ -e /workspace/hf ] && [ ! -L /workspace/hf ]; then
        mv /workspace/hf "/workspace/hf.before-s19-$(date +%s)"
    fi
    ln -sfn /runpod-volume/hf /workspace/hf
    bash "$B/code/runpod/e2e_setup.sh" "$PHASE_ROOT"
fi

# test-only dependency: tests_fd_anchor_run.py (test_stats) renders fd_anchor_stats' PNG, which needs
# matplotlib; e2e_setup.sh does not install it. Not imported by fd_anchor_run.py / anchor_gate*.py.
# numpy is pinned to the installed version so the runner's stack does not move.
if ! "$ENVPY" -c 'import matplotlib' 2>/dev/null; then
    NPV=$("$ENVPY" -c 'import numpy; print(numpy.__version__)')
    "$ENVPY" -m pip install --disable-pip-version-check -q matplotlib "numpy==$NPV"
fi

# flattened round-2 code dir (identical layout to the e2e_r2 pods)
mkdir -p /runpod-volume/h2e2e/code
cp -p "$B"/code/anchor/*.py "$B"/code/main_campaign/code/*.py /runpod-volume/h2e2e/code/
cp -p "$B"/results/predictor_e2e.json /runpod-volume/h2e2e/code/
mkdir -p /runpod-volume/h2e2e/exp
ln -sfn "$B/data/wl" /runpod-volume/h2e2e/exp/wl

HF_HOME=/workspace/hf "$ENVPY" - "$PHASE_ROOT" "$B" <<'PY'
import hashlib, json, os, platform, socket, subprocess, sys, time
import numpy, torch, transformers, huggingface_hub
from huggingface_hub import snapshot_download
root, B = sys.argv[1], sys.argv[2]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def smi(q):
    try:
        return subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception as e:  # noqa: BLE001
        return [f'error: {e}']

models = {}
ok_all = True
for run in ('fd_llama3b_16k', 'fd_qwen8b_16k'):
    man = json.load(open(os.path.join(B, 'data/wl', run, 'model_manifest.json')))
    name, rev = man['model'], man['model_revision']
    path = snapshot_download(name, revision=rev, local_files_only=True)
    checks = {}
    for group in ('model_files_sha256', 'tokenizer_files_sha256'):
        for fn, want in man.get(group, {}).items():
            p = os.path.join(path, fn)
            got = sha(p) if os.path.exists(p) else None
            checks[fn] = dict(want=want, got=got, ok=(got == want))
            ok_all &= (got == want)
    st = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.endswith('.safetensors')]
    models[run] = dict(model=name, revision=rev, snapshot=path, file_checks=checks,
                       safetensors=[os.path.basename(p) for p in st],
                       safetensors_bytes=sum(os.path.getsize(p) for p in st))
rep = dict(
    stage='S19 pod setup', written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    hostname=socket.gethostname(), python=platform.python_version(),
    torch=torch.__version__, torch_cuda=torch.version.cuda,
    cudnn=torch.backends.cudnn.version(), transformers=transformers.__version__,
    huggingface_hub=huggingface_hub.__version__, numpy=numpy.__version__,
    matplotlib_test_only=__import__('matplotlib').__version__,
    gpu_torch=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    gpu_smi=smi('name,memory.total,driver_version'), driver=smi('driver_version')[:1],
    image=os.environ.get('RUNPOD_IMAGE_NAME') or 'runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster (requested)',
    pod_id=os.environ.get('RUNPOD_POD_ID'), hf_home='/workspace/hf -> /runpod-volume/hf',
    venv='/workspace/envs/compress', models=models, models_ok=bool(ok_all))
assert rep['torch'].split('+')[0] == '2.13.0' and rep['transformers'] == '4.57.6', rep
assert ok_all, json.dumps(models, indent=1)
txt = json.dumps(rep, indent=1) + '\n'
open(os.path.join(root, 'env_versions.json'), 'w').write(txt)
open('/workspace/.setup_done', 'w').write(txt)
print('S19 setup OK', rep['torch'], rep['transformers'], rep['gpu_torch'], rep['driver'])
PY
