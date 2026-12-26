#!/bin/bash
# Round-1 plan step S34: prepare a pod that already carries the S19 environment (runs ON THE POD).
#   bash pod_prep.sh
# Expects the upload tar (code/round1/S34/make_upload.sh) unpacked in /runpod-volume/iclr_rank/s34/upload.
#  1. checks the S19 marker (/workspace/.setup_done: torch 2.13.0, transformers 4.57.6, hub 0.36.2, models_ok);
#  2. builds the flattened code dir /runpod-volume/iclr_rank/s34/code = the S19 round-2 dir
#     (/runpod-volume/h2e2e/code, files only) + the current r3 files (anchor_gate_r3.py, fd_anchor_run_r3.py,
#     S73 versions = the files S33 runs), and checks the sha256 of every file the runner uses against the
#     local repository (upload/code_sha256.txt);
#  3. builds the 40-input smoke base (S19 selection, 20 per model) for the pod regression and the
#     T-form sensitivity check (code/round1/S19/make_subset_base.py: symlinks, bytes unchanged);
#  4. writes s34/env.json (versions, GPU, driver, hostname, pod id).
set -euo pipefail
B=/runpod-volume/iclr_rank
S=$B/s34
U=$S/upload
PY=/workspace/envs/compress/bin/python
mkdir -p "$S/code" "$S/logs" "$S/out"
test -f /workspace/.setup_done || { echo "no S19 setup marker"; exit 2; }
"$PY" - <<'PY'
import json, torch, transformers, huggingface_hub
m = json.load(open('/workspace/.setup_done'))
ok = (torch.__version__.split('+')[0] == '2.13.0' and transformers.__version__ == '4.57.6'
      and huggingface_hub.__version__ == '0.36.2' and m.get('models_ok') is True)
print('S19 marker', torch.__version__, transformers.__version__, huggingface_hub.__version__, m.get('models_ok'))
raise SystemExit(0 if ok else 3)
PY
find /runpod-volume/h2e2e/code -maxdepth 1 -type f -exec cp -p {} "$S/code/" \;
cp -p "$U/code/anchor/anchor_gate_r3.py" "$U/code/anchor/fd_anchor_run_r3.py" "$S/code/"
(cd "$S/code" && sha256sum -c "$U/code_sha256.txt") | tee "$S/logs/code_sha.log"
"$PY" "$U/code/round1/S19/make_subset_base.py" --selection "$U/smoke_selection.json" \
    --src /runpod-volume/h2e2e/exp --base "$S/smoke_base" > "$S/logs/smoke_base.log" 2>&1
HF_HOME=/workspace/hf "$PY" - "$S/env.json" <<'PY'
import json, os, platform, socket, subprocess, sys, time
import numpy, torch, transformers, huggingface_hub
def smi(q):
    return subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader'],
                          capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
rep = dict(stage='S34 pod prep', written_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           hostname=socket.gethostname(), pod_id=os.environ.get('RUNPOD_POD_ID'),
           python=platform.python_version(), torch=torch.__version__, torch_cuda=torch.version.cuda,
           cudnn=torch.backends.cudnn.version(), transformers=transformers.__version__,
           huggingface_hub=huggingface_hub.__version__, numpy=numpy.__version__,
           gpu_torch=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           gpu_smi=smi('name,memory.total,driver_version'), driver=smi('driver_version')[:1],
           setup_marker=json.load(open('/workspace/.setup_done')))
open(sys.argv[1], 'w').write(json.dumps(rep, indent=1) + '\n')
print('env', rep['torch'], rep['transformers'], rep['gpu_torch'], rep['driver'])
PY
echo "PREP-OK $(date -u +%FT%TZ)"
