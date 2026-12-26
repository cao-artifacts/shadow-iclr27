#!/bin/bash
# 只在本轮新建的 RunPod 上安装独立环境，不改变共享服务器或其他项目。
set -euo pipefail
PHASE_ROOT=${1:?需要本轮产物根目录}
mkdir -p "$PHASE_ROOT" /runpod-volume/hf /runpod-volume/compress/shared/books
export HF_HOME=/runpod-volume/hf
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p /root/.cache
if [ ! -e /root/.cache/huggingface ]; then
    ln -s /runpod-volume/hf /root/.cache/huggingface
elif [ "$(readlink -f /root/.cache/huggingface)" != /runpod-volume/hf ]; then
    mv /root/.cache/huggingface "/root/.cache/huggingface.before-compress-$(date +%s)"
    ln -s /runpod-volume/hf /root/.cache/huggingface
fi
printf '%s\n' 'export HF_HOME=/runpod-volume/hf' 'export TOKENIZERS_PARALLELISM=false' \
    > /etc/profile.d/compress.sh
if ! command -v tmux >/dev/null || ! command -v rsync >/dev/null; then
    apt-get update -qq
    apt-get install -y -qq tmux rsync
fi
ENV=/runpod-volume/envs/compress
python -m venv --system-site-packages "$ENV"
"$ENV/bin/python" -m pip install --disable-pip-version-check \
    'transformers==4.57.6' 'huggingface-hub==0.36.2' 'numpy<3' scipy scikit-learn sentencepiece protobuf
"$ENV/bin/python" - "$PHASE_ROOT" <<'PY'
import json, os, pathlib, sys, torch, transformers
from huggingface_hub import snapshot_download
root = pathlib.Path(sys.argv[1])
assert torch.cuda.is_available(), '没有可用 CUDA，禁止静默改跑 CPU'
assert torch.__version__.split('+')[0] == '2.13.0', torch.__version__
assert transformers.__version__ == '4.57.6'
report = dict(stage='setup', gpu=torch.cuda.get_device_name(), torch=torch.__version__,
              transformers=transformers.__version__, models={})
models = {
    'unsloth/Llama-3.2-3B': 'd4446454d87d51aa42e1fb174f25acc5f8762331',
    'Qwen/Qwen3-8B-Base': '49e3418fbbbca6ecbdf9608b4d22e5a407081db4',
}
for model, revision in models.items():
    print(f'下载固定版本：{model}@{revision}', flush=True)
    path = snapshot_download(model, revision=revision,
                             allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'])
    report['models'][model] = dict(revision=revision, snapshot=path)
(root/'setup.json').write_text(json.dumps(report, indent=2)+'\n')
print('主环境和固定模型准备完成', flush=True)
PY
df -h / /runpod-volume
