#!/bin/bash
# 单个四卡 pod：完整主网格→真实捕获→信息阶梯/前沿/真实方法审计。
set -euo pipefail
ROOT=${1:?需要整轮产物根目录}
SOURCE=${2:?需要冻结源码目录}
export HF_HOME=/runpod-volume/hf TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$ROOT/logs"
mkdir -p "$ROOT/full" "$ROOT/prepared"
# 回收目录禁止符号链接；用同一 SID 内的轻量进程转发停止哨兵。
propagate_stop() {
    while [ ! -f "$ROOT/STOP" ]; do sleep 2; done
    touch "$ROOT/full/STOP" "$ROOT/prepared/STOP"
}
propagate_stop &
STOP_PID=$!
trap 'kill "$STOP_PID" 2>/dev/null || true' EXIT
python3 - "$ROOT" <<'PY'
import json,os,pathlib,sys
r=pathlib.Path(sys.argv[1]); ident=json.loads((r/'.runpod_identity.json').read_text())
(r/'.runpod_worker.json').write_text(json.dumps(dict(ident,session_id=os.getsid(os.getppid())))+'\n')
(r/'bootstrap.json').write_text(json.dumps(dict(stage='bootstrap',pid=os.getppid()))+'\n')
PY
trap 'rc=$?; printf "{\"stage\":\"full_campaign_wrapper\",\"exit_code\":%s}\n" "$rc" > "$ROOT/FAILED"; exit "$rc"' ERR
bash "$SOURCE/commands/runpod_setup.sh" "$ROOT" > "$ROOT/logs/setup.log" 2>&1
touch "$ROOT/SETUP_READY"
while [ ! -f "$ROOT/START_CAMPAIGN" ]; do
    if [ -f "$ROOT/STOP" ]; then exit 0; fi
    sleep 5
done
export PATH=/runpod-volume/envs/compress/bin:$PATH
cd "$SOURCE"
python code/tests_fulldepth.py > "$ROOT/logs/cpu_gate.log" 2>&1
python code/tests_runpod_capture.py >> "$ROOT/logs/cpu_gate.log" 2>&1
bash commands/runpod_payload.sh --stage prepare --phase-root "$ROOT/prepared" \
    --books-dir /runpod-volume/compress/shared/books --wall-hours 0.5 > "$ROOT/logs/prepare.log" 2>&1
bash commands/runpod_payload.sh --stage full --phase-root "$ROOT/full" --prepared-root "$ROOT/prepared" \
    --gpus 0,1,2,3 --wall-hours 18.5 --unit-budget 600 > "$ROOT/logs/full.log" 2>&1
test -f "$ROOT/full/ALL_DONE"
# 辅助阶段失败须保留明确失败状态，但仍收尾回收GPU；不以替代数据填满清单。
if python code/runpod_auxiliary.py --root "$ROOT/auxiliary" --prepared-root "$ROOT/prepared" \
    --source "$SOURCE" --wall-hours 3 > "$ROOT/logs/auxiliary.log" 2>&1; then
    rc=0
else
    rc=$?
fi
printf '{"main_grid_complete":true,"auxiliary_exit_code":%s,"terminal":true}\n' "$rc" > "$ROOT/campaign_summary.json"
touch "$ROOT/CAMPAIGN_DONE"
