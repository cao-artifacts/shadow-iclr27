#!/bin/bash
# Round-1 plan step S33: the r3 CPU test suites on the pod's software stack (transformers 4.57.6), run in
# parallel with the GPU work (CPU only, 4 threads).  Output in s33/regress/cpu_*.{log,json}, rc in rc.txt.
set -uo pipefail
S=/runpod-volume/iclr_rank/s33
export PATH=/workspace/envs/compress/bin:$PATH HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$S/regress" "$S/logs"
cd /runpod-volume/h2e2e/code
python tests_anchor_gate_r3.py --quick --json "$S/regress/cpu_gate_r3.json" > "$S/regress/cpu_gate_r3.log" 2>&1
echo "EXIT cpu tests_anchor_gate_r3 $?" >> "$S/regress/rc.txt"
python tests_fd_anchor_run_r3.py --json "$S/regress/cpu_fd_r3.json" > "$S/regress/cpu_fd_r3.log" 2>&1
echo "EXIT cpu tests_fd_anchor_run_r3 $?" >> "$S/regress/rc.txt"
python prefix_invariance_real.py --tiny --out "$S/regress/cpu_prefix_tiny.json" > "$S/regress/cpu_prefix_tiny.log" 2>&1
echo "EXIT cpu prefix_invariance_real_tiny $?" >> "$S/regress/rc.txt"
touch "$S/logs/cpu_tests.done"
