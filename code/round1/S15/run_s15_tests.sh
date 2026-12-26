#!/usr/bin/env bash
# Round-1 plan step S15: run every CPU test of anchor_gate_r3 / fd_anchor_run_r3 under one or more
# Python interpreters (one per transformers version) and assemble results/e2e_r3/causality_tests.json.
#
#   bash code/round1/S15/run_s15_tests.sh RUN_DIR TAG=PYTHON [TAG=PYTHON ...]
#   e.g. bash code/round1/S15/run_s15_tests.sh /tmp/s15 tf513=python3 tf4576=/path/venv/bin/python3
#
# Per TAG it writes RUN_DIR/TAG/{gate_checks,fd_checks,caus,s68_r3}.json and *.log:
#   tests_anchor_gate_r3.py (full, not --quick), tests_fd_anchor_run_r3.py (incl. the model-level prefix
#   test), tests_theory_identities.py --gate-module anchor_gate_r3 (S68's boundary group on r3), and the
#   unmodified r2 suites tests_anchor_gate.py / tests_fd_anchor_run.py as a regression.
# Then build_causality_tests.py writes RUN_DIR/causality_tests.json and RUN_DIR/test_summary.json
# (copy them to results/e2e_r3/ and results/round1/S15/ when publishing).  Threads: OMP_NUM_THREADS
# (default 4).  Exit status 0 only if every suite passed.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_DIR="${1:?RUN_DIR}"; shift
[ $# -ge 1 ] || { echo "need at least one TAG=PYTHON" >&2; exit 2; }
cd "$REPO"
# shellcheck disable=SC1091
source code/env.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RUN_DIR"
rc_all=0
tags=()
for spec in "$@"; do
  tag="${spec%%=*}"; py="${spec#*=}"; tags+=("$tag")
  d="$RUN_DIR/$tag"; mkdir -p "$d"
  "$py" -c "import torch, transformers; print(torch.__version__, transformers.__version__)" > "$d/versions.txt"
  "$py" code/anchor/tests_anchor_gate_r3.py --json "$d/gate_checks.json" > "$d/gate.log" 2>&1; r1=$?
  "$py" code/anchor/tests_fd_anchor_run_r3.py --causality-json "$d/caus.json" --json "$d/fd_checks.json" > "$d/fd.log" 2>&1; r2=$?
  "$py" code/anchor/tests_theory_identities.py --gate-module anchor_gate_r3 --out "$d/s68_r3.json" > "$d/s68_r3.log" 2>&1; r3=$?
  "$py" code/anchor/tests_anchor_gate.py > "$d/r2_tests_anchor_gate.log" 2>&1; r4=$?
  "$py" code/anchor/tests_fd_anchor_run.py > "$d/r2_tests_fd_anchor_run.log" 2>&1; r5=$?
  echo "$tag $(cat "$d/versions.txt"): gate_r3=$r1 fd_r3=$r2 s68_r3=$r3 r2_gate=$r4 r2_fd=$r5" | tee -a "$RUN_DIR/rc.txt"
  for r in $r1 $r2 $r3 $r4 $r5; do [ "$r" = 0 ] || rc_all=1; done
done
IFS=, ; tag_list="${tags[*]}"; unset IFS
python3 code/round1/S15/build_causality_tests.py --run-dir "$RUN_DIR" --tags "$tag_list" \
    --out "$RUN_DIR/causality_tests.json" --summary "$RUN_DIR/test_summary.json" > "$RUN_DIR/build.log" 2>&1 || rc_all=1
echo "rc_all=$rc_all" | tee -a "$RUN_DIR/rc.txt"
exit $rc_all
