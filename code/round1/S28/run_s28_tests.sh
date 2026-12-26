#!/usr/bin/env bash
# Round-1 plan step S28: run the CPU tests of runpod_capture_r3 / capture_io / s28_pod_check under one or
# more Python interpreters (one per transformers version) and collect one JSON per interpreter.
#
#   bash code/round1/S28/run_s28_tests.sh RUN_DIR TAG=PYTHON [TAG=PYTHON ...]
#   e.g. bash code/round1/S28/run_s28_tests.sh /tmp/s28 tf513=python3 tf4576=/path/venv_tf4576/bin/python3
#
# Per TAG: RUN_DIR/TAG/{versions.txt,tests.json,tests.log,archived_suite.log}.  tests_runpod_capture_r3.py
# contains the archived suite (run against the extended module); the unmodified archived
# tests_runpod_capture.py is also run as-is (regression of the archive itself).  Exit 0 only if all pass.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUN_DIR="${1:?RUN_DIR}"; shift
mkdir -p "$RUN_DIR" && RUN_DIR="$(cd "$RUN_DIR" && pwd)"
[ $# -ge 1 ] || { echo "need at least one TAG=PYTHON" >&2; exit 2; }
cd "$REPO"
# shellcheck disable=SC1091
source code/env.sh
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$RUN_DIR/tmp"
export TMPDIR="$RUN_DIR/tmp"
rc_all=0
for spec in "$@"; do
  tag="${spec%%=*}"; py="${spec#*=}"
  d="$RUN_DIR/$tag"; mkdir -p "$d"
  "$py" -c "import torch, transformers; print(torch.__version__, transformers.__version__)" > "$d/versions.txt"
  "$py" code/round1/S28/tests_runpod_capture_r3.py --json "$d/tests.json" > "$d/tests.log" 2>&1; r1=$?
  (cd code/main_campaign/code && "$py" tests_runpod_capture.py) > "$d/archived_suite.log" 2>&1; r2=$?
  echo "$tag $(cat "$d/versions.txt"): s28_tests=$r1 archived_tests_runpod_capture=$r2" | tee -a "$RUN_DIR/rc.txt"
  for r in $r1 $r2; do [ "$r" = 0 ] || rc_all=1; done
done
echo "rc_all=$rc_all" | tee -a "$RUN_DIR/rc.txt"
exit $rc_all
