# Sourced by run_*.sh: environment and output-path guard for the offline rebuttal sweeps.
# Refuses an output directory inside the archived workspace, inside the captures root, or inside the submission
# workspace's results/ outside results/rebuttal/offline (archived result folders), and refuses to append to an
# existing summary unless RESUME=1.
set -euo pipefail
OFFLINE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$(cd "$OFFLINE/../../.." && pwd)"
R=<archive>
# shellcheck disable=SC1091
source "$S/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NVIDIA_TF32_OVERRIDE=0
WORKERS="${WORKERS:-6}"
DEVICE="${DEVICE:-cpu}"
NICE="${NICE:-nice -n 10}"

guard_out() {   # guard_out OUT CAPTURES  (all paths compared after resolving symlinks:
                #  <archive> is a symlink to $S/iclr.rank)
    local out cap rr ss
    out="$(realpath -m "$1")"; cap="$(realpath -m "$2")"; rr="$(realpath -m "$R")"; ss="$(realpath -m "$S")"
    case "$out/" in
        "$rr"/*|"$R"/*|"$ss/iclr.rank"/*) echo "refusing OUT=$out: inside the archived workspace $R" >&2; exit 2 ;;
        "$cap"/*) echo "refusing OUT=$out: inside the captures root" >&2; exit 2 ;;
    esac
    case "$out/" in
        "$ss/results/rebuttal/offline/"*) ;;
        "$ss/results/"*|"$ss/code/"*|"$ss/data/"*|"$ss/tex/"*|"$ss/archive/"*) echo "refusing OUT=$out: inside archived folders of $S" >&2; exit 2 ;;
    esac
    if [ "${RESUME:-0}" != 1 ] && ls "$out"/*/summary.jsonl >/dev/null 2>&1; then
        echo "refusing OUT=$out: summary.jsonl exists (set RESUME=1 to resume)" >&2; exit 2
    fi
    if [ "$DEVICE" = cpu ] && [ "$WORKERS" -gt 6 ]; then
        echo "WORKERS=$WORKERS > 6 on the shared host" >&2; exit 2
    fi
}

resume_flag() { [ "${RESUME:-0}" = 1 ] && echo --resume || true; }
