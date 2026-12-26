# Source this file (bash):   source code/env.sh
#
# Makes the verbatim-copied code importable from the repository layout without
# editing any copied file:
#   - code/anchor                 (anchor-gate research code: h2lab, b*_*, anchor_gate, fd_anchor_*)
#   - code/main_campaign/code     (upstream fulldepth*, capture, runpod_*, structure_*)
# anchor_gate.py imports `fulldepth` after inserting <its dir>/../../code (= code/),
# which does not contain fulldepth.py; the import then resolves through PYTHONPATH.
# fd_anchor_run.py (and tests_fd_anchor_run.py) locate fulldepth.py via FD_CODE_DIR.
# PYTHONDONTWRITEBYTECODE keeps __pycache__ directories out of the repository.

if [ -z "${BASH_VERSION:-}" ]; then
    echo "code/env.sh: please source this file from bash" >&2
    return 1 2>/dev/null || exit 1
fi

_iclr_rank_env_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ICLR_RANK_ROOT="$(cd "${_iclr_rank_env_dir}/.." && pwd)"
export ICLR_RANK_ROOT

_iclr_rank_pp="${ICLR_RANK_ROOT}/code/anchor:${ICLR_RANK_ROOT}/code/main_campaign/code"
case ":${PYTHONPATH:-}:" in
    *":${_iclr_rank_pp}:"*) ;;                      # already sourced: keep as is
    "::") export PYTHONPATH="${_iclr_rank_pp}" ;;
    *) export PYTHONPATH="${_iclr_rank_pp}:${PYTHONPATH}" ;;
esac

export FD_CODE_DIR="${ICLR_RANK_ROOT}/code/main_campaign/code"
export PYTHONDONTWRITEBYTECODE=1

unset _iclr_rank_env_dir _iclr_rank_pp
