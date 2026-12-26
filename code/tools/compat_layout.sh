#!/usr/bin/env bash
# compat_layout.sh - build a symlink tree that mimics the ORIGINAL research-repo layout
# (the one the archival scripts were written in) on top of this repository, so that
# cwd-relative scripts run UNCHANGED:
#
#   code/anchor/b0_check_local.py   (sys.path 'claude.private/code', captures under
#                                    results/runpod_20260908/.../data/auxiliary/captures,
#                                    results/structure_campaign_20260910/h2/arrays,
#                                    claude.private/results/geometry_compact.npz)
#   code/anchor/diag/a2_extract.py  (ARRAYS = results/structure_campaign_20260910/h2/arrays)
#   code/anchor/diag/a2_analyze.py  (same ARRAYS, for the tail-trace pass)
#
# Usage:
#   code/tools/compat_layout.sh TREE                 # build (or refresh) the tree, print it
#   code/tools/compat_layout.sh TREE -- CMD [ARG...] # build, then run CMD with cwd=TREE and
#                                                    # PYTHONDONTWRITEBYTECODE=1
# Examples (from the repository root; TREE may be any path outside the repository):
#   code/tools/compat_layout.sh /tmp/compat -- python3 claude.private/code/b0_check_local.py
#   code/tools/compat_layout.sh /tmp/compat -- python3 claude.private/code/diag/a2_analyze.py \
#       --rows claude.private/results/diag/A2_rows.npz --out /tmp/out/A2_decomposition.json
#
# TREE must be outside this repository. It contains only symlinks (plus a marker file),
# so it costs no disk. The links point INTO the repository: anything a script writes
# through them lands in the repository, so always send outputs (--out etc.) to a path
# outside TREE. The -- form sets PYTHONDONTWRITEBYTECODE=1 so that importing through
# claude.private/code does not create __pycache__ inside code/anchor.
#
# Tree layout (link -> repository path):
#   claude.private/code                     -> code/anchor
#   claude.private/runpod                   -> code/runpod
#   claude.private/notes                    -> docs/research_notes
#   claude.private/results/<entry>          -> results/<entry>   (one link per entry)
#   claude.private/results/geometry_compact.npz -> data/geometry_compact.npz
#   claude.private/results/e2e              -> results/context/e2e_round1
#   code                                    -> code/main_campaign/code
#   commands                                -> code/main_campaign/commands
#   data/runpod_20260908                    -> data/sources
#   results/structure_campaign_20260910     -> data/structure_campaign_20260910
#   results/runpod_20260908/.../<snapshot>/data/auxiliary/captures -> data/captures
#   results/runpod_20260908/.../<snapshot>/data/{full,prepared}/exp/wl -> data/wl
# Because anchor_gate.py / fd_anchor_run.py resolve "<their dir>/../../code" without
# resolving symlinks, running them as claude.private/code/*.py inside TREE also finds
# the main-campaign fulldepth*.py through the "code" link.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
SNAP="results/runpod_20260908/full_recovery/pods/m0yhkkqf8y3o49/snapshots/d2e324da19464c37a5f26ac09e5d3e99"
MARKER=".compat_layout_of_iclr_rank"

usage() { sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
[ $# -ge 1 ] || usage
case "$1" in -h|--help) usage ;; esac
TREE_ARG="$1"; shift

# Check the location BEFORE creating anything (realpath -m resolves without creating).
TREE="$(realpath -m "$TREE_ARG")"
case "$TREE/" in
  "$REPO"/*) echo "compat_layout: TREE must be outside the repository ($REPO)" >&2; exit 2 ;;
esac
mkdir -p "$TREE"
if [ -n "$(ls -A "$TREE")" ] && [ ! -e "$TREE/$MARKER" ]; then
  echo "compat_layout: $TREE is not empty and was not created by this tool; refusing" >&2
  exit 2
fi
echo "$REPO" > "$TREE/$MARKER"

# link TREE_RELATIVE_PATH REPO_RELATIVE_TARGET
link() {
  local dst="$TREE/$1" src="$REPO/$2"
  [ -e "$src" ] || { echo "compat_layout: missing target $2" >&2; exit 1; }
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] && [ ! -L "$dst" ]; then
    echo "compat_layout: $dst exists and is not a symlink; refusing" >&2; exit 1
  fi
  ln -sfn "$src" "$dst"
}

link claude.private/code      code/anchor
link claude.private/runpod    code/runpod
link claude.private/notes     docs/research_notes
mkdir -p "$TREE/claude.private/results"
for entry in "$REPO"/results/*; do
  link "claude.private/results/$(basename "$entry")" "results/$(basename "$entry")"
done
link claude.private/results/geometry_compact.npz data/geometry_compact.npz
link claude.private/results/e2e                  results/context/e2e_round1
# (no link for claude.private/results/b3: b3_predictor.py writes there by default and would
#  overwrite the archived results/context/b3 through the link)
link code                                        code/main_campaign/code
link commands                                    code/main_campaign/commands
link data/runpod_20260908                        data/sources
link results/structure_campaign_20260910         data/structure_campaign_20260910
link "$SNAP/data/auxiliary/captures"             data/captures
link "$SNAP/data/full/exp/wl"                    data/wl
link "$SNAP/data/prepared/exp/wl"                data/wl

if [ $# -eq 0 ]; then
  echo "compat tree ready: $TREE  (links into $REPO)"
  (cd "$TREE" && find . -type l | sort | while read -r l; do
     printf '  %-60s -> %s\n' "${l#./}" "$(readlink "$l" | sed "s|^$REPO/||")"; done)
  exit 0
fi
[ "$1" = "--" ] || { echo "compat_layout: expected '--' before the command" >&2; exit 2; }
shift
[ $# -ge 1 ] || { echo "compat_layout: no command after --" >&2; exit 2; }
cd "$TREE"
export PYTHONDONTWRITEBYTECODE=1
exec "$@"
