#!/usr/bin/env bash
# make_supplement.sh - build the anonymized supplementary package OUTSIDE the repository,
# check it for identifying strings on a freshly extracted copy, and run the package's own
# CPU reproduction checks in that copy. Nothing inside the repository is modified.
# (Round-1 plan step S17; the logic lives in code/round1/S17/.)
#
# Usage:
#   code/tools/make_supplement.sh [--out DIR] [--version v0] [--with-geometry]
#                                 [--longbench DIR] [--no-repro]
#
#   --out DIR         output directory (default: a new mktemp dir); must be outside the repository
#   --version V       package version tag used in the zip name (default v0)
#   --with-geometry   also ship data/geometry_compact.npz (43 MB; no shipped step needs it)
#   --longbench DIR   directory with LongBench hotpotqa.jsonl/2wikimqa.jsonl: also run the online
#                     part of check_lb_ids.py in the extracted copy
#   --no-repro        skip reproduce_supplement.sh in the extracted copy
#
# Output in DIR:
#   supplement_<V>.zip        the package (deterministic: same inputs -> same bytes)
#   supplement/               the staged tree the zip was made from
#   SCRUB_MANIFEST.json       full scrub record: original/new sha256 and line-by-line diff of every
#                             changed file, removed keys of every unit JSON (NOT for shipping: the
#                             diff shows the scrubbed strings)
#   anonymity_check.json      result of code/round1/S17/check_supplement.py on the extracted zip
#   extracted/supplement/     the freshly extracted copy that was checked
#   repro/                    reproduce_supplement.sh output (SUMMARY.tsv, logs/)
# Exit status 0 if the build, the anonymity check and every reproduction step passed.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
S17="$REPO/code/round1/S17"
OUT=""; VERSION=v0; GEOM=""; LB=""; REPRO=1
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --with-geometry) GEOM="--with-geometry"; shift ;;
    --longbench) LB="$(realpath "$2")"; shift 2 ;;
    --no-repro) REPRO=0; shift ;;
    -h|--help) sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || OUT="$(mktemp -d "${TMPDIR:-/tmp}/supplement.XXXXXX")"
OUT="$(realpath -m "$OUT")"
case "$OUT/" in "$REPO"/*) echo "make_supplement: --out must be outside the repository ($REPO)" >&2; exit 2 ;; esac
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
RC=0
echo "== build ($VERSION) -> $OUT"
python3 "$S17/build_supplement.py" --out "$OUT" --version "$VERSION" $GEOM || RC=1
ZIP="$OUT/supplement_$VERSION.zip"
[ -f "$ZIP" ] || { echo "no zip produced"; exit 1; }
echo "== anonymity check on a fresh extraction"
python3 "$S17/check_supplement.py" "$ZIP" --workdir "$OUT/extracted" --report "$OUT/anonymity_check.json" || RC=1
if [ "$REPRO" -eq 1 ]; then
  echo "== reproduce_supplement.sh in the extracted copy"
  bash "$OUT/extracted/supplement/code/tools/reproduce_supplement.sh" --out "$OUT/repro" || RC=1
fi
if [ -n "$LB" ]; then
  echo "== LongBench identifiers against $LB"
  python3 "$OUT/extracted/supplement/code/tools/check_lb_ids.py" --longbench "$LB" | tee "$OUT/lb_ids_online.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || RC=1
fi
echo "== zip: $ZIP ($(du -h "$ZIP" | cut -f1), sha256 $(sha256sum "$ZIP" | cut -d' ' -f1))"
[ $RC -eq 0 ] && echo "make_supplement: ALL PASS" || echo "make_supplement: FAILURES (see above)"
exit $RC
