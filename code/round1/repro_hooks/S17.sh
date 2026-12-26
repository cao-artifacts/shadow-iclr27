#!/usr/bin/env bash
# S17 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# Rebuilds the anonymized supplementary package from the CURRENT repository with
# code/tools/make_supplement.sh into $OUT/S17 (outside the repository), which
#   1. builds the deterministic zip and SCRUB_MANIFEST.json (every scrub rule must hit its expected
#      number of files; every copied original must have its source_map.tsv sha256);
#   2. extracts the zip afresh and runs the anonymity check (text grep, strings on binaries,
#      PNG/PDF metadata, zip metadata): 0 hits required;
#   3. runs the package's own reproduce_supplement.sh in the extracted copy: every step PASS
#      (e2e statistics of both runs, aggregates, paper_numbers JSON-equal, 8 PNGs byte-identical,
#      two unit tests exit 0).
# Then checks the zip size against the 100 MB limit of the ICLR 2027 OpenReview submission form
# (supplementary_material: zip or pdf, "The maximum file size is 100MB").
# A failure here after another step changed code/tools, results/ or paper_numbers.json means the
# package list in code/round1/S17/build_supplement.py needs updating (S66).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
o="$OUT/S17"
mkdir -p "$o"
rc=0
if bash "$REPO/code/tools/make_supplement.sh" --out "$o" > "$o/make_supplement.log" 2>&1; then
  echo "make_supplement.sh (build, anonymity check, $(grep -Eo 'PASS [0-9]+ / [0-9]+' "$o/make_supplement.log" | tail -1) in the extracted copy) -> PASS"
else
  echo "make_supplement.sh -> FAIL"; grep -E 'PROBLEM|HIT|FAIL' "$o/make_supplement.log" | head -20; rc=1
fi
z="$o/supplement_v0.zip"
if [ -f "$z" ]; then
  bytes=$(stat -c %s "$z")
  if [ "$bytes" -le 100000000 ]; then echo "zip size $bytes bytes <= 100 MB -> PASS"
  else echo "zip size $bytes bytes > 100 MB -> FAIL"; rc=1; fi
else
  echo "no zip -> FAIL"; rc=1
fi
exit $rc
