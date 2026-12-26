#!/usr/bin/env bash
# reproduce_cpu.sh - re-run every CPU step between the archived GPU outputs and the PDF,
# write everything into an OUTPUT directory, compare with the archived files, and print a
# PASS/FAIL table. Nothing inside the repository is modified.
#
# Usage:
#   code/tools/reproduce_cpu.sh [--out DIR] [--with-tests] [--with-a2-extract] [--skip-a2]
#
#   --out DIR          output directory (default: a new mktemp dir under ${TMPDIR:-/tmp});
#                      must be outside the repository
#   --with-tests       also run the CPU unit tests of the gated-attention backend
#                      (code/anchor/tests_anchor_gate.py, tests_fd_anchor_run.py; ~15 s)
#   --with-a2-extract  also rebuild results/diag/A2_rows.npz + A2_window_summary.csv from
#                      the 10240 H2 arrays (5.4 GB read; ~2 min warm cache, longer cold)
#   --skip-a2          skip the a2_analyze step (the only default step that reads H2 arrays)
#
# Steps (default set; all read from <repo>/results and <repo>/data, write only to DIR):
#   b0_aggregate       code/anchor/b0_aggregate.py --load-npz    vs results/b0/aggregate.{json,md}
#   b1_aggregate       code/anchor/b1_aggregate.py               vs results/b1/aggregate.{json,md}
#   b2_aggregate       code/anchor/b2_aggregate.py               vs results/b2/aggregate.{json,md}
#   b4_dev_aggregate   b4_aggregate.py fit 0,1 / eval 2,3        vs results/b4_dev2/aggregate.{json,md}
#   b4_test_aggregate  b4_aggregate.py fit 0-3 (dev2) / eval 4-7 (test) vs results/b4_test/aggregate.*
#   b5_predictor       code/anchor/b5_predictor_e2e.py           vs results/predictor_e2e.json
#   e2e_stats_llama    fd_anchor_stats.py --no-oracle            vs results/e2e_r2/fd_llama3b_16k/summary.*
#   e2e_stats_qwen     (same for fd_qwen8b_16k); oracle_* rows are not recomputed because the
#                      old oracle-top-k result files were not carried over (the paper does
#                      not use them); all other rows, incl. the 3 paper arms, must match
#   paper_numbers      code/tools/build_paper_numbers.py         vs results/paper_numbers.json
#   geometry_compact   code/tools/make_geometry_compact.py       vs data/geometry_compact.npz
#   b0_check_local     code/anchor/b0_check_local.py via compat_layout.sh: max row diff <= 1e-13
#   a2_analyze         code/anchor/diag/a2_analyze.py via compat_layout.sh
#                                                                vs results/diag/A2_decomposition.json
#   figures            figures/make_figures.py + make_appendix_figures.py in a scratch copy:
#                      8 PNGs byte-identical, 8 PDFs identical except /CreationDate
#   paper_pdf          `make` in a scratch copy using the regenerated figure PDFs, and again
#                      with the repository's figure PDFs: pdftotext identical (the paper
#                      builds from tex/ and its figures are reproducible). The as-found PDF
#                      (docs/archive/main_2026-09-13_as_found.pdf) predates the 2026-09-24
#                      fixes and is no longer the reference.
#   repo_untouched     no file (README.md excepted) under results/ data/
#                      code/{anchor,main_campaign,runpod} figures/ tex/ bib/ was created or
#                      modified during the run; no __pycache__ anywhere
# Exit status: 0 if every step passed, 1 otherwise. Full logs: DIR/logs/<step>.log,
# table: DIR/SUMMARY.tsv.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
A="$REPO/code/anchor"
T="$REPO/code/tools"
RES="$REPO/results"
OUT=""
WITH_TESTS=0; WITH_A2X=0; SKIP_A2=0
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --with-tests) WITH_TESTS=1; shift ;;
    --with-a2-extract) WITH_A2X=1; shift ;;
    --skip-a2) SKIP_A2=1; shift ;;
    -h|--help) sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$OUT" ]; then
  OUT="$(mktemp -d "${TMPDIR:-/tmp}/iclr_rank_repro.XXXXXX")"
fi
OUT="$(realpath -m "$OUT")"
case "$OUT/" in
  "$REPO"/*) echo "reproduce_cpu: --out must be outside the repository ($REPO)" >&2; exit 2 ;;
esac
mkdir -p "$OUT/logs" "$OUT/tmp"
export PYTHONDONTWRITEBYTECODE=1      # never write __pycache__ into the repository
export TMPDIR="$OUT/tmp"              # temp files of the tools/tests stay in OUT
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MPLBACKEND=Agg
TABLE="$OUT/SUMMARY.tsv"
printf 'step\tstatus\tseconds\tdetail\n' > "$TABLE"
echo "repository: $REPO"
echo "output:     $OUT"
python3 -c 'import sys, numpy, matplotlib, torch; print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| matplotlib", matplotlib.__version__, "| torch", torch.__version__)' 2>/dev/null || true

# ---------------------------------------------------------------- helpers
# same_bytes NEW REF : print one line, return 0 if byte-identical
same_bytes() {
  if cmp -s "$1" "$2"; then echo "$(basename "$2"): byte-identical -> PASS"; return 0; fi
  echo "$(basename "$2"): DIFFERS from $2 -> FAIL"; return 1
}
# json_and_md DIR REFDIR : aggregate.json JSON-equal (bytes reported) + aggregate.md byte-identical
json_and_md() {
  local rc=0
  python3 "$T/repro_checks.py" json "$1/aggregate.json" "$2/aggregate.json" || rc=1
  same_bytes "$1/aggregate.md" "$2/aggregate.md" || rc=1
  return $rc
}
# step NAME FUNCTION [ARGS...] : run, log, time, record
FAILS=0
step() {
  local name="$1"; shift
  local log="$OUT/logs/$name.log" t0 t1 st detail
  t0=$(date +%s.%N)
  if ( "$@" ) > "$log" 2>&1; then st=PASS; else st=FAIL; FAILS=$((FAILS + 1)); fi
  t1=$(date +%s.%N)
  # detail = the verdict lines of the log, joined
  detail="$(grep -E -- '-> (PASS|FAIL)$' "$log" | sed -E 's/ -> (PASS|FAIL)$//' | paste -sd ';' -)"
  [ -n "$detail" ] || detail="$(tail -n 1 "$log")"
  local dt; dt="$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", b - a }')"
  printf '%s\t%s\t%s\t%s\n' "$name" "$st" "$dt" "$detail" >> "$TABLE"
  printf '[%s] %-18s %6ss  %s\n' "$st" "$name" "$dt" "${detail:0:150}"
}

# ---------------------------------------------------------------- steps
s_b0() {
  mkdir -p "$OUT/b0"
  python3 "$A/b0_aggregate.py" --root "$RES/b0" --out "$OUT/b0/aggregate.json" --load-npz > "$OUT/b0/aggregate.md" || return 1
  json_and_md "$OUT/b0" "$RES/b0"
}
s_b1() {
  mkdir -p "$OUT/b1"
  python3 "$A/b1_aggregate.py" --root "$RES/b1" --out "$OUT/b1/aggregate.json" > "$OUT/b1/aggregate.md" || return 1
  json_and_md "$OUT/b1" "$RES/b1"
}
s_b2() {
  mkdir -p "$OUT/b2"
  python3 "$A/b2_aggregate.py" --root "$RES/b2" --out "$OUT/b2/aggregate.json" > "$OUT/b2/aggregate.md" || return 1
  json_and_md "$OUT/b2" "$RES/b2"
}
s_b4_dev() {
  mkdir -p "$OUT/b4_dev2"
  python3 "$A/b4_aggregate.py" --root "$RES/b4_dev2" --out "$OUT/b4_dev2/aggregate.json" \
    --fit-seqs 0,1 --eval-seqs 2,3 > "$OUT/b4_dev2/aggregate.md" || return 1
  json_and_md "$OUT/b4_dev2" "$RES/b4_dev2"
}
s_b4_test() {
  mkdir -p "$OUT/b4_test"
  python3 "$A/b4_aggregate.py" --root "$RES/b4_dev2" --test-root "$RES/b4_test" --out "$OUT/b4_test/aggregate.json" \
    --fit-seqs 0,1,2,3 --eval-seqs 4,5,6,7 > "$OUT/b4_test/aggregate.md" || return 1
  json_and_md "$OUT/b4_test" "$RES/b4_test"
}
s_b5() {
  python3 "$A/b5_predictor_e2e.py" --root "$RES/b4_dev2" --out "$OUT/predictor_e2e.json" || return 1
  local rc=0
  python3 "$T/repro_checks.py" json "$OUT/predictor_e2e.json" "$RES/predictor_e2e.json" || rc=1
  return $rc
}
s_e2e() {  # $1 = run name
  local o="$OUT/e2e_r2/$1"
  mkdir -p "$o"
  python3 "$A/fd_anchor_stats.py" --out "$RES/e2e_r2" --run "$1" --no-oracle \
    --md "$o/summary.md" --png "$o/summary.png" --json "$o/summary.json" || return 1
  python3 "$T/repro_checks.py" e2e "$o/summary.json" "$RES/e2e_r2/$1/summary.json" \
    "$o/summary.md" "$RES/e2e_r2/$1/summary.md"
}
s_paper_numbers() {
  python3 "$T/build_paper_numbers.py" --out "$OUT/paper_numbers.json" | tee "$OUT/paper_numbers.check.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
  echo "$(grep 'json-equal' "$OUT/paper_numbers.check.txt") (15 keys) -> PASS"
}
s_geometry() {
  python3 "$T/make_geometry_compact.py" --out "$OUT/geometry_compact.npz" || return 1
  python3 "$T/repro_checks.py" npz "$OUT/geometry_compact.npz" "$REPO/data/geometry_compact.npz"
}
s_b0check() {
  "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/b0_check_local.py > "$OUT/b0_check_local.txt" || return 1
  python3 "$T/repro_checks.py" b0check "$OUT/b0_check_local.txt" 1e-13
}
s_a2() {
  mkdir -p "$OUT/diag"
  "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/diag/a2_analyze.py \
    --rows claude.private/results/diag/A2_rows.npz --out "$OUT/diag/A2_decomposition.json" || return 1
  python3 "$T/repro_checks.py" a2 "$OUT/diag/A2_decomposition.json" "$RES/diag/A2_decomposition.json"
}
s_a2x() {
  local d="$OUT/diag/a2_extract" pids=() rc=0 i
  mkdir -p "$d"
  for i in 0 1 2 3; do   # the archived A2_rows.npz was merged from exactly 4 shards
    OMP_NUM_THREADS=2 "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/diag/a2_extract.py \
      --shard "$i" --shards 4 --out "$d" &
    pids+=($!)
  done
  for i in "${pids[@]}"; do wait "$i" || rc=1; done
  [ $rc -eq 0 ] || return 1
  "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/diag/a2_extract.py --merge --shards 4 --out "$d" || return 1
  python3 "$T/repro_checks.py" npz "$d/A2_rows.npz" "$RES/diag/A2_rows.npz" || rc=1
  same_bytes "$d/A2_window_summary.csv" "$RES/diag/A2_window_summary.csv" || rc=1
  return $rc
}
s_figures() {
  local f="$OUT/figures_build" rc=0 p b npng=0 okpng=0 npdf=0 okpdf=0
  mkdir -p "$f/figures"
  # copy only the scripts + vendored style (NOT the archived fig_* outputs), and point
  # <copy>/results at the archived results, which is where the scripts look (HERE/../results)
  cp -a "$REPO/figures/make_figures.py" "$REPO/figures/make_appendix_figures.py" "$REPO/figures/style" "$f/figures/"
  ln -sfn "$RES" "$f/results"
  python3 "$f/figures/make_figures.py" || return 1
  python3 "$f/figures/make_appendix_figures.py" || return 1
  for p in "$REPO"/figures/fig_*.png; do
    b="$(basename "$p")"; npng=$((npng + 1))
    if cmp -s "$f/figures/$b" "$p"; then okpng=$((okpng + 1)); echo "$b: byte-identical"
    else echo "$b: DIFFERS or missing"; rc=1; fi
  done
  for p in "$REPO"/figures/fig_*.pdf; do
    b="$(basename "$p")"; npdf=$((npdf + 1))
    [ -e "$f/figures/$b" ] || { echo "$b: missing"; rc=1; continue; }
    if python3 "$T/repro_checks.py" pdfdate "$f/figures/$b" "$p" > "$OUT/tmp/pdfdate.txt"; then
      okpdf=$((okpdf + 1))
    else rc=1; fi
    # per-file line, without the "-> PASS" suffix so the table shows only the summary line
    sed -E "s/^/$b: /; s/ -> (PASS|FAIL)$/ [\1]/" "$OUT/tmp/pdfdate.txt"
  done
  local v=PASS; [ $rc -eq 0 ] || v=FAIL
  echo "$okpng/$npng PNG byte-identical, $okpdf/$npdf PDF identical except /CreationDate -> $v"
  return $rc
}
s_paper() {
  local p="$OUT/paper_build" figsrc="$OUT/figures_build/figures"
  mkdir -p "$p/figures"
  cp -a "$REPO/main.tex" "$REPO/Makefile" "$REPO/iclr2027_conference.sty" "$REPO/iclr2027_conference.bst" \
        "$REPO/tex" "$REPO/bib" "$p/"
  if ls "$figsrc"/fig_*.pdf > /dev/null 2>&1; then
    cp -a "$figsrc"/fig_*.pdf "$p/figures/"; echo "using regenerated figure PDFs from $figsrc"
  else
    cp -a "$REPO"/figures/fig_*.pdf "$p/figures/"; echo "using archived figure PDFs (figures step produced none)"
  fi
  (cd "$p" && make) > "$p/make.log" 2>&1 || { tail -20 "$p/make.log"; return 1; }
  grep -E "Output written|undefined" "$p/build/main.log" | head -5
  # reference: the same sources built with the repository's own figure PDFs
  local r="$OUT/paper_ref"
  mkdir -p "$r/figures"
  cp -a "$REPO/main.tex" "$REPO/Makefile" "$REPO/iclr2027_conference.sty" "$REPO/iclr2027_conference.bst" \
        "$REPO/tex" "$REPO/bib" "$r/"
  cp -a "$REPO"/figures/fig_*.pdf "$r/figures/"
  (cd "$r" && make) > "$r/make.log" 2>&1 || { tail -20 "$r/make.log"; return 1; }
  python3 "$T/repro_checks.py" pdftext "$p/build/main.pdf" "$r/build/main.pdf"
}
s_untouched() {
  # no file under the archived trees may be newer than the start marker (new files count
  # too), and no __pycache__/.pyc may exist anywhere in the repository. README.md files are
  # excluded: they are documentation that may be edited while this runs.
  local changed pyc
  changed="$(find "$REPO/results" "$REPO/data" "$REPO/code/anchor" "$REPO/code/main_campaign" \
             "$REPO/code/runpod" "$REPO/figures" "$REPO/tex" "$REPO/bib" -type f ! -name README.md \
             -newer "$OUT/.start_marker" | head -20)"
  pyc="$(find "$REPO" \( -name __pycache__ -o -name '*.pyc' \) | head -5)"
  [ -z "$changed" ] || echo "modified during the run: $changed"
  [ -z "$pyc" ] || echo "bytecode found: $pyc"
  if [ -z "$changed$pyc" ]; then
    echo "no file in results/ data/ code/{anchor,main_campaign,runpod} figures/ tex/ bib/ changed, no __pycache__ -> PASS"
  else echo "repository modified -> FAIL"; return 1; fi
}
s_test_gate() {
  "$T/compat_layout.sh" "$OUT/compat" -- env OMP_NUM_THREADS=2 python3 claude.private/code/tests_anchor_gate.py || return 1
  echo "tests_anchor_gate.py exit 0 -> PASS"
}
s_test_run() {
  "$T/compat_layout.sh" "$OUT/compat" -- python3 claude.private/code/tests_fd_anchor_run.py || return 1
  echo "tests_fd_anchor_run.py exit 0 -> PASS"
}

# ---------------------------------------------------------------- run
T_START=$(date +%s)
touch "$OUT/.start_marker"
step b0_aggregate      s_b0
step b1_aggregate      s_b1
step b2_aggregate      s_b2
step b4_dev_aggregate  s_b4_dev
step b4_test_aggregate s_b4_test
step b5_predictor      s_b5
step e2e_stats_llama   s_e2e fd_llama3b_16k
step e2e_stats_qwen    s_e2e fd_qwen8b_16k
step paper_numbers     s_paper_numbers
step geometry_compact  s_geometry
step b0_check_local    s_b0check
[ $SKIP_A2 -eq 1 ]  || step a2_analyze s_a2
[ $WITH_A2X -eq 0 ] || step a2_extract s_a2x
step figures           s_figures
step paper_pdf         s_paper
if [ $WITH_TESTS -eq 1 ]; then
  step test_anchor_gate  s_test_gate
  step test_fd_anchor_run s_test_run
fi
# round-1 plan hooks: each step may add checks as code/round1/repro_hooks/<step>.sh. A hook is
# sourced in a subshell with REPO, RES, OUT and T set; it must write only under $OUT and exit 0 on
# PASS. (Hooks replace direct edits of this file by concurrently running plan steps.)
for hook in "$REPO"/code/round1/repro_hooks/*.sh; do
  [ -e "$hook" ] || continue
  hn=$(basename "$hook" .sh)
  eval "s_hook_$hn() { ( REPO=\"\$REPO\" RES=\"\$RES\" OUT=\"\$OUT\" T=\"\$T\" bash \"$hook\" ); }"
  step "hook_$hn" "s_hook_$hn"
done
step repo_untouched    s_untouched

N=$(($(wc -l < "$TABLE") - 1))
echo
echo "================ reproduce_cpu summary ($(( $(date +%s) - T_START )) s, output $OUT)"
printf '%-18s %-6s %8s\n' step status seconds
tail -n +2 "$TABLE" | while IFS=$'\t' read -r n s sec _; do printf '%-18s %-6s %8s\n' "$n" "$s" "$sec"; done
echo "PASS $((N - FAILS)) / $N   FAIL $FAILS"
[ "$FAILS" -eq 0 ]
