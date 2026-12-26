#!/usr/bin/env bash
# S43 hook for code/tools/reproduce_cpu.sh (round-1 step S43: tab:operator, Sec. 6 per-query / centering /
# resource / equal-cost text, App. E remainder ablations, App. H item sensitivity).
#   (1) re-run the per-item sensitivity of the S24 (b6_center) and Sec. 4/5 comparisons
#       (code/round1/S43/run_sensitivity.sh) and require byte-identical
#       results/round1/S43/cluster_sensitivity_{b6,b6_metrics,sec45}.{json,md}; SKIP this part when the bulk
#       per-window summaries of S24 / S20 are absent;
#   (2) regenerate every S43 number, LaTeX block and the figure data (code/round1/S43/s43_numbers.py)
#       and require byte-identical s43_numbers.json, item_dots.json and tex/*.tex;
#   (3) --check-tex: each '% S43:BEGIN/END' block of tex/{gated,setup,appendix}.tex equals the generated block
#       (PASS), or was reworded by a later writing step but contains only numbers that the generator produces
#       (WARN), otherwise FAIL; the holdout #7 sentence of gated.tex matches results/b4_test/aggregate.json and
#       the S03 recomputation at 3 decimals; the retired sentences (dev-split per-query numbers, 'We have not
#       run that equal-cost comparison', the asymmetric +.0033/+.0084) must stay out of gated.tex. A step that
#       changes a number in these blocks edits s43_numbers.py and re-runs it with --apply-tex.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S43. About 15 s.
set -uo pipefail
mkdir -p "$OUT/S43"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
S43="$RES/round1/S43"
rc=0
if ls "$RES"/round1/S24/b6_center/test/llama/summary.jsonl "$RES"/round1/S24/b6_center/test/qwen/summary.jsonl \
      "$RES"/round1/S20/b0_test/llama/summary_shard0.jsonl "$RES"/round1/S20/b0_test/qwen/summary_shard0.jsonl \
      >/dev/null 2>&1; then
  # the pair files must equal the output of make_pairs.py (checked in memory; the hook writes nothing in the repo)
  python3 - "$REPO" <<'PY' || { echo "S43: pair files differ from make_pairs.py output"; exit 1; }
import importlib.util, json, sys, os
repo = sys.argv[1]
spec = importlib.util.spec_from_file_location("mp", os.path.join(repo, "code/round1/S43/make_pairs.py"))
mp = importlib.util.module_from_spec(spec); spec.loader.exec_module(mp)
for name, pairs in (("pairs_b6_center.json", mp.b6_pairs()), ("pairs_sec45.json", mp.sec45_pairs()),
                    ("pairs_b6_metrics.json", mp.metric_pairs())):
    with open(os.path.join(repo, "code/round1/S43", name)) as f:
        assert json.load(f) == pairs, name
print("S43: pair files = make_pairs.py output")
PY
  ( cd "$REPO" && python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S24/b6_center/test \
      --seqs 4,5,6,7 --pairs-json code/round1/S43/pairs_b6_center.json \
      --out "$OUT/S43/cluster_sensitivity_b6.json" > "$OUT/S43/cluster_sensitivity_b6.md" \
    && python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S24/b6_center/test \
      --seqs 4,5,6,7 --field vec_mean --pairs-json code/round1/S43/pairs_b6_metrics.json \
      --out "$OUT/S43/cluster_sensitivity_b6_metrics.json" > "$OUT/S43/cluster_sensitivity_b6_metrics.md" \
    && python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S20/b0_test --glob 'summary_shard*.jsonl' \
      --seqs 4,5,6,7 --pairs-json code/round1/S43/pairs_sec45.json \
      --out "$OUT/S43/cluster_sensitivity_sec45.json" > "$OUT/S43/cluster_sensitivity_sec45.md" ) \
    || { echo "S43: sensitivity run failed"; exit 1; }
  for f in cluster_sensitivity_b6.json cluster_sensitivity_b6.md cluster_sensitivity_b6_metrics.json cluster_sensitivity_b6_metrics.md \
           cluster_sensitivity_sec45.json cluster_sensitivity_sec45.md; do
    if cmp -s "$OUT/S43/$f" "$S43/$f"; then echo "S43: $f byte-identical"; else echo "S43: $f DIFFERS"; rc=1; fi
  done
else
  echo "S43: S24/S20 per-window summaries absent -> sensitivity re-run SKIPPED (archived files used)"
fi
python3 "$REPO/code/round1/S43/s43_numbers.py" --out "$OUT/S43/gen" --check-tex > "$OUT/S43/check_tex.log" 2>&1 || rc=1
grep -E "FAIL|WARN|ALL PASS" "$OUT/S43/check_tex.log" || true
for f in s43_numbers.json item_dots.json $(cd "$S43/tex" && ls *.tex | sed 's|^|tex/|'); do
  if cmp -s "$OUT/S43/gen/$f" "$S43/$f"; then :; else echo "S43: $f differs from the archived copy"; rc=1; fi
done
[ $rc -eq 0 ] && echo "S43: numbers, generated blocks and tex blocks reproduced -> PASS"
exit $rc
