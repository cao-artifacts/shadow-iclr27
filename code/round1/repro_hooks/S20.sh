#!/usr/bin/env bash
# S20 hook for code/tools/reproduce_cpu.sh: re-run the symmetric Table-1 aggregate
# (code/round1/S20/sym_aggregate.py) and the per-item sensitivity of its paired comparisons
# (code/anchor/b4_cluster_sensitivity.py with code/round1/S20/pairs_sym.json) from the per-window
# summaries of the test-split b0 sweep (results/round1/S20/b0_test/{llama,qwen}/summary_shard*.jsonl)
# into $OUT/S20/ and require
#   (1) identical JSON to results/round1/S20/sym_aggregate.json (the bootstrap is seeded),
#   (2) the regression against results/b4_test still passes (per-window and 4-dp cluster means),
#   (3) byte-identical results/round1/S20/cluster_sensitivity_sym.{json,md}.
# The sweep outputs are bulk files (gitignored); when they are absent the hook reports SKIP and exits 0.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S20.
set -uo pipefail
S20="$RES/round1/S20"
if ! ls "$S20"/b0_test/llama/summary_shard0.jsonl "$S20"/b0_test/qwen/summary_shard0.jsonl >/dev/null 2>&1; then
  echo "S20: test-split b0 summaries not present under $S20/b0_test -> SKIP (PASS)"
  exit 0
fi
mkdir -p "$OUT/S20"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONPATH="$REPO/code/round1/S20:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python3 "$REPO/code/round1/S20/sym_aggregate.py" --root "$S20/b0_test" --ref "$RES/b4_test" \
  --out "$OUT/S20/sym_aggregate" > "$OUT/S20/sym_aggregate.stdout" || { echo "S20: aggregate failed"; exit 1; }
python3 - "$OUT/S20/sym_aggregate.json" "$S20/sym_aggregate.json" <<'PY' || exit 1
import json, sys
new, old = (json.load(open(p)) for p in sys.argv[1:3])
reg = new["regression"]
ok_same = new == old
print(f"S20: windows {new['windows']}; identical to archived sym_aggregate.json: {ok_same}; "
      f"regression window PASS {reg['pass_window']} (max|diff| {reg['max_absdiff']:.2e}, "
      f"<=1e-5 {reg['frac_windows_le_1e5']:.4f}); cluster 4dp PASS {reg['pass_cluster']}")
sys.exit(0 if ok_same and reg["pass_window"] and reg["pass_cluster"] else 1)
PY
if [ -f "$S20/cluster_sensitivity_sym.json" ]; then
  ( cd "$REPO" && python3 code/anchor/b4_cluster_sensitivity.py --root "results/round1/S20/b0_test" --seqs 4,5,6,7 \
      --glob 'summary_shard*.jsonl' --pairs-json code/round1/S20/pairs_sym.json \
      --out "$OUT/S20/cluster_sensitivity_sym.json" > "$OUT/S20/cluster_sensitivity_sym.md" ) \
    || { echo "S20: sensitivity failed"; exit 1; }
  for f in cluster_sensitivity_sym.json cluster_sensitivity_sym.md; do
    cmp -s "$OUT/S20/$f" "$S20/$f" || { echo "S20: $f differs from archived copy"; exit 1; }
  done
  echo "S20: cluster_sensitivity_sym.{json,md} byte-identical"
fi
exit 0
