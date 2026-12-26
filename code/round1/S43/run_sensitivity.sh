#!/usr/bin/env bash
# S43: small-sample sensitivity of the comparisons added by S24 (b6_center) and of the Sec. 4/5
# comparisons not covered by S14, with the S14 script (code/anchor/b4_cluster_sensitivity.py).
#   usage: bash code/round1/S43/run_sensitivity.sh [OUTDIR]   (default results/round1/S43; ~10 s CPU)
# Inputs: results/round1/S24/b6_center/test/{llama,qwen}/summary.jsonl (S24 capsweep, test split),
#         results/round1/S20/b0_test/{llama,qwen}/summary_shard*.jsonl (S20 b0 sweep, test split).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${1:-$REPO/results/round1/S43}"
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO"
python3 code/round1/S43/make_pairs.py > /dev/null
python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S24/b6_center/test --seqs 4,5,6,7 \
  --pairs-json code/round1/S43/pairs_b6_center.json \
  --out "$OUT/cluster_sensitivity_b6.json" > "$OUT/cluster_sensitivity_b6.md"
python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S24/b6_center/test --seqs 4,5,6,7 \
  --field vec_mean --pairs-json code/round1/S43/pairs_b6_metrics.json \
  --out "$OUT/cluster_sensitivity_b6_metrics.json" > "$OUT/cluster_sensitivity_b6_metrics.md"
python3 code/anchor/b4_cluster_sensitivity.py --root results/round1/S20/b0_test --glob 'summary_shard*.jsonl' \
  --seqs 4,5,6,7 --pairs-json code/round1/S43/pairs_sec45.json \
  --out "$OUT/cluster_sensitivity_sec45.json" > "$OUT/cluster_sensitivity_sec45.md"
sha256sum results/round1/S24/b6_center/test/*/summary.jsonl results/round1/S20/b0_test/*/summary_shard*.jsonl \
  code/round1/S43/pairs_b6_center.json code/round1/S43/pairs_b6_metrics.json code/round1/S43/pairs_sec45.json code/anchor/b4_cluster_sensitivity.py \
  > "$OUT/sensitivity_inputs.sha256"
echo "wrote $OUT/cluster_sensitivity_{b6,b6_metrics,sec45}.{json,md}"
