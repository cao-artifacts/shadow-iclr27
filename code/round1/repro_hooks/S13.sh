#!/usr/bin/env bash
# S13 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Re-runs code/anchor/b7_stage1.py into $OUT/S13, requires byte-identical output to
# results/round1/S13/stage1*.{json,md}, and re-checks the plan's acceptance values and correctness checks.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dst="$OUT/S13"
mkdir -p "$dst"
python3 "$REPO/code/anchor/b7_stage1.py" --repo "$REPO" --out "$dst" --workers 4 > "$dst/stdout.txt"
for f in stage1_llama.json stage1_qwen.json stage1.md stage1_rows.json stage1_rows.md; do
  cmp "$dst/$f" "$REPO/results/round1/S13/$f" || { echo "S13: $f differs from results/round1/S13/$f -> FAIL"; exit 1; }
done
python3 - "$dst" <<'EOF'
import json, os, sys
d = sys.argv[1]
bad = []
for m, exp in (("llama", dict(dev_s=.132, dev_t=.073, test_s=.128, test_t=.076, pq=.114, gt=.141)),
               ("qwen", dict(dev_s=.288, dev_t=.113, test_s=.265, test_t=.107, pq=.243, gt=.287))):
    r = json.load(open(os.path.join(d, f"stage1_{m}.json")))
    a, c = r["dev_b2"]["stats"]["1/128"]["all"], r["test_b4"]["stats"]["1/128"]["all"]
    got = dict(dev_s=a["window_mean_median"], dev_t=a["tail_median"], test_s=c["window_mean_median"],
               test_t=c["tail_median"], pq=a["per_query"]["median"], gt=a["per_query"]["gt_half"])
    bad += [(m, k, round(got[k], 3), v) for k, v in exp.items() if round(got[k], 3) != v]
    ch = r["checks"]
    for split in ("dev_b2", "test_b4"):
        bad += [(m, split, fl, "row0") for fl, v in ch[split].items() if not v["row0_pass"]]
    b1 = ch["b1"]
    for k in ("cross_L_pass", "overlap_table_all_cells_match", "decay_table_all_cells_match",
              "decay_table_from_L256_rows_all_cells_match", "row0_first_pass_analysed_budgets"):
        if not b1[k]:
            bad.append((m, k))
rows = json.load(open(os.path.join(d, "stage1_rows.json")))
prev = dict(llama=(1.445, 1.565, 1.566, .0248, .0171), qwen=(1.623, 1.693, 1.710, .0254, .0152))
for m, (x, y, z, o1, o2) in prev.items():
    p = rows["preview_vs_plan"][m]
    got = (round(p["ratio_1_7"][0], 3), round(p["ratio_8_15"][0], 3), round(p["ratio_192_255"][0], 3),
           round(p["own_drop_1_7"][0], 4), round(p["own_drop_192_255"][0], 4))
    if got != (x, y, z, o1, o2):
        bad.append((m, "row-offset preview", got))
if bad:
    print("S13 acceptance mismatch:", bad)
    sys.exit(1)
print("S13: output byte-identical; acceptance values and correctness checks reproduced -> PASS")
EOF
