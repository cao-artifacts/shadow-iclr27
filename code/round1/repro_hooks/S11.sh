#!/usr/bin/env bash
# S11 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set).
# Re-runs code/anchor/b2_null.py into $OUT/S11, requires byte-identical output to
# results/round1/S11/null_energy_mass.{json,md}, and re-checks the plan's acceptance values.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
dst="$OUT/S11"
mkdir -p "$dst"
python3 "$REPO/code/anchor/b2_null.py" --out-dir "$dst" > "$dst/stdout.txt"
for f in null_energy_mass.json null_energy_mass.md; do
  cmp "$dst/$f" "$REPO/results/round1/S11/$f" || { echo "S11: $f differs from results/round1/S11/$f -> FAIL"; exit 1; }
done
python3 - "$dst/null_energy_mass.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
S = {m: r["models"][m]["summary"] for m in ("llama", "qwen")}
P = {m: r["models"][m]["per_window"] for m in ("llama", "qwen")}
exp = [  # (model, m, field, expected, tolerance) from reviews/round1_steps.md S11
    ("llama", "1/128", "median_E", .699, 5e-4), ("qwen", "1/128", "median_E", .723, 5e-4),
    ("llama", "1/128", "median_M", .927, 5e-4), ("qwen", "1/128", "median_M", .887, 5e-4),
    ("llama", "1/128", "frac_E_gt_M", .148, 5e-4), ("qwen", "1/128", "frac_E_gt_M", .168, 5e-4),
    ("llama", "1/128", "median_E_over_M", .886, 5e-4), ("qwen", "1/128", "median_E_over_M", .922, 5e-4),
    ("llama", "1/64", "frac_E_gt_M", .136, 5e-4), ("qwen", "1/64", "frac_E_gt_M", .145, 5e-4),
    ("llama", "1/16", "frac_E_gt_M", .118, 5e-4), ("qwen", "1/16", "frac_E_gt_M", .101, 5e-4),
    ("llama", "1/128", "rho_E_over_M_log_ess", .616, 5e-4), ("qwen", "1/128", "rho_E_over_M_log_ess", .391, 5e-4),
]
bad = [(m, k, f, S[m][k][f], e) for m, k, f, e, t in exp if abs(S[m][k][f] - e) > t]
sp = {("llama", "1/128"): .473, ("qwen", "1/128"): .736, ("llama", "1/64"): .518, ("qwen", "1/64"): .767,
      ("llama", "1/16"): .590, ("qwen", "1/16"): .827}
bad += [(m, k, "spearman_E_M", P[m][k]["spearman_E_M"], e) for (m, k), e in sp.items() if abs(P[m][k]["spearman_E_M"] - e) > 1e-3]
bins = {("llama", "1/128"): 1, ("qwen", "1/128"): 1, ("llama", "1/16"): 0, ("qwen", "1/16"): 0}
bad += [(m, k, "bins_E_gt_M", P[m][k]["bins_E_gt_M"], e) for (m, k), e in bins.items() if P[m][k]["bins_E_gt_M"] != e]
if bad:
    print("S11 acceptance mismatch:", bad)
    sys.exit(1)
print("S11: output byte-identical; %d acceptance values reproduced -> PASS" % (len(exp) + len(sp) + len(bins)))
EOF
