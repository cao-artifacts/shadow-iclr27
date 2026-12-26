#!/usr/bin/env bash
# S42 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# (1) re-runs code/round1/S42/theory_links.py on the archived inputs (S22 summaries, results/b4_test, S23 rows npz)
#     and requires aggregate.json and figdata.json to equal results/round1/S42/theory_links/ (byte-identical, or
#     every number within 1e-9 relative);
# (2) redraws fig_app_theory_links from the archived figdata.json and requires the PNG to be byte-identical to
#     results/round1/S42/fig_app_theory_links.png (PDF: identical except metadata, reported as info);
# (3) checks the acceptance facts recorded in aggregate.json: zero bound violations, window Spearman(A, A_hat)
#     reproduces .480/.707 within .001.
# Without the S23 rows npz (large, not in every checkout) step (1) is reported as SKIP.
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
cd "$REPO" || exit 1
source code/env.sh
o="$OUT/S42"
ref="$RES/round1/S42"
mkdir -p "$o"
rc=0
jcmp() {
python3 - "$1" "$2" <<'PYEOF'
import json, math, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
worst = [0.0]
def walk(x, y, path):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y): raise SystemExit(f"keys differ at {path}")
        for k in x: walk(x[k], y[k], f"{path}/{k}")
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): raise SystemExit(f"length differs at {path}")
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        worst[0] = max(worst[0], abs(x - y) / max(1.0, abs(y)))
    elif x != y:
        raise SystemExit(f"value differs at {path}: {x!r} vs {y!r}")
print(f"{worst[0]:.1e}")
sys.exit(0 if worst[0] <= 1e-9 else 1)
PYEOF
}
if [ -f "$RES/round1/S23/theory_diag/rows_llama.npz" ] && [ -f "$RES/round1/S23/theory_diag/rows_qwen.npz" ]; then
  if python3 code/round1/S42/theory_links.py --out "$o/theory_links" > "$o/theory_links.log" 2>&1; then
    for f in aggregate.json figdata.json; do
      if cmp -s "$o/theory_links/$f" "$ref/theory_links/$f"; then echo "S42 $f byte-identical -> PASS"
      elif d=$(jcmp "$o/theory_links/$f" "$ref/theory_links/$f"); then echo "S42 $f numerically identical (max rel diff $d) -> PASS"
      else echo "S42 $f differs ($d) -> FAIL"; rc=1; fi
    done
  else
    echo "S42 theory_links.py failed (see $o/theory_links.log) -> FAIL"; rc=1
  fi
else
  echo "S42 recompute: S23 rows npz not present -> SKIP"
fi
if python3 code/round1/S42/make_fig_theory_links.py --data "$ref/theory_links/figdata.json" --outdir "$o/fig" > "$o/fig.log" 2>&1; then
  if cmp -s "$o/fig/fig_app_theory_links.png" "$ref/fig_app_theory_links.png"; then echo "S42 fig_app_theory_links.png byte-identical -> PASS"
  else echo "S42 fig_app_theory_links.png differs -> FAIL"; rc=1; fi
  if cmp -s "$o/fig/fig_app_theory_links.pdf" "$ref/fig_app_theory_links.pdf"; then echo "S42 fig_app_theory_links.pdf byte-identical (info)"
  else echo "S42 fig_app_theory_links.pdf not byte-identical (info; PNG is the check)"; fi
else
  echo "S42 make_fig_theory_links.py failed (see $o/fig.log) -> FAIL"; rc=1
fi
python3 - "$ref/theory_links/aggregate.json" <<'EOF' || rc=1
import json, sys
a = json.load(open(sys.argv[1]))
viol = sum(a["panel_b"][m][b]["violations_rel_1e9"] for m in ("llama", "qwen") for b in ("1/128", "1/16"))
rep = all(a["decisions"]["c_amp"]["reproduces_paper_rho"][m]["within_0p001"] for m in ("llama", "qwen"))
ok = viol == 0 and rep
print(f"S42 acceptance facts (bound violations {viol}, window rho reproduces .480/.707: {rep}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
exit $rc
