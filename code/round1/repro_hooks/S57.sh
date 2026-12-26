#!/usr/bin/env bash
# S57 hook for code/tools/reproduce_cpu.sh: the baseline arms of anchor_gate_r3b / fd_anchor_run_r3b (QuoKA-style
# selector, MomentKV-style m1u, ResKV-style prefix-fit rk; round-1 plan step S57).
#  1. code/round1/S57/tests_s57_baselines.py --hook: golden (every r2/S15/S73 arm through r3b is torch.equal to the
#     frozen S73 version of anchor_gate_r3 in code/round1/S57/frozen_r3_s73/, every r3 stats key identical), new arms vs
#     the float64 loop reference (rel <= 1e-5, cost_pairs == reference == closed form), agreement with S47's
#     b6_baselines, closed-form costs (quoka +0.049% at N = 16384), specification unit tests, single-layer causality.
#     Every check passes and every check name exists in the archived full run results/round1/S57/s57_checks.json.
#  2. capsweep sample of 8 test windows with code/round1/S57/s57_prefix_rk.py: every err_mean key within 1e-6 of the
#     archived sweep results/round1/S57/prefix_rk (skipped with a note if data/captures is absent).
#  3. prefix_rk_aggregate.json recomputed from the archived rows and cost_table.json recomputed: identical to the archive.
# A sha256 change of the r3b modules against the archive is reported as WARN.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T.  Writes only under $OUT/S57.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S57"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
cd "$REPO" || exit 1
if ! python3 -c "import torch, transformers" >/dev/null 2>&1; then
  echo "S57: torch/transformers not importable -> FAIL"; exit 1
fi
rc=0
python3 code/round1/S57/tests_s57_baselines.py --hook --json "$dst/checks.json" > "$dst/tests.log" 2>&1 || rc=1
grep -E "^FAIL" "$dst/tests.log" | head -n 20 || true
python3 - "$dst/checks.json" "$RES/round1/S57/s57_checks.json" "$REPO" <<'EOF' || rc=1
import hashlib, json, os, sys
new_p, arch_p, repo = sys.argv[1:4]
new, arch = json.load(open(new_p)), json.load(open(arch_p))
bad = []
if new["failed"]:
    bad.append(f"{new['failed']} check(s) failed")
names = {c["name"] for c in arch["checks"]}
missing = [c["name"] for c in new["checks"] if c["name"] not in names]
if missing:
    bad.append(f"check names not in the archive: {missing[:3]}")
if new["tables"].get("cost_frac_16384") != arch["tables"].get("cost_frac_16384"):
    bad.append("closed-form cost_frac table at N=16384 differs from the archive")
for f, h in arch["meta"]["source_sha256"].items():
    if f in ("anchor_gate_r3b.py", "fd_anchor_run_r3b.py") and new["meta"]["source_sha256"].get(f) != h:
        print(f"S57: WARN {f} sha256 {new['meta']['source_sha256'].get(f, '?')[:12]} != archived {h[:12]} "
              "(re-run the full S57 suite and re-archive)")
if bad:
    print("S57: FAIL", bad)
    sys.exit(1)
print(f"S57 tests: {new['n'] - new['failed']}/{new['n']} checks (--hook), names/cost table == archive -> PASS")
EOF
if [ -d "$REPO/data/captures/llama" ]; then
  if python3 code/anchor/capsweep.py sweep --analyzer s57_prefix_rk=code/round1/S57/s57_prefix_rk.py:analyze --split test \
       --sample-windows 8 --sample-seed 20260925 --threads "$OMP_NUM_THREADS" --progress 0 --out "$dst/sample" \
       > "$dst/sample.log" 2>&1; then
    python3 - "$dst/sample" "$RES/round1/S57/prefix_rk" <<'EOF' || rc=1
import glob, json, os, sys
new_root, arch_root = sys.argv[1:3]
arch = {}
for p in glob.glob(os.path.join(arch_root, "*", "summary.jsonl")):
    for line in open(p):
        r = json.loads(line); arch[(r["unit"], r["window"])] = r
n, worst, bad = 0, 0.0, []
for p in glob.glob(os.path.join(new_root, "*", "summary.jsonl")):
    for line in open(p):
        r = json.loads(line); a = arch.get((r["unit"], r["window"]))
        if a is None:
            bad.append(f"{r['unit']} {r['window']} not in the archive"); continue
        n += 1
        for k, v in r["err_mean"].items():
            worst = max(worst, abs(v - a["err_mean"][k]))
if bad or n == 0 or worst > 1e-6:
    print(f"S57 prefix_rk sample: n={n} max|d|={worst:.2e} {bad[:2]} -> FAIL"); sys.exit(1)
print(f"S57 prefix_rk sample: {n} windows, max|d err_mean| = {worst:.1e} <= 1e-6 -> PASS")
EOF
  else
    echo "S57 prefix_rk sample: capsweep failed (see $dst/sample.log) -> FAIL"; rc=1
  fi
else
  echo "S57 prefix_rk sample: data/captures absent -> skipped"
fi
if python3 code/round1/S57/prefix_rk_aggregate.py --quiet --out-dir "$dst/agg" > "$dst/agg.log" 2>&1 \
   && python3 code/round1/S57/cost_table.py --out "$dst/cost_table.json" > "$dst/cost.log" 2>&1; then
  python3 - "$dst" "$RES/round1/S57" <<'EOF' || rc=1
import json, sys, os
d, a = sys.argv[1:3]
new, arch = json.load(open(os.path.join(d, "agg", "prefix_rk_aggregate.json"))), json.load(open(os.path.join(a, "prefix_rk_aggregate.json")))
new.pop("code_sha256", None); sha = arch.pop("code_sha256", None)
ok1 = new == arch
ok2 = json.load(open(os.path.join(d, "cost_table.json"))) == json.load(open(os.path.join(a, "cost_table.json")))
print(f"S57 prefix_rk_aggregate recomputed == archive: {ok1}; cost_table recomputed == archive: {ok2} -> "
      + ("PASS" if ok1 and ok2 else "FAIL"))
sys.exit(0 if ok1 and ok2 else 1)
EOF
else
  echo "S57 aggregate / cost table: script failed (see $dst/agg.log, $dst/cost.log) -> FAIL"; rc=1
fi
exit $rc
