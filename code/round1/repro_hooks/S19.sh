#!/usr/bin/env bash
# S19 hook for code/tools/reproduce_cpu.sh (CPU only; the GPU smoke itself is not re-run).
#   (1) PASS/FAIL: code/round1/S19/select_smoke.py re-derives the smoke subset from results/e2e_r2 and
#       the output equals results/round1/S19/smoke_selection.json byte for byte.
#   (2) PASS/FAIL: code/round1/S19/compare_smoke.py re-compares the downloaded smoke units
#       (results/e2e_r3/repro_smoke/) with the archive; acceptance.json, summary.json and
#       unit_compare.json equal the archived copies byte for byte, and all_required_pass is true.
#   (2b) PASS/FAIL: code/round1/S19/sku_check.py (cross-SKU tallies and the H100/H200 re-runs of the one
#       differing unit) reproduces results/round1/S19/sku_check.json byte for byte.
#   (3) PASS/FAIL: code/round1/S19/cpu_level1_check.py (level=1 run-through on CPU) reports all_ok.
#   (4) PASS/FAIL: the local sha256 of the four provenance files and the two archived tests still
#       equal the values measured on the pod (results/round1/S19/pod/pod_checks.json).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S19.
set -uo pipefail
O="$OUT/S19"; mkdir -p "$O"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
S="$REPO/code/round1/S19"
python3 "$S/select_smoke.py" --out "$O/smoke_selection.json" > "$O/select.txt" 2>&1 || { echo "S19: select_smoke.py failed -> FAIL"; tail -3 "$O/select.txt"; exit 1; }
cmp -s "$O/smoke_selection.json" "$REPO/results/round1/S19/smoke_selection.json" || { echo "S19: smoke_selection.json differs -> FAIL"; exit 1; }
python3 "$S/compare_smoke.py" --out-dir "$O" > "$O/compare.txt" 2>&1 || { echo "S19: compare_smoke.py failed -> FAIL"; tail -3 "$O/compare.txt"; exit 1; }
cmp -s "$O/acceptance.json" "$REPO/results/round1/S19/acceptance.json" || { echo "S19: acceptance.json differs -> FAIL"; exit 1; }
cmp -s "$O/summary.json" "$REPO/results/e2e_r3/repro_smoke/summary.json" || { echo "S19: summary.json differs -> FAIL"; exit 1; }
cmp -s "$O/unit_compare.json" "$REPO/results/e2e_r3/repro_smoke/unit_compare.json" || { echo "S19: unit_compare.json differs -> FAIL"; exit 1; }
python3 "$S/sku_check.py" --h200-host 8e681200c5c9 --out "$O/sku_check.json" > "$O/sku.txt" 2>&1 || { echo "S19: sku_check.py failed -> FAIL"; tail -3 "$O/sku.txt"; exit 1; }
cmp -s "$O/sku_check.json" "$REPO/results/round1/S19/sku_check.json" || { echo "S19: sku_check.json differs -> FAIL"; exit 1; }
( source "$REPO/code/env.sh"; cd "$O" && python3 "$S/cpu_level1_check.py" --out "$O/cpu_level1_check.json" > "$O/level1.txt" 2>&1 ) || { echo "S19: cpu_level1_check.py failed -> FAIL"; tail -3 "$O/level1.txt"; exit 1; }
python3 - "$REPO" "$O" <<'PY'
import hashlib, json, os, sys
repo, o = sys.argv[1], sys.argv[2]
acc = json.load(open(f"{o}/acceptance.json"))
lv = json.load(open(f"{o}/cpu_level1_check.json"))
pc = json.load(open(f"{repo}/results/round1/S19/pod/pod_checks.json"))
loc = {"fd_anchor_run.py": "code/anchor/fd_anchor_run.py", "anchor_gate.py": "code/anchor/anchor_gate.py",
       "fulldepth.py": "code/main_campaign/code/fulldepth.py",
       "fulldepth_models.py": "code/main_campaign/code/fulldepth_models.py",
       "tests_anchor_gate.py": "code/anchor/tests_anchor_gate.py",
       "tests_fd_anchor_run.py": "code/anchor/tests_fd_anchor_run.py"}
bad = []
if not acc.get("all_required_pass"): bad.append("acceptance all_required_pass is false")
if not lv.get("all_ok"): bad.append("level=1 CPU check not ok")
for name, rel in loc.items():
    h = hashlib.sha256(open(os.path.join(repo, rel), "rb").read()).hexdigest()
    if h != pc["sha"][name]["got"]: bad.append(f"{name} sha differs from the pod copy")
if bad:
    print("S19: " + "; ".join(bad) + " -> FAIL"); sys.exit(1)
print("S19: smoke selection, comparison and SKU analysis reproduce byte for byte; criteria (a)-(d) pass; "
      "level=1 CPU check ok; local code sha == pod copy")
PY
exit $?
