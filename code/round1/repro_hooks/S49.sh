#!/usr/bin/env bash
# S49 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# Checks the frozen fresh end-to-end inputs data/wl_fresh/ (round-1 plan step S49):
#   1. the CPU unit tests of the builder and of the new-family scorers (code/fresh/tests_fresh.py);
#   2. MANIFEST.json has the sha256 registered in results/round1/S49/manifest_registration.json and in
#      results/e2e_r3/PLAN.json (fresh_inputs), and every file matches SHA256SUMS with no extra file;
#   3. `build_fresh.py check` (zero overlap with data/wl, lengths, fulldepth*.py sha256, manifests,
#      gold answers scored correct, shared new-family pilot, 17a 6.3 sample sizes) passes and agrees
#      with the archived report results/round1/S49/check_data_wl_fresh.json.
# No rebuild (that needs the pinned tokenizer venv and network; see code/fresh/README.md).
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
o="$OUT/S49"
ref="$RES/round1/S49"
wl="$REPO/data/wl_fresh"
mkdir -p "$o/tmp"
if [ ! -f "$wl/MANIFEST.json" ]; then echo "S49 fresh inputs not present -> SKIP"; exit 0; fi
export PYTHONPATH="$REPO/code/anchor:$REPO/code/main_campaign/code${PYTHONPATH:+:$PYTHONPATH}"
rc=0
if TMPDIR="$o/tmp" python3 "$REPO/code/fresh/tests_fresh.py" > "$o/tests.log" 2>&1; then
  echo "S49 unit tests ($(grep -o 'Ran [0-9]* tests' "$o/tests.log")) -> PASS"
else
  echo "S49 unit tests -> FAIL (see $o/tests.log)"; rc=1
fi
python3 - "$wl" "$ref/manifest_registration.json" "$RES/e2e_r3/PLAN.json" <<'EOF' || rc=1
import hashlib, json, os, sys
wl, reg_path, plan_path = sys.argv[1:4]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
m = sha(os.path.join(wl, "MANIFEST.json"))
reg = json.load(open(reg_path))
plan = json.load(open(plan_path))
ok_reg = reg["manifest_sha256"] == m
ok_plan = plan.get("fresh_inputs", {}).get("manifest_sha256") == m
lines = [l.split("  ", 1) for l in open(os.path.join(wl, "SHA256SUMS")).read().splitlines() if l]
listed = {p for _, p in lines}
bad = [p for h, p in lines if sha(os.path.join(wl, p)) != h]
present = {os.path.relpath(os.path.join(dp, f), wl) for dp, _, fs in os.walk(wl) for f in fs} - {"MANIFEST.json", "SHA256SUMS"}
extra, missing = sorted(present - listed), sorted(listed - present)
man = json.load(open(os.path.join(wl, "MANIFEST.json")))
inman = {f"{r}/{n}": h for r, e in man["runs"].items() for n, h in e["files"].items()}
ok_man = inman == {p: h for h, p in lines}
ok = ok_reg and ok_plan and not bad and not extra and not missing and ok_man
print(f"S49 manifest {m[:16]} registered={ok_reg} in PLAN={ok_plan}; {len(lines)} files sha256 "
      f"(bad {len(bad)}, extra {len(extra)}, missing {len(missing)}, manifest==SHA256SUMS {ok_man}) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
TMPDIR="$o/tmp" python3 "$REPO/code/fresh/build_fresh.py" check --wl-root "$wl" --report "$o/check.json" \
  > "$o/check.log" 2>&1 || { echo "S49 check -> FAIL (see $o/check.log)"; rc=1; }
python3 - "$o/check.json" "$ref/check_data_wl_fresh.json" <<'EOF' || rc=1
import json, sys
new, ref = (json.load(open(p)) for p in sys.argv[1:3])
drop = {"created_utc", "wl_root"}
def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in drop}
    return x
same = strip(new) == strip(ref)
ok = new.get("pass") is True and same
print(f"S49 check report vs archived ({len(ref['items'])} items) -> {'PASS' if ok else 'FAIL (pass=%s, identical=%s)' % (new.get('pass'), same)}")
sys.exit(0 if ok else 1)
EOF
rm -rf "$o/tmp"
exit $rc
