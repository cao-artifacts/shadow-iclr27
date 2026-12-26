#!/usr/bin/env bash
# S48 hook for code/tools/reproduce_cpu.sh (decision on the old hindsight-oracle rows of e2e_r2).
#   (1) PASS/FAIL: code/round1/S48/s48_oracle_check.py re-run into $OUT/S48.
#       - Always (in-repo): the oracle_exact / oracle_0.03 rows of results/e2e_r2/*/summary.json have the
#         values quoted in decisions_round1.md section 7 and their diff/lo/hi are paired against the
#         round-2 exact arm; the "in_repo" section equals results/round1/S48/oracle_check.json.
#       - If the old per-input oracle files of the main campaign are present (read-only; not part of
#         this repository; override with S48_ORACLE_ROOT): the rows rebuild identically, the self-paired
#         interval is recomputed, and oracle_check.{json,md} + oracle_source_manifest.tsv are byte-identical
#         to the archived ones. If absent, this part is skipped (reported, not a failure).
#   (2) PASS/FAIL: the decision is recorded: decisions_round1.md has section 7 with the delegation note,
#       section 0 row 12 is marked decided by S48; results/README.md carries the S48 note; and, as decided,
#       tex/appendix.tex does not contain the hindsight-oracle sentence.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S48. Runtime about 10 s on CPU.
set -uo pipefail
mkdir -p "$OUT/S48"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
# shellcheck disable=SC1091
source "$REPO/code/env.sh" >/dev/null 2>&1 || true

for f in oracle_check.json oracle_check.md; do
  if [ ! -f "$RES/round1/S48/$f" ]; then echo "S48: missing results/round1/S48/$f -> FAIL"; exit 1; fi
done

python3 "$REPO/code/round1/S48/s48_oracle_check.py" --out "$OUT/S48" > "$OUT/S48/run.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "S48: s48_oracle_check.py exit $rc -> FAIL"; tail -5 "$OUT/S48/run.log"; exit 1; fi

python3 - "$RES/round1/S48" "$OUT/S48" <<'EOF'
import filecmp, json, os, sys
arch, new = sys.argv[1], sys.argv[2]
a = json.load(open(os.path.join(arch, "oracle_check.json")))
b = json.load(open(os.path.join(new, "oracle_check.json")))
if a["in_repo"] != b["in_repo"]:
    print("S48: in-repo section differs from archive -> FAIL"); sys.exit(1)
print("S48: in-repo oracle rows (summary.json) equal archive; pairing is against the round-2 exact arm")
if b.get("external") is None:
    print("S48: old per-input oracle files not available -> external rebuild skipped")
    sys.exit(0)
for name in ("oracle_check.json", "oracle_check.md", "oracle_source_manifest.tsv"):
    if not filecmp.cmp(os.path.join(arch, name), os.path.join(new, name), shallow=False):
        print(f"S48: regenerated {name} differs from archive -> FAIL"); sys.exit(1)
sp = b["external"]["fd_llama3b_16k"]["self_paired_oracle_003_minus_oracle_exact"]
print(f"S48: external rebuild byte-identical (800 source files by sha256); Llama self-paired "
      f"{sp['diff']:+.3f} [{sp['lo']:+.3f}, {sp['hi']:+.3f}]")
EOF
rc=$?
[ $rc -ne 0 ] && exit 1

D="$REPO/docs/planning/decisions_round1.md"
fail=0
grep -q "^## 第 7 节 App F 旧装置的事后 oracle 行（S48）" "$D" || { echo "S48: decisions section 7 missing -> FAIL"; fail=1; }
awk '/^## 第 7 节 App F 旧装置的事后 oracle 行（S48）/{f=1} f' "$D" | grep -q "confirmed by the author delegation of 2026-09-25" \
  || { echo "S48: section 7 lacks the delegation note -> FAIL"; fail=1; }
grep -E "^\| 12 \|" "$D" | grep -q "已定（S48" || { echo "S48: section 0 row 12 not marked decided -> FAIL"; fail=1; }
grep -q "Plan step S48 decided" "$REPO/results/README.md" || { echo "S48: results/README.md note missing -> FAIL"; fail=1; }
if grep -qi "hindsight reference keeps each query" "$REPO/tex/appendix.tex"; then
  echo "S48: tex/appendix.tex contains the oracle sentence although the decision is 'not shown' -> FAIL"; fail=1
fi
[ $fail -ne 0 ] && exit 1
echo "S48: decision recorded (decisions_round1.md section 7, row 12; results/README.md); App F has no oracle row"
exit 0
