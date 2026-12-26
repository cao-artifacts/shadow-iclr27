#!/usr/bin/env bash
# S01 hook for code/tools/reproduce_cpu.sh: re-check the registration of the review DIRECT edits
# against the tex snapshot taken when S01 registered them (results/round1/S01/tex_at_S01/), so that
# later tex edits by other steps do not break the check.
#   (1) classify_residuals.py: replaying review1 (111) and review2 (141) edits on the archived
#       snapshots leaves only documented differences (0 unexplained groups, no unused explanation);
#   (2) number_ledger.py: every ledger number recomputes from results/ / data/ / closed forms and
#       matches the snapshot, and every new number occurrence is claimed; the computed values equal
#       those archived in results/round1/S01/number_ledger.json.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S01.
set -uo pipefail
S01="$RES/round1/S01"
if [ ! -d "$S01/tex_at_S01" ] || [ ! -f "$S01/inputs/review1_edits.json" ]; then
  echo "S01: snapshot or frozen edit sets missing under $S01 -> FAIL"; exit 1
fi
mkdir -p "$OUT/S01"
# shellcheck disable=SC1091
source "$REPO/code/env.sh" >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python3 "$REPO/code/round1/S01/classify_residuals.py" --tree "$S01/tex_at_S01" --out "$OUT/S01/residuals.json" \
  > "$OUT/S01/residuals.stdout" 2>&1 || { echo "S01: residual classification failed"; cat "$OUT/S01/residuals.stdout"; exit 1; }
python3 "$REPO/code/round1/S01/number_ledger.py" --tex "$S01/tex_at_S01" --out "$OUT/S01/number_ledger.json" \
  > "$OUT/S01/number_ledger.stdout" 2>&1 || { echo "S01: number ledger failed"; tail -5 "$OUT/S01/number_ledger.stdout"; exit 1; }
python3 - "$OUT/S01/number_ledger.json" "$S01/number_ledger.json" "$OUT/S01/residuals.json" <<'PY' || exit 1
import json, sys
new, old, res = (json.load(open(p)) for p in sys.argv[1:4])
comp = lambda d: {e["id"]: e["computed"] for e in d["entries"]}
same = comp(new) == comp(old)
s = new["summary"]
print(f"S01: residual groups {res['n_groups']} unexplained {res['n_unexplained']}; ledger {s['n_ok']}/{s['n_entries']} "
      f"match, unclaimed {s['n_unclaimed']}; computed values identical to archived ledger: {same}")
sys.exit(0 if same and res["n_unexplained"] == 0 and s["n_failed"] == 0 and s["n_unclaimed"] == 0 else 1)
PY
