#!/usr/bin/env bash
# S02 hook for code/tools/reproduce_cpu.sh.
#   (1) PASS/FAIL: the S62 title-decision rules that S02 pre-registered in
#       docs/planning/decisions_round1.md section 4 (block between <!-- S62-RULES:BEGIN --> and
#       <!-- S62-RULES:END -->) are unchanged since registration: the block's sha256 equals the one in
#       results/round1/S02/title_rules_registration.json and the frozen copy
#       results/round1/S02/title_rules_S62_frozen.md (S62 acceptance item (1)).
#   (2) informational only: re-locate the five scope sentences confirmed by S02 on the current tex and
#       report which anchors still resolve. Writing steps (S40, S51, S67/S65) are expected to edit some
#       of these sentences later, so a moved anchor never fails the hook; the report is written to
#       $OUT/S02/scope_sentences.json for the writing steps.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S02.
set -uo pipefail
S02="$REPO/code/round1/S02"
mkdir -p "$OUT/S02"
export PYTHONDONTWRITEBYTECODE=1
if [ ! -f "$REPO/results/round1/S02/title_rules_registration.json" ]; then
  echo "S02: title_rules_registration.json missing -> FAIL"; exit 1
fi
python3 "$S02/register_title_rules.py" --repo "$REPO" --verify > "$OUT/S02/title_rules_verify.txt" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "S02: frozen S62 title rules changed since registration -> FAIL"; cat "$OUT/S02/title_rules_verify.txt"; exit 1
fi
echo "S02: S62 title-rule block sha256 matches registration and frozen copy ($(sed -n 's/^registered //p' "$OUT/S02/title_rules_verify.txt" | cut -c1-16)...)"
python3 "$S02/locate_scope_sentences.py" --repo "$REPO" --out "$OUT/S02/scope_sentences.json" > "$OUT/S02/scope_sentences.stdout" 2>&1
lrc=$?
python3 - "$OUT/S02/scope_sentences.json" "$REPO/results/round1/S02/scope_sentences.json" <<'PY'
import json, sys
new, old = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
n_items = len(new["items"]); n_ok = sum(it["all_found"] for it in new["items"])
same_tex = new["tex_sha256"] == old["tex_sha256"]
moved = [it["id"] for it in new["items"] if not it["all_found"]]
print(f"S02: scope sentences located {n_ok}/{n_items} (tex unchanged since S02: {same_tex}"
      + (f"; anchors no longer found: {', '.join(moved)} -- informational, expected after later writing steps" if moved else "") + ")")
PY
[ $lrc -eq 0 ] || echo "S02: locate_scope_sentences.py exit $lrc (informational only)"
exit 0
