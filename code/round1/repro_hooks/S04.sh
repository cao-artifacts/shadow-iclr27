#!/usr/bin/env bash
# S04 hook for code/tools/reproduce_cpu.sh.
#   (1) PASS/FAIL: re-run code/round1/S04/s04_budget_schedule.py into $OUT/S04 (it re-parses the plan's
#       GPU column in reviews/round1.md and the H100 price in code/runpod/ledger.json and asserts the
#       plan totals 121.5 / 12.8 / 45.3 / 29.4 / 34 / 129.5) and require gpu_budget.json to equal the
#       archived results/round1/S04/gpu_budget.json byte for byte.
#   (2) PASS/FAIL: the submission title and the section-5 title chosen by S04 (j) appear verbatim in the
#       frozen S62 rule block of docs/planning/decisions_round1.md (terminal candidate 6' and the
#       unconditional section-5 example) and in docs/planning/revision_schedule.md.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T. Writes only under $OUT/S04.
set -uo pipefail
mkdir -p "$OUT/S04"
export PYTHONDONTWRITEBYTECODE=1
python3 "$REPO/code/round1/S04/s04_budget_schedule.py" --repo "$REPO" --out "$OUT/S04" > "$OUT/S04/stdout.txt" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "S04: s04_budget_schedule.py exit $rc -> FAIL"; tail -5 "$OUT/S04/stdout.txt"; exit 1; fi
if ! cmp -s "$OUT/S04/gpu_budget.json" "$REPO/results/round1/S04/gpu_budget.json"; then
  echo "S04: gpu_budget.json differs from the archived copy -> FAIL"; exit 1
fi
echo "S04: GPU budget re-derived from the plan table; totals asserted; gpu_budget.json identical to archive"
python3 - "$REPO" <<'PY'
import re, sys
repo = sys.argv[1]
dec = open(f"{repo}/docs/planning/decisions_round1.md", encoding="utf-8").read()
sch = open(f"{repo}/docs/planning/revision_schedule.md", encoding="utf-8").read()
block = dec.split("<!-- S62-RULES:BEGIN -->", 1)[1].split("<!-- S62-RULES:END -->", 1)[0]
title = "High-Mass-Key Structure in Anchor-Tilted Attention and Its Use in Prefill Approximation"
sec5 = "Few Local Directions Draw Much of Their Energy from a Few High-Mass Keys"
bad = []
if f"候选 6′ '{title}'" not in block: bad.append("title is not the frozen terminal candidate 6'")
if f"'{sec5}'" not in block: bad.append("section-5 title is not the frozen unconditional example")
for name, txt in (("revision_schedule.md", sch), ("decisions_round1.md section 3", dec.split("## 第 3 节", 1)[1].split("## 第 4 节", 1)[0])):
    if f"`{title}`" not in txt or f"`{sec5}`" not in txt: bad.append(f"titles missing in {name}")
if bad:
    print("S04: " + "; ".join(bad) + " -> FAIL"); sys.exit(1)
print("S04: submission title and section-5 title match the frozen S62 terminal candidate and example")
PY
exit $?
