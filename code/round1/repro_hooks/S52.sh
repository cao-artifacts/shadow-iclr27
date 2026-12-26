#!/usr/bin/env bash
# S52 regression hook (run by code/tools/reproduce_cpu.sh with REPO, RES, OUT, T set; writes only under $OUT).
# (1) code/round1/S52/s52_variance.py recomputed from the S22 per-window scalars into $OUT/S52: every inequality of
#     prop:restricted, its self-centred version, Weyl and the rem:rankm chain holds in every window (the script exits
#     non-zero on any violation or if the 112-window pilot medians are not reproduced within +-.01), and the JSON and
#     the table snippet are byte-identical to results/round1/S52/.
# (2) --check-tex: every number sentence the script lists in "claims" appears verbatim in tex/*.tex, and the
#     tab_app_variance_capture block of tex/appendix.tex equals the generated table.
# (3) tex labels prop:restricted, rem:rankm, app:restricted_variance, tab:app_variance_capture are present, and the
#     archived S68 unit tests carry the prop:restricted and rem:rankm labels (S68's hook checks their verdicts).
# When the S22 sweep output is absent (e.g. a supplementary-material copy without the 967 MB of per-window files),
# (1) is skipped and (2) runs on the archived results/round1/S52/s52_variance.json.
set -euo pipefail
: "${REPO:?}" "${OUT:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
dst="$OUT/S52"
mkdir -p "$dst"
cd "$REPO"
rc=0
s22="$REPO/results/round1/S22/b6_subspace"
if [ -f "$s22/test/llama/summary.jsonl" ] && [ -f "$s22/dev/qwen/summary.jsonl" ]; then
  if python3 code/round1/S52/s52_variance.py --out "$dst" --check-tex > "$dst/run.log" 2>&1; then
    for f in s52_variance.json tab_app_variance_capture.tex; do
      if ! cmp -s "$dst/$f" "$REPO/results/round1/S52/$f"; then
        echo "S52: $f differs from results/round1/S52/$f"; rc=1
      fi
    done
  else
    tail -n 5 "$dst/run.log"; echo "S52: s52_variance.py failed (violation, pilot mismatch or tex claim missing)"; rc=1
  fi
  tail -n 3 "$dst/run.log"
else
  echo "S52: S22 per-window sweep output absent -> recomputation SKIP; checking tex claims against the archived JSON"
  python3 - "$REPO" <<'EOF' || rc=1
import glob, json, os, re, sys
repo = sys.argv[1]
C = json.load(open(os.path.join(repo, "results/round1/S52/s52_variance.json")))["claims"]
flat = re.sub(r"\s+", " ", "".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(os.path.join(repo, "tex", "*.tex")))))
miss = [k for k, v in C.items() if re.sub(r"\s+", " ", v) not in flat]
tab = open(os.path.join(repo, "results/round1/S52/tab_app_variance_capture.tex"), encoding="utf-8").read()
if tab not in open(os.path.join(repo, "tex/appendix.tex"), encoding="utf-8").read():
    miss.append("tab_app_variance_capture")
print(f"S52: {len(C)} claims, missing {miss}")
sys.exit(1 if miss else 0)
EOF
fi
python3 - "$REPO" <<'EOF' || rc=1
import json, os, sys
repo = sys.argv[1]
app = open(os.path.join(repo, "tex/appendix.tex"), encoding="utf-8").read()
bad = [lab for lab in ("prop:restricted", "rem:rankm", "app:restricted_variance", "tab:app_variance_capture")
       if "\\label{%s}" % lab not in app]
ut = json.load(open(os.path.join(repo, "results/round1/S68/unit_tests.json")))
labs = {l for t in ut["tests"] for l in t["labels"]}
bad += [f"S68 archive lacks {l}" for l in ("prop:restricted", "rem:rankm") if l not in labs]
bad += [t["name"] for t in ut["tests"] if any(l.startswith("pending:") for l in t["labels"])]
if bad:
    print("S52 label check:", bad); sys.exit(1)
print("S52: labels present; S68 archive tests prop:restricted and rem:rankm")
EOF
if [ "$rc" -eq 0 ]; then echo "S52: PASS"; else echo "S52: FAIL"; fi
exit "$rc"
