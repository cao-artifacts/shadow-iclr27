#!/usr/bin/env bash
# S69 hook for code/tools/reproduce_cpu.sh (env REPO, RES, OUT, T; writes only under $OUT/S69).
#  1. Re-runs code/anchor/diag/a2_paired.py (same-row paired dE of the diagnostic and of P2; test split
#     from results/diag/A2_rows.npz, dev from results/b0/{llama,qwen}/*.npz) into $OUT/S69 and requires
#     byte-identical A2_paired.{json,md} against results/round1/S69/ and the copy in results/diag/
#     (fallback: JSON-equal within 1e-12 if only float formatting differs).
#  2. The acceptance checks stored in the JSON: main_table_test means reproduced to 4 decimals (.0806/.0701,
#     .0695/.0205, .0810/.0749, .0653/.0268), |main-pair mean dE - table difference| <= 1e-12, bootstrap draws
#     identical to b4_aggregate.cluster_bootstrap, b0 direction_table reproduced to 4 decimals; branch = A.
#  3. Re-builds results/round1/S69/proposed_text.json from the recomputed JSON (byte-identical).
#  4. If tex/paradox.tex already carries the S69 sentence ("On the same rows, moving from global"),
#     every number of it must appear there; otherwise SKIP (S69 does not edit tex; S40 lands it).
set -uo pipefail
o="$OUT/S69"
ref="$RES/round1/S69"
mkdir -p "$o"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
rc=0
python3 "$REPO/code/anchor/diag/a2_paired.py" --repo "$REPO" --out "$o" > "$o/run.log" 2>&1 \
  || { echo "S69: a2_paired.py failed"; tail -5 "$o/run.log"; exit 1; }
for f in A2_paired.json A2_paired.md; do
  for r in "$ref/$f" "$RES/diag/$f"; do
    if cmp -s "$o/$f" "$r"; then echo "S69: $f byte-identical to ${r#$REPO/} -> PASS"
    elif [ "$f" = A2_paired.json ] && python3 - "$o/$f" "$r" <<'PY'
import json, sys
def eq(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-12
    return a == b
sys.exit(0 if eq(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))) else 1)
PY
    then echo "S69: $f JSON-equal (<=1e-12) to ${r#$REPO/} -> PASS (bytes differ)"
    else echo "S69: $f differs from ${r#$REPO/} -> FAIL"; rc=1; fi
  done
done
python3 - "$o/A2_paired.json" <<'PY' || rc=1
import json, sys
d = json.load(open(sys.argv[1]))
ok = True
for k, v in d['test']['check_main_table_test'].items():
    good = v['match_4dp'] and max(v['abs_diff_actual'], v['abs_diff_exact']) <= 1e-12
    ok &= good
    print(f"S69: main_table_test {k} {v['actual_mean']:.4f}/{v['exact_exp_mean']:.4f} vs printed {'/'.join(v['printed'])} -> {'PASS' if good else 'FAIL'}")
for m, st in d['test']['pairs']['global.r1->local_tilted.r8'].items():
    c = st['check_vs_main_table_test']
    good = c['abs_err_P2'] <= 1e-12 and c['abs_err_diag'] <= 1e-12
    ok &= good
    print(f"S69: main pair {m} |mean dE - table difference| {c['abs_err_P2']:.1e}/{c['abs_err_diag']:.1e} -> {'PASS' if good else 'FAIL'}")
b = d['test']['check_bootstrap_equals_b4_aggregate'].get('identical') is True
ok &= b
print(f"S69: bootstrap draws identical to b4_aggregate.cluster_bootstrap -> {'PASS' if b else 'FAIL'}")
bad = [k for k, v in d['dev']['check_b0_direction_table'].items() if not v['match_4dp']]
ok &= not bad
print(f"S69: b0 direction_table (local r1/r16 exactexp/p2/p4) 4-dp match -> {'PASS' if not bad else 'FAIL ' + str(bad)}")
br = d['branch']['branch']
ok &= br == 'A'
print(f"S69: branch {br} (registered in docs/provenance/modifications.md) -> {'PASS' if br == 'A' else 'FAIL'}")
sys.exit(0 if ok else 1)
PY
python3 "$REPO/code/round1/S69/proposed_text.py" --json "$o/A2_paired.json" --out "$o" > /dev/null \
  && cmp -s "$o/proposed_text.json" "$ref/proposed_text.json" \
  && echo "S69: proposed_text.json byte-identical -> PASS" \
  || { echo "S69: proposed_text.json differs -> FAIL"; rc=1; }
python3 - "$o/A2_paired.json" "$REPO/tex/paradox.tex" <<'PY' || rc=1
import json, re, sys
t = json.load(open(sys.argv[1]))['text_numbers']
tex = open(sys.argv[2], encoding='utf-8').read()
if 'On the same rows, moving from global' not in tex:
    print('S69: tex/paradox.tex does not carry the S69 sentence yet -> SKIP (PASS)')
    sys.exit(0)
para = tex[tex.index('On the same rows, moving from global'):]
para = para[:para.index('\n\n')] if '\n\n' in para else para
need = []
for m in ('llama', 'qwen'):
    x = t[m]
    need += [x['X_P2_decrease'], *x['X_ci_decrease'], x['Z_diag_decrease'], x['rho'], x['p_pct'] + r'\%', x['p_prime_pct'] + r'\%']
missing = [s for s in need if s not in para]
print(f"S69: numbers of the S69 sentence in tex/paradox.tex: missing {missing} -> {'PASS' if not missing else 'FAIL'}")
sys.exit(0 if not missing else 1)
PY
exit $rc
