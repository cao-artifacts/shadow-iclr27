#!/usr/bin/env bash
# S15 hook for code/tools/reproduce_cpu.sh: anchor_gate_r3 / fd_anchor_run_r3 regression.
#   (1) code/anchor/tests_anchor_gate_r3.py --quick: r2 == r3 (torch.equal, cost_pairs, every r2 stats
#       key) on the e2e_r2 arms, the unmodified r2 gate suite on r3, batched vs loop for the new arms,
#       cost vs code/tools/cost_ledger.py, single-layer causality matrix, tiny T, boundary group;
#   (2) code/anchor/tests_fd_anchor_run_r3.py: arm grammar, runner, r2 == r3 units, new per_layer fields,
#       teacher forcing, model-level prefix test; its per-record verdicts (torch.equal flags, >= 1 changed
#       position for look-ahead arms, layer-0 K/V unchanged) must equal results/e2e_r3/causality_tests.json;
#   (3) code/anchor/tests_theory_identities.py --gate-module anchor_gate_r3: S68's gate_layer group passes
#       on r3 (the N < 32 double billing of r2 is fixed).
# Raw max|d| values are not compared (BLAS / thread count); a sha256 change of the r3 modules against the
# archive is reported as WARN (a later step that patches them must regenerate causality_tests.json).
# Env from reproduce_cpu.sh: REPO, RES, OUT, T.  Writes only under $OUT/S15.  ~1-2 min.
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S15"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$REPO" || exit 1
if ! python3 -c "import torch, transformers" >/dev/null 2>&1; then
  echo "S15: torch/transformers not importable -> FAIL"; exit 1
fi
rc=0
python3 code/anchor/tests_anchor_gate_r3.py --quick --json "$dst/gate_checks.json" > "$dst/gate.log" 2>&1 || rc=1
python3 code/anchor/tests_fd_anchor_run_r3.py --causality-json "$dst/caus.json" --json "$dst/fd_checks.json" > "$dst/fd.log" 2>&1 || rc=1
python3 code/anchor/tests_theory_identities.py --gate-module anchor_gate_r3 --out "$dst/s68_r3.json" > "$dst/s68_r3.log" 2>&1 || rc=1
grep -E "^FAIL" "$dst/gate.log" "$dst/fd.log" | head -n 20 || true
python3 - "$dst" "$RES/e2e_r3/causality_tests.json" "$REPO" <<'EOF' || rc=1
import hashlib, json, os, sys
dst, arch_path, repo = sys.argv[1:4]
arch = json.load(open(arch_path))
bad = []
g = json.load(open(os.path.join(dst, "gate_checks.json")))
f = json.load(open(os.path.join(dst, "fd_checks.json")))
s = json.load(open(os.path.join(dst, "s68_r3.json")))
if g["passed"] != g["total"]:
    bad.append(f"tests_anchor_gate_r3 {g['passed']}/{g['total']}")
if not f["ok"]:
    bad.append(f"tests_fd_anchor_run_r3 {f['passed']}/{f['total']}")
g4 = [t for t in s["tests"] if t["name"].startswith("gate")]
if not s["summary"]["all_pass"] or not all(t["pass"] for t in g4):
    bad.append("tests_theory_identities (anchor_gate_r3) gate group")
if "gate_layer_N_lt_32_double_billing" in [d["id"] for d in s["known_defects"]]:
    bad.append("N < 32 double billing reappeared")
new = json.load(open(os.path.join(dst, "caus.json")))["records"]
old = arch["model_level"]["records"]
key = lambda r: (r["model"], r["p"], r["arm"])
verdict = lambda r: (r["kind"], r["logits_torch_equal"], r["kv_torch_equal_all_layers"],
                     r["n_changed_gt_1e5"] >= 1, r["layer0_kv_max"] == 0.0)
N, O = {key(r): r for r in new}, {key(r): r for r in old}
if set(N) != set(O):
    bad.append(f"model-level record set differs: {sorted(set(N) ^ set(O))}")
diff = [k for k in O if k in N and verdict(N[k]) != verdict(O[k])]
if diff:
    bad.append(f"model-level verdicts differ from the archive: {diff}")
for f_, h in arch["source_sha256"].items():
    if f_.startswith("code/anchor/") and f_.endswith("_r3.py"):
        cur = hashlib.sha256(open(os.path.join(repo, f_), "rb").read()).hexdigest()
        if cur != h:
            print(f"S15: WARN {f_} sha256 {cur[:12]} != archived {h[:12]} (regenerate results/e2e_r3/causality_tests.json)")
if bad:
    print("S15: FAIL", bad)
    sys.exit(1)
print(f"S15: gate_r3 {g['passed']}/{g['total']} (quick), fd_r3 {f['passed']}/{f['total']}, "
      f"S68 gate group on r3 {sum(t['pass'] for t in g4)}/{len(g4)}, {len(O)} model-level verdicts == archive -> PASS")
EOF
exit $rc
