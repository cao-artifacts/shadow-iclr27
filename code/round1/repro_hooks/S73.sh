#!/usr/bin/env bash
# S73 hook for code/tools/reproduce_cpu.sh: the S73 options of anchor_gate_r3 / fd_anchor_run_r3
# (block_offset, gate_tail, tail_sum="direct"; round-1 plan step S73).
#   code/round1/S73/tests_s73_options.py --hook (--quick with fewer golden shapes and loop datasets): golden (with the options off every r2 and S15 arm is
#   torch.equal to the S15 version frozen in code/round1/S73/frozen_r3_s15/, gate_layer and tiny-model units),
#   the grid gate_layer uses (single-row perturbations), question-row position = (question_start - o) mod 32 on
#   all 400 e2e inputs, batched vs loop reference, cost vs closed form, single-layer causality at o != 0 and in
#   the gated tail block, gate_tail forced_dense = first block only, tail_sum="direct" on the small-T
#   construction and on S68's gate cases, runner grammar and units.
# Checked: every check passes; the check names and the deterministic tables (grid detection, question-row
# positions, closed-form cost_frac, causality verdicts, S68 case verdicts) equal the archive
# results/round1/S73/s73_checks.json (full run; the --hook run is a subset). Raw max|d| values are not compared.
# A sha256 change of the r3 modules against the archive is reported as WARN.
# Env from reproduce_cpu.sh: REPO, RES, OUT, T.  Writes only under $OUT/S73.  1 thread (tiny tensors).
set -uo pipefail
: "${REPO:?}" "${RES:?}" "${OUT:?}"
dst="$OUT/S73"
mkdir -p "$dst"
# shellcheck disable=SC1091
source "$REPO/code/env.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset S73_MODULE_DIR
cd "$REPO" || exit 1
if ! python3 -c "import torch, transformers" >/dev/null 2>&1; then
  echo "S73: torch/transformers not importable -> FAIL"; exit 1
fi
rc=0
python3 code/round1/S73/tests_s73_options.py --hook --json "$dst/checks.json" > "$dst/tests.log" 2>&1 || rc=1
grep -E "^FAIL" "$dst/tests.log" | head -n 20 || true
python3 - "$dst/checks.json" "$RES/round1/S73/s73_checks.json" "$REPO" <<'EOF' || rc=1
import hashlib, json, os, sys
new_p, arch_p, repo = sys.argv[1:4]
new, arch = json.load(open(new_p)), json.load(open(arch_p))
bad = []
if new["passed"] != new["total"]:
    bad.append(f"{new['total'] - new['passed']} check(s) failed")
arch_names = {c["name"]: c["passed"] for c in arch["checks"]}
missing = [c["name"] for c in new["checks"] if c["name"] not in arch_names]
if missing:
    bad.append(f"check names not in the archive: {missing[:3]}")
nt, at = new["tables"], arch["tables"]
for key in ("grid_detection_N200", "e2e_question_block_by_offset_gate_tail", "e2e_question_rows_current_grid",
            "cost_frac_16384_frac1_4"):
    if nt.get(key) != at.get(key):
        bad.append(f"table {key} differs from the archive")
verd = lambda m: {k: (v.get("all_rows_before_t_torch_equal"), v.get("detected", 0) >= 1 if v.get("kind") == "lookahead" else None,
                      [(c["t"], c["anchor"], c["earlier_rows_max"] > 1e-5, c["before_block_equal"])
                       for c in ((v.get("tail_block") or {}).get("cases") or [])]) for k, v in m.items()}
if verd(nt["causality_matrix_offset"]) != verd(at["causality_matrix_offset"]):
    bad.append("causality verdicts at o != 0 differ from the archive")
s68 = lambda t: {k: (v["pass_prefix"], v["pass_direct"]) for k, v in t["tests"].items()}
if s68(nt["s68_cases_prefix_vs_direct"]) != s68(at["s68_cases_prefix_vs_direct"]):
    bad.append("S68 case verdicts (prefix / direct) differ from the archive")
for p, h in arch["source_sha256"].items():
    if p in ("code/anchor/anchor_gate_r3.py", "code/anchor/fd_anchor_run_r3.py"):
        cur = hashlib.sha256(open(os.path.join(repo, p), "rb").read()).hexdigest()
        if cur != h:
            print(f"S73: WARN {p} sha256 {cur[:12]} != archived {h[:12]} (re-run the S73 and S15 suites and re-archive)")
if bad:
    print("S73: FAIL", bad)
    sys.exit(1)
print(f"S73: {new['passed']}/{new['total']} checks (--hook), names/tables/verdicts == archive -> PASS")
EOF
exit $rc
