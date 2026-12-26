#!/bin/bash
# Round-1 plan step S19, method 3-4 (runs ON THE POD after pod_setup.sh):
#   - sha256 of the 4 provenance files (fd_anchor_run.py, anchor_gate.py, fulldepth.py,
#     fulldepth_models.py) as they sit in the flattened code dir /runpod-volume/h2e2e/code,
#     compared with docs/provenance/code_versions.md (= the value recorded in all 3200 e2e_r2 units);
#   - the archived tests_anchor_gate.py and tests_fd_anchor_run.py, run on the pod with the pinned
#     venv (transformers 4.57.6), exit codes recorded.
# Output: /runpod-volume/iclr_rank/s19/pod_checks.json (+ logs/test_*.log). Exit 0 = all pass.
set -uo pipefail
S=/runpod-volume/iclr_rank/s19
C=/runpod-volume/h2e2e/code
PY=/workspace/envs/compress/bin/python
mkdir -p "$S/logs"
T=$(mktemp -d)
cd "$T"
export HF_HOME=/workspace/hf TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 TMPDIR="$T"
"$PY" "$C/tests_anchor_gate.py" > "$S/logs/test_anchor_gate.log" 2>&1; rc1=$?
"$PY" "$C/tests_fd_anchor_run.py" > "$S/logs/test_fd_anchor_run.log" 2>&1; rc2=$?
"$PY" - "$S" "$C" "$rc1" "$rc2" <<'PY'
import hashlib, json, os, sys
S, C, rc1, rc2 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
want = {  # docs/provenance/code_versions.md section 2 (= provenance.source_sha256 of all e2e_r2 units)
    "fd_anchor_run.py": "50d1b854ac3dfcf8de77762746a2f7f79859ab41f31e3f15733844d3ec1374bb",
    "anchor_gate.py": "80b25fcc187c518f49ead90e42ffd05950236c9082a4508a2eddb607684102e9",
    "fulldepth.py": "2e52f0f13ea7a893353c6d15f7f6c9d07edffa31c5a6ced7e5da99d2178a0992",
    "fulldepth_models.py": "dabbc95111c2f3c9c906734d14f5c2517083d2aaf1981dcd8d6b7cdfdbb37be7",
    "tests_anchor_gate.py": "1f5591b46317c800c66a1620852f623f6679e945ca7c0958252479c8a918c3d7",
    "tests_fd_anchor_run.py": "5039a9e860c47a2ec4963690a7028a73252aa517a938eea6eb4553f48b7c7ce0",
}
def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()
rows = {f: dict(want=w, got=sha(os.path.join(C, f)), ok=sha(os.path.join(C, f)) == w) for f, w in want.items()}
tail = lambda p: open(p, encoding="utf-8", errors="replace").read().strip().splitlines()[-3:]
rep = dict(sha=rows, sha_ok=all(r["ok"] for r in rows.values()),
           tests=dict(tests_anchor_gate=dict(rc=rc1, tail=tail(f"{S}/logs/test_anchor_gate.log")),
                      tests_fd_anchor_run=dict(rc=rc2, tail=tail(f"{S}/logs/test_fd_anchor_run.log"))),
           uses_real_gate="gate=anchor_gate）" in open(f"{S}/logs/test_fd_anchor_run.log", encoding="utf-8").read())
rep["all_ok"] = rep["sha_ok"] and rc1 == 0 and rc2 == 0 and rep["uses_real_gate"]
json.dump(rep, open(f"{S}/pod_checks.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(rep, indent=1, ensure_ascii=False))
sys.exit(0 if rep["all_ok"] else 1)
PY
