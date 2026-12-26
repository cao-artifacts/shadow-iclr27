#!/usr/bin/env python3
"""Round-1 plan step S55: exact gate -> input selection for the gated arms (runs on the pod or locally).

Rule (registered in results/round1/S55/prereg.json before any unit ran):
  * the exact arm runs on every input of the run (S16: niah/fwe/vt x 40);
  * a task whose exact accuracy (fd_anchor_stats primary metric: `correct`) is < GATE (.30)
    keeps only items 0-9 for the gated arms (structure check, no endpoint);
  * a task with exact accuracy >= GATE keeps items 0..n_task-1, n_task = N_PER_TASK[run];
  * TASKS[run] limits the tasks that get gated arms at all (Tier 3 = niah, fwe only).
Only the exact arm's `correct` fields are read; nothing else.

    python3 select_units.py --exact-dir <dir with <sid>.exact.json> --run fd_llama3b_32k --out sel.json
Writes {"runs": {run: {"seq_ids": [...], "exact_accuracy": {...}, "role": {task: primary|structure}}}}
in the format of code/round1/S19/make_subset_base.py.
"""
import argparse, glob, json, os, re, sys

GATE = 0.30
N_STRUCT = 10
N_PER_TASK = {"fd_llama3b_32k": 40, "fd_qwen8b_32k": 40, "fd_llama3b_64k": 30}
TASKS = {"fd_llama3b_32k": ("niah", "fwe", "vt"), "fd_qwen8b_32k": ("niah", "fwe", "vt"),
         "fd_llama3b_64k": ("niah", "fwe")}
N_INPUTS = 40          # S16: 40 inputs per task and run


def item(seq_id):
    m = re.fullmatch(r"([a-z_0-9]+?)_(\d+)", seq_id)
    if not m:
        raise ValueError(seq_id)
    return m.group(1), int(m.group(2))


def select(exact_rows, run):
    acc, ids = {}, {}
    for r in exact_rows:
        if r.get("arm") != "exact":
            continue
        if not (r.get("validation") or {}).get("passed", False):
            raise SystemExit(f"exact unit {r.get('seq_id')} did not pass validation")
        acc.setdefault(r["workload"], []).append(bool(r["correct"]))
        ids.setdefault(r["workload"], []).append(r["seq_id"])
    for t in TASKS[run]:
        if len(acc.get(t, [])) != N_INPUTS:
            raise SystemExit(f"{run}: exact arm has {len(acc.get(t, []))} {t} units, expected {N_INPUTS}")
    out_ids, role, accuracy = [], {}, {}
    for t in sorted(acc):
        a = sum(acc[t]) / len(acc[t])
        accuracy[t] = a
        if t not in TASKS[run]:
            role[t] = "exact_only"
            continue
        n = N_PER_TASK[run] if a >= GATE else N_STRUCT
        role[t] = "primary" if a >= GATE else "structure"
        keep = sorted((s for s in ids[t] if item(s)[1] < n), key=lambda s: item(s)[1])
        if len(keep) != n:
            raise SystemExit(f"{run}/{t}: {len(keep)} items < {n}")
        out_ids += keep
    return dict(seq_ids=out_ids, exact_accuracy=accuracy, role=role, gate=GATE,
                n_per_task=N_PER_TASK[run], n_structure=N_STRUCT, tasks_gated=list(TASKS[run]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact-dir", required=True)
    ap.add_argument("--run", required=True, choices=sorted(N_PER_TASK))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.exact_dir, "*.exact.json"))):
        with open(p, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    sel = select(rows, a.run)
    doc = {"rule": __doc__.split("Rule")[1].split("Only the")[0].strip(), "runs": {a.run: sel}}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    print(a.run, json.dumps(sel["exact_accuracy"]), json.dumps(sel["role"]), len(sel["seq_ids"]), "gated inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
