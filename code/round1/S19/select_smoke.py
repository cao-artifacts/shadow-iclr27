#!/usr/bin/env python3
"""Round-1 plan step S19: choose the cross-pod smoke subset (CPU, reads results/e2e_r2 only).

Rule (reviews/round1_steps.md S19, method 5): per model 20 seq_ids, 4 per task (fwe, niah, vt,
lb_hotpotqa, lb_2wikimqa). Preferred: seqs whose archived `exact` and `fixed_mean_1/4@a4` preds
differ, at most 2 per task; the rest are seqs whose preds agree. Within each group the order is a
fixed hash order (sha256 of "S19|<run>|<seq_id>"), so the choice does not depend on file order or
on the smoke outcome. At least 4 units per (model, arm) must come from the H200 pod
(host 484b4c88e4b0 in the unit `job` field; pod B of code/runpod/ledger_e2e_r2b.json); if the
hash order gives fewer, H200 seqs are moved to the front of the agreeing group and the choice is
redone (recorded as `h200_forced`).

    python3 code/round1/S19/select_smoke.py --out results/round1/S19/smoke_selection.json
"""
import argparse, glob, hashlib, json, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
TASKS = ("fwe", "niah", "vt", "lb_hotpotqa", "lb_2wikimqa")
ARMS = {"exact": "exact", "fixed_mean_1/4@a4": "fixed_mean_1-4_a4", "fixed_mean_1/4": "fixed_mean_1-4"}
H200_HOST = "484b4c88e4b0"
H100_HOST = "9aca1a931e41"


def hkey(run, sid):
    return hashlib.sha256(f"S19|{run}|{sid}".encode()).hexdigest()


def load(run):
    rows = {}
    for p in sorted(glob.glob(os.path.join(REPO, "results/e2e_r2", run, "*.exact.json"))):
        sid = os.path.basename(p)[: -len(".exact.json")]
        units = {}
        for arm, fn in ARMS.items():
            d = json.load(open(os.path.join(REPO, "results/e2e_r2", run, f"{sid}.{fn}.json")))
            host = d["job"].split("/")[0]
            assert host in (H100_HOST, H200_HOST), d["job"]
            units[arm] = dict(pred=d["pred"], correct=d["correct"], job=d["job"],
                              gpu="H200" if host == H200_HOST else "H100")
        rows[sid] = dict(seq_id=sid, workload=json.load(open(p))["workload"], units=units,
                         differ=units["exact"]["pred"] != units["fixed_mean_1/4@a4"]["pred"])
    return rows


def choose(run, rows, h200_first=False):
    sel = []
    for t in TASKS:
        cand = [r for r in rows.values() if r["workload"] == t]
        diff = sorted((r for r in cand if r["differ"]), key=lambda r: hkey(run, r["seq_id"]))
        same = sorted((r for r in cand if not r["differ"]), key=lambda r: hkey(run, r["seq_id"]))
        if h200_first:
            nh = lambda r: -sum(u["gpu"] == "H200" for u in r["units"].values())  # noqa: E731
            same.sort(key=nh)
            diff.sort(key=nh)
        pick = diff[:2]
        pick += same[: 4 - len(pick)]
        if len(pick) < 4:                      # fewer than 2 agreeing seqs: fill from differing
            pick += diff[2: 2 + 4 - len(pick)]
        assert len(pick) == 4, (run, t)
        sel += pick
    return sel


def h200_counts(sel):
    return {arm: sum(r["units"][arm]["gpu"] == "H200" for r in sel) for arm in ARMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S19/smoke_selection.json"))
    a = ap.parse_args()
    res = dict(step="S19", rule=__doc__.strip().splitlines()[2:10], h200_host=H200_HOST,
               h100_host=H100_HOST, runs={})
    for run in RUNS:
        rows = load(run)
        assert len(rows) == 200, (run, len(rows))
        sel, forced = choose(run, rows), False
        if min(h200_counts(sel).values()) < 4:
            sel, forced = choose(run, rows, h200_first=True), True
        cnt = h200_counts(sel)
        assert min(cnt.values()) >= 4, cnt
        res["runs"][run] = dict(
            seq_ids=[r["seq_id"] for r in sel], n=len(sel), h200_forced=forced,
            h200_units_per_arm=cnt, n_differ=sum(r["differ"] for r in sel),
            differ_available={t: sum(r["differ"] for r in rows.values() if r["workload"] == t) for t in TASKS},
            rows=sel)
        print(run, "differ", res["runs"][run]["n_differ"], "H200 units", cnt, "forced", forced)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
