#!/usr/bin/env python3
"""Round-1 plan step S55: GPU ledger (results/round1/S55/gpu_ledger.json) and the shared ledger rows.

    python3 code/round1/S55/write_ledger.py --release POD=ISO [--release POD=ISO ...] [--shared]
GPU-hours = (release - acquire) x GPU count while S55 held the pod (pool idle time outside the hold is
not S55's).  --shared also appends the S55 hold intervals to code/runpod/ledger_e2e_r3.json: a `steps`
row for pods already listed there, a new entry (with created_iso) for the pod S55 created, and a
steps-only entry without created_iso for a pool pod created by another step and listed in that step's
own ledger (no double count in s04_budget_schedule.py --spent).
"""
import argparse, datetime as dt, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
IMAGE = "runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster"
PODS = {
    "0y57hpp6jz2hqf": dict(gpu="NVIDIA H200", gpu_count=1, cost_per_hr=4.59, acquired="2026-09-25T05:09:18Z",
                           origin="pool pod created by S19 (listed in ledger_e2e_r3.json)", hostname="8e681200c5c9",
                           driver="570.124.06",
                           work="exact gate for fd_llama3b_64k (120 units); fixed_mean_1/4@a4 on 64K (40 of 60 units: 39 by the main worker, "
                                "1 by a second worker on the same GPU, stopped after 10 min for lack of throughput gain)"),
    "jm4a009y10xutp": dict(gpu="NVIDIA H100 80GB HBM3", gpu_count=1, cost_per_hr=3.49, acquired="2026-09-25T05:17:39Z",
                           created="2026-09-25T05:17:39Z", origin="created by S55 through podpool.py (S19 setup run by S55)",
                           hostname="7b783883b32f", driver="580.126.09",
                           work="S19 setup; fd_llama3b_32k exact (120), fixed_mean_1/4@a4 (90), fixed_abs_4096@a4 (90); "
                                "64K fixed_mean_1/4@a4 helper slices (7 + 2 units)"),
    "tmf52l5xmcixp3": dict(gpu="NVIDIA H100 80GB HBM3", gpu_count=1, cost_per_hr=3.49, acquired="2026-09-25T06:01:17Z",
                           origin="idle pool pod created by S45 (listed in results/round1/S45/gpu_ledger.json); S19 env present",
                           hostname="e53aeec56453", driver="580.126.09",
                           work="fd_llama3b_64k fixed_abs_4096@a4 (60 units, reverse order); 64K fixed_mean_1/4@a4 helper slices (7 + 2 units). "
                                "System-site package kernels 0.17.1 (installed by another step) masked with an ImportError stub via PYTHONPATH"),
    "g5oghuldht7dn5": dict(gpu="NVIDIA H100 80GB HBM3", gpu_count=2, cost_per_hr=6.98, acquired="2026-09-25T06:03:02Z",
                           origin="idle pool pod created by S32 (listed in ledger_e2e_r3.json)", hostname="(see unit JSON job field)",
                           driver="580.126.20",
                           work="fd_qwen8b_32k exact (120), fixed_mean_1/4@a4 (90, 2 shards), fixed_abs_4096@a4 (90, 2 shards); "
                                "64K fixed_mean_1/4@a4 helper units (1 per GPU)"),
}
VERSIONS = dict(python="3.12.13", torch="2.13.0+cu129", transformers="4.57.6", huggingface_hub="0.36.2", numpy="2.5.2",
                venv="/workspace/envs/compress (code/round1/S19/pod_setup.sh)")


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="append", default=[], help="POD=ISO")
    ap.add_argument("--shared", action="store_true")
    a = ap.parse_args()
    rel = dict(x.split("=", 1) for x in a.release)
    rows, total = [], 0.0
    for pid, p in PODS.items():
        r = rel.get(pid)
        h = round((t(r) - t(p["acquired"])).total_seconds() / 3600 * p["gpu_count"], 4) if r else None
        total += h or 0.0
        rows.append(dict(pod_id=pid, gpu=p["gpu"], gpu_count=p["gpu_count"], cost_per_hr=p["cost_per_hr"],
                         acquired_iso=p["acquired"], released_iso=r, gpu_hours_held=h, origin=p["origin"],
                         hostname=p["hostname"], driver=p["driver"], image=IMAGE, cloud="SECURE", work=p["work"]))
    doc = dict(step="S55", note="GPU-hours = hold interval x GPU count (pods returned to the pool, still RUNNING; "
                                "never stopped or terminated by S55; termination is the user's decision)",
               cap_gpu_h=24.0, target_gpu_h_decisions_6_2=8.0, total_gpu_hours_held=round(total, 4),
               versions=VERSIONS, pods=rows)
    out = os.path.join(REPO, "results/round1/S55/gpu_ledger.json")
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps(dict(total=round(total, 3), per_pod={r["pod_id"]: r["gpu_hours_held"] for r in rows})))
    if a.shared:
        p = os.path.join(REPO, "code/runpod/ledger_e2e_r3.json")
        led = json.load(open(p))
        have = {e["pod_id"]: e for e in led["pods"]}
        for r in rows:
            step = dict(step="S55", acquired_iso=r["acquired_iso"], released_iso=r["released_iso"],
                        gpu_hours_held=r["gpu_hours_held"], work=r["work"])
            if r["pod_id"] in have:
                e = have[r["pod_id"]]
                e.setdefault("steps", [])
                e["steps"] = [s for s in e["steps"] if s.get("step") != "S55"] + [step]
            else:
                e = dict(pod_id=r["pod_id"], gpu=r["gpu"], gpu_count=r["gpu_count"], image=IMAGE, cloud="SECURE",
                         cost_per_hr=r["cost_per_hr"], purpose="round-1 S55 (32K/64K e2e)", steps=[step],
                         state="idle in the shared pool (RUNNING); awaiting the user's decision to terminate",
                         terminated_iso=None, gpu_hours=None)
                if pid_created := PODS[r["pod_id"]].get("created"):
                    e["created_iso"] = pid_created
                    e["versions"] = dict(VERSIONS, driver=[r["driver"]], hostname=r["hostname"])
                else:
                    e["note"] = ("pool pod created by another step and counted in that step's ledger; created_iso "
                                 "omitted here so s04_budget_schedule.py --spent does not count it twice")
                led["pods"].append(e)
        tmp = p + ".tmp"
        json.dump(led, open(tmp, "w"), indent=1)
        os.replace(tmp, p)
        print("updated", p)


if __name__ == "__main__":
    main()
