#!/usr/bin/env python3
"""S33 GPU ledger: results/round1/S33/gpu_ledger.json (this step's holds) and the S33 hold intervals in the
shared code/runpod/ledger_e2e_r3.json (pod entries created by S33; gpu_hours stays unset until the user
terminates the pod, as the S19 convention requires).

  python3 code/round1/S33/write_gpu_ledger.py --release lqs6oj3r6eppkh=2026-09-25T06:40:00Z,on2sknub8y5gtp=...
"""
import argparse, datetime as dt, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
PODS = {
    "lqs6oj3r6eppkh": dict(gpu="NVIDIA H100 80GB HBM3", gpu_count=1, cost_per_hr=3.49, acquired="2026-09-25T03:54:52Z",
                           hostname="28a5dfeeb63e", driver="580.126.20",
                           work=("setup (pod_setup.sh); 0b prefix-invariance test (2 models x niah_0/1 x 5 arms x 3 "
                                 "prefills); r3 CPU suites on the pod stack; determinism re-runs of Qwen "
                                 "lb_hotpotqa_17 fixed_mean_1/4 (r3 x2, r2 x1); main shard 0 of 3 (both models)")),
    "on2sknub8y5gtp": dict(gpu="NVIDIA H100 80GB HBM3", gpu_count=2, cost_per_hr=6.98, acquired="2026-09-25T04:04:11Z",
                           hostname="1fe64c3c5961", driver="580.126.09",
                           work="setup (pod_setup.sh); r3 GPU regression (20 archived units); main shards 1 and 2 of 3"),
}
VERS = dict(python="3.12.13", torch="2.13.0+cu129", torch_cuda="12.9", cudnn=92000, transformers="4.57.6",
            huggingface_hub="0.36.2", numpy="2.5.2")
IMAGE = "runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster"


def hrs(a, b):
    f = lambda s: dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")
    return (f(b) - f(a)).total_seconds() / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True, help="pod=ISO,...")
    ap.add_argument("--extra", default="", help="free-text note")
    a = ap.parse_args()
    rel = dict(x.split("=", 1) for x in a.release.split(","))
    pods, tot, usd = [], 0.0, 0.0
    for pid, p in PODS.items():
        h = hrs(p["acquired"], rel[pid]) * p["gpu_count"]
        u = hrs(p["acquired"], rel[pid]) * p["cost_per_hr"]
        tot += h
        usd += u
        pods.append(dict(pod_id=pid, gpu=p["gpu"], gpu_count=p["gpu_count"], image=IMAGE, cloud="SECURE",
                         cost_per_hr=p["cost_per_hr"], created_by="S33 (podpool acquire)",
                         holds=[dict(step="S33", acquired_iso=p["acquired"], released_iso=rel[pid],
                                     gpu_hours_held=round(h, 4), work=p["work"])],
                         gpu_hours_held=round(h, 4), usd_held=round(u, 2),
                         versions=dict(VERS, driver=[p["driver"]], hostname=p["hostname"]),
                         state="released to the shared pool (RUNNING, idle); never stopped or terminated by S33; "
                               "awaiting the user's decision"))
    led = dict(step="S33", cap_gpu_h=12.45, cap_rule="1.5 x plan estimate (8.3 GPU-h), pod-hours x GPUs while held",
               plan_estimate_gpu_h=8.3, pods=pods, total_gpu_hours_held=round(tot, 4), total_usd_held=round(usd, 2),
               within_cap=bool(tot <= 12.45), note=a.extra)
    out = os.path.join(REPO, "results/round1/S33/gpu_ledger.json")
    json.dump(led, open(out, "w"), indent=1)
    # shared ledger: fill the S33 hold intervals (entries were added when the pods were created)
    sp = os.path.join(REPO, "code/runpod/ledger_e2e_r3.json")
    d = json.load(open(sp))
    for e in d["pods"]:
        if e["pod_id"] in PODS:
            for s in e.get("steps", []):
                if s.get("step") == "S33":
                    s["released_iso"] = rel[e["pod_id"]]
                    s["gpu_hours_held"] = round(hrs(PODS[e["pod_id"]]["acquired"], rel[e["pod_id"]])
                                                * PODS[e["pod_id"]]["gpu_count"], 4)
            e["work_done_iso"] = rel[e["pod_id"]]
            e["state"] = "idle in the shared pool (RUNNING); awaiting the user's decision to terminate"
    tmp = sp + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, sp)
    print(json.dumps(dict(total_gpu_hours_held=led["total_gpu_hours_held"], usd=led["total_usd_held"],
                          within_cap=led["within_cap"]), indent=1))


if __name__ == "__main__":
    main()
