#!/usr/bin/env python3
"""Plan step S34: write results/round1/S34/gpu_ledger.json and append the S34 hold to the pod's entry in the shared
code/runpod/ledger_e2e_r3.json (S19 rule: steps that reuse a pod append their hold to that pod's `steps`, no new
entry with created_iso, so nothing is counted twice).

  python3 code/round1/S34/write_gpu_ledger.py --pod y46h0y5dlsciei --acquired 2026-09-25T05:58:21Z \
      --released <iso> --env results/round1/S34/pod/env.json --work "..." [--no-shared]
"""
import argparse, datetime as dt, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SHARED = os.path.join(REPO, "code", "runpod", "ledger_e2e_r3.json")
OUT = os.path.join(REPO, "results", "round1", "S34", "gpu_ledger.json")


def t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod", required=True)
    ap.add_argument("--acquired", required=True)
    ap.add_argument("--released", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--cost-per-hr", type=float, default=3.49)
    ap.add_argument("--no-shared", action="store_true")
    a = ap.parse_args()
    env = json.load(open(os.path.join(REPO, a.env)))
    hours = (t(a.released) - t(a.acquired)).total_seconds() / 3600.0
    gh = round(hours * a.gpus, 4)
    hold = dict(step="S34", acquired_iso=a.acquired, released_iso=a.released, gpu_hours_held=gh, work=a.work)
    versions = {k: env.get(k) for k in ("torch", "torch_cuda", "cudnn", "transformers", "huggingface_hub", "numpy",
                                        "python", "driver", "gpu_smi", "hostname")}
    led = dict(
        note="GPU ledger of plan step S34 (pod-hours x GPUs while held by S34).",
        cap_gpu_h=2.1, cap_rule="1.5 x plan estimate (1.4 GPU-h), pod-hours x GPUs while held",
        gpu_hours_total=gh, never_stopped_or_terminated=True,
        pods=[dict(pod_id=a.pod, gpu=(env.get("gpu_torch") or [None])[0], gpu_count=a.gpus, cloud="SECURE",
                   cost_per_hr=a.cost_per_hr, usd_held=round(hours * a.cost_per_hr, 2),
                   image="runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster",
                   created_by="S19 (reused from the shared pool; setup marker present and versions matched)",
                   holds=[hold], gpu_hours_held=gh, versions=versions,
                   state="released to the shared pool (RUNNING, idle); awaiting the user's decision to terminate")],
        compute_note=("unit compute time is in the unit JSONs (timing); the rest of the held time is pod prep, model "
                      "loading, polling gaps and downloads"))
    with open(OUT, "w") as f:
        json.dump(led, f, indent=1, sort_keys=True)
        f.write("\n")
    if not a.no_shared:
        sh = json.load(open(SHARED))
        for p in sh["pods"]:
            if p["pod_id"] == a.pod:
                p.setdefault("steps", [])
                if not any(h.get("step") == "S34" and h.get("acquired_iso") == a.acquired for h in p["steps"]):
                    p["steps"].append(hold)
                break
        else:
            raise SystemExit(f"pod {a.pod} not in {SHARED}")
        tmp = SHARED + ".tmp"
        with open(tmp, "w") as f:
            json.dump(sh, f, indent=1)          # the shared file's existing layout (indent 1, key order kept)
        os.replace(tmp, SHARED)
    print(json.dumps(dict(gpu_hours=gh, usd=round(hours * a.cost_per_hr, 2)), indent=1))


if __name__ == "__main__":
    main()
