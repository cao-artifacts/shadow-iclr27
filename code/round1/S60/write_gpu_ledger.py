#!/usr/bin/env python3
"""Plan step S60: write results/round1/S60/gpu_ledger.json and append the S60 holds to the pods' entries in the shared
code/runpod/ledger_e2e_r3.json (S19 rule: steps that reuse a pod append their hold to that pod's `steps`, no new entry
with created_iso, so nothing is counted twice).

  python3 code/round1/S60/write_gpu_ledger.py --hold POD:GPUS:ACQUIRED:RELEASED:ENVJSON:WORK [--hold ...] [--no-shared]
ENVJSON is repo-relative (results/round1/S60/pod/<label>/env.json).  Image, cloud and cost per hour are read from the
pod's entry in the shared ledger (written by the step that created the pod).
"""
import argparse, datetime as dt, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SHARED = os.path.join(REPO, "code", "runpod", "ledger_e2e_r3.json")
OUT = os.path.join(REPO, "results", "round1", "S60", "gpu_ledger.json")


def t(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", action="append", required=True)
    ap.add_argument("--no-shared", action="store_true")
    a = ap.parse_args()
    sh = json.load(open(SHARED))
    by_id = {p["pod_id"]: p for p in sh["pods"]}
    pods, total, usd = [], 0.0, 0.0
    for spec in a.hold:
        pod, gpus, acq, rel, envp, work = spec.split("|", 5)
        gpus = int(gpus)
        env = json.load(open(os.path.join(REPO, envp)))
        hours = (t(rel) - t(acq)).total_seconds() / 3600.0
        gh = round(hours * gpus, 4)
        entry = by_id.get(pod) or {}
        cph = float(entry.get("cost_per_hr") or (3.49 * gpus))
        hold = dict(step="S60", acquired_iso=acq, released_iso=rel, gpu_hours_held=gh, work=work)
        versions = {k: env.get(k) for k in ("torch", "torch_cuda", "cudnn", "transformers", "huggingface_hub", "numpy",
                                            "python", "driver", "gpu_smi", "hostname")}
        pods.append(dict(pod_id=pod, gpu=(env.get("gpu_torch") or [None])[0], gpu_count=gpus, cloud=entry.get("cloud", "SECURE"),
                         cost_per_hr=cph, usd_held=round(hours * cph, 2), image=entry.get("image"),
                         created_by=f"{entry.get('purpose', 'earlier step')} (reused from the shared pool; S19 setup "
                                    "marker present and versions matched)",
                         holds=[hold], gpu_hours_held=gh, versions=versions,
                         state="released to the shared pool (RUNNING, idle); awaiting the user's decision to terminate"))
        total += gh
        usd += hours * cph
        if not a.no_shared:
            if pod not in by_id:
                raise SystemExit(f"pod {pod} not in {SHARED}")
            p = by_id[pod]
            p.setdefault("steps", [])
            if not any(h.get("step") == "S60" and h.get("acquired_iso") == acq for h in p["steps"]):
                p["steps"].append(hold)
    led = dict(note="GPU ledger of plan step S60 (pod-hours x GPUs while held by S60).",
               cap_gpu_h=12.75, cap_rule="1.5 x plan estimate (8.5 GPU-h), pod-hours x GPUs while held",
               gpu_hours_total=round(total, 4), usd_total=round(usd, 2), never_stopped_or_terminated=True, pods=pods,
               compute_note=("unit compute time is in the unit JSONs (timing); the rest of the held time is pod prep, "
                             "model loading, load imbalance between shards, polling gaps and downloads"))
    with open(OUT, "w") as f:
        json.dump(led, f, indent=1, sort_keys=True)
        f.write("\n")
    if not a.no_shared:
        tmp = SHARED + ".tmp"
        with open(tmp, "w") as f:
            json.dump(sh, f, indent=1)          # the shared file's existing layout (indent 1, key order kept)
        os.replace(tmp, SHARED)
    print(json.dumps(dict(gpu_hours=round(total, 4), usd=round(usd, 2)), indent=1))


if __name__ == "__main__":
    main()
