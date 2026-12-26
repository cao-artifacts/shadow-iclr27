#!/usr/bin/env python3
"""S56 GPU ledger: results/round1/S56/gpu_ledger.json from the pod-pool events, the pod status logs and the units.

  python3 code/round1/S56/write_gpu_ledger.py [--registry .runpod/registry.json] [--pull results/round1/S56/pod_pull]
      [--units results/e2e_fresh] [--binding results/round1/S56/binding.json] [--out results/round1/S56/gpu_ledger.json]
      [--shared code/runpod/ledger_e2e_r3.json]

Estimate method (per pod; all times UTC, from files, nothing typed in by hand):
  * held (primary, the S56 cap rule "pod-hours x GPUs while held"): from the S56 `reuse` event in .runpod/registry.json
    to the S56 `release` event of that pod, or, for a pod that S56 never released, to the `terminate_all` event
    (the pod stayed assigned to S56 until it was terminated);
  * work window: from the S56 `reuse` event to the last EXIT line of logs/status (last job on that pod);
  * process time: per GPU index, the union of the START..EXIT intervals of logs/status (worker processes, incl. model
    loading), summed over GPUs;
  * unit time: sum of `timing.total_s` over the confirmation units that ran on the pod (unit `job` host name), i.e.
    prefill + decode of the units, no model loading; compared with the registered prediction (binding
    seconds_per_unit x units, before the 1.195 overhead factor).
USD = held hours x the pod's cost_per_hr in the registry.  With --shared, the S56 hold intervals are appended to the
`steps` of the four pods in the shared ledger (nothing else there is changed; pod-level gpu_hours stay as they are).
"""
import argparse
import collections
import datetime as dt
import glob
import json
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
IMAGE = "runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster"
VERS = dict(python="3.12.13", torch="2.13.0+cu129", torch_cuda="12.9", transformers="4.57.6",
            huggingface_hub="0.36.2", numpy="2.5.2")
MODEL_OF = {"fd_llama3b_16k_fresh": "llama", "fd_qwen8b_16k_fresh": "qwen", "fd_mistral7b_16k_fresh": "mistral"}
WORK = {
    "tmf52l5xmcixp3": ("golden regression (30 archived units: Llama sequential, Qwen two processes on one GPU for the "
                       "throughput check; a first attempt at 07:57Z exited on the kernels 0.17.1 import error and was "
                       "rerun with an ImportError stub on PYTHONPATH); Mistral download; confirmation slot 0 (part p0 "
                       "of Qwen, Llama, Mistral)"),
    "g5oghuldht7dn5": ("Mistral-7B-v0.3 download; GPU smoke of step 0 (two tries); Mistral exact pilot (140 units, two "
                       "GPUs); confirmation slots 1 and 2 (parts p1, p2; one per GPU)"),
    "0y57hpp6jz2hqf": ("new-family exact pilot on Llama and Qwen (80 units); Mistral download; smoke determinism "
                       "diagnostic (native sdpa twice vs interface twice); confirmation slot 3 (part p3)"),
    "jm4a009y10xutp": "Mistral download; confirmation slot 4 (part p4)",
}


def ts(s):
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def hours(a, b):
    return (b - a).total_seconds() / 3600


def union_len(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += (cur_e - cur_s).total_seconds()
    return tot


def parse_status(path):
    """logs/status: 'START <job> gpu=<i> <iso>' / 'EXIT <job> <rc> <iso>'."""
    start, jobs = {}, []
    for line in open(path):
        p = line.split()
        if len(p) < 4:
            continue
        if p[0] == "START":
            start[p[1]] = (int(p[2].split("=")[1]), ts(p[3]))
        elif p[0] == "EXIT" and p[1] in start:
            g, t0 = start.pop(p[1])
            jobs.append(dict(job=p[1], gpu=g, start=t0, end=ts(p[3]), rc=int(p[2])))
    return jobs


def driver_of(pod_dir):
    for f in ("prep_confirm.log", "prep_mistral.log"):
        p = os.path.join(pod_dir, "logs", f)
        if os.path.exists(p):
            for line in open(p):
                q = [x.strip() for x in line.split(",")]
                if len(q) == 5 and q[1].startswith("NVIDIA"):
                    return q[1], q[4]
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default=os.path.join(REPO, ".runpod/registry.json"))
    ap.add_argument("--pull", default=os.path.join(REPO, "results/round1/S56/pod_pull"))
    ap.add_argument("--units", default=os.path.join(REPO, "results/e2e_fresh"))
    ap.add_argument("--binding", default=os.path.join(REPO, "results/round1/S56/binding.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "results/round1/S56/gpu_ledger.json"))
    ap.add_argument("--shared", help="append the S56 holds to this shared ledger (code/runpod/ledger_e2e_r3.json)")
    a = ap.parse_args()
    reg = json.load(open(a.registry))
    B = json.load(open(a.binding))
    ev = reg["events"]
    term = [ts(e["t"]) for e in ev if e["ev"] == "terminate_all"]
    term = term[0] if term else None
    # unit time per host and predicted unit time (binding seconds_per_unit, H100 fits, no overhead factor)
    unit_s = collections.Counter()
    pred_s = collections.Counter()
    n_units = collections.Counter()
    spu = B["budget"]["seconds_per_unit"]
    for run, m in MODEL_OF.items():
        for p in glob.glob(os.path.join(a.units, run, "*.json")):
            r = json.load(open(p))
            host = str(r.get("job", "")).split("/")[0]
            unit_s[host] += float(r["timing"]["total_s"])
            pred_s[host] += spu[m][r["arm"]][r["workload"]]
            n_units[host] += 1
    pods, tot = [], collections.Counter()
    for pid in WORK:
        info = reg["pods"][pid]
        acq = [ts(e["t"]) for e in ev if e.get("pod") == pid and e.get("step") == "S56" and e["ev"] in ("reuse", "create")]
        rel = [ts(e["t"]) for e in ev if e.get("pod") == pid and e.get("step") == "S56" and e["ev"] == "release"]
        t0 = min(acq)
        if rel:
            t1, end_kind = max(rel), "S56 release event"
        else:
            t1, end_kind = term, "terminate_all event (never released by S56)"
        jobs = parse_status(os.path.join(a.pull, pid, "logs", "status"))
        last_exit = max(j["end"] for j in jobs)
        by_gpu = collections.defaultdict(list)
        for j in jobs:
            by_gpu[j["gpu"]].append((j["start"], j["end"]))
        proc_h = sum(union_len(v) for v in by_gpu.values()) / 3600
        conf = [j for j in jobs if j["job"].startswith("confirm.")]
        hosts = sorted({str(json.load(open(p)).get("job", "")).split("/")[0]
                        for d in glob.glob(os.path.join(a.pull, pid, "out", "confirm", "*"))
                        for p in sorted(glob.glob(os.path.join(d, "*.json")))[:1]})
        g = int(info["gpus"])
        gpu_name, drv = driver_of(os.path.join(a.pull, pid))
        held = hours(t0, t1) * g
        work = hours(t0, last_exit) * g
        u_h = sum(unit_s[h] for h in hosts) / 3600
        p_h = sum(pred_s[h] for h in hosts) / 3600
        after = None
        if rel and term:
            after = dict(from_iso=iso(max(rel)), to_iso=iso(term), gpu_hours=round(hours(max(rel), term) * g, 4),
                         note="idle in the shared pool after the S56 release until terminate_all; not charged to S56")
        pods.append(dict(
            pod_id=pid, gpu=info["gpu_type"], gpu_count=g, gpu_reported=gpu_name, image=IMAGE, cloud="SECURE",
            cost_per_hr=info["cost_per_hr"], created_iso=info["created"],
            created_by="another step (pool pod reused by S56); history " + ", ".join(info["history"]),
            s56_acquired_iso=iso(t0), s56_end_iso=iso(t1), s56_end_kind=end_kind, last_job_exit_iso=iso(last_exit),
            gpu_hours_held=round(held, 4), gpu_hours_work_window=round(work, 4),
            gpu_hours_process=round(proc_h, 4), gpu_hours_unit_compute=round(u_h, 4),
            gpu_hours_unit_predicted=round(p_h, 4),
            unit_count=sum(n_units[h] for h in hosts), unit_hosts=hosts,
            confirmation_jobs=[dict(job=j["job"].split(".", 1)[1].rsplit(".", 1)[0], gpu=j["gpu"],
                                    start_iso=iso(j["start"]), end_iso=iso(j["end"]), rc=j["rc"]) for j in conf],
            other_jobs=[dict(job=j["job"], gpu=j["gpu"], start_iso=iso(j["start"]), end_iso=iso(j["end"]), rc=j["rc"])
                        for j in jobs if not j["job"].startswith("confirm.")],
            usd_held=round(hours(t0, t1) * info["cost_per_hr"], 2),
            after_release=after, work=WORK[pid],
            versions=dict(VERS, driver=[drv], hostname=hosts[0] if len(hosts) == 1 else hosts),
            state=f"terminated {iso(term)} (terminate_all, user authorization; .runpod/registry.json)" if term else None))
        for k, v in (("held", held), ("work", work), ("proc", proc_h), ("unit", u_h), ("pred", p_h),
                     ("usd", hours(t0, t1) * info["cost_per_hr"])):
            tot[k] += v
    led = dict(
        step="S56", cap_gpu_h=B["cap_gpu_h"], cap_rule="1.5 x plan estimate (20 GPU-h), pod-hours x GPUs while held",
        plan_estimate_gpu_h=20.0, frozen_estimate_gpu_h=dict(
            spent_before_freeze=B["spent_before_freeze_gpu_h"], confirmation_with_overhead=round(B["budget"]["gpu_h_final"], 4),
            reserve_upload_load_pull=1.0, overhead_factor=B["budget"]["overhead_factor"]),
        method=("held = S56 reuse event -> S56 release event, or -> terminate_all for pods S56 never released "
                "(.runpod/registry.json), x GPUs (primary; cap rule); work window = reuse -> last EXIT in logs/status; "
                "process = union of START..EXIT per GPU (logs/status); unit compute = sum of unit timing.total_s by unit "
                "host; predicted = binding seconds_per_unit x units (no overhead factor)"),
        window=dict(first_acquire_iso=min(p["s56_acquired_iso"] for p in pods),
                    last_job_exit_iso=max(p["last_job_exit_iso"] for p in pods),
                    terminate_all_iso=iso(term) if term else None),
        pods=pods,
        total_gpu_hours_held=round(tot["held"], 4), total_gpu_hours_work_window=round(tot["work"], 4),
        total_gpu_hours_process=round(tot["proc"], 4), total_gpu_hours_unit_compute=round(tot["unit"], 4),
        total_gpu_hours_unit_predicted=round(tot["pred"], 4), total_usd_held=round(tot["usd"], 2),
        within_cap=bool(tot["held"] <= B["cap_gpu_h"]),
        note=("All four pods were terminated by the terminate_all event (user authorization) after the data were pulled "
              "and verified; S56 never stopped or terminated a pod itself. Hosts: unit `job` field; the H200 pod "
              "(0y57hpp6jz2hqf) ran part p3 of every model."))
    json.dump(led, open(a.out, "w"), indent=1)
    if a.shared:
        d = json.load(open(a.shared))
        for e in d["pods"]:
            p = next((x for x in pods if x["pod_id"] == e["pod_id"]), None)
            if p is None:
                continue
            steps = [s for s in e.setdefault("steps", []) if s.get("step") != "S56"]
            steps.append(dict(step="S56", acquired_iso=p["s56_acquired_iso"], released_iso=p["s56_end_iso"],
                              released_kind=p["s56_end_kind"], gpu_hours_held=p["gpu_hours_held"], work=p["work"]))
            e["steps"] = steps
        tmp = a.shared + ".tmp"
        json.dump(d, open(tmp, "w"), indent=1)
        os.replace(tmp, a.shared)
    print(json.dumps(dict(total_gpu_hours_held=led["total_gpu_hours_held"],
                          work_window=led["total_gpu_hours_work_window"], process=led["total_gpu_hours_process"],
                          unit=led["total_gpu_hours_unit_compute"], predicted=led["total_gpu_hours_unit_predicted"],
                          usd=led["total_usd_held"], within_cap=led["within_cap"],
                          per_pod={p["pod_id"]: (p["gpu_hours_held"], p["gpu_hours_work_window"], p["gpu_hours_process"],
                                                 p["gpu_hours_unit_compute"]) for p in pods}), indent=1))


if __name__ == "__main__":
    main()
