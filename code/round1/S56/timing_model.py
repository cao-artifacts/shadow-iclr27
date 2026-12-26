#!/usr/bin/env python3
"""S56 per-unit GPU seconds for the budget of the addendum (17a 6.5: "按 S33 实测单位耗时重算的 GPU-h").

  python3 code/round1/S56/timing_model.py --out results/round1/S56/timing.json [--mistral-smoke smoke.json]

Per model and arm, unit time (H100, prefill incl. the in-layer dense reference, plus greedy decoding) is fitted as
t(N) = c2 N^2 + c1 N + c0 on archived H100 units (least squares; all fits have RMSE <= .6 s):
  exact                 S19 H100 repro units (results/e2e_r3/repro_smoke/main)       [20 per model]
  fixed_mean_1/4@a4     max of the S19 H100 repro fit and the e2e_r2 fit            [20 / 200]
  fixed_mean_1/4@prog4  S33 units (H100)                                             [200]
  fixed_mean_1/4        e2e_r2 units                                                 [200]
Mistral-7B-v0.3 has the head geometry of Qwen3-8B (32 query heads, 8 KV heads, head_dim 128, hidden 4096) and 32
instead of 36 layers: its curves are Qwen3's times 32/36 (17a sec. 7), checked against the S56 smoke (its
fixed_mean_1@a4 units vs the S19 H100 Qwen3 fixed_mean_1/1@a4 units of the same task and length).
The per-task seconds are the fitted curve averaged over the lengths N of that task's confirm items
(data/wl_fresh/MANIFEST.json order; every confirm item, so the mean does not depend on n).
"""
import argparse
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results")
RUNS = {"llama": ("fd_llama3b_16k", "fd_llama3b_16k_fresh"), "qwen": ("fd_qwen8b_16k", "fd_qwen8b_16k_fresh"),
        "mistral": (None, "fd_mistral7b_16k_fresh")}
TASKS = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "trec", "passage_retrieval_en", "vt"]
MISTRAL_VS_QWEN = 32 / 36


def fit(files):
    X, y = [], []
    for p in files:
        r = json.load(open(p))
        X.append(r["N"])
        y.append(r["timing"]["total_s"])
    X, y = np.asarray(X, float), np.asarray(y, float)
    A = np.stack([X ** 2, X, np.ones_like(X)], 1)
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return dict(coef=[float(v) for v in c], n=int(len(y)), rmse=float(np.sqrt(np.mean((A @ c - y) ** 2))),
                files=os.path.relpath(os.path.dirname(files[0]), REPO) if files else None)


def ev(f, N):
    c = f["coef"]
    return c[0] * N * N + c[1] * N + c[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mistral-smoke")
    a = ap.parse_args()
    man = json.load(open(os.path.join(REPO, "data", "wl_fresh", "MANIFEST.json")))
    fits = {}
    for m, (dev, _) in RUNS.items():
        if dev is None:
            continue
        g = lambda pat: sorted(glob.glob(os.path.join(RES, pat.format(run=dev))))
        fits[m] = {
            "exact": [fit(g("e2e_r3/repro_smoke/main/{run}/*.exact.json"))],
            "fixed_mean_1/4@a4": [fit(g("e2e_r3/repro_smoke/main/{run}/*.fixed_mean_1-4_a4.json")),
                                  fit(g("e2e_r2/{run}/*.fixed_mean_1-4_a4.json"))],
            "fixed_mean_1/4@prog4": [fit(g("e2e_r3/{run}/*.fixed_mean_1-4_prog4.json"))],
            "fixed_mean_1/4": [fit(g("e2e_r2/{run}/*.fixed_mean_1-4.json"))],
        }
    out = dict(step="S56", doc=__doc__.split("\n\n")[1], fits=fits, mistral_vs_qwen=MISTRAL_VS_QWEN,
               mean_N={}, seconds_per_unit={})
    for m, (dev, run) in RUNS.items():
        src = m if dev else "qwen"
        scale = 1.0 if dev else MISTRAL_VS_QWEN
        out["mean_N"][m] = {}
        out["seconds_per_unit"][m] = {}
        for t in TASKS:
            ids = man["runs"][run]["tasks"][t]["confirm"]
            Ns = [int(np.load(os.path.join(REPO, "data", "wl_fresh", run, s + ".npy"), mmap_mode="r").shape[0])
                  for s in ids]
            out["mean_N"][m][t] = float(np.mean(Ns))
            for arm, fl in fits[src].items():
                sec = float(np.mean([max(ev(f, N) for f in fl) for N in Ns])) * scale
                out["seconds_per_unit"][m].setdefault(arm, {})[t] = sec
    if a.mistral_smoke:
        sm = json.load(open(a.mistral_smoke))
        chk = {}
        qn = {}
        for p in glob.glob(os.path.join(RES, "e2e_r3/repro_smoke/noise/fd_qwen8b_16k/*.json")):
            r = json.load(open(p))
            qn.setdefault(r["workload"], []).append((r["N"], r["timing"]["total_s"]))
        for sid, r in sm["inputs"].items():
            wl = r["workload"]
            q = [t for N, t in qn.get(wl, []) if N == r["N"]] or [t for N, t in qn.get(wl, [])]
            chk[sid] = dict(N=r["N"], mistral_fm1_a4_s=r["fixed_mean_1_a4"]["timing"]["total_s"],
                            qwen_fm1_a4_same_task_s=float(np.mean(q)) if q else None)
            if q:
                chk[sid]["ratio"] = chk[sid]["mistral_fm1_a4_s"] / chk[sid]["qwen_fm1_a4_same_task_s"]
        out["mistral_check"] = chk
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({m: {arm: {t: round(v, 2) for t, v in d.items()} for arm, d in s.items()}
                      for m, s in out["seconds_per_unit"].items()}, indent=1))
    if a.mistral_smoke:
        print(json.dumps(out["mistral_check"], indent=1))


if __name__ == "__main__":
    main()
