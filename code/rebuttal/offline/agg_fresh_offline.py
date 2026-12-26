"""Aggregate the three offline analyzers on the fresh pod captures (WP-D2): Set A (frozen fresh inputs) and Set B
(new-book synthetic inputs), Llama-3.2-3B, Qwen3-8B-Base, Mistral-7B-v0.3.

    source code/env.sh
    python3 code/rebuttal/offline/agg_fresh_offline.py \
        --root results/rebuttal/fresh_struct/pod_run/out --prereg code/rebuttal/fresh_struct/prereg.json \
        --out results/rebuttal/offline/fresh [--workers 6]

Items, tasks and expected window counts come from the frozen prereg (expected.windows["<analyzer>.<collection>.<model>"]);
every row set is checked with common.check_complete before any statistic (exact clusters = items x tasks, one row per
(layer, head, window) unit, same units in every cluster, exact row count). Levels reported:
  W5 norms128   setA.all (80 inputs), setA.filler_independent (fwe + LongBench, 48 inputs), setB.all (48 inputs)
  W1 qrow       setA.all (synthetic niah/vt/fwe, 48 inputs), setA.fwe (filler-independent synthetic task, 16), setB.all (48)
  W3 fastcfg    setA only (it ran only there): late:128 windows of all tasks (80) and of fwe + LongBench (48); question
                rows of the synthetic late:128 windows (48) and of fwe (16)
Statistics: the archived aggregators' functions unchanged (capagg b4 scheme, multi_cluster_boot, S27 m_eps machinery).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C                                     # noqa: E402

MODELS = ("llama", "qwen", "mistral")
COLLECTIONS = ("setA", "setB")


def job_w5(root, prereg, coll, model):
    import agg_norms128 as N5
    sp = C.prereg_spec(prereg, "norms128", coll, [model])[model]
    rows, info = N5.load_checked(os.path.join(root, coll, "norms128"), model, sp["items"], sp["tasks"], sp["expected"],
                                 f"norms128 {coll} {model}")
    out = {"all": N5.model_block(rows)}
    if coll == "setA":
        sub = [r for r in rows if r["task"] in N5_FILLER]
        out["filler_independent"] = N5.model_block(sub)
    return ("w5", coll, model, dict(completeness=info, levels=out))


N5_FILLER = ("fwe", "lb_hotpotqa", "lb_2wikimqa")


def job_w1(root, prereg, coll, model):
    import agg_qrow as Q
    sp = C.prereg_spec(prereg, "qrow_budget", coll, [model])[model]
    nw, info = Q.load_rows_checked(os.path.join(root, coll, "qrow_budget"), model, sp["items"], sp["tasks"], sp["expected"],
                                   f"qrow {coll} {model}")
    subsets = {"all": (tuple(sp["items"]), tuple(sp["tasks"]))}
    if coll == "setA":
        subsets["fwe"] = (tuple(sp["items"]), ("fwe",))
    return ("w1", coll, model, dict(completeness=info, levels=Q.extended_block(nw, subsets, Q.TARGETS, {})))


def job_w3(root, prereg, coll, model):
    import agg_fastcfg as F3
    sp = C.prereg_spec(prereg, "fastcfg", coll, [model])[model]
    rt = C.load_rows(os.path.join(root, coll, "fastcfg", model, "summary.jsonl"))
    info = C.check_complete(rt, sp["items"], sp["tasks"], sp["expected"], windows=("quarter.L128", "late.L128"),
                            label=f"fastcfg {coll} {model}")
    return ("w3", coll, model, dict(completeness=info, levels=F3.model_block(rt, [], filler_independent=True)))


def _run(args):
    fn, a = args
    t0 = time.time()
    res = fn(*a)
    print(f"done {res[0]} {res[1]} {res[2]} in {time.time() - t0:.0f} s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    C.assert_safe_out(args.out)
    if args.workers > 6:
        raise SystemExit("at most 6 workers on the shared host")
    root = os.path.realpath(args.root)
    jobs = []
    for model in MODELS:
        for coll in COLLECTIONS:
            jobs.append((job_w5, (root, args.prereg, coll, model)))
            jobs.append((job_w1, (root, args.prereg, coll, model)))
        jobs.append((job_w3, (root, args.prereg, "setA", model)))    # fastcfg ran on Set A only (prereg analyzers)
    out = {"w5": {}, "w1": {}, "w3": {}}
    with ProcessPoolExecutor(args.workers) as ex:
        for kind, coll, model, res in ex.map(_run, jobs):
            out[kind].setdefault(coll, {})[model] = res
    import agg_qrow as Q
    os.makedirs(args.out, exist_ok=True)
    import hashlib
    meta = dict(root=os.path.relpath(root, os.path.realpath(C.S)), prereg=args.prereg,
                prereg_sha256=hashlib.sha256(open(args.prereg, "rb").read()).hexdigest())
    for kind in out:
        with open(os.path.join(args.out, f"aggregate_{kind}.json"), "w") as fh:
            json.dump(Q.sanitize(dict(meta=meta, data=out[kind])), fh, indent=1)
    print("wrote", [os.path.join(args.out, f"aggregate_{k}.json") for k in out])


if __name__ == "__main__":
    main()
