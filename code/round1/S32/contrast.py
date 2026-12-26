#!/usr/bin/env python3
"""Plan step S32: linear-contrast mode for the S08 tool (fd_anchor_pertask).

The S32 spec (review2) asks for "a linear contrast mode" in S08: per input, c_i = sum_k w_k * score_k(i)
over several arms paired by seq_id, bootstrapped within task (stratified, seed 20260726, B = 2000,
the fd_anchor_pertask / fd_anchor_stats convention).  fd_anchor_pertask.py itself is part of the S18
preregistration (sha256 7710967316444147...) and is therefore not edited; this module builds the
contrast on its public functions and on the registered endpoint() of code/round1/S18/prereg_analysis.py:

  contrast(arms, weights, tasks)   -> dict(endpoint=<prereg_analysis.endpoint of c against 0 over `tasks`>,
                                           s08=<fd_anchor_pertask.compare output over `tasks`>,
                                           rel_q=<same contrast on rel_question_mean> or None, n, weights)

With weights {A: 1, B: -1} the result equals the registered endpoint(A, B, tasks) bit for bit; with
{a11: 1, a10: -1, a01: -1, a00: 1} it equals fd_anchor_pertask.interaction_2x2 up to float
summation order (|diff| < 1e-12; tests_contrast.py).
All arms must cover the same seq_ids with the same input_sha256 and workload (refused otherwise).

CLI (repo root, after `source code/env.sh`):
  python3 code/round1/S32/contrast.py --arm 'DIR:ARM=+1' --arm 'DIR:ARM=-1' [--tasks fwe,niah,...]
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
import fd_anchor_pertask as T  # noqa: E402
import prereg_analysis as P    # noqa: E402


def _check_aligned(arms):
    labels = list(arms)
    ids = set(arms[labels[0]])
    for k in labels[1:]:
        if set(arms[k]) != ids:
            raise ValueError(f"seq_id sets differ between {labels[0]} and {k}")
    ids = sorted(ids)
    for s in ids:
        shas = {arms[k][s].get("input_sha256") for k in labels}
        if len(shas) != 1 or None in shas:
            raise ValueError(f"input_sha256 differs or is missing for {s}")
        wls = {arms[k][s]["workload"] for k in labels}
        if len(wls) != 1:
            raise ValueError(f"workload differs for {s}")
    return ids


def contrast(arms, weights, tasks=None):
    """arms: label -> (seq_id -> record with workload, score, input_sha256[, rel_q]);
    weights: label -> float.  tasks: endpoint task list (None = every task present, i.e. E5)."""
    if set(arms) != set(weights):
        raise ValueError("arms and weights must have the same labels")
    ids = _check_aligned(arms)
    first = arms[next(iter(arms))]
    rows, zero = {}, {}
    for s in ids:
        c = float(sum(float(w) * arms[k][s]["score"] for k, w in weights.items()))
        rows[s] = dict(workload=first[s]["workload"], score=c, input_sha256=first[s]["input_sha256"])
        zero[s] = dict(workload=first[s]["workload"], score=0.0, input_sha256=first[s]["input_sha256"])
    all_tasks = sorted({r["workload"] for r in rows.values()})
    tl = list(tasks) if tasks is not None else all_tasks
    ep = P.endpoint(rows, zero, tl)
    s08 = T.compare(rows, zero, tasks=set(tl))
    rq = None
    if all(arms[k][s].get("rel_q") is not None for k in arms for s in ids):
        rrows = {s: dict(workload=first[s]["workload"],
                         score=float(sum(float(w) * arms[k][s]["rel_q"] for k, w in weights.items())))
                 for s in ids}
        rzero = {s: dict(workload=first[s]["workload"], score=0.0) for s in ids}
        rc = T.compare(rrows, rzero, tasks=set(tl), per_task=False)
        rq = dict(diff=rc["total"]["diff"], lo=rc["total"]["lo"], hi=rc["total"]["hi"],
                  note="same contrast on rel_question_mean, task-equal-weight, stratified bootstrap")
    return dict(weights={k: float(w) for k, w in weights.items()}, tasks=tl, n=len(ids),
                endpoint=ep, s08=s08, rel_q=rq)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", action="append", required=True, help="DIR:ARM=WEIGHT")
    ap.add_argument("--tasks")
    a = ap.parse_args(argv)
    arms, weights = {}, {}
    for spec in a.arm:
        left, w = spec.rsplit("=", 1)
        d, arm = left.rsplit(":", 1)
        arms[left] = P.load_arm(d, arm)
        weights[left] = float(w)
    res = contrast(arms, weights, a.tasks.split(",") if a.tasks else None)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
