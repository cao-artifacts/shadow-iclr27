"""Independent re-derivation of the S14 statistics (does not import b4_cluster_sensitivity.py).

Recomputes, from results/b4_test/{llama,qwen}/summary.jsonl alone, for every comparison and model
in results/round1/S14/cluster_sensitivity.json:
  * the 20 per-item (cluster) differences,
  * the task-equal estimate and the leave-one-task-out estimates,
  * the task-stratified t interval (scipy t quantile, df = 15),
  * the sign counts and the exact binomial sign test (scipy.stats.binomtest),
  * the exact two-sided sign-flip p of the task-weighted mean by explicit enumeration of all 2^20
    sign patterns in chunks (a different enumeration from the meet-in-the-middle one in the script),
and compares each with the JSON. Exit 0 = every quantity agrees within the JSON's 8-digit rounding.

Run:  python code/round1/S14/verify_independent.py
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
JSON = os.path.join(REPO, "results", "round1", "S14", "cluster_sensitivity.json")
ROOT = os.path.join(REPO, "results", "b4_test")
SEQS = {4, 5, 6, 7}


def load():
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "*", "summary.jsonl"))):
        with open(path) as f:
            rows += [json.loads(l) for l in f]
    return [r for r in rows if r["seq_index"] in SEQS]


def item_diffs(rows, a, b, joint):
    if not joint:
        acc = defaultdict(list)
        for r in rows:
            acc[r["cluster"]].append(r["err_mean"][a] - r["err_mean"][b])
        return {c: float(np.mean(v)) for c, v in acc.items()}
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[r["cluster"]][r["model"]].append(r["err_mean"][a] - r["err_mean"][b])
    return {c: float(np.mean([np.mean(v) for v in d.values()])) for c, d in acc.items()}


def flip_p_chunked(w, obs):
    """Two-sided exact sign-flip p: fraction of the 2^n sign patterns with |sum| >= |obs|."""
    n = len(w)
    k = 16
    total = 0
    thr = abs(obs) * (1 - 1e-9)
    bits = np.arange(n)
    for start in range(0, 2 ** n, 2 ** k):
        idx = np.arange(start, start + 2 ** k, dtype=np.int64)
        signs = 1.0 - 2.0 * ((idx[:, None] >> bits) & 1)
        total += int((np.abs(signs @ w) >= thr).sum())
    return total / 2 ** n


def close(x, y, tol=1e-7):
    if x is None or y is None:
        return x is None and y is None
    return abs(float(x) - float(y)) <= tol * max(1.0, abs(float(y)))


def main():
    rep = json.load(open(JSON))
    rows = load()
    by_model = {m: [r for r in rows if r["model"] == m] for m in ("llama", "qwen")}
    by_model["joint"] = rows
    pairs = {p["id"]: p for p in rep["pairs"]}
    n_checked, problems = 0, []
    width_ratios, flip_ps = [], []
    for res in rep["results"]:
        m, pid = res["model"], res["id"]
        p = pairs[pid]
        d = item_diffs(by_model[m], p["a"], p["b"], joint=(m == "joint"))
        assert len(d) == 20, (m, pid, len(d))
        # per-item differences
        ref = {c["cluster"]: c["diff"] for c in res["clusters"]}
        for c in d:
            if not close(d[c], ref[c]):
                problems.append((m, pid, "cluster diff", c, d[c], ref[c]))
        tasks = defaultdict(list)
        for c, v in sorted(d.items()):
            tasks[c.split(":")[0]].append(v)
        tasks = {t: np.asarray(v) for t, v in sorted(tasks.items())}
        T = len(tasks)
        est = float(np.mean([v.mean() for v in tasks.values()]))
        se = math.sqrt(sum(v.var(ddof=1) / len(v) for v in tasks.values())) / T
        df = sum(len(v) - 1 for v in tasks.values())
        q = stats.t.ppf(0.975, df)
        t_ci = [est - q * se, est + q * se]
        vals = np.asarray(list(d.values()))
        n_pos, n_neg = int((vals > 0).sum()), int((vals < 0).sum())
        cons = n_pos if est > 0 else n_neg
        sign_p = stats.binomtest(max(n_pos, n_neg), n_pos + n_neg, 0.5).pvalue
        w = np.concatenate([v / (T * len(v)) for v in tasks.values()])
        flip = flip_p_chunked(w, w.sum())
        loto = {t: float(np.mean([v.mean() for u, v in tasks.items() if u != t])) for t in tasks}
        checks = [
            ("estimate", est, res["estimate"]), ("t_se", se, res["t_se"]), ("t_df", df, res["t_df"]),
            ("t_lo", t_ci[0], res["t_ci95"][0]), ("t_hi", t_ci[1], res["t_ci95"][1]),
            ("n_pos", n_pos, res["n_pos"]), ("n_neg", n_neg, res["n_neg"]), ("n_consistent", cons, res["n_consistent"]),
            ("sign_test_p", sign_p, res["sign_test_p"]), ("signflip_p", flip, res["signflip_p"]),
            ("loto_min", min(loto.values()), res["loto_min"]), ("loto_max", max(loto.values()), res["loto_max"]),
        ] + [(f"loto[{t}]", v, res["loto"][t]) for t, v in loto.items()]
        for name, mine, ref_v in checks:
            n_checked += 1
            if not close(mine, ref_v):
                problems.append((m, pid, name, mine, ref_v))
        # rule flags
        t_excl = t_ci[0] > 0 or t_ci[1] < 0
        flags = [("t_excludes_zero", t_excl, res["t_excludes_zero"]),
                 ("may_call_difference", bool(t_excl and flip < 0.05), res["may_call_difference"]),
                 ("report_n_of_20", cons < 15, res["report_n_of_20"]),
                 ("loto_same_sign", all(np.sign(v) == np.sign(est) for v in loto.values()), res["loto_same_sign"])]
        for name, mine, ref_v in flags:
            n_checked += 1
            if bool(mine) != bool(ref_v):
                problems.append((m, pid, name, mine, ref_v))
        if m != "joint":
            width_ratios.append((t_ci[1] - t_ci[0]) / (res["boot_ci95"][1] - res["boot_ci95"][0]))
        flip_ps.append(flip)
    print(f"results checked: {len(rep['results'])} (comparison x model); scalar/flag checks: {n_checked}; "
          f"problems: {len(problems)}")
    for pr in problems[:20]:
        print("  MISMATCH", pr)
    print(f"t/boot width ratio (joint excluded): min {min(width_ratios):.4f} max {max(width_ratios):.4f} "
          f"median {np.median(width_ratios):.4f}")
    print(f"sign-flip p: min {min(flip_ps):.3e} (= 2^-19 = {2**-19:.3e}), max {max(flip_ps):.4f}")
    # headline acceptance numbers straight from the recomputation
    want = {("llama", "gate_vs_ownk"): 16, ("qwen", "gate_vs_ownk"): 17,
            ("llama", "restricted_vs_local"): 19, ("qwen", "restricted_vs_local"): 20}
    for res in rep["results"]:
        key = (res["model"], res["id"])
        if key in want:
            print(f"  {key}: n_consistent {res['n_consistent']}/20 (spec expects {want[key]})")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
