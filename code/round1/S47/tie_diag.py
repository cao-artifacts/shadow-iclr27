"""Adjudicate the S47 regression windows whose window-mean error differs from the archived value by more than 1e-6.

For every (window, per-query key) with |S47 - archive| > 1e-6 in results/round1/S47/aggregate.json -> regression, the
per-query top-m sets are recomputed on the CPU in fp32; rows whose m-th and (m+1)-th logits are bit-identical (an exact
tie at the selection boundary) are listed, and every alternative choice among the tied keys is evaluated.  A window is
adjudicated as a tie when an alternative choice reproduces the archived value within 1e-6 (the archive was computed on
the GPU, whose topk breaks exact ties differently; the same case as S07 / S20).

Usage: source code/env.sh; python3 code/round1/S47/tie_diag.py   ->  results/round1/S47/tie_diag.json
"""
from __future__ import annotations

import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))

import h2lab  # noqa: E402

OUT = REPO / "results" / "round1" / "S47"
TOL = 1e-6


def load(pattern, keys):
    out = {}
    for f in sorted(glob.glob(str(REPO / pattern))):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if (r["unit"], r["window"]) in keys:
                    out[(r["unit"], r["window"])] = r
    return out


def window_tensors(unit, window):
    model, rest = unit.split(".", 1)
    task_seq, layer, head = rest.rsplit(".", 2)
    task, seq = task_seq.rsplit("_", 1)
    path = REPO / "data" / "captures" / model / f"{task}_{seq}.{layer}.pt"
    for hi in (0, 1):
        q, k, v, sc, meta = h2lab.load_capture(str(path), hi, "cpu", torch.float32)
        if f"h{meta['original_head_id']}" == head:
            break
    n = q.shape[0]
    st = (n // 4 // 32) * 32 if window == "quarter" else (n // 32) * 32 - 32
    return q, k, v, sc, st


def pq_drop_err(q, k, v, sc, st, masks):
    qw, kh, vh, kc, vc = q[st:st + 32], k[:st], v[:st], k[st:st + 32], v[st:st + 32]
    lh = sc * qw @ kh.T
    lc = sc * qw @ kc.T
    legal = torch.tril(torch.ones(32, 32, dtype=torch.bool))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, _ = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:st + 32], dim=1), dim=0).values[st:st + 32].clamp_min(1e-30)
    out, _ = h2lab.softmax_output(torch.where(masks, lh, torch.full_like(lh, float("-inf"))), lc, vh, vc)
    return float(np.mean((torch.linalg.norm(out - ref, dim=1) / vmax).double().numpy()))


def main():
    agg = json.load(open(OUT / "aggregate.json"))
    fails = [k for k, v in agg["regression"]["per_key"].items() if v["max_abs"] > TOL]
    res = []
    rows = {}
    for m in ("llama", "qwen"):
        with open(OUT / "b6_baselines" / m / "summary.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                rows[(r["unit"], r["window"])] = r
    for fk in fails:
        src, rest = fk.split(":", 1)
        nk, rk = rest.split("<-")
        if not nk.startswith("pq.") or not nk.endswith(".drop"):
            res.append(dict(key=fk, adjudicated=False, note="not a per-query drop key; no tie adjudication implemented"))
            continue
        pattern = {"b4": "results/b4_test/*/summary.jsonl", "s20": "results/round1/S20/b0_test/*/summary_shard*.jsonl"}[src]
        ref = load(pattern, set(rows))
        frac = float(nk.split(".", 1)[1].rsplit(".", 1)[0][1:])
        for key, r in rows.items():
            d = abs(r["err_mean"][nk] - ref[key]["err_mean"][rk])
            if d <= TOL:
                continue
            q, k, v, sc, st = window_tensors(*key)
            qw, kh = q[st:st + 32], k[:st]
            lh = sc * qw @ kh.T
            m = max(1, int(round(frac * st)))
            base = h2lab.topk_mask(lh, m)
            srt = torch.sort(lh, dim=1, descending=True).values
            tie_rows = [i for i in range(32) if m < st and srt[i, m - 1] == srt[i, m]]
            options = []
            for i in tie_rows:
                b = srt[i, m - 1]
                tied = (lh[i] == b).nonzero().flatten().tolist()
                slots = int(base[i, tied].sum())
                options.append([(i, tied, c) for c in itertools.combinations(tied, slots)])
            best = None
            n_alt = 0
            for combo in itertools.product(*options) if options else []:
                mk = base.clone()
                for i, tied, chosen in combo:
                    mk[i, tied] = False
                    mk[i, list(chosen)] = True
                e = pq_drop_err(q, k, v, sc, st, mk)
                n_alt += 1
                dd = abs(e - ref[key]["err_mean"][rk])
                if best is None or dd < best[0]:
                    best = (dd, e, [(i, list(ch)) for i, _, ch in combo])
            res.append(dict(key=fk, unit=key[0], window=key[1], m=m, s47=r["err_mean"][nk], archive=ref[key]["err_mean"][rk],
                            abs_diff=d, tie_rows=tie_rows, alternatives=n_alt,
                            best_alternative_abs_diff=None if best is None else best[0],
                            best_alternative_choice=None if best is None else best[2],
                            adjudicated=bool(best is not None and best[0] <= TOL)))
    out = dict(step="S47", rule=__doc__.strip().splitlines()[0], tolerance=TOL, windows=res,
               all_adjudicated=all(x["adjudicated"] for x in res))
    with open(OUT / "tie_diag.json", "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(json.dumps(dict(n=len(res), all_adjudicated=out["all_adjudicated"],
                          detail=[(x.get("unit"), x.get("window"), x.get("abs_diff"), x.get("best_alternative_abs_diff")) for x in res])))


if __name__ == "__main__":
    main()
