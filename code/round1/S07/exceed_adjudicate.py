"""Adjudicate the repro-b4 windows whose err_mean differs from results/b4_test by more than 1e-6 (plan step S07 (a)).

results/b4_test and results/b4_dev2 were computed on a GPU (b4_confirm.py default --device cuda, fp32); capsweep repro-b4 re-runs the same
function on the CPU in fp32. For every window listed in <repro>/repro_b4_<split>.json "exceed_1e6" this script
  1. re-runs b4_confirm.analyze on the CPU in fp32 (must reproduce the capsweep row) and in float64;
  2. for every error key above 1e-6 reports |cpu32 - f64| and |archived(gpu32) - f64|: if both are of the same
     order, the two fp32 runs are equally good approximations of the f64 value (reduction-order noise), not a
     disagreement in data, geometry or code;
  3. for gate keys whose top-m selection has an exact tie at the boundary (anchor mass for gate.anchor_mass.*,
     a query's own logits for gate.query_own_topk.*), recomputes the error with every tie-consistent choice of
     the boundary key(s) and reports whether one of them reproduces the archived value within 1e-6; that
     identifies a different tie-break of torch.topk (CPU vs CUDA) as the whole difference.

    source code/env.sh
    python3 code/round1/S07/exceed_adjudicate.py --split test --out results/round1/S07/capsweep_repro/exceed_adjudication_test.json
    python3 code/round1/S07/exceed_adjudicate.py --split dev  --out results/round1/S07/capsweep_repro/exceed_adjudication_dev.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

import b4_confirm
import h2lab
from b0_sweep import load_geometry

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
STRICT = 1e-6
MAX_ALTERNATIVES = 256
NOISE_TOL = 5e-6       # |fp32 - float64| of err_mean still counted as fp32 rounding noise


def load_rows(root):
    rows = {}
    for path in sorted(glob.glob(os.path.join(str(root), "*", "summary.jsonl"))):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                rows[(r["unit"], r["window"])] = r
    return rows


def dense_parts(q, k, v, scale, start, length):
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, _ = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop]
    return dict(qw=qw, kh=kh, vh=vh, lh=lh, lc=lc, vc=vc, ref=ref, denom=torch.clamp(vmax, min=1e-30))


def approx_logits(dp, scale, geom, name):
    """Out-of-set logits of the four gate approximations, exactly as b4_confirm.analyze builds them."""
    qw, kh = dp["qw"], dp["kh"]
    lh = dp["lh"]
    if name == "drop":
        return torch.full_like(lh, float("-inf"))
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    if name == "anchor_only":
        return base
    kc_ = kh - kbar
    root = torch.as_tensor(geom["root"], dtype=qw.dtype)
    invroot = torch.as_tensor(geom["invroot"], dtype=qw.dtype)
    vt = (scale ** 0.5) * kc_ @ root
    ut = (scale ** 0.5) * (qw - a) @ invroot
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    b = evecs[:, torch.argsort(evals, descending=True)].to(qw.dtype)[:, :8]
    t = (ut @ b) @ (vt @ b).T
    if name == "local8_exactexp":
        return base + t
    if name == "local8_p2":
        return base + torch.log1p(t + 0.5 * t * t)
    raise ValueError(name)


def err_mean_with_mask(dp, mask, alog):
    out, _ = h2lab.softmax_output(torch.where(mask, dp["lh"], alog), dp["lc"], dp["vh"], dp["vc"])
    return float(np.mean((torch.linalg.norm(out - dp["ref"], dim=1) / dp["denom"]).double().numpy()))


def tie_alternatives(score, m):
    """All top-m masks of a 1-D score that differ only in which exactly tied boundary keys are kept."""
    order = torch.argsort(score, descending=True, stable=True)
    thr = score[order[m - 1]]
    above = (score > thr).nonzero().flatten()
    tied = (score == thr).nonzero().flatten()
    slots = m - above.numel()
    if tied.numel() <= slots:
        return [], dict(tie_size=int(tied.numel()), slots=int(slots))
    combos = list(itertools.islice(itertools.combinations(tied.tolist(), slots), MAX_ALTERNATIVES))
    masks = []
    for c in combos:
        mk = torch.zeros_like(score, dtype=torch.bool)
        mk[above] = True
        mk[list(c)] = True
        masks.append(mk)
    return masks, dict(tie_size=int(tied.numel()), slots=int(slots), alternatives=len(masks))


def adjudicate(entry, row, ref_row, geoms, captures, threads, alt_threads):
    path = os.path.join(captures, row["model"], f"{row['task']}_{row['seq_index']}.L{row['layer']}.pt")
    hi = row["head_index"]
    q, k, v, scale, _ = h2lab.load_capture(path, hi, "cpu", torch.float32)
    identity = f"{row['model']}.L{row['layer']}.h{hi}"
    geom = geoms[identity]
    start, length = row["q_start"], row.get("q_len", 32)
    r32 = b4_confirm.analyze(q, k, v, scale, start, length, geom, identity)
    r32_alt = None
    if alt_threads and alt_threads != threads:      # same CPU, other thread count: MKL blocking changes the sums
        torch.set_num_threads(alt_threads)
        r32_alt = b4_confirm.analyze(q, k, v, scale, start, length, geom, identity)
        torch.set_num_threads(threads)
    r64 = b4_confirm.analyze(q.double(), k.double(), v.double(), scale, start, length, geom, identity)
    keys = {}
    for key in entry["keys_over_strict"]:
        cpu32 = float(np.mean(r32["errors"][key]))
        f64 = float(np.mean(r64["errors"][key]))
        arch = ref_row["err_mean"][key]
        rec = dict(archived_gpu32=arch, cpu32=cpu32, f64=f64, capsweep_row=row["err_mean"][key],
                   cpu32_matches_capsweep_row=abs(cpu32 - row["err_mean"][key]) <= 1e-9,
                   d_cpu32_arch=cpu32 - arch, d_cpu32_f64=cpu32 - f64, d_arch_f64=arch - f64)
        if r32_alt is not None:
            alt = float(np.mean(r32_alt["errors"][key]))
            rec.update(cpu32_alt_threads=alt, d_alt_threads_cpu32=alt - cpu32, d_alt_threads_arch=alt - arch)
        mt = re.fullmatch(r"gate\.(anchor_mass|query_own_topk)\.f([0-9.]+)\.(\w+)", key)
        if mt:
            rule, frac, aname = mt.group(1), float(mt.group(2)), mt.group(3)
            dp = dense_parts(q, k, v, scale, start, length)
            nh = dp["kh"].shape[0]
            m = max(1, int(round(frac * nh)))
            alog = approx_logits(dp, scale, geom, aname)
            if rule == "anchor_mass":
                wa = torch.softmax(scale * (dp["kh"] @ dp["qw"][0]), dim=0)
                masks, tinfo = tie_alternatives(wa, m)
                masks = [mk[None, :].expand_as(dp["lh"]) for mk in masks]
            else:
                # per query: tie alternatives of the rows that have a tie at their own top-m boundary
                base_mask = h2lab.topk_mask(dp["lh"], m)
                row_alts, tinfo = [], dict(rows_with_tie=[])
                for i in range(dp["lh"].shape[0]):
                    alts, ti = tie_alternatives(dp["lh"][i], m)
                    if alts:
                        tinfo["rows_with_tie"].append(dict(row=i, **ti))
                        row_alts.append((i, alts))
                masks = []
                for combo in itertools.islice(itertools.product(*[a for _, a in row_alts]), MAX_ALTERNATIVES):
                    mk = base_mask.clone()
                    for (i, _), alt in zip(row_alts, combo):
                        mk[i] = alt
                    masks.append(mk)
            if masks:
                vals = [err_mean_with_mask(dp, mk, alog) for mk in masks]
                best = min(vals, key=lambda x: abs(x - arch))
                tinfo.update(tie_break_values=vals, best_alt_minus_archived=best - arch,
                             some_tie_break_reproduces_archive=abs(best - arch) <= STRICT,
                             cpu_topk_value_in_alternatives=any(abs(x - cpu32) <= 1e-9 for x in vals))
            rec["exact_tie_at_boundary"] = tinfo
        keys[key] = rec
    return dict(unit=entry["unit"], window=entry["window"], model=row["model"], history=int(r32["scalars"]["history"]),
                max_abs=entry["max_abs"], keys=keys)


def classify(res):
    """Per window: 'tie-break' if every over-tolerance key is a gate key whose archived value is reproduced (within
    1e-6) by the other choice among exactly tied keys at the top-m boundary; 'fp32-noise' if no key involves such a
    tie and both fp32 values (archived GPU, new CPU) lie within NOISE_TOL of the float64 value; else 'unexplained'.
    The record also says which fp32 run is closer to float64."""
    kinds = []
    for rec in res["keys"].values():
        t = rec.get("exact_tie_at_boundary", {})
        if t.get("some_tie_break_reproduces_archive"):
            kinds.append("tie-break")
            continue
        a, c = abs(rec["d_arch_f64"]), abs(rec["d_cpu32_f64"])
        rec["closer_to_f64"] = "archived_gpu32" if a < c else "cpu32"
        kinds.append("fp32-noise" if max(a, c) <= NOISE_TOL else "unexplained")
    if "unexplained" in kinds:
        return "unexplained"
    if all(k == "tie-break" for k in kinds):
        return "tie-break"
    return "fp32-noise" if all(k == "fp32-noise" for k in kinds) else "tie-break+fp32-noise"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", default=str(REPO / "results/round1/S07/capsweep_repro"))
    ap.add_argument("--split", default="test", choices=("test", "dev"))
    ap.add_argument("--ref-root", default="", help="default results/b4_test (test) or results/b4_dev2 (dev)")
    ap.add_argument("--captures", default=str(REPO / "data/captures"))
    ap.add_argument("--geometry", default=str(REPO / "data/geometry_compact.npz"))
    ap.add_argument("--threads", type=int, default=4, help="torch threads (capsweep repro used 2 workers x 4 threads)")
    ap.add_argument("--alt-threads", type=int, default=8, help="also re-run fp32 with this many threads (0 = skip)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    ref_root = args.ref_root or str(REPO / "results" / ("b4_test" if args.split == "test" else "b4_dev2"))
    rep = json.load(open(os.path.join(args.repro, f"repro_b4_{args.split}.json")))
    new_rows = load_rows(os.path.join(args.repro, f"sweep_{args.split}"))
    ref_rows = load_rows(ref_root)
    geoms = load_geometry(args.geometry)
    results = []
    for entry in rep["exceed_1e6"]:
        k = (entry["unit"], entry["window"])
        res = adjudicate(entry, new_rows[k], ref_rows[k], geoms, args.captures, args.threads, args.alt_threads)
        res["verdict"] = classify(res)
        results.append(res)
        print(json.dumps(dict(unit=res["unit"], window=res["window"], verdict=res["verdict"], max_abs=res["max_abs"])), flush=True)
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    out = dict(description=__doc__.strip().splitlines()[0], split=args.split, ref_root=os.path.relpath(ref_root, REPO),
               noise_tol=NOISE_TOL, threads=args.threads, alt_threads=args.alt_threads, windows=len(results), verdicts=counts,
               all_explained=all(r["verdict"] != "unexplained" for r in results), results=results)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(dict(windows=len(results), verdicts=counts, all_explained=out["all_explained"])))


if __name__ == "__main__":
    main()
