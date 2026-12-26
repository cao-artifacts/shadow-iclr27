#!/usr/bin/env python3
"""S36 CPU tests: the batched all-head analyser against the archived per-head analysers and archived rows.

For a few archived capture files (heads 0 and Hq/2, archived geometry) it checks, per window:
  (1) allhead_analyzer.analyze_batch vs b4_confirm.analyze (test windows) and b2_mechanism.analyze (dev
      windows), same inputs on CPU: every shared err_mean / energy / mass / ESS within rel 1e-4 or abs 1e-5
      (float32 arithmetic with a different reduction order);
  (2) the same values vs the archived rows (results/b4_test, results/b2) within max(1e-4, 1 % rel)
      (acceptance (1)(b) tolerance);
  (3) S22 principal angles (sinF, maxang, cosines at 1/128) vs results/round1/S22 summary rows (abs 2e-3 on
      sinF / cosines, 0.5 deg on the max angle; S22 builds J_H in float64, this analyser in float32);
  (4) S25 shares (pi_out, overlap, sink) vs results/round1/S25 npz rows (abs 1e-4; own sets by top-k here,
      by threshold in S25).
Also a batch-invariance check: analysing the two heads in one call equals analysing each alone (same tolerance).

    source code/env.sh; OMP_NUM_THREADS=8 python3 code/round1/S36/tests_s36.py --out results/round1/S36/tests/tests_cpu.json
Exit 0 = all PASS.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
for _p in (_HERE, REPO / "code" / "anchor", REPO / "code" / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import allhead_analyzer as AA
import h2lab
from b0_sweep import load_geometry

CASES = [  # (model, seq, layer, split)
    ("llama", "niah_4", 13, "test"),
    ("qwen", "lb_hotpotqa_5", 17, "test"),
    ("llama", "fwe_0", 0, "dev"),
    ("qwen", "vt_2", 30, "dev"),
]
TOL_REL, TOL_ABS = 1e-4, 1e-5   # float32 arithmetic, different reduction order (batched vs per head)
B4_MAP = {n: n for n in ("anchor_only.r0", "local.r8.exactexp", "local.r8.p2", "global.r8.exactexp",
                          "local.r8.exactexp.restricted_f128", "gate.anchor_mass.f0.015625.anchor_only",
                          "gate.anchor_mass.f0.015625.drop", "gate.query_own_topk.f0.015625.drop")}
B2_MAP = {"local8_full": "local.r8.exactexp", "global8": "global.r8.exactexp", "anchor_only": "anchor_only.r0",
          "f0.007812.local8_restricted": "local.r8.exactexp.restricted_f128",
          "f0.015625.gate_anchor_only": "gate.anchor_mass.f0.015625.anchor_only",
          "f0.015625.gate_drop": "gate.anchor_mass.f0.015625.drop"}


def within(new, old, rel, ab):
    d = abs(new - old)
    return d <= ab or d <= rel * abs(old), d


def rows_of(path, model, sid, layer):
    out = {}
    with open(path) as fh:
        for line in fh:
            if f'"{model}.{sid}.L{layer}.' not in line:
                continue
            r = json.loads(line)
            if r["layer"] == layer and f"{r['task']}_{r['seq_index']}" == sid:
                out[(r["head"], r["window"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    import b4_confirm
    import b2_mechanism
    geoms = load_geometry(str(REPO / "data" / "geometry_compact.npz"))
    report, fails, t0 = [], [], time.time()
    for model, sid, layer, split in CASES:
        path = REPO / "data" / "captures" / model / f"{sid}.L{layer}.pt"
        heads, qs, ks, vs = [], [], [], []
        for hi in (0, 1):
            q, k, v, scale, meta = h2lab.load_capture(str(path), hi, "cpu", torch.float32)
            heads.append(meta["original_head_id"])
            qs.append(q), ks.append(k), vs.append(v)
        Q, K, V = torch.stack(qs), torch.stack(ks), torch.stack(vs)
        ident = [f"{model}.L{layer}.h{hi}" for hi in (0, 1)]
        root = torch.stack([torch.as_tensor(geoms[i]["root"], dtype=torch.float32) for i in ident])
        inv = torch.stack([torch.as_tensor(geoms[i]["invroot"], dtype=torch.float32) for i in ident])
        gb = torch.stack([torch.as_tensor(geoms[i]["global_basis"], dtype=torch.float32) for i in ident])
        arch = rows_of(REPO / "results" / ("b4_test" if split == "test" else "b2") / model / "summary.jsonl", model, sid, layer)
        s22 = rows_of(REPO / "results/round1/S22/b6_subspace" / split / model / "summary.jsonl", model, sid, layer) \
            if (REPO / "results/round1/S22/b6_subspace" / split / model / "summary.jsonl").exists() else {}
        for wname, start, length in h2lab.window_spec(Q.shape[1]):
            res = AA.analyze_batch(Q, K, V, scale, start, length, root, inv, gb, kv_ids=[0, 0], extras=True)
            for j, head in enumerate(heads):
                u = AA.unpack(res, j)
                rec = dict(model=model, seq=sid, layer=layer, head=head, window=wname, split=split, checks={})
                # batch invariance
                solo = AA.unpack(AA.analyze_batch(Q[j:j + 1], K[j:j + 1], V[j:j + 1], scale, start, length,
                                                  root[j:j + 1], inv[j:j + 1], gb[j:j + 1], extras=False), 0)
                bi = [(n,) + within(solo["err_mean"][n], u["err_mean"][n], TOL_REL, TOL_ABS) for n in solo["err_mean"]]
                rec["checks"]["batch_invariance"] = dict(ok=all(x[1] for x in bi), max_abs=max(x[2] for x in bi),
                                                         failing=[x for x in bi if not x[1]])
                # archived analyser on the same inputs
                if split == "test":
                    ref = b4_confirm.analyze(Q[j], K[j], V[j], scale, start, length, geoms[ident[j]], ident[j])
                    pairs = [(n, float(np.mean(ref["errors"][n])), u["err_mean"][m]) for n, m in B4_MAP.items()]
                    pairs += [(f"{t}.tail_mass", ref["scalars"][f"{t}.tail_mass"], 1 - u["scalars"][f"{t}.mass"])
                              for t in ("f0.007812", "f0.015625", "f0.062500")]
                    pairs += [("ess", ref["scalars"]["ess"], u["scalars"]["ess"])]
                else:
                    ref = b2_mechanism.analyze(Q[j], K[j], V[j], scale, start, length, geoms[ident[j]])
                    pairs = [(n, float(np.mean(ref["errors"][n])), u["err_mean"][m]) for n, m in B2_MAP.items()]
                    pairs += [(f"{t}.top8_energy_from_topm", ref["scalars"][f"{t}.top8_energy_from_topm"],
                               u["scalars"][f"{t}.energy"]) for t in ("f0.007812", "f0.015625", "f0.062500")]
                    pairs += [(f"{t}.anchor_tail_mass", ref["scalars"][f"{t}.anchor_tail_mass"], 1 - u["scalars"][f"{t}.mass"])
                              for t in ("f0.007812", "f0.015625", "f0.062500")]
                cc = [(n, o, nw) + within(nw, o, TOL_REL, TOL_ABS) for n, o, nw in pairs]
                rec["checks"]["vs_archived_analyser"] = dict(ok=all(c[3] for c in cc), max_abs=max(c[4] for c in cc),
                                                             worst=max(cc, key=lambda c: c[4])[0],
                                                             failing=[c for c in cc if not c[3]])
                # archived rows
                row = arch[(head, wname)]
                if split == "test":
                    pr = [(n, row["err_mean"][n], u["err_mean"][m]) for n, m in B4_MAP.items()]
                else:
                    pr = [(n, row["err_mean"][n], u["err_mean"][m]) for n, m in B2_MAP.items()]
                    pr += [(f"{t}.top8_energy_from_topm", row["scalars"][f"{t}.top8_energy_from_topm"], u["scalars"][f"{t}.energy"])
                           for t in ("f0.007812", "f0.015625", "f0.062500")]
                cr = [(n, o, nw) + within(nw, o, 1e-2, 1e-4) for n, o, nw in pr]
                rec["checks"]["vs_archived_rows"] = dict(ok=all(c[3] for c in cr), max_abs=max(c[4] for c in cr),
                                                         max_rel=max(c[4] / max(abs(c[1]), 1e-30) for c in cr))
                # S22 angles
                if (head, wname) in s22:
                    s = s22[(head, wname)]["scalars"]
                    d_sinf = abs(s["f0.007812.r8.sinF"] - u["scalars"]["f0.007812.sinF"])
                    d_ang = abs(s["f0.007812.r8.maxang"] - u["scalars"]["f0.007812.maxang"])
                    d_cos = float(np.max(np.abs(np.asarray(s["f0.007812.r8.cos"]) - np.asarray(u["scalars"]["f0.007812.cos"]))))
                    rec["checks"]["vs_S22_angles"] = dict(ok=bool(d_sinf <= 2e-3 and d_ang <= 0.5 and d_cos <= 2e-3),
                                                          d_sinF=d_sinf, d_maxang=d_ang, d_cos=d_cos)
                # S25 shares (test only; S25 npz, L = 32 blocks)
                npz = REPO / "results/round1/S25/b7_shared" / split / model / f"{model}.{sid}.L{layer}.h{head}.{wname}.npz"
                if npz.exists():
                    z = np.load(npz)
                    d = {}
                    for t in ("f0.007812", "f0.015625"):
                        A = z[f"vec.rows.first.{t}"].astype(np.float64)
                        d[f"{t}.pi_out"] = abs(A[2].mean() - u["scalars"][f"s25.{t}.pi_out"])
                        d[f"{t}.overlap"] = abs(A[5].mean() - u["scalars"][f"s25.{t}.overlap"])
                        O = z[f"vec.rows.own.{t}"].astype(np.float64)
                        rel = (1 - A[2]) / np.maximum(O[1], 1e-30)
                        d[f"{t}.relcap_med"] = abs(np.median(rel) - u["scalars"][f"s25.{t}.relcap_med"])
                    Bz = z["vec.rows.base"].astype(np.float64)
                    d["sink.pi"] = abs(Bz[1].mean() - u["scalars"]["sink.pi"])
                    rec["checks"]["vs_S25_shares"] = dict(ok=all(x <= 1e-4 for x in d.values()), max_abs=max(d.values()),
                                                          detail=d)
                ok = all(c["ok"] for c in rec["checks"].values())
                rec["ok"] = ok
                if not ok:
                    fails.append(f"{model} {sid} L{layer} h{head} {wname}")
                report.append(rec)
                print(json.dumps(dict(case=f"{model} {sid} L{layer} h{head} {wname}", ok=ok,
                                      **{k: {kk: vv for kk, vv in v.items() if kk != "detail"} for k, v in rec["checks"].items()})), flush=True)
    out = dict(tests="S36 CPU analyser checks", n=len(report), n_ok=sum(r["ok"] for r in report), fails=fails,
               elapsed_s=round(time.time() - t0, 1), torch=torch.__version__, cases=report)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(n=out["n"], n_ok=out["n_ok"], fails=fails)))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
