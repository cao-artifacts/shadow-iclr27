#!/usr/bin/env python3
"""S37 acceptance (1): the 16K control re-captured on the pod vs S27 and vs the archived captures.

  windows : every control window (items 4-7 of niah/vt/fwe, S27 windows, all layers, heads 0/Hq/2) against
            results/round1/S27/per_window.jsonl; a window passes if every common value (err.*, T.*, share.*
            on the common m grid, and the scalar fields) satisfies |new - S27| <= max(1e-4, 0.01 |S27|).
            PASS if >= 99% of windows pass (per model).
  qkv     : <run>/rows/<seq>.archive_compare.json (pod-side comparison with the uploaded archived files):
            relative Frobenius error of Q/K/V <= 1e-3 (and bit equality);
            <run>/rows/<seq>.fingerprint.jsonl vs results/round1/S37/archive_fingerprints.jsonl: bf16 sha256
            of every control layer and head (bit equality of all tensors).
Usage: python3 s37_consistency.py --pod-out results/round1/S37/pod_out --out results/round1/S37/consistency.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
ABS_TOL, REL_TOL, PASS_SHARE, FROB_TOL = 1e-4, 0.01, 0.99, 1e-3
SCALARS = ("ess", "onorm_mean", "onorm_min", "ref_mass_history", "vmax_mean", "onorm_q_mean", "vmax_q_mean")


def load_rows(run_dir):
    rows = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "rows", "*.jsonl"))):
        if p.endswith(".fingerprint.jsonl"):
            continue
        with open(p) as fh:
            for line in fh:
                r = json.loads(line)
                rows[(r["unit"], r["window"])] = r
    return rows


def load_s27(model, seqs):
    out = {}
    with open(REPO / "results" / "round1" / "S27" / "per_window.jsonl") as fh:
        for line in fh:
            if f'"model": "{model}"' not in line[:40]:
                continue
            r = json.loads(line)
            if r["model"] == model and r["task"] in ("niah", "vt", "fwe") and r["seq"] in seqs:
                out[(r["unit"], r["window"])] = r
    return out


def compare_window(new, old):
    s = new["scalars"]
    mo, mn = old["m"], s["m"]
    common = [m for m in mo if m in mn]
    io = [mo.index(m) for m in common]
    inew = [mn.index(m) for m in common]
    worst = dict(abs=0.0, rel=0.0, key=None)
    n_vals = 0
    ok = True
    for key, val in old.items():
        if key.startswith(("err.", "T.", "share")):
            a = np.asarray(s[key], dtype=float)[inew]
            b = np.asarray(val, dtype=float)[io]
        elif key in SCALARS:
            a, b = np.asarray([s[key]], dtype=float), np.asarray([val], dtype=float)
        else:
            continue
        d = np.abs(a - b)
        tol = np.maximum(ABS_TOL, REL_TOL * np.abs(b))
        n_vals += d.size
        if (d > tol).any():
            ok = False
        j = int(np.argmax(d))
        if d[j] > worst["abs"]:
            rel = float(d[j] / abs(b[j])) if b[j] != 0 else (0.0 if d[j] == 0 else math.inf)
            worst = dict(abs=float(d[j]), rel=rel, key=key)
    return ok, n_vals, worst, len(common), len(mo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pod-out", default=str(REPO / "results" / "round1" / "S37" / "pod_out"))
    ap.add_argument("--out", default=str(REPO / "results" / "round1" / "S37" / "consistency.json"))
    a = ap.parse_args()
    res = dict(rule=f"window passes if every common value |new - S27| <= max({ABS_TOL}, {REL_TOL} |S27|); PASS if >= "
                    f"{PASS_SHARE:.0%} of windows pass; Q/K/V rel Frobenius <= {FROB_TOL}", models={})
    afp = defaultdict(dict)
    fp_path = REPO / "results" / "round1" / "S37" / "archive_fingerprints.jsonl"
    if fp_path.exists():
        for line in open(fp_path):
            r = json.loads(line)
            afp[r["model"]][(r["seq"], r["layer"], r["head"])] = r
    for model in ("llama", "qwen"):
        run_dir = os.path.join(a.pod_out, f"{model}_16k_ctrl")
        if not os.path.isdir(run_dir):
            continue
        new = load_rows(run_dir)
        old = load_s27(model, {4, 5, 6, 7})
        missing = sorted(set(old) - set(new))
        extra = sorted(set(new) - set(old))
        n_ok, worst_all, n_vals, by_kind, fails = 0, [], 0, Counter(), []
        maxabs, maxrel_over_abs = 0.0, 0.0
        for key in sorted(set(old) & set(new)):
            ok, nv, worst, nc, no = compare_window(new[key], old[key])
            n_vals += nv
            by_kind[(new[key]["scalars"]["kind"], ok)] += 1
            if nc != no:
                raise AssertionError(f"S27 grid point missing in the control row {key}")
            n_ok += ok
            maxabs = max(maxabs, worst["abs"])
            if not ok:
                fails.append(dict(unit=key[0], window=key[1], **worst))
            worst_all.append(worst["abs"])
        n = len(set(old) & set(new))
        wa = np.asarray(worst_all)
        # Q/K/V: pod-side comparison with uploaded archived files
        cmp_files = sorted(glob.glob(os.path.join(run_dir, "rows", "*.archive_compare.json")))
        qkv = []
        for p in cmp_files:
            for rec in json.load(open(p)):
                for h, d in rec["heads"].items():
                    for name, m in d.items():
                        qkv.append(dict(seq=rec["seq"], layer=rec["layer"], head=h, tensor=name, **m))
        # fingerprints vs archive
        nfp, nfp_eq, fp_mis = 0, 0, []
        for p in sorted(glob.glob(os.path.join(run_dir, "rows", "*.fingerprint.jsonl"))):
            for line in open(p):
                r = json.loads(line)
                o = afp[model].get((r["seq"], r["layer"], r["head"]))
                nfp += 1
                if o is None:
                    fp_mis.append(dict(seq=r["seq"], layer=r["layer"], head=r["head"], missing=True))
                    continue
                eq = all(r[t] == o[t] for t in ("Q", "K", "V"))
                nfp_eq += eq
                if not eq:
                    fp_mis.append(dict(seq=r["seq"], layer=r["layer"], head=r["head"],
                                       differ=[t for t in ("Q", "K", "V") if r[t] != o[t]]))
        m = dict(windows_compared=n, windows_s27=len(old), windows_new=len(new), missing_in_new=len(missing),
                 extra_in_new=len(extra), windows_pass=n_ok, share_pass=n_ok / n if n else None,
                 values_compared=n_vals, max_abs_diff=maxabs,
                 median_window_max_abs=float(np.median(wa)) if n else None,
                 p99_window_max_abs=float(np.percentile(wa, 99)) if n else None,
                 by_kind={f"{k}:{'pass' if ok else 'fail'}": v for (k, ok), v in sorted(by_kind.items())},
                 failures=fails[:50], n_failures=len(fails),
                 pass_windows=bool(n and n_ok / n >= PASS_SHARE and not missing),
                 qkv_files=len(cmp_files), qkv_tensors=len(qkv),
                 qkv_max_rel_frob=max((d["rel_frob"] for d in qkv), default=None),
                 qkv_all_bit_equal=all(d["bit_equal"] for d in qkv) if qkv else None,
                 qkv_max_ulp=max((d["max_ulp"] for d in qkv), default=None),
                 pass_qkv=bool(qkv and max(d["rel_frob"] for d in qkv) <= FROB_TOL),
                 fingerprints=nfp, fingerprints_equal=nfp_eq, fingerprint_mismatches=fp_mis[:50],
                 fingerprint_archive_rows=len(afp[model]))
        m["pass"] = bool(m["pass_windows"] and m["pass_qkv"])
        res["models"][model] = m
    res["pass"] = all(v["pass"] for v in res["models"].values()) and len(res["models"]) == 2
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: {kk: v[kk] for kk in ("windows_compared", "share_pass", "max_abs_diff", "qkv_max_rel_frob",
                                               "fingerprints", "fingerprints_equal", "pass")}
                      for k, v in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
