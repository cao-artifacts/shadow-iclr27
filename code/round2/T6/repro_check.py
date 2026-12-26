"""Reproduction checks of the T6 analyzers against the archived S21 and S22 sweeps (rules.frozen.json, "reproduction").

    source code/env.sh
    python3 code/round2/T6/repro_check.py --stage pilot   # results/round2/T6/pilot/{t6a,t6b} -> pilot/repro_check.json
    python3 code/round2/T6/repro_check.py --stage full    # results/round2/T6/{t6a,t6b}       -> repro_full.json

Sweep A (t6a_projected, float64) against results/round1/S21/e3_kernels/<model>/summary.jsonl and the archived per-row
npz (read only, <archive>/results/round1/S21/e3_kernels/<model>/<unit>.<window>.npz):
  keys diag, p2, gate128_p2, gate128_exactexp, gate128_zero: err_mean and err_median |new - old| <= 1e-10 |old| in every
  window; per row |new - old| <= 1e-10 |old| + 1e-15. Also (same tolerance, reported): window means of wk.X.d against
  wk.X.dn + wk.X.dp (X in p2, diag, gate128_zero, gate128_p2), wk.p2.p against wk.p2.pn + wk.p2.pp, vsdiag.p2 against
  wk.p2.errdiag, h_dense and h_diag per row, scalars history, gate128.m, identity_gap.
Sweep B (t6b_basis, float32 path) against results/round1/S22/b6_subspace/test/<model>/summary.jsonl: err_mean of
  local.r8.exactexp, global.r8.exactexp, anchor_only.r0, f0.007812.restricted.r8, f0.015625.restricted.r8 within 1e-6
  absolute; J_trace, J_gap8_rel, <tag>.M, <tag>.r8.cap, <tag>.r8.E within 1e-10 relative; <tag>.T32, <tag>.r8.maxang,
  <tag>.r8.sinF within 1e-6 absolute.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
S21 = os.path.join(REPO, "results", "round1", "S21", "e3_kernels")
S21_NPZ = "<archive>/results/round1/S21/e3_kernels"
S22 = os.path.join(REPO, "results", "round1", "S22", "b6_subspace", "test")
MODELS = ("llama", "qwen")
KEYS_A = ("diag", "p2", "gate128_p2", "gate128_exactexp", "gate128_zero")
WK_DENSE = ("p2", "diag", "gate128_zero", "gate128_p2")
REL = 1e-10
KEYS_B_ERR = ("local.r8.exactexp", "global.r8.exactexp", "anchor_only.r0", "f0.007812.restricted.r8", "f0.015625.restricted.r8")
TAGS = ("f0.007812", "f0.015625")
SC_B_REL = ("J_trace", "J_gap8_rel") + tuple(f"{t}.{k}" for t in TAGS for k in ("M", "r8.cap", "r8.E"))
SC_B_ABS = tuple(f"{t}.{k}" for t in TAGS for k in ("T32", "r8.maxang", "r8.sinF"))


def rows(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        r = json.loads(line)
        out[(r["unit"], r["window"])] = r
    return out


def rel(new, old):
    new, old = np.asarray(new, float), np.asarray(old, float)
    return np.abs(new - old) / np.maximum(np.abs(old), 1e-300)


def check_A(root):
    res, all_ok = {}, True
    for model in MODELS:
        new = rows(os.path.join(root, model, "summary.jsonl"))
        old = rows(os.path.join(S21, model, "summary.jsonl"))
        worst = defaultdict(float)          # quantity -> max relative (or row-criterion) excess
        fails, missing, n = [], 0, 0
        for key, r in sorted(new.items()):
            o = old.get(key)
            if o is None:
                missing += 1
                continue
            n += 1
            bad = []
            if r["q_start"] != o["q_start"]:
                bad.append("q_start")
            for k in KEYS_A:
                for fld in ("err_mean", "err_median"):
                    d = float(rel(r[fld][k], o[fld][k]))
                    worst[f"{fld}.{k}"] = max(worst[f"{fld}.{k}"], d)
                    if d > REL:
                        bad.append(f"{fld}.{k}")
            vm, ovm = r["vec_mean"], o["vec_mean"]
            for X in WK_DENSE:
                d = float(rel(vm[f"wk.{X}.d"], ovm[f"wk.{X}.dn"] + ovm[f"wk.{X}.dp"]))
                worst[f"wk.{X}.d"] = max(worst[f"wk.{X}.d"], d)
                if d > REL:
                    bad.append(f"wk.{X}.d")
            for nm, a, b in (("wk.p2.p", vm["wk.p2.p"], ovm["wk.p2.pn"] + ovm["wk.p2.pp"]),
                             ("vsdiag.p2", r["err_mean"]["vsdiag.p2"], ovm["wk.p2.errdiag"])):
                d = float(rel(a, b))
                worst[nm] = max(worst[nm], d)
                if d > REL:
                    bad.append(nm)
            s, os_ = r["scalars"], o["scalars"]
            for k in ("history", "gate128.m"):
                if s[k] != os_[k]:
                    bad.append(k)
            d = abs(s["identity_gap"] - os_["identity_gap"])
            worst["identity_gap_abs"] = max(worst["identity_gap_abs"], d)
            # per-row arrays against the archived npz (read only)
            zpath = os.path.join(root, model, f"{key[0]}.{key[1]}.npz")
            opath = os.path.join(S21_NPZ, model, f"{key[0]}.{key[1]}.npz")
            if os.path.exists(zpath) and os.path.exists(opath):
                z, oz = np.load(zpath), np.load(opath)
                pairs = [(f"row.err.{k}", z[f"err.{k}"], oz[f"err.{k}"]) for k in KEYS_A]
                pairs += [("row.h_dense", z["vec.h_dense"], oz["vec.h_dense"]), ("row.h_diag", z["vec.h_diag"], oz["vec.h_diag"])]
                pairs += [(f"row.wk.{X}.d", z[f"vec.wk.{X}.d"], oz[f"vec.wk.{X}.dn"] + oz[f"vec.wk.{X}.dp"]) for X in WK_DENSE]
                pairs += [("row.wk.p2.p", z["vec.wk.p2.p"], oz["vec.wk.p2.pn"] + oz["vec.wk.p2.pp"]),
                          ("row.vsdiag.p2", z["err.vsdiag.p2"], oz["vec.wk.p2.errdiag"])]
                for nm, a, b in pairs:
                    a, b = np.asarray(a, float), np.asarray(b, float)
                    excess = np.abs(a - b) / (REL * np.abs(b) + 1e-15)      # <= 1 passes
                    worst[nm] = max(worst[nm], float(excess.max()))
                    if excess.max() > 1:
                        bad.append(nm)
            else:
                bad.append("npz_missing")
            if bad:
                fails.append(dict(unit=key[0], window=key[1], keys=sorted(set(bad))))
        ok = not fails and missing == 0 and n > 0
        all_ok &= ok
        res[model] = dict(windows=n, missing_in_archive=missing, failing_windows=len(fails), fails=fails[:20],
                          worst=dict(sorted(worst.items())), passed=ok,
                          note="err_mean/err_median/wk/vsdiag: max relative difference; row.*: max of |new-old| / (1e-10 |old| + 1e-15), <= 1 passes")
    res["passed"] = bool(all_ok)
    return res


def check_B(root):
    res, all_ok = {}, True
    for model in MODELS:
        new = rows(os.path.join(root, model, "summary.jsonl"))
        old = rows(os.path.join(S22, model, "summary.jsonl"))
        worst = defaultdict(float)
        fails, missing, n = [], 0, 0
        for key, r in sorted(new.items()):
            o = old.get(key)
            if o is None:
                missing += 1
                continue
            n += 1
            bad = []
            for k in KEYS_B_ERR:
                d = abs(r["err_mean"][k] - o["err_mean"][k])
                worst[f"err_mean.{k}"] = max(worst[f"err_mean.{k}"], d)
                if d > 1e-6:
                    bad.append(k)
            s, os_ = r["scalars"], o["scalars"]
            for k in SC_B_REL:
                d = float(rel(s[k], os_[k]))
                worst[k] = max(worst[k], d)
                if d > REL:
                    bad.append(k)
            for k in SC_B_ABS:
                d = abs(s[k] - os_[k])
                worst[k] = max(worst[k], d)
                if d > 1e-6:
                    bad.append(k)
            for t in TAGS:
                if s[f"{t}.m"] != os_[f"{t}.m"]:
                    bad.append(f"{t}.m")
            if bad:
                fails.append(dict(unit=key[0], window=key[1], keys=sorted(set(bad))))
        ok = not fails and missing == 0 and n > 0
        all_ok &= ok
        res[model] = dict(windows=n, missing_in_archive=missing, failing_windows=len(fails), fails=fails[:20],
                          worst=dict(sorted(worst.items())), passed=ok,
                          note="err_mean.*, T32, maxang, sinF: max absolute difference; other scalars: max relative difference")
    res["passed"] = bool(all_ok)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("pilot", "full"), required=True)
    ap.add_argument("--only", choices=("A", "B"), default=None)
    args = ap.parse_args()
    base = os.path.join(REPO, "results", "round2", "T6")
    root = os.path.join(base, "pilot") if args.stage == "pilot" else base
    out_path = os.path.join(root, "repro_check.json") if args.stage == "pilot" else os.path.join(base, "repro_full.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    if args.only in (None, "A"):
        out["A_vs_S21"] = check_A(os.path.join(root, "t6a"))
    if args.only in (None, "B"):
        out["B_vs_S22"] = check_B(os.path.join(root, "t6b"))
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out.items():
        print(k, "passed" if v["passed"] else "FAILED",
              {m: (v[m]["windows"], v[m]["failing_windows"], v[m]["missing_in_archive"]) for m in MODELS})
        for m in MODELS:
            print("  ", m, {kk: f"{vv:.2e}" for kk, vv in v[m]["worst"].items()})


if __name__ == "__main__":
    main()
