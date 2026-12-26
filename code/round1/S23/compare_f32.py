"""Compare a float32 run of b6_theory_diag on sampled test windows with the float64 main sweep (plan step S23).

The plan specified float32 with a float64 check on 4 windows; the main sweep ran in float64 instead
(docs/planning/round1/S23.md, section 1).  This script documents what float32 would have given:
for every per-row vector and error key it reports the largest absolute difference (rows 1..31) and the
largest difference relative to max(1, |value|), and, for the acceptance-relevant checks, the float32
values of the identity residuals and bound excesses on those windows.

Usage: python3 code/round1/S23/compare_f32.py --f32 SWEEP32_DIR --f64 RESULTS_DIR --out RESULTS_DIR/f32_vs_f64.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

MODELS = ("llama", "qwen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f32", required=True)
    ap.add_argument("--f64", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = dict(per_key={}, windows={}, summary={})
    worst_abs, worst_rel = {}, {}
    checks = dict(identity_max=0.0, identity_frac_le_1e6=[], mass_err_resid_max=0.0, max_bound_excess=-np.inf,
                  rho_min=np.inf)
    for m in MODELS:
        z64 = np.load(os.path.join(args.f64, f"rows_{m}.npz"))
        ids = {f"{u}.{w}": i for i, (u, w) in enumerate(zip(z64["meta.unit"], z64["meta.window"]))}
        with open(os.path.join(args.f32, m, "summary.jsonl")) as fh:
            rows = [json.loads(line) for line in fh]
        rep["windows"][m] = len(rows)
        for r in rows:
            wid = f"{r['unit']}.{r['window']}"
            z32 = np.load(os.path.join(args.f32, m, f"{wid}.npz"))
            i = ids[wid]
            for k in z32.files:
                a32, a64 = z32[k][1:], z64[k][i][1:]
                d = np.abs(a32 - a64)
                if not np.all(np.isfinite(d)):
                    d = np.where(np.isfinite(d), d, 0.0)
                base = k.split(".", 2)[-1] if k.startswith("vec.f") else k
                key = k.replace("f0.007812", "f").replace("f0.015625", "f").replace("f0.062500", "f")
                worst_abs[key] = max(worst_abs.get(key, 0.0), float(d.max()))
                worst_rel[key] = max(worst_rel.get(key, 0.0), float((d / np.maximum(1.0, np.abs(a64))).max()))
            for tag in ("f0.007812", "f0.015625", "f0.062500"):
                for c in ("kbar", "kbarO"):
                    diff = np.abs(z32[f"vec.{tag}.{c}.rec_err"][1:] - z32[f"vec.{tag}.{c}.err"][1:])
                    checks["identity_max"] = max(checks["identity_max"], float(diff.max()))
                    checks["identity_frac_le_1e6"].append(diff <= 1e-6)
                    checks["mass_err_resid_max"] = max(checks["mass_err_resid_max"],
                                                       float(np.abs(z32[f"vec.{tag}.{c}.mass_err_resid"][1:]).max()))
                    for b, act in (("normbound", "err"), ("normbound_vmax", "err"), ("bounded_c", "err")):
                        ex = z32[f"vec.{tag}.{c}.{act}"][1:] - z32[f"vec.{tag}.{c}.{b}"][1:]
                        checks["max_bound_excess"] = max(checks["max_bound_excess"], float(ex.max()))
                    dm = np.abs(z32[f"vec.{tag}.{c}.pihat"][1:] - z32[f"vec.{tag}.pi"][1:])
                    checks["max_bound_excess"] = max(checks["max_bound_excess"],
                                                     float((dm - z32[f"vec.{tag}.{c}.tanh_bound"][1:]).max()))
                ex = z32[f"vec.{tag}.mu_err"][1:] - z32[f"vec.{tag}.cs_bound"][1:]
                checks["max_bound_excess"] = max(checks["max_bound_excess"], float(ex.max()))
                checks["rho_min"] = min(checks["rho_min"], float(z32[f"vec.{tag}.rho"][1:].min()))
    frac = float(np.mean(np.concatenate(checks["identity_frac_le_1e6"])))
    checks["identity_frac_le_1e6"] = frac
    rep["per_key"] = {k: dict(max_abs=worst_abs[k], max_rel=worst_rel[k]) for k in sorted(worst_abs)}
    errs = {k: v for k, v in rep["per_key"].items() if k.startswith("err.")}
    rep["summary"] = dict(
        windows=rep["windows"],
        max_abs_error_keys=max(v["max_abs"] for v in errs.values()),
        max_rel_all_keys=max(v["max_rel"] for v in rep["per_key"].values()),
        worst_rel_key=max(rep["per_key"], key=lambda k: rep["per_key"][k]["max_rel"]),
        float32_checks=checks)
    with open(args.out, "w") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep["summary"], indent=1))


if __name__ == "__main__":
    main()
