"""Compact S26 result for the downstream steps (S30 Prop E multi-block row, S46/S54 App G, S58 design input).

Reads results/round1/S26/set_overlap_{test,dev}.json (written by set_overlap.py aggregate) and writes
results/round1/S26/set_overlap.json (the plan's results/efficiency/set_overlap.json, relocated by the execution
rules): the pre-registered decision on the test split, the headline cells (median [q25, q75] over windows,
positions pooled) and two analytic references for rho at a fractional budget m = f s (in-group keys ignored):
  independent random sets:  rho_rand(G) = (1 - (1 - f)^G) / (G f)     (expected union of G random f-subsets)
  identical sets:           rho_same(G) = 1 / G
Deterministic; rerunning writes a byte-identical file.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
R = REPO / "results" / "round1" / "S26"
GS = (2, 4, 8, 16, 32)
KEYS = ("rho", "rho_ns", "jac", "jac_ns", "jac_full", "ingroup", "union_over_dense_bytes", "block_over_dense_bytes",
        "union_exact_mac_factor", "out_union", "out_own", "out_union_ns", "out_own_ns", "sink_mass", "tie_frac")


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def cell(d, model, mode, m, G, pos="pooled"):
    c = d["cells"][f"{model}|{pos}|{mode}|m{m}|G{G}"]
    return {k: dict(median=r(c[k]["median"]), q25=r(c[k]["q25"]), q75=r(c[k]["q75"]), n=c[k]["n"]) for k in KEYS}


def main(out_path=None):
    test = json.load(open(R / "set_overlap_test.json"))
    dev = json.load(open(R / "set_overlap_dev.json"))
    models = sorted(test["units"])
    out = dict(step="S26", source=dict(test="results/round1/S26/set_overlap_test.json",
                                       dev="results/round1/S26/set_overlap_dev.json",
                                       protocol="results/round1/S26/protocol_frozen.json"),
               units=dict(test=test["units"], dev=dev["units"]),
               decision=dict(rule=test["decision"]["rule"], branch=test["decision"]["branch"],
                             G_le_8_with_rho_le_half=test["decision"]["G_le_8_with_rho_le_half"],
                             chosen_G=min(set.intersection(*[set(v) for v in test["decision"]["G_le_8_with_rho_le_half"].values()]), default=None),
                             rho_median_test={m: {str(G): r(v) for G, v in test["decision"]["per_model"][m]["rho_median_by_G"].items()} for m in models},
                             rho_median_dev={m: {str(G): r(v) for G, v in dev["decision"]["per_model"][m]["rho_median_by_G"].items()} for m in models},
                             rho_median_test_by_position={m: {p: {str(G): r(v) for G, v in d.items()} for p, d in test["decision"]["per_model"][m]["rho_median_by_position"].items()} for m in models}),
               references={f"f={f}": {str(G): dict(rho_random=r((1 - (1 - f) ** G) / (G * f)), rho_identical=r(1 / G)) for G in GS}
                           for f in (1 / 16, 1 / 8, 1 / 4)},
               headline_test={}, s30_grid_test={})
    for model in models:
        for mode in ("max4", "first"):
            for G in GS:
                out["headline_test"][f"{model}|{mode}|mN/4|G{G}"] = cell(test, model, mode, "N/4", G)
            for m in ("N/4", "N/8", "1024"):
                for G in (4, 16):
                    c = test["cells"][f"{model}|pooled|{mode}|m{m}|G{G}"]
                    out["s30_grid_test"][f"{model}|{mode}|m{m}|G{G}"] = dict(
                        rho=r(c["rho"]["median"]), rho_iqr=[r(c["rho"]["q25"]), r(c["rho"]["q75"])],
                        union_over_dense_bytes=r(c["union_over_dense_bytes"]["median"]),
                        block_over_dense_bytes=r(c["block_over_dense_bytes"]["median"]),
                        union_exact_mac_factor=r(c["union_exact_mac_factor"]["median"]))
    # cluster-bootstrap means (b4 convention) for the decision cell
    out["cluster_means_test"] = {k.replace("|pooled|max4|mN/4|", "|").replace("|rho_cluster_mean", ""):
                                 dict(estimate=r(v["estimate"]), ci95=[r(x) for x in v["ci95"]] if v.get("ci95") else None)
                                 for k, v in test["pooled"].items() if "|pooled|max4|mN/4|" in k}
    path = out_path or (R / "set_overlap.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(dict(written=str(path), branch=out["decision"]["branch"], chosen_G=out["decision"]["chosen_G"])))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
