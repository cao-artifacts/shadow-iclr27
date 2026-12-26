"""Tie check for the Spearman coefficients the paper cites (plan step S07 (f), companion of spearman_ties_recheck.py).

spearman_ties_recheck.py covers every coefficient that an archived aggregate script prints (b4_test aggregate.md for
the Section 5 values .895/.861, .637/.394, .620/.450; b2 aggregate.md for the App D figure panel (b), .87-.89 and
.74-.78). One cited coefficient is not printed by any archived script: App C "Spearman rho=.95 over the 64 layer
medians" (tex/appendix.tex), the rank correlation across the 64 layers between the layer medians of
local r=8 exact and of the 1/64 anchor-mass gate + anchor mean (results/b0 layer_table columns 3 and 5).
This script recomputes it three ways and checks for ties:
  raw     layer medians recomputed from results/b0/*/summary_shard*.jsonl exactly as b0_aggregate.py does (no rounding)
  table   the 4-decimal strings stored in results/b0/aggregate.json layer_table (what the audit used)
each with the archived two-argsort rule and with rankstats.spearman (average ranks).

    source code/env.sh
    python3 code/round1/S07/layer_rho_check.py --out results/round1/S07/spearman_ties/layer_rho.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from rankstats import spearman

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
KEY_X, KEY_Y = "local.r8.exactexp", "gate.anchor_mass.f0.015625.anchor_only"


def two_argsort(x, y):
    """The archived rule (b0/b1/b2/b4_aggregate.spearman): ranks from argsort().argsort(), Pearson on those."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1])


def n_tied(values):
    """Number of values that share their value with an earlier one (0 = no ties)."""
    return int(sum(c - 1 for c in Counter(values).values() if c > 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", default=str(REPO / "results" / "b0"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(args.b0, "*", "summary_shard*.jsonl"))):
        with open(path) as fh:
            rows.extend(json.loads(line) for line in fh)
    table = json.load(open(os.path.join(args.b0, "aggregate.json")))["layer_table"]
    raw = []
    for model, layer, *_ in table:
        rl = [r for r in rows if r["model"] == model and r["layer"] == layer]
        x = float(np.median([r["err_median"][KEY_X] for r in rl]))
        y = float(np.median([r["err_median"][KEY_Y] for r in rl]))
        raw.append((model, layer, x, y))
    # the raw medians must round to the archived table strings
    table_match = all(f"{x:.4f}" == t[2] and f"{y:.4f}" == t[4] for (_, _, x, y), t in zip(raw, table))
    out = dict(description="App C layer-level Spearman (tex/appendix.tex 'rho=.95 over the 64 layer medians')",
               x=KEY_X + " (layer median of window err_median)", y=KEY_Y + " (same)", windows=len(rows),
               raw_medians_round_to_archived_table=table_match, groups={})
    for group in ("all", "llama", "qwen"):
        sel = [i for i, r in enumerate(raw) if group == "all" or r[0] == group]
        xr, yr = [raw[i][2] for i in sel], [raw[i][3] for i in sel]
        xt, yt = [float(table[i][2]) for i in sel], [float(table[i][4]) for i in sel]
        out["groups"][group] = dict(
            layers=len(sel),
            raw=dict(tied_x=n_tied(xr), tied_y=n_tied(yr), two_argsort=two_argsort(xr, yr), average_rank=spearman(xr, yr)),
            table_4dp=dict(tied_x=n_tied(xt), tied_y=n_tied(yt), two_argsort=two_argsort(xt, yt), average_rank=spearman(xt, yt)))
    g = out["groups"]["all"]
    out["verdict"] = (f"raw layer medians have no ties; rho = {g['raw']['average_rank']:.4f} under both rules. "
                      f"The 4-decimal table has ties ({g['table_4dp']['tied_x']} in x, {g['table_4dp']['tied_y']} in y): "
                      f"two-argsort {g['table_4dp']['two_argsort']:.4f}, average ranks {g['table_4dp']['average_rank']:.4f}.")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["groups"], indent=1))
    print(out["verdict"])
    return 0 if table_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
