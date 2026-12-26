"""rankstats: tie-aware rank statistics shared by the round-1 analysis scripts (plan step S07).

The archived aggregate scripts (b0/b1/b2/b4_aggregate.py, diag/a2_analyze.py) compute Spearman's rho
from ``x.argsort().argsort()``. That gives tied values distinct, order-dependent ranks. Without ties
it equals the average-rank definition; with ties it does not (for x=(0,0,1), y=(0,1,0) it returns
+0.5 while the average-rank value is -0.5). The archived scripts are left unchanged so that
code/tools/reproduce_cpu.sh keeps its byte-identity checks; every new script imports
``spearman`` from here instead. See code/README.md ("Spearman and ties") for what this changes.

    from rankstats import spearman
    rho = spearman(x, y)    # finite pairs only; NaN if n < 3 or either side is constant
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = ["spearman", "average_ranks"]


def average_ranks(x):
    """1-based ranks with ties replaced by the mean of the ranks they span (scipy method='average')."""
    return rankdata(np.asarray(x, dtype=float), method="average")


def spearman(x, y):
    """Spearman's rho with average ranks for ties.

    Only pairs where both x and y are finite are used. Returns NaN when fewer than 3 such pairs
    remain or when either side is constant on them (the correlation is undefined).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"spearman: x and y differ in length ({x.size} vs {y.size})")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx = average_ranks(x)
    ry = average_ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    if not den > 0:
        return float("nan")
    return float(np.dot(rx, ry) / den)
