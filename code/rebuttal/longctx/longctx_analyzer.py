"""longctx_analyzer: the Experiment-2 window analysis = code/rebuttal/offline/fastcfg.analyze, REUSED (the file is
imported and never modified), with its budget list set to the registered grid of longctx_config.json.

fastcfg (written by the offline work package) computes, for a block of L queries at history N, the gate of
gatecore.gate_outputs (the S27 sorted-prefix computation of code/round1/S27/b6_budget_scaling.gate_outputs, float64,
anchor rows as an argument: (0, 42, 85, 127) at L = 128, (0, 10, 21, 31) at L = 32) for selectors first / max4 and
remainders zero / drop, the metrics l2v = ||o_hat - o|| / Vmax and rel = ||o_hat - o|| / ||o|| (mean and median over
the L rows, and over the question rows), and the same L rows gated as consecutive 32-query blocks (t32.*, with the
per-32-block means t32.sb<b>.*).  Its own budget list is m in {256, ..., 4096} and N/4; the registered grid here is
m in {256, ..., 16384} and N/128, N/32, N/8, N/4, so this module sets fastcfg's module-level M_FIXED / LABELS /
budgets() in-process (configure()).  Everything else - the gate, the windows' dense reference (capsweep.Ctx.dense),
the exact-block rule (m >= N -> error 0), the statistics - is fastcfg's unchanged code.

No duplication of the gate arithmetic: S27/S37's b6_budget_scaling.gate_outputs is reached through gatecore (a
line-for-line copy with anchor rows as an argument and a chunked per-query gather that the selectors used here
(first, max4) do not touch).  validate_16k.py checks the 32-query sub-blocks against the archived S27 and S37
rows and the 128-query path against a direct masked softmax and the L = 32 identity of rows 0-31.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[1]
for _p in (_CODE / "rebuttal" / "offline", _CODE / "anchor", _CODE / "main_campaign" / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fastcfg as FC   # noqa: E402  (code/rebuttal/offline/fastcfg.py, reused unchanged)

CONFIG = json.loads((_HERE / "longctx_config.json").read_text())
M_FIXED = tuple(int(m) for m in CONFIG["budgets"]["fixed_m"])
FRACS = tuple((lab, float(f)) for lab, f in CONFIG["budgets"]["fractions"].items())
LABELS = tuple(str(m) for m in M_FIXED) + tuple(lab for lab, _ in FRACS)


def frac_m(n_hist, f):
    return max(1, int(round(f * n_hist)))


def budgets(nh):
    """Label order -> requested m, effective m (capped at N) and the exact flag (fastcfg.budgets with our grid)."""
    req = list(M_FIXED) + [frac_m(nh, f) for _, f in FRACS]
    eff = [min(m, nh) for m in req]
    return req, eff, [m >= nh for m in req]


def configure():
    FC.M_FIXED = M_FIXED
    FC.LABELS = LABELS
    FC.budgets = budgets


def analyze(ctx):
    """fastcfg.analyze with the registered budget grid (ctx: capsweep.Ctx in float64)."""
    configure()
    return FC.analyze(ctx)


def source_digests():
    import common
    import gatecore
    paths = [Path(__file__).resolve(), _HERE / "longctx_config.json", Path(FC.__file__).resolve(),
             Path(gatecore.__file__).resolve(), Path(common.__file__).resolve()]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


# ------------------------------------------------------------------------------------------ windows
def windows_for(run, n, qs, L=None):
    """[(kind, start, s37_starts)] for a sequence of n tokens with question_start qs (asserts the rules).
    s37_starts[b] = the S37 32-query window that is sub-block b of this block, or None."""
    L = int(L or CONFIG["block_length"])
    sub = int(CONFIG["paired_block_length"])
    if n % sub:
        raise AssertionError(f"n={n} is not a multiple of {sub}")
    out = []
    for N in CONFIG["runs"][run]["s37_filler"]:
        if not (0 < N and N + sub <= qs):
            raise AssertionError(f"S37 filler window N={N} overlaps question rows (qs={qs})")
        if N + L <= qs:
            start, pos = N, 0
        else:
            start, pos = N + sub - L, L // sub - 1
            if start < 1:
                raise AssertionError(f"end-anchored block start {start} < 1")
        s37 = [None] * (L // sub)
        s37[pos] = N
        out.append(("filler", start, s37))
    qstart = n - L
    if not (qstart < qs < n):
        raise AssertionError(f"question block [{qstart}, {n}) does not hold question_start {qs}")
    s37 = [None] * (L // sub)
    s37[-1] = n - sub                       # S37 late_start(n) = (n // 32) * 32 - 32 = n - 32
    out.append(("question", qstart, s37))
    return out
