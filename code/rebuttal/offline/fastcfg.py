"""fastcfg: capsweep analyzer for YQb5 W3 -- operator error at the configurations that ran faster than dense attention
(app:timing: blocks of L = 128 queries, one anchor row, fixed m = 1024), against 32-query blocks on the same rows.

For a window of L queries starting at s (history N = s keys), with the gate of gatecore.gate_outputs (the S27 sorted-prefix
computation of b6_budget_scaling, float64):
  budgets     m in {256, 512, 1024, 2048, 4096} and m = N/4 = max(1, round(N / 4)); a budget m >= N makes the block exact
              (error 0, as end to end: min(s_b, m) exact keys), counted in exact.<label>
  selectors   first  top m by the block-first anchor mass (one anchor row, the timed fast configuration)
              max4   top m by the max of p_a over four anchor rows round(k (L-1) / 3), k = 0..3: (0, 42, 85, 127) at
                     L = 128, (0, 10, 21, 31) at L = 32 (common.anchor_rows: the paper's rule scaled to L)
  remainders  zero (zero-order tilted mean) and drop
  metrics     l2v = ||o_hat_i - o_i|| / Vmax_i, rel = ||o_hat_i - o_i|| / ||o_i||; mean and median over the L rows, and over
              the question rows when the window holds some (question_start from QROW_META, as qrow_budget; optional)
Same rows, 32-query blocks ("t32"): the L rows are also cut into L/32 consecutive blocks of 32 queries (starts s, s+32, ...),
each gated on its own (its own anchor rows (0, 10, 21, 31), history and N/4), and the same statistics are taken over the
same L rows, so t32 minus L=128 isolates the cost of the longer block at a fixed m. Per 32-block means are kept as well
(t32.sb<b>.*): sub-block 0 of `quarter:128` is the `quarter` window and the last sub-block of `late:128` the `late` window of
b4 / S27, which the validation compares with results/b4_test (m = N/4) and results/round1/S27 (question block).

Nothing depends on the model, the sequence length or a development path: on 128K captures the same windows
(`quarter:128`, `late:128`) resolve from the sequence length and the budgets are the same.

    source code/env.sh
    export QROW_META=llama=<meta.json>,qwen=<meta.json>        # optional: question-row metrics
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 python3 code/anchor/capsweep.py sweep \
        --analyzer fastcfg=code/rebuttal/offline/fastcfg.py:analyze --captures <root> --geometry none \
        --models llama,qwen --seqs 4,5,6,7 --windows quarter:128,late:128 --dtype float64 --threads 6 --workers 6 \
        --out <new dir>
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                       # noqa: E402
import gatecore                                     # noqa: E402

M_FIXED = (256, 512, 1024, 2048, 4096)
LABELS = tuple(str(m) for m in M_FIXED) + ("N/4",)
SUB = 32
SELECTORS = ("first", "max4")
REMAINDERS = ("zero", "drop")
SIG = 10


def frac_m(n_hist, f):
    return max(1, int(round(f * n_hist)))


def budgets(nh):
    """Label order -> requested m, effective m (capped at N) and the exact flag."""
    req = list(M_FIXED) + [frac_m(nh, 1 / 4)]
    eff = [min(m, nh) for m in req]
    return req, eff, [m >= nh for m in req]


def _r(x):
    return [float(f"{v:.{SIG}g}") for v in np.asarray(x, dtype=np.float64).ravel()]


def block_errors(q, k, v, scale, start, length, dn=None):
    """Row errors [labels, L] of every selector x remainder (l2v and rel) for one block."""
    if dn is None:
        dn = gatecore.block_inputs(q, k, v, scale, start, length)
    nh = int(dn["nh"])
    req, eff, exact = budgets(nh)
    grid = sorted(set(eff))
    gi = [grid.index(m) for m in eff]
    outs, _ = gatecore.gate_outputs(dn["qw"], dn["kh"], dn["vh"], dn["kc"], dn["vc"], dn["lh"], dn["lc"], scale, grid,
                                    SELECTORS, common.anchor_rows(length))
    onorm = torch.linalg.norm(dn["ref"], dim=1)
    res = {}
    for key, o in outs.items():
        diff = torch.linalg.norm(o - dn["ref"][None], dim=2)[gi]                    # [labels, L]
        diff[torch.as_tensor(exact, device=diff.device)] = 0.0                     # m >= N: exact block
        res[key] = dict(l2v=diff / dn["denom"][None], rel=diff / onorm.clamp_min(1e-30)[None])
    return res, dict(nh=nh, req=req, eff=eff, exact=exact, onorm=onorm, denom=dn["denom"])


def _stats(sc, prefix, res, rows=None):
    for (sel, rem), d in res.items():
        for met, e in d.items():
            x = e if rows is None else e[:, rows]
            sc[f"{prefix}.{sel}.{rem}.{met}.mean"] = _r(x.mean(dim=1).cpu().numpy())
            sc[f"{prefix}.{sel}.{rem}.{met}.median"] = _r(torch.quantile(x, 0.5, dim=1).cpu().numpy())


def analyze(ctx):
    if ctx.dtype != torch.float64:
        raise ValueError("fastcfg needs --dtype float64 (tail sums are total minus prefix)")
    L, start = ctx.length, ctx.start
    n = int(ctx.info["n"])
    dn = ctx.dense()
    res, meta = block_errors(ctx.q, ctx.k, ctx.v, ctx.scale, start, L, dn)
    qs, qrows = common.question_rows(ctx.model, ctx.task, ctx.seq_index, n, start, L)
    sc = dict(N=meta["nh"], L=L, n_seq=n, labels=list(LABELS), m_req=meta["req"], m_eff=meta["eff"],
              exact=[int(x) for x in meta["exact"]], anchor_rows=list(common.anchor_rows(L)),
              onorm_mean=float(meta["onorm"].mean()), vmax_mean=float(meta["denom"].mean()),
              question_start=None if qs is None else int(qs), n_qrows=0 if qrows is None else int(len(qrows)))
    _stats(sc, "blk", res)
    qi = None
    if qrows is not None:
        qi = torch.as_tensor(qrows, dtype=torch.long, device=ctx.q.device)
        _stats(sc, "blk.q", res, qi)
    # same rows in consecutive 32-query blocks
    if L > SUB and L % SUB == 0:
        parts, n_exact = [], np.zeros(len(LABELS))
        for b in range(L // SUB):
            rb, mb = block_errors(ctx.q, ctx.k, ctx.v, ctx.scale, start + b * SUB, SUB)
            parts.append(rb)
            n_exact += np.asarray(mb["exact"], dtype=float)
            for (sel, rem), d in rb.items():
                for met, e in d.items():
                    sc[f"t32.sb{b}.{sel}.{rem}.{met}.mean"] = _r(e.mean(dim=1).cpu().numpy())
            sc[f"t32.sb{b}.m_eff"] = mb["eff"]
        tiled = {key: {met: torch.cat([p[key][met] for p in parts], dim=1) for met in ("l2v", "rel")} for key in res}
        sc["t32.exact_share"] = _r(n_exact / (L // SUB))
        _stats(sc, "t32", tiled)
        if qi is not None:
            _stats(sc, "t32.q", tiled, qi)
    return dict(errors={}, scalars=sc, vectors={})
