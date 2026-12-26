"""CPU checks for b6_budget_scaling (plan step S27).

1. The sorted-prefix outputs equal the direct masked softmax of h2lab/b4 (torch.where(mask, lh, base) or
   -inf, then h2lab.softmax_output) for every selector x remainder x grid budget, in float64, on random
   data and on real capture windows (<= 1e-10 absolute on the outputs).
2. m_grid / log_grid / window classification rules of the S27 spec.
3. The max4 selector matches anchor_gate.py's union rule (elementwise max of the anchors' softmax).
Run: source code/env.sh; python3 code/round1/S27/tests_b6_budget_scaling.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import h2lab
import b6_budget_scaling as B

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def direct(qw, kh, vh, kc, vc, lh, lc, scale, grid, anchors4=B.ANCHORS4):
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    score4 = wa.clone()
    for ai in anchors4:
        if ai:
            score4 = torch.maximum(score4, torch.softmax(scale * (kh @ qw[ai]), dim=0))
    out = {}
    for m in grid:
        masks = {"first": h2lab.topk_mask(wa, m)[None, :], "max4": h2lab.topk_mask(score4, m)[None, :],
                 "own": h2lab.topk_mask(lh, m)}
        for sel, mask in masks.items():
            out[(sel, "zero", m)] = h2lab.softmax_output(torch.where(mask, lh, base), lc, vh, vc)[0]
            out[(sel, "drop", m)] = h2lab.softmax_output(torch.where(mask, lh, torch.full_like(lh, float("-inf"))), lc, vh, vc)[0]
    return out


def window(q, k, v, scale, start, length):
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    return qw, kh, vh, kc, vc, lh, lc


def compare(tag, q, k, v, scale, start, length, grid):
    qw, kh, vh, kc, vc, lh, lc = window(q, k, v, scale, start, length)
    fast, _ = B.gate_outputs(qw, kh, vh, kc, vc, lh, lc, scale, grid)
    ref = direct(qw, kh, vh, kc, vc, lh, lc, scale, grid)
    worst = 0.0
    for (sel, rem), o in fast.items():
        for gi, m in enumerate(grid):
            worst = max(worst, float((o[gi] - ref[(sel, rem, m)]).abs().max()))
    check(f"prefix == masked softmax ({tag}, N={start}, {len(grid)} budgets)", worst <= 1e-10, f"max|diff|={worst:.2e}")


def main():
    torch.set_num_threads(4)
    # 2. grids and rules
    check("m_grid(1024)", B.m_grid(1024) == [8, 16, 32, 64, 128, 256, 512], str(B.m_grid(1024)))
    g16 = B.m_grid(16352)
    check("m_grid(16352) holds N/128=128 and N/4=4088 and 4096", {128, 4088, 4096} <= set(g16) and max(g16) == 4096, str(g16))
    g = B.m_grid(16320)
    check("m_grid(16320): N/128 = round(127.5) = 128", 128 in g and 4080 in g, str(g))
    lg = B.log_grid(16320)
    check("log_grid has 64 points in [1, N]", len(lg) == 64 and lg[0] == 1 and lg[-1] == 16320)
    B.question_starts.cache_clear()
    qs = B.question_starts("llama")
    check("question_start niah_0 (llama) = 16370", qs["niah_0"] == 16370)
    try:
        B.classify_window("llama", "lb_2wikimqa", 2, 6359, 8192, 32)
        check("lb window beyond N_item-64 skipped", False)
    except B.SkipWindow:
        check("lb window beyond N_item-64 skipped", True)
    check("lb window N=4096 of a 6359-token item kept", B.classify_window("llama", "lb_2wikimqa", 2, 6359, 4096, 32)[0] == "lb")
    check("synthetic 16320 is filler", B.classify_window("qwen", "fwe", 3, 16384, 16320, 32) == ("filler", None))
    check("synthetic 16352 is the question block", B.classify_window("qwen", "vt", 3, 16384, 16352, 32) == ("question", 16360))
    # 1a. random data (float64)
    gen = torch.Generator().manual_seed(7)
    for n, d in ((300, 16), (1100, 32)):
        q = torch.randn(n, d, generator=gen, dtype=torch.float64) * 1.3
        k = torch.randn(n, d, generator=gen, dtype=torch.float64) * 1.3
        v = torch.randn(n, d, generator=gen, dtype=torch.float64)
        start = n - 40
        grid = sorted({3, 17, 64, start // 4, start // 2, start - 1})
        compare("random", q, k, v, d ** -0.5, start, 32, grid)
    # 1b. real captures (float64), including a question block and a max4-relevant block
    cap = B.REPO / "data" / "captures"
    for model, f, hi, start in (("llama", "niah_1.L13.pt", 0, 1024), ("qwen", "fwe_5.L7.pt", 1, 4096),
                                ("llama", "vt_6.L20.pt", 1, 16352)):
        q, k, v, scale, _ = h2lab.load_capture(str(cap / model / f), hi, "cpu", torch.float64)
        compare(f"{model}/{f}/h{hi}", q, k, v, scale, start, 32, B.m_grid(start))
    # 3. max4 union matches anchor_gate's rule on one block (same top-m set)
    q, k, v, scale, _ = h2lab.load_capture(str(cap / "qwen" / "niah_2.L20.pt"), 0, "cpu", torch.float64)
    start = 8192
    qw, kh = q[start:start + 32], k[:start]
    p = [torch.softmax(scale * (kh @ qw[a]), dim=0) for a in B.ANCHORS4]
    union = torch.stack(p).max(dim=0).values
    _, info = B.gate_outputs(*window(q, k, v, scale, start, 32), scale, [256], selectors=("max4",))
    ok = set(info["order_max4"][:256].tolist()) == set(torch.topk(union, 256).indices.tolist())
    check("max4 top-256 set == elementwise-max union (anchor_gate rule)", ok)
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
