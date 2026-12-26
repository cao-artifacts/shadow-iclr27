"""CPU checks for the offline rebuttal analyzers (no output files; prints PASS/FAIL, exit 1 on any FAIL).

1. gatecore.gate_outputs equals the archived code/round1/S27/b6_budget_scaling.gate_outputs on the S27 grid
   (random float64 data) and the direct masked softmax of h2lab on an extended grid up to m = N, for L = 32 and
   L = 128 with the scaled anchor rows.
2. common.anchor_rows: (0, 10, 21, 31) at L = 32 and (0, 42, 85, 127) at L = 128.
3. qrow_budget.m_grid_ext contains the S27 grid and m = N.
4. On one archived capture window (read only): norms128 reproduces b4_confirm.analyze (all shared keys, float32)
   and b7_covariation_norms (all four measures of its N/64 keys) exactly; fastcfg's 32-query sub-blocks equal
   the S27 analyzer on the same block; qrow_budget equals the S27 analyzer on the shared grid points.
Run: source code/env.sh; PYTHONDONTWRITEBYTECODE=1 python3 code/rebuttal/offline/tests_offline.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

import common
import gatecore
import h2lab

S, R = common.S, common.R
B6 = common.load_archived("b6_budget_scaling_archived", S / "code" / "round1" / "S27" / "b6_budget_scaling.py")
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def rand_block(nh, L, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = nh + L
    q = torch.randn(n, d, generator=g, dtype=torch.float64)
    k = torch.randn(n, d, generator=g, dtype=torch.float64) * 1.5
    v = torch.randn(n, d, generator=g, dtype=torch.float64)
    return q, k, v, 0.4


def direct(dn, scale, grid, anchors):
    qw, kh, vh, vc, lh, lc = dn["qw"], dn["kh"], dn["vh"], dn["vc"], dn["lh"], dn["lc"]
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    s4 = wa.clone()
    for ai in anchors[1:]:
        s4 = torch.maximum(s4, torch.softmax(scale * (kh @ qw[ai]), dim=0))
    out = {}
    for gi, m in enumerate(grid):
        masks = {"first": h2lab.topk_mask(wa, m)[None, :], "max4": h2lab.topk_mask(s4, m)[None, :], "own": h2lab.topk_mask(lh, m)}
        for sel, mask in masks.items():
            out[(sel, "zero", gi)] = h2lab.softmax_output(torch.where(mask, lh, base), lc, vh, vc)[0]
            out[(sel, "drop", gi)] = h2lab.softmax_output(torch.where(mask, lh, torch.full_like(lh, float("-inf"))), lc, vh, vc)[0]
    return out


def test_gatecore():
    import qrow_budget as Q
    for L, nh in ((32, 700), (128, 900)):
        q, k, v, s = rand_block(nh, L, seed=L)
        dn = gatecore.block_inputs(q, k, v, s, nh, L)
        anchors = common.anchor_rows(L)
        grid = Q.m_grid_ext(nh)
        outs, _ = gatecore.gate_outputs(dn["qw"], dn["kh"], dn["vh"], dn["kc"], dn["vc"], dn["lh"], dn["lc"], s, grid,
                                        anchor_rows=anchors, chunk=37)
        ref = direct(dn, s, grid, anchors)
        worst = max(float((outs[(sel, rem)][gi] - ref[(sel, rem, gi)]).abs().max()) for (sel, rem, gi) in ref)
        check(f"gatecore == direct masked softmax (L={L}, N={nh}, grid to m=N, chunked own)", worst <= 1e-10, f"max {worst:.2e}")
        exact = max(float((outs[key][-1] - dn["ref"]).abs().max()) for key in outs)
        check(f"m = N reproduces dense attention (L={L})", exact <= 1e-12, f"max {exact:.2e}")
        if L == 32:
            g27 = B6.m_grid(nh)
            o_new, _ = gatecore.gate_outputs(dn["qw"], dn["kh"], dn["vh"], dn["kc"], dn["vc"], dn["lh"], dn["lc"], s, g27)
            o_old, _ = B6.gate_outputs(dn["qw"], dn["kh"], dn["vh"], dn["kc"], dn["vc"], dn["lh"], dn["lc"], s, g27)
            worst = max(float((o_new[key] - o_old[key]).abs().max()) for key in o_old)
            check("gatecore == archived b6_budget_scaling.gate_outputs on the S27 grid", worst <= 1e-13, f"max {worst:.2e}")


def test_rules():
    import qrow_budget as Q
    check("anchor_rows(32) == (0,10,21,31)", common.anchor_rows(32) == (0, 10, 21, 31))
    check("anchor_rows(128) == (0,42,85,127)", common.anchor_rows(128) == (0, 42, 85, 127))
    g = Q.m_grid_ext(16352)
    check("m_grid_ext(16352) contains the S27 grid and N", set(B6.m_grid(16352)) <= set(g) and g[-1] == 16352,
          str(g))


class FakeCtx:
    def __init__(self, q, k, v, scale, start, length, geom, info):
        import capsweep
        self._c = capsweep.Ctx(q, k, v, scale, start, length, geom, info["identity"], info)

    def __getattr__(self, name):
        return getattr(self._c, name)


def test_real_window():
    import capsweep
    import b4_confirm
    from b0_sweep import load_geometry
    import norms128
    import qrow_budget
    import fastcfg
    b7 = common.load_archived("b7_covariation_norms_archived", S / "code" / "anchor" / "b7_covariation_norms.py")
    geoms = load_geometry(str(R / "data" / "geometry_compact.npz"))
    path = R / "data" / "captures" / "llama" / "niah_5.L7.pt"
    for dtype in (torch.float32,):
        q, k, v, scale, meta = h2lab.load_capture(str(path), 1, "cpu", dtype)
        identity = "llama.L7.h1"
        n = q.shape[0]
        for wname, start, length in h2lab.window_spec(n):
            info = dict(model="llama", task="niah", seq_index=5, layer=7, head_index=1, head=meta["original_head_id"],
                        window=wname, unit=f"llama.niah_5.L7.h{meta['original_head_id']}", meta=meta, n=n, identity=identity)
            ctx = capsweep.Ctx(q, k, v, scale, start, length, geoms[identity], identity, info)
            r_new = norms128.analyze(ctx)["errors"]
            r_b4 = b4_confirm.analyze(q, k, v, scale, start, length, geoms[identity], identity)["errors"]
            shared = [kk for kk in r_b4 if f"vmax.{kk}" in r_new]
            worst = max(float(np.abs(r_new[f"vmax.{kk}"] - r_b4[kk]).max()) for kk in shared)
            check(f"norms128 vmax == b4_confirm on {len(shared)} keys ({wname})", worst == 0.0, f"max {worst:.2e}")
            ctx2 = capsweep.Ctx(q, k, v, scale, start, length, geoms[identity], identity, info)
            r_b7 = b7.analyze(ctx2)["errors"]
            worst = max(float(np.abs(r_new[kk] - r_b7[kk]).max()) for kk in r_b7)
            check(f"norms128 == b7_covariation_norms on all {len(r_b7)} keys ({wname})", worst == 0.0, f"max {worst:.2e}")
    # float64: qrow_budget / fastcfg against the archived S27 analyzer on the question block
    q, k, v, scale, meta = h2lab.load_capture(str(path), 1, "cpu", torch.float64)
    n = q.shape[0]
    os.environ["QROW_META"] = f"llama={R}/data/wl/fd_llama3b_16k/meta.json"
    start, length = n - 32, 32
    info = dict(model="llama", task="niah", seq_index=5, layer=7, head_index=1, head=meta["original_head_id"],
                window="late", unit="u", meta=meta, n=n)
    ctx = capsweep.Ctx(q, k, v, scale, start, length, None, "llama.L7.h1", info)
    new = qrow_budget.analyze(ctx)["scalars"]
    # the archived analyzer reads data/wl under its own REPO (absent in S): give it the same question_start
    qs = common.question_record("llama", "niah_5")["question_start"]
    B6.question_starts = lambda model: {"niah_5": qs}
    ctx_old = capsweep.Ctx(q, k, v, scale, start, length, None, "llama.L7.h1", info)
    old = B6.analyze(ctx_old)["scalars"]
    gi = [new["m"].index(m) for m in old["m"]]
    worst = 0.0
    for kk, vals in old.items():
        if kk.startswith("err."):
            worst = max(worst, max(abs(new[kk][g] - x) / max(abs(x), 1e-30) for g, x in zip(gi, vals)))
    check("qrow_budget == archived S27 analyzer on the shared grid (relative, 7 s.f. rounding)", worst <= 1e-6, f"max rel {worst:.2e}")
    check("qrow_budget m = N sanity", new["sanity.max_rel_at_N"] <= 1e-9, f"{new['sanity.max_rel_at_N']:.2e}")
    # fastcfg late:128 -> last 32-sub-block = the S27 question block
    info128 = dict(info, window="late.L128")
    ctx128 = capsweep.Ctx(q, k, v, scale, n - 128, 128, None, "llama.L7.h1", info128)
    f = fastcfg.analyze(ctx128)["scalars"]
    worst = 0.0
    for sel in ("first", "max4"):
        for rem in ("zero", "drop"):
            for met in ("l2v", "rel"):
                for lab_i, m in enumerate(f["t32.sb3.m_eff"]):
                    old_v = old[f"err.{sel}.{rem}.{met}"][old["m"].index(m)]
                    worst = max(worst, abs(f[f"t32.sb3.{sel}.{rem}.{met}.mean"][lab_i] - old_v) / abs(old_v))
    check("fastcfg 32-query sub-block 3 of late:128 == S27 question block", worst <= 1e-6, f"max rel {worst:.2e}")
    check("fastcfg max4 rows at L=128", f["anchor_rows"] == [0, 42, 85, 127])


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_rules()
    test_gatecore()
    test_real_window()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}")
    sys.exit(1 if FAILS else 0)
