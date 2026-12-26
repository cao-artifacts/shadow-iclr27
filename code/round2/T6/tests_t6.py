"""Synthetic CPU tests for the T6 analyzers (no real captures; seconds).

Run:  source code/env.sh && OMP_NUM_THREADS=1 python3 code/round2/T6/tests_t6.py
Checks on random windows built through capsweep.Ctx (float64 for t6a_projected, float32 for t6b_basis):
  t6a  arm identities (E empty -> p2, E = all keys -> diag / dense up to rounding, H u S = H when S is in H, sink and
       H' masks), the existing arms equal a direct e3_kernels-style computation bitwise, prop:weighted has zero
       violations in both versions, the parts over H and S add up, the oracle exact set minimises the projected
       Gamma_i among m-sets, the S22 control-set sizes and masses, H minus S inside H'.
  t6b  the restricted basis equals the S22 construction, H' = H when the sink positions carry no mass beyond H, capture
       ratios lie in [0, 1] (up to rounding), the recentred H' basis equals H' when kbar_S' = kbar, notS_rc capture of
       J_S' is 1 for its own basis.
Exit 0 iff every check passes.
"""
from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import numpy as np          # noqa: E402
import torch                # noqa: E402

import capsweep             # noqa: E402
import h2lab                # noqa: E402
import t6a_projected as A   # noqa: E402
import t6b_basis as B       # noqa: E402

OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""), flush=True)


def make_ctx(seed, n=1600, start=1024, length=32, dim=16, dtype=torch.float64, sink_boost=4.0):
    """A random window whose first keys carry extra anchor mass (a synthetic sink)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, dim, generator=g, dtype=torch.float64)
    k = torch.randn(n, dim, generator=g, dtype=torch.float64)
    v = torch.randn(n, dim, generator=g, dtype=torch.float64)
    a = q[start]
    k[:4] += sink_boost * a / a.norm() * torch.tensor([1.0, 0.6, 0.3, 0.1], dtype=torch.float64)[:, None]
    m = torch.randn(dim, dim, generator=g, dtype=torch.float64)
    spd = m @ m.T / dim + torch.eye(dim, dtype=torch.float64)
    ev, evec = torch.linalg.eigh(spd)
    root = evec @ torch.diag(ev.sqrt()) @ evec.T
    invroot = evec @ torch.diag(1 / ev.sqrt()) @ evec.T
    gb, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
    geom = dict(root=root.numpy(), invroot=invroot.numpy(), global_basis=gb.numpy())
    scale = 1 / math.sqrt(dim)
    info = dict(model="llama", task="niah", seq_index=4, layer=3, head_index=0, head=0, window="quarter",
                unit=f"llama.synthetic_{seed}.L3.h0", meta={}, n=n)
    return capsweep.Ctx(q.to(dtype), k.to(dtype), v.to(dtype), scale, start, length, geom, "llama.L3.h0", info)


def decomposition(ctx):
    """Direct e3_kernels-style quantities for the checks."""
    d = ctx.dense()
    qw, kh, lh, nh = d["qw"], d["kh"], d["lh"], d["nh"]
    s = ctx.scale
    a = qw[0]
    sa = s * (kh @ a)
    wa = torch.softmax(sa, 0)
    kbar = wa @ kh
    kc_ = kh - kbar
    root = torch.as_tensor(ctx.geom["root"], dtype=ctx.dtype)
    invroot = torch.as_tensor(ctx.geom["invroot"], dtype=ctx.dtype)
    vt = math.sqrt(s) * kc_ @ root
    ut = math.sqrt(s) * (qw - a) @ invroot
    base = sa[None, :] + s * ((qw - a) @ kbar)[:, None]
    ck = (kc_ * wa[:, None]).T @ kc_
    joint = s**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    order = torch.argsort(evals, descending=True)
    b8 = evecs[:, order].to(ctx.dtype)[:, :8]
    t = (ut @ b8) @ (vt @ b8).T
    return dict(wa=wa, base=base, t=t, lh=lh, nh=nh, inter=ut @ vt.T, d=d)


def test_t6a():
    viol_total, part_err, oracle_ok, ctrl_ok, sub_ok, eq_ok = 0, 0.0, True, True, True, True
    for seed in range(6):
        ctx = make_ctx(seed)
        r = A.analyze(ctx)
        e, sc, vec = r["errors"], r["scalars"], r["vectors"]
        dc = decomposition(ctx)
        d = dc["d"]
        base, t, lh, wa, nh = dc["base"], dc["t"], dc["lh"], dc["wa"], dc["nh"]
        lp2 = A.log_p2(t)
        m = max(1, int(round(nh / 128)))
        mask = h2lab.topk_mask(wa, m)[None, :]

        def err(logits):
            out, _ = h2lab.softmax_output(logits, d["lc"], d["vh"], d["vc"])
            return ctx.err(out)
        direct = {"p2": err(base + lp2), "diag": err(base + t), "gate128_zero": err(torch.where(mask, lh, base)),
                  "gate128_p2": err(torch.where(mask, lh, base + lp2)), "gate128_exactexp": err(torch.where(mask, lh, base + t))}
        eq_ok &= all(np.array_equal(e[k], v) for k, v in direct.items())
        none = torch.zeros_like(mask)
        eq_ok &= np.array_equal(err(torch.where(none, base + t, base + lp2)), e["p2"])
        eq_ok &= np.array_equal(err(torch.where(~none, base + t, base + lp2)), e["diag"])
        eq_ok &= np.allclose(err(torch.where(~none, lh, base + lp2)), 0, atol=1e-12)
        sink = torch.arange(nh) < 4
        hp = A.topk_excluding_sink(wa, m)
        sub_ok &= bool(hp[:4].sum() == 0) and int(hp.sum()) == m and sc["HminusS_in_Hp"] == 1
        sub_ok &= sc["n_HandS"] == int((mask[0] & sink).sum()) and abs(sc["mass_S"] - float(wa[:4].sum())) < 1e-15
        sub_ok &= np.array_equal(e["gate128_p2_projexact"], err(torch.where(mask, base + t, base + lp2)))
        sub_ok &= np.array_equal(e["hprime128_p2"], err(torch.where(hp[None, :], lh, base + lp2)))
        if sc["n_HandS"] == 4:
            sub_ok &= np.array_equal(e["gate128_or_sink_p2"], e["gate128_p2"])
        viol_total += sc["wkviol.dense"] + sc["wkviol.proj"]
        for X in A.MAIN_ARMS:
            # the H part never exceeds the total, the parts are nonnegative
            for p in ("d", "p"):
                tot, pH, pS = vec[f"wk.{X}.{p}"], vec[f"wk.{X}.{p}H"], vec[f"wk.{X}.{p}S"]
                part_err = max(part_err, float(np.max(pH - tot)), float(np.max(pS - tot)), float(-np.min(pH)), float(-np.min(pS)))
        # projected Gamma of "e^t on E, P2 elsewhere" is smallest for the per-row oracle among m-sets
        st = t.max(dim=1, keepdim=True).values
        defect = wa[None, :] * (torch.exp(lp2 - st) - torch.exp(t - st)).abs()
        om = h2lab.topk_mask(defect, m)
        g_or = (defect * ~om).sum(1)
        g_top = (defect * ~mask).sum(1)
        oracle_ok &= bool((g_or <= g_top + 1e-15).all())
        ctrl_ok &= all(sc[f"ctrl.{c}.size"] == m for c in ("unif0", "unif1", "unif2", "next", "pas0", "pas1", "pas2"))
        ctrl_ok &= all(sc[f"ctrl.mm{s}.M"] >= sc["mass_H"] * (1 - 1e-12) for s in range(3))
        ctrl_ok &= all(k in e for k in A.CTRL_ARMS) and all(f"vsdiag.{k}" in e for k in A.MAIN_ARMS)
        ctrl_ok &= float(np.abs(e["vsdiag.diag"]).max()) == 0.0
    check("t6a: existing arms equal the direct e3_kernels computation bitwise; E empty -> p2, E all -> diag, full -> dense", eq_ok)
    check("t6a: sink / H' masks, projexact and H' arms, H u S = H when S in H", sub_ok)
    check("t6a: prop:weighted, 0 violations (dense and projected) on 6 windows", viol_total == 0, f"{viol_total}")
    check("t6a: kernel-error parts over H and S are nonnegative and at most the total", part_err <= 1e-15, f"{part_err:.1e}")
    check("t6a: per-row oracle minimises the projected Gamma among m-sets (vs top-m)", oracle_ok)
    check("t6a: control sets (sizes, mass-matched mass, keys present)", ctrl_ok)


def test_t6a_sinkfree():
    """With no sink boost and the sink positions outside H, the sink-only arm moves only 4 keys, H' = H."""
    ctx = make_ctx(11, sink_boost=0.0)
    r = A.analyze(ctx)
    sc = r["scalars"]
    same = sc["n_HandS"] > 0 or np.array_equal(r["errors"]["hprime128_p2"], r["errors"]["gate128_p2"])
    check("t6a: H' = H when S is outside H", same, f"n_HandS={sc['n_HandS']}")


def test_t6b():
    ok_cap, ok_rep, ok_rc = True, True, True
    for seed in range(4):
        ctx = make_ctx(seed, dtype=torch.float32)
        r = B.analyze(ctx)
        sc, e = r["scalars"], r["errors"]
        for key, v in sc.items():
            if key.endswith(".cap") or key.endswith(".capS") or key == "capS.local":
                ok_cap &= -1e-12 <= v <= 1 + 1e-9
        ok_cap &= abs(sc["notS_rc.capS"] - 1) < 1e-9
        # S22 restricted-basis construction, recomputed directly
        d = ctx.dense()
        kh64 = d["kh"].double()
        beta = ctx.scale
        root = torch.as_tensor(ctx.geom["root"], dtype=torch.float64)
        pa = torch.softmax(beta * (kh64 @ d["qw"][0].double()), 0)
        w = math.sqrt(beta) * (kh64 - pa @ kh64) @ root
        jm = B.sym((w * pa[:, None]).T @ w)
        lam, vec = B.eigh_desc(jm)
        wa32 = torch.softmax(beta * (d["kh"] @ d["qw"][0]), 0)
        for frac in B.FRACS:
            tag = B.ftag(frac)
            m = max(1, int(round(frac * d["nh"])))
            mk = h2lab.topk_mask(wa32, m)
            vh = B.eigh_desc(B.sym((w[mk] * pa[mk][:, None]).T @ w[mk]))[1][:, :8]
            cap = float(torch.trace(vh.T @ jm @ vh)) / float(lam[:8].sum())
            ok_rep &= abs(cap - sc[f"{tag}.r8.cap"]) < 1e-12 and sc[f"{tag}.m"] == m
            ok_rep &= all(k in e for k in (f"{tag}.restricted.r8", f"{tag}.hprime.r8", f"{tag}.hprime_rc.r8"))
        ok_rep &= all(k in e for k in ("local.r8.exactexp", "global.r8.exactexp", "anchor_only.r0", "notS.r8", "notS_rc.r8"))
    # recentred basis equals the full-centre basis when the sink keys sit exactly at kbar (kbar_S' = kbar)
    ctx = make_ctx(21, dtype=torch.float64, sink_boost=0.0)
    d = ctx.dense()
    kh = ctx.k
    pa = torch.softmax(ctx.scale * (kh[:ctx.start] @ d["qw"][0]), 0)
    kbar = pa @ kh[:ctx.start]
    for _ in range(50):                    # fixed point: put the sink keys at the tilted mean
        kh[:4] = kbar
        pa = torch.softmax(ctx.scale * (kh[:ctx.start] @ d["qw"][0]), 0)
        kbar = pa @ kh[:ctx.start]
    ctx.cache.clear()
    r = B.analyze(ctx)
    sc = r["scalars"]
    ok_rc &= abs(sc["f0.007812.hprime.cap"] - sc["f0.007812.hprime_rc.cap"]) < 1e-8
    check("t6b: capture ratios in [0,1], notS_rc captures its own J_S' fully", ok_cap)
    check("t6b: restricted basis / capture equal the S22 construction; all keys present", ok_rep)
    check("t6b: recentred H' basis = H' basis when the sink keys sit at kbar", ok_rc,
          f"{sc['f0.007812.hprime.cap']:.10f} vs {sc['f0.007812.hprime_rc.cap']:.10f}")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    test_t6a()
    test_t6a_sinkfree()
    test_t6b()
    print(f"{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)
