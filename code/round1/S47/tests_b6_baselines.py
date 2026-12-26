"""Tests of code/anchor/b6_baselines.py (plan step S47).

  A  every error key and every equal-storage scalar of b6_baselines.analyze equals an independent direct per-key
     implementation in float64 on synthetic windows (selectors from torch.topk / explicit loops, COBS-style scores from
     the full d x d block covariance, per-key logits, numpy k-means), all selectors, remainders and budgets
  B  unit tests of the specification (S47 method, S72 11.2-11.6):
       ResKV-style: r = |O| with one key per cluster and the gate off equals exact attention
       MomentKV-style first order: exact when |O| = 1; exact when the logits inside O are all equal (every query
         orthogonal to k_j - k-bar^u); halving the spread of the O logits divides the error by about 4
       QuoKA-style: with a single query in the block the representative row is q_0; dot scoring gives the anchor-1
         set; cosine scoring gives it when all keys have equal norm
       COBS-style: rank 0 is the mean-pool first-order score; identical keys in a block rank blocks by their exact mass;
         key blocks of length 1 with one anchor row give the anchor top-m; the Gram-matrix quadratic form equals the
         d x d covariance eigen form
  C  costs: cells of our gate equal code/tools/cost_ledger.py (S09); QuoKA-style overhead 48.5 + n_a/2 pairs (S72);
     equal-cost m' of the zero-order arm equals S24's m_keypair / m_mac and the MomentKV-style m' = 3m + 130.5 (S72);
     the tilted first-order moment and ResKV-style r = 16 are capped at dense; state numbers
  D  real windows (if data/captures exists): a few test windows against results/b4_test (a1 drop / zero-order,
     per-query drop), results/round1/S20 (per-query zero-order), results/round1/S24 (k-bar_O, tilted first moment,
     4-anchor rows, equal-cost drop arms); prev / prevmean against results/b1 (dev, quarter, L = 32)

Usage:  source code/env.sh; python3 code/round1/S47/tests_b6_baselines.py [--quick] [--no-real]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))
sys.path.insert(0, str(REPO / "code" / "tools"))

import b6_baselines as bb  # noqa: E402
import capsweep  # noqa: E402
import cost_ledger as cl  # noqa: E402
import h2lab  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(name=name, ok=bool(ok), detail=detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


# ---------------------------------------------------------------- synthetic windows
def synthetic(seed, n_hist, d=16, L=32, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    n = n_hist + L
    base = torch.randn(n, d, generator=g, dtype=dtype)
    k = base * torch.linspace(2.0, 0.3, d, dtype=dtype)
    heavy = torch.randint(0, n_hist, (max(4, n_hist // 40),), generator=g)
    k[heavy] += 2.5 * torch.randn(1, d, generator=g, dtype=dtype)
    q = 0.6 * torch.randn(n, d, generator=g, dtype=dtype) + 0.5 * k.mean(0) + 0.8 * torch.randn(1, d, generator=g, dtype=dtype)
    v = torch.randn(n, d, generator=g, dtype=dtype)
    return q, k, v, 1 / math.sqrt(d), n_hist, L


def make_ctx(q, k, v, scale, start, L):
    info = dict(model="syn", task="syn", seq_index=0, layer=0, head_index=0, head=0, window="quarter",
                unit="syn", meta={}, n=q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, L, None, "syn", info)


# ---------------------------------------------------------------- direct per-key reference
class Direct:
    def __init__(self, q, k, v, scale, start, L):
        self.q, self.k, self.v, self.b, self.start, self.L = q, k, v, scale, start, L
        self.qw, self.kh, self.vh = q[start:start + L], k[:start], v[:start]
        self.kc, self.vc = k[start:start + L], v[start:start + L]
        self.N = start
        self.lh = scale * self.qw @ self.kh.T
        lc = scale * self.qw @ self.kc.T
        legal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        self.lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
        self.ref, _ = h2lab.softmax_output(self.lh, self.lc, self.vh, self.vc)
        vmax = torch.cummax(torch.linalg.norm(v[:start + L], dim=1), dim=0).values[start:start + L]
        self.denom = vmax.clamp_min(1e-30)

    def err(self, out):
        return (torch.linalg.norm(out - self.ref, dim=1) / self.denom).numpy()

    # selectors: (score over history keys or a key set, tilt anchor)
    def anchor(self, name):
        if name == "prev":
            return self.q[self.start - 1]
        if name == "prevmean":
            return self.q[self.start - 32:self.start].mean(0)
        return self.qw[0]

    def select(self, sel, m, score_mode="cos"):
        """Set H (sorted index tensor) and the per-key score used for the ResKV initial centres."""
        N, b = self.N, self.b
        if sel in ("a1", "prev", "prevmean"):
            sc = torch.softmax(b * self.kh @ self.anchor(sel), 0)
        elif sel == "a4":
            sc = torch.stack([torch.softmax(self.lh[p], 0) for p in bb.ANCHORS4]).max(0).values
        elif sel.startswith("q"):
            n_a = int(sel[2])
            pure = sel[1] == "a"
            mq = self.qw.mean(0)
            cos = [float(torch.dot(self.qw[i], mq) / (self.qw[i].norm() * mq.norm())) for i in range(self.L)]
            srt = sorted(range(self.L), key=lambda i: (cos[i], i))
            reps = srt[:n_a] if pure else [0] + [i for i in srt if i != 0][: n_a - 1]
            if score_mode == "cos":
                rows = [torch.nn.functional.cosine_similarity(self.qw[r][None, :], self.kh, dim=1) for r in reps]
            else:
                rows = [self.lh[r] for r in reps]
            sc = torch.stack(rows).max(0).values
        elif sel.startswith("cobsx"):
            rows = [0] if sel == "cobsx1" else list(bb.ANCHORS4)
            nb = self.N // 32
            score = sum(torch.softmax(self.lh[r], 0).view(nb, 32).sum(1) for r in rows)
            blks = torch.topk(score, math.ceil(m / 32)).indices
            H = torch.cat([torch.arange(b_ * 32, (b_ + 1) * 32) for b_ in blks.tolist()]).sort().values
            return H, None
        elif sel.startswith("cobs"):
            rows = [0] if sel == "cobs1" else list(bb.ANCHORS4)
            H = self.cobs_set(rows, m)
            return H, None
        else:
            raise KeyError(sel)
        return torch.topk(sc, m).indices.sort().values, sc

    def cobs_set(self, rows, m, lk=32, rank=4):
        nb = self.N // lk
        s = torch.zeros(len(rows), nb, dtype=self.kh.dtype)
        for b_ in range(nb):
            Kb = self.kh[b_ * lk:(b_ + 1) * lk]
            kb = Kb.mean(0)
            Sig = (Kb - kb).T @ (Kb - kb) / lk
            ev, U = torch.linalg.eigh(Sig)
            lam, U = ev[-rank:], U[:, -rank:]
            for ri, r in enumerate(rows):
                qa = self.qw[r]
                s[ri, b_] = self.b * qa @ kb + 0.5 * self.b ** 2 * float((lam * (qa @ U) ** 2).sum())
        score = torch.softmax(s, 1).sum(0)
        nsel = math.ceil(m / lk)
        blks = torch.topk(score, nsel).indices
        return torch.cat([torch.arange(b_ * lk, (b_ + 1) * lk) for b_ in blks.tolist()]).sort().values

    # remainders: output rows from explicit per-key logits
    def out_logits(self, hist_logits, extra=None, extra_val=None):
        logits = torch.cat([hist_logits, self.lc], 1)
        vals = torch.cat([self.vh, self.vc], 0)
        if extra is not None:
            logits = torch.cat([logits, extra], 1)                  # L x (N + L + r)
        mx = logits.max(1, keepdim=True).values
        p = torch.exp(logits - mx)
        num = p[:, :self.N + self.L] @ vals
        if extra is not None:
            ev = extra_val if extra_val.dim() == 3 else extra_val[None, :, :].expand(self.L, -1, -1)
            num = num + torch.einsum("lr,lrd->ld", p[:, self.N + self.L:], ev)
        return num / p.sum(1, keepdim=True)

    def remainder(self, sel, rem, H, sc):
        N, b, L = self.N, self.b, self.L
        mask = torch.zeros(N, dtype=torch.bool)
        mask[H] = True
        O = (~mask).nonzero().flatten()
        a = self.anchor(sel)
        sa = b * self.kh @ a
        w = torch.softmax(sa, 0)
        kbar = w @ self.kh
        dq = self.qw - a
        drop_logits = torch.where(mask[None, :], self.lh, torch.full_like(self.lh, float("-inf")))
        if rem == "drop" or len(O) == 0:
            return self.out_logits(drop_logits)
        if rem == "zo":
            base = sa[None, :] + b * (dq @ kbar)[:, None]
            return self.out_logits(torch.where(mask[None, :], self.lh, base))
        wO = w[O]
        T = wO.sum()
        kbO = (wO @ self.kh[O]) / T
        if rem == "kbarO":
            base = sa[None, :] + b * (dq @ kbO)[:, None]
            return self.out_logits(torch.where(mask[None, :], self.lh, base))
        if rem == "m1t":
            mu = (wO @ self.vh[O]) / T
            M1 = ((self.kh[O] - kbO) * (wO / T)[:, None]).T @ self.vh[O]
            ext = (torch.logsumexp(sa, 0) + torch.log(T) + b * (dq @ kbO))[:, None]
            val = (mu[None, :] + b * (dq @ M1))[:, None, :]
            return self.out_logits(drop_logits, ext, val)
        if rem == "m1u":
            n = len(O)
            kb, vb = self.kh[O].mean(0), self.vh[O].mean(0)
            St = (self.vh[O] - vb).T @ (self.kh[O] - kb)            # d_v x d
            ext = (math.log(n) + b * (self.qw @ kb))[:, None]
            val = (vb[None, :] + b * (self.qw @ St.T) / n)[:, None, :]
            return self.out_logits(drop_logits, ext, val)
        if rem.startswith("rk"):
            r = int(rem[2:].replace("off", ""))
            gate = not rem.endswith("off")
            Onp = O.numpy()
            scO = sc[O].numpy()
            init_idx = Onp[np.argsort(-scO, kind="stable")][: min(r, len(O))]
            K = self.kh.numpy()
            Ko = K[Onp]
            C = K[init_idx].copy()
            for _ in range(bb.RESKV_ITERS):
                d2 = ((Ko[:, None, :] - C[None, :, :]) ** 2).sum(-1)
                asg = d2.argmin(1)
                for c in range(C.shape[0]):
                    if (asg == c).any():
                        C[c] = Ko[asg == c].mean(0)
            cnt = np.array([(asg == c).sum() for c in range(C.shape[0])])
            vbar = np.stack([self.vh.numpy()[Onp][asg == c].mean(0) if cnt[c] else np.zeros(self.vh.shape[1])
                             for c in range(C.shape[0])])
            ext = b * self.qw.numpy() @ C.T + np.where(cnt > 0, np.log(np.maximum(cnt, 1)), -np.inf)[None, :]
            if gate:
                lg = torch.cat([drop_logits, self.lc], 1)
                pmax = torch.softmax(lg, 1).max(1).values.numpy()
                g = np.maximum(bb.RESKV_GMIN, 1 / (1 + np.exp(-bb.RESKV_ALPHA * (bb.RESKV_TAU - pmax))))
                ext = ext + np.log(g)[:, None]
            return self.out_logits(drop_logits, torch.as_tensor(ext), torch.as_tensor(vbar))
        raise KeyError(rem)

    def per_query(self, rem, m):
        idx = torch.topk(self.lh, m, dim=1).indices
        mask = torch.zeros_like(self.lh, dtype=torch.bool).scatter_(1, idx, True)
        if rem == "drop":
            return self.out_logits(torch.where(mask, self.lh, torch.full_like(self.lh, float("-inf"))))
        a = self.qw[0]
        sa = self.b * self.kh @ a
        kbar = torch.softmax(sa, 0) @ self.kh
        base = sa[None, :] + self.b * ((self.qw - a) @ kbar)[:, None]
        return self.out_logits(torch.where(mask, self.lh, base))


def test_direct(seeds, n_hists):
    worst_err, worst_eqb, nkeys = 0.0, 0.0, 0
    for seed in seeds:
        for n_hist in n_hists:
            q, k, v, sc, start, L = synthetic(seed, n_hist)
            ctx = make_ctx(q, k, v, sc, start, L)
            res = bb.analyze(ctx)
            dr = Direct(q, k, v, sc, start, L)
            N = start
            zo_ref = {}
            for sel, rem in bb.cells():
                for tag in bb.TAGS:
                    m = bb.budget_m(tag, N)
                    key = bb.cell_key(sel, tag, rem)
                    if sel == "pq":
                        out = dr.per_query(rem, m)
                    else:
                        H, score = dr.select(sel, m)
                        out = dr.remainder(sel, rem, H, score)
                    e = dr.err(out)
                    worst_err = max(worst_err, float(np.abs(e - res["errors"][key]).max()))
                    nkeys += 1
                    # equal storage: independent B, zero-order arm of the reference selector at m'_B
                    state = {"drop": 0, "zo": 257, "kbarO": 257, "m1u": 1 + 128 + 128 + 128 * 128,
                             "m1t": 257 + 128 * 128}.get(rem)
                    if rem.startswith("rk"):
                        state = int(rem[2:].replace("off", "")) * 257
                    me = m
                    if sel.startswith("cobs"):
                        me = min(N, 32 * math.ceil(m / 32))
                        if not sel.startswith("cobsx"):
                            state = 640 * math.ceil(N / 32) + (257 if rem == "zo" else 0)
                    if sel == "pq":
                        state = 32 * 257 if rem == "zo" else 0
                    mp = min(max(1, int(round((me * 256 + state - 257) / 256))), N)
                    refsel = "a4" if sel in ("a4", "qa4", "qb4", "cobs4", "cobsx4") else "a1"
                    if (refsel, mp) not in zo_ref:
                        Hr, scr = dr.select(refsel, mp)
                        zo_ref[(refsel, mp)] = float(np.mean(dr.err(dr.remainder(refsel, "zo", Hr, scr))))
                    worst_eqb = max(worst_eqb, abs(zo_ref[(refsel, mp)] - res["scalars"][f"eqB.{key}.err"]))
                    if res["scalars"][f"eqB.{key}.m"] != mp:
                        worst_eqb = float("inf")
            # equal-cost arms
            for key, val in res["errors"].items():
                if key.startswith("eqc."):
                    sel = key.split(".")[1]
                    mp = res["scalars"][key + ".m"]
                    H, score = dr.select(sel, mp)
                    worst_err = max(worst_err, float(np.abs(dr.err(dr.remainder(sel, "drop", H, score)) - val).max()))
                    nkeys += 1
    check("A1 every error key (all cells, budgets, equal-cost drop arms) == direct per-key float64 reference",
          worst_err < 1e-9, f"{nkeys} keys, max |diff| {worst_err:.1e}")
    check("A2 equal-storage zero-order scalars (m'_B and window-mean error) == direct reference", worst_eqb < 1e-9,
          f"max |diff| {worst_eqb:.1e}")


# ---------------------------------------------------------------- B: specification unit tests
def test_reskv_exact():
    q, k, v, sc, start, L = synthetic(3, 20)          # N = 20, f = 1/4 -> m = 5, |O| = 15 < 16 clusters
    ctx = make_ctx(q, k, v, sc, start, L)
    res = bb.analyze(ctx, fracs=(0.25,))
    e_off = float(np.max(res["errors"]["a1.f0.250000.rk16off"]))
    e_on = float(np.max(res["errors"]["a1.f0.250000.rk16"]))
    check("B1 ResKV-style r >= |O| (one key per cluster), gate off == exact attention", e_off < 1e-12,
          f"max err {e_off:.1e}; gate on {e_on:.1e} (not exact by design)")
    kk = torch.randn(40, 8, dtype=torch.float64)
    asg, C, cnt = bb.kmeans(kk, kk.clone())
    check("B2 k-means with every key as its own initial centre keeps one key per cluster",
          bool((cnt == 1).all()) and float((C - kk).abs().max()) == 0.0)


def moment_window(sigma, seed=5, n_hist=64, d=16, L=32, n_special=16):
    """History: n_special high-mass keys (selected at f = 1/4) and n_hist - n_special keys that differ only in the
    coordinates the queries do not use (plus sigma times a component the queries do use)."""
    g = torch.Generator().manual_seed(seed)
    n = n_hist + L
    q = torch.zeros(n, d, dtype=torch.float64)
    q[:, :4] = 0.5 * torch.randn(n, 4, generator=g, dtype=torch.float64) + torch.tensor([2.0, 1.0, 0.5, 0.0], dtype=torch.float64)
    k = torch.zeros(n, d, dtype=torch.float64)
    k[:, 4:] = torch.randn(n, d - 4, generator=g, dtype=torch.float64)
    k[:, :4] = torch.tensor([0.2, -0.1, 0.3, 0.1], dtype=torch.float64)
    k[:, :4] += sigma * torch.randn(n, 4, generator=g, dtype=torch.float64)
    k[:n_special, :4] = torch.tensor([3.0, 2.0, 1.0, 0.5], dtype=torch.float64) + 0.3 * torch.randn(n_special, 4, generator=g, dtype=torch.float64)
    v = torch.randn(n, d, generator=g, dtype=torch.float64)
    return q, k, v, 1 / math.sqrt(d), n_hist, L


def test_moment():
    q, k, v, sc, start, L = moment_window(0.0)
    res = bb.analyze(make_ctx(q, k, v, sc, start, L), fracs=(0.25,))
    e0 = float(np.max(res["errors"]["a1.f0.250000.m1u"]))
    eo = float(np.max(res["errors"]["a1.f0.250000.kbarO"]))
    check("B3 MomentKV-style first order exact when the logits inside O are all equal", e0 < 1e-12,
          f"max err {e0:.1e} (k-bar_O zero-order also exact: {eo:.1e})")
    errs = []
    for s_ in (0.08, 0.04):
        q, k, v, sc, start, L = moment_window(s_)
        errs.append(float(np.mean(bb.analyze(make_ctx(q, k, v, sc, start, L), fracs=(0.25,))["errors"]["a1.f0.250000.m1u"])))
    ratio = errs[1] / errs[0]
    check("B4 MomentKV-style: halving the spread of the O logits divides the error by about 4 (O(sigma^2))",
          0.2 < ratio < 0.3, f"errors {errs[0]:.2e} -> {errs[1]:.2e}, ratio {ratio:.3f}")
    q, k, v, sc, start, L = synthetic(11, 8)
    res = bb.analyze(make_ctx(q, k, v, sc, start, L), fracs=(0.875,))  # m = 7, |O| = 1
    e1 = float(np.max(res["errors"]["a1.f0.875000.m1u"]))
    check("B5 MomentKV-style first order exact when |O| = 1", e1 < 1e-12, f"max err {e1:.1e}")


def test_quoka():
    q, k, v, sc, start, L = synthetic(7, 96, L=1)
    ctx = make_ctx(q, k, v, sc, start, 1)
    reps = bb.quoka_reps(q[start:start + 1], 1, True)
    check("B6 QuoKA-style with one query in the block: representative row is q_0", reps.tolist() == [0])
    def same_set(res, s, t):     # identical exact set (overlap 1) and the same output up to the summation order
        return (res["scalars"][f"{s}.{t}.overlap_a1"] == 1.0
                and float(np.abs(res["errors"][f"{s}.{t}.drop"] - res["errors"][f"a1.{t}.drop"]).max()) < 1e-12)

    res = bb.analyze(ctx, quoka_score_mode="dot")
    same = all(same_set(res, s, t) for s in ("qa1", "qb1") for t in bb.TAGS)
    check("B7 QuoKA-style, one query, dot scoring: exact set == anchor-1 (every budget)", same)
    res = bb.analyze(ctx, quoka_score_mode="cos")
    diff = any(res["scalars"][f"qa1.{t}.overlap_a1"] < 1.0 for t in bb.TAGS)
    kn = k.clone()
    kn[:start] = kn[:start] / torch.linalg.norm(kn[:start], dim=1, keepdim=True) * 3.0
    res2 = bb.analyze(make_ctx(q, kn, v, sc, start, 1), quoka_score_mode="cos")
    same2 = all(same_set(res2, "qa1", t) for t in bb.TAGS)
    check("B8 QuoKA-style, one query, cosine scoring: == anchor-1 when all keys have equal norm (differs otherwise)",
          same2 and diff, f"equal norms identical: {same2}; unequal norms differ: {diff}")


def test_cobs():
    g = torch.Generator().manual_seed(21)
    N, d, lk = 256, 16, 32
    kh = torch.randn(N, d, generator=g, dtype=torch.float64) * torch.linspace(2, .3, d, dtype=torch.float64)
    rows = torch.randn(4, d, generator=g, dtype=torch.float64)
    beta = 0.25
    o0 = bb.cobs_block_order(kh, rows, beta, lk, 0)
    kb = kh.view(N // lk, lk, d).mean(1)
    sc0 = torch.softmax(beta * rows @ kb.T, 1).sum(0)
    exp0 = torch.argsort(sc0, descending=True, stable=True)
    check("B9 COBS-style rank 0 == mean-pool first-order block score", torch.equal(o0.view(-1, lk)[:, 0] // lk, exp0))
    # Gram form == covariance eigen form
    Kb = kh.view(N // lk, lk, d)
    quad_direct = []
    for b_ in range(N // lk):
        Kc = Kb[b_] - Kb[b_].mean(0)
        ev, U = torch.linalg.eigh(Kc.T @ Kc / lk)
        quad_direct.append(((rows @ U[:, -4:]) ** 2 * ev[-4:]).sum(1))
    quad_direct = torch.stack(quad_direct)                        # nb x n_a
    Kc = Kb - Kb.mean(1, keepdim=True)
    _, W = torch.linalg.eigh(Kc @ Kc.transpose(1, 2) / lk)
    quad_gram = ((W[:, :, -4:].transpose(1, 2) @ (Kc @ rows.T)) ** 2).sum(1) / lk
    check("B10 COBS-style Gram-matrix quadratic form == top-4 covariance eigen form",
          float((quad_direct - quad_gram).abs().max()) < 1e-9, f"max |diff| {float((quad_direct - quad_gram).abs().max()):.1e}")
    # identical keys inside every block: Sigma_b = 0, ranking == exact block mass ranking
    kid = torch.repeat_interleave(torch.randn(N // lk, d, generator=g, dtype=torch.float64), lk, dim=0)
    o1 = bb.cobs_block_order(kid, rows[:1], beta, lk, 4)
    mass = torch.logsumexp((beta * rows[:1] @ kid.T).view(N // lk, lk), dim=1)
    check("B11 COBS-style, identical keys in each block: block order == exact block mass order",
          torch.equal(o1.view(-1, lk)[:, 0] // lk, torch.argsort(mass, descending=True, stable=True)))
    # key blocks of length 1, one anchor row: anchor top-m
    o2 = bb.cobs_block_order(kh, rows[:1], beta, 1, 4)
    top = torch.topk(beta * kh @ rows[0], 40).indices
    check("B12 COBS-style, 1-key blocks, one anchor row: first m keys == anchor top-m",
          set(o2[:40].tolist()) == set(top.tolist()))


# ---------------------------------------------------------------- C: costs
def test_costs():
    ok = True
    for s, m, n_a in ((4096, 32, 1), (16352, 128, 4), (8192, 2048, 4)):
        sel = "a1" if n_a == 1 else "a4"
        ok &= bb.cell_cost(sel, "zo", s, m, "pairs") == cl.keypair_block_pairs(s, m, n_a, "mean")
        ok &= bb.cell_cost(sel, "drop", s, m, "pairs") == cl.keypair_block_pairs(s, m, n_a, "drop")
        ok &= bb.cell_cost(sel, "zo", s, m, "macs") == cl.gate_block_macs(s, m, n_a, "mean")
        ok &= bb.cell_cost(sel, "drop", s, m, "macs") == cl.gate_block_macs(s, m, n_a, "drop")
    check("C1 our cells == cost_ledger keypair_block_pairs / gate_block_macs (S09)", ok)
    dq = bb.cell_cost("qb4", "zo", 8192, 2048, "pairs") - bb.cell_cost("a4", "zo", 8192, 2048, "pairs")
    dqa = bb.cell_cost("qa4", "zo", 8192, 2048, "pairs") - bb.cell_cost("qb4", "zo", 8192, 2048, "pairs")
    check("C2 QuoKA-style overhead 48.5 + n_a/2 pairs (S72 11.2); pure rows + tilted remainder add the q_0 row",
          float(dq) == 50.5 and float(dqa) == 8192, f"{float(dq)}, {float(dqa)}")
    import importlib.util
    spec = importlib.util.spec_from_file_location("b6_center", REPO / "code" / "round1" / "S24" / "b6_center.py")
    s24 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s24)
    ok = True
    for n in (1568, 4096, 9999, 16352):
        for f in bb.FRACS:
            m = bb.budget_m(f"f{f:.6f}", n)
            for sel in ("a1", "a4"):
                ok &= bb.eqc_m(sel, "zo", n, m, "pairs")[0] == s24.m_keypair(m, n)
                ok &= bb.eqc_m(sel, "zo", n, m, "macs")[0] == s24.m_mac(m, n)
                ok &= bb.eqc_m(sel, "kbarO", n, m, "pairs")[0] == s24.m_keypair(m, n)
            ok &= abs(bb.eqc_m("a1", "m1u", n, m, "pairs")[1] - (3 * m + 130.5)) < 1e-9
    check("C3 equal-cost m' == S24 m_keypair / m_mac (zero-order, k-bar_O) and MomentKV-style 3m + 130.5 (S72)", ok)
    led = json.load(open(REPO / "results" / "cost" / "cost_ledger.json"))["equal_cost"]
    ok6 = True
    for tag, fr in (("m=N/4", 4), ("m=N/8", 8), ("m=N/128", 128)):
        for N in (4096, 16384, 131072):
            m = N // fr
            ok6 &= abs(bb.eqc_m("a4", "zo", N, m, "macs")[1] - led["tight_mac"][tag]["at_N"][str(N)]["m_prime"]) < 1e-9
            ok6 &= abs(bb.eqc_m("a1", "zo", N, m, "pairs")[1] - led["key_pair"][tag]["m_prime_over_N"] * N) < 1e-9
    check("C6 equal-cost m' of the zero-order arm == results/cost/cost_ledger.json equal_cost (S09 script output)", ok6)
    capped_t = all(bb.eqc_m(s, "m1t", 16352, bb.budget_m(t, 16352), lg)[2] for s in ("a1", "a4") for t in bb.EQC_TAGS for lg in bb.EQC_LEDGERS)
    capped_r = all(bb.eqc_m(s, "rk16", 16352, bb.budget_m(t, 16352), lg)[2] for s in ("a1", "a4") for t in bb.EQC_TAGS for lg in bb.EQC_LEDGERS)
    r4 = bb.eqc_m("a1", "rk4", 16352, 128, "pairs")[0]
    check("C4 tilted first moment and ResKV-style r=16 capped at dense (N=16352); ResKV r=4 m' = 4188 at 1/128 (S72)",
          capped_t and capped_r and r4 == 4188, f"{capped_t}, {capped_r}, r=4 m' {r4}")
    st = [bb.cell_state(s, r, 16352) for s, r in (("a1", "zo"), ("a1", "m1u"), ("a1", "m1t"), ("a1", "rk16"), ("a1", "rk4"), ("pq", "zo"), ("cobs1", "drop"))]
    check("C5 state numbers 257 / 16641 / 16641 / 4112 / 1028 / 8224 / COBS descriptors 640 per 32 keys",
          st == [257, 16641, 16641, 4112, 1028, 8224, 640 * 511], str(st))


# ---------------------------------------------------------------- D: real windows
def test_real(n_windows):
    if not (REPO / "data" / "captures" / "llama").is_dir():
        check("D real windows", True, "data/captures absent -> skipped")
        return
    import tempfile
    tmp = tempfile.mkdtemp(prefix="s47_tests_")
    import subprocess
    subprocess.run([sys.executable, str(REPO / "code" / "anchor" / "capsweep.py"), "sweep", "--analyzer",
                    "b6=b6_baselines:analyze", "--split", "test", "--sample-windows", str(n_windows), "--sample-seed",
                    "20260925", "--threads", "4", "--progress", "0", "--out", tmp], check=True, stdout=subprocess.DEVNULL)
    new = [json.loads(l) for f in glob.glob(f"{tmp}/*/summary.jsonl") for l in open(f)]
    keys = {(r["unit"], r["window"]) for r in new}

    def load(pat):
        out = {}
        for f in glob.glob(str(REPO / pat)):
            for line in open(f):
                r = json.loads(line)
                if (r["unit"], r["window"]) in keys:
                    out[(r["unit"], r["window"])] = r
        return out

    b4 = load("results/b4_test/*/summary.jsonl")
    s24 = load("results/round1/S24/b6_center/test/*/summary.jsonl")
    s20 = load("results/round1/S20/b0_test/*/summary_shard*.jsonl")
    worst = {}

    def upd(name, a, b):
        worst[name] = max(worst.get(name, 0.0), abs(a - b))

    for r in new:
        k, e = (r["unit"], r["window"]), r["err_mean"]
        for t in bb.TAGS:
            upd("b4 a1 drop/zo, per-query drop", e[f"a1.{t}.drop"], b4[k]["err_mean"][f"gate.anchor_mass.{t}.drop"])
            upd("b4 a1 drop/zo, per-query drop", e[f"a1.{t}.zo"], b4[k]["err_mean"][f"gate.anchor_mass.{t}.anchor_only"])
            upd("b4 a1 drop/zo, per-query drop", e[f"pq.{t}.drop"], b4[k]["err_mean"][f"gate.query_own_topk.{t}.drop"])
            upd("S20 per-query zero-order", e[f"pq.{t}.zo"], s20[k]["err_mean"][f"gate.query_own_topk.{t}.anchor_only"])
            upd("S24 a1 kbarO / tilted M1", e[f"a1.{t}.kbarO"], s24[k]["err_mean"][f"a1.{t}.kbarO"])
            upd("S24 a1 kbarO / tilted M1", e[f"a1.{t}.m1t"], s24[k]["err_mean"][f"a1.{t}.kbarO_m1"])
        for t in ("f0.062500", "f0.250000"):
            for rem, sk in (("drop", "drop"), ("zo", "kbar"), ("kbarO", "kbarO"), ("m1t", "kbarO_m1")):
                upd("S24 4-anchor rows", e[f"a4.{t}.{rem}"], s24[k]["err_mean"][f"a4.{t}.{sk}"])
        for sel, t in (("a1", "f0.007812"), ("a1", "f0.062500"), ("a4", "f0.062500")):
            upd("S24 equal-cost drop arms", e[f"eqc.{sel}.{t}.zo.pairs"], s24[k]["err_mean"][f"{sel}.{t}.drop_kp"])
            upd("S24 equal-cost drop arms", e[f"eqc.{sel}.{t}.zo.macs"], s24[k]["err_mean"][f"{sel}.{t}.drop_mac"])
    for name, w in sorted(worst.items()):
        check(f"D {name}: {len(new)} test windows, window-mean |diff| <= 1e-6", w <= 1e-6, f"max {w:.1e}")
    # prev / prevmean against b1 (dev split, quarter window, L = 32)
    b1 = {}
    for line in open(REPO / "results" / "b1" / "llama" / "summary.jsonl"):
        r = json.loads(line)
        if r["length"] == 32:
            b1[r["unit"]] = r
    units = sorted(b1)[:: max(1, len(b1) // 4)][:4]
    w_b1 = 0.0
    for u in units:
        model, rest = u.split(".", 1)
        task_seq, layer, head = rest.rsplit(".", 2)
        task, seq = task_seq.rsplit("_", 1)
        path = REPO / "data" / "captures" / model / f"{task}_{seq}.{layer}.pt"
        for hi in (0, 1):
            qx, kx, vx, scx, meta = h2lab.load_capture(str(path), hi, "cpu", torch.float32)
            if f"h{meta['original_head_id']}" == head:
                break
        n = qx.shape[0]
        st = (n // 4 // 32) * 32
        info = dict(model=model, task=task, seq_index=int(seq), layer=int(layer[1:]), head_index=hi,
                    head=meta["original_head_id"], window="quarter", unit=u, meta=meta, n=n)
        res = bb.analyze(capsweep.Ctx(qx, kx, vx, scx, st, 32, None, "x", info))
        for an in ("prev", "prevmean"):
            for t in ("f0.007812", "f0.015625", "f0.062500"):
                for rem, bk in (("drop", "drop"), ("zo", "anchor_only")):
                    w_b1 = max(w_b1, abs(float(np.mean(res["errors"][f"{an}.{t}.{rem}"])) - b1[u]["err_mean"][f"{an}.{t}.{bk}"]))
    check(f"D prev / prevmean vs results/b1 ({len(units)} dev windows, quarter, L=32), window-mean |diff| <= 1e-6",
          w_b1 <= 1e-6, f"max {w_b1:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    test_direct(seeds=(1,) if a.quick else (1, 2), n_hists=(256,) if a.quick else (256, 320))
    test_reskv_exact()
    test_moment()
    test_quoka()
    test_cobs()
    test_costs()
    if not a.no_real:
        test_real(4 if a.quick else 12)
    nfail = sum(not r["ok"] for r in RESULTS)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(results=RESULTS, n=len(RESULTS), failed=nfail), fh, indent=1)
    print(f"{len(RESULTS) - nfail}/{len(RESULTS)} PASS" if nfail == 0 else f"{nfail} FAIL of {len(RESULTS)}")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
