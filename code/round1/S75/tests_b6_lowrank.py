"""Tests of code/anchor/b6_lowrank.py (plan step S75).

  A  every error key of b6_lowrank.analyze equals a direct per-key implementation (b4_confirm-style logits,
     h2lab.softmax_output, torch.topk selection) in float64 on synthetic windows (both selectors, all budgets,
     drop / zero-order / P2 on the H, G, L bases, standalone P2)
  B  every resource-matched zero-order scalar equals the direct zero-order arm at the m' of solve_m
  C  r = d with the identity basis: the P2_r remainder equals the full-dimensional P2 remainder
     (factor 1 + x + x^2/2 of the true interaction x = beta (q_i - a).(k_j - k-bar), taken from the logits)
  D  explicit M_r-state form: sum_O w phi(z) [v, 1]^T contracted with psi(c) equals the per-key P2 sums, and the
     number of features is cost_ledger.m_r(r) = 1 + r + r(r+1)/2
  E  cost closed forms against code/tools/cost_ledger.py and results/cost/cost_ledger.json (S09): tab:operator rows
     (local r=8 P2, gate 1/128 + zero-order / drop, gate 1/16 + zero-order) at N = 4096 and 16352, key-pair account,
     the review-2 arithmetic of P2_r (r=8 about .83 of dense, r=1 about .063)
  F  solve_m: the zero-order cost at m' matches the target to within half a step; identity (a zero-order target
     gives back its own m); caps
  G  optional real-window regression (if data/captures exists): a few test windows against results/b4_test
     (b4 keys) and results/round1/S24/b6_center (a1/a4 zero-order and drop), max |diff| <= 1e-4 (expected <= 1e-6)

Usage:  source code/env.sh; python3 code/round1/S75/tests_b6_lowrank.py [--quick] [--no-real]
"""
from __future__ import annotations

import argparse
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

import b6_lowrank as bl  # noqa: E402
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
    # keys with a few heavy directions and some high-mass keys, queries correlated with them
    base = torch.randn(n, d, generator=g, dtype=dtype)
    k = base * torch.linspace(2.0, 0.3, d, dtype=dtype)
    heavy = torch.randint(0, n_hist, (max(4, n_hist // 60),), generator=g)
    k[heavy] += 2.5 * torch.randn(1, d, generator=g, dtype=dtype)
    q = 0.6 * torch.randn(n, d, generator=g, dtype=dtype) + 0.5 * k.mean(0) + 0.8 * torch.randn(1, d, generator=g, dtype=dtype)
    v = torch.randn(n, d, generator=g, dtype=dtype)
    scale = 1 / math.sqrt(d)
    a = torch.randn(d, d, generator=g, dtype=dtype)
    root = a @ a.T / d + 0.5 * torch.eye(d, dtype=dtype)        # symmetric positive definite
    invroot = torch.linalg.inv(root)
    gb, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=dtype))
    geom = dict(root=root.numpy(), invroot=invroot.numpy(), global_basis=gb.numpy())
    return q, k, v, scale, n_hist, L, geom


def make_ctx(q, k, v, scale, start, L, geom):
    info = dict(model="syn", task="syn", seq_index=0, layer=0, head_index=0, head=0, window="quarter",
                unit="syn", meta={}, n=q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, L, geom, "syn", info)


class Direct:
    """Per-key reference (independent code path: masks from torch.topk, b4_confirm logits, h2lab.softmax_output)."""

    def __init__(self, q, k, v, scale, start, L, geom):
        dt = q.dtype
        self.L = L
        qw, kh, vh, kc, vc = q[start:start + L], k[:start], v[:start], k[start:start + L], v[start:start + L]
        self.kh, self.vh, self.vc = kh, vh, vc
        self.nh = kh.shape[0]
        self.lh = scale * qw @ kh.T
        lc = scale * qw @ kc.T
        legal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        self.lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
        self.ref, _ = h2lab.softmax_output(self.lh, self.lc, vh, vc)
        vmax = torch.cummax(torch.linalg.norm(v[:start + L], dim=1), dim=0).values[start:start + L]
        self.denom = vmax.clamp_min(1e-30)
        a = qw[0]
        self.scale = scale
        sa = scale * (kh @ a)
        self.wa = torch.softmax(sa, dim=0)
        kbar = self.wa @ kh
        self.kc_ = kh - kbar
        self.base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
        self.root = torch.as_tensor(geom["root"], dtype=dt)
        invroot = torch.as_tensor(geom["invroot"], dtype=dt)
        self.vt = math.sqrt(scale) * self.kc_ @ self.root
        self.ut = math.sqrt(scale) * (qw - a) @ invroot
        self.B_G = torch.as_tensor(geom["global_basis"], dtype=dt)
        ck = (self.kc_ * self.wa[:, None]).T @ self.kc_
        self.B_L = self._eig(scale ** 2 * self.root @ ck @ self.root)
        score = self.wa.clone()
        for pos in bl.ANCHORS4[1:]:
            score = torch.maximum(score, torch.softmax(self.lh[pos], dim=0))
        self.scores = {"a1": self.wa, "a4": score}

    @staticmethod
    def _eig(j):
        ev, evec = torch.linalg.eigh(((j + j.T) / 2).double())
        return evec[:, torch.argsort(ev, descending=True)].to(j.dtype)

    def err(self, logits):
        out, _ = h2lab.softmax_output(logits, self.lc, self.vh, self.vc)
        return (torch.linalg.norm(out - self.ref, dim=1) / self.denom).numpy()

    def mask(self, sel, m):
        return h2lab.topk_mask(self.scores[sel], m)

    def basis(self, name, mask=None):
        if name == "G":
            return self.B_G
        if name == "L":
            return self.B_L
        w = self.wa * mask
        return self._eig(self.scale ** 2 * self.root @ ((self.kc_ * w[:, None]).T @ self.kc_) @ self.root)

    def p2_logit(self, B, r):
        t = (self.ut @ B[:, :r]) @ (self.vt @ B[:, :r]).T
        return self.base + torch.log1p(t + 0.5 * t * t)

    def cell(self, sel, m, rem, basis=None, r=None):
        mask = self.mask(sel, m)[None, :]
        if rem == "drop":
            alt = torch.full_like(self.lh, float("-inf"))
        elif rem == "zo":
            alt = self.base
        else:
            alt = self.p2_logit(self.basis(basis, mask[0]), r)
        return self.err(torch.where(mask, self.lh, alt))

    def solo(self, basis, r):
        return self.err(self.p2_logit(self.basis(basis), r))


def test_direct(seeds, n_hists):
    worst_err, worst_eq, n_err, n_eq = 0.0, 0.0, 0, 0
    worst_key = ""
    for seed in seeds:
        for n_hist in n_hists:
            q, k, v, scale, start, L, geom = synthetic(seed, n_hist)
            res = bl.analyze(make_ctx(q, k, v, scale, start, L, geom))
            dr = Direct(q, k, v, scale, start, L, geom)
            nh = dr.nh
            for key, arr in res["errors"].items():
                parts = key.split(".")
                if parts[0] == "solo":
                    ref = dr.solo(parts[1], int(parts[2][1:]))
                else:
                    sel = parts[0]
                    tag = ".".join(parts[1:3]) if parts[1].startswith("f") else parts[1]
                    rem = parts[-1] if parts[-1] in ("drop", "zo") else parts[-2]
                    m = bl.budget_m(tag, nh)
                    if rem in ("drop", "zo"):
                        ref = dr.cell(sel, m, rem)
                    else:
                        ref = dr.cell(sel, m, "p2", rem[2:], int(parts[-1][1:]))
                diff = float(np.max(np.abs(np.asarray(arr) - ref)))
                n_err += 1
                if diff > worst_err:
                    worst_err, worst_key = diff, key
            mm = bl.matched_m(nh)
            zc = {}
            for key, (mp, _raw) in mm.items():
                sel = key.split(".")[1]
                if (sel, mp) not in zc:
                    zc[(sel, mp)] = float(np.mean(dr.cell(sel, mp, "zo")))
                diff = abs(res["scalars"][key] - zc[(sel, mp)])
                worst_eq = max(worst_eq, diff)
                n_eq += 1
            expected = len(bl.budget_tags()) * (2 + len(bl.GATE_BASES) * len(bl.RANKS)) * 2 + len(bl.SOLO_BASES) * len(bl.RANKS)
            check(f"A.keys seed={seed} N={n_hist}", len(res["errors"]) == expected, f"{len(res['errors'])} error keys")
    check("A.direct per-key reference (float64)", worst_err <= 1e-10, f"{n_err} arrays, max |diff| {worst_err:.2e} ({worst_key})")
    check("B.matched zero-order arms (float64)", worst_eq <= 1e-10, f"{n_eq} scalars, max |diff| {worst_eq:.2e}")


def test_identity_basis():
    q, k, v, scale, start, L, geom = synthetic(11, 700)
    dr = Direct(q, k, v, scale, start, L, geom)
    d = q.shape[1]
    m = 20
    mask = dr.mask("a1", m)
    # b6_lowrank path with B = I_d, r = d
    eye = torch.eye(d, dtype=q.dtype)
    G = bl.p2_weights(dr.ut @ eye, dr.vt @ eye, dr.wa, ranks=(d,))
    G[:, mask] = 0.0
    S = G @ torch.cat([dr.vh, torch.ones(dr.nh, 1, dtype=q.dtype)], dim=1)
    a = q[start]
    lse = torch.logsumexp(scale * (dr.kh @ a), 0)
    kbar = dr.wa @ dr.kh
    c_full = scale * ((q[start:start + L] - a) @ kbar)
    extra = lse + c_full + torch.log(S[:, -1])
    val = S[:, :-1] / S[:, -1:]
    Mrow = torch.maximum(dr.lh.max(1).values, dr.lc.max(1).values)
    Eh = torch.exp(dr.lh - Mrow[:, None]) * mask[None, :]
    Ec = torch.exp(dr.lc - Mrow[:, None])
    out = bl.combine(Mrow, Eh @ dr.vh + Ec @ dr.vc, Eh.sum(1) + Ec.sum(1), extra, val)
    e1 = (torch.linalg.norm(out - dr.ref, dim=1) / dr.denom).numpy()
    # full-dimensional P2 from the logits: x = l - base
    x = dr.lh - dr.base
    e2 = dr.err(torch.where(mask[None, :], dr.lh, dr.base + torch.log1p(x + 0.5 * x * x)))
    check("C.r=d identity basis == full-dimensional P2", float(np.max(np.abs(e1 - e2))) <= 1e-10,
          f"max |diff| {float(np.max(np.abs(e1 - e2))):.2e}; mean err {e1.mean():.4f}")


def features(z, r, query=False):
    cols = [torch.ones(z.shape[0], 1, dtype=z.dtype), z[:, :r]]
    for i in range(r):
        for j in range(i, r):
            coef = 1.0 if (query or i != j) else 0.5
            if query:
                cols.append((z[:, i] * z[:, j])[:, None])
            else:
                cols.append(coef * (z[:, i] * z[:, j])[:, None])
    return torch.cat(cols, dim=1)


def test_state_form():
    q, k, v, scale, start, L, geom = synthetic(5, 900)
    dr = Direct(q, k, v, scale, start, L, geom)
    V1 = torch.cat([dr.vh, torch.ones(dr.nh, 1, dtype=q.dtype)], dim=1)
    mask = dr.mask("a1", 30)
    B = dr.basis("H", mask)
    worst, counts = 0.0, []
    for r in bl.RANKS:
        z = dr.vt @ B[:, :8]
        c = dr.ut @ B[:, :8]
        phi = features(z, r)
        psi = features(c, r, query=True)
        counts.append(phi.shape[1] == cl.m_r(r) == 1 + r + r * (r + 1) // 2)
        w = dr.wa * (~mask)
        S_state = psi @ ((phi * w[:, None]).T @ V1)                  # (M_r states x (d_v+1)) contracted per query
        G = bl.p2_weights(c, z, dr.wa, ranks=(r,))
        G[:, mask] = 0.0
        worst = max(worst, float((S_state - G @ V1).abs().max() / (G @ V1).abs().max()))
    check("D.M_r-state form == per-key P2 sums", worst <= 1e-12, f"max rel diff {worst:.2e}")
    check("D.M_r = 1 + r + r(r+1)/2 feature states", all(counts), f"M_r = {[cl.m_r(r) for r in bl.RANKS]}")


def test_costs():
    led = json.load(open(REPO / "results" / "cost" / "cost_ledger.json"))
    ok, notes = True, []
    for block in led["operator_rows"].values() if isinstance(led["operator_rows"], dict) else led["operator_rows"]:
        N = block["N"]
        rows = {r["id"]: r for r in block["rows"]}
        got = {
            "local_r8_p2": (bl.cost_solo(N, 8, "L")["MAC"], bl.cost_solo(N, 8, "L")["B"]),
            "gate_1_128_zero_order": (bl.cost_zo(N, cl.m_for_frac(N, 1 / 128), 1)["MAC"],
                                      bl.cost_zo(N, cl.m_for_frac(N, 1 / 128), 1)["B"] - (bl.D + bl.DV) * cl.m_for_frac(N, 1 / 128)),
            "gate_1_16_zero_order": (bl.cost_zo(N, cl.m_for_frac(N, 1 / 16), 1)["MAC"],
                                     bl.cost_zo(N, cl.m_for_frac(N, 1 / 16), 1)["B"] - (bl.D + bl.DV) * cl.m_for_frac(N, 1 / 16)),
            "gate_1_128_drop": (bl.cost_drop(N, cl.m_for_frac(N, 1 / 128), 1)["MAC"], 0),
        }
        for rid, (mac, states) in got.items():
            same = (mac == rows[rid]["total_macs"]) and (states == rows[rid]["state_numbers_per_block"])
            ok &= same
            notes.append(f"N={N} {rid}: {mac} vs {rows[rid]['total_macs']}, states {states}")
    check("E.tab:operator rows == results/cost/cost_ledger.json (S09)", ok, "; ".join(notes[:2]))
    N = 16352
    for m in (1, 128, 1022, 4088):
        for n_a in (1, 4):
            kp = bl.cost_zo(N, m, n_a)["KP"]
            ok &= kp == float(cl.keypair_block_pairs(N, m, n_a, "mean"))
    check("E.key-pair account of the zero-order gate == cost_ledger.keypair_block_pairs", ok)
    # review-2 arithmetic: (rd + M_r(d_v+1)) N per block over dense 64 d N (the P2 remainder incl. its zero-order state)
    N = 16384
    dense = cl.dense_block_macs(N)
    ratios = {}
    for r in bl.RANKS:
        t = bl.p2_extra_terms(N, 0, r, "G")
        ratios[r] = (t["basis_projection"] + t["feature_states"] + (bl.DV + 1) * N) / (64 * bl.D * N)
    want = {8: .83, 4: .30, 2: .13, 1: .063}
    close = all(abs(ratios[r] - want[r]) < .006 for r in want)
    check("E.P2_r arithmetic per block / dense (review-2 numbers .83/.30/.13/.063)", close,
          ", ".join(f"r={r}: {ratios[r]:.3f}" for r in bl.RANKS))
    g = bl.cost_zo(N, 128, 1)["MAC"] / dense
    check("E.gate 1/128 single anchor about .055 of dense (review-2)", abs(g - .055) < .003, f"{g:.4f}")
    st = {r: bl.cost_solo(N, r, "G")["B"] for r in bl.RANKS}
    check("E.standalone P2 storage <= 6.8K numbers (global basis, r <= 8)", max(st.values()) <= 6829 + 128,
          f"{st}; local r=8: {bl.cost_solo(N, 8, 'L')['B']}")
    # gate+P2 at m = 0 minus the per-query tilt equals the standalone row (same terms)
    for r in bl.RANKS:
        gp = bl.cost_gate_p2(N, 0, 1, r, "L")
        so = bl.cost_solo(N, r, "L")
        ok_r = (gp["MAC"] - bl.LBLK * bl.D == so["MAC"]) and (gp["B"] == so["B"])
        ok &= ok_r
    check("E.gate+P2_r at m=0 == standalone P2_r row (up to the per-query tilt L d)", ok)


def test_solve():
    ok, worst = True, 0.0
    rng = np.random.default_rng(3)
    for N in (1568, 4096, 9000, 16352):
        for n_a in (1, 4):
            for m in (1, 8, 57, N // 16, N // 4):
                c = bl.cost_zo(N, m, n_a)
                for axis in ("B", "MAC", "KP"):
                    mp, raw = bl.solve_m(axis, c[axis], N, n_a)
                    ok &= (mp == m) and abs(raw - m) < 1e-9
            for _ in range(20):
                target = cl.gate_block_macs(N, 0, n_a, "mean") + rng.uniform(0, 1.2) * cl.dense_block_macs(N)
                mp, raw = bl.solve_m("MAC", target, N, n_a)
                if 1 <= raw <= N - 1:
                    worst = max(worst, abs(bl.cost_zo(N, mp, n_a)["MAC"] - target) / (2 * bl.D * bl.LBLK - bl.DV - 1))
                else:
                    ok &= mp in (1, N)
    check("F.solve_m identity on zero-order targets (B, MAC, KP)", ok)
    check("F.solve_m within half a step", worst <= 0.5 + 1e-9, f"max |cost(m') - target| = {worst:.3f} steps")
    keys = bl.matched_cells()
    check("F.matched cell list", len(keys) == len({k for k, *_ in keys}), f"{len(keys)} matched scalars per window")


def test_real(n_windows=6):
    cap = REPO / "data" / "captures"
    b4 = REPO / "results" / "b4_test"
    s24 = REPO / "results" / "round1" / "S24" / "b6_center" / "test"
    if not cap.exists() or not b4.exists():
        check("G.real windows", True, "skipped: no captures")
        return
    from b0_sweep import load_geometry
    geoms = load_geometry(str(REPO / "data" / "geometry_compact.npz"))
    ref4, ref24 = {}, {}
    for model in ("llama", "qwen"):
        for line in open(b4 / model / "summary.jsonl"):
            r = json.loads(line)
            ref4[(r["unit"], r["window"])] = r
        p = s24 / model / "summary.jsonl"
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                ref24[(r["unit"], r["window"])] = r
    picks = [("llama", "niah_4", 3, 0), ("qwen", "vt_6", 20, 1), ("llama", "lb_hotpotqa_7", 27, 1),
             ("qwen", "fwe_5", 35, 0), ("llama", "lb_2wikimqa_5", 14, 0), ("qwen", "niah_7", 5, 1)][:n_windows]
    worst4, worst24, n4, n24 = 0.0, 0.0, 0, 0
    for model, stem, layer, hidx in picks:
        path = cap / model / f"{stem}.L{layer}.pt"
        if not path.exists():
            continue
        q, k, v, scale, meta = h2lab.load_capture(str(path), hidx, "cpu", torch.float32)
        unit = f"{model}.{stem}.L{layer}.h{meta['original_head_id']}"
        for wname, start, length in h2lab.window_spec(q.shape[0]):
            info = dict(model=model, task=stem.rsplit("_", 1)[0], seq_index=int(stem.rsplit("_", 1)[1]), layer=layer,
                        head_index=hidx, head=meta["original_head_id"], window=wname, unit=unit, meta=meta, n=q.shape[0])
            ctx = capsweep.Ctx(q, k, v, scale, start, length, geoms[f"{model}.L{layer}.h{hidx}"], f"{model}.L{layer}.h{hidx}", info)
            res = bl.analyze(ctx)
            em = {kk: float(np.mean(a)) for kk, a in res["errors"].items()}
            o = ref4.get((unit, wname))
            if o:
                for tag in ("f0.007812", "f0.062500", "f0.250000"):
                    for mine, theirs in (("zo", "anchor_only"), ("drop", "drop"), ("p2L.r8", "local8_p2")):
                        worst4 = max(worst4, abs(em[f"a1.{tag}.{mine}"] - o["err_mean"][f"gate.anchor_mass.{tag}.{theirs}"]))
                        n4 += 1
                worst4 = max(worst4, abs(em["solo.L.r8"] - o["err_mean"]["local.r8.p2"]))
                n4 += 1
            o = ref24.get((unit, wname))
            if o:
                for sel, tags in (("a1", ("f0.007812", "f0.062500", "f0.250000")), ("a4", ("f0.062500", "f0.250000"))):
                    for tag in tags:
                        for mine, theirs in (("zo", "kbar"), ("drop", "drop")):
                            worst24 = max(worst24, abs(em[f"{sel}.{tag}.{mine}"] - o["err_mean"][f"{sel}.{tag}.{theirs}"]))
                            n24 += 1
    check("G.real windows vs results/b4_test (a1 zo/drop/p2L.r8, solo.L.r8)", n4 > 0 and worst4 <= 1e-4,
          f"{n4} comparisons, max |diff| {worst4:.2e}")
    if ref24:
        check("G.real windows vs S24 b6_center (a1/a4 zero-order and drop)", n24 > 0 and worst24 <= 1e-4,
              f"{n24} comparisons, max |diff| {worst24:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    seeds = (1,) if args.quick else (1, 2, 3)
    n_hists = (1568, 2300) if args.quick else (1568, 2300, 3100)
    test_direct(seeds, n_hists)
    test_identity_basis()
    test_state_form()
    test_costs()
    test_solve()
    if not args.no_real:
        test_real(3 if args.quick else 6)
    n_fail = sum(not r["ok"] for r in RESULTS)
    print(f"{len(RESULTS) - n_fail} PASS, {n_fail} FAIL")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(results=RESULTS, n_pass=len(RESULTS) - n_fail, n_fail=n_fail), fh, indent=1)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
