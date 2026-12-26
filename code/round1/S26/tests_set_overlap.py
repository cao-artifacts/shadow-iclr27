"""CPU checks for set_overlap.py (plan step S26).

1. Brute force: an independent per-block loop in float64 numpy with Python sets (selection written from the
   ref_gate_r3 docstring in code/anchor/tests_anchor_gate_r3.py: score = stack of the anchor softmaxes, amax,
   argsort descending, H = order[:m]) recomputes every statistic of unit_stats on random data; set statistics
   must agree exactly, masses to 1e-10 (both sides float64).
2. The selection equals the rank order used by anchor_gate.gate_layer (sort of the max over anchors) on a real
   capture block, and m_of equals anchor_gate._m_for_frac on a grid of histories.
3. Layout checks: preq ends at floor(question_start/32)*32 for the synthetic tasks, s_1 = N - 32(G+1) for
   LongBench; quarter equals the b0/b4 quarter window start.
4. Degenerate cases: m >= s_b (every history key selected) gives rho = s_1 / sum m_b and out_union = 0;
   identical anchors in every block (constant query) give adjacent Jaccard 1 on the restricted sets.
5. The capsweep analyzer path returns the same rho as the driver for one capture file.
Exit code 0 = all pass.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import set_overlap as so  # noqa: E402

REPO = so.REPO
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def softmax64(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def brute(q, k, scale, n, task, qs, gs, mlevels, block=32, sink=4):
    q, k = q.astype(np.float64), k.astype(np.float64)
    lay = so.layouts(n, task, qs, gs, block)
    gmax = max(gs)
    res = np.full((len(so.POSITIONS), len(so.MODES), len(mlevels), len(gs), len(so.STATS)), np.nan)
    for pi, pos in enumerate(so.POSITIONS):
        kind, anchor = lay[pos]
        for gi, G in enumerate(gs):
            if kind == "fixed":
                s1 = anchor
                starts = [anchor + block * b for b in range(G)]
            else:
                s1 = anchor - block * G
                starts = [s1 + block * b for b in range(G)]
            if s1 < block or any(s + block > n for s in starts):
                continue
            rows = np.arange(s1, s1 + block * G)
            P = np.stack([softmax64(scale * (k[:s1] @ q[i])) for i in rows])     # [32G, s1]
            for mi, mode in enumerate(so.MODES):
                for li, lv in enumerate(mlevels):
                    sets, ms, ties = [], [], []
                    for s in starts:
                        kh = k[:s]
                        aset = [0] if mode == "first" else list(so.MAX4_ROWS)
                        score = np.stack([softmax64(scale * (kh @ q[s + a])) for a in aset]).max(0)
                        order = np.argsort(-score, kind="stable")
                        m = so.m_of(lv, s)
                        sets.append(set(order[:m].tolist()))
                        ms.append(m)
                        ties.append(m < s and score[order[m - 1]] == score[order[m]])
                    pre = [{j for j in H if j < s1} for H in sets]
                    U = set().union(*pre)
                    S = set(range(sink))
                    sum_m = sum(ms)
                    v = res[pi, mi, li, gi]
                    v[so.SI["rho"]] = len(U) / sum_m
                    den = sum(len(H - S) for H in sets)
                    v[so.SI["rho_ns"]] = len(U - S) / den if den else np.nan
                    v[so.SI["union"]] = len(U)
                    v[so.SI["sum_m"]] = sum_m
                    v[so.SI["ingroup"]] = sum(len([j for j in H if j >= s1]) for H in sets) / sum_m

                    def jac(A, B):
                        vals = [len(a & b) / len(a | b) for a, b in zip(A[:-1], A[1:]) if len(a | b)]
                        return float(np.mean(vals)) if vals else np.nan
                    v[so.SI["jac"]] = jac(pre, None)
                    v[so.SI["jac_ns"]] = jac([p - S for p in pre], None)
                    v[so.SI["jac_full"]] = jac(sets, None)
                    notU = np.array([j not in U for j in range(s1)], dtype=np.float64)
                    v[so.SI["out_union"]] = float(np.mean(P @ notU))
                    nsd = P[:, sink:].sum(1)
                    v[so.SI["out_union_ns"]] = float(np.mean((P[:, sink:] @ notU[sink:]) / nsd))
                    oo, oon = [], []
                    for bi, H in enumerate(pre):
                        nh = np.array([j not in H for j in range(s1)], dtype=np.float64)
                        Pb = P[bi * block:(bi + 1) * block]
                        oo.extend((Pb @ nh).tolist())
                        oon.extend(((Pb[:, sink:] @ nh[sink:]) / Pb[:, sink:].sum(1)).tolist())
                    v[so.SI["out_own"]] = float(np.mean(oo))
                    v[so.SI["out_own_ns"]] = float(np.mean(oon))
                    v[so.SI["mean_s"]] = float(np.mean(starts))
                    v[so.SI["mean_m"]] = float(np.mean(ms))
                    v[so.SI["tie_frac"]] = float(np.mean(ties))
                    v[so.SI["sink_mass"]] = float(np.mean(P[:, :sink].sum(1)))
                    v[so.SI["s1"]] = s1
    return res


def compare(a, b, name):
    exact = [so.SI[s] for s in ("rho", "rho_ns", "union", "sum_m", "ingroup", "jac", "jac_ns", "jac_full",
                                "mean_s", "mean_m", "tie_frac", "s1")]
    mass = [so.SI[s] for s in ("out_union", "out_union_ns", "out_own", "out_own_ns", "sink_mass")]
    fin_a, fin_b = np.isfinite(a), np.isfinite(b)
    same_nan = bool((fin_a == fin_b).all())
    d_exact = np.nanmax(np.abs(a[..., exact] - b[..., exact]))
    d_mass = np.nanmax(np.abs(a[..., mass] - b[..., mass]))
    check(f"{name}: NaN pattern", same_nan)
    check(f"{name}: set statistics exact", d_exact <= 1e-12, f"max diff {d_exact:.2e}")
    check(f"{name}: masses", d_mass <= 1e-10, f"max diff {d_mass:.2e}")
    return d_exact, d_mass


def test_brute():
    gs = (2, 4, 8)
    mlevels = (("N/16", "frac", 1 / 16), ("N/4", "frac", 1 / 4), ("40", "abs", 40), ("5000", "abs", 5000))
    for seed, n, task, qs, amp in ((1, 1500, "niah", 1470, 1.0), (2, 1333, "lb_hotpotqa", None, 0.6),
                                   (3, 1400, "fwe", 1385, 2.0)):
        g = torch.Generator().manual_seed(seed)
        d = 16
        q = torch.randn(n, d, generator=g, dtype=torch.float64) * amp
        k = torch.randn(n, d, generator=g, dtype=torch.float64) * amp
        k[0] *= 4.0                                                   # a sink-like key
        scale = 1 / np.sqrt(d)
        got, _ = so.unit_stats(q, k, scale, n, task, qs, gs=gs, mlevels=mlevels)
        ref = brute(q.numpy(), k.numpy(), scale, n, task, qs, gs, mlevels)
        compare(got, ref, f"brute seed {seed} ({task}, n={n})")
        invariants(got, gs, f"brute seed {seed}")
        # the 5000-key budget selects every history key: rho = s_1 / sum m_b, out_union = 0
        li = 3
        r = got[:, :, li]
        ok = np.allclose(r[..., so.SI["rho"]][np.isfinite(r[..., 0])],
                         (r[..., so.SI["s1"]] / r[..., so.SI["sum_m"]])[np.isfinite(r[..., 0])])
        check(f"seed {seed}: m >= s_b gives rho = s_1 / sum m", ok)
        check(f"seed {seed}: m >= s_b gives out_union = 0",
              np.nanmax(np.abs(r[..., so.SI["out_union"]])) < 1e-12)


def invariants(res, gs, name):
    """(1 - ingroup)/G <= rho <= 1 - ingroup; out_union <= out_own (U contains every restricted H_b)."""
    rho, ing = res[..., so.SI["rho"]], res[..., so.SI["ingroup"]]
    G = np.array(gs, dtype=np.float64).reshape((1,) * (res.ndim - 2) + (len(gs),))
    fin = np.isfinite(rho)
    ok1 = bool((rho[fin] <= (1 - ing)[fin] + 1e-12).all())
    ok2 = bool((rho[fin] >= ((1 - ing) / G)[fin] - 1e-12).all())
    ou, oo = res[..., so.SI["out_union"]], res[..., so.SI["out_own"]]
    ok3 = bool((ou[fin] <= oo[fin] + 1e-6).all())
    oun, oon = res[..., so.SI["out_union_ns"]], res[..., so.SI["out_own_ns"]]
    ok4 = bool((oun[fin] <= oon[fin] + 1e-6).all())
    check(f"{name}: rho <= 1 - ingroup", ok1)
    check(f"{name}: rho >= (1 - ingroup)/G", ok2)
    check(f"{name}: out_union <= out_own (and _ns)", ok3 and ok4)


def test_constant_query():
    """Identical queries rank the shared history identically in every block, so the restricted sets form a
    chain and |U| = max_b |H_b n [0, s_1)|; the largest restricted set belongs to the last block."""
    n, d = 1500, 16
    g = torch.Generator().manual_seed(7)
    k = torch.randn(n, d, generator=g, dtype=torch.float64)
    q = torch.ones(n, d, dtype=torch.float64)
    gs = (2, 4, 8)
    got, _ = so.unit_stats(q, k, 0.25, n, "niah", 1470, gs=gs, mlevels=(("N/4", "frac", 1 / 4),))
    ref = brute(q.numpy(), k.numpy(), 0.25, n, "niah", 1470, gs, (("N/4", "frac", 1 / 4),))
    compare(got, ref, "constant query")
    invariants(got, gs, "constant query")
    # chain: Jaccard of adjacent restricted sets = |smaller| / |larger| <= 1 and the first-selector sets of all
    # blocks agree on their common top keys -> jac > 0.9 at m = N/4
    jac = got[..., so.SI["jac"]]
    check("constant query: adjacent Jaccard > .9", bool((jac[np.isfinite(jac)] > .9).all()),
          f"min {np.nanmin(jac):.3f}")


def test_gate_semantics():
    import anchor_gate
    starts = torch.tensor([32, 96, 1000, 4096, 5001, 16352], dtype=torch.long)
    for frac in (1 / 16, 1 / 8, 1 / 4):
        ref = anchor_gate._m_for_frac(starts, frac).tolist()
        got = [so.m_of(("x", "frac", frac), int(s)) for s in starts]
        check(f"m_of == anchor_gate._m_for_frac (frac {frac})", ref == got, f"{got} vs {ref}")
    # selection on a real capture block vs the gate's rank order (max over anchor softmaxes, torch.sort)
    import h2lab
    path = REPO / "data/captures/llama/fwe_0.L10.pt"
    q, k, v, scale, meta = h2lab.load_capture(str(path), 0, "cpu", torch.float32)
    s = 4096
    scores, valid = so.selector_scores(q, k, scale, [s])
    kh = k[:s]
    A = (q[s] @ kh.T) * scale
    p0 = (A - torch.logsumexp(A, dim=-1)).exp()
    sc = p0.clone()
    for a in (10, 21, 31):
        sc = torch.maximum(sc, torch.softmax((q[s + a] @ kh.T) * scale, dim=-1))
    for mode, ref_score in (("first", p0), ("max4", sc)):
        _, o_ref = torch.sort(ref_score, descending=True)
        _, o_got = torch.sort(scores[mode][0, :s], descending=True)
        same_score = bool(torch.equal(scores[mode][0, :s], ref_score))
        check(f"{mode}: scores bitwise equal to the gate recipe", same_score)
        m = so.m_of(("N/4", "frac", 1 / 4), s)
        check(f"{mode}: top-m set equal at m=N/4", set(o_ref[:m].tolist()) == set(o_got[:m].tolist()))


def test_layouts():
    qs = so.question_starts()
    ok = all(v >= 16352 for (m, sid), v in qs.items() if int(sid.rsplit("_", 1)[1]) < 8)
    check("synthetic question_start >= 16352 for items 0-7", ok)
    lay = so.layouts(16384, "niah", 16370)
    check("preq end for niah = 16352", lay["preq"] == ("end", 16352))
    lay = so.layouts(14502, "lb_hotpotqa", None)
    b, s1 = so.group_blocks(*lay["preq"], 4, 32)
    check("LongBench preq s_1 = N - 32 (G+1)", s1 == 14502 - 32 * 5, f"{s1}")
    for n in (6359, 14502, 16384):
        check(f"quarter s_1 == h2lab quarter start (n={n})",
              so.layouts(n, "lb_x", None)["quarter"][1] == [w[1] for w in so.h2lab.window_spec(n) if w[0] == "quarter"][0])


def test_capsweep_path():
    import json
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [sys.executable, str(REPO / "code/anchor/capsweep.py"), "sweep", "--analyzer",
               f"set_overlap={HERE / 'set_overlap.py'}:analyze", "--windows", "quarter", "--split", "test",
               "--models", "qwen", "--tasks", "lb_2wikimqa", "--layers", "20", "--seqs", "5", "--geometry", "none",
               "--threads", "4", "--progress", "0", "--out", os.path.join(tmp, "cs")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        rows = [json.loads(line) for line in open(os.path.join(tmp, "cs", "qwen", "summary.jsonl"))]
        check("capsweep path: 2 rows (2 heads)", len(rows) == 2)
        import h2lab
        path = REPO / "data/captures/qwen/lb_2wikimqa_5.L20.pt"
        worst = 0.0
        for r in rows:
            q, k, v, scale, meta = h2lab.load_capture(str(path), r["head_index"], "cpu", torch.float32)
            res, _ = so.unit_stats(q, k, scale, q.shape[0], "lb_2wikimqa", None)
            for pi, pos in enumerate(so.POSITIONS):
                for mi, mode in enumerate(so.MODES):
                    for li, lv in enumerate(so.MLEVELS):
                        for gi, G in enumerate(so.GS):
                            key = f"{pos}.{mode}.m{lv[0]}.G{G}.rho"
                            worst = max(worst, abs(r["scalars"][key] - res[pi, mi, li, gi, so.SI["rho"]]))
        check("capsweep path: rho equal to the driver", worst == 0.0, f"max diff {worst:.2e}")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    test_layouts()
    test_gate_semantics()
    test_brute()
    test_constant_query()
    if "--no-capsweep" not in sys.argv:
        test_capsweep_path()
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
