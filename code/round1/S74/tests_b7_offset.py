"""Checks for code/round1/S74/b7_offset.py (plan step S74).  CPU, a few minutes.

  A  naive: the batched analyzer equals a per-combination implementation built on h2lab.softmax_output /
     torch.softmax (one loop per selector, frac, remainder, row) on real captures, main and ext offsets,
     including truncated blocks (P1) -- l2, rel, ehist, outshare, tailT, 1-h: in float64 within 1e-9 (the two
     code paths compute the same thing), in float32 within 5e-6 (the CPU fp32 noise floor of a 16K-key sum is
     1-2e-6 of Vmax and moves with the thread count, S07); rel is compared in L2/Vmax units.
  B  b4: the 'first' selector at the current offset o_cur is the archived b4 late window: rows o_cur .. o_cur+11
     of results/pod_results/b4_test npz err.gate.anchor_mass.f{1/128,1/16,1/4}.{anchor_only,drop} within 1e-5
     (the archive was computed on GPU; CPU fp32 differs by ~1e-6 and top-m ties can break differently).
  C  gate: every selector equals the e2e backend code/anchor/anchor_gate_r3.gate_layer (anchors [0], [-1],
     [0,10,21,31], progressive [0,10,21,31]; remainder mean/drop) on a real 4,096-token prefix whose last full
     block is shifted so that the evaluated rows start at block row o, within 1e-5 (L2/Vmax of the difference).
  D  truncated: P1 on a block of length L_b < 32 equals gate_layer run with block = L_b (so max4 anchors
     0, L_b//3, 2L_b//3, L_b-1 exist) on a prefix ending at the block end.
  E  identities: at o = 0 row qs is the block-first anchor row: outshare == tailT for 'first', and the zero-order
     l2 / ehist of that row vanish.

Usage: source code/env.sh; PYTHONPATH=code/round1/S74:$PYTHONPATH python3 code/round1/S74/tests_b7_offset.py [--quick]
(--quick: one case each of A, C, D plus all of B and E; used by the regression hook.)
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

import h2lab
import b7_offset as B
from b7_offset import SELECTORS, FRACS, REMS

REPO = B.REPO
CAP = REPO / "data" / "captures"
B4NPZ = REPO / "results" / "pod_results" / "b4_test"
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        FAILS.append(name)


def load(model, task, seq, layer, head_index):
    q, k, v, scale, meta = h2lab.load_capture(str(CAP / model / f"{task}_{seq}.L{layer}.pt"), head_index, "cpu")
    return q, k, v, scale, meta


def naive(q, k, v, scale, qs, o, R, n):
    """Straightforward per-combination computation (independent of the batched code path)."""
    s = qs - o
    lb = min(32, n - s)
    qw, kh, vh, kc, vc = q[qs:qs + R], k[:s], v[:s], k[s:qs + R], v[s:qs + R]
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    lc = lc.masked_fill(torch.arange(s, qs + R)[None, :] > torch.arange(qs, qs + R)[:, None], float("-inf"))
    ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:qs + R], dim=1), dim=0).values[qs:qs + R]
    ohist = torch.softmax(lh, dim=1) @ vh
    ph = torch.softmax(lh, dim=1)
    pa = lambda row: torch.softmax(scale * kh @ q[row], dim=0)
    pos4 = [0, lb // 3, (2 * lb) // 3, lb - 1]
    p0 = pa(s)
    kbar = p0 @ kh
    base = scale * (kh @ q[s])[None, :] + scale * ((qw - q[s]) @ kbar)[:, None]
    res = {m: np.zeros((len(SELECTORS), len(FRACS), len(REMS), R)) for m in ("l2", "rel", "ehist")}
    outshare = np.zeros((len(SELECTORS), len(FRACS), R))
    tailT = np.zeros_like(outshare)
    for fi, frac in enumerate(FRACS):
        m = int(min(max(1, round(frac * s)), s))
        for si, sel in enumerate(SELECTORS):
            for i in range(R):
                t = o + i
                if sel == "first":
                    sc = p0
                elif sel == "prev":
                    sc = pa(s - 1)
                else:
                    use = pos4 if sel == "max4" else [p for p in pos4 if p <= t]
                    sc = torch.stack([pa(s + p) for p in use]).max(dim=0).values
                mask = h2lab.topk_mask(sc, m)
                outshare[si, fi, i] = float((ph[i] * (~mask)).sum())
                tailT[si, fi, i] = float((p0 * (~mask)).sum())
                for ri, rem in enumerate(REMS):
                    alt = base[i] if rem == "zero" else torch.full_like(base[i], float("-inf"))
                    mixed = torch.where(mask, lh[i], alt)
                    out, _ = h2lab.softmax_output(mixed[None], lc[i:i + 1], vh, vc)
                    dd = float(torch.linalg.norm(out[0] - ref[i]))
                    res["l2"][si, fi, ri, i] = dd / float(vmax[i])
                    res["rel"][si, fi, ri, i] = dd / float(torch.linalg.norm(ref[i]))
                    oh = torch.softmax(mixed, dim=0) @ vh
                    res["ehist"][si, fi, ri, i] = float(torch.linalg.norm(oh - ohist[i])) / float(vmax[i])
    omh = (1 - p_ref[:, :s].sum(dim=1)).double().numpy()
    return res, outshare, tailT, omh


def run_batched(q, k, v, scale, qs, o, R, n):
    Lfull, ref, denom, refnorm, p_cum = B.prepare(q, k, v, scale, qs, 12)
    return B.evaluate_offset(q, k, v, scale, qs, o, R, Lfull, ref, denom, refnorm, p_cum, n)


def test_naive(quick=False):
    cases = [("llama", "niah", 4, 5, 0, [0, 18, 20], [25]), ("qwen", "fwe", 5, 20, 1, [0, 5, 14], [22]),
             ("qwen", "vt", 6, 33, 0, [2, 8], [24])]
    if quick:
        cases = [("llama", "niah", 4, 5, 0, [0], [25])]
    worst = 0.0
    for model, task, seq, layer, hi, om, oe in cases:
        q32, k32, v32, scale, meta = load(model, task, seq, layer, hi)
        qs = B.question_meta(model)[f"{task}_{seq}"]["qs"]
        n = q32.shape[0]
        for dtype, tol in ((torch.float64, 1e-9), (torch.float32, 5e-6)):
            q, k, v = q32.to(dtype), k32.to(dtype), v32.to(dtype)
            for o, R in [(o, 12) for o in om] + [(o, 7) for o in oe]:
                got = run_batched(q, k, v, scale, qs, o, R, n)
                exp, osh, tt, omh = naive(q, k, v, scale, qs, o, R, n)
                # rel = l2 * Vmax / ||o||: compare it in L2/Vmax units (multiply by ||o|| / Vmax = l2 / rel), because
                # fp32 rounding of a 16K-key sum is ~1e-6 of Vmax (S07), not of ||o||
                to_l2 = {"l2": 1.0, "ehist": 1.0, "rel": exp["l2"] / np.maximum(exp["rel"], 1e-30)}
                d = max([float(np.max(np.abs(got["out"][m] - exp[m]) * to_l2[m])) for m in exp]
                        + [float(np.max(np.abs(got["outshare"] - osh))), float(np.max(np.abs(got["tailT"] - tt))),
                           float(np.max(np.abs(got["omh"] - omh)))])
                if dtype == torch.float64:
                    worst = max(worst, d)
                check(f"A naive {str(dtype)[6:]} {model}.{task}_{seq}.L{layer}.h{hi} o={o} R={R} (L_b={got['lb']})",
                      d <= tol, f"max|d|={d:.2e} (tol {tol:.0e})")
    return worst


def test_b4(quick=False):
    cases = [("llama", "niah", 4, 3, 0), ("llama", "fwe", 6, 17, 1), ("llama", "vt", 7, 27, 0),
             ("qwen", "niah", 5, 9, 1), ("qwen", "fwe", 7, 30, 0), ("qwen", "vt", 4, 0, 1)]
    worst = 0.0
    for model, task, seq, layer, hi in cases:
        q, k, v, scale, meta = load(model, task, seq, layer, hi)
        qs = B.question_meta(model)[f"{task}_{seq}"]["qs"]
        o_cur = qs % 32
        got = run_batched(q, k, v, scale, qs, o_cur, 12, q.shape[0])
        unit = f"{model}.{task}_{seq}.L{layer}.h{meta['original_head_id']}"
        z = np.load(B4NPZ / model / f"{unit}.late.npz")
        si = SELECTORS.index("first")
        d = 0.0
        for fi, frac in enumerate(FRACS):
            for ri, rem in enumerate(REMS):
                key = f"err.gate.anchor_mass.f{frac:.6f}.{'anchor_only' if rem == 'zero' else 'drop'}"
                d = max(d, float(np.max(np.abs(got["out"]["l2"][si, fi, ri] - z[key][o_cur:o_cur + 12]))))
        worst = max(worst, d)
        check(f"B b4 {unit} late rows {o_cur}..{o_cur + 11}", d <= 1e-5, f"max|d|={d:.2e}")
    return worst


def gate_errors(q, k, v, scale, n, qs, R, block, cfg_base):
    """Run gate_layer on the prefix [0, n) and return per (selector, frac, rem) the L2/Vmax error of rows qs..qs+R-1."""
    import anchor_gate_r3 as G
    s_rows = slice(qs, qs + R)
    Lfull, ref, denom, refnorm, p_cum = B.prepare(q, k, v, scale, qs, R)
    out = np.zeros((len(SELECTORS), len(FRACS), len(REMS), R))
    lb = block
    pos4 = [0, lb // 3, (2 * lb) // 3, lb - 1]
    arms = {"first": dict(anchors=[0]), "prev": dict(anchors=[-1]), "max4": dict(anchors=pos4),
            "progressive": dict(anchors=pos4, progressive=True)}
    for si, sel in enumerate(SELECTORS):
        for fi, frac in enumerate(FRACS):
            for ri, rem in enumerate(REMS):
                cfg = dict(cfg_base, block=block, selector="fixed", level=frac, log_reference=False,
                           remainder="mean" if rem == "zero" else "drop", **arms[sel])
                o_full, _ = G.gate_layer(q[None, :n].contiguous(), k[None, :n].contiguous(), v[None, :n].contiguous(),
                                         scale, cfg)
                out[si, fi, ri] = (torch.linalg.norm(o_full[0, s_rows] - ref[:R], dim=1) / denom[:R]).double().numpy()
    return out


def test_gate(quick=False):
    worst = 0.0
    q, k, v, scale, meta = load("llama", "fwe", 5, 12, 0)
    n = 4096
    s = n - 32
    for o in ((5,) if quick else (0, 5, 18, 20)):
        qs = s + o
        got = run_batched(q[:n], k[:n], v[:n], scale, qs, o, 12, n)
        exp = gate_errors(q, k, v, scale, n, qs, 12, 32, {})
        d = float(np.max(np.abs(got["out"]["l2"] - exp)))
        worst = max(worst, d)
        check(f"C gate_layer llama.fwe_5.L12.h0 prefix {n}, block [{s},{n}), o={o}", d <= 1e-5, f"max|d|={d:.2e}")
    q, k, v, scale, meta = load("qwen", "niah", 6, 7, 1)
    for o in (() if quick else (0, 9)):
        qs = s + o
        got = run_batched(q[:n], k[:n], v[:n], scale, qs, o, 12, n)
        exp = gate_errors(q, k, v, scale, n, qs, 12, 32, {})
        d = float(np.max(np.abs(got["out"]["l2"] - exp)))
        worst = max(worst, d)
        check(f"C gate_layer qwen.niah_6.L7.h16 prefix {n}, o={o}", d <= 1e-5, f"max|d|={d:.2e}")
    return worst


def test_truncated(quick=False):
    worst = 0.0
    q, k, v, scale, meta = load("qwen", "vt", 4, 18, 0)
    for lb in ((14,) if quick else (14, 20, 27)):
        s = (4064 // lb) * lb
        n = s + lb
        for o in sorted({0, lb - 12}):
            qs = s + o
            got = run_batched(q[:n], k[:n], v[:n], scale, qs, o, 12, n)
            assert got["lb"] == lb
            exp = gate_errors(q, k, v, scale, n, qs, 12, lb, {})
            d = float(np.max(np.abs(got["out"]["l2"] - exp)))
            worst = max(worst, d)
            check(f"D truncated L_b={lb} (gate_layer block={lb}) qwen.vt_4.L18.h0 o={o}", d <= 1e-5, f"max|d|={d:.2e}")
    return worst


def test_identities():
    q, k, v, scale, meta = load("qwen", "niah", 7, 20, 0)
    qs = B.question_meta("qwen")["niah_7"]["qs"]
    got = run_batched(q, k, v, scale, qs, 0, 12, q.shape[0])
    si = SELECTORS.index("first")
    d1 = float(np.max(np.abs(got["outshare"][si, :, 0] - got["tailT"][si, :, 0])))
    d2 = float(np.max(got["out"]["l2"][si, :, 0, 0]))
    d3 = float(np.max(got["out"]["ehist"][si, :, 0, 0]))
    check("E o=0 anchor row: outshare == tailT (first)", d1 <= 1e-6, f"max|d|={d1:.2e}")
    check("E o=0 anchor row: zero-order l2 and ehist vanish", max(d2, d3) <= 1e-6, f"l2 {d2:.2e}, ehist {d3:.2e}")


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    quick = "--quick" in sys.argv
    w = dict(naive=test_naive(quick), b4=test_b4(quick), gate=test_gate(quick), truncated=test_truncated(quick))
    test_identities()
    print("worst:", {a: f"{b:.2e}" for a, b in w.items()})
    print(f"{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
