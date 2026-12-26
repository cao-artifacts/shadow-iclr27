"""CPU tests of anchor_gate_r3 (round-1 plan step S15). Single-layer (gate_layer) level.

Run (from the repository root, after `source code/env.sh`):
    OMP_NUM_THREADS=8 python3 code/anchor/tests_anchor_gate_r3.py [--quick] [--json OUT.json]
--quick skips the N=16384 cost_frac print (the closed-form values are still checked) and the
d=128 / N=4096 equivalence case.  --json writes every check (name, pass, detail) to OUT.json.

Sections
  A  r2 == r3 on the 8 e2e_r2 arms (+ pred): torch.equal outputs, identical cost_pairs and every
     r2 stats key identical (log_reference and report_rows on, bf16 delivery).
  B  r2 test suite (tests_anchor_gate.py, unmodified) executed against anchor_gate_r3.
  C  batched r3 vs an independent per-(head, block) loop reference for the new arms
     (negative anchors, anchors without 0, fallback blocks, progressive, fixed_abs, center, block 8).
  D  cost: new arms vs closed form (code/tools/cost_ledger.py for fixed-frac arms, hand formula
     for fixed_abs / fallback blocks) and the N=16384, m=N/4 cost_frac of @a4/@prev4/@b8/@prog4.
  E  single-layer causality matrix (spec S15 (a)): causal arms keep every row before the perturbed
     position torch.equal; look-ahead arms must show a dependency (rows 1..t-1 > 1e-5); row 0 under
     the zero-order remainder <= 1e-6 max||v||; row 0 under drop > 1e-3 in at least one case;
     perturbing only the non-anchor row 15 leaves the earlier rows torch.equal.
  F  tiny tail mass (T ~ 1e-9) and center=remainder threshold fallback; kbar_O direct masked sum vs
     float64 at T ~ 7e-3 .. 2e-5; gate vs loop deviation by tail mass for both centres (recorded).
  G  boundary group (spec S15 (d), covering the new arms; S68's own gate group is re-run separately
     with --gate-module anchor_gate_r3): m >= s_b -> T = 0 and exact;
     all values equal -> every arm returns that value; center=remainder finite at T = 0 and
     T ~ 1e-9 (falls back to kbar); N < 32 is no longer charged twice (r2 bug fixed).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import runpy
import sys
import time

import torch

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(SELF_DIR, "..", ".."))
sys.path.insert(0, SELF_DIR)
sys.path.insert(0, os.path.join(REPO, "code", "main_campaign", "code"))
import anchor_gate as r2                                   # noqa: E402  (r2, read-only baseline)
import anchor_gate_r3 as g                                 # noqa: E402

RESULTS = []


def check(name, cond, extra=""):
    RESULTS.append(dict(name=name, passed=bool(cond), detail=str(extra)))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)
    return bool(cond)


def cfg_of(mod, **kw):
    c = dict(mod.CONFIG)
    c.update(block=32, selector="fixed", level=1 / 4, remainder="mean", anchors=[0],
             log_reference=False, head_chunk=None, elem_budget=4.0e7, predictor=None,
             report_rows=None)
    c.update(kw)
    return c


def run_gate(mod, q, k, v, scale, **kw):
    return mod.gate_layer(q, k, v, scale, cfg_of(mod, **kw))


E2E_R2_ARMS = {   # e2e_r2 arm name -> gate CONFIG (exact runs through SDPA, checked in tests_fd_anchor_run_r3)
    "fixed_mean_1/4": dict(selector="fixed", level=1 / 4, remainder="mean", anchors=[0]),
    "fixed_mean_1/4@a4": dict(selector="fixed", level=1 / 4, remainder="mean", anchors=[0, 10, 21, 31]),
    "fixed_mean_1/8@a4": dict(selector="fixed", level=1 / 8, remainder="mean", anchors=[0, 10, 21, 31]),
    "fixed_mean_1/32@a4": dict(selector="fixed", level=1 / 32, remainder="mean", anchors=[0, 10, 21, 31]),
    "fixed_drop_1/8@a4": dict(selector="fixed", level=1 / 8, remainder="drop", anchors=[0, 10, 21, 31]),
    "tail_mean_0.05@a4": dict(selector="tail", level=0.05, remainder="mean", anchors=[0, 10, 21, 31]),
    "tail_mean_0.1@a4": dict(selector="tail", level=0.1, remainder="mean", anchors=[0, 10, 21, 31]),
}
PRED_REAL = {"feature_names": ["log_tail", "log_ess", "disp", "amp_lin_max", "log_frac"],
             "mean": [-1.0, 3.0, 0.5, 0.0, -3.0], "sd": [1.0, 1.0, 0.3, 1.0, 1.0],
             "coef": [-5.0, 0.5, 0.2, 0.3, 0.1, -0.6], "margin": 0.05}


# ============================================================================ reference (loop)
def exact_head(q, k, v, scale):
    N = q.shape[0]
    S = (q @ k.T) * scale
    S = S.masked_fill(torch.arange(N)[None, :] > torch.arange(N)[:, None], float("-inf"))
    return torch.softmax(S, dim=-1) @ v


def ref_gate_r3(q, k, v, scale, block, selector, level, remainder, anchors=(0,), center="full",
                progressive=False):
    """Per-(head, block) loop written from the r3 docstring; shares no intermediate with gate_layer.
    Returns (out [Hq,N,d], cost_pairs)."""
    Hq, N, d = q.shape
    out = torch.zeros(Hq, N, d)
    nb_full, tail_len = N // block, N % block
    summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    cost = 0.0
    anchors = [int(a) for a in anchors]
    for h in range(Hq):
        L0 = min(block, N)
        out[h, :L0] = exact_head(q[h, :L0], k[h, :L0], v[h, :L0], scale)
        cost += L0 * (L0 + 1) / 2.0
        if tail_len > 0 and nb_full > 0:
            s = nb_full * block
            S = (q[h, s:] @ k[h].T) * scale
            S = S.masked_fill(torch.arange(N)[None, :] > (torch.arange(tail_len)[:, None] + s), float("-inf"))
            out[h, s:] = torch.softmax(S, dim=-1) @ v[h]
            cost += tail_len * s + tail_len * (tail_len + 1) / 2.0
        for b in range(1, nb_full):
            s = b * block
            qb, kb, vb = q[h, s:s + block], k[h, s:s + block], v[h, s:s + block]
            kh, vh = k[h, :s], v[h, :s]
            qa = qb[0]
            sa = scale * (kh @ qa)
            pa = torch.softmax(sa, dim=0)
            lse = torch.logsumexp(sa, dim=0)
            kbar = pa @ kh
            eff = anchors if all(s + a >= 0 for a in anchors if a < 0) else [0]
            nrows = len(set(eff) | {0})

            def p_of(a):
                return pa if a == 0 else torch.softmax(scale * (kh @ q[h, s + a]), dim=0)

            if progressive:
                subs = sorted(set(eff))
                groups = [(r0, (subs + [block])[j + 1], [a for a in subs if a <= r0]) for j, r0 in enumerate(subs)]
            else:
                groups = [(0, block, eff)]
            # budget
            if selector == "fixed":
                m, dense = min(max(1, round(level * s)), s), False
            elif selector == "fixed_abs":
                m, dense = min(int(level), s), False
            elif selector == "tail":
                score = torch.stack([p_of(a) for a in eff]).amax(0)
                order = torch.argsort(score, descending=True)
                m, dense = s, True
                for f in r2.FRACS:
                    mf = min(max(1, round(f * s)), s)
                    if mf >= s:
                        tmax = 0.0
                    else:
                        tmax = max(float(1.0 - p_of(a)[order[:mf]].sum()) for a in eff)
                    if tmax <= level:
                        m, dense = mf, False
                        break
            else:
                raise ValueError(selector)
            if dense:
                o = exact_head(q[h, :s + block], k[h, :s + block], v[h, :s + block], scale)[s:]
                out[h, s:s + block] = o
                cost += block * s + block * (block + 1) / 2.0
                continue
            cost += s * (nrows + summary) + block * m + block * (block + 1) / 2.0
            for r0, r1, aset in groups:
                score = torch.stack([p_of(a) for a in aset]).amax(0)
                order = torch.argsort(score, descending=True)
                Hidx = order[:m]
                inH = torch.zeros(s, dtype=torch.bool)
                inH[Hidx] = True
                T = float(pa[~inH].sum()) if m < s else 0.0
                po = pa * (~inH)
                mu = (po @ vh) / T if T > 0 else torch.zeros(d)
                if center == "remainder":
                    Td = float(po.sum())
                    kc = (po @ kh) / Td if Td >= g.CENTER_T_MIN else kbar
                else:
                    kc = kbar
                for i in range(r0, r1):
                    qi = qb[i]
                    lg = [scale * (kh[Hidx] @ qi), scale * (kb[:i + 1] @ qi)]
                    vl = [vh[Hidx], vb[:i + 1]]
                    if remainder == "mean" and T > 0:
                        lg.append((lse + math.log(T) + scale * ((qi - qa) @ kc)).view(1))
                        vl.append(mu.view(1, d))
                    w = torch.softmax(torch.cat(lg), dim=0)
                    out[h, s + i] = w @ torch.cat(vl)
    return out, cost


# ============================================================================ A  r2 == r3
def section_a(quick):
    cases = [(4, 200, 16, 1.2, 1), (4, 520, 16, 1.0, 2), (2, 1000, 32, 0.7, 3)]
    if not quick:
        cases.append((2, 4096, 128, 0.12, 4))
    old_keys_ok = True
    for Hq, N, d, amp, seed in cases:
        gen = torch.Generator().manual_seed(1000 + seed)
        q = torch.randn(Hq, N, d, generator=gen) * amp
        k = torch.randn(Hq, N, d, generator=gen) * amp
        v = torch.randn(Hq, N, d, generator=gen)
        sc = d ** -0.5
        arms = dict(E2E_R2_ARMS)
        arms["pred(real features)"] = dict(selector="pred", level=0.03, remainder="mean", anchors=[0],
                                           predictor=PRED_REAL)
        for name, kw in arms.items():
            common = dict(log_reference=True, report_rows=(N - 40, N), deliver_dtype=torch.bfloat16)
            o2, s2 = run_gate(r2, q, k, v, sc, **kw, **common)
            o3, s3 = run_gate(g, q, k, v, sc, **kw, **common)
            diff_keys = [key for key in s2 if s2[key] != s3.get(key, object())]
            old_keys_ok &= not diff_keys
            check(f"A r2==r3 {name} Hq={Hq} N={N} d={d}",
                  torch.equal(o2, o3) and s2["cost_pairs"] == s3["cost_pairs"] and not diff_keys,
                  f"equal={torch.equal(o2, o3)} cost {s2['cost_pairs']} vs {s3['cost_pairs']} "
                  f"diff_keys={diff_keys} new_keys={sorted(set(s3) - set(s2))[:4]}...")
    return old_keys_ok


# ============================================================================ B  r2 suite on r3
def section_b():
    saved = sys.modules.get("anchor_gate")
    sys.modules["anchor_gate"] = g
    rc = None
    try:
        runpy.run_path(os.path.join(SELF_DIR, "tests_anchor_gate.py"), run_name="__main__")
    except SystemExit as exc:
        rc = exc.code
    finally:
        sys.modules["anchor_gate"] = saved
    check("B r2 suite tests_anchor_gate.py (unmodified) against anchor_gate_r3", rc in (0, None), f"exit={rc}")


# ============================================================================ C  batched vs loop
C_ARMS = [
    ("prev4 mean", dict(anchors=[0, -1, -11, -22])),
    ("prev4 drop", dict(anchors=[0, -1, -11, -22], remainder="drop")),
    ("prev4 1/16", dict(anchors=[0, -1, -11, -22], level=1 / 16)),
    ("anchors [10] (0 absent)", dict(anchors=[10])),
    ("anchors [21,31] drop (0 absent)", dict(anchors=[21, 31], remainder="drop")),
    ("anchors [-5] (0 absent, causal)", dict(anchors=[-5])),
    ("anchors [0,-40] (fallback block 1)", dict(anchors=[0, -40])),
    ("anchors [-40,10] (fallback, 0 absent)", dict(anchors=[-40, 10], level=1 / 8)),
    ("prog4 mean", dict(anchors=[0, 10, 21, 31], progressive=True)),
    ("prog4 drop 1/8", dict(anchors=[0, 10, 21, 31], progressive=True, remainder="drop", level=1 / 8)),
    ("prog [0,16] 1/16", dict(anchors=[0, 16], progressive=True, level=1 / 16)),
    ("prog4 fixed_abs 12", dict(anchors=[0, 10, 21, 31], progressive=True, selector="fixed_abs", level=12)),
    ("prog4 ctr", dict(anchors=[0, 10, 21, 31], progressive=True, center="remainder")),
    ("fixed_abs 8", dict(selector="fixed_abs", level=8)),
    ("fixed_abs 50 drop", dict(selector="fixed_abs", level=50, remainder="drop")),
    ("fixed_abs 1000 (>= s_b)", dict(selector="fixed_abs", level=1000)),
    ("ctr [0]", dict(center="remainder")),
    ("ctr a4", dict(center="remainder", anchors=[0, 10, 21, 31])),
    ("ctr prev4 1/32", dict(center="remainder", anchors=[0, -1, -11, -22], level=1 / 32)),
    ("block 8 [0]", dict(block=8)),
    ("block 8 drop 1/8", dict(block=8, remainder="drop", level=1 / 8)),
    ("block 8 prev [0,-1]", dict(block=8, anchors=[0, -1])),
    ("tail@a1 0.5 (causal pad)", dict(selector="tail", level=0.5)),
    ("tail@a1 0.2", dict(selector="tail", level=0.2)),
    ("tail prev4 0.3", dict(selector="tail", level=0.3, anchors=[0, -1, -11, -22])),
]


def section_c():
    for Hq, Hkv, N, d, seed in [(4, 2, 200, 16, 11), (2, 2, 264, 16, 12)]:
        gen = torch.Generator().manual_seed(seed)
        q = torch.randn(Hq, N, d, generator=gen)
        k = torch.randn(Hkv, N, d, generator=gen).repeat_interleave(Hq // Hkv, dim=0)
        v = torch.randn(Hkv, N, d, generator=gen).repeat_interleave(Hq // Hkv, dim=0)
        sc = d ** -0.5
        for name, kw in C_ARMS:
            c = cfg_of(g, **kw)
            o, st = g.gate_layer(q, k, v, sc, c)
            ro, rc = ref_gate_r3(q, k, v, sc, c["block"], c["selector"], c["level"], c["remainder"],
                                 c["anchors"], c.get("center", "full"), c.get("progressive", False))
            md = float((o - ro).abs().max())
            check(f"C batched==loop {name} N={N}", md < 2e-5 and math.isfinite(md), f"maxdiff={md:.2e}")
            check(f"C cost==loop {name} N={N}", abs(st["cost_pairs"] - rc) < 1e-6 * max(1.0, rc),
                  f"{st['cost_pairs']} vs {rc}")
    # progressive: first sub-block rows equal the [0] arm (same selection) up to float
    gen = torch.Generator().manual_seed(21)
    q, k, v = (torch.randn(2, 256, 16, generator=gen) for _ in range(3))
    o0, _ = run_gate(g, q, k, v, 0.25, anchors=[0])
    op, _ = run_gate(g, q, k, v, 0.25, anchors=[0, 10, 21, 31], progressive=True)
    rows = torch.cat([torch.arange(b * 32, b * 32 + 10) for b in range(1, 8)])
    check("C prog4 rows [0,10) == [0] arm", torch.allclose(o0[:, rows], op[:, rows], atol=1e-6),
          f"maxdiff={float((o0[:, rows] - op[:, rows]).abs().max()):.2e}")


# ============================================================================ D  cost
def closed_form_pairs(N, block, d, remainder, m_of_s, nrows_of_s):
    summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    nb, tl = divmod(N, block)
    L0 = min(block, N)
    c = L0 * (L0 + 1) / 2.0
    if tl and nb:
        c += tl * nb * block + tl * (tl + 1) / 2.0
    for b in range(1, nb):
        s = b * block
        c += s * (nrows_of_s(s) + summary) + block * m_of_s(s) + block * (block + 1) / 2.0
    return c


def section_d(quick):
    sys.path.insert(0, os.path.join(REPO, "code", "tools"))
    import cost_ledger as CL
    Hq, N, d = 2, 520, 16
    gen = torch.Generator().manual_seed(31)
    q, k, v = (torch.randn(Hq, N, d, generator=gen) for _ in range(3))
    frac_arms = [  # name, cfg, (frac, n_a, remainder, L) for cost_ledger
        ("@prev4 1/4 mean", dict(anchors=[0, -1, -11, -22]), (0.25, 4, "mean", 32)),
        ("@prev4 1/8 drop", dict(anchors=[0, -1, -11, -22], level=1 / 8, remainder="drop"), (0.125, 4, "drop", 32)),
        ("@b8 1/4 mean", dict(block=8), (0.25, 1, "mean", 8)),
        ("@b8 1/32 mean", dict(block=8, level=1 / 32), (1 / 32, 1, "mean", 8)),
        ("@prog4 1/4 mean", dict(anchors=[0, 10, 21, 31], progressive=True), (0.25, 4, "mean", 32)),
        ("@prog4 1/8 drop", dict(anchors=[0, 10, 21, 31], progressive=True, level=1 / 8, remainder="drop"), (0.125, 4, "drop", 32)),
        ("_ctr 1/4 (= [0])", dict(center="remainder"), (0.25, 1, "mean", 32)),
        ("_ctr@a4 1/4", dict(center="remainder", anchors=[0, 10, 21, 31]), (0.25, 4, "mean", 32)),
        ("[10] (0 absent: 2 rows)", dict(anchors=[10]), (0.25, 2, "mean", 32)),
    ]
    for name, kw, (fr, na, rem, L) in frac_arms:
        _, st = run_gate(g, q, k, v, d ** -0.5, **kw)
        led = float(CL.keypair_prefill_pairs(N, fr, na, rem, d=d, dv=d, L=L)) * Hq
        check(f"D cost == cost_ledger {name}", abs(st["cost_pairs"] - led) < 1e-6, f"{st['cost_pairs']} vs {led}")
    # fixed_abs and fallback blocks: hand closed form
    for M, rem in [(8, "mean"), (40, "drop"), (10 ** 6, "mean")]:
        _, st = run_gate(g, q, k, v, d ** -0.5, selector="fixed_abs", level=M, remainder=rem)
        cf = Hq * closed_form_pairs(N, 32, d, rem, lambda s: min(M, s), lambda s: 1)
        check(f"D cost fixed_abs_{M} {rem} closed form", abs(st["cost_pairs"] - cf) < 1e-6, f"{st['cost_pairs']} vs {cf}")
        _, stp = run_gate(g, q, k, v, d ** -0.5, selector="fixed_abs", level=M, remainder=rem,
                          anchors=[0, 10, 21, 31], progressive=True)
        cfp = Hq * closed_form_pairs(N, 32, d, rem, lambda s: min(M, s), lambda s: 4)
        check(f"D cost fixed_abs_{M}@prog4 {rem} closed form", abs(stp["cost_pairs"] - cfp) < 1e-6)
    _, st = run_gate(g, q, k, v, d ** -0.5, anchors=[0, -40])
    cf = Hq * closed_form_pairs(N, 32, d, "mean", lambda s: min(max(1, round(0.25 * s)), s),
                                lambda s: 2 if s >= 40 else 1)
    check("D cost fallback block (anchors [0,-40]: block 1 uses 1 row)", abs(st["cost_pairs"] - cf) < 1e-6,
          f"{st['cost_pairs']} vs {cf}")
    # r2 legacy (N >= 32) is exactly cost_ledger for the e2e_r2 fixed arms at the real N
    for name, (sel, fr, rem, na) in CL.FRACS_E2E.items():
        led = float(CL.keypair_prefill_frac(16384, fr, na, rem))
        check(f"D cost_ledger e2e_r2 {name} cost_frac(16384)", 0 < led < 1, f"{led:.5f}")
    # N = 16384, m = N/4 (frac 1/4): printed cost_frac of @a4, @prev4, @b8, @prog4 (d = 128)
    want = {"@a4": (dict(anchors=[0, 10, 21, 31]), 4, 32), "@prev4": (dict(anchors=[0, -1, -11, -22]), 4, 32),
            "@b8": (dict(block=8), 1, 8), "@prog4": (dict(anchors=[0, 10, 21, 31], progressive=True), 4, 32),
            "@a1": (dict(), 1, 32)}
    table = {}
    for name, (kw, na, L) in want.items():
        led = float(CL.keypair_prefill_frac(16384, 0.25, na, "mean", L=L))
        row = dict(cost_ledger=round(led, 5))
        if not quick:
            gen = torch.Generator().manual_seed(41)
            Nn, dd = 16384, 128
            qq, kk, vv = (torch.randn(1, Nn, dd, generator=gen) * 0.3 for _ in range(3))
            t0 = time.time()
            _, st = run_gate(g, qq, kk, vv, dd ** -0.5, **kw)
            row.update(gate_layer=round(st["cost_pairs"] / st["exact_pairs"], 5), seconds=round(time.time() - t0, 1))
            check(f"D N=16384 m=N/4 {name}: gate_layer == cost_ledger", abs(row["gate_layer"] - led) < 1e-5,
                  f"{row}")
        table[name] = row
    print("cost_frac at N=16384, frac 1/4 (m = s_b/4), d = d_v = 128, mean remainder:", json.dumps(table))
    check("D expected cost_frac ~ .39/.39/.44/.39 (@a4/@prev4/@b8/@prog4), all <= .45",
          all(abs(table[n]["cost_ledger"] - e) < 0.01 for n, e in
              (("@a4", 0.39), ("@prev4", 0.39), ("@b8", 0.44), ("@prog4", 0.39)))
          and all(table[n]["cost_ledger"] <= 0.45 for n in table), json.dumps(table))
    return table


# ============================================================================ E  causality matrix
CAUSAL = {
    "[0] mean": dict(), "[0] drop": dict(remainder="drop"),
    "@prev4 mean": dict(anchors=[0, -1, -11, -22]), "@prev4 drop": dict(anchors=[0, -1, -11, -22], remainder="drop"),
    "@b8 mean": dict(block=8), "@b8 drop": dict(block=8, remainder="drop"),
    "@prog4 mean": dict(anchors=[0, 10, 21, 31], progressive=True),
    "@prog4 drop": dict(anchors=[0, 10, 21, 31], progressive=True, remainder="drop"),
    "fixed_abs_12 mean": dict(selector="fixed_abs", level=12),
    "fixed_abs_12 drop": dict(selector="fixed_abs", level=12, remainder="drop"),
    "center=remainder [0]": dict(center="remainder"),
    "center=remainder @prev4": dict(center="remainder", anchors=[0, -1, -11, -22]),
    "tail@a1 0.5": dict(selector="tail", level=0.5), "tail@a1 0.2": dict(selector="tail", level=0.2),
    "tail@a1 0.9": dict(selector="tail", level=0.9),
}
A4 = [0, 10, 21, 31]


def pred_amp():
    # prediction = c0 + 1.0 * amp_lin_max - 1.0 * log_frac; c0 set per data so that the unperturbed
    # blocks gate and a huge amp_lin_max forces the dense fallback.
    return {"feature_names": ["amp_lin_max", "log_frac"], "mean": [0.0, 0.0], "sd": [1.0, 1.0],
            "coef": [-12.0, 1.0, -1.0], "margin": 0.0}


LOOKAHEAD = {
    "@a4 mean": dict(anchors=A4), "@a4 drop": dict(anchors=A4, remainder="drop"),
    "tail@a4 0.5": dict(selector="tail", level=0.5, anchors=A4),
    "pred (amp_lin_max)": dict(selector="pred", level=0.03, predictor=pred_amp()),
    "center=remainder@a4": dict(center="remainder", anchors=A4),
}


def _data(seed, Hq=2, N=32 * 8, d=16, amp=1.5):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(Hq, N, d, generator=gen) * amp
    k = torch.randn(Hq, N, d, generator=gen) * amp
    v = torch.randn(Hq, N, d, generator=gen)
    return q, k, v


def _needle(q, k, v, b0, t, kind, kw, seed):
    """Perturb (q_t, k_t, v_t) at absolute position b0 + t.  kind 'random': add N(0, 3^2);
    'needle': q_t := 6 k_j* with j* the history key of lowest block-first anchor weight (changes the
    look-ahead selection); 'amp': q_t += 60 u, u = unit (k_out - kbar) of block b0 at frac 1/128
    (drives amp_lin_max of the pred selector up)."""
    q2, k2, v2 = q.clone(), k.clone(), v.clone()
    pos = b0 + t
    gen = torch.Generator().manual_seed(seed)
    d = q.shape[-1]
    sc = d ** -0.5
    for h in range(q.shape[0]):
        if kind == "random":
            q2[h, pos] += torch.randn(d, generator=gen) * 3
        elif kind == "needle":
            pa = torch.softmax(sc * (k[h, :b0] @ q[h, b0]), dim=0)
            q2[h, pos] = 6.0 * k[h, int(pa.argmin())]
        elif kind == "amp":
            pa = torch.softmax(sc * (k[h, :b0] @ q[h, b0]), dim=0)
            m = max(1, round(b0 / 128))
            out = torch.ones(b0, dtype=torch.bool)
            out[torch.argsort(pa, descending=True)[:m]] = False
            T = float(pa[out].sum())
            u = (pa * out) @ k[h, :b0] / T - pa @ k[h, :b0]
            q2[h, pos] = q[h, pos] + 60.0 * u / u.norm()
        k2[h, pos] += torch.randn(d, generator=gen) * 3
        v2[h, pos] += torch.randn(d, generator=gen) * 3
    return q2, k2, v2


def section_e():
    matrix = {}
    b0 = 160                                      # a full 32-block (block 5); also an 8-block start
    ts_causal = [1, 5, 10, 11, 15, 21, 22, 31]
    for name, kw in CAUSAL.items():
        ok, n = True, 0
        for seed in (0, 1, 2):
            q, k, v = _data(seed)
            o1, _ = run_gate(g, q, k, v, 0.25, **kw)
            for t in ts_causal:
                for kind in ("random", "needle"):
                    q2, k2, v2 = _needle(q, k, v, b0, t, kind, kw, 100 * seed + t)
                    o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw)
                    ok &= torch.equal(o1[:, :b0 + t], o2[:, :b0 + t])
                    n += 1
        matrix[name] = dict(kind="causal", cases=n, all_rows_before_t_torch_equal=bool(ok))
        check(f"E causal {name}: rows < t torch.equal ({n} perturbations)", ok)
    for name, kw in LOOKAHEAD.items():
        rows, row0, detected, n = [], [], 0, 0
        drop = kw.get("remainder") == "drop"
        kinds = ("amp",) if name.startswith("pred") else ("needle", "random")
        ts = [15, 31] if name.startswith("pred") else [10, 21, 31]
        row0_ok = True
        earlier_max = 0.0
        for seed in (0, 1, 2):
            q, k, v = _data(seed)
            vmax = float(v.norm(dim=-1).max())
            o1, _ = run_gate(g, q, k, v, 0.25, **kw)
            for t in ts:
                for kind in kinds:
                    q2, k2, v2 = _needle(q, k, v, b0, t, kind, kw, 100 * seed + t)
                    o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw)
                    dif = (o1 - o2).norm(dim=-1).amax(dim=0)          # per row, max over heads
                    r1 = [float(x) for x in dif[b0 + 1:b0 + t]]
                    d0 = float(dif[b0])
                    n += 1
                    detected += max(r1) > 1e-5
                    rows.append(dict(seed=seed, t=t, kind=kind, row0=d0, rows_1_to_t_minus_1=r1))
                    row0.append(d0)
                    if not drop:
                        row0_ok &= d0 <= 1e-6 * vmax
                    earlier_max = max(earlier_max, float(dif[:b0].max()))   # recorded only
        matrix[name] = dict(kind="lookahead", cases=n, detected=detected, row0_max=max(row0),
                            earlier_blocks_max=earlier_max,
                            row0_rule=("> 1e-3 in >= 1 case (drop, positive control)" if drop
                                       else "<= 1e-6 max||v|| (zero-order block-first identity)"),
                            per_case=rows)
        check(f"E look-ahead {name}: dependency detected in rows 1..t-1 (>1e-5)", detected >= 1,
              f"{detected}/{n} cases")
        if drop:
            check(f"E look-ahead {name}: row 0 changes (>1e-3) in >= 1 case", max(row0) > 1e-3,
                  f"row0 max={max(row0):.3e}; earlier blocks max|d|={earlier_max:.1e}")
        else:
            check(f"E look-ahead {name}: row 0 <= 1e-6 max||v|| in every case", row0_ok,
                  f"row0 max={max(row0):.3e}; earlier blocks max|d|={earlier_max:.1e}")
    # only the non-anchor row 15 perturbed: the earlier rows of the block stay torch.equal
    for name, kw in (("@a4 mean", dict(anchors=A4)), ("@a4 drop", dict(anchors=A4, remainder="drop")),
                     ("center=remainder@a4", dict(center="remainder", anchors=A4))):
        ok = True
        for seed in (0, 1, 2):
            q, k, v = _data(seed)
            o1, _ = run_gate(g, q, k, v, 0.25, **kw)
            for kind in ("random", "needle"):
                q2, k2, v2 = _needle(q, k, v, b0, 15, kind, kw, 7 + seed)
                o2, _ = run_gate(g, q2, k2, v2, 0.25, **kw)
                ok &= torch.equal(o1[:, :b0 + 15], o2[:, :b0 + 15])
        matrix[name + " / perturb row 15 only"] = dict(kind="lookahead_non_anchor", rows_before_15_torch_equal=bool(ok))
        check(f"E {name}: perturbing non-anchor row 15 leaves rows < 15 torch.equal", ok)
    return matrix


# ============================================================================ F  tiny T
def tiny_T_data(gap, Hq=2, N=256, d=16, seed=5):
    """Every block's anchor puts all but ~(s-m)/m e^-gap of its mass on m = s/4 'strong' keys."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(Hq, N, d, generator=gen) * 0.3
    k = torch.randn(Hq, N, d, generator=gen) * 0.3
    v = torch.randn(Hq, N, d, generator=gen)
    sc = d ** -0.5
    e1 = torch.zeros(d)
    e1[0] = 1.0
    for b in range(1, N // 32):
        q[:, b * 32] = 8.0 * e1
    for j in range(N):
        strong = (j % 4 == 0)
        k[:, j, 0] = (gap / (8.0 * sc)) if strong else 0.0
    return q, k, v, sc


def section_f():
    q, k, v, sc = tiny_T_data(22.0)
    pa_tail = []
    for b in range(1, 8):
        s = b * 32
        pa = torch.softmax(sc * (k[0, :s] @ q[0, s]).double(), dim=0)
        m = round(0.25 * s)
        pa_tail.append(float(torch.sort(pa, descending=True).values[m:].sum()))
    check("F construction: float64 anchor tail mass T ~ 1e-9", 1e-10 < min(pa_tail) and max(pa_tail) < 1e-8,
          f"T in [{min(pa_tail):.2e}, {max(pa_tail):.2e}]")
    for name, kw in (("[0] mean", dict()), ("@prev4 mean", dict(anchors=[0, -1, -11, -22])),
                     ("@prog4 mean", dict(anchors=A4, progressive=True)), ("@a4 mean", dict(anchors=A4))):
        o, st = run_gate(g, q, k, v, sc, **kw)
        ro, _ = ref_gate_r3(q, k, v, sc, 32, "fixed", 0.25, "mean", kw.get("anchors", [0]), "full",
                            kw.get("progressive", False))
        md = float((o - ro).abs().max())
        check(f"F T~1e-9 {name}: finite and == loop reference", bool(torch.isfinite(o).all()) and md < 1e-5,
              f"maxdiff={md:.2e}")
    for name, kw in (("center=remainder [0]", dict(center="remainder")),
                     ("center=remainder @prog4", dict(center="remainder", anchors=A4, progressive=True))):
        o, st = run_gate(g, q, k, v, sc, **kw)
        of, _ = run_gate(g, q, k, v, sc, **dict(kw, center="full"))
        ro, _ = ref_gate_r3(q, k, v, sc, 32, "fixed", 0.25, "mean", kw.get("anchors", [0]), "remainder",
                            kw.get("progressive", False))
        check(f"F T~1e-9 {name}: finite, == loop reference, falls back to kbar (== center=full)",
              bool(torch.isfinite(o).all()) and float((o - ro).abs().max()) < 1e-5 and torch.equal(o, of),
              f"maxdiff_ref={float((o - ro).abs().max()):.2e} equal_full={torch.equal(o, of)}")
    # above the threshold: kbar_O is a direct masked sum (spec S15 item 5), accurate at any T
    kbar_rows = {}
    for gap in (6.0, 8.0, 10.0, 12.0):
        q, k, v, sc = tiny_T_data(gap)
        worst, tmin = 0.0, 1.0
        for h in range(q.shape[0]):
            for b in range(1, q.shape[1] // 32):
                s = b * 32
                qa = q[h, s:s + 1].unsqueeze(0)                              # [1,1,d]
                A = (qa @ k[h, :s].T.unsqueeze(0)) * sc                      # [1,1,s]
                p = torch.softmax(A, dim=-1)
                full = torch.zeros(1, 1, q.shape[1])
                full[..., :s] = p
                order = torch.argsort(full, dim=-1, descending=True)
                rank = torch.empty_like(order, dtype=torch.int32)
                rank.scatter_(-1, order, torch.arange(q.shape[1], dtype=torch.int32).view(1, 1, -1))
                m = torch.tensor([[round(0.25 * s)]])
                kbar = full @ k[h:h + 1]
                kc, Td = g._kbar_remainder(full, rank, m, k[h:h + 1], kbar)
                p64 = torch.softmax(A.double(), dim=-1)[0, 0]
                out = torch.ones(s, dtype=torch.bool)
                out[order[0, 0, :int(m)]] = False
                T64 = float(p64[out].sum())
                ko64 = (p64 * out) @ k[h, :s].double() / T64
                worst = max(worst, float((kc[0, 0].double() - ko64).norm() / ko64.norm()))
                tmin = min(tmin, T64)
        kbar_rows[gap] = (tmin, worst)
    check("F kbar_O by direct masked sum: rel. error vs float64 <= 1e-5 at T ~ 7e-3 .. 2e-5",
          all(w <= 1e-5 for _, w in kbar_rows.values()),
          "; ".join(f"T>={t:.1e}: {w:.1e}" for t, w in kbar_rows.values()))
    # centred arm vs the loop reference.  The zero-order T and mu_out keep the r2 prefix form
    # (T = 1 - sum_H p in fp32, absolute error ~6e-8), shared by both centres; with the kbar centre the
    # remainder of this construction has negligible weight, with the kbar_O centre it carries most of the
    # weight, so the gate - loop deviation of center=remainder grows ~ eps_fp32 / T (recorded, see S73
    # item 3).  Asserted: center=full <= 1e-5 at every T; center=remainder <= 5e-5 at T ~ 7e-3 and uses kbar_O.
    dev_rows = {}
    for gap in (6.0, 8.0, 10.0, 12.0):
        q, k, v, sc = tiny_T_data(gap)
        row = {}
        for c in ("full", "remainder"):
            o, _ = run_gate(g, q, k, v, sc, center=c)
            ro, _ = ref_gate_r3(q, k, v, sc, 32, "fixed", 0.25, "mean", [0], c)
            row[c] = float((o - ro).abs().max())
        of, _ = run_gate(g, q, k, v, sc, center="full")
        oc, _ = run_gate(g, q, k, v, sc, center="remainder")
        row["ctr_vs_full"] = float((oc - of).abs().max())
        row["T_min"] = kbar_rows[gap][0]
        dev_rows[gap] = row
    check("F center=full == loop reference (<= 1e-5) at T ~ 7e-3 .. 2e-5",
          all(r["full"] <= 1e-5 for r in dev_rows.values()),
          "; ".join(f"T>={r['T_min']:.1e}: {r['full']:.1e}" for r in dev_rows.values()))
    r6 = dev_rows[6.0]
    check("F T~7e-3 center=remainder uses kbar_O (== loop reference <= 5e-5, != center=full)",
          r6["remainder"] <= 5e-5 and r6["ctr_vs_full"] > 1e-2,
          f"maxdiff_ref={r6['remainder']:.2e} diff_vs_full={r6['ctr_vs_full']:.2e}")
    print("   center=remainder gate-vs-loop max|d| by tail mass (r2 prefix-form T, amplified by e^c_i): "
          + "; ".join(f"T>={r['T_min']:.1e}: {r['remainder']:.1e}" for r in dev_rows.values()))
    return dict(kbar_O_direct_sum_rel_err={f"{t:.2e}": w for t, w in kbar_rows.values()},
                gate_vs_loop={f"{r['T_min']:.2e}": dict(full=r["full"], remainder=r["remainder"],
                                                        ctr_vs_full=r["ctr_vs_full"]) for r in dev_rows.values()})


# ============================================================================ G  boundary group
ALL_ARMS = dict(CAUSAL)
ALL_ARMS.update(LOOKAHEAD)
ALL_ARMS.update({"e2e_r2 " + n: kw for n, kw in E2E_R2_ARMS.items()})


def section_g():
    gen = torch.Generator().manual_seed(51)
    Hq, N, d = 2, 200, 16
    q, k, v = (torch.randn(Hq, N, d, generator=gen) for _ in range(3))
    sc = d ** -0.5
    ex = torch.stack([exact_head(q[h].double(), k[h].double(), v[h].double(), sc) for h in range(Hq)]).float()
    for name, kw in [("@prev4", dict(anchors=[0, -1, -11, -22])), ("@b8", dict(block=8)),
                     ("@prog4", dict(anchors=A4, progressive=True)),
                     ("fixed_abs_10^6", dict(selector="fixed_abs", level=10 ** 6)),
                     ("center=remainder", dict(center="remainder")),
                     ("center=remainder@prog4", dict(center="remainder", anchors=A4, progressive=True)),
                     ("drop @prev4", dict(anchors=[0, -1, -11, -22], remainder="drop"))]:
        kw2 = dict(kw)
        if kw2.get("selector") != "fixed_abs":
            kw2["level"] = 1.0
        o, st = run_gate(g, q, k, v, sc, **kw2)
        check(f"G m >= s_b -> T = 0 and exact: {name}", torch.allclose(o, ex, atol=1e-5) and st["tail_mean"] == 0.0,
              f"maxdiff={float((o - ex).abs().max()):.2e} tail_mean={st['tail_mean']}")
    const = torch.full((Hq, N, d), 0.37)
    const[..., 1::2] = -1.25
    # fp32 rounding of a normalised weighted sum of <= N+1 equal values: a few ulp times sqrt(N+1)
    # (1.19e-7 * sqrt(201) * 1.25 ~ 2.1e-6 here); tolerance 1e-5 * max|v|, the measured maximum is recorded.
    tol = 1e-5 * float(const.abs().max())
    ok_all, worst = True, 0.0
    for name, kw in ALL_ARMS.items():
        o, _ = run_gate(g, q, k, const, sc, **kw)
        md = float((o - const).abs().max())
        worst = max(worst, md)
        ok_all &= md <= tol
        if md > tol:
            print("   const-value arm", name, md)
    check(f"G all values equal -> every arm returns that value ({len(ALL_ARMS)} arms, |d| <= 1e-5 max|v|)",
          ok_all, f"max|d|={worst:.2e} tol={tol:.2e}")
    # center=remainder at T = 0 (m >= s_b) and T ~ 1e-9: finite, falls back to kbar
    o0, _ = run_gate(g, q, k, v, sc, center="remainder", selector="fixed_abs", level=10 ** 6)
    of0, _ = run_gate(g, q, k, v, sc, center="full", selector="fixed_abs", level=10 ** 6)
    check("G center=remainder T = 0: finite and == center=full", bool(torch.isfinite(o0).all()) and torch.equal(o0, of0))
    qt, kt, vt, sct = tiny_T_data(22.0)
    rows, chk = [], True
    for b in range(1, 8):
        s = b * 32
        pa = torch.softmax(sct * (kt[0, :s] @ qt[0, s]), dim=0)
        order = torch.argsort(pa, descending=True)
        m = round(0.25 * s)
        out = torch.ones(s, dtype=torch.bool)
        out[order[:m]] = False
        Td = float((pa * out).sum())
        rows.append(Td)
        chk &= Td < g.CENTER_T_MIN
    o1, _ = run_gate(g, qt, kt, vt, sct, center="remainder")
    of1, _ = run_gate(g, qt, kt, vt, sct, center="full")
    check("G center=remainder T ~ 1e-9: direct-sum T < 1e-6 in every block, finite, == center=full (kbar fallback)",
          chk and bool(torch.isfinite(o1).all()) and torch.equal(o1, of1), f"T_d max={max(rows):.2e}")
    # N < block: charged once (r2 charged twice); N in {1, 31, 33, 63, 65}
    for Nn in (1, 2, 31, 32, 33, 63, 65):
        qq, kk, vv = q[:, :Nn].contiguous(), k[:, :Nn].contiguous(), v[:, :Nn].contiguous()
        exn = torch.stack([exact_head(qq[h].double(), kk[h].double(), vv[h].double(), sc) for h in range(Hq)]).float()
        for name, kw in (("[0] mean", dict()), ("@prev4", dict(anchors=[0, -1, -11, -22])),
                         ("@prog4", dict(anchors=A4, progressive=True)), ("@b8", dict(block=8))):
            o, st = run_gate(g, qq, kk, vv, sc, **kw)
            blk = kw.get("block", 32)
            rel = float(((o - exn).norm(dim=-1) / exn.norm(dim=-1).clamp_min(1e-12)).max())
            if Nn <= blk:
                cond = rel <= 1e-5 and st["cost_frac"] == 1.0 and st["forced_dense_blocks"] == Hq
            else:
                cf = Hq * closed_form_pairs(Nn, blk, d, "mean", lambda s: min(max(1, round(0.25 * s)), s),
                                            lambda s: len(set(kw.get("anchors", [0])) | {0})
                                            if all(s + a >= 0 for a in kw.get("anchors", [0])) else 1)
                cond = abs(st["cost_pairs"] - cf) < 1e-6 and bool(torch.isfinite(o).all())
                if Nn < 2 * blk:            # no candidate block: all rows exact
                    cond &= rel <= 1e-5
            check(f"G N={Nn} {name}: cost/forced_dense/output", cond,
                  f"cost_frac={st['cost_frac']} forced_dense={st['forced_dense_blocks']} rel={rel:.1e}")
        _, s2 = run_gate(r2, qq, kk, vv, sc)
        if Nn < 32:
            check(f"G N={Nn}: r2 double charge documented (cost_frac {s2['cost_frac']}) and fixed in r3",
                  s2["cost_frac"] == 2.0 and s2["forced_dense_blocks"] == 2 * Hq)


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    t0 = time.time()
    import transformers
    print(f"anchor_gate_r3 tests: torch {torch.__version__}, transformers {transformers.__version__}")
    out = {}
    print("== A r2 == r3 on the e2e_r2 arms"); section_a(args.quick)
    print("== B r2 suite on r3"); section_b()
    print("== C batched vs loop (new arms)"); section_c()
    print("== D cost"); out["cost_frac_16384"] = section_d(args.quick)
    print("== E causality matrix"); out["causality_matrix"] = section_e()
    print("== F tiny T"); out["tiny_T"] = section_f()
    print("== G boundary"); section_g()
    n_ok = sum(r["passed"] for r in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} passed ({time.time() - t0:.0f} s)")
    if args.json:
        out.update(checks=RESULTS, passed=n_ok, total=len(RESULTS), quick=bool(args.quick),
                   torch=torch.__version__, transformers=transformers.__version__)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
