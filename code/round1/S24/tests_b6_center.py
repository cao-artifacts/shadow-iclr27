"""CPU tests for the S24 analyzer b6_center (remainder centering, first-order moment, compact states,
four-anchor selection, equal-cost drop sizes).

Run:  source code/env.sh && PYTHONPATH=$PYTHONPATH:code/round1/S24 OMP_NUM_THREADS=4 \
      python3 code/round1/S24/tests_b6_center.py [--real]
Exit 0 iff every check passes (synthetic set about 10 s). --real adds one real capture window: variants (1)
and (2) must equal b4_confirm.analyze's gate.anchor_mass drop / anchor_only arrays bit for bit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "code" / "anchor"))

import numpy as np          # noqa: E402
import torch                # noqa: E402

import b6_center            # noqa: E402
import b6_center_v1         # noqa: E402
import capsweep             # noqa: E402
import h2lab                # noqa: E402

OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""), flush=True)


def synth(n_tok, d, seed, dtype=torch.float64, spread=2.5):
    """Keys with a few heavy directions so the anchor tilt is peaked and the remainder is non-trivial."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(n_tok, d, generator=g, dtype=dtype)
    k[:, :2] *= spread
    q = torch.randn(n_tok, d, generator=g, dtype=dtype) * 0.8 + 0.6 * torch.randn(1, d, generator=g, dtype=dtype)
    v = torch.randn(n_tok, d, generator=g, dtype=dtype) + 0.5 * k[:, :1]
    return q, k, v


def geom_for(d, seed, dtype=np.float64):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    spd = a @ a.T / d + np.eye(d)
    w, u = np.linalg.eigh(spd)
    root = (u * np.sqrt(w)) @ u.T                    # symmetric square root
    inv = np.linalg.inv(root)
    qm, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return dict(root=root.astype(dtype), invroot=inv.astype(dtype), global_basis=qm.astype(dtype))


def make_ctx(q, k, v, scale, start, length, geom, task="fwe", window="quarter", model="llama", seq=4, n=None):
    info = dict(model=model, task=task, seq_index=seq, layer=0, head_index=0, head=0, window=window,
                unit=f"{model}.{task}_{seq}.L0.h0", meta={}, n=n if n is not None else q.shape[0])
    return capsweep.Ctx(q, k, v, scale, start, length, geom, f"{model}.L0.h0", info)


def test_compact_equals_full_when_basis_is_complete():
    d = 8                                              # 8 directions span the whole space
    q, k, v = synth(32 * 20, d, 1)
    ctx = make_ctx(q, k, v, 1 / math.sqrt(d), 32 * 15, 32, geom_for(d, 2))
    e = b6_center.analyze(ctx)["errors"]
    worst = 0.0
    for f in b6_center.FRACS:
        t = f"a1.f{f:.6f}"
        for ctag in ("c8r", "c8g"):
            worst = max(worst, float(np.max(np.abs(e[f"{t}.{ctag}_m1"] - e[f"{t}.kbarO_m1"]))),
                        float(np.max(np.abs(e[f"{t}.{ctag}_m1_g2"] - e[f"{t}.kbarO_m1_g2"]))))
    check("compact (6) with a complete 8-dim basis (d=8) equals the full M1 / Sigma_O variants (4), (5b)",
          worst < 1e-12, f"max |diff| {worst:.1e}")


def test_against_pilot():
    src = (HERE / "e4_pilot_v2.py").read_text()
    src = src.replace("torch.set_num_threads(16)", "pass").rsplit("\nmain()", 1)[0]
    ns = {"__name__": "e4_pilot_v2"}
    exec(compile(src, "e4_pilot_v2.py", "exec"), ns)
    d = 16
    q, k, v = synth(32 * 40, d, 3)
    start = 32 * 30
    scale = 1 / math.sqrt(d)
    pilot = ns["analyze"](q, k, v, scale, start, 32)
    mine = b6_center.analyze(make_ctx(q, k, v, scale, start, 32, geom_for(d, 4)))["errors"]
    names = {"drop": "drop", "kbar": "kbar", "kbarO": "kbarO", "kbarO_m1": "kbarO_m1", "kbarO_m1_g2": "kbarO_m1_g2",
             "kbar_g2": "kbarO_g2"}
    worst = 0.0
    for f in ns["FRACS"]:
        for pk, mk in names.items():
            worst = max(worst, float(np.max(np.abs(pilot[f"f{f:.6f}.{pk}"] - mine[f"a1.f{f:.6f}.{mk}"]))))
    check("variants (1)-(5) equal the pilot e4_pilot_v2.py formulas (float64, 4 budgets x 6 variants)",
          worst < 1e-12, f"max |diff| {worst:.1e}")


def test_aggregated_form_and_jensen():
    d = 16
    q, k, v = synth(32 * 40, d, 5)
    # history 1152 keys: the restricted basis uses round(1152/128) = 9 >= 8 keys (below 8 keys J_H is rank
    # deficient and its trailing eigenvectors are arbitrary; every real window has at least 8)
    res = b6_center.analyze(make_ctx(q, k, v, 1 / math.sqrt(d), 32 * 36, 32, geom_for(d, 6)))
    ref = b6_center_v1.analyze(make_ctx(q, k, v, 1 / math.sqrt(d), 32 * 36, 32, geom_for(d, 6)))
    agg = max(ref["scalars"][f"a1.f{f:.6f}.kbar_agg_maxdiff"] for f in b6_center.FRACS)
    check("v1: kbar as one aggregated remainder key equals the per-key b4 form (float64)", agg < 1e-13, f"{agg:.1e}")
    ek = set(res["errors"]) == set(ref["errors"]) and set(res["vectors"]) == set(ref["vectors"])
    de = max(float(np.max(np.abs(res["errors"][k_] - ref["errors"][k_]))) for k_ in res["errors"])
    dv = max(float(np.max(np.abs(res["vectors"][k_] - ref["vectors"][k_]) / np.maximum(1, np.abs(ref["vectors"][k_]))))
             for k_ in res["vectors"])
    ds = max(abs(res["scalars"][k_] - ref["scalars"][k_]) for k_ in res["scalars"] if k_ in ref["scalars"])
    check("sorted-tail implementation (b6_center) equals the direct reference (b6_center_v1) on every key, float64",
          ek and de < 1e-12 and dv < 1e-10 and ds < 1e-12, f"errors {de:.1e}, vectors {dv:.1e}, scalars {ds:.1e}")
    rho_min = min(float(np.min(res["vectors"][f"a1.f{f:.6f}.rho"])) for f in b6_center.FRACS)
    check("Jensen: rho_i >= 0 for the k-bar_O centre at every budget", rho_min > -1e-12, f"min rho {rho_min:.1e}")
    ok = all(np.allclose(res["vectors"][f"a1.f{f:.6f}.delta"],
                         res["vectors"][f"a1.f{f:.6f}.rho"] + res["vectors"][f"a1.f{f:.6f}.xbar"], atol=1e-14)
             for f in b6_center.FRACS)
    check("delta = rho + xbar", ok)
    # the remainder mass error of centre (2) is delta: check it against a direct log-sum-exp on the tail
    t = b6_center.FRACS[0]
    s = 1 / math.sqrt(d)
    qw, kh = q[32 * 36: 32 * 37], k[: 32 * 36]
    a = qw[0]
    sa = s * (kh @ a)
    wa = torch.softmax(sa, 0)
    m = max(1, int(round(t * kh.shape[0])))
    O = ~h2lab.topk_mask(wa, m)
    kbar = wa @ kh
    true = torch.logsumexp(s * (qw @ kh[O].T), dim=1)
    pred = torch.logsumexp(sa[O], 0) + s * ((qw - a) @ kbar)
    check("delta_i = log(true remainder mass) - log(zero-order remainder mass at k-bar)",
          np.allclose((true - pred).numpy(), res["vectors"][f"a1.f{t:.6f}.delta"], atol=1e-12))


def test_four_anchor_matches_anchor_gate():
    import anchor_gate
    d, nb = 16, 24
    n = 32 * nb
    q, k, v = synth(n, d, 7, dtype=torch.float32)
    scale = 1 / math.sqrt(d)
    geom = geom_for(d, 8, np.float32)
    for level in (1 / 16, 1 / 4):
        outs = {}
        for rem in ("mean", "drop"):
            cfg = dict(anchor_gate.CONFIG, mode="gate", selector="fixed", level=level, remainder=rem,
                       anchors=[0, 10, 21, 31], log_reference=False, log=[])
            outs[rem], st = anchor_gate.gate_layer(q[None], k[None], v[None], scale, cfg)
        worst = 0.0
        for b in (5, 13, 22):
            start = 32 * b
            ctx = make_ctx(q, k, v, scale, start, 32, geom)
            res = b6_center.analyze(ctx)
            tag = f"a4.f{level:.6f}"
            for rem, key in (("mean", "kbar"), ("drop", "drop")):
                e_gate = ctx.err(outs[rem][0, start:start + 32])
                worst = max(worst, float(np.max(np.abs(e_gate - res["errors"][f"{tag}.{key}"]))))
        check(f"4-anchor selector (anchors 0,10,21,31) at f={level:.4f}: drop and k-bar remainder match "
              "anchor_gate.gate_layer (fp32, 3 blocks)", worst < 2e-5, f"max |err diff| {worst:.1e}")


def test_equal_cost_sizes():
    led = json.load(open(REPO / "results" / "cost" / "cost_ledger.json"))["equal_cost"]
    ok, rows = True, []
    for key, frac in (("m=N/4", 1 / 4), ("m=N/8", 1 / 8), ("m=N/128", 1 / 128)):
        for n_s, rec in led["tight_mac"][key]["at_N"].items():
            n = int(n_s)
            m = int(rec["m"])
            got = b6_center.m_mac(m, n)
            ok &= abs(got - rec["m_prime"]) <= 0.5 + 1e-9
            rows.append((key, n, got, rec["m_prime"]))
        n = 16384
        m = int(round(frac * n))
        got = b6_center.m_keypair(m, n)
        ok &= abs(got / n - led["key_pair"][key]["m_prime_over_N"]) <= 0.5 / n + 1e-12
    check("m_mac and m_kp agree with results/cost/cost_ledger.json equal_cost (within rounding)", ok,
          "; ".join(f"{k} N={n}: {g} vs {r:.2f}" for k, n, g, r in rows[:3]))
    check("equal-cost sizes are capped at N", b6_center.m_mac(100, 101) == 101 and b6_center.m_keypair(99, 100) <= 100)


def test_question_rows():
    d = 8
    n = 16384
    q, k, v = synth(n, d, 9, dtype=torch.float32)
    ctx = make_ctx(q, k, v, 1 / math.sqrt(d), n - 32, 32, geom_for(d, 10, np.float32), task="niah", window="late",
                   model="llama", seq=4, n=n)
    sc = b6_center.analyze(ctx)["scalars"]
    qs = b6_center.question_meta("llama")["niah_4"][0]
    check("question rows: q_row0 = question_start - window start for a synthetic late window",
          sc.get("q_row0") == qs - (n - 32), f"q_row0 {sc.get('q_row0')}, question_start {qs}")


def test_real_window():
    import b4_confirm
    from b0_sweep import load_geometry
    path = REPO / "data" / "captures" / "qwen" / "vt_5.L20.pt"
    geoms = load_geometry(str(REPO / "data" / "geometry_compact.npz"))
    q, k, v, scale, meta = h2lab.load_capture(str(path), 1, "cpu", torch.float32)
    name, start, length = capsweep.WindowSpec("quarter").resolve(q.shape[0])
    ident = "qwen.L20.h1"
    ref = b4_confirm.analyze(q, k, v, scale, start, length, geoms[ident], ident)["errors"]
    ctx = make_ctx(q, k, v, scale, start, length, geoms[ident], task="vt", window=name, model="qwen", seq=5)
    mine = b6_center.analyze(ctx)["errors"]
    worst = max(max(float(np.max(np.abs(mine[f"a1.f{f:.6f}.drop"] - ref[f"gate.anchor_mass.f{f:.6f}.drop"]))),
                    float(np.max(np.abs(mine[f"a1.f{f:.6f}.kbar"] - ref[f"gate.anchor_mass.f{f:.6f}.anchor_only"]))))
                for f in b6_center.FRACS)
    check("real window qwen vt_5 L20 h1 quarter: (1)/(2) equal b4_confirm drop / anchor_only per row (fp32)",
          worst < 1e-6, f"max row |diff| {worst:.1e}")
    ctx1 = make_ctx(q, k, v, scale, start, length, geoms[ident], task="vt", window=name, model="qwen", seq=5)
    v1 = b6_center_v1.analyze(ctx1)["errors"]
    worst = max(float(np.max(np.abs(mine[k_] - v1[k_]))) for k_ in mine)
    check("real window: sorted-tail implementation equals the direct reference on all 84 error keys (fp32)",
          worst < 5e-6, f"max row |diff| {worst:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    test_compact_equals_full_when_basis_is_complete()
    test_against_pilot()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    test_aggregated_form_and_jensen()
    test_four_anchor_matches_anchor_gate()
    test_equal_cost_sizes()
    test_question_rows()
    if args.real:
        test_real_window()
    print(f"{sum(OK)}/{len(OK)} checks passed")
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
