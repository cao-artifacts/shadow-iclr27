"""Tests for diag/prop1_terms_dev.py and diag/fullmass_corr_dev.py (round-1 step S10).

Run from the repository root after `source code/env.sh`:
    python3 -m pytest -q code/anchor/diag/tests_prop1_terms_dev.py
or  python3 code/anchor/diag/tests_prop1_terms_dev.py
CPU only, synthetic data, a few seconds.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import b2_mechanism  # noqa: E402
import prop1_terms_dev as P  # noqa: E402
import fullmass_corr_dev as F  # noqa: E402


def _window(seed=0, n=640, d=16, length=32, spread=2.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, d, generator=g) * spread
    k = torch.randn(n, d, generator=g) * spread
    v = torch.randn(n, d, generator=g)
    start = n - length
    geom = dict(root=np.eye(d, dtype=np.float32), invroot=np.eye(d, dtype=np.float32),
                global_basis=np.eye(d, dtype=np.float32))
    return q, k, v, 1 / np.sqrt(d), start, length, geom


def test_direct_float32_equals_b2_mechanism():
    """The float32 recomputation reproduces b2_mechanism.analyze's stored quantities exactly."""
    for seed in (0, 1):
        q, k, v, scale, start, length, geom = _window(seed)
        mine, _ = P.direct_terms(q, k, v, scale, start, length, torch.float32)
        ref = b2_mechanism.analyze(q, k, v, scale, start, length, geom)
        for t in P.TAGS:
            for a, b in (("e", "gate_anchor_only"), ("ea", "cf_true_mass_anchor_mean"), ("eb", "cf_anchor_mass_true_mean")):
                assert np.array_equal(mine[t][a], ref["errors"][f"{t}.{b}"]), (t, a)
            for a, b in (("pi", "p_out_true"), ("ph", "p_out_hat")):
                assert np.array_equal(mine[t][a], ref["vectors"][f"{t}.{b}"]), (t, a)


def test_prop1_identity_float64():
    """e = a + b (Proposition 1), ||a|| = oracle-mass error, ||b'|| = oracle-mean error, row 0 zero."""
    q, k, v, scale, start, length, _ = _window(2)
    r, _ = P.direct_terms(q, k, v, scale, start, length, torch.float64)
    for t in P.TAGS:
        x = r[t]
        assert x["resid"].max() < 1e-9  # nu = inside/(1 - pi) loses digits when pi -> 1 (random keys)
        assert np.allclose(x["na"], x["ea"], rtol=1e-10, atol=1e-14)
        assert np.allclose(x["nbp"], x["eb"], rtol=1e-10, atol=1e-14)
        assert x["e"][0] < 1e-12 and x["na"][0] < 1e-12 and x["nb"][0] < 1e-12


def test_recovery_matches_direct_in_float64():
    """The closed-form recovery of ||b|| and <a,b> from (e, ea, eb, pi, pi_hat) is exact in float64.

    spread=1.0 gives s = pi_hat/pi in [.6, 1]; spread=2.0 a peaked window with s down to 1e-10,
    where the 1/s in the recovery costs digits even in float64 (float32 inputs lose far more).
    """
    for spread, tol in ((1.0, 1e-10), (2.0, 1e-4)):
        q, k, v, scale, start, length, _ = _window(3, spread=spread)
        r, _ = P.direct_terms(q, k, v, scale, start, length, torch.float64)
        for t in P.TAGS:
            x = r[t]
            rec = P.recover(x["e"][1:], x["ea"][1:], x["eb"][1:], x["pi"][1:], x["ph"][1:])
            assert np.allclose(rec["nb"], x["nb"][1:], rtol=tol, atol=1e-14), (spread, t)
            cos = P.cos_direct(x["na"][1:], x["nb"][1:], x["ab"][1:])
            assert np.allclose(rec["cos"], cos, rtol=0, atol=tol), (spread, t)


def test_mask_override_and_wmean():
    q, k, v, scale, start, length, _ = _window(4)
    r32, masks = P.direct_terms(q, k, v, scale, start, length, torch.float32)
    r64, masks64 = P.direct_terms(q, k, v, scale, start, length, torch.float64, masks=masks)
    assert all(torch.equal(a, b) for a, b in zip(masks, masks64))
    for t in P.TAGS:
        assert np.allclose(r32[t]["e"], r64[t]["e"], rtol=1e-3, atol=1e-6)
    x = np.arange(12, dtype=float).reshape(3, 4)
    assert P.wmean(x) == float(np.mean(x.mean(axis=1)))
    keep = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], bool)
    assert P.wmean(x, keep) == float(np.mean([0.5, 4.0]))


def test_fullmass_on_synthetic_b2_root():
    """fullmass_corr_dev reads a B2-style root; the two history statistics agree and h = p_out_true/share."""
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as root:
        for model, nwin in (("llama", 7), ("qwen", 6)):
            os.makedirs(os.path.join(root, model))
            with open(os.path.join(root, model, "summary.jsonl"), "w") as f:
                for w in range(nwin):
                    unit, win = f"{model}.t_{w}.L0.h0", ("quarter" if w % 2 else "late")
                    arr, row = {}, dict(unit=unit, window=win, scalars={}, vec_mean={}, err_mean={})
                    h = rng.uniform(.4, 1, 32)
                    for frac in F.FRACS:
                        t = F.tag_of(frac)
                        T = rng.uniform(.01, .3)
                        A = rng.normal(0, .5, 32)
                        share = np.clip(T * np.exp(A), 1e-6, 1)
                        err = share * rng.uniform(.5, 1.5, 32) * .1
                        arr[f"vec.{t}.outside_share_true"] = share
                        arr[f"vec.{t}.p_out_true"] = h * share
                        arr[f"vec.{t}.log_amplification"] = np.log(share) - np.log(T)
                        arr[f"err.{t}.gate_anchor_only"] = err
                        row["scalars"][f"{t}.anchor_tail_mass"] = T
                        row["vec_mean"][f"{t}.log_amplification"] = float(arr[f"vec.{t}.log_amplification"].mean())
                        row["err_mean"][f"{t}.gate_anchor_only"] = float(err.mean())
                    np.savez(os.path.join(root, model, f"{unit}.{win}.npz"), **arr)
                    f.write(json.dumps(row) + "\n")
        rep = F.analyze(root)
        for v in rep["results"].values():
            assert abs(v["rho_hist_b2"] - v["rho_hist_rows"]) < 1e-12
            assert v["max_abs_diff_hist_stat_b2_vs_rows"] < 1e-6
        for m in ("llama", "qwen"):
            assert rep["h_distribution"][m]["max_abs_diff_across_budgets"] < 1e-12


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} passed")
