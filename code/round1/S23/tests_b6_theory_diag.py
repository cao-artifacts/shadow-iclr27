"""Checks of b6_theory_diag (plan step S23), CPU only.

1. Synthetic windows (float64): every per-row quantity equals a brute-force recomputation written
   independently from the definitions in tex/appendix.tex (App. A.3-A.5, App. E.2).
2. Synthetic windows with large logits: all bounds of App. A.5 hold, the identities hold to 1e-12.
3. The three-key scalar example of App. A.3 (cancelling terms) and the Hoeffding range of rho.
4. One real test window (float32): the operator error and the amplification vectors equal
   b4_confirm.analyze on the same window (the archived b4 definitions), up to float32 rounding.
Exit code 0 = all passed.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b6_theory_diag as T  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def synthetic(seed, n_tot=700, start=500, length=32, d=16, dv=12, logit_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n_tot, d, generator=g, dtype=torch.float64) * logit_scale
    k = torch.randn(n_tot, d, generator=g, dtype=torch.float64)
    k[:40] *= 2.5                                          # a few high-mass keys
    v = torch.randn(n_tot, dv, generator=g, dtype=torch.float64)
    return q, k, v, 1 / math.sqrt(d), start, length


def brute(q, k, v, scale, start, length, frac):
    """Direct numpy float64 implementation from the definitions (no shared code)."""
    q, k, v = (t.numpy() for t in (q, k, v))
    stop = start + length
    kh, vh = k[:start], v[:start]
    n = start
    a = q[start]
    sa = scale * kh @ a
    pa = np.exp(sa - sa.max()); pa /= pa.sum()
    m = max(1, int(round(frac * n)))
    order = np.argsort(-pa, kind="stable")
    hset = np.zeros(n, bool); hset[order[:m]] = True
    oset = ~hset
    kbar = pa @ kh
    T_ = pa[oset].sum()
    qh = pa[oset] / T_
    s0 = np.exp(sa[oset] - sa.max()).sum() * np.exp(sa.max())
    mu_hat = qh @ vh[oset]
    sig = math.sqrt(qh @ ((vh[oset] - mu_hat) ** 2).sum(1))
    kbar_o = qh @ kh[oset]
    vmax = np.maximum.accumulate(np.linalg.norm(v[:stop], axis=1))[start:stop]
    rows = []
    for i in range(length):
        qi = q[start + i]
        full_keys = np.concatenate([kh, k[start:start + i + 1]])
        full_vals = np.concatenate([vh, v[start:start + i + 1]])
        lg = scale * full_keys @ qi
        p = np.exp(lg - lg.max()); p /= p.sum()
        o = p @ full_vals
        o_mask = np.concatenate([oset, np.zeros(i + 1, bool)])
        pi = p[o_mask].sum()
        h = p[:n].sum()
        mu = p[o_mask] @ full_vals[o_mask] / pi
        e_mask = ~o_mask
        nu = p[e_mask] @ full_vals[e_mask] / p[e_mask].sum()
        x = scale * (qi - a) @ (kh[oset] - kbar).T
        xall = scale * (qi - a) @ (kh - kbar).T
        delta = math.log(qh @ np.exp(x))
        logm = math.log(pa @ np.exp(xall))
        xbar = qh @ x
        eps = np.abs(x - xbar).max()
        lr = np.exp(x - delta)
        chi2 = qh @ (lr - 1) ** 2
        c = scale * (qi - a) @ kbar
        zex = np.exp(lg[e_mask]).sum()
        out = dict(pi=pi, h=h, delta=delta, amp=delta - logm, xbar=xbar, eps=eps, rho=delta - xbar, chi2=chi2,
                   mu_err=np.linalg.norm(mu - mu_hat) / vmax[i], munu=np.linalg.norm(mu_hat - nu) / vmax[i],
                   sigma=sig, onorm=np.linalg.norm(o) / vmax[i],
                   covu=np.linalg.norm(((x - xbar) * qh) @ (vh[oset] - mu_hat)) / vmax[i],
                   kappa3_o=qh @ (x - xbar) ** 3, kappa3=pa @ xall ** 3, ex2_all=pa @ xall ** 2,
                   var_o=qh @ (x - xbar) ** 2, maxabs_x=np.abs(x).max())
        for center, shift in (("kbar", c), ("kbarO", scale * (qi - a) @ kbar_o)):
            rem = math.exp(shift) * s0
            pihat = rem / (rem + zex)
            ohat = (1 - pihat) * nu + pihat * mu_hat
            out[f"{center}.pihat"] = pihat
            out[f"{center}.err"] = np.linalg.norm(ohat - o) / vmax[i]
            out[f"{center}.err_ome"] = np.linalg.norm((1 - pihat) * nu + pihat * mu - o) / vmax[i]
        out["err_om"] = np.linalg.norm((1 - pi) * nu + pi * mu_hat - o) / vmax[i]
        rows.append(out)
    return rows


def test_brute():
    for seed, ls in ((1, 1.0), (2, 2.0), (3, 0.3)):
        q, k, v, scale, start, length = synthetic(seed, logit_scale=ls)
        for frac in (1 / 128, 1 / 16):
            e, s, vv = T.window_terms(q, k, v, scale, start, length, fracs=(frac,))
            tag = f"f{frac:.6f}"
            br = brute(q, k, v, scale, start, length, frac)
            worst = {}
            for key in ("pi", "delta", "amp", "xbar", "eps", "rho", "chi2", "mu_err", "munu", "covu", "kappa3_o",
                        "var_o", "maxabs_x", "err_om"):
                mine = vv[f"{tag}.{key}"][1:]
                ref = np.array([r[key] for r in br])[1:]
                worst[key] = float(np.max(np.abs(mine - ref) / np.maximum(1, np.abs(ref))))
            for key in ("h", "onorm", "kappa3", "ex2_all"):
                worst[key] = float(np.max(np.abs(vv[key][1:] - np.array([r[key] for r in br])[1:])
                                          / np.maximum(1, np.abs(np.array([r[key] for r in br])[1:]))))
            for center in T.CENTERS:
                for key in ("pihat", "err", "err_ome"):
                    mine = vv[f"{tag}.{center}.{key}"][1:]
                    ref = np.array([r[f"{center}.{key}"] for r in br])[1:]
                    worst[f"{center}.{key}"] = float(np.max(np.abs(mine - ref)))
            bad = {kk: vv_ for kk, vv_ in worst.items() if not vv_ <= 1e-9}
            check(f"brute force seed={seed} scale={ls} f={tag}", not bad, f"max rel diff {max(worst.values()):.1e} {bad}")


def test_bounds():
    viol = {}
    for seed in range(4, 12):
        q, k, v, scale, start, length = synthetic(seed, logit_scale=1.0 + 0.5 * (seed % 4))
        e, s, vv = T.window_terms(q, k, v, scale, start, length)
        for tag in T.TAGS:
            r = slice(1, None)
            pi = vv[f"{tag}.pi"][r]
            chk = {
                "cs": vv[f"{tag}.cs_bound"][r] - vv[f"{tag}.mu_err"][r],
                "bounded_a": vv[f"{tag}.bounded_a"][r] - vv[f"{tag}.mu_err"][r],
                "rho_ge0": vv[f"{tag}.rho"][r],
                "rho_le_eps2": 0.5 * vv[f"{tag}.eps"][r] ** 2 - vv[f"{tag}.rho"][r],
                "rho_le_eps": vv[f"{tag}.eps"][r] - vv[f"{tag}.rho"][r],
                "chi2_closed_form": 1e-9 - np.abs(vv[f"{tag}.chi2"][r] - vv[f"{tag}.chi2_lse"][r])
                / np.maximum(1.0, vv[f"{tag}.chi2"][r]),
            }
            for c in T.CENTERS:
                p = f"{tag}.{c}"
                dm = np.abs(vv[f"{p}.pihat"][r] - pi)
                chk.update({
                    f"{c}.normbound": vv[f"{p}.normbound"][r] - vv[f"{p}.err"][r],
                    f"{c}.normbound_vmax": vv[f"{p}.normbound_vmax"][r] - vv[f"{p}.err"][r],
                    f"{c}.tanh": vv[f"{p}.tanh_bound"][r] - dm,
                    f"{c}.mass_b": vv[f"{p}.mass_bound_b"][r] - dm,
                    f"{c}.bounded_c": vv[f"{p}.bounded_c"][r] - vv[f"{p}.err"][r],
                    f"{c}.identity": 1e-12 - np.abs(vv[f"{p}.rec_err"][r] - vv[f"{p}.err"][r]),
                    f"{c}.resid": 1e-12 - vv[f"{p}.resid"][r],
                    f"{c}.mass_err": 1e-12 - np.abs(vv[f"{p}.mass_err_resid"][r]),
                })
            chk["oracle_mass=|a|"] = 1e-12 - np.abs(vv[f"{tag}.err_om"][r] - vv[f"{tag}.na"][r])
            for kk, arr in chk.items():
                viol[kk] = min(viol.get(kk, np.inf), float(arr.min()))
    bad = {kk: vv_ for kk, vv_ in viol.items() if vv_ < -1e-12}
    check("bounds and identities on 8 synthetic windows x 3 budgets", not bad, f"{bad}" if bad else f"{len(viol)} checks")


def test_scalar_example():
    # App. A.3: nu=0, mu=1/2, mu_hat=1, pi=1/2, pi_hat=1/4 -> a=+1/4, b=-1/4, o_hat=o
    nu, mu, mu_hat, pi, pihat = 0.0, 0.5, 1.0, 0.5, 0.25
    a, b = pi * (mu_hat - mu), (pihat - pi) * (mu_hat - nu)
    o, ohat = (1 - pi) * nu + pi * mu, (1 - pihat) * nu + pihat * mu_hat
    check("App. A.3 scalar example", abs(a - 0.25) < 1e-15 and abs(b + 0.25) < 1e-15 and abs(ohat - o) < 1e-15
          and abs((1 - pi) * nu + pi * mu_hat - o - 0.25) < 1e-15)


def test_real_window_vs_b4():
    import h2lab
    import b4_confirm
    from b0_sweep import load_geometry
    path = os.path.join(REPO, "data", "captures", "llama", "fwe_4.L10.pt")
    if not os.path.exists(path):
        check("real window vs b4_confirm", True, "(captures not present; skipped)")
        return
    geoms = load_geometry(os.path.join(REPO, "data", "geometry_compact.npz"))
    q, k, v, scale, meta = h2lab.load_capture(path, 0, "cpu", torch.float32)
    worst = {}
    for wname, start, length in h2lab.window_spec(q.shape[0]):
        ref = b4_confirm.analyze(q, k, v, scale, start, length, geoms["llama.L10.h0"], "llama.L10.h0")
        e, s, vv = T.window_terms(q, k, v, scale, start, length, invroot=geoms["llama.L10.h0"]["invroot"])
        for tag in ("f0.007812", "f0.015625", "f0.062500"):
            key = f"gate.anchor_mass.{tag}.anchor_only"
            worst["err"] = max(worst.get("err", 0), float(np.max(np.abs(e[key] - ref["errors"][key]))))
            worst["amp"] = max(worst.get("amp", 0), float(np.max(np.abs(vv[f"{tag}.amp"] - ref["vectors"][f"{tag}.amp_true"]))))
            worst["ahat_gauss"] = max(worst.get("ahat_gauss", 0), float(np.max(np.abs(vv[f"{tag}.ahat_gauss"] - ref["vectors"][f"{tag}.amp_gauss"]))))
            worst["xbar=amp_lin"] = max(worst.get("xbar=amp_lin", 0), float(np.max(np.abs(vv[f"{tag}.xbar"] - ref["vectors"][f"{tag}.amp_lin"]))))
            worst["tail"] = max(worst.get("tail", 0), abs(s[f"{tag}.tail_mass_f32"] - ref["scalars"][f"{tag}.tail_mass"]))
            worst["pi_hist"] = max(worst.get("pi_hist", 0), float(np.max(np.abs(vv[f"{tag}.pi_hist"] - ref["vectors"][f"{tag}.outside_share_true"]))))
        worst["unorm"] = max(worst.get("unorm", 0), float(np.max(np.abs(vv["unorm"] - ref["vectors"]["query_whitened_norm"]))))
    # float32 tolerances: errors in V_max units, logs of MGFs (the identity gap is ~1e-5 in the logits)
    tol = dict(err=2e-6, amp=5e-4, ahat_gauss=5e-3, **{"xbar=amp_lin": 5e-4}, tail=1e-6, pi_hist=1e-5, unorm=1e-4)
    bad = {kk: vv_ for kk, vv_ in worst.items() if vv_ > tol[kk]}
    check("real window (llama fwe_4 L10 h0, both windows) vs b4_confirm.analyze, float32", not bad,
          " ".join(f"{kk}={vv_:.1e}" for kk, vv_ in worst.items()))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    test_brute()
    test_bounds()
    test_scalar_example()
    test_real_window_vs_b4()
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
