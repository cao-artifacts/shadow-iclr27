"""b6_theory_diag: per-row diagnostics of Propositions 1-3 and of the Gaussian amplification estimate
(round-1 plan step S23; capsweep analyzer).

For every window (quarter/late, 32 queries, anchor = first query of the block) and every budget
m = max(1, round(f N)), f in {1/128, 1/64, 1/16}, with the exact set H = top-m keys of the anchor
distribution p_a (selected in float32 exactly as b4_confirm), the analyzer computes, per row i:

  masses      pi_i (full causal mass on O = H^c), pi_i^hist, h_i, pi_hat_i for the zero-order remainder
              centred at kbar (the paper's operator) and at kbar_O (App. A "Centering the remainder")
  log-MGF     x_ij = beta q_i.k_j - s_a(j) - c_i  (the omitted interaction u_i.w_j, taken from the logits
              so that every identity below holds to rounding), q_hat = p_a/T on O,
              delta_i = log E_qhat e^{x_ij}, log M_i = log E_pa e^{x_ij}, A_i = delta_i - log M_i,
              xbar_i = E_qhat x_ij, eps_i = max_O |x_ij - xbar_i|, rho_i = delta_i - xbar_i,
              chi2_i = E_qhat (L_ij - 1)^2 with L_ij = e^{x_ij - delta_i}, max_O |x_ij|,
              Var_qhat(x), kappa3_O = E_qhat (x - xbar)^3, kappa3 = E_pa x^3, E_pa x^2 (= u' J u)
  values      mu_hat (anchor mean of O), sigma_{v,O}, mu_i, nu_i, ||mu_i - mu_hat||, ||mu_hat - nu_i||,
              Cov_qhat(v, w) u_i = E_qhat[(v_j - mu_hat)(x_ij - xbar_i)] and the first-order residual
  Prop. 1     a_i = pi_i (mu_hat - mu_i), b_i = (pi_hat_i - pi_i)(mu_hat - nu_i), <a_i, b_i>, cos(a_i, b_i),
              ||a_i + b_i||, the actual operator error ||o_hat_i - o_i|| (mixed softmax as b4_confirm), the
              residual ||(o_hat_i - o_i) - a_i - b_i||, the oracle-mass and oracle-mean counterfactual
              outputs (built as in b2_mechanism)
  bounds      eq:cs-bound (sqrt(chi2) sigma_{v,O}), prop:normbound, eq:normbound-vmax, eq:mass-tanh,
              prop:bounded (a), (b), (c), each for both centres where the centre matters; eq:mass-err residual
              (operator masses from the softmax weights, delta from the log domain)
  estimates   delta_hat_lin = xbar, delta_hat_gauss = xbar + Var_qhat(x)/2,
              A_hat_gauss = xbar + (Var_qhat(x) - E_pa x^2)/2 (eq:amp-gauss), ||u_i|| (whitened, frozen R)

All norms of value-space quantities are divided by the row's V_max (h2lab convention).  Row 0 (the
anchor) is kept in the arrays and excluded by the aggregation.  The analyzer computes in the dtype of
the capsweep context (run with --dtype float64 for the S23 sweep; see docs/planning/round1/S23.md).

Registered with capsweep as
  --analyzer b6_theory_diag=code/round1/S23/b6_theory_diag.py:analyze
"""
from __future__ import annotations

import math

import torch

import h2lab

FRACS = (1 / 128, 1 / 64, 1 / 16)
TAGS = tuple(f"f{f:.6f}" for f in FRACS)
CENTERS = ("kbar", "kbarO")


def _lse(x, dim=-1):
    return torch.logsumexp(x, dim=dim)


def _nrm(x, denom):
    return torch.linalg.norm(x, dim=-1) / denom


def window_terms(q, k, v, scale, start, length, invroot=None, fracs=FRACS, dense=None):
    """All per-row diagnostics of one window. Returns (errors, scalars, vectors) with torch tensors
    converted to float64 numpy arrays.  `dense` may pass the capsweep ctx.dense() dict."""
    dtype = q.dtype
    if dense is None:
        stop = start + length
        qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
        lh = scale * qw @ kh.T
        lc = scale * qw @ kc.T
        legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=q.device))
        lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
        ref, p_ref = h2lab.softmax_output(lh, lc, vh, vc)
        vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop]
        denom = torch.clamp(vmax, min=1e-30)
    else:
        qw, kh, vh, kc, vc = dense["qw"], dense["kh"], dense["vh"], dense["kc"], dense["vc"]
        lh, lc, ref, p_ref, denom = dense["lh"], dense["lc"], dense["ref"], dense["p_ref"], dense["denom"]
    nh = kh.shape[0]
    a = qw[0]
    dq = qw - a
    # selection exactly as b4_confirm (float32 anchor weights), independent of the compute dtype
    sa32 = float(scale) * (kh.float() @ a.float())
    wa32 = torch.softmax(sa32, dim=0)
    sa = scale * (kh @ a)
    log_pa = torch.log_softmax(sa, dim=0)
    pa = torch.exp(log_pa)
    kbar = pa @ kh
    c = scale * (dq @ kbar)                                   # (L,)
    x = lh - sa[None, :] - c[:, None]                         # (L, N) omitted interaction u_i.w_j
    lse_blk = _lse(lc, 1)                                     # legal block keys
    lse_hist = _lse(lh, 1)
    lse_all = torch.logaddexp(lse_hist, lse_blk)
    h = torch.exp(lse_hist - lse_all)
    log_m = _lse(log_pa[None, :] + x, 1)                      # log M_i
    ex2_all = (x * x) @ pa                                    # u' J u  (J uncentred: tilted mean of w is 0)
    ex3_all = (x * x * x) @ pa                                # kappa_3 under p_a (mean-zero)
    ex1_all = x @ pa                                          # numerical check: should be ~0
    onorm = _nrm(ref, denom)
    blk_w = lambda lse: torch.exp(lc - lse[:, None])          # noqa: E731  normalized block weights
    vec = dict(h=h, log_m=log_m, ex2_all=ex2_all, kappa3=ex3_all, ex1_all=ex1_all, onorm=onorm, c=c,
               vmax=denom)
    if invroot is not None:
        ir = torch.as_tensor(invroot, device=q.device, dtype=dtype)
        vec["unorm"] = torch.linalg.norm(math.sqrt(scale) * dq @ ir, dim=1)
    errors, scalars = {}, dict(history=nh, ess=float(1 / (torch.softmax(sa32, 0) ** 2).sum()),
                               ex1_all_max=float(ex1_all[1:].abs().max()) if length > 1 else 0.0)
    for frac in fracs:
        tag = f"f{frac:.6f}"
        m = max(1, int(round(frac * nh)))
        mask = h2lab.topk_mask(wa32, m)
        out_mask = ~mask
        o_idx = torch.nonzero(out_mask).flatten()
        h_idx = torch.nonzero(mask).flatten()
        scalars[f"{tag}.m"] = m
        if o_idx.numel() == 0:
            raise RuntimeError("empty remainder")                # cannot happen for f <= 1/16
        lp_o = log_pa[o_idx]
        log_t = _lse(lp_o, 0)
        lq = lp_o - log_t                                     # log q_hat on O
        qh = torch.exp(lq)
        scalars[f"{tag}.tail_mass"] = float(torch.exp(log_t))
        scalars[f"{tag}.tail_mass_f32"] = float((wa32 * out_mask).sum())      # b4's T
        x_o = x[:, o_idx]
        delta = _lse(lq[None, :] + x_o, 1)
        amp = delta - log_m
        xbar = x_o @ qh
        xc = x_o - xbar[:, None]
        eps = xc.abs().max(dim=1).values
        rho = delta - xbar
        maxabs_x = x_o.abs().max(dim=1).values
        var_o = (xc * xc) @ qh
        k3_o = (xc * xc * xc) @ qh
        lr = torch.exp(x_o - delta[:, None])                  # likelihood ratio L_ij
        chi2 = ((lr - 1.0) ** 2) @ qh
        chi2_lse = torch.expm1(_lse(lq[None, :] + 2 * x_o, 1) - 2 * delta)   # closed form, for the md
        v_o, v_h = vh[o_idx], vh[h_idx]
        mu_hat = qh @ v_o                                     # S1/S0
        dv = v_o - mu_hat
        sig_v = torch.sqrt(((dv * dv).sum(1)) @ qh)           # sigma_{v,O}
        lh_o, lh_h = lh[:, o_idx], lh[:, h_idx]
        lse_o = _lse(lh_o, 1)
        mu = torch.exp(lh_o - lse_o[:, None]) @ v_o           # true conditional mean on O
        lse_h = _lse(lh_h, 1)
        lse_e = torch.logaddexp(lse_h, lse_blk)               # exact set E_i = H u B_i
        nu = torch.exp(lh_h - lse_e[:, None]) @ v_h + blk_w(lse_e) @ vc
        lse_tot = torch.logaddexp(lse_o, lse_e)
        pi = torch.exp(lse_o - lse_tot)
        covu = (xc * qh[None, :]) @ dv                        # Cov_qhat(v, w) u_i, (L, d_v)
        d_mu = mu - mu_hat
        a_vec = pi[:, None] * (mu_hat - mu)
        mu_err, munu = _nrm(d_mu, denom), _nrm(mu_hat - nu, denom)
        # dense masses from the softmax weights (b2_mechanism convention)
        pi_p = p_ref[:, o_idx].sum(1)
        e_true_p = p_ref[:, h_idx].sum(1) + p_ref[:, nh:].sum(1)
        inside_true = p_ref[:, h_idx] @ v_h + p_ref[:, nh:] @ vc
        out_om = inside_true + pi_p[:, None] * mu_hat          # oracle mass (true mass, anchor mean)
        err_om = _nrm(out_om - ref, denom)
        cs = torch.sqrt(chi2) * sig_v                         # eq:cs-bound right-hand side (absolute)
        exp2e = torch.expm1(2 * eps)
        vec.update({
            f"{tag}.pi": pi, f"{tag}.pi_p": pi_p, f"{tag}.one_m_pi": torch.exp(lse_e - lse_tot),
            f"{tag}.pi_hist": torch.exp(lse_o - lse_hist), f"{tag}.delta": delta, f"{tag}.amp": amp,
            f"{tag}.xbar": xbar, f"{tag}.eps": eps, f"{tag}.rho": rho, f"{tag}.maxabs_x": maxabs_x,
            f"{tag}.var_o": var_o, f"{tag}.kappa3_o": k3_o, f"{tag}.chi2": chi2, f"{tag}.chi2_lse": chi2_lse,
            f"{tag}.mu_err": mu_err, f"{tag}.munu": munu, f"{tag}.covu": _nrm(covu, denom),
            f"{tag}.mu_resid1": _nrm(d_mu - covu, denom), f"{tag}.na": _nrm(a_vec, denom),
            f"{tag}.err_om": err_om, f"{tag}.cs_bound": cs / denom,
            f"{tag}.dhat_lin": xbar, f"{tag}.dhat_gauss": xbar + 0.5 * var_o,
            f"{tag}.ahat_gauss": xbar + 0.5 * (var_o - ex2_all),
            f"{tag}.bounded_a": exp2e * sig_v / denom,
        })
        scalars[f"{tag}.sigma_v"] = float(sig_v)
        log_s0 = _lse(sa[o_idx], 0)
        for center in CENTERS:
            shift = c if center == "kbar" else c + xbar      # per-row factor of the remainder
            gap = delta if center == "kbar" else rho          # log-odds distortion of this centre
            r = log_s0 + shift
            lse_tot_hat = torch.logaddexp(r, lse_e)
            pihat = torch.exp(r - lse_tot_hat)
            one_m_pihat = torch.exp(lse_e - lse_tot_hat)
            # the operator itself, as b4_confirm: remainder keys get s_a(j) + shift_i
            mixed = torch.where(mask[None, :], lh, sa[None, :] + shift[:, None])
            out_mix, p_mix = h2lab.softmax_output(mixed, lc, vh, vc)
            e_vec = out_mix - ref
            err = _nrm(e_vec, denom)
            pihat_p = p_mix[:, o_idx].sum(1)
            e_hat_p = p_mix[:, h_idx].sum(1) + p_mix[:, nh:].sum(1)
            inside_hat = p_mix[:, h_idx] @ v_h + p_mix[:, nh:] @ vc
            out_ome = inside_hat + pihat_p[:, None] * mu       # oracle mean (anchor mass, true mean)
            dmass = pihat - pi
            b_vec = dmass[:, None] * (mu_hat - nu)
            ab = ((a_vec / denom[:, None]) * (b_vec / denom[:, None])).sum(1)
            nb = _nrm(b_vec, denom)
            mass_err_resid = (pihat_p - pi_p) - pi_p * e_hat_p * torch.expm1(-gap)
            mass_err_resid_log = dmass - pi * one_m_pihat * torch.expm1(-gap)
            ae = gap.abs()
            if center == "kbar":
                mass_b = pi * one_m_pihat * torch.expm1(xbar.abs() + 0.5 * eps * eps)
                bc = pi * (exp2e * sig_v + torch.expm1(xbar.abs() + 0.5 * eps * eps) * munu * denom)
            else:
                mass_b = pi * one_m_pihat * (-torch.expm1(-0.5 * eps * eps))
                bc = pi * (exp2e * sig_v + (-torch.expm1(-0.5 * eps * eps)) * munu * denom)
            p = f"{tag}.{center}"
            vec.update({
                f"{p}.pihat": pihat, f"{p}.pihat_p": pihat_p, f"{p}.one_m_pihat": one_m_pihat,
                f"{p}.err": err, f"{p}.nb": nb, f"{p}.ab": ab, f"{p}.rec_err": _nrm(a_vec + b_vec, denom),
                f"{p}.resid": _nrm(e_vec - a_vec - b_vec, denom), f"{p}.err_ome": _nrm(out_ome - ref, denom),
                f"{p}.mass_err_resid": mass_err_resid, f"{p}.mass_err_resid_log": mass_err_resid_log,
                f"{p}.normbound": (pi * cs + dmass.abs() * munu * denom) / denom,
                f"{p}.normbound_vmax": pi * cs / denom + 2 * torch.tanh(ae / 4),
                f"{p}.tanh_bound": torch.tanh(ae / 4), f"{p}.mass_bound_b": mass_b,
                f"{p}.bounded_c": bc / denom,
            })
            errors[f"gate.anchor_mass.{tag}.{'anchor_only' if center == 'kbar' else 'kbarO'}"] = err
            errors[f"{tag}.oracle_mean.{center}"] = _nrm(out_ome - ref, denom)
        errors[f"{tag}.oracle_mass"] = err_om
    to_np = lambda t: t.double().cpu().numpy()  # noqa: E731
    return ({kk: to_np(vv) for kk, vv in errors.items()}, scalars, {kk: to_np(vv) for kk, vv in vec.items()})


def analyze(ctx):
    """capsweep entry point."""
    geom = ctx.geom
    errors, scalars, vectors = window_terms(ctx.q, ctx.k, ctx.v, ctx.scale, ctx.start, ctx.length,
                                            invroot=None if geom is None else geom["invroot"], dense=ctx.dense())
    return dict(errors=errors, scalars=scalars, vectors=vectors)
