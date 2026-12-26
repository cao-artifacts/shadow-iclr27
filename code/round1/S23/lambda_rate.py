"""lambda-rate check of the cumulant expansion behind the Gaussian amplification estimate (plan step S23 (iv)).

Independent of the capsweep analyzer; float64 throughout.  From results/b4_test/<model>/summary.jsonl,
windows are stratified per model by layer tertile (layer index split into three equal ranges) x ESS
tertile (quantiles of the anchor ESS over the model's test windows); 64 windows per model are drawn
(7 per stratum, the remaining one from the largest stratum; numpy default_rng, seed 202609102).
For every row i >= 1 of a drawn window and the budget m = N/128 (and N/16 as a secondary budget),
the displacement u_i is replaced by lambda u_i, lambda in {1/16, 1/8, 1/4, 1/2, 1}:

  x_ij(lambda) = lambda beta (q_i - a)^T (k_j - kbar)                (exact, float64)
  A_i(lambda)  = log E_qhat e^{x_ij(lambda)} - log E_pa e^{x_ij(lambda)}
  Ahat_i(lambda) = lambda xbar_i + lambda^2/2 (Var_qhat x_ij - E_pa x_ij^2)        (eq:amp-gauss at lambda)
  mu_i(lambda) = E_qhat[L_ij(lambda) v_j],  first-order term lambda Cov_qhat(v_j, w_j) u_i
               = lambda E_qhat[(v_j - mu_hat)(x_ij - xbar_i)]
and records |A_i(lambda) - Ahat_i(lambda)| and ||mu_i(lambda) - mu_hat - lambda Cov u_i|| / V_max.
Per row, the log-log slopes over lambda in {1/16, 1/8, 1/4} (least squares, three points) should be
about 3 (A: third cumulant; about 4 when kappa3_O - kappa3 vanishes) and 2 (mu).  At lambda = 1:
  r_A  = |A_i - Ahat_i| / (|kappa3_O - kappa3| / 6),  kappa3_O = E_qhat (x - xbar)^3, kappa3 = E_pa x^3
  r_mu = ||mu_i - mu_hat - Cov u_i|| / ||mu_i - mu_hat||.

Usage: python3 code/round1/S23/lambda_rate.py --out results/round1/S23/theory_diag/lambda_rate.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LAMBDAS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
SMALL = (0, 1, 2)                       # indices of lambda <= 1/4
FRACS = (1 / 128, 1 / 16)
SEED = 202609102
PER_MODEL = 64


def load_windows(model):
    with open(os.path.join(REPO, "results", "b4_test", model, "summary.jsonl")) as fh:
        return [json.loads(line) for line in fh]


def stratified_sample(rows, n=PER_MODEL, seed=SEED):
    layers = np.asarray([r["layer"] for r in rows])
    ess = np.asarray([r["scalars"]["ess"] for r in rows])
    n_layers = layers.max() + 1
    lt = np.minimum(layers * 3 // n_layers, 2)                        # layer tertile by index
    cuts = np.quantile(ess, [1 / 3, 2 / 3])
    et = np.searchsorted(cuts, ess, side="right")                      # ESS tertile
    strata = lt * 3 + et
    rng = np.random.default_rng(seed)
    per = n // 9
    extra = n - 9 * per
    sizes = np.bincount(strata, minlength=9)
    take = np.full(9, per)
    for s in np.argsort(-sizes, kind="stable")[:extra]:
        take[s] += 1
    chosen = []
    for s in range(9):
        idx = np.flatnonzero(strata == s)
        if len(idx) < take[s]:
            raise SystemExit(f"stratum {s} has {len(idx)} windows < {take[s]}")
        chosen += [int(i) for i in rng.choice(idx, size=take[s], replace=False)]
    return sorted(chosen), dict(layer_tertile_rule="layer * 3 // n_layers", n_layers=int(n_layers),
                                ess_cuts=[float(c) for c in cuts], stratum_sizes=sizes.tolist(),
                                taken=take.tolist())


def row_terms(q, k, v, scale, start, length, frac):
    import h2lab
    stop = start + length
    qw, kh, vh = q[start:stop], k[:start], v[:start]
    nh = kh.shape[0]
    a = qw[0]
    # selection exactly as b4_confirm (float32 anchor weights)
    wa32 = torch.softmax(float(scale) * (kh.float() @ a.float()), dim=0)
    m = max(1, int(round(frac * nh)))
    mask = h2lab.topk_mask(wa32, m)
    o_idx = torch.nonzero(~mask).flatten()
    sa = scale * (kh @ a)
    log_pa = torch.log_softmax(sa, 0)
    pa = torch.exp(log_pa)
    kbar = pa @ kh
    x = scale * (qw - a) @ (kh - kbar).T                                # (L, N), exact u_i.w_j
    lq = log_pa[o_idx] - torch.logsumexp(log_pa[o_idx], 0)
    qh = torch.exp(lq)
    x_o = x[:, o_idx]
    v_o = vh[o_idx]
    mu_hat = qh @ v_o
    xbar = x_o @ qh
    xc = x_o - xbar[:, None]
    var_o = (xc * xc) @ qh
    k3_o = (xc ** 3) @ qh
    ex2 = (x * x) @ pa
    k3 = (x ** 3) @ pa
    ex1 = x @ pa
    covu = (xc * qh[None, :]) @ (v_o - mu_hat)
    vmax = torch.clamp(torch.cummax(torch.linalg.norm(v[:stop], dim=1), dim=0).values[start:stop], min=1e-30)
    res = dict(dk3=(k3_o - k3), ex1=ex1)
    da, dmu, mu_norm, a_true, a_hat = [], [], [], [], []
    for lam in LAMBDAS:
        xl = lam * x
        amp = torch.logsumexp(lq[None, :] + lam * x_o, 1) - torch.logsumexp(log_pa[None, :] + xl, 1)
        ahat = lam * xbar + 0.5 * lam * lam * (var_o - ex2)
        w = torch.softmax(lq[None, :] + lam * x_o, 1)
        mu = w @ v_o
        da.append((amp - ahat).abs())
        dmu.append(torch.linalg.norm(mu - mu_hat - lam * covu, dim=1) / vmax)
        mu_norm.append(torch.linalg.norm(mu - mu_hat, dim=1) / vmax)
        a_true.append(amp)
        a_hat.append(ahat)
    res.update(da=torch.stack(da, 1), dmu=torch.stack(dmu, 1), mu_norm=torch.stack(mu_norm, 1),
               a_true=torch.stack(a_true, 1), a_hat=torch.stack(a_hat, 1))
    return {k_: t.double().numpy()[1:] for k_, t in res.items()}         # rows 1..31


def slope(y, lam_idx):
    lx = np.log(np.asarray(LAMBDAS)[list(lam_idx)])
    ly = np.log(y[:, list(lam_idx)])
    lxc = lx - lx.mean()
    return (ly - ly.mean(1, keepdims=True)) @ lxc / (lxc @ lxc)


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, p)) if x.size else float("nan")


def summarize(d):
    da, dmu, mun, dk3 = d["da"], d["dmu"], d["mu_norm"], d["dk3"]
    ok_a = np.all(da[:, list(SMALL)] > 0, axis=1)
    ok_m = np.all(dmu[:, list(SMALL)] > 0, axis=1)
    s_a = slope(da[ok_a], SMALL)
    s_m = slope(dmu[ok_m], SMALL)
    ok_a_hi = np.all(da[:, 2:] > 0, axis=1)
    ok_m_hi = np.all(dmu[:, 2:] > 0, axis=1)
    s_a_hi = slope(da[ok_a_hi], (2, 3, 4))
    s_m_hi = slope(dmu[ok_m_hi], (2, 3, 4))
    third = np.abs(dk3) / 6
    err1 = da[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r_a = err1 / third
        y_spec = third / err1                                           # fraction of the error the term "accounts for"
        signed = d["a_true"][:, -1] - d["a_hat"][:, -1]
        resid3 = np.abs(signed - dk3 / 6) / err1                        # error left after adding the lambda^3 term
        r_mu = dmu[:, -1] / mun[:, -1]
        small_ratio = (d["a_true"][:, 0] - d["a_hat"][:, 0]) / ((LAMBDAS[0] ** 3) * dk3 / 6)
    big_k3 = third > np.quantile(third, 0.5)
    return dict(
        rows=int(da.shape[0]),
        slope_A=dict(median=q(s_a, .5), q25=q(s_a, .25), q75=q(s_a, .75), q10=q(s_a, .1), q90=q(s_a, .9),
                     frac_in_2p5_3p5=float(np.mean((s_a >= 2.5) & (s_a <= 3.5))),
                     frac_in_2p7_4p5=float(np.mean((s_a >= 2.7) & (s_a <= 4.5))),
                     rows_used=int(ok_a.sum()),
                     median_rows_large_dk3=q(slope(da[ok_a & big_k3], SMALL), .5),
                     median_rows_small_dk3=q(slope(da[ok_a & ~big_k3], SMALL), .5)),
        slope_mu=dict(median=q(s_m, .5), q25=q(s_m, .25), q75=q(s_m, .75), q10=q(s_m, .1), q90=q(s_m, .9),
                      frac_in_1p5_2p5=float(np.mean((s_m >= 1.5) & (s_m <= 2.5))), rows_used=int(ok_m.sum())),
        slope_A_large_lambda=dict(lambdas="1/4,1/2,1", median=q(s_a_hi, .5), q25=q(s_a_hi, .25), q75=q(s_a_hi, .75)),
        slope_mu_large_lambda=dict(lambdas="1/4,1/2,1", median=q(s_m_hi, .5), q25=q(s_m_hi, .25), q75=q(s_m_hi, .75)),
        r_A=dict(median=q(r_a, .5), q25=q(r_a, .25), q75=q(r_a, .75), q10=q(r_a, .1), q90=q(r_a, .9)),
        third_term_share_Y=dict(definition="(|kappa3_O - kappa3|/6) / |A_i - Ahat_i| at lambda=1 (= 1/r_A)",
                                median=q(y_spec, .5), q25=q(y_spec, .25), q75=q(y_spec, .75)),
        residual_after_third_order=dict(definition="|A_i - Ahat_i - (kappa3_O - kappa3)/6| / |A_i - Ahat_i| at lambda=1",
                                        median=q(resid3, .5), q25=q(resid3, .25), q75=q(resid3, .75),
                                        frac_below_1=float(np.mean(resid3[np.isfinite(resid3)] < 1))),
        r_mu=dict(median=q(r_mu, .5), q25=q(r_mu, .25), q75=q(r_mu, .75), q10=q(r_mu, .1), q90=q(r_mu, .9),
                  frac_above_0p5=float(np.mean(r_mu[np.isfinite(r_mu)] > .5))),
        check_small_lambda_ratio=dict(definition="(A - Ahat) / (lambda^3 (kappa3_O - kappa3)/6) at lambda=1/16; "
                                                 "-> 1 as lambda -> 0 when kappa3_O != kappa3",
                                      median=q(small_ratio, .5), q25=q(small_ratio, .25), q75=q(small_ratio, .75),
                                      median_rows_large_dk3=q(small_ratio[big_k3], .5)),
        err_A_by_lambda=dict(zip([f"1/{int(round(1 / l_))}" if l_ < 1 else "1" for l_ in LAMBDAS],
                                 [dict(median=q(da[:, j], .5), q90=q(da[:, j], .9)) for j in range(len(LAMBDAS))])),
        err_mu_by_lambda=dict(zip([f"1/{int(round(1 / l_))}" if l_ < 1 else "1" for l_ in LAMBDAS],
                                  [dict(median=q(dmu[:, j], .5), q90=q(dmu[:, j], .9)) for j in range(len(LAMBDAS))])),
        abs_A_at_1=dict(median=q(np.abs(d["a_true"][:, -1]), .5)),
        max_abs_Epa_x=float(np.max(np.abs(d["ex1"]))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--per-model", type=int, default=PER_MODEL)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save-rows", default="", help="optional npz with the per-row arrays")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
    import h2lab
    report = dict(definition=__doc__.split("Usage")[0].strip(), lambdas=list(LAMBDAS), seed=SEED,
                  per_model=args.per_model, budgets={}, sample={})
    rows_out = {}
    for model in args.models.split(","):
        wins = load_windows(model)
        chosen, strat = stratified_sample(wins, args.per_model)
        report["sample"][model] = dict(strata=strat, windows=[f"{wins[i]['unit']}.{wins[i]['window']}" for i in chosen])
        acc = {f: {} for f in FRACS}
        cache = {}
        for i in chosen:
            w = wins[i]
            path = os.path.join(REPO, "data", "captures", model, f"{w['task']}_{w['seq_index']}.L{w['layer']}.pt")
            key = (path, w["head"])
            if key not in cache:
                cache.clear()
                obj = torch.load(path, map_location="cpu", weights_only=False)
                hi = [int(h) for h in obj["original_head_ids"]].index(int(w["head"]))
                cache[key] = tuple(obj[t][hi].to(torch.float64) for t in "QKV") + (float(obj["scale"]),)
                del obj
            qq, kk, vv, scale = cache[key]
            if qq.shape[0] < w["q_start"] + 32:
                raise SystemExit(f"window {w['unit']} {w['window']} does not fit")
            for f in FRACS:
                r = row_terms(qq, kk, vv, scale, w["q_start"], 32, f)
                for k_, v_ in r.items():
                    acc[f].setdefault(k_, []).append(v_)
        for f in FRACS:
            d = {k_: np.concatenate(v_) for k_, v_ in acc[f].items()}
            tag = f"f{f:.6f}"
            report["budgets"].setdefault(tag, {})[model] = summarize(d)
            for k_, v_ in d.items():
                rows_out[f"{model}.{tag}.{k_}"] = v_
        print(json.dumps(dict(model=model, windows=len(chosen))), flush=True)
    # pooled over both models at the primary budget
    for f in FRACS:
        tag = f"f{f:.6f}"
        d = {k_: np.concatenate([rows_out[f"{m}.{tag}.{k_}"] for m in args.models.split(",")])
             for k_ in ("da", "dmu", "mu_norm", "dk3", "a_true", "a_hat", "ex1")}
        report["budgets"][tag]["pooled"] = summarize(d)
    prim = report["budgets"]["f0.007812"]
    report["acceptance_8"] = {
        m: dict(slope_A_median=prim[m]["slope_A"]["median"], slope_A_ge_2p7=prim[m]["slope_A"]["median"] >= 2.7,
                slope_mu_median=prim[m]["slope_mu"]["median"], slope_mu_ge_1p8=prim[m]["slope_mu"]["median"] >= 1.8,
                Y=prim[m]["third_term_share_Y"]["median"], Z=prim[m]["r_mu"]["median"],
                negative_branch=bool(prim[m]["third_term_share_Y"]["median"] < 0.5 or prim[m]["r_mu"]["median"] > 0.5))
        for m in list(args.models.split(",")) + ["pooled"]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=1)
    if args.save_rows:
        np.savez_compressed(args.save_rows, **rows_out)
    print(json.dumps(report["acceptance_8"], indent=1))


if __name__ == "__main__":
    main()
