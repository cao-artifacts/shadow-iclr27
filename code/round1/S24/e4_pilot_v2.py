"""E4 pilot (read-only): remainder centring at full-history kbar vs remainder kbar_O vs kbar_O + first-order KV moment,
plus Theorem A/B diagnostics. Mirrors h2lab conventions (window_spec, anchor=first query, H=top-m p_a, L2/Vmax)."""
import sys, glob, os, re, math, json
import numpy as np, torch
torch.set_num_threads(16)
ROOT = "<archive>/data/captures"
FRACS = (1/128, 1/64, 1/16, 1/4)

def window_spec(n):
    return [("quarter", (n // 4 // 32) * 32, 32), ("late", (n // 32 - 1) * 32, 32)]

def sm_out(lh, lc, vh, vc, extra_logit=None, extra_val=None):
    parts = [lh, lc]; vals = None
    logits = torch.cat(parts, 1)
    if extra_logit is not None:
        logits = torch.cat([logits, extra_logit[:, None]], 1)
    mx = logits.max(1, keepdim=True).values
    p = torch.exp(logits - mx); z = p.sum(1, keepdim=True)
    if extra_logit is None:
        out = p @ torch.cat([vh, vc], 0)
    else:
        nh, L = lh.shape[1], lc.shape[1]
        out = p[:, :nh] @ vh + p[:, nh:nh+L] @ vc + p[:, -1:] * extra_val
    return out / z, p / z

def analyze(q, k, v, scale, start, length):
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh, d = kh.shape
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = sm_out(lh, lc, vh, vc)
    vmax = torch.cummax(torch.linalg.norm(v[:stop], dim=1), 0).values[start:stop].clamp_min(1e-30)
    err = lambda o: (torch.linalg.norm(o - ref, dim=1) / vmax)
    a = qw[0]; dq = qw - a
    sa = scale * (kh @ a)
    lse_a = torch.logsumexp(sa, 0)
    pa = torch.exp(sa - lse_a)
    kbar = pa @ kh
    res = {}
    for frac in FRACS:
        m = max(1, int(round(frac * nh)))
        idx = torch.topk(pa, m).indices
        mask = torch.zeros(nh, dtype=torch.bool); mask[idx] = True
        O = ~mask
        pO = pa[O]; T = float(pO.sum())
        q_hat = pO / pO.sum()
        kO, vO = kh[O], vh[O]
        kbarO = q_hat @ kO
        mu_hat = q_hat @ vO
        lhH = torch.where(mask[None, :], lh, torch.full_like(lh, float("-inf")))
        logS0 = lse_a + math.log(max(T, 1e-300))  # log sum_O e^{s_a}
        out = {}
        out["drop"] = sm_out(lhH, lc, vh, vc)[0]
        c_full = scale * dq @ kbar
        c_O = scale * dq @ kbarO
        out["kbar"], p_k = sm_out(lhH, lc, vh, vc, logS0 + c_full, mu_hat[None, :].expand(length, d))
        out["kbarO"], p_kO = sm_out(lhH, lc, vh, vc, logS0 + c_O, mu_hat[None, :].expand(length, d))
        kc_O = kO - kbarO
        M1 = (kc_O * q_hat[:, None]).T @ vO        # d x dv, = sum_O qhat (k-kbarO) v^T
        mu1 = mu_hat[None, :] + scale * dq @ M1     # first-order value correction
        out["kbarO_m1"] = sm_out(lhH, lc, vh, vc, logS0 + c_O, mu1)[0]
        SigO = (kc_O * q_hat[:, None]).T @ kc_O
        quad = 0.5 * scale**2 * ((dq @ SigO) * dq).sum(1)
        out["kbarO_m1_g2"] = sm_out(lhH, lc, vh, vc, logS0 + c_O + quad, mu1)[0]
        out["kbar_g2"] = sm_out(lhH, lc, vh, vc, logS0 + c_full + scale * dq @ (kbarO - kbar) * 0 + quad + scale*dq@(kbarO-kbar), mu_hat[None, :].expand(length, d))[0]
        for kname, o in out.items():
            res[f"f{frac:.6f}.{kname}"] = err(o).double().numpy()
        # Theorem A / B diagnostics for the kbar operator (current) and kbarO
        x = scale * dq @ kc_O.T                      # residual logits x_ij = beta dq^T (k_j - kbarO)  (32, |O|)
        eps = x.abs().max(1).values
        xbar_full = scale * dq @ (kbarO - kbar)      # u^T m_O
        # true conditional on O
        lO = lh[:, O]
        saO = sa[O].double(); logq = saO - torch.logsumexp(saO, 0)
        xd = x.double()
        logpi = torch.log_softmax(logq[None, :] + xd, 1)
        chi2 = (torch.exp(torch.logsumexp(2 * logpi - logq[None, :], 1)) - 1).float()
        deltaO = torch.logsumexp(logq[None, :] + xd, 1)
        res[f"f{frac:.6f}.deltaO_over_eps2half"] = (deltaO / (0.5 * xd.abs().max(1).values ** 2)).numpy()
        sigv = torch.sqrt((torch.exp(logq).float() * ((vO - mu_hat) ** 2).sum(1)).sum())
        pfull = p_ref[:, :nh]
        pi_true = pfull[:, O].sum(1)
        nu = ((pfull * mask[None, :].float()) @ vh + p_ref[:, nh:] @ vc) / (1 - pi_true).clamp_min(1e-30)[:, None]
        pi_hat_k = p_k[:, -1]; pi_hat_kO = p_kO[:, -1]
        actual = torch.linalg.norm(out["kbar"] - ref, dim=1)
        boundA = pi_true * torch.sqrt(chi2) * sigv + (pi_hat_k - pi_true).abs() * torch.linalg.norm(mu_hat[None, :] - nu, dim=1)
        delta = (deltaO + xbar_full.double()).float()  # delta_i for kbar centring
        pred = pi_true * (1 - pi_hat_k) * (torch.exp(-delta) - 1)
        res[f"f{frac:.6f}.thA_ratio"] = (boundA / actual.clamp_min(1e-30)).double().numpy()
        res[f"f{frac:.6f}.eps"] = eps.double().numpy()
        res[f"f{frac:.6f}.xbar"] = xbar_full.double().numpy()
        res[f"f{frac:.6f}.pihat_k"] = pi_hat_k.double().numpy()
        res[f"f{frac:.6f}.pihat_kO"] = pi_hat_kO.double().numpy()
        res[f"f{frac:.6f}.pi_true"] = pi_true.double().numpy()
        res[f"f{frac:.6f}.eq14_resid"] = ((pi_hat_k - pi_true) - pred).abs().double().numpy()
        res[f"f{frac:.6f}.chi2"] = chi2.double().numpy()
    return res

def main():
    models = sys.argv[1].split(","); seqs = [int(s) for s in sys.argv[2].split(",")]; layers_every = int(sys.argv[3]); out = sys.argv[4]
    allres = []
    for model in models:
        files = sorted(glob.glob(os.path.join(ROOT, model, "*.pt")))
        for path in files:
            mt = re.fullmatch(r"(.+)_(\d+)\.L(\d+)\.pt", os.path.basename(path))
            if not mt or int(mt.group(2)) not in seqs or int(mt.group(3)) % layers_every: continue
            obj = torch.load(path, map_location="cpu", weights_only=False)
            for h in (0, 1):
                q, k, v = (obj[x][h].float() for x in "QKV")
                for wname, st, ln in window_spec(q.shape[0]):
                    r = analyze(q, k, v, float(obj["scale"]), st, ln)
                    allres.append(dict(model=model, task=mt.group(1), seq=int(mt.group(2)), layer=int(mt.group(3)), head=h, window=wname,
                                       **{kk: vv.tolist() for kk, vv in r.items()}))
            print(model, os.path.basename(path), flush=True)
    json.dump(allres, open(out, "w"))

main()
