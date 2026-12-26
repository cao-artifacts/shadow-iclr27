"""S36 all-head analyser: the operator-level mechanism statistics of b2/b4 (plus the S22 principal angles and
the S25 shared-set shares), batched over all query heads of one layer.

One call = one window (32 queries, anchor = first query) of one layer for H query heads at once.  Inputs are
float32 tensors on one device: q, k, v [H, N, d] (K/V expanded per query head), per-head geometry
root/invroot [H, d, d] and global_basis [H, d, >=8].  The arithmetic is that of b4_confirm.analyze and
b2_mechanism.analyze (float32, eigendecompositions in float64, bases cast back to float32), written with a
leading head dimension; tests_s36.py checks it against b4_confirm.analyze / b2_mechanism.analyze and the
archived results/b4_test and results/b2 rows.

Per head it returns window-level values (mean over the 32 rows):
  err_mean   (L2 / Vmax per row, then mean; names as in b4_confirm so S12's aggregation can be reused)
    anchor_only.r0                         logits s_a(j) + c_i (no directions)
    local.r8.exactexp                      full-history local basis, r = 8, exact exponential (diagnostic)
    local.r8.p2                            the same basis, P2 summary
    global.r8.exactexp                     frozen global basis (train split geometry)
    local.r8.exactexp.restricted_f128      basis of J restricted to the anchor's top N/128 keys
    gate.anchor_mass.f0.015625.anchor_only gate: anchor top N/64 exact + zero-order remainder
    gate.anchor_mass.f0.015625.drop        gate: anchor top N/64 exact, rest dropped
    gate.query_own_topk.f0.015625.drop     each query's own top N/64 exact, rest dropped
  scalars
    history, ess, log_ess, anchor_entropy (float64)
    f<tag>.m, f<tag>.mass (anchor mass of the top-m set = 1 - tail), f<tag>.energy (b2 top8_energy_from_topm:
      tr(B8' J_H B8) / tr(B8' J B8), B8 = top-8 local basis)       for tag in 1/128, 1/64, 1/16
    f<tag>.sinF, f<tag>.maxang (S22 principal angles between span B8(J) and span B8(J_H), float64 bases);
      f0.007812.cos (8 cosines)
    s25.f<tag>.* (1/128, 1/64; first anchor; history-conditional pi_i = p_i / h_i over history keys):
      pi_out  mean_i sum_{j notin H} pi_ij            (share outside H_anchor)
      overlap mean_i |H cap H_i| / m                   (H_i = row i's own top-m history keys)
      relcap_med, relcap_ge08: median_i / share_i>=.8 of (1 - pi_out_i) / sum_{j in H_i} pi_ij
      relcap_ns_med, relcap_ns_ge08: the same with the sink positions 0-3 removed from both masses (S25)
    sink.pi (mean_i sum_{j<4} pi_ij), sink.wa (sum_{j<4} p_a(j))
    gqa.f<tag>.union (1/128, 1/64): |union of the anchor top-m sets of the query heads of this head's KV group| / m
      (only over the heads present in the call; the all-head run has every head of every group)
"""
from __future__ import annotations

import math

import torch

FRACS = (1 / 128, 1 / 64, 1 / 16)
S25_FRACS = (1 / 128, 1 / 64)
GATE_FRAC = 1 / 64
SINK = 4
R = 8


def tag(frac):
    return f"f{frac:.6f}"


def mcount(frac, nh):
    return max(1, int(round(frac * nh)))


def softmax_output(lh, lc, vall):
    """Batched h2lab.softmax_output: lh [H,L,Nh], lc [H,L,L] (-inf where illegal), vall [H,Nh+L,d]."""
    logits = torch.cat([lh, lc], dim=2)
    m = logits.max(dim=2, keepdim=True).values
    p = torch.exp(logits - m)
    z = p.sum(dim=2, keepdim=True)
    return (p @ vall) / z, p / z


def topk_mask(score, m):
    """Boolean mask of the top-m entries along the last dim (h2lab.topk_mask, batched)."""
    mask = torch.zeros_like(score, dtype=torch.bool)
    m = min(m, score.shape[-1])
    idx = torch.topk(score, k=m, dim=-1).indices
    mask.scatter_(-1, idx, True)
    return mask


def eigh_desc(mat64):
    """Batched symmetric eigendecomposition, eigenvectors sorted by descending eigenvalue (argsort as b2/b4)."""
    ev, evec = torch.linalg.eigh(mat64)
    order = torch.argsort(ev, dim=-1, descending=True)
    ev = torch.gather(ev, -1, order)
    evec = torch.gather(evec, -1, order[..., None, :].expand_as(evec))
    return ev, evec


def angles(a, b):
    """Principal angles between span(a) and span(b), a/b [H,d,r] orthonormal float64 (S22 b6_subspace.angles)."""
    s = torch.linalg.svdvals(a.transpose(1, 2) @ b).clamp(min=0.0, max=1.0)  # [H,r], descending
    sin2 = (1 - s * s).clamp(min=0.0)
    th = torch.atan2(torch.sqrt(sin2), s)
    return s, torch.sqrt(sin2.sum(dim=1)), torch.rad2deg(th.max(dim=1).values)


def analyze_batch(q, k, v, scale, start, length, root, invroot, gbasis, kv_ids=None, extras=True):
    """q, k, v [H,N,d] float32; root/invroot [H,d,d]; gbasis [H,d,>=8].  Returns dict(err_mean={name: [H]},
    scalars={name: [H] or [H,8]}) as float64 CPU tensors."""
    dev, dtype = q.device, q.dtype
    stop = start + length
    qw, kh, vh, kc, vc = q[:, start:stop], k[:, :start], v[:, :start], k[:, start:stop], v[:, start:stop]
    H, nh, d = kh.shape
    L = length
    lh = scale * qw @ kh.transpose(1, 2)
    lc = scale * qw @ kc.transpose(1, 2)
    legal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    vall = torch.cat([vh, vc], dim=1)
    ref, p_ref = softmax_output(lh, lc, vall)
    vmax = torch.cummax(torch.linalg.norm(v[:, :stop], dim=2), dim=1).values[:, start:stop]
    denom = torch.clamp(vmax, min=1e-30)

    def err(out):
        return (torch.linalg.norm(out - ref, dim=2) / denom).double().mean(dim=1)

    a = qw[:, 0]
    sa = scale * (kh @ a[:, :, None])[:, :, 0]
    wa = torch.softmax(sa, dim=1)
    kbar = (wa[:, None, :] @ kh)[:, 0]
    kc_ = kh - kbar[:, None, :]
    vt = math.sqrt(scale) * kc_ @ root
    dq = qw - a[:, None, :]
    ut = math.sqrt(scale) * dq @ invroot
    base = sa[:, None, :] + scale * (dq @ kbar[:, :, None])
    ck = (kc_ * wa[:, :, None]).transpose(1, 2) @ kc_
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.transpose(1, 2)) / 2
    _, evecs = eigh_desc(joint.double())
    b_full64 = evecs[:, :, :R]
    b_full = b_full64.to(dtype)

    E, S = {}, {}

    def exactexp(b):
        t = (ut @ b) @ (vt @ b).transpose(1, 2)
        return err(softmax_output(base + t, lc, vall)[0]), t

    E["anchor_only.r0"] = err(softmax_output(base, lc, vall)[0])
    E["local.r8.exactexp"], t8 = exactexp(b_full)
    E["local.r8.p2"] = err(softmax_output(base + torch.log1p(t8 + 0.5 * t8 * t8), lc, vall)[0])
    del t8
    E["global.r8.exactexp"], _ = exactexp(gbasis[:, :, :R])

    wa64 = wa.double()
    S["history"] = torch.full((H,), float(nh), dtype=torch.float64)
    S["ess"] = 1.0 / (wa64 ** 2).sum(dim=1)
    S["log_ess"] = torch.log(S["ess"])
    S["anchor_entropy"] = -(wa64 * torch.log(wa64.clamp_min(1e-300))).sum(dim=1)
    den_e = torch.diagonal(b_full.transpose(1, 2) @ joint @ b_full, dim1=1, dim2=2).sum(dim=1)
    masks = {}
    for frac in FRACS:
        t = tag(frac)
        m = mcount(frac, nh)
        mask = topk_mask(wa, m)
        masks[frac] = mask
        S[f"{t}.m"] = torch.full((H,), float(m), dtype=torch.float64)
        S[f"{t}.mass"] = (wa * mask).double().sum(dim=1)
        wtop = wa * mask
        c_top = (kc_ * wtop[:, :, None]).transpose(1, 2) @ kc_
        j_top = scale**2 * root @ c_top @ root
        j_top = (j_top + j_top.transpose(1, 2)) / 2
        num_e = torch.diagonal(b_full.transpose(1, 2) @ j_top @ b_full, dim1=1, dim2=2).sum(dim=1)
        S[f"{t}.energy"] = (num_e / den_e).double()
        _, evt = eigh_desc(j_top.double())
        b_top64 = evt[:, :, :R]
        cos, sinf, maxang = angles(b_full64, b_top64)
        S[f"{t}.sinF"], S[f"{t}.maxang"] = sinf, maxang
        if frac == FRACS[0]:
            S[f"{t}.cos"] = cos
            E["local.r8.exactexp.restricted_f128"], _ = exactexp(b_top64.to(dtype))
        if frac == GATE_FRAC:
            E[f"gate.anchor_mass.{t}.anchor_only"] = err(softmax_output(torch.where(mask[:, None, :], lh, base), lc, vall)[0])
            ninf = torch.full_like(lh, float("-inf"))
            E[f"gate.anchor_mass.{t}.drop"] = err(softmax_output(torch.where(mask[:, None, :], lh, ninf), lc, vall)[0])
            own = topk_mask(lh, m)
            E[f"gate.query_own_topk.{t}.drop"] = err(softmax_output(torch.where(own, lh, ninf), lc, vall)[0])
            del own, ninf

    if extras:
        p_hist = p_ref[:, :, :nh]
        h = p_hist.sum(dim=2, keepdim=True)
        pi = p_hist / torch.clamp(h, min=1e-30)                 # history-conditional distribution [H,L,nh]
        ns = min(SINK, nh)
        S["sink.pi"] = pi[:, :, :ns].sum(dim=2).double().mean(dim=1)
        S["sink.wa"] = wa64[:, :ns].sum(dim=1)
        for frac in S25_FRACS:
            t = tag(frac)
            m = mcount(frac, nh)
            mask = masks[frac][:, None, :]
            own = topk_mask(lh, m)
            pin = (pi * mask).sum(dim=2).double()                # [H,L]
            own_in = (pi * own).sum(dim=2).double()
            S[f"s25.{t}.pi_out"] = (1 - pin).mean(dim=1)
            S[f"s25.{t}.overlap"] = (own & mask).sum(dim=2).double().mean(dim=1) / m
            rel = pin / torch.clamp(own_in, min=1e-30)
            S[f"s25.{t}.relcap_med"] = torch.quantile(rel, 0.5, dim=1)
            S[f"s25.{t}.relcap_ge08"] = (rel >= 0.8).double().mean(dim=1)
            pin_ns = pin - (pi[:, :, :ns] * mask[:, :, :ns]).sum(dim=2).double()
            own_ns = own_in - (pi[:, :, :ns] * own[:, :, :ns]).sum(dim=2).double()
            rel_ns = pin_ns / torch.clamp(own_ns, min=1e-30)
            S[f"s25.{t}.relcap_ns_med"] = torch.quantile(rel_ns, 0.5, dim=1)
            S[f"s25.{t}.relcap_ns_ge08"] = (rel_ns >= 0.8).double().mean(dim=1)
            S[f"s25.{t}.anchor_ns_mean"] = pin_ns.mean(dim=1)
            S[f"s25.{t}.own_ns_mean"] = own_ns.mean(dim=1)
            del own
            if kv_ids is not None:
                kv = torch.as_tensor(list(kv_ids), device=dev)
                union = torch.empty(H, dtype=torch.float64)
                mk = masks[frac]
                for g in torch.unique(kv).tolist():
                    sel = kv == g
                    u = mk[sel].any(dim=0).sum().double() / m
                    union[sel.cpu()] = float(u)
                S[f"gqa.{t}.union"] = union
                S[f"gqa.{t}.group_size"] = torch.as_tensor([float((kv == g).sum()) for g in kv.tolist()],
                                                           dtype=torch.float64)
    return dict(err_mean={n: x.detach().double().cpu() for n, x in E.items()},
                scalars={n: x.detach().double().cpu() for n, x in S.items()})


def unpack(res, i):
    """Values of head i as plain floats / lists (JSON rows)."""
    out = dict(err_mean={n: float(x[i]) for n, x in res["err_mean"].items()}, scalars={})
    for n, x in res["scalars"].items():
        out["scalars"][n] = [float(y) for y in x[i]] if x.ndim == 2 else float(x[i])
    return out
