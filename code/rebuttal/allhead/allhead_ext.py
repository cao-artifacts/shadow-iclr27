"""allhead_ext: the S36 all-head analyser, extended with the T6b variance capture of the restricted basis, the T6a
exact-set arms and pre-approximation predictors; one call = one window of one layer for H query heads at once.

Parts (each keeps the dtype convention of the archived analyser it extends; nothing archived is modified):

  s36   code/round1/S36/allhead_analyzer.analyze_batch, imported and called UNCHANGED (float32 arithmetic from the
        bf16 captures, eigendecompositions in float64 of the float32-built matrices, bases cast back to float32;
        ESS/entropy/masses in float64 of the float32 anchor weights).  Every S36 key keeps its name
        (err_mean: anchor_only.r0, local.r8.exactexp, local.r8.p2, global.r8.exactexp,
        local.r8.exactexp.restricted_f128, gate.anchor_mass.f0.015625.{anchor_only,drop},
        gate.query_own_topk.f0.015625.drop; scalars: history, ess, log_ess, anchor_entropy, f<tag>.{m,mass,energy,
        sinF,maxang}, f0.007812.cos, s25.*, sink.pi, sink.wa, gqa.*), so the S36 aggregation reads these rows.
  t6b   the float64 spectral path of code/round2/T6/t6b_basis.analyze (= S22 b6_subspace), batched over heads:
        p_a, kbar, w_j = sqrt(beta) R (k_j - kbar) and J = sum_j p_a(j) w_j w_j^T in float64 from the bf16 keys;
        the top-m set H chosen with the FLOAT32 anchor weights (h2lab.topk_mask on softmax(beta K a) in float32, as
        t6b/S22/b4); J_H = sum_{j in H} p_a(j) w_j w_j^T, B_H = top-8 eigenvectors of J_H.
        scalars t6b.<tag>.r8.cap = tr(B_H' J B_H) / sum_{l<=8} lambda_l(J)  (the variance-capture ratio),
                t6b.<tag>.r8.E, .r8.maxang, .r8.sinF, .M, .m   for tag in f0.007812 (N/128, primary), f0.015625;
                t6b.J_trace, t6b.J_gap8_rel, t6b.ess, t6b.mass_S.
  t6a   the exact-set arms of code/round2/T6/t6a_projected.analyze, float64 throughout (bf16 -> float64; dense
        reference, anchor decomposition, local r=8 basis from eigh of the float64 tilted covariance; set H = top
        max(1, round(N/128)) keys by the FLOAT64 anchor weights, h2lab.topk_mask), batched over heads:
        err_mean t6a.p2 (P2 everywhere), t6a.diag (e^t everywhere), t6a.gate128_zero (lh on H, base elsewhere),
                 t6a.gate128_p2 (lh on H, P2 elsewhere), t6a.gate128_exactexp (lh on H, e^t elsewhere),
                 t6a.gate128_p2_projexact (e^t on H, P2 elsewhere = the projected-only arm);
        the gap closure of a pair is g = (P2 - gate128_p2) / (P2 - diag) on its aggregated means (T6 gap_block).
        scalars t6a.ess, t6a.mass_H, t6a.mass_S, t6a.m128.
  pred  per-window predictors known before any approximation, all from the anchor row only:
        pred.ess = s36 ess (1 / sum p_a^2), pred.mass128 = s36 f0.007812.mass (anchor mass of the top N/128 keys),
        pred.sink4 = s36 sink.wa (anchor mass on sequence positions 0-3), pred.entropy = s36 anchor_entropy;
        float64 twins pred64.ess / pred64.mass128 / pred64.sink4 from the t6a path.

Inputs: q, k, v [H, N, d] in any float dtype on one device (K/V expanded per query head, as the S28 sink hands
them over); geo = dict(root32, inv32, gb32 [H,d,>=8] float32 and root64, inv64 [H,d,d] float64) on that device.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_CODE = _HERE.parents[1]
for _p in (_CODE / "round1" / "S36", _CODE / "anchor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

import allhead_analyzer as AA   # archived S36 analyser, unchanged

F64 = torch.float64
CAP_FRACS = (1 / 128, 1 / 64)
SINK = 4
T6A_ARMS = ("p2", "diag", "gate128_zero", "gate128_p2", "gate128_exactexp", "gate128_p2_projexact")
PARTS = ("s36", "t6b", "t6a")


def ftag(frac):
    return f"f{frac:.6f}"


def sym(mat):
    return (mat + mat.transpose(-1, -2)) / 2


def log_p2(x):
    return torch.log1p(x + 0.5 * x * x)             # the b4 / h2lab / t6a expression


def geometry_tensors(geoms, keys, device):
    """Stack the per-head geometry dicts (b0_sweep.load_geometry entries, float64 numpy) for the given keys."""
    g = [geoms[k] for k in keys]

    def st(field, dtype, cols=None):
        xs = [torch.as_tensor(x[field], dtype=dtype) for x in g]
        if cols is not None:
            xs = [x[:, :cols] for x in xs]
        return torch.stack(xs).to(device)
    return dict(root32=st("root", torch.float32), inv32=st("invroot", torch.float32),
                gb32=st("global_basis", torch.float32, 8), root64=st("root", F64), inv64=st("invroot", F64))


# ---------------------------------------------------------------------------------------------- t6b part
def t6b_part(q, k, scale, start, geo):
    """Batched float64 spectral path of t6b_basis (capture ratio of the restricted basis)."""
    H = q.shape[0]
    nh = start
    beta = float(scale)
    sb = math.sqrt(beta)
    # float32 anchor weights for the set, per head exactly as t6b: sa = beta * (kh @ a) (matrix-vector product)
    kh32 = k[:, :start].to(torch.float32)
    a32 = q[:, start].to(torch.float32)
    wa32 = torch.stack([torch.softmax(beta * (kh32[h] @ a32[h]), dim=0) for h in range(H)])
    del kh32
    kh64 = k[:, :start].to(F64)
    a64 = q[:, start].to(F64)
    root = geo["root64"]
    sa64 = beta * torch.einsum("hnd,hd->hn", kh64, a64)
    pa = torch.softmax(sa64, dim=1)
    kbar64 = torch.einsum("hn,hnd->hd", pa, kh64)
    kr = sb * (kh64 @ root)
    w = kr - sb * (kbar64[:, None, :] @ root)
    del kr
    jmat = sym((w * pa[:, :, None]).transpose(1, 2) @ w)
    lam, vec = AA.eigh_desc(jmat)
    top8 = lam[:, :8].sum(dim=1)
    u8 = vec[:, :, :8]
    zsq8 = ((w @ u8) ** 2).sum(dim=2)                                  # [H, nh]
    etot8 = (pa * zsq8).sum(dim=1)
    nsink = min(SINK, nh)
    S = {"t6b.history": torch.full((H,), float(nh), dtype=F64), "t6b.ess": 1.0 / (pa ** 2).sum(dim=1),
         "t6b.J_trace": torch.diagonal(jmat, dim1=1, dim2=2).sum(dim=1),
         "t6b.J_gap8_rel": (lam[:, 7] - lam[:, 8]) / lam[:, 7], "t6b.mass_S": pa[:, :nsink].sum(dim=1)}

    def cap(basis):
        return torch.diagonal(basis.transpose(1, 2) @ jmat @ basis, dim1=1, dim2=2).sum(dim=1) / top8

    for frac in CAP_FRACS:
        tag = ftag(frac)
        m = max(1, int(round(frac * nh)))
        mask = AA.topk_mask(wa32, m)                                   # float32 anchor weights (t6b / S22 / b4)
        pam = pa * mask
        jh = sym((w * pam[:, :, None]).transpose(1, 2) @ w)
        vec_h = AA.eigh_desc(jh)[1][:, :, :8]
        _, sinf, maxang = AA.angles(u8, vec_h)
        S[f"t6b.{tag}.m"] = torch.full((H,), float(m), dtype=F64)
        S[f"t6b.{tag}.M"] = pam.sum(dim=1)
        S[f"t6b.{tag}.r8.cap"] = cap(vec_h)
        S[f"t6b.{tag}.r8.E"] = (pam * zsq8).sum(dim=1) / etot8
        S[f"t6b.{tag}.r8.maxang"] = maxang
        S[f"t6b.{tag}.r8.sinF"] = sinf
        del jh, pam
    return S


# ---------------------------------------------------------------------------------------------- t6a part
def t6a_part(q, k, v, scale, start, length, geo):
    """Batched float64 t6a arms p2, diag, gate128_{zero,p2,exactexp}, gate128_p2_projexact (e3_kernels lines)."""
    stop = start + length
    q64 = q[:, start:stop].to(F64)
    kh, vh = k[:, :start].to(F64), v[:, :start].to(F64)
    kc, vc = k[:, start:stop].to(F64), v[:, start:stop].to(F64)
    H, nh, d = kh.shape
    dev = kh.device
    lh = scale * q64 @ kh.transpose(1, 2)
    lc = scale * q64 @ kc.transpose(1, 2)
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=dev))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    vall = torch.cat([vh, vc], dim=1)
    ref, _ = AA.softmax_output(lh, lc, vall)
    vmax = torch.cummax(torch.linalg.norm(v[:, :stop].to(F64), dim=2), dim=1).values[:, start:stop]
    denom = torch.clamp(vmax, min=1e-30)

    def err(out):
        return (torch.linalg.norm(out - ref, dim=2) / denom).mean(dim=1)

    a = q64[:, 0]
    sa = scale * (kh @ a[:, :, None])[:, :, 0]
    wa = torch.softmax(sa, dim=1)
    kbar = (wa[:, None, :] @ kh)[:, 0]
    kc_ = kh - kbar[:, None, :]
    root, invroot = geo["root64"], geo["inv64"]
    vt = math.sqrt(scale) * kc_ @ root
    dq = q64 - a[:, None, :]
    ut = math.sqrt(scale) * dq @ invroot
    base = sa[:, None, :] + scale * (dq @ kbar[:, :, None])
    ck = (kc_ * wa[:, :, None]).transpose(1, 2) @ kc_
    joint = sym(scale ** 2 * root @ ck @ root)
    evals, evecs = torch.linalg.eigh(joint)
    order = torch.argsort(evals, dim=-1, descending=True)
    b8 = torch.gather(evecs, -1, order[:, None, :].expand_as(evecs))[:, :, :8]
    t = (ut @ b8) @ (vt @ b8).transpose(1, 2)                         # [H, L, nh]
    del vt, ut, kc_, ck
    lp2 = log_p2(t)
    m128 = max(1, int(round(nh / 128)))
    mask = AA.topk_mask(wa, m128)[:, None, :]                          # float64 anchor weights (t6a)
    E = {}
    E["t6a.diag"] = err(AA.softmax_output(base + t, lc, vall)[0])
    E["t6a.p2"] = err(AA.softmax_output(base + lp2, lc, vall)[0])
    E["t6a.gate128_zero"] = err(AA.softmax_output(torch.where(mask, lh, base), lc, vall)[0])
    E["t6a.gate128_p2"] = err(AA.softmax_output(torch.where(mask, lh, base + lp2), lc, vall)[0])
    E["t6a.gate128_exactexp"] = err(AA.softmax_output(torch.where(mask, lh, base + t), lc, vall)[0])
    E["t6a.gate128_p2_projexact"] = err(AA.softmax_output(torch.where(mask, base + t, base + lp2), lc, vall)[0])
    nsink = min(SINK, nh)
    S = {"t6a.ess": 1.0 / (wa ** 2).sum(dim=1), "t6a.mass_H": (wa * mask[:, 0]).sum(dim=1),
         "t6a.mass_S": wa[:, :nsink].sum(dim=1), "t6a.m128": torch.full((H,), float(m128), dtype=F64)}
    return E, S


# ---------------------------------------------------------------------------------------------- driver call
def analyze_batch_ext(q, k, v, scale, start, length, geo, kv_ids=None, parts=PARTS):
    """One window, H heads.  Returns dict(err_mean={name: [H]}, scalars={name: [H] or [H,8]}, pred={name: [H]})
    as float64 CPU tensors; err_mean/scalars carry the S36 keys plus the t6a./t6b. keys."""
    out = dict(err_mean={}, scalars={}, pred={})
    if "s36" in parts:
        q32, k32, v32 = (x.to(torch.float32) for x in (q, k, v))
        res = AA.analyze_batch(q32, k32, v32, scale, start, length, geo["root32"], geo["inv32"], geo["gb32"],
                               kv_ids=kv_ids, extras=True)
        del q32, k32, v32
        out["err_mean"].update(res["err_mean"])
        out["scalars"].update(res["scalars"])
        sc = res["scalars"]
        out["pred"].update({"pred.ess": sc["ess"], "pred.mass128": sc["f0.007812.mass"], "pred.sink4": sc["sink.wa"],
                            "pred.entropy": sc["anchor_entropy"]})
    if "t6b" in parts:
        out["scalars"].update({n: x.detach().cpu() for n, x in t6b_part(q, k, scale, start, geo).items()})
    if "t6a" in parts:
        e, s = t6a_part(q, k, v, scale, start, length, geo)
        out["err_mean"].update({n: x.detach().cpu() for n, x in e.items()})
        out["scalars"].update({n: x.detach().cpu() for n, x in s.items()})
        out["pred"].update({"pred64.ess": out["scalars"]["t6a.ess"], "pred64.mass128": out["scalars"]["t6a.mass_H"],
                            "pred64.sink4": out["scalars"]["t6a.mass_S"]})
    return out


def unpack(res, i):
    """Values of head i as plain floats / lists (JSON rows)."""
    row = dict(err_mean={n: float(x[i]) for n, x in res["err_mean"].items()}, scalars={},
               pred={n: float(x[i]) for n, x in res["pred"].items()})
    for n, x in res["scalars"].items():
        row["scalars"][n] = [float(y) for y in x[i]] if x.ndim == 2 else float(x[i])
    return row
