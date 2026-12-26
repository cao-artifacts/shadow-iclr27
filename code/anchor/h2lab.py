"""claude.private H2 lab：在捕获的 Q/K/V 上独立重建 H2 的分解，并测试改进的实现。

与主战役 code/structure_h2.py 没有导入关系；数学口径尽量一致：
- 窗口 = 原序列上连续 32 个 query；历史 = 窗口开始以前的全部 key；窗口内因果块精算。
- anchor = 窗口第一 query；历史按 exp(β q_a·k) 倾斜；白化矩阵来自主战役 train 冻结几何。
- 误差 = ||近似输出 − dense 输出|| / (该行合法前缀的 max ||v||)。
所有张量默认 float32 在 GPU 上算；可选 float64。
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

RANKS = (1, 2, 4, 8, 16)
GATE_FRACTIONS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
GATE_RULES = ("anchor_mass", "proj_norm", "oracle_mass", "oracle_logit_err", "query_own_topk")


def window_spec(n):
    """与主战役 structure_campaign_common.positions 的两个 32-query 窗口一致。"""
    return [("quarter", (n // 4 // 32) * 32, 32), ("late", (n // 32 - 1) * 32, 32)]


def load_capture(path, head_index, device, dtype=torch.float32):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    q = obj["Q"][head_index].to(device=device, dtype=dtype)
    k = obj["K"][head_index].to(device=device, dtype=dtype)
    v = obj["V"][head_index].to(device=device, dtype=dtype)
    meta = dict(seq_id=obj["seq_id"], layer=int(obj["layer"]), model_family=obj["model_family"],
                original_head_id=int(obj["original_head_ids"][head_index]),
                input_tokens=int(obj["input_tokens"]), head_dim=int(obj["head_dim"]))
    return q, k, v, float(obj["scale"]), meta


def random_basis(dim, identity, seed=20260910):
    suffix = int(hashlib.sha256(identity.encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng((seed + suffix) % 2**63)
    qm, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return qm


def softmax_output(lh, lc, vh, vc):
    """历史 logits (m,Nh) 与当前因果块 logits (m,m，非法处 -inf) 合并做 softmax。返回输出与 p。"""
    logits = torch.cat([lh, lc], dim=1)
    m = logits.max(dim=1, keepdim=True).values
    p = torch.exp(logits - m)
    z = p.sum(dim=1, keepdim=True)
    out = (p @ torch.cat([vh, vc], dim=0)) / z
    return out, p / z


def topk_mask(score, m):
    """按分数取前 m 个历史 key 的布尔掩码；score 可为 (Nh,) 共享或 (m_q, Nh) 逐 query。"""
    mask = torch.zeros_like(score, dtype=torch.bool)
    m = min(m, score.shape[-1])
    if m > 0:
        idx = torch.topk(score, k=m, dim=-1).indices
        mask.scatter_(-1, idx, True)
    return mask


def analyze_window(q, k, v, scale, start, length, geom, identity, ranks=RANKS,
                   gate_fractions=GATE_FRACTIONS, gate_rules=GATE_RULES):
    """返回 errors（候选名 → (length,) numpy 误差）与 scalars/vectors 诊断。"""
    device, dtype = q.device, q.dtype
    stop = start + length
    qw, kh, vh, kc, vc = q[start:stop], k[:start], v[:start], k[start:stop], v[start:stop]
    nh, d = kh.shape
    # dense 参照
    lh = scale * qw @ kh.T
    lc = scale * qw @ kc.T
    legal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))
    lc = torch.where(legal, lc, torch.full_like(lc, float("-inf")))
    ref, p_ref = softmax_output(lh, lc, vh, vc)
    vnorm = torch.linalg.norm(v[:stop], dim=1)
    vmax = torch.cummax(vnorm, dim=0).values[start:stop]
    denom = torch.clamp(vmax, min=1e-30)

    def err(out):
        return (torch.linalg.norm(out - ref, dim=1) / denom).double().cpu().numpy()

    # anchor 分解
    a = qw[0]
    sa = scale * (kh @ a)
    wa = torch.softmax(sa, dim=0)
    kbar = wa @ kh
    kc_ = kh - kbar
    ck = (kc_ * wa[:, None]).T @ kc_
    root = torch.as_tensor(geom["root"], device=device, dtype=dtype)
    invroot = torch.as_tensor(geom["invroot"], device=device, dtype=dtype)
    vt = math.sqrt(scale) * kc_ @ root
    ut = math.sqrt(scale) * (qw - a) @ invroot
    base = sa[None, :] + scale * ((qw - a) @ kbar)[:, None]
    inter = ut @ vt.T
    identity_gap = float((lh - base - inter).abs().max())
    joint = scale**2 * root @ ck @ root
    joint = (joint + joint.T) / 2
    evals, evecs = torch.linalg.eigh(joint.double())
    order = torch.argsort(evals, descending=True)
    local_basis = evecs[:, order].to(dtype)
    local_spectrum = torch.clamp(evals[order], min=0).cpu().numpy()
    bases = {
        "local": local_basis,
        "global": torch.as_tensor(geom["global_basis"], device=device, dtype=dtype),
        "random": torch.as_tensor(random_basis(d, identity), device=device, dtype=dtype),
    }
    errors, scalars, vectors = {}, {}, {}
    scalars.update(history=nh, identity_gap=identity_gap, ess=float(1 / (wa**2).sum()),
                   anchor_entropy=float(-(wa * torch.log(wa.clamp_min(1e-300))).sum()),
                   joint_trace=float(local_spectrum.sum()),
                   ref_mass_history=float(p_ref[:, :nh].sum(dim=1).mean()))
    vectors["local_spectrum_top32"] = local_spectrum[:32]
    vectors["query_whitened_norm"] = torch.linalg.norm(ut, dim=1).double().cpu().numpy()
    vectors["ref_history_mass"] = p_ref[:, :nh].sum(dim=1).double().cpu().numpy()
    # r=0：只用 anchor 倾斜（无方向）
    out0, _ = softmax_output(base, lc, vh, vc)
    errors["anchor_only.r0"] = err(out0)
    approx_for_gate = {"anchor_only": base}
    z_local8 = None
    for name, basis in bases.items():
        for r in ranks:
            if r > d:
                continue
            b = basis[:, :r]
            z = vt @ b
            c = ut @ b
            t = c @ z.T
            key = f"{name}.r{r}"
            out_e, _ = softmax_output(base + t, lc, vh, vc)
            errors[key + ".exactexp"] = err(out_e)
            p2 = torch.log1p(t + 0.5 * t * t)
            out_p2, _ = softmax_output(base + p2, lc, vh, vc)
            errors[key + ".p2"] = err(out_p2)
            p4 = 2 * torch.log1p(0.5 * t + 0.125 * t * t)
            out_p4, _ = softmax_output(base + p4, lc, vh, vc)
            errors[key + ".p4"] = err(out_p4)
            # 结构量（质量加权，不含真实输出）
            resid = inter - t
            vectors[key + ".c_norm"] = torch.linalg.norm(c, dim=1).double().cpu().numpy()
            vectors[key + ".t_absmax"] = t.abs().max(dim=1).values.double().cpu().numpy()
            vectors[key + ".t_wa_m2"] = ((t * t) * wa[None, :]).sum(dim=1).double().cpu().numpy()
            vectors[key + ".resid_wa_m2"] = ((resid * resid) * wa[None, :]).sum(dim=1).double().cpu().numpy()
            vectors[key + ".resid_absmax"] = resid.abs().max(dim=1).values.double().cpu().numpy()
            if name == "local" and r == 8:
                z_local8, t_local8, p2_local8 = z, t, p2
                approx_for_gate["local8_p2"] = base + p2
                approx_for_gate["local8_exactexp"] = base + t
                scalars["local8_znorm_wa_m2"] = float((wa * (z * z).sum(dim=1)).sum())
                zq = torch.quantile(torch.linalg.norm(z, dim=1).double(), torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float64, device=device))
                vectors["local8_znorm_quantiles"] = zq.cpu().numpy()
    # 尾部门控混合：H 内精算，H 外用近似
    znorm = torch.linalg.norm(z_local8, dim=1)
    pmax_hist = p_ref[:, :nh].max(dim=0).values
    logit_err_p2 = (lh - approx_for_gate["local8_p2"]).abs().max(dim=0).values
    # 直接丢弃（经典 top-k，其余 key 不计）作为最低基线
    approx_for_gate["drop"] = torch.full_like(lh, float("-inf"))
    rule_scores = {"anchor_mass": wa, "proj_norm": znorm, "oracle_mass": pmax_hist,
                   "oracle_logit_err": logit_err_p2, "query_own_topk": lh}
    for rule in gate_rules:
        score = rule_scores[rule]
        for frac in gate_fractions:
            m = max(1, int(round(frac * nh)))
            mask = topk_mask(score, m)
            mask2 = mask if mask.dim() == 2 else mask[None, :]
            outside_mass = (p_ref[:, :nh] * (~mask2)).sum(dim=1)
            gk = f"gate.{rule}.f{frac:.6f}"
            scalars[gk + ".m"] = m
            vectors[gk + ".outside_mass"] = outside_mass.double().cpu().numpy()
            for aname, alog in approx_for_gate.items():
                mixed = torch.where(mask2, lh, alog)
                out_m, _ = softmax_output(mixed, lc, vh, vc)
                errors[f"{gk}.{aname}"] = err(out_m)
    return dict(errors=errors, scalars=scalars, vectors=vectors)
