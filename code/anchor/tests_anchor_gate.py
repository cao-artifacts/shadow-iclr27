"""anchor_gate 的 CPU 正确性测试：批量实现 vs 逐块循环参考实现，以及成本账与选择器。

运行：OMP_NUM_THREADS=2 python3 claude.private/code/tests_anchor_gate.py
参考实现 ref_gate_layer 按 anchor_gate 文档头的定义显式逐块写，不复用被测代码的任何中间量。
"""
from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchor_gate as ag                                    # noqa: E402

torch.manual_seed(20260910)
OK = []


def check(name, cond, extra=""):
    OK.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + extra) if extra else ""))


# ----------------------------------------------------------------------------- 参考实现
def exact_head(q, k, v, scale):
    """[N,d] 单头精确因果注意力（fp32）。"""
    N = q.shape[0]
    S = (q @ k.T) * scale
    S = S.masked_fill(torch.arange(N)[None, :] > torch.arange(N)[:, None], float("-inf"))
    return torch.softmax(S, dim=-1) @ v


def ref_gate_layer(q, k, v, scale, block, selector, level, remainder, predictor=None):
    """逐 (head, block) 循环的参考实现。返回 (out [Hq,N,d], cost_pairs, frac_hist, m_list)。"""
    Hq, N, d = q.shape
    out = torch.zeros(Hq, N, d)
    nb_full = N // block
    tail_len = N - nb_full * block
    summary = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    cost = 0.0
    hist = {f"{f:.6f}": 0 for f in ag.FRACS}
    hist["dense"] = 0
    m_list = []
    for h in range(Hq):
        # 起点 0 的块
        L0 = min(block, N)
        out[h, :L0] = exact_head(q[h, :L0], k[h, :L0], v[h, :L0], scale)
        cost += L0 * (L0 + 1) / 2.0
        hist["dense"] += 1
        # 末尾不足 block 的块
        if tail_len > 0:
            s = nb_full * block
            S = (q[h, s:] @ k[h, :N].T) * scale
            rows = torch.arange(tail_len)[:, None] + s
            S = S.masked_fill(torch.arange(N)[None, :] > rows, float("-inf"))
            out[h, s:] = torch.softmax(S, dim=-1) @ v[h]
            cost += tail_len * s + tail_len * (tail_len + 1) / 2.0
            hist["dense"] += 1
        for b in range(1, nb_full):
            s = b * block
            qb, kb, vb = q[h, s:s + block], k[h, s:s + block], v[h, s:s + block]
            kh, vh = k[h, :s], v[h, :s]
            qa = qb[0]
            sa = scale * (kh @ qa)
            pa = torch.softmax(sa, dim=0)
            lse = torch.logsumexp(sa, dim=0)
            kbar = pa @ kh
            vmax = float(torch.linalg.norm(v[h, :s + 1], dim=1).max())
            order = torch.argsort(pa, descending=True)

            def stats_for(m):
                Hidx = order[:m]
                mask = torch.zeros(s, dtype=torch.bool)
                mask[Hidx] = True
                T = float(pa[~mask].sum()) if m < s else 0.0
                if T <= 0:
                    return Hidx, mask, 0.0, torch.zeros(d), torch.zeros(d), 0.0
                po = pa * (~mask)
                mu = (po @ vh) / T
                ko = (po @ kh) / T
                disp = float(torch.sqrt(((po * ((vh - mu) ** 2).sum(1)).sum() / T).clamp_min(0))) / vmax
                return Hidx, mask, T, mu, ko, disp

            # 选择器
            chosen, m, fi = None, None, None
            if selector == "fixed":
                m = min(max(1, round(level * s)), s)
                fi = ag.FRACS.index(level) if level in ag.FRACS else 0
                chosen = "gate"
            else:
                for j, f in enumerate(ag.FRACS):
                    mj = min(max(1, round(f * s)), s)
                    _, _, T, mu, ko, disp = stats_for(mj)
                    if selector == "tail":
                        good = T <= level
                    else:
                        amp = scale * ((qb - qa) @ (ko - kbar)) if T > 0 else torch.zeros(block)
                        fmap = {"log_n": math.log(s), "log_ess": -math.log(float((pa * pa).sum())),
                                "entropy": float(-(pa * torch.log(pa.clamp_min(1e-30))).sum()),
                                "log_tail": math.log(T + 1e-9), "disp": disp,
                                "amp_lin_mean": float(amp.mean()), "amp_lin_max": float(amp.max()),
                                "log_frac": math.log(f)}
                        pv = float(predictor["coef"][0])
                        for ci, nm in enumerate(predictor["feature_names"]):
                            pv += float(predictor["coef"][1 + ci]) * (fmap[nm] - predictor["mean"][ci]) / predictor["sd"][ci]
                        good = pv + predictor.get("margin", 0.0) <= math.log(level + 1e-4)
                    if good:
                        chosen, m, fi = "gate", mj, j
                        break
                if chosen is None:
                    chosen, m, fi = "dense", s, None
            Hidx, mask, T, mu, ko, disp = stats_for(m)
            m_list.append(m)
            if chosen == "dense":
                hist["dense"] += 1
                cost += block * s + block * (block + 1) / 2.0
            else:
                hist[f"{ag.FRACS[fi]:.6f}"] += 1
                cost += s * (1.0 + summary) + block * m + block * (block + 1) / 2.0
            # 输出
            logits, vals = [], []
            lH = scale * (qb @ kh[Hidx].T)                     # [block, m]
            logits.append(lH)
            vals.append(vh[Hidx])
            lC = scale * (qb @ kb.T)
            lC = lC.masked_fill(torch.arange(block)[None, :] > torch.arange(block)[:, None], float("-inf"))
            logits.append(lC)
            vals.append(vb)
            if remainder == "mean":
                c_i = scale * ((qb - qa) @ kbar)
                logS0 = (lse + math.log(T)) if T > 0 else float("-inf")
                logits.append((logS0 + c_i)[:, None])
                vals.append(mu[None, :])
            LG = torch.cat(logits, dim=1)
            VL = torch.cat(vals, dim=0)
            LG = LG - LG.max(dim=1, keepdim=True).values
            w = torch.exp(LG)
            out[h, s:s + block] = (w @ VL) / w.sum(dim=1, keepdim=True)
    return out, cost, hist, m_list


# ----------------------------------------------------------------------------- 固件
Hq, Hkv, N, D, BLK = 4, 2, 200, 16, 32
rep = Hq // Hkv
SCALE = D ** -0.5
q = torch.randn(Hq, N, D)
k1 = torch.randn(Hkv, N, D)
v1 = torch.randn(Hkv, N, D)
k = k1.repeat_interleave(rep, dim=0)
v = v1.repeat_interleave(rep, dim=0)


def cfg(**kw):
    c = dict(ag.CONFIG)
    c.update(block=BLK, log_reference=False, head_chunk=None, elem_budget=4.0e7)
    c.update(kw)
    return c


# ----------------------------------------------------------------------------- 1 批量 vs 参考
for sel, lev, rem in [("fixed", 1 / 16, "mean"), ("fixed", 1 / 16, "drop"),
                      ("fixed", 1 / 128, "mean"), ("tail", 0.05, "mean"),
                      ("tail", 0.5, "mean")]:
    out, st = ag.gate_layer(q, k, v, SCALE, cfg(selector=sel, level=lev, remainder=rem))
    ro, rc, rh, _ = ref_gate_layer(q, k, v, SCALE, BLK, sel, lev, rem)
    check(f"batched==loop {sel} {lev} {rem}", torch.allclose(out, ro, atol=1e-5, rtol=1e-5),
          f"maxdiff={float((out - ro).abs().max()):.2e}")
    check(f"cost {sel} {lev} {rem}", abs(st["cost_pairs"] - rc) < 1e-6,
          f"{st['cost_pairs']} vs {rc}")
    check(f"frac_hist {sel} {lev} {rem}", st["frac_hist"] == rh, f"{st['frac_hist']} vs {rh}")

# 2 mean 与 drop 不同
o_mean, _ = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16, remainder="mean"))
o_drop, _ = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16, remainder="drop"))
check("mean != drop", float((o_mean - o_drop).abs().max()) > 1e-3,
      f"maxdiff={float((o_mean - o_drop).abs().max()):.3e}")

# 3 m >= s_b 时等于精确注意力
ex = torch.stack([exact_head(q[h], k[h], v[h], SCALE) for h in range(Hq)])
for rem in ("mean", "drop"):
    o1, s1 = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1.0, remainder=rem))
    check(f"frac=1 == exact ({rem})", torch.allclose(o1, ex, atol=1e-5, rtol=1e-5),
          f"maxdiff={float((o1 - ex).abs().max()):.2e}")

# 4 dense 回退桶等于精确（τ 取不可能达到的负值 → 全部 dense）
o2, s2 = ag.gate_layer(q, k, v, SCALE, cfg(selector="tail", level=-1.0))
check("all-dense == exact", torch.allclose(o2, ex, atol=1e-5, rtol=1e-5),
      f"maxdiff={float((o2 - ex).abs().max()):.2e}")
check("all-dense cost == exact_pairs", abs(s2["cost_pairs"] - s2["exact_pairs"]) < 1e-6,
      f"{s2['cost_pairs']} vs {s2['exact_pairs']}")
check("all-dense fallback_frac==1", s2["fallback_frac"] == 1.0)
check("exact_pairs == Hq*N(N+1)/2", abs(s2["exact_pairs"] - Hq * N * (N + 1) / 2) < 1e-6)

# 5 末尾不足 32 的块正确（N=200 → 尾块 8 行）：门控输出在尾块与精确一致
o3, _ = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16))
tail_s = (N // BLK) * BLK
check("tail block exact", torch.allclose(o3[:, tail_s:], ex[:, tail_s:], atol=1e-5, rtol=1e-5),
      f"rows {tail_s}..{N}")
check("block0 exact", torch.allclose(o3[:, :BLK], ex[:, :BLK], atol=1e-5, rtol=1e-5))

# 6 head 分组不改变结果
o4, _ = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16, head_chunk=1))
check("head_chunk invariance", torch.allclose(o3, o4, atol=1e-6, rtol=1e-6))
o5, _ = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16, elem_budget=2000))
check("small elem_budget invariance", torch.allclose(o3, o5, atol=1e-6, rtol=1e-6))

# 7 GQA 映射：走完整 HF 接口，frac=1 时应等于逐头精确（head h 用 kv head h//rep）
class FakeModule:
    layer_idx = 3
    is_causal = True


ag.CONFIG.update(mode="cut", block=BLK, selector="fixed", level=1.0, remainder="mean",
                 log=[], prefill_layers=[], decode_layers=[], log_reference=False,
                 head_chunk=None, elem_budget=4.0e7, predictor=None)
qb16 = q.to(torch.bfloat16).unsqueeze(0)
o6, none6 = ag.anchor_gate_attention(FakeModule(), qb16, k1.to(torch.bfloat16).unsqueeze(0),
                                     v1.to(torch.bfloat16).unsqueeze(0), None, scaling=SCALE)
ex_gqa = torch.stack([exact_head(qb16[0, h].float(), k1[h // rep], v1[h // rep], SCALE)
                      for h in range(Hq)])
check("GQA shape/dtype", tuple(o6.shape) == (1, N, Hq, D) and o6.dtype == torch.bfloat16
      and none6 is None, str(tuple(o6.shape)))
check("GQA mapping == exact", float((o6[0].permute(1, 0, 2).float() - ex_gqa).abs().max()) < 3e-2,
      f"maxdiff={float((o6[0].permute(1, 0, 2).float() - ex_gqa).abs().max()):.2e} (bf16 交付)")
check("interface logs layer", len(ag.CONFIG["log"]) == 1 and ag.CONFIG["log"][0]["layer"] == 3
      and ag.CONFIG["prefill_layers"] == [3])
# 掩码校验：非因果掩码必须拒绝
bad = torch.zeros(1, 1, N, N)
try:
    ag.anchor_gate_attention(FakeModule(), qb16, k1.to(torch.bfloat16).unsqueeze(0),
                             v1.to(torch.bfloat16).unsqueeze(0), bad, scaling=SCALE)
    check("reject non-causal mask", False)
except ValueError:
    check("reject non-causal mask", True)
good = torch.zeros(1, 1, N, N).masked_fill(
    torch.arange(N)[None, :] > torch.arange(N)[:, None], float("-inf"))
o7, _ = ag.anchor_gate_attention(FakeModule(), qb16, k1.to(torch.bfloat16).unsqueeze(0),
                                 v1.to(torch.bfloat16).unsqueeze(0), good, scaling=SCALE)
check("accept full causal mask", torch.equal(o7, o6))
ag.CONFIG.update(mode="sdpa", log=[], prefill_layers=[], decode_layers=[])

# 8 成本账逐项求和
lev = 1 / 16
o8, s8 = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=lev, remainder="mean"))
nb_full = N // BLK
man = Hq * (BLK * (BLK + 1) / 2.0)                                   # 起点 0 的块
tl = N - nb_full * BLK
man += Hq * (tl * (nb_full * BLK) + tl * (tl + 1) / 2.0)             # 尾块
for b in range(1, nb_full):
    s = b * BLK
    m = min(max(1, round(lev * s)), s)
    man += Hq * (s + s * (D + 1) / (2.0 * D) + BLK * m + BLK * (BLK + 1) / 2.0)
check("cost bookkeeping term-by-term", abs(s8["cost_pairs"] - man) < 1e-6,
      f"{s8['cost_pairs']} vs {man}")
check("cost_frac", abs(s8["cost_frac"] - float(f"{man / s8['exact_pairs']:.5g}")) < 1e-9)
check("drop 摘要不计费", abs(ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=lev,
      remainder="drop"))[1]["cost_pairs"]
      - (man - Hq * sum(b * BLK * (D + 1) / (2.0 * D) for b in range(1, nb_full)))) < 1e-6)

# 9 pred 选择器：手写预测器只让 log_frac 起作用，且预测误差随 frac 变小而增大
#    pred = -5 - log(frac)；选中条件 pred <= log(ε+1e-4) ⇔ frac >= e^-5/(ε+1e-4)
PRED = {"feature_names": ["log_frac"], "mean": [0.0], "sd": [1.0], "coef": [-5.0, -1.0],
        "margin": 0.0}
for eps, want in [(1 / 32, "0.250000"), (1 / 8, "0.062500"), (1 / 4, "0.031250")]:
    o9, s9 = ag.gate_layer(q, k, v, SCALE, cfg(selector="pred", level=eps, predictor=PRED))
    ro9, rc9, rh9, _ = ref_gate_layer(q, k, v, SCALE, BLK, "pred", eps, "mean", PRED)
    n_gate = Hq * (nb_full - 1)
    check(f"pred bucket eps={eps:.4g}", s9["frac_hist"][want] == n_gate,
          f"hist={ {a: c for a, c in s9['frac_hist'].items() if c} }")
    check(f"pred batched==loop eps={eps:.4g}", torch.allclose(o9, ro9, atol=1e-5, rtol=1e-5))
    check(f"pred cost eps={eps:.4g}", abs(s9["cost_pairs"] - rc9) < 1e-6)
# ε 太严（网格里没有 frac 能达标）→ 全部 dense
o10a, s10a = ag.gate_layer(q, k, v, SCALE, cfg(selector="pred", level=1 / 128, predictor=PRED))
check("pred strict eps -> all dense", torch.allclose(o10a, ex, atol=1e-5, rtol=1e-5)
      and s10a["fallback_frac"] == 1.0, f"hist={ {a: c for a, c in s10a['frac_hist'].items() if c} }")
# margin 足够大 → 全部 dense
o10, s10 = ag.gate_layer(q, k, v, SCALE, cfg(selector="pred", level=1 / 32,
                         predictor=dict(PRED, margin=100.0)))
check("pred margin -> all dense", torch.allclose(o10, ex, atol=1e-5, rtol=1e-5)
      and s10["fallback_frac"] == 1.0)
# 用真实特征（尾质量、ESS、离散度、放大量）也要与参考一致；两组系数分别产生
# "多个 frac 桶混合" 与 "门控 + dense 回退混合"，覆盖桶内 m 不等与回退路径。
for c0 in (-5.0, -3.0):
    PRED2 = {"feature_names": ["log_tail", "log_ess", "disp", "amp_lin_max", "log_frac"],
             "mean": [-1.0, 3.0, 0.5, 0.0, -3.0], "sd": [1.0, 1.0, 0.3, 1.0, 1.0],
             "coef": [c0, 0.5, 0.2, 0.3, 0.1, -0.6], "margin": 0.05}
    o11, s11 = ag.gate_layer(q, k, v, SCALE, cfg(selector="pred", level=0.03, predictor=PRED2))
    ro11, rc11, rh11, _ = ref_gate_layer(q, k, v, SCALE, BLK, "pred", 0.03, "mean", PRED2)
    nz = {a: c for a, c in s11["frac_hist"].items() if c}
    gated = sum(c for a, c in nz.items() if a != "dense")
    # c0=-5 应把块分到多个 frac 桶；c0=-3 应同时出现门控块与真正的 dense 回退。
    want = (len(nz) >= 3) if c0 == -5.0 else (gated > 0 and s11["frac_hist"]["dense"] > 2 * Hq)
    check(f"pred(real features) 非平凡分桶 c0={c0}", want, str(nz))
    check(f"pred(real features) batched==loop c0={c0}",
          torch.allclose(o11, ro11, atol=1e-5, rtol=1e-5),
          f"maxdiff={float((o11 - ro11).abs().max()):.2e}")
    check(f"pred(real features) frac_hist c0={c0}", s11["frac_hist"] == rh11,
          f"{nz} vs { {a: c for a, c in rh11.items() if c} }")
    check(f"pred(real features) cost c0={c0}", abs(s11["cost_pairs"] - rc11) < 1e-6,
          f"{s11['cost_pairs']} vs {rc11}")

# 10 tail 选择器阈值单调：τ 越大，成本、dense 块数与（有门控时的）平均 m 不增
costs, ms, dn = [], [], []
for tau in (1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 0.9):
    _, s = ag.gate_layer(q, k, v, SCALE, cfg(selector="tail", level=tau))
    costs.append(s["cost_pairs"])
    dn.append(s["frac_hist"]["dense"])
    if s["frac_hist"]["dense"] < Hq * (nb_full - 1) + 2 * Hq:      # 至少有一个块被门控
        ms.append(s["m_mean"])
check("tail cost monotone", all(costs[i + 1] <= costs[i] + 1e-9 for i in range(len(costs) - 1)),
      str([round(c) for c in costs]))
check("tail dense-count monotone", all(dn[i + 1] <= dn[i] for i in range(len(dn) - 1)), str(dn))
check("tail m_mean monotone (gated only)",
      len(ms) >= 2 and all(ms[i + 1] <= ms[i] + 1e-9 for i in range(len(ms) - 1)), str(ms))

# 11 参照统计（eps_del / verify_rel）能算出来且有限
_, s12 = ag.gate_layer(q, k, v, SCALE, cfg(selector="fixed", level=1 / 16, log_reference=True,
                                           deliver_dtype=torch.bfloat16))
check("eps_del per head", len(s12["eps_del"]) == Hq and all(math.isfinite(x) for x in s12["eps_del"]),
      str(s12["eps_del"]))
check("verify_rel finite & small", math.isfinite(s12["verify_rel"]) and s12["verify_rel"] < 0.05,
      f"verify_rel={s12['verify_rel']}")

print(f"\n{sum(OK)}/{len(OK)} passed")
_MAIN_OK = all(OK)


def _multi_anchor_tests():
    """多 anchor：K=1 与默认一致；m ≥ s_b 时精确；4 anchor 并集在含 needle 的合成块上误差更低；成本按 K 行计。"""
    import copy
    import numpy as np
    import torch
    import anchor_gate as g
    torch.manual_seed(3)
    Hq, N, d, block = 2, 200, 16, 32
    q = torch.randn(Hq, N, d) * 0.4
    k = torch.randn(Hq, N, d) * 0.5
    v = torch.randn(Hq, N, d)
    scale = d ** -0.5
    base = dict(g.CONFIG); base.update(block=block, selector="fixed", level=1 / 8, remainder="mean", log_reference=True, predictor=None)
    c1 = dict(base); c1["anchors"] = [0]
    c0 = dict(base); c0.pop("anchors", None)
    o1, s1 = g.gate_layer(q, k, v, scale, c1)
    o0, s0 = g.gate_layer(q, k, v, scale, c0)
    assert torch.allclose(o1, o0, atol=1e-6) and abs(s1["cost_pairs"] - s0["cost_pairs"]) < 1e-6, "K=1 应与默认一致"
    c4 = dict(base); c4["anchors"] = [0, 10, 21, 31]
    o4, s4 = g.gate_layer(q, k, v, scale, c4)
    assert s4["cost_pairs"] > s1["cost_pairs"], "4 anchor 成本应更高（多 3 行）"
    cx = dict(c4); cx["level"] = 1.0
    ox, sx = g.gate_layer(q, k, v, scale, cx)
    ref = torch.nn.functional.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True).squeeze(0)
    assert torch.allclose(ox, ref, atol=1e-4), "m ≥ s_b 时应精确"
    # 合成 needle：块尾 query 强烈指向一个块首 anchor 不关注的 key
    q2 = q.clone(); k2 = k.clone()
    needle = 5
    k2[:, needle] = torch.randn(Hq, d) * 0.5
    q2[:, 96 + 31] = k2[:, needle] * 6.0          # 第 3 个完整块（起点 96）的最后一个 query 指向 needle
    c4["report_rows"] = (96 + 31, 96 + 32); c1["report_rows"] = (96 + 31, 96 + 32)
    _, s4n = g.gate_layer(q2, k2, v, scale, c4)
    _, s1n = g.gate_layer(q2, k2, v, scale, c1)
    assert np.mean(s4n["rel_report"]) < np.mean(s1n["rel_report"]), (s4n["rel_report"], s1n["rel_report"])
    print("PASS multi-anchor: K=1==default, cost, exact at m>=s_b, needle row rel", np.mean(s4n["rel_report"]), "<", np.mean(s1n["rel_report"]))


if __name__ == "__main__":
    _multi_anchor_tests()
    sys.exit(0 if _MAIN_OK else 1)
