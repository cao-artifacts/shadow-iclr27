"""全模型工作点测量：在线稀疏族 oracle-top-k，不等同于异质 DP 全前沿。

通过 HF AttentionInterface 与 AttentionMaskInterface 接入原生 Llama/Qwen3：
每层用当前（可能已扰动的）Q/K/V 选择每头 top-k，近似输出经 W_O、残差继续
传到后层。压缩 prefill 产生自己的 KV cache；后续逐 token 使用原生精确 SDPA。
只支持 batch=1、无 padding/滑窗的完整因果 prefill，未知掩码直接拒绝。

主臂 exact 与 ε={1,3,5,10}%，eps0 是独立 fp32 dense 数值控制；候选依据每头
逐行相对 L2 均值及实际 dtype 舍入后的交付误差达标，否则 dense 回退。误差
以同一当前状态下的精确注意力为参照，不是相对未扰动模型的全局误差证书。
报告行误差尾部、W_O 后失真和相对层入口残差流的比例。保留键对成本不包含
oracle 搜索成本，绝不能解释成实测加速或已部署稀疏 kernel。

fulldepth_workloads 负责可信合成任务与输入清单；fulldepth_stats 负责配对
bootstrap 描述区间及保守同时界的非劣性判断。3 个百分点边界、最小样本量与
基线 instrumentation floor 是本次新冻结的方案，不伪称历史预注册。只有完整
冻结样本集合、有效精确基线、数值与结构门禁全部通过，统计才可给出工作点。

build 构建输入；eval 校验并冻结 plan.json（源码、token、元数据、统计协议
SHA256），默认最多运行 1 个单位；--plan-only 不加载模型；--seq-ids 冻结小样本
计划，--max-units 限制执行量。所有 worker 必须 O_EXCL 原子领取，禁止
--ignore-claims；旧 claim 只允许后续独立恢复工具确认作业已死后处置。
预算在领取前预留单元耗时与安全余量，不替代 Slurm 的硬 walltime。

CPU 正确性：python code/tests_fulldepth.py；快速自测：--stage selftest-model。
兼容性实测覆盖 transformers 4.57.6 与 5.13.0（本地 CPU），GPU 仍需单独门禁。
"""
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import re
import string
import sys
import time
import uuid
import socket
from contextlib import contextmanager
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------------- predeclared
SEED = 20260726                     # == run_all.SEED (asserted in stage_eval)
K_GRID = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]   # per-row kept keys
TILE = 2048                         # query-row tile (S tile = TILE x N fp32)
ROW_CLAMP = 1e-9                    # analysis.validate_cut denominator clamp
ARMS_FULL = ["exact", "0.01", "0.03", "0.05", "0.10"]   # every prompt
ARMS_SUBSET = ["eps0", "0.003"]     # first SUBSET_N prompts per task
SUBSET_N = 10
MARGIN = 0.03                       # noninferiority margin, absolute accuracy points
ALPHA = 0.05                        # two-sided 95% percentile bootstrap CI
B_BOOT = 2000
BOOT_SEED = SEED
MAX_NEW = {"niah": 12, "vt": 8, "fwe": 24, "lb": 32}
PRIMARY = {"niah": "correct", "vt": "correct", "fwe": "correct",
           "lb_hotpotqa": "partial", "lb_2wikimqa": "partial"}   # partial == F1 for lb
LB_DATASETS = ["hotpotqa", "2wikimqa"]
LB_N = 40
LB_MIN_TOKENS = 4096                # skip contexts too short to be a long-context test
LB_HEADROOM = 512                   # max prompt tokens = seq_len - LB_HEADROOM
LB_PROMPT = ("Answer the question based on the given passages. Only give me the answer "
             "and do not output any other words.\n\nThe following are given passages.\n"
             "{context}\n\nAnswer the question based on the given passages. Only give me "
             "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:")

FD_RUNS = {
    "fd_llama3b_16k": dict(model="unsloth/Llama-3.2-3B", seq_len=16384, n=40),
    "fd_qwen8b_16k": dict(model="Qwen/Qwen3-8B-Base", seq_len=16384, n=40),
    # follow-up flag (32K): same code, KV/tiles double; tile=1024 if topk memory bites
    "fd_llama3b_32k": dict(model="unsloth/Llama-3.2-3B", seq_len=32768, n=40),
    "fd_smoke": dict(model="unsloth/Llama-3.2-1B", seq_len=2048, n=2),
}

# ----------------------------------------------------------------------------- state
STATE = {"mode": "sdpa", "eps": 0.0, "rule": "err", "log": [], "resid": None,
         "resid_layer": None, "saw_mask": False, "tile": TILE, "profile": False,
         "prefill_layers": [], "decode_layers": []}


def arm_eps(arm):
    if arm == "exact":
        return None
    if arm == "eps0":
        return 0.0
    eps = float(arm)
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("ε 必须是有限的非负数")
    return eps


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + "." + uuid.uuid4().hex + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _r(x, nd=5):
    """round floats for compact JSON"""
    return float(f"{float(x):.{nd}g}")


# ----------------------------------------------------------------------------- kernel
def _cut_head(qf, kf, vf, scale, eps, rule, cands, tile, output_dtype=None):
    """单头分块因果计算；qf/kf/vf 为 [N,d] 的 fp32。

    返回 (近似输出, 独立精确输出, 统计)。候选按 logits 的 top-k 索引取值并
    重新归一化，不使用会错误保留全部并列值的阈值掩码。err 规则要求 fp32 与
    交付 dtype 下逐行相对 L2 均值均不超过 ε；mass 规则是明确的独立对照。
    没有候选达标时回退 dense；eps0 无条件使用 dense。计费仅为保留因果键对
    数 sum_i min(k,i+1)，不含 oracle 求解和精确参照核的实际计算。
    """
    import torch
    N, d = qf.shape
    if N < 1 or kf.shape != qf.shape or vf.shape != qf.shape or tile < 1:
        raise ValueError("仅支持同长度、同维度的非空自注意力，tile 必须为正数")
    if rule not in ("err", "mass") or not math.isfinite(eps) or eps < 0:
        raise ValueError("未知选择规则或无效 ε")
    if not cands or cands != sorted(set(cands)) or any(k < 1 for k in cands):
        raise ValueError("候选 k 必须是递增的正整数")
    if not all(torch.isfinite(x).all().item() for x in (qf, kf, vf)):
        raise ValueError("Q/K/V 含非有限数")
    dev = qf.device
    C = len(cands)
    Yex = torch.empty(N, d, device=dev, dtype=torch.float32)
    if eps == 0:
        # dense 控制不应付出无用的候选搜索开销；只验证独立 fp32 精确核。
        for t0 in range(0, N, tile):
            t1 = min(t0 + tile, N)
            scores = (qf[t0:t1] @ kf[:t1].T) * scale
            rows = torch.arange(t0, t1, device=dev).unsqueeze(1)
            cols = torch.arange(t1, device=dev).unsqueeze(0)
            scores.masked_fill_(cols > rows, float("-inf"))
            Yex[t0:t1] = torch.softmax(scores, dim=1) @ vf[:t1]
        pairs = N * (N + 1) / 2.0
        return Yex, Yex, dict(k=N, fallback=True, eps_sel=0.0, p50=0.0, p90=0.0,
                              p99=0.0, kept_mass=1.0, cost_pairs=pairs, exact_pairs=pairs,
                              curve_rel=[], curve_rel_delivered=[], curve_mass=[])
    Ycand = torch.empty(C, N, d, device=dev, dtype=torch.float32)
    rel = torch.empty(C, N, device=dev, dtype=torch.float32)
    rel_del = torch.empty_like(rel)
    mass = torch.empty(C, N, device=dev, dtype=torch.float32)
    kmax = min(cands[-1], N)
    for t0 in range(0, N, tile):
        t1 = min(t0 + tile, N)
        S = (qf[t0:t1] @ kf[:t1].T) * scale                       # keys < t1 only (causal)
        rows = torch.arange(t0, t1, device=dev).unsqueeze(1)
        cols = torch.arange(t1, device=dev).unsqueeze(0)
        S.masked_fill_(cols > rows, float("-inf"))
        w = torch.softmax(S, dim=1)
        y = w @ vf[:t1]
        Yex[t0:t1] = y
        kk = min(kmax, t1)
        # 按 logits 排序能区分有效但已下溢到零的权重与未来位置的 -inf。
        topidx = torch.topk(S, kk, dim=1, sorted=True).indices
        topv = w.gather(1, topidx)
        cum = topv.cumsum(dim=1)
        ynorm = y.norm(dim=1).clamp_min(ROW_CLAMP)
        for ci, k in enumerate(cands):
            kc = min(k, kk)
            # 按索引保留恰好 k 个位置；阈值掩码会把并列值全部保留并低报成本。
            wm = torch.zeros_like(w)
            wm.scatter_(1, topidx[:, :kc], topv[:, :kc])
            yk = (wm @ vf[:t1]) / wm.sum(dim=1, keepdim=True).clamp_min(1e-30)
            Ycand[ci, t0:t1] = yk
            rel[ci, t0:t1] = (yk - y).norm(dim=1) / ynorm
            delivered = yk if output_dtype is None else yk.to(output_dtype).float()
            rel_del[ci, t0:t1] = (delivered - y).norm(dim=1) / ynorm
            mass[ci, t0:t1] = cum[:, kc - 1]
            del wm, yk
        del S, w, topv, topidx, cum
    mean_rel = rel.mean(dim=1)
    mean_mass = mass.mean(dim=1)
    mean_del = rel_del.mean(dim=1)
    ok = ((mean_rel <= eps) & (mean_del <= eps)) if rule == "err" else (mean_mass >= 1.0 - eps)
    if eps == 0:
        ok[:] = False  # eps0 是明确的 dense 控制臂，不是碰巧零误差的稀疏候选。
    hits = ok.nonzero(as_tuple=True)[0]
    exact_pairs = N * (N + 1) / 2.0
    if len(hits) == 0:
        pick, k, y_out, fallback = None, N, Yex, True
        cost = exact_pairs
        q = torch.quantile(torch.zeros(1, device=dev), torch.tensor([0.5, 0.9, 0.99], device=dev))
        eps_sel, kept = 0.0, 1.0
    else:
        pick = int(hits[0])
        k = int(cands[pick])
        y_out, fallback = Ycand[pick], False
        cost = k * (k + 1) / 2.0 + max(N - k, 0) * k if N >= k else exact_pairs
        q = torch.quantile(rel[pick], torch.tensor([0.5, 0.9, 0.99], device=dev))
        eps_sel, kept = float(mean_rel[pick]), float(mean_mass[pick])
    st = dict(k=k, fallback=fallback, eps_sel=_r(eps_sel), p50=_r(q[0]), p90=_r(q[1]),
              p99=_r(q[2]), kept_mass=_r(kept), cost_pairs=cost, exact_pairs=exact_pairs,
              curve_rel=[_r(x, 4) for x in mean_rel.tolist()],
              curve_rel_delivered=[_r(x, 4) for x in mean_del.tolist()],
              curve_mass=[_r(x, 4) for x in mean_mass.tolist()])
    return y_out, Yex, st


def _layer_stats(module, out, Yex, heads, query, key, value, scaling, kwargs, t_kernel,
                 attention_mask=None):
    """Distortion bookkeeping for one layer (reviewer req 6). All floats."""
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    N, Hq, d = Yex.shape
    yex2 = Yex.reshape(N, Hq * d)
    dY = out[0].float().reshape(N, Hq * d) - yex2       # DELIVERED (after dtype rounding),
    yex_n = yex2.norm().clamp_min(1e-30)                 # injection.py delivered_rel convention
    dYh = dY.view(N, Hq, d)
    relrow_h = dYh.norm(dim=2) / Yex.norm(dim=2).clamp_min(ROW_CLAMP)      # [N,Hq]
    eps_del = relrow_h.mean(dim=0)
    relF_h = dYh.pow(2).sum(dim=(0, 2)).sqrt() / Yex.pow(2).sum(dim=(0, 2)).sqrt().clamp_min(1e-30)
    # post-W_O: fp32 from the cast weight; bias (if any) cancels in the difference
    W = module.o_proj.weight.detach().float()            # [hidden, Hq*d]
    d_post = dY @ W.T
    y_post = yex2 @ W.T
    resid = STATE["resid"]
    assert resid is not None and STATE["resid_layer"] == module.layer_idx, \
        (STATE["resid_layer"], module.layer_idx)
    r = resid[0].float()                                 # [N, hidden] decoder-layer INPUT
    rn = r.norm().clamp_min(1e-30)
    row = d_post.norm(dim=1) / r.norm(dim=1).clamp_min(ROW_CLAMP)
    qs = torch.quantile(row, torch.tensor([0.5, 0.9, 0.99], device=row.device))
    # kernel-vs-SDPA verification (capture.py phase-0 gate), free
    y_sdpa, _ = sdpa_attention_forward(module, query, key, value, attention_mask, dropout=0.0,
                                       scaling=scaling, **kwargs)
    verify = (y_sdpa[0].float().reshape(N, Hq * d) - yex2).norm() / yex_n
    cost = sum(h["cost_pairs"] for h in heads)
    ex = sum(h["exact_pairs"] for h in heads)
    st = dict(layer=int(module.layer_idx), N=int(N),
              k=[h["k"] for h in heads],
              fallback=[bool(h["fallback"]) for h in heads],
              eps_sel=[h["eps_sel"] for h in heads],
              eps_del=[_r(x) for x in eps_del.tolist()],
              relF_head=[_r(x) for x in relF_h.tolist()],
              p50=[h["p50"] for h in heads], p90=[h["p90"] for h in heads],
              p99=[h["p99"] for h in heads],
              kept_mass=[h["kept_mass"] for h in heads],
              curve_rel=[h["curve_rel"] for h in heads],
              curve_mass=[h["curve_mass"] for h in heads],
              rel_F=_r(dY.norm() / yex_n),
              post_rel_F=_r(d_post.norm() / y_post.norm().clamp_min(1e-30)),
              resid_rel_F=_r(d_post.norm() / rn),
              attn_share_F=_r(y_post.norm() / rn),
              resid_row_mean=_r(row.mean()), resid_row_p50=_r(qs[0]),
              resid_row_p90=_r(qs[1]), resid_row_p99=_r(qs[2]),
              verify_rel=_r(verify),
              cost_pairs=cost, exact_pairs=ex, cost_frac=_r(cost / ex),
              fallback_frac=_r(sum(h["fallback"] for h in heads) / len(heads)),
              t_kernel=_r(t_kernel, 4))
    del dY, d_post, y_post, y_sdpa
    return st


def _validate_causal_mask(mask, n, device):
    """仅接受完整因果掩码，禁止把 padding、滑窗或用户约束悄悄当作完整上下文。"""
    import torch
    if mask is None:
        return
    if not torch.is_tensor(mask) or tuple(mask.shape) != (1, 1, n, n):
        raise ValueError("压缩前向只支持 None 或 [1,1,N,N] 的完整因果掩码")
    causal = torch.ones((n, n), dtype=torch.bool, device=device).tril()
    m = mask[0, 0].to(device)
    if m.dtype == torch.bool:
        valid = torch.equal(m, causal)
    elif m.is_floating_point():
        # HF 版本可能用 -inf 或 dtype 最小值表示屏蔽；其他有限偏置不等价。
        blocked = torch.isneginf(m) | (m == torch.finfo(m.dtype).min)
        valid = bool(torch.all(m[causal] == 0) and torch.all(blocked[~causal]))
    else:
        valid = False
    if not valid:
        raise ValueError("未知 attention_mask：不允许忽略 padding、滑窗或非因果偏置")


def oracle_cut_attention(module, query, key, value, attention_mask, scaling=None,
                         dropout=0.0, **kwargs):
    """AttentionInterface entry. query [B,Hq,Nq,d], key/value [B,Hkv,Nk,d] (post-RoPE,
    post-norm, cache-updated). Returns (attn_output [B,Nq,Hq,d] in query dtype, None)."""
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    B, Hq, Nq, d = query.shape
    Nk = key.shape[2]
    if dropout != 0:
        raise ValueError("工作点测量必须关闭 dropout")
    li = int(module.layer_idx)
    STATE["decode_layers" if Nq == 1 else "prefill_layers"].append(li)
    if Nq == 1 or STATE["mode"] == "sdpa":               # decode step / exact arm
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    if B != 1 or Nq != Nk or Nq < 2:
        raise ValueError(f"只支持单条完整 prefill，实际 B={B}, Nq={Nq}, Nk={Nk}")
    if kwargs.get("is_causal", getattr(module, "is_causal", True)) is False:
        raise ValueError("压缩前向仅支持因果自注意力")
    _validate_causal_mask(attention_mask, Nq, query.device)
    if attention_mask is not None:
        STATE["saw_mask"] = True
    Hkv = key.shape[1]
    if Hkv < 1 or Hq % Hkv or value.shape != key.shape:
        raise ValueError("GQA 维度不匹配")
    rep = Hq // Hkv
    scale = float(scaling) if scaling is not None else d ** -0.5
    cands = [k for k in K_GRID if k < Nk] or [min(K_GRID[0], Nk)]
    t0 = time.time()
    Yex = torch.empty(Nq, Hq, d, device=query.device, dtype=torch.float32)
    out = torch.empty(1, Nq, Hq, d, device=query.device, dtype=query.dtype)
    heads = []
    for h in range(Hq):
        y_out, y_ex, st = _cut_head(query[0, h].float(), key[0, h // rep].float(),
                                    value[0, h // rep].float(), scale, STATE["eps"],
                                    STATE["rule"], cands, STATE["tile"], query.dtype)
        Yex[:, h] = y_ex
        out[0, :, h] = y_out.to(query.dtype)
        heads.append(st)
        del y_out, y_ex
    if query.is_cuda:
        torch.cuda.synchronize()
    t_kernel = time.time() - t0
    st = _layer_stats(module, out, Yex, heads, query, key, value, scaling, kwargs, t_kernel,
                      attention_mask)
    import capture
    if not math.isfinite(st["verify_rel"]) or st["verify_rel"] >= capture.FAIL_TOL:
        raise RuntimeError(f"L{li} 精确核对照失败：{st['verify_rel']} >= {capture.FAIL_TOL}")
    for field in ("rel_F", "post_rel_F", "resid_rel_F", "resid_row_mean", "cost_frac"):
        if not math.isfinite(st[field]):
            raise RuntimeError(f"L{li} 的 {field} 非有限，拒绝记录成功")
    STATE["log"].append(st)
    if STATE["profile"]:
        print(f"  L{st['layer']:>2} kernel {t_kernel:5.1f}s cost_frac {st['cost_frac']:.4f} "
              f"fallback {st['fallback_frac']:.2f} rel_F {st['rel_F']:.2e} "
              f"post/resid {st['resid_rel_F']:.2e} verify {st['verify_rel']:.1e}", flush=True)
    del Yex
    return out, None


# ----------------------------------------------------------------------------- model setup
def attach(model):
    """Register the interface, switch the model to it, hook residual capture."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if getattr(model, "_fulldepth_attached", False):
        return model
    if getattr(model.config, "model_type", None) not in ("llama", "qwen3"):
        raise ValueError("本轮只验证 Llama 与 Qwen3；其他架构需单独验证后开放")
    if getattr(model.config, "sliding_window", None) or getattr(model.config, "use_sliding_window", False):
        raise ValueError("本轮不支持 sliding-window 注意力")
    AttentionInterface.register("oracle_cut", oracle_cut_attention)
    # 缺少这个注册时，新版 HF 会静默跳过自定义后端的掩码生成。
    AttentionMaskInterface.register("oracle_cut", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation("oracle_cut")
    assert model.config._attn_implementation == "oracle_cut", model.config._attn_implementation
    handles = []
    for li, layer in enumerate(model.model.layers):
        def pre_hook(module, args, kwargs, li=li):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            STATE["resid"], STATE["resid_layer"] = hs, li      # decoder-layer INPUT
        handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
    model._fulldepth_handles = handles
    model._fulldepth_attached = True
    return model


def setup_model(model_name, model_manifest=None):
    from fulldepth_models import create_manifest, load_model
    if model_manifest is None:
        model_manifest = create_manifest(model_name, local_files_only=True)
    if model_manifest["model"] != model_name:
        raise RuntimeError("模型名称与冻结清单不一致")
    model, tok = load_model(model_manifest)
    for p in model.parameters():
        p.requires_grad_(False)
    return attach(model), tok


# ----------------------------------------------------------------------------- scoring
def _norm_text(s):
    s = s.replace("\r", "\n").lstrip("\n").split("\n")[0]
    return re.sub(r"\s+", " ", s.strip().lower())


def _lb_norm(s):
    """LongBench / SQuAD normalize_answer: lower, drop punctuation + articles, fix ws."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gold):
    p, g = _lb_norm(pred).split(), _lb_norm(gold).split()
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def score(mrow, text):
    """-> dict(pred, gold, correct, partial[, f1, em]). Normalization for all: first
    line, strip, lowercase, collapsed whitespace."""
    wl = mrow["workload"]
    t = _norm_text(text)
    if wl in ("niah", "vt"):
        m = re.search(r"\d[\d,]*", t)
        pred = m.group(0).replace(",", "") if m else ""
        gold = str(mrow["answer"])
        ok = pred == gold
        return dict(pred=pred, gold=gold, correct=bool(ok), partial=float(ok))
    if wl == "fwe":
        toks = [word for word in re.findall(r"[a-z]+", t) if word != "and"]
        gold = [w.lower() for w in mrow["top3"]]
        hit = sum(w in toks for w in gold)
        # 主指标必须恰好列出 3 个不同正确词；列出全部词表不得通过。
        correct = len(toks) == 3 and len(set(toks)) == 3 and set(toks) == set(gold)
        return dict(pred=" ".join(toks), gold=gold, correct=bool(correct),
                    partial=hit / 3.0, partial_definition="仅描述 gold recall，非主判定")
    if wl.startswith("lb_"):
        gold = list(mrow["answers"])
        f1 = max(qa_f1(t, a) for a in gold) if gold else 0.0
        em = any(_lb_norm(t) == _lb_norm(a) for a in gold)
        return dict(pred=t, gold=gold, correct=bool(em), partial=float(f1), f1=float(f1),
                    em=bool(em))
    raise ValueError(f"unknown workload {wl}")


# ----------------------------------------------------------------------------- one unit
def run_unit(model, tok, ids_np, mrow, arm, rule="err", max_new=None, profile=False):
    """压缩 prefill 后复用自己的 KV，逐 token 精确解码；所有结构门禁必须通过。"""
    import torch
    dev = next(model.parameters()).device
    eps = arm_eps(arm)
    if model.training:
        raise ValueError("测量必须使用 eval() 模型")
    if eps is not None and not getattr(model, "_fulldepth_attached", False):
        raise RuntimeError("压缩臂没有安装 attention override")
    wl = mrow["workload"]
    max_new = MAX_NEW["lb" if wl.startswith("lb_") else wl] if max_new is None else max_new
    arr = np.asarray(ids_np)
    if arr.ndim != 1 or len(arr) < 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("输入必须是一维、至少两个 token 的整数数组")
    if max_new < 1:
        raise ValueError("max_new 必须为正数")
    STATE.update(mode="sdpa" if eps is None else "cut", eps=(eps or 0.0), rule=rule,
                 log=[], resid=None, resid_layer=None, saw_mask=False, profile=profile,
                 prefill_layers=[], decode_layers=[])
    eos = {tok.eos_token_id} - {None}
    ids = torch.from_numpy(arr.astype(np.int64, copy=False)).to(dev).unsqueeze(0)
    N = ids.shape[1]
    t0 = time.time()
    try:
        with torch.no_grad():
            o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_pre = time.time() - t0
            pkv = o.past_key_values
            if pkv is None or pkv.get_seq_length() != N:
                raise RuntimeError("prefill 没有产生长度匹配的自身 KV cache")
            if not torch.isfinite(o.logits).all():
                raise RuntimeError("prefill logits 非有限")
            nxt = o.logits[0, -1].argmax()
            gen = [int(nxt)]
            for step in range(max_new - 1):
                if gen[-1] in eos or "\n" in tok.decode(gen, skip_special_tokens=True):
                    break
                own_cache = pkv
                o = model(input_ids=nxt.view(1, 1), past_key_values=own_cache, use_cache=True,
                          cache_position=torch.tensor([N + step], device=dev))
                pkv = o.past_key_values
                if pkv.get_seq_length() != N + step + 1:
                    raise RuntimeError("自回归 KV 长度未按一步一 token 增长")
                if not torch.isfinite(o.logits).all():
                    raise RuntimeError("decode logits 非有限")
                nxt = o.logits[0, -1].argmax()
                gen.append(int(nxt))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_tot = time.time() - t0
        text = tok.decode(gen, skip_special_tokens=True)
        sc = score(mrow, text)
        log = STATE["log"]
        n_layers = len(model.model.layers)
        expected = list(range(n_layers))
        attached = getattr(model, "_fulldepth_attached", False)
        if attached and STATE["prefill_layers"] != expected:
            raise RuntimeError(f"并非所有层恰好执行一次 prefill：{STATE['prefill_layers']}")
        if attached and STATE["decode_layers"] != expected * (len(gen) - 1):
            raise RuntimeError("decode 未逐层使用精确后端")
        if eps is not None and [l["layer"] for l in log] != expected:
            raise RuntimeError("压缩臂存在遗漏层或重复层，拒绝成功输出")
        if eps is None and log:
            raise RuntimeError("精确臂不应存在压缩层日志")
        cost = sum(l["cost_pairs"] for l in log)
        ex = sum(l["exact_pairs"] for l in log)
        res = dict(seq_id=mrow["seq_id"], workload=wl, model=mrow.get("model"), arm=arm,
                   eps=eps, rule=rule, N=int(N), gen_ids=gen, gen_text=text, **sc,
                   n_layers_logged=len(log),
                   decode_calls=len(STATE["decode_layers"]),
                   cost_frac=(cost / ex) if ex else 1.0,
                   cost_ratio=(ex / cost) if cost else 1.0,
                   fallback_frac=float(np.mean([l["fallback_frac"] for l in log])) if log else 0.0,
                   verify_rel_max=max((l["verify_rel"] for l in log), default=None),
                   saw_mask=STATE["saw_mask"], impl=model.config._attn_implementation,
                   validation=dict(passed=True, n_expected_layers=n_layers,
                                   prefill_layers=list(STATE["prefill_layers"]),
                                   decode_layers=list(STATE["decode_layers"]),
                                   own_prefill_cache=True, decode_exact=True),
                   timing=dict(prefill_s=_r(t_pre, 4), total_s=_r(t_tot, 4)),
                   cost_scope="仅计算表示保留的因果键对；不包含 oracle 搜索，不是实测加速比",
                   per_layer=log)
        return res
    finally:
        STATE["log"] = []
        STATE["resid"] = None


# ----------------------------------------------------------------------------- workloads
def fd_dirs(base, run, rule="err"):
    d = dict(wl=os.path.join(base, "wl", run),
             out=os.path.join(base, "fd", run + ("" if rule == "err" else "_" + rule)),
             books=os.path.join(base, "books"))
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    return d


def load_meta(wl_dir):
    meta = []
    for name in ("meta.json", "meta_lb.json"):
        p = os.path.join(wl_dir, name)
        if os.path.exists(p):
            meta += _read_json(p)
    return [m for m in meta if m["workload"] != "pg19"]


def find_longbench_dir():
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    hits = sorted(glob.glob(os.path.join(home, "hub", "datasets--THUDM--LongBench",
                                         "snapshots", "*", "data")))
    if not hits:
        raise FileNotFoundError("LongBench data not in HF cache; on the login node run "
                                "hf_hub_download('THUDM/LongBench','data.zip',repo_type='dataset') "
                                "+ unzip, or snapshot_download")
    return hits[-1]


def build_longbench(model_name, wl_dir, seq_len, data_dir=None, *, tokenizer=None):
    if tokenizer is None:
        raise ValueError("LongBench 构建必须注入已验证固定版本的 tokenizer")
    tok = tokenizer
    data_dir = data_dir or find_longbench_dir()
    max_len = seq_len - LB_HEADROOM - int(tok.bos_token_id is not None)
    if max_len < LB_MIN_TOKENS:
        raise ValueError("当前序列长度太短，LongBench 请使用 --no-lb 或 16K 运行配置")
    meta = []
    for ds in LB_DATASETS:
        n = 0
        source_sha256 = _file_sha256(os.path.join(data_dir, ds + ".jsonl"))
        for line in open(os.path.join(data_dir, ds + ".jsonl")):
            r = json.loads(line)
            prompt = LB_PROMPT.format(context=r["context"], input=r["input"])
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            if len(ids) < LB_MIN_TOKENS:
                continue
            trunc = len(ids) > max_len
            if trunc:   # LongBench pred.py middle truncation (question at the end survives)
                half = max_len // 2
                # 直接拼接 token 两端，避免 decode/re-tokenize 重新超出长度预算。
                ids = ids[:half] + ids[-(max_len - half):]
            if tok.bos_token_id is not None:
                ids = [tok.bos_token_id] + ids
            sid = f"lb_{ds}_{n}"
            np.save(os.path.join(wl_dir, sid + ".npy"), np.asarray(ids, dtype=np.int64))
            meta.append(dict(seq_id=sid, workload=f"lb_{ds}", answers=r["answers"],
                             N=len(ids), lb_id=r.get("_id"), length_words=r.get("length"),
                             source_dataset_sha256=source_sha256,
                             truncated=bool(trunc), seq_len=seq_len, model=model_name))
            n += 1
            if n >= LB_N:
                break
        print(f"[fd build] {ds}: {n} prompts", flush=True)
        if n != LB_N:
            raise RuntimeError(f"LongBench {ds} 仅得到 {n}/{LB_N} 条有效上下文")
    with open(os.path.join(wl_dir, "meta_lb.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def stage_build(args):
    from fulldepth_workloads import build_synthetic, validate_manifest
    from fulldepth_models import create_manifest, load_tokenizer
    rc = FD_RUNS[args.run]
    d = fd_dirs(args.base, args.run)
    if os.path.exists(os.path.join(d["wl"], "meta.json")):
        model_manifest = read_model_manifest(args)
        validate_manifest(d["wl"], model_name=rc["model"], seq_len=rc["seq_len"],
                          seed=SEED, n=rc["n"])
        print("[fd build] 已验证 workload manifest，复用输入")
    else:
        model_manifest = create_manifest(rc["model"], getattr(args, "model_revision", None),
                                         getattr(args, "tokenizer_revision", None),
                                         local_files_only=getattr(args, "local_files_only", False))
        tok = load_tokenizer(model_manifest)
        build_synthetic(rc["model"], rc["seq_len"], d["wl"], d["books"], seed=SEED, n=rc["n"],
                        tokenizer=tok)
        _save_json(os.path.join(d["wl"], "model_manifest.json"), model_manifest)
        # 把真正用于构建的 tokenizer 身份绑定到输入清单，不允许单独替换身份文件。
        workload_path = os.path.join(d["wl"], "workload_manifest.json")
        workload_manifest = _read_json(workload_path)
        workload_manifest["model_manifest_sha256"] = _object_sha256(model_manifest)
        _save_json(workload_path, workload_manifest)
    if args.no_lb:
        return
    lb_path = os.path.join(d["wl"], "meta_lb.json")
    manifest_path = os.path.join(d["wl"], "longbench_manifest.json")
    if os.path.exists(lb_path):
        validate_longbench(d["wl"], rc["model"], rc["seq_len"], model_manifest)
        print("[fd build] 已验证 LongBench 来源清单，复用输入")
    else:
        tok = load_tokenizer(model_manifest)
        meta = build_longbench(rc["model"], d["wl"], rc["seq_len"], tokenizer=tok)
        _save_json(manifest_path, dict(model=rc["model"], seq_len=rc["seq_len"],
                   model_manifest_sha256=_object_sha256(model_manifest),
                   meta_sha256=_file_sha256(lb_path),
                   input_sha256={m["seq_id"]: _file_sha256(os.path.join(d["wl"], m["seq_id"] + ".npy"))
                                 for m in meta}))


def validate_longbench(wl_dir, model_name, seq_len, model_manifest=None):
    """可选 LongBench 必须有独立的元数据与 token 来源清单。"""
    meta_path = os.path.join(wl_dir, "meta_lb.json")
    if not os.path.exists(meta_path):
        return
    manifest_path = os.path.join(wl_dir, "longbench_manifest.json")
    if not os.path.exists(manifest_path):
        raise RuntimeError("已有 LongBench 数据缺少来源清单，请使用新输出目录")
    saved = _read_json(manifest_path)
    if saved.get("model") != model_name or saved.get("seq_len") != seq_len:
        raise RuntimeError("LongBench 构建模型或长度与当前计划不匹配")
    if model_manifest is not None and saved.get("model_manifest_sha256") != _object_sha256(model_manifest):
        raise RuntimeError("LongBench 构建 tokenizer 与冻结模型清单不匹配")
    if saved["meta_sha256"] != _file_sha256(meta_path):
        raise RuntimeError("LongBench 元数据与来源清单不匹配")
    meta = _read_json(meta_path)
    if set(saved["input_sha256"]) != {m["seq_id"] for m in meta}:
        raise RuntimeError("LongBench 来源清单没有完整覆盖样本")
    for sid, digest in saved["input_sha256"].items():
        if _file_sha256(os.path.join(wl_dir, sid + ".npy")) != digest:
            raise RuntimeError(f"LongBench token 数据被修改：{sid}")


# ----------------------------------------------------------------------------- units
def unit_list(meta, arms_full=ARMS_FULL, arms_subset=ARMS_SUBSET, subset_n=SUBSET_N,
              tasks=None):
    """仅生成显式请求的臂；若含 exact 则先跑基线，再按样本积累配对集合。"""
    by_task = {}
    for m in meta:
        if tasks and m["workload"] not in tasks:
            continue
        by_task.setdefault(m["workload"], []).append(m["seq_id"])
    nmax = max((len(v) for v in by_task.values()), default=0)
    units = []
    if "exact" in arms_full:
        for i in range(nmax):
            for sids in by_task.values():
                if i < len(sids):
                    units.append((sids[i], "exact"))
    for i in range(nmax):
        for sids in by_task.values():
            if i < len(sids):
                units += [(sids[i], a) for a in arms_full if a != "exact"]
    for i in range(min(subset_n, nmax)):
        for sids in by_task.values():
            if i < len(sids):
                units += [(sids[i], a) for a in arms_subset]
    return list(dict.fromkeys(units))


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _object_sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_model_manifest(args):
    """只读取构建时清单；旧输入缺版本身份时不允许事后补标签冒充已验证来源。"""
    from fulldepth_models import validate_manifest
    path = os.path.join(fd_dirs(args.base, args.run)["wl"], "model_manifest.json")
    if not os.path.isfile(path):
        raise RuntimeError("工作负载缺少固定模型/tokenizer 清单，请使用新 --base 重新 build")
    manifest = validate_manifest(_read_json(path), FD_RUNS[args.run]["model"],
                                 getattr(args, "model_revision", None),
                                 getattr(args, "tokenizer_revision", None))
    workload_path = os.path.join(os.path.dirname(path), "workload_manifest.json")
    if (not os.path.isfile(workload_path)
            or _read_json(workload_path).get("model_manifest_sha256") != _object_sha256(manifest)):
        raise RuntimeError("输入来源清单未绑定当前固定模型/tokenizer 身份，请使用新 --base 重新 build")
    return manifest


def build_plan(args, meta, units):
    """冻结完整推断集合、代码与输入；执行次数限制不改变推断协议。"""
    d = fd_dirs(args.base, args.run, args.rule)
    rc = FD_RUNS[args.run]
    root = os.path.dirname(__file__)
    from importlib.metadata import version
    from fulldepth_stats import protocol_constants
    sources = ("fulldepth.py", "fulldepth_models.py", "fulldepth_stats.py", "fulldepth_workloads.py", "capture.py")
    model_manifest = read_model_manifest(args)
    plan = dict(schema_version=2, run=args.run, rule=args.rule, model=rc["model"],
                model_manifest=model_manifest, model_manifest_sha256=_object_sha256(model_manifest),
                tasks=sorted({m["workload"] for m in meta.values()}),
                arms_full=args.arms if args.arms is not None else ARMS_FULL,
                arms_subset=[] if args.no_subset else ARMS_SUBSET, subset_n=SUBSET_N,
                units=[dict(seq_id=sid, arm=arm, workload=meta[sid]["workload"])
                       for sid, arm in units],
                inference=dict(K_GRID=K_GRID, TILE=STATE["tile"], SEED=SEED, MAX_NEW=MAX_NEW,
                               MARGIN=MARGIN, ALPHA=ALPHA, B_BOOT=B_BOOT, BOOT_SEED=BOOT_SEED,
                               PRIMARY=PRIMARY, SUBSET_N=SUBSET_N, ARMS_FULL=ARMS_FULL,
                               ARMS_SUBSET=ARMS_SUBSET),
                source_sha256={name: _file_sha256(os.path.join(root, name)) for name in sources},
                input_sha256={sid: _file_sha256(os.path.join(d["wl"], sid + ".npy")) for sid in meta},
                metadata_sha256={sid: _object_sha256(row) for sid, row in meta.items()})
    plan["stats_protocol"] = protocol_constants()
    plan["runtime_versions"] = {name: version(name) for name in ("torch", "transformers", "numpy")}
    plan["protocol_hash"] = _object_sha256(plan)
    return plan


def result_matches(row, plan, sid, arm):
    """旧成功文件不能越过源码、token、元数据与协议指纹的联合校验。"""
    if not isinstance(row, dict):
        return False
    p = row.get("provenance", {})
    return (row.get("seq_id") == sid and row.get("arm") == arm
            and row.get("validation", {}).get("passed") is True
            and p.get("protocol_hash") == plan["protocol_hash"]
            and p.get("input_sha256") == plan["input_sha256"].get(sid)
            and p.get("metadata_sha256") == plan["metadata_sha256"].get(sid)
            and isinstance(plan.get("model_manifest_sha256"), str)
            and p.get("model_manifest_sha256") == plan.get("model_manifest_sha256")
            and p.get("source_sha256") == plan["source_sha256"])


@contextmanager
def _queue_lock(out_dir):
    """本地 POSIX/Anvil 共享盘协作锁；锁文件永久保留，进程退出会释放锁。"""
    import fcntl
    path = os.path.join(out_dir, ".queue.lock")
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _freeze_plan(out_dir, plan):
    with _queue_lock(out_dir):
        path = os.path.join(out_dir, "plan.json")
        if os.path.exists(path):
            old = _read_json(path)
            if old != plan:
                raise RuntimeError("输出目录已有不同源码/输入/协议的计划；必须使用新 --base")
        else:
            if glob.glob(os.path.join(out_dir, "*.json")):
                raise RuntimeError("输出目录存在没有冻结计划的旧结果；拒绝复用")
            _save_json(path, plan)


def _try_claim(path):
    """使用 O_EXCL 原子领任务；本实现从不越过已有 claim。"""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        json.dump(dict(job=os.environ.get("SLURM_JOB_ID", "local"),
                       host=socket.gethostname(), pid=os.getpid(), started=time.time()), f)
        f.flush()
        os.fsync(f.fileno())
    return True


def stage_eval(args):
    import torch
    from fulldepth_workloads import validate_manifest
    if args.ignore_claims:
        raise ValueError("禁止 --ignore-claims：恢复前须由独立工具核实原作业已终止")
    if args.budget < 0 or args.max_units < 0 or args.unit_budget <= 0 or args.safety_margin < 0:
        raise ValueError("预算与单位限制无效")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    rc = FD_RUNS[args.run]
    d = fd_dirs(args.base, args.run, args.rule)
    model_manifest = read_model_manifest(args)
    validate_manifest(d["wl"], model_name=rc["model"], seq_len=rc["seq_len"], seed=SEED, n=rc["n"])
    validate_longbench(d["wl"], rc["model"], rc["seq_len"], model_manifest)
    all_meta = load_meta(d["wl"])
    if len({m["seq_id"] for m in all_meta}) != len(all_meta):
        raise ValueError("工作负载中出现重复 seq_id")
    available_tasks = {m["workload"] for m in all_meta}
    if args.tasks and not set(args.tasks) <= available_tasks:
        raise ValueError(f"未知任务：{set(args.tasks) - available_tasks}")
    all_ids = {m["seq_id"] for m in all_meta}
    if args.seq_ids and not set(args.seq_ids) <= all_ids:
        raise ValueError(f"未知 seq_id：{set(args.seq_ids) - all_ids}")
    meta = {m["seq_id"]: m for m in all_meta
            if (not args.tasks or m["workload"] in args.tasks)
            and (not args.seq_ids or m["seq_id"] in args.seq_ids)}
    arms_full = args.arms if args.arms is not None else ARMS_FULL
    arms_subset = [] if args.no_subset else ARMS_SUBSET
    for arm in arms_full + arms_subset:
        arm_eps(arm)
        if not re.fullmatch(r"exact|eps0|[0-9]+(?:\.[0-9]+)?", arm):
            raise ValueError("臂名称必须是 exact、eps0 或无符号十进制 ε")
    units = unit_list(list(meta.values()), arms_full, arms_subset, SUBSET_N)
    if not units:
        raise ValueError("计划没有任何工作单位")
    plan = build_plan(args, meta, units)
    _freeze_plan(d["out"], plan)
    who = os.environ.get("SLURM_JOB_ID", "local")

    def output_path(sid, arm):
        return os.path.join(d["out"], f"{sid}.{arm}.json")

    def completed(sid, arm):
        path = output_path(sid, arm)
        if not os.path.exists(path):
            return False
        if not result_matches(_read_json(path), plan, sid, arm):
            raise RuntimeError(f"旧结果 provenance/validation 不匹配，禁止跳过或覆盖：{path}")
        return True

    pending = [(sid, arm) for sid, arm in units if not completed(sid, arm)]
    available = [(sid, arm) for sid, arm in pending
                 if not os.path.exists(output_path(sid, arm)[:-5] + ".claim")]
    print(f"[fd {who}] 冻结 {len(units)} 单位，待完成 {len(pending)}，可领取 {len(available)}", flush=True)
    if args.plan_only:
        print(f"[fd] 仅冻结计划：{plan['protocol_hash']}", flush=True)
        return
    if not available:
        print(f"WORKER-DONE {who} units=0；已有 claim 不自动抢占", flush=True)
        return
    stop_file = getattr(args, "stop_file", None)
    if stop_file and os.path.exists(stop_file):
        print("[fd] 停止标记已存在，不加载模型或领取单位", flush=True)
        return
    if args.budget and time.monotonic() - started + args.unit_budget + args.safety_margin >= args.budget:
        print("[fd] 剩余预算不足以安全开始首个单位", flush=True)
        return
    model, tok = setup_model(rc["model"], model_manifest=plan["model_manifest"])
    n_done = 0
    reserve = args.unit_budget
    for sid, arm in units:
        if args.max_units and n_done >= args.max_units:
            break
        if args.budget and time.monotonic() - started + reserve + args.safety_margin >= args.budget:
            print("[fd] 预留单元耗时与退出余量后预算不足，停止领取", flush=True)
            break
        out_path = output_path(sid, arm)
        claim_path = out_path[:-5] + ".claim"
        with _queue_lock(d["out"]):
            if stop_file and os.path.exists(stop_file):
                print("[fd] 已完成在飞单位；停止标记阻止继续领取", flush=True)
                break
            if completed(sid, arm) or not _try_claim(claim_path):
                continue
        unit_started = time.monotonic()
        try:
            # 在领取后再次核对 token 文件，防止冻结计划与执行期间发生替换。
            in_path = os.path.join(d["wl"], sid + ".npy")
            if _file_sha256(in_path) != plan["input_sha256"][sid]:
                raise RuntimeError("冻结计划后的 token 文件发生变化")
            ids = np.load(in_path, allow_pickle=False)
            measure_memory = getattr(args, "measure_memory", False) and torch.cuda.is_available()
            if measure_memory:
                torch.cuda.reset_peak_memory_stats()
            res = run_unit(model, tok, ids, meta[sid], arm, rule=args.rule,
                           profile=(args.profile and n_done == 0))
            if measure_memory:
                res["gpu_memory"] = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                         scope="本单位峰值，包含常驻模型；不包含其他进程")
            res.update(job=who, tile=STATE["tile"], k_grid=K_GRID,
                       model_revision=getattr(model.config, "_commit_hash", None),
                       tokenizer_revision=plan["model_manifest"]["tokenizer_revision"],
                       versions=dict(torch=torch.__version__,
                                     transformers=__import__("transformers").__version__),
                       provenance=dict(protocol_hash=plan["protocol_hash"],
                                       model_manifest_sha256=plan["model_manifest_sha256"],
                                       input_sha256=plan["input_sha256"][sid],
                                       metadata_sha256=plan["metadata_sha256"][sid],
                                       source_sha256=plan["source_sha256"]))
            if not result_matches(res, plan, sid, arm):
                raise RuntimeError("写入前 validation/provenance 检查失败")
            for filename, digest in plan["source_sha256"].items():
                if _file_sha256(os.path.join(os.path.dirname(__file__), filename)) != digest:
                    raise RuntimeError("单位运行期间源码被修改，拒绝写入混合版本结果")
            with _queue_lock(d["out"]):
                if os.path.exists(out_path):
                    raise RuntimeError("输出文件意外出现，拒绝覆盖其他 worker 结果")
                _save_json(out_path, res)
                os.unlink(claim_path)
        except Exception as exc:
            # 失败文件不属于成功结果，claim 保留给显式恢复流程；错误继续向上抛出。
            _save_json(out_path[:-5] + ".failed", dict(seq_id=sid, arm=arm,
                       error=type(exc).__name__ + ": " + str(exc), protocol_hash=plan["protocol_hash"]))
            raise
        n_done += 1
        duration = time.monotonic() - unit_started
        reserve = max(reserve, duration * 1.5)
        print(f"[fd {who}] {sid}.{arm}: correct={res['correct']} partial={res['partial']:.3f} "
              f"cost_ratio={res['cost_ratio']:.3f} 耗时 {duration:.1f}s", flush=True)
    print(f"WORKER-DONE {who} units={n_done}", flush=True)


# ----------------------------------------------------------------------------- 统计模块转接

def paired_bootstrap(*args, **kwargs):
    from fulldepth_stats import paired_bootstrap as implementation
    return implementation(*args, **kwargs)


def mcnemar_exact(*args, **kwargs):
    from fulldepth_stats import mcnemar_exact as implementation
    return implementation(*args, **kwargs)


def stage_stats(args):
    from fulldepth_stats import stage_stats as implementation
    return implementation(args)


# ----------------------------------------------------------------------------- selftests
def selftest():
    """Pure python: scoring, statistics, unit ordering."""
    assert score({"workload": "niah", "answer": 7508190}, " 7,508,190.\nfoo 1")["correct"]
    assert not score({"workload": "niah", "answer": 7508190}, " 750819")["correct"]
    assert score({"workload": "vt", "answer": 57651}, " 57651 .")["correct"]
    assert not score({"workload": "vt", "answer": 57651}, " VAR X123B0 .")["correct"]
    f = score({"workload": "fwe", "top3": ["question", "money", "kind"]},
              " question, money and kind.\nquestion")
    assert f["correct"] and f["partial"] == 1.0
    f = score({"workload": "fwe", "top3": ["question", "money", "kind"]}, " question, money")
    assert not f["correct"] and abs(f["partial"] - 2 / 3) < 1e-9
    s = score({"workload": "lb_hotpotqa", "answers": ["The Beatles"]}, " the beatles\n\nQ:")
    assert s["em"] and s["f1"] == 1.0
    s = score({"workload": "lb_hotpotqa", "answers": ["Paris, France"]}, " Paris")
    assert not s["em"] and abs(s["f1"] - 2 / 3) < 1e-9
    assert mcnemar_exact(0, 0) == 1.0 and abs(mcnemar_exact(3, 0) - 0.25) < 1e-12
    rng = np.random.RandomState(0)
    dd = rng.choice([-1.0, 0.0, 1.0], size=200, p=[0.05, 0.85, 0.10])
    pt, lo, hi = paired_bootstrap([dd[:100], dd[100:]], B=500)
    assert abs(pt - dd.mean()) < 1e-12 and lo <= pt <= hi and hi - lo < 0.2
    assert paired_bootstrap([np.zeros(10)], B=50)[1:] == (0.0, 0.0)
    meta = [dict(seq_id=f"{t}_{i}", workload=t) for i in range(3) for t in ("niah", "vt")]
    u = unit_list(meta, ["exact", "0.03"], ["eps0"], 1)
    assert u[:6] == [(s, "exact") for s in
                     ["niah_0", "vt_0", "niah_1", "vt_1", "niah_2", "vt_2"]]
    assert u[6:8] == [("niah_0", "0.03"), ("vt_0", "0.03")]
    assert u[-2:] == [("niah_0", "eps0"), ("vt_0", "eps0")] and len(u) == 14
    print("selftest (pure) OK")


def selftest_model():
    """Tiny random-init Llama + Qwen3 on CPU (fp32): exact arm == plain sdpa model;
    eps0 arm == exact greedy output with kernel-vs-sdpa error ~1e-7; eps>0 arm runs
    end-to-end with finite stats, some heads cut, cost ratio > 1; _cut_head matches an
    independent dense top-k computation; mass rule runs."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)

    class Tok:
        bos_token_id = None
        eos_token_id = None

        def decode(self, ids, **kw):
            return " ".join(str(i) for i in ids)

    # independent check of the head kernel
    N, d = 50, 8
    q, k, v = torch.randn(N, d), torch.randn(N, d), torch.randn(N, d)
    y_out, y_ex, st = _cut_head(q, k, v, d ** -0.5, 0.2, "err", [2, 4, 8, 16], 16)
    S = (q @ k.T) * d ** -0.5
    S = S.masked_fill(torch.triu(torch.ones(N, N, dtype=torch.bool), 1), float("-inf"))
    w = torch.softmax(S, 1)
    assert torch.allclose(w @ v, y_ex, atol=1e-5)
    kk = st["k"]
    if not st["fallback"]:
        ws = torch.sort(w, 1, descending=True).values
        thr = ws[:, min(kk, N) - 1:min(kk, N)]
        wm = w * (w >= thr)
        y_ref = (wm @ v) / wm.sum(1, keepdim=True)
        assert torch.allclose(y_ref, y_out, atol=1e-5)
        rel = (y_ref - y_ex).norm(dim=1) / y_ex.norm(dim=1).clamp_min(ROW_CLAMP)
        assert abs(rel.mean().item() - st["eps_sel"]) < 1e-4 and st["eps_sel"] <= 0.2
        assert st["cost_pairs"] == kk * (kk + 1) / 2 + (N - kk) * kk
    print(f"_cut_head OK (k={kk}, eps_sel={st['eps_sel']:.3f}, fallback={st['fallback']})")

    for name, cfg_cls, mcls in [("llama", LlamaConfig, LlamaForCausalLM),
                                ("qwen3", Qwen3Config, Qwen3ForCausalLM)]:
        cfg = cfg_cls(vocab_size=128, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256)
        if name == "qwen3":
            cfg.head_dim = 16
        m_ref = mcls(copy.deepcopy(cfg)).eval()
        m_ref.config._attn_implementation = "sdpa"
        m = mcls(copy.deepcopy(cfg)).eval()
        m.load_state_dict(m_ref.state_dict())
        attach(m)
        ids = np.random.RandomState(1).randint(0, 128, 96)
        row = dict(seq_id="t0", workload="niah", answer=5, model=name)
        r_ref = run_unit(m_ref, Tok(), ids, row, "exact", max_new=5)
        r_ex = run_unit(m, Tok(), ids, row, "exact", max_new=5)
        r_0 = run_unit(m, Tok(), ids, row, "eps0", max_new=5)
        assert r_ref["gen_ids"] == r_ex["gen_ids"] == r_0["gen_ids"], \
            (r_ref["gen_ids"], r_ex["gen_ids"], r_0["gen_ids"])
        assert r_ex["per_layer"] == [] and len(r_0["per_layer"]) == 2
        assert r_0["verify_rel_max"] < 1e-5 and r_0["fallback_frac"] == 1.0
        assert r_0["cost_ratio"] == 1.0 and max(l["rel_F"] for l in r_0["per_layer"]) < 1e-6
        r_5 = run_unit(m, Tok(), ids, row, "0.5", max_new=5)
        L = r_5["per_layer"]
        assert len(L) == 2 and r_5["cost_ratio"] > 1.0 and r_5["fallback_frac"] < 1.0
        for l in L:
            for key in ("rel_F", "post_rel_F", "resid_rel_F", "resid_row_mean", "verify_rel"):
                assert math.isfinite(l[key]) and l[key] >= 0, (key, l[key])
            assert 0 < l["rel_F"] and l["resid_rel_F"] > 0 and l["verify_rel"] < 1e-5
            assert all(e <= 0.5 + 1e-6 or fb for e, fb in zip(l["eps_sel"], l["fallback"]))
            assert len(l["k"]) == 4 and len(l["curve_rel"][0]) == len(K_GRID[:5])
        r_m = run_unit(m, Tok(), ids, row, "0.05", rule="mass", max_new=5)
        assert r_m["cost_ratio"] >= 1.0 and len(r_m["per_layer"]) == 2
        print(f"{name}: exact==eps0 gen {r_0['gen_ids']}; eps=0.5 k/layer "
              f"{[l['k'] for l in L]} cost_ratio {r_5['cost_ratio']:.2f} "
              f"rel_F {[l['rel_F'] for l in L]} post/resid {[l['resid_rel_F'] for l in L]} "
              f"verify {[l['verify_rel'] for l in L]}; mass-rule k {[l['k'] for l in r_m['per_layer']]}")
    print("selftest-model OK")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=list(FD_RUNS))
    ap.add_argument("--base", default="/anvil/scratch/x-ccao4/compress/exp")
    ap.add_argument("--stage", default="eval",
                    choices=["build", "eval", "stats", "selftest", "selftest-model"])
    ap.add_argument("--rule", default="err", choices=["err", "mass"],
                    help="k-selection rule: output-distortion eps (primary) or kept-mass")
    ap.add_argument("--arms", nargs="*", default=None, help="override ARMS_FULL")
    ap.add_argument("--no-subset", action="store_true", help="skip eps0/0.003 subset arms")
    ap.add_argument("--tasks", nargs="*", default=None,
                    help="workload filter, e.g. niah fwe vt lb_hotpotqa lb_2wikimqa")
    ap.add_argument("--no-lb", action="store_true", help="build: skip LongBench")
    ap.add_argument("--model-revision", help="完整 HF commit SHA；两个正式模型默认采用 GPU 门禁版本")
    ap.add_argument("--tokenizer-revision", help="完整 tokenizer commit SHA，默认与模型相同")
    ap.add_argument("--local-files-only", action="store_true", help="build 也只使用本地固定 snapshot 缓存")
    ap.add_argument("--claim", action="store_true", help="兼容参数；eval 始终原子领取任务")
    ap.add_argument("--ignore-claims", action="store_true", help="已禁用：不得抢占未知存活状态的任务")
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--unit-budget", type=float, default=600,
                    help="开始单位前至少预留的估算秒数，取实测最大耗时的 1.5 倍与此值中较大者")
    ap.add_argument("--safety-margin", type=float, default=60, help="为 Slurm 退出预留的秒数")
    ap.add_argument("--max-units", type=int, default=1, help="本 worker 最多成功运行的单位数；0 表示不限制")
    ap.add_argument("--seq-ids", nargs="+", help="冻结计划中只包含这些样本")
    ap.add_argument("--plan-only", action="store_true", help="只校验输入并冻结计划，不加载模型")
    ap.add_argument("--stop-file", help="文件存在时不再领取新单位；允许已在飞单位安全完成")
    ap.add_argument("--measure-memory", action="store_true", help="记录每单位 CUDA 峰值显存，含常驻模型")
    ap.add_argument("--tile", type=int, default=TILE)
    ap.add_argument("--profile", action="store_true", help="print per-layer timing (1st unit)")
    args = ap.parse_args()
    STATE["tile"] = args.tile
    if args.stage == "selftest":
        selftest()
    elif args.stage == "selftest-model":
        selftest()
        selftest_model()
    else:
        assert args.run, "--run required"
        {"build": stage_build, "eval": stage_eval, "stats": stage_stats}[args.stage](args)


if __name__ == "__main__":
    main()
