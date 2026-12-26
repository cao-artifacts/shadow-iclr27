"""anchor_gate 的占位桩：只提供 CONFIG 与 attach 的接口形状，不做任何压缩。

真实实现由 claude.private/code/anchor_gate.py 提供（另一位代理编写）。本文件存在的
唯一目的，是让端到端运行器 fd_anchor_run.py 与它的单元测试在真实实现落地之前能跑通
接口约定：注册一个自定义 attention 后端、记录 prefill/decode 的层序、按层写 stats。

桩的前向永远是精确 sdpa。mode="cut" 时它仍然走 sdpa，只是补一条标了 stub=True 的
层统计（cost_pairs == exact_pairs），因此任何用桩跑出来的"压缩臂"结果都不是压缩结果。
运行器会把 gate_module 与 stub 标记写进结果 JSON，正式实验必须用 anchor_gate。
"""
from __future__ import annotations

# 与 anchor_gate 相同的键；含义见 fd_anchor_run.apply_config
CONFIG = {
    "mode": "sdpa",          # "sdpa" 精确 / "cut" 走 anchor 门控表示
    "block": 32,             # 连续 query 块长
    "selector": "fixed",     # fixed | tail | pred
    "level": 1 / 128,        # fixed=frac, tail=tau, pred=eps
    "remainder": "mean",     # mean 零阶倾斜摘要 / drop 直接丢弃
    "predictor": None,       # pred 选择器的 ridge 系数（dict）
    "log": [],               # 每层 stats
    "prefill_layers": [],
    "decode_layers": [],
    "log_reference": True,   # 是否额外算 dense 参照以填 eps_del
}

STUB = True


def attach(model):
    """注册桩后端并切过去；重复调用幂等。"""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if getattr(model, "_anchor_gate_attached", False):
        return model
    AttentionInterface.register("anchor_gate", _forward)
    AttentionMaskInterface.register("anchor_gate", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation("anchor_gate")
    model._anchor_gate_attached = True
    return model


def _forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    nq = query.shape[2]
    li = int(module.layer_idx)
    CONFIG["decode_layers" if nq == 1 else "prefill_layers"].append(li)
    out = sdpa_attention_forward(module, query, key, value, attention_mask,
                                 dropout=dropout, scaling=scaling, **kwargs)
    if nq > 1 and CONFIG["mode"] == "cut":
        pairs = float(nq) * (nq + 1) / 2 * query.shape[1]
        CONFIG["log"].append(dict(layer=li, cost_pairs=pairs, exact_pairs=pairs,
                                  fallback_frac=1.0, eps_del=0.0, frac_hist={},
                                  stub=True))
    return out
