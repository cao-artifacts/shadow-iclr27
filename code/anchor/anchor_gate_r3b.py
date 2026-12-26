"""anchor_gate_r3b — anchor_gate_r3 (S15 + S73 version) plus the baseline arms of round-1 plan step S57.

Copied from anchor_gate_r3.py at sha256 d7cad7b1… (the S73 version; frozen in code/round1/S57/frozen_r3_s73/, the
version bound by the S33/S34/S55 GPU runs, which is why it is not patched in place) and extended.  With the S57
options at their defaults (sel_rows="anchors", remainder in {"mean","drop"}) every r2, S15 and S73 arm gives
torch.equal outputs and identical values of every r3 stats key (checked by code/round1/S57/tests_s57_baselines.py
against the frozen r3 file); r3b only appends new stats keys.  Specification: docs/planning/baseline_specs.md
section 11 (S72); every arm is "our reimplementation of X-style ..., adapted to prefill blocks".

S57 options (CONFIG):
  sel_rows="quoka"         QuoKA-style selector (S72 11.2 rule (b), 11.11): per (query head, block) the representative
                           rows are q_0 plus the n_a - 1 rows (n_a = min(quoka_rows, L)) among the other L - 1 rows with
                           the lowest cosine to the block-mean query (stable ascending order; gather indices per
                           (head, block), not a global ANCHOR_SETS); history keys are scored by
                           max_r cos(q_r, k_j) (quoka_score="cos"; "dot" = max_r scale q_r.k_j, degeneracy tests only)
                           and the top m are exact.  The remainder is the r3 one (tilt at q_0, which is always a
                           representative row).  Selectors fixed / fixed_abs only; not progressive; anchors must be [0].
                           Look-ahead inside the block (the block mean and the rows use all L queries), like @a4.
                           Cost: r3 ledger with n_rows = n_a, plus the QuoKA overhead per gated block
                           (2L+1)/2 + L/2 + n_a/2 pairs (budget_map.pairs_terms('quoka_style')).
  remainder="m1u"          MomentKV-style first-order remainder, untilted (S72 11.4): O = history minus H,
                           n = |O|, k-bar = mean_O k, v-bar = mean_O v, S~ = sum_O (v - v-bar)(k - k-bar)^T; one entry
                           per query with logit log n + scale q_i.k-bar and value v-bar + scale S~ q_i / n, in the same
                           softmax as the exact part.  Sums over the history are float64 prefix sums over the block
                           grid minus the H members (never rebuilt per block).  No zero-order state, no tilt.
                           Cost per gated block: n_rows s + (new + m) dv/2 + dv/2 + L (dv+1)/2 + L m + L(L+1)/2 with
                           new = keys added since the previous gated block (= L for every block of the o = 0 grid;
                           budget_map.pairs_terms('momentkv_prefix') at d = dv).
  remainder="rk"           ResKV-style r cluster entries (S72 11.5), prefix-fit variant (strictly causal):
                           F = the last grid start <= max(cluster_fit, first gated start).  A gated block with
                           s_b <= F fits its own r centres on its history [0, s_b) (Lloyd, cluster_iters = 4
                           iterations, Euclidean, initial centres = the keys at positions floor((c + 1/2) s_b / r),
                           c = 0..r-1); a block with s_b > F uses the centres of the fit at F (keys < F keep that fit's
                           last assignment, keys >= F are assigned to the nearest centre, ties to the lowest index).
                           Per block, cluster c of O has count n_c, key mean k-bar_c and value mean v-bar_c (float64
                           running sums minus the H members); entry logit scale q_i.k-bar_c + log n_c + log g(q_i),
                           value v-bar_c; g(q) = max(0, sigmoid(12 (0.25 - p_max(q)))) with p_max the largest softmax
                           weight over H and the in-block causal keys (cluster_gate=True) or g = 1 (False).
                           Cost per gated block: n_rows s + [s_b <= F: iters r s_b / 2 (fit) | s_b > F: block r / 2
                           (assignment of the block's new keys)] + L r + L m + L(L+1)/2 (budget_map 'reskv_prefix').
  (not implemented, see docs/planning/round1/S57.md: own_topk (not triggered, S48), the tilted first-order moment
   (operator-level diagnostic only, S72 11.11), QuoKA's GQA group-mean pre-aggregation, QuoKA pure rows.)
The new remainders need a fixed / fixed_abs selector, no progressive sub-blocks and center="full"; with sel_rows
"anchors" they take any r3 anchor set ([0], @a<K>, @prev4, @b<B>) and the S73 grid options.

Original r3 documentation follows (unchanged).

anchor_gate_r3 — third revision of the anchor-gate attention backend (round-1 plan step S15).

Copied from anchor_gate.py (r2, sha256 80b25fcc…, frozen in frozen_r2/; the e2e_r2 units record
that sha) and extended.  Every configuration that r2 accepts and that the e2e_r2 runs used
(anchors [0] or [0,10,21,31]; selectors fixed/tail/pred; remainder mean/drop; N >= block)
runs through the r2 code path unchanged, so outputs are torch.equal and cost_pairs identical
(checked by tests_anchor_gate_r3.py).  Additions (all opt-in through CONFIG):

  anchors with 0 missing   score = max_{a in anchors} p_a (r2 used max(p_0, p_a...) - p_0, lines 200-202).
  negative anchors (a<0)   anchor row q[s_b + a] (a query *before* the block), scored on keys j < s_b;
                           a block with s_b + a < 0 falls back to anchors [0].  Cost rows per block
                           n_rows = |anchors U {0}| (the block-first row is always computed for the
                           tilt), 1 on fallback blocks.  QK-row-matched causal arm: [0,-1,-11,-22].
  progressive=True         anchors are sub-block starts (must contain 0, all in [0, block)); the rows
                           [a_j, a_{j+1}) select their own top-m with score = max over anchors <= a_j,
                           and get their own T/S0/mu_out (tilt still from the block-first p).
                           Selectors fixed / fixed_abs only.  Cost = same key-pair ledger as the
                           non-progressive arm with the same anchors (see COST below).
  center="remainder"       c_i = scale (q_i - q_a) . kbar_O, kbar_O = sum_{j notin H} p_a(j) k_j / T computed
                           as a direct masked sum (no cancellation); falls back to kbar when the
                           direct-sum T < CENTER_T_MIN = 1e-6.  center="full" (default) is r2.
  selector="fixed_abs"     m = min(M, s_b) with M = int(CONFIG["level"]) (fixed absolute budget).
  N < block                the first block is no longer charged twice (r2 lines 143-155 charged the
                           rows of the first block again as a "partial tail block"; outputs unchanged).
  per_layer fields         (only with log_reference and report_rows) abs_report / vrms_report per head:
                           mean over question rows of ||o_hat - o|| and of ||o_hat - o|| / RMS_i, with
                           RMS_i = sqrt(mean_{j<=i} ||v_j||^2) (causal, per head, float64 cumsum);
                           rel_report_p50/p90/p99: quantiles (linear) of the per-row relative error pooled
                           over all (head, question row) of the layer.  o is the same bf16 SDPA
                           reference as rel_report.  Old fields are computed exactly as in r2.

S73 options (round-1 plan step S73; all off by default.  With all three off every r2 and S15 arm gives
torch.equal outputs and identical stats values to the S15 version of this file, which is frozen in
code/round1/S73/frozen_r3_s15/; the only change is a few new stats keys):
  block_offset=o           0 <= o < block.  The block grid starts at o: rows [0, o+block) form the first block
                           (dense, cost L0 (L0+1)/2 with L0 = min(o+block, N)), then blocks of `block` rows start
                           at o+block, o+2 block, ...; a final block with fewer than `block` rows is dense unless
                           gate_tail.  Row i >= o+block has in-block position (i - o) mod block (block_grid() and
                           row_block_position() give the grid the gate uses).
  gate_tail=True           the final partial block (L_t < block rows, start s_t >= o+block) is gated like a full
                           block: the anchors are truncated to rows that exist (a < L_t; negative anchors always
                           exist; if none of the listed anchors exists the block-first row [0] is used), the budget
                           rule is applied to s_t, and the cost is s_t (n_rows + summary) + L_t m + L_t (L_t+1)/2
                           with n_rows = |existing anchors U {0}|.  Every layer then has forced_dense_blocks = Hq
                           (the first block only).  Needed with block_offset: a shifted grid alone puts the
                           question rows at the end of an input of length 32 k into the dense partial block.
  tail_sum="direct"        zero-order remainder by a direct masked sum, T = sum_{j notin H} p_a(j) and
                           S_out = sum_{j notin H} p_a(j) [k_j, v_j, |v_j|^2] (the kbar_O form), instead of r2's
                           T = 1 - (fp32 prefix sum over H) and S_out = total - sum_H, whose absolute error of
                           ~6e-8 becomes a relative error ~eps/T of T, S0 and mu_out when T is small (amplified by
                           e^{c_i} under center="remainder"; S15 report section 5).  Applies to the remainder
                           (T, log S0, mu_out), to the pred features and to tail_mean; the tail selector's
                           threshold test T <= tau keeps the prefix form.  "prefix" (default) is r2.

COST (key-pair ledger, same unit as r2): gated block = s_b (n_rows + summary) + L m + L(L+1)/2,
with summary = (d+1)/(2d) for mean, 0 for drop.  Progressive: the n_rows = |anchors| anchor rows,
one summary build and sum_j L_j m = L m exact pairs; the per-sub-block exact-set subtraction
(m (d_v+1)/(2d) per extra sub-block) is not charged, the same convention as r2, which does not
charge its single exact-set subtraction either.

Original r2 documentation follows (unchanged).

anchor 门控 + 零阶倾斜摘要：接入 code/fulldepth.py 全模型装置的注意力后端。

表示（每层每头，把 N 个 query 切成连续 block=32 个一块，块 b 起点 s_b，块内 L_b 个 query）：

- anchor = 块首 query q_a；anchor logits s_a(j) = scale·q_a·k_j（j < s_b），p_a = softmax(s_a)；
  H = p_a 最大的 m 个历史 key。
- 块内 query i 的 logits：对 j∈H 与块内 j≤i 用真实 scale·q_i·k_j；历史中 j∉H 的部分合并成
  一个虚拟 key，logit = log S0 + c_i，value = μ_out，其中
      S0    = Σ_{j∉H} e^{s_a(j)}
      c_i   = scale·(q_i − q_a)·k̄,  k̄ = Σ_{j<s_b} p_a(j) k_j（全历史倾斜均值）
      μ_out = Σ_{j∉H} e^{s_a(j)} v_j / S0
  remainder="drop" 时不加这个虚拟 key。
  记 T = Σ_{j∉H} p_a(j)（anchor 尾质量），则 log S0 = logsumexp(s_a) + log T，
  μ_out = Σ_{j∉H} p_a v_j / T；m ≥ s_b 时 T 强制为 0，表示退化为精确注意力。
- 数值：全程 fp32，softmax 用整行共享最大值；交付时由调用方转成 query 的 dtype（bf16）。

成本账（"pair" 为单位，1 pair = 一个 query 对一个 key 的 QK+AV，2·d = 256 MAC）：
  anchor 行            s_b
  摘要建设             s_b·(d_v+1)/(2·d)（d=d_v=128 时即 s_b·129/256；remainder="drop" 记 0）
  精算                 L_b·m_b
  块内因果             L_b·(L_b+1)/2
  dense 块（回退、起点 0 的块、末尾不足 block 的块）  L_b·s_b + L_b·(L_b+1)/2
dense 参照 exact_pairs = Σ_b (L_b·s_b + L_b(L_b+1)/2) = N(N+1)/2（每头），与 fulldepth 一致。
选择（anchor 行的排序 / 前缀和）成本不计入 cost_pairs，见 stats["cost_scope"]。

预算选择器：
  fixed  m = max(1, round(frac·s_b))，frac 由 CONFIG["level"] 给出。
  tail   取 FRACS 中最小的 frac 使 anchor 尾质量 T ≤ τ（CONFIG["level"]），否则该块 dense。
  pred   取 FRACS 中最小的 frac 使 预测 log 误差 + margin ≤ log(ε + 1e-4)（ε = CONFIG["level"]），
         否则该块 dense。预测器 CONFIG["predictor"] = {feature_names, mean, sd, coef, margin}，
         coef[0] 是截距，预测 = coef[0] + Σ_i coef[1+i]·(x_i − mean_i)/sd_i。

特征（与 claude.private/code/b4_confirm.py 同口径，去掉需要白化几何的量）：
  log_n = log s_b；log_ess = log(1/Σp_a²)；entropy = −Σ p_a log p_a；log_tail = log(T + 1e-9)；
  disp  = sqrt(Σ_{j∉H} p_a‖v_j − μ_out‖² / T) / Vmax，Vmax = max_{j≤s_b}‖v_j‖；
  amp_lin_i = scale·(q_i − q_a)·(k̄_out − k̄)，k̄_out = Σ_{j∉H} p_a k_j / T，
              对块内 L_b 个 query 取均值 amp_lin_mean 与最大 amp_lin_max；
  log_frac = log frac。
（b4 里的 amp_lin 写在白化坐标下的 u·m_out；白化矩阵在点积里成对抵消，等于这里的原坐标表达式。）

CPU 正确性：python3 code/anchor/tests_anchor_gate_r3.py（r3）；r2 原测试 tests_anchor_gate.py
"""
from __future__ import annotations

import math
import os
import sys

# 掩码校验直接复用主战役实现，保证与 oracle_cut_attention 完全一致。
_CODE_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from fulldepth import _validate_causal_mask  # noqa: E402

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
FEATURE_NAMES = ("log_n", "log_ess", "entropy", "log_tail", "disp",
                 "amp_lin_mean", "amp_lin_max", "log_frac")

# 模块级配置：与 fulldepth.STATE 的用法对应（run_unit 每个单位前重置）。
CONFIG = {
    "mode": "sdpa",          # "sdpa" = 精确臂；其他值走门控 prefill
    "block": 32,
    "selector": "fixed",     # fixed | tail | pred
    "level": 1 / 32,         # fixed→frac，tail→τ，pred→ε
    "remainder": "mean",     # mean | drop
    "predictor": None,       # pred 选择器的 ridge 参数
    "log": [],
    "prefill_layers": [],
    "decode_layers": [],
    "log_reference": True,   # 是否算 bf16 SDPA 参照（eps_del / verify_rel）
    "anchors": [0],          # 块内用于选精算集合的 query 位置；余项倾斜始终用块首（位置 0）
    "report_rows": None,     # (start, stop)：额外记录这些行的逐行相对误差均值（题级终点）
    "elem_budget": 4.0e7,    # 单个中间 fp32 张量的元素预算，用于分组
    "head_chunk": None,      # 强制 head 分组大小；None 表示按 elem_budget 自动
    # ---- r3 additions (defaults reproduce r2) ----
    "center": "full",        # full = r2 (c_i uses kbar); remainder = kbar_O with threshold fallback
    "progressive": False,    # True: anchors are sub-block starts, each sub-block selects its own set
    "causal_pad": None,      # None = auto (tail selector with anchors all <= 0); see gate_layer
    # ---- S73 options (defaults reproduce the S15 version) ----
    "block_offset": 0,       # block grid starts at this row; [0, offset+block) is the first (dense) block
    "gate_tail": False,      # True: the final partial block is gated (anchors truncated to existing rows)
    "tail_sum": "prefix",    # prefix = r2 (T = 1 - prefix sum); direct = masked sums for T and S_out
    # ---- S57 options (defaults reproduce the S73 version) ----
    "sel_rows": "anchors",   # anchors = r3 selector rows; quoka = QuoKA-style representative rows per (head, block)
    "quoka_rows": 4,         # n_a of the QuoKA-style selector (q_0 + n_a - 1 least-similar rows)
    "quoka_score": "cos",    # cos (S72 main setting) | dot (degeneracy tests only)
    "cluster_r": 16,         # remainder="rk": number of clusters r
    "cluster_gate": True,    # remainder="rk": ResKV gate on (True) / off (False)
    "cluster_fit": 2048,     # remainder="rk": N_fit (F = last grid start <= max(N_fit, first gated start))
    "cluster_iters": 4,      # remainder="rk": Lloyd iterations
}

CENTER_T_MIN = 1e-6          # center="remainder": below this direct-sum tail mass use kbar
R3_VERSION = "r3"
R3_OPTIONS = ("block_offset", "gate_tail", "tail_sum")     # S73 (runner checks for this attribute)
TAIL_SUMS = ("prefix", "direct")
S57_VERSION = "r3b"
S57_OPTIONS = ("sel_rows", "quoka_rows", "quoka_score", "cluster_r", "cluster_gate", "cluster_fit", "cluster_iters")
REMAINDERS = ("mean", "drop", "m1u", "rk")
RESKV_TAU, RESKV_ALPHA, RESKV_GMIN = 0.25, 12.0, 0.0       # S72 11.5 (ResKV v1 defaults)


def _r(x, nd=5):
    return float(f"{float(x):.{nd}g}")


def _causal_fill(scores, row_start, n_key):
    """把 scores[..., i, j] 中 j > row_start + i 的位置置 -inf（j 从 0 开始计 key 下标）。"""
    import torch
    L = scores.shape[-2]
    rows = torch.arange(L, device=scores.device).unsqueeze(1) + row_start
    cols = torch.arange(n_key, device=scores.device).unsqueeze(0)
    return scores.masked_fill(cols > rows, float("-inf"))


def _dense_block(qb, kd, vd, scale, row_start):
    """一批块的 dense 精算：qb [G,L,d]，kd/vd [G,Nk,d]（Nk = row_start + L）。"""
    import torch
    S = torch.bmm(qb, kd.transpose(1, 2)) * scale
    S = _causal_fill(S, row_start, kd.shape[1])
    S = S - S.max(dim=-1, keepdim=True).values
    w = torch.exp(S)
    return torch.bmm(w, vd) / w.sum(dim=-1, keepdim=True)


def _m_for_frac(starts, frac):
    """m = max(1, round(frac·s_b))，再截到 s_b；starts 为 int64 张量。"""
    import torch
    m = torch.round(starts.to(torch.float64) * float(frac)).to(torch.int64)
    return torch.clamp(m, min=1).minimum(starts)


def _grid(N, block, offset=0):
    """(L0, nb_full, tail_len) of the block grid used by gate_layer: first block [0, L0) with
    L0 = min(offset + block, N); nb_full = number of complete blocks counting the first one (0 when
    N < offset + block); candidate blocks start at offset + b block, b = 1 .. nb_full - 1; the final
    partial block is [offset + nb_full block, N) with tail_len rows (0 when there is none)."""
    nb_full = max(N - offset, 0) // block
    tail_len = (N - offset - nb_full * block) if nb_full > 0 else 0
    return min(offset + block, N), nb_full, tail_len


def block_grid(N, block=32, offset=0, gate_tail=False):
    """The block grid of gate_layer as a list of (start, length, kind), kind in {"first_dense",
    "gated", "tail_dense", "tail_gated"} ("gated" = candidate block: gated unless the tail/pred selector
    falls back to dense for it)."""
    L0, nb_full, tail_len = _grid(int(N), int(block), int(offset))
    rows = [(0, L0, "first_dense")]
    rows += [(offset + b * block, block, "gated") for b in range(1, nb_full)]
    if tail_len > 0:
        rows.append((offset + nb_full * block, tail_len, "tail_gated" if gate_tail else "tail_dense"))
    return rows


def row_block_position(i, N, block=32, offset=0, gate_tail=False):
    """Block of row i under block_grid: dict(block_start, block_len, pos_in_block, kind).  For a row
    of a candidate or tail block, pos_in_block = (i - offset) mod block."""
    if not 0 <= i < N:
        raise ValueError("row outside [0, N)")
    for s, L, kind in block_grid(N, block, offset, gate_tail):
        if s <= i < s + L:
            return dict(block_start=int(s), block_len=int(L), pos_in_block=int(i - s), kind=kind)
    raise AssertionError("block_grid does not cover row i")


def _kbar_remainder(p, rank, m, kk, kbar):
    """r3 centering: kbar_O = sum_{j notin H} p(j) k_j / T_d by a direct masked sum (no 1 - prefix
    cancellation); T_d = sum_{j notin H} p(j).  Where T_d < CENTER_T_MIN the full-history kbar is
    used instead.  p/rank [Hc,B2,N] (rank = position of key j in the selection order), m [Hc,B2]."""
    import torch
    out_mask = rank >= m.unsqueeze(-1).to(torch.int32)                 # j 不在 H（非历史列 p=0）
    po = p * out_mask
    Td = po.sum(dim=-1)                                                # [Hc,B2]
    num = torch.bmm(po, kk)                                            # [Hc,B2,d]
    use = Td >= CENTER_T_MIN
    kc = torch.where(use.unsqueeze(-1), num / Td.clamp_min(1e-30).unsqueeze(-1), kbar)
    return kc, Td


# ----------------------------------------------------------------------------- S57 helpers
def quoka_rows_of(qb, n_q):
    """QuoKA-style representative rows (S72 11.2 rule (b)).  qb [..., L, d] -> int64 [..., n_q]: column 0 is row 0
    (q_0, the tilt row), then the n_q - 1 rows among 1..L-1 with the lowest cosine to the block-mean query, in stable
    ascending order of that cosine (b6_baselines.quoka_reps(pure=False) written batched)."""
    import torch
    mq = qb.mean(dim=-2, keepdim=True)                                     # [...,1,d]
    dots = torch.matmul(qb, mq.transpose(-1, -2)).squeeze(-1)             # [...,L]
    cos = dots / (qb.norm(dim=-1) * mq.norm(dim=-1)).clamp_min(1e-30)
    cos[..., 0] = float("inf")                                             # row 0 is always a representative
    asc = torch.argsort(cos, dim=-1, stable=True)
    zero = torch.zeros(cos.shape[:-1] + (1,), dtype=torch.int64, device=qb.device)
    return torch.cat([zero, asc[..., :n_q - 1]], dim=-1)


def quoka_scores(qb, reps, kk, hist_ok, mode, scale):
    """QuoKA-style key scores [Hc,B2,N]: max over the representative rows of cos(q_r, k_j) (mode "cos") or of
    scale q_r.k_j (mode "dot"); keys outside the history of the block get -inf.  qb [Hc,B2,L,d], reps [Hc,B2,n_q],
    kk [Hc,N,d], hist_ok [B2,N]."""
    import torch
    Hc, B2, L, d = qb.shape
    n_q = reps.shape[-1]
    qr = torch.gather(qb, 2, reps.unsqueeze(-1).expand(Hc, B2, n_q, d))                # [Hc,B2,n_q,d]
    if mode == "cos":
        qr = qr / qr.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        kt = (kk / kk.norm(dim=-1, keepdim=True).clamp_min(1e-30)).transpose(1, 2)
    else:
        kt = kk.transpose(1, 2)
    score = None
    for r in range(n_q):
        s_r = torch.bmm(qr[:, :, r, :].contiguous(), kt)                               # [Hc,B2,N]
        if mode != "cos":
            s_r = s_r * scale
        score = s_r if score is None else torch.maximum(score, s_r)
    score.masked_fill_(~hist_ok.unsqueeze(0), float("-inf"))
    return score


def cluster_fit_F(offset, block, cluster_fit):
    """F of the ResKV-style prefix fit: the last grid start o + b block (b >= 1) that is <= max(N_fit, o + block)."""
    return offset + block * max(1, (int(cluster_fit) - offset) // block)


def cluster_fits(kk, ends, r, iters):
    """ResKV-style Lloyd k-means on history prefixes, batched over the fits.  kk [Hc,N,d] fp32; ends = ascending list of
    prefix lengths s_e.  Fit e uses the keys [0, s_e): initial centres = the keys at positions floor((c + 1/2) s_e / r),
    c = 0..r-1; each iteration assigns every key to argmin_c |C_c|^2 - 2 k.C_c (ties: lowest c) and moves every
    non-empty centre to the mean of its keys (an empty cluster keeps its centre; b6_baselines.kmeans).  Returns
    (assign int64 [Hc,E,F] = the assignment of the last iteration (entries j >= s_e are not used), C [Hc,E,r,d]),
    F = max(ends).  Sums use one-hot matmuls (no atomics), so the result is deterministic."""
    import torch
    Hc, N, d = kk.shape
    F = int(max(ends))
    dev = kk.device
    K = kk[:, :F]
    ends_t = torch.tensor([int(e) for e in ends], device=dev, dtype=torch.int64)
    pos = torch.floor((torch.arange(r, device=dev, dtype=torch.float64).unsqueeze(0) + 0.5)
                      * ends_t.unsqueeze(1).to(torch.float64) / r).to(torch.int64)          # [E,r]
    C = K[:, pos.reshape(-1)].reshape(Hc, len(ends), r, d).clone()
    valid = (torch.arange(F, device=dev).unsqueeze(0) < ends_t.unsqueeze(1)).to(K.dtype)   # [E,F]
    assign = None
    for _ in range(int(iters)):
        d2 = (C * C).sum(-1).unsqueeze(-2) - 2.0 * torch.einsum("hfd,herd->hefr", K, C)   # [Hc,E,F,r]
        assign = d2.argmin(dim=-1)                                                        # [Hc,E,F]
        del d2
        oh = torch.nn.functional.one_hot(assign, r).to(K.dtype) * valid.unsqueeze(0).unsqueeze(-1)
        cnt = oh.sum(dim=2)                                                               # [Hc,E,r]
        sums = torch.einsum("hefr,hfd->herd", oh, K)
        C = torch.where((cnt > 0).unsqueeze(-1), sums / cnt.clamp_min(1.0).unsqueeze(-1), C)
        del oh, sums
    return assign, C


def cluster_assign(kk, C):
    """Nearest centre (argmin_c |C_c|^2 - 2 k.C_c, ties: lowest c).  kk [Hc,n,d], C [Hc,r,d] -> int64 [Hc,n]."""
    import torch
    d2 = (C * C).sum(-1).unsqueeze(1) - 2.0 * torch.bmm(kk, C.transpose(1, 2))
    return d2.argmin(dim=-1)


def _grid_prefix(starts, block, head_sum, seg_sums):
    """Prefix sums at the ascending block starts of one group (consecutive starts differ by `block`):
    P[:, b] = sum over the keys [0, starts[b]).  head_sum(j0, j1) -> [Hc, *] sums over [j0, j1);
    seg_sums(j0, n) -> [Hc, n, *] sums over the n segments [j0 + i block, j0 + (i+1) block)."""
    import torch
    s1 = int(starts[0])
    base = head_sum(0, s1).unsqueeze(1)
    nb = int(starts.numel())
    if nb == 1:
        return base
    return torch.cat([base, base + torch.cumsum(seg_sums(s1, nb - 1), dim=1)], dim=1)


def m1u_history(kk, vv, starts, block):
    """MomentKV-style history sums (float64) at every start of a group: (sum_{j<s} k_j [Hc,B,d], sum v_j [Hc,B,dv],
    sum v_j k_j^T [Hc,B,dv,d])."""
    import torch
    Hc, N, d = kk.shape
    k64, v64 = kk.double(), vv.double()

    def head_sum(j0, j1):
        K, V = k64[:, j0:j1], v64[:, j0:j1]
        return torch.cat([K.sum(1), V.sum(1), torch.bmm(V.transpose(1, 2), K).reshape(Hc, -1)], dim=-1)

    def seg_sums(j0, n):
        K = k64[:, j0:j0 + n * block].reshape(Hc, n, block, d)
        V = v64[:, j0:j0 + n * block].reshape(Hc, n, block, d)
        P = torch.einsum("hsbv,hsbd->hsvd", V, K).reshape(Hc, n, -1)
        return torch.cat([K.sum(2), V.sum(2), P], dim=-1)

    X = _grid_prefix(starts, block, head_sum, seg_sums)                    # [Hc,B,2d+d*d]
    B = X.shape[1]
    return X[..., :d], X[..., d:2 * d], X[..., 2 * d:].reshape(Hc, B, d, d)


def rk_history(kk, vv, starts, block, offset, r, iters, cluster_fit):
    """ResKV-style prefix-fit clusters of one group (see the module docstring).  Returns a dict:
      hist  [Hc,B,r,1+d+dv] float64: per block, per cluster (count, sum k, sum v) over the history [0, s_b)
      early [B] bool (s_b <= F), eidx [B] int64 (index of the block's own fit, -1 for late blocks)
      assign_fit [Hc,E,Fmax] (fits' last assignments), frozen [Hc,N] (fit-F assignment for j < F, nearest centre of
      the fit-F centres for j >= F; only when a late block exists), F, n_early."""
    import torch
    Hc, N, d = kk.shape
    dev = kk.device
    F = cluster_fit_F(offset, block, cluster_fit)
    st = [int(x) for x in starts.tolist()]
    early = [s <= F for s in st]
    late_any = not all(early)
    ends = sorted(set([s for s, e in zip(st, early) if e] + ([F] if late_any else [])))
    assign_fit, C = cluster_fits(kk, ends, r, iters)                       # [Hc,E,Fm], [Hc,E,r,d]
    Fm = assign_fit.shape[-1]
    W = torch.cat([torch.ones(Hc, N, 1, device=dev, dtype=torch.float64), kk.double(), vv.double()], dim=-1)
    ends_t = torch.tensor(ends, device=dev, dtype=torch.int64)
    valid = (torch.arange(Fm, device=dev).unsqueeze(0) < ends_t.unsqueeze(1)).to(torch.float64)   # [E,Fm]
    oh = torch.nn.functional.one_hot(assign_fit, r).to(torch.float64) * valid.unsqueeze(0).unsqueeze(-1)
    fit_hist = torch.einsum("hefr,hfx->herx", oh, W[:, :Fm])              # [Hc,E,r,X]
    del oh
    pos_of = {e: i for i, e in enumerate(ends)}
    eidx = torch.tensor([pos_of[s] if e else -1 for s, e in zip(st, early)], device=dev, dtype=torch.int64)
    B = len(st)
    X = W.shape[-1]
    hist = torch.empty(Hc, B, r, X, device=dev, dtype=torch.float64)
    frozen = None
    if any(early):
        eb = torch.tensor([i for i, e in enumerate(early) if e], device=dev, dtype=torch.int64)
        hist[:, eb] = fit_hist[:, eidx[eb]]
    if late_any:
        iF = pos_of[F]
        frozen = torch.empty(Hc, N, device=dev, dtype=torch.int64)
        frozen[:, :F] = assign_fit[:, iF, :F]
        if N > F:
            frozen[:, F:] = cluster_assign(kk[:, F:], C[:, iF])
        lb = [i for i, e in enumerate(early) if not e]
        s_last = st[lb[-1]]
        nseg = (s_last - F) // block
        ohs = torch.nn.functional.one_hot(frozen[:, F:F + nseg * block], r).to(torch.float64)
        seg = torch.einsum("hsbr,hsbx->hsrx", ohs.reshape(Hc, nseg, block, r),
                           W[:, F:F + nseg * block].reshape(Hc, nseg, block, X))              # [Hc,nseg,r,X]
        cum = torch.cumsum(seg, dim=1)
        base = fit_hist[:, iF]                                                                 # [Hc,r,X]
        lb_t = torch.tensor(lb, device=dev, dtype=torch.int64)
        ci = torch.tensor([(st[i] - F) // block - 1 for i in lb], device=dev, dtype=torch.int64)
        hist[:, lb_t] = base.unsqueeze(1) + cum[:, ci]
        del ohs, seg, cum
    del W
    return dict(hist=hist, early=torch.tensor(early, device=dev), eidx=eidx, assign_fit=assign_fit, frozen=frozen,
                F=F, n_early=sum(early))


def _progressive_chunk(qb, kb, vb, kk, vv, vnorm2, p, lse, dq, hist_ok, starts, anchors, m_sel,
                       remainder, center, scale, budget, tail_direct=False):
    """r3 progressive selection for one head chunk.  Sub-blocks [a_j, a_{j+1}) (a = sorted anchors,
    a_0 = 0, last sub-block ends at block).  Sub-block j ranks history keys by
    max_{a <= a_j} p_a, keeps its own top-m (m_sel [Hc,B2]) and its own zero-order remainder
    (T_j, S0_j, mu_out_j from the block-first p).  Strictly causal: row i of sub-block j uses the
    queries of anchors <= a_j <= i, history keys j' < s_b and in-block keys j' <= i only.
    The block length is taken from qb ([Hc,B2,L,d]; L < block for a gated tail block, S73) and the anchors
    must be < L.  tail_direct (S73): T_j and S_out_j by direct masked sums.
    Returns (ob [Hc*B2, L, d], tail_acc [Hc,B2] = sum_j T_j L_j / L in float64)."""
    import torch
    Hc, B2, block, d = qb.shape
    N = kk.shape[1]
    dev = qb.device
    ninf = float("-inf")
    subs = sorted(set(int(a) for a in anchors))
    bounds = subs + [block]
    KV = torch.cat([kk, vv, vnorm2.unsqueeze(-1)], dim=-1)             # [Hc,N,2d+1]
    tot = torch.bmm(p, KV)                                             # [Hc,B2,2d+1]
    kbar = tot[..., :d]
    ob = torch.empty(Hc * B2, block, d, device=dev, dtype=torch.float32)
    qb_f = qb.reshape(Hc * B2, block, d)
    kb_f = kb.reshape(Hc * B2, block, d)
    vb_f = vb.reshape(Hc * B2, block, d)
    flat_m = m_sel.reshape(-1)
    M = int(flat_m.max())
    per = max(M * (2 * d + 2 * block + 2), 1)
    gs = max(1, int(budget // per))
    colM = torch.arange(M, device=dev)
    colB = torch.arange(block, device=dev)
    tail_acc = torch.zeros(Hc, B2, dtype=torch.float64, device=dev)
    score = None
    for j, r0 in enumerate(subs):
        r1 = bounds[j + 1]
        if r0 == 0:
            pa = p
        else:
            Aa = torch.bmm(qb[:, :, r0, :].contiguous(), kk.transpose(1, 2)) * scale
            Aa.masked_fill_(~hist_ok.unsqueeze(0), ninf)
            pa = torch.softmax(Aa, dim=-1)
            del Aa
        score = pa if score is None else torch.maximum(score, pa)
        _, sidx = torch.sort(score, dim=-1, descending=True)
        csum = None if tail_direct else p.gather(-1, sidx).cumsum(dim=-1)
        rank = torch.empty_like(sidx, dtype=torch.int32)
        rank.scatter_(-1, sidx, torch.arange(N, device=dev, dtype=torch.int32).expand_as(sidx))
        if tail_direct:                                                # S73: direct masked sums
            mask = rank >= m_sel.unsqueeze(-1).to(torch.int32)             # j not in H
            po = p * mask
            T = torch.where(m_sel >= starts.unsqueeze(0), torch.zeros_like(lse), po.sum(dim=-1))
            s_out = torch.bmm(po, KV)
            del po
        else:
            gi = (m_sel - 1).clamp_min(0).unsqueeze(-1)
            T = 1.0 - csum.gather(-1, gi).squeeze(-1)
            T = torch.where(m_sel >= starts.unsqueeze(0), torch.zeros_like(T), T.clamp_min(0.0))
            mask = rank < m_sel.unsqueeze(-1).to(torch.int32)
            s_out = tot - torch.bmm(p * mask, KV)
        Tc = T.clamp_min(1e-30)
        mu = torch.where((T > 0).unsqueeze(-1), s_out[..., d:2 * d] / Tc.unsqueeze(-1),
                         torch.zeros_like(kbar))
        logS0 = lse + torch.log(T)
        kc = kbar if center == "full" else _kbar_remainder(p, rank, m_sel, kk, kbar)[0]
        c = torch.einsum("hbld,hbd->hbl", dq[:, :, r0:r1], kc) * scale              # [Hc,B2,Lj]
        tail_acc += T.to(torch.float64) * ((r1 - r0) / block)
        del s_out, mask, csum, rank
        sidx_f = sidx.reshape(Hc * B2, N)
        logS0_f, mu_f, c_f = logS0.reshape(-1), mu.reshape(-1, d), c.reshape(Hc * B2, r1 - r0)
        cmask = colB.unsqueeze(0) > torch.arange(r0, r1, device=dev).unsqueeze(1)    # [Lj,block]
        for g0 in range(0, Hc * B2, gs):
            g = torch.arange(g0, min(g0 + gs, Hc * B2), device=dev)
            hl = torch.div(g, B2, rounding_mode="floor")
            idx = sidx_f[g][:, :M]
            kH = kk[hl.unsqueeze(1), idx]
            vH = vv[hl.unsqueeze(1), idx]
            qg = qb_f[g][:, r0:r1]
            lH = torch.bmm(qg, kH.transpose(1, 2)) * scale                           # [G,Lj,M]
            colok = colM.unsqueeze(0) < flat_m[g].unsqueeze(1)
            lH.masked_fill_(~colok.unsqueeze(1), ninf)
            lC = torch.bmm(qg, kb_f[g].transpose(1, 2)) * scale                      # [G,Lj,block]
            lC.masked_fill_(cmask, ninf)
            if remainder == "mean":
                lR = (logS0_f[g].unsqueeze(1) + c_f[g]).unsqueeze(-1)
                logits = torch.cat([lH, lC, lR], dim=-1)
                vals = torch.cat([vH, vb_f[g], mu_f[g].unsqueeze(1)], dim=1)
            else:
                logits = torch.cat([lH, lC], dim=-1)
                vals = torch.cat([vH, vb_f[g]], dim=1)
            logits = logits - logits.max(dim=-1, keepdim=True).values
            w = torch.exp(logits)
            ob[g, r0:r1] = torch.bmm(w, vals) / w.sum(dim=-1, keepdim=True)
            del kH, vH, lH, lC, logits, w, vals
        del sidx, sidx_f, logS0, mu, c
    del KV, tot, score
    return ob, tail_acc


def gate_layer(q, k, v, scale, cfg=None):
    """一层的门控注意力。q/k/v 为 [Hq,N,d] fp32（GQA 已展开）。返回 (out fp32 [Hq,N,d], stats)。"""
    import torch
    cfg = CONFIG if cfg is None else cfg
    if q.dim() != 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("gate_layer 只接受同形状的 [Hq,N,d] 自注意力张量")
    if q.dtype != torch.float32:
        raise ValueError("gate_layer 内部必须是 fp32")
    Hq, N, d = q.shape
    block = int(cfg.get("block", 32))
    remainder = cfg.get("remainder", "mean")
    selector = cfg.get("selector", "fixed")
    level = float(cfg.get("level", 1 / 32))
    if block < 2 or remainder not in REMAINDERS or selector not in ("fixed", "tail", "pred", "fixed_abs"):
        raise ValueError("非法 block / remainder / selector")
    if N < 1:
        raise ValueError("N 必须为正")
    center = cfg.get("center", "full") or "full"
    progressive = bool(cfg.get("progressive", False))
    if center not in ("full", "remainder"):
        raise ValueError("center 必须是 full 或 remainder")
    # ---- S73 options ----
    offset = int(cfg.get("block_offset", 0) or 0)
    gate_tail = bool(cfg.get("gate_tail", False))
    tail_sum = cfg.get("tail_sum", "prefix") or "prefix"
    if not 0 <= offset < block:
        raise ValueError("block_offset 必须落在 [0, block)")
    if tail_sum not in TAIL_SUMS:
        raise ValueError(f"tail_sum 必须是 {TAIL_SUMS}")
    tail_direct = tail_sum == "direct"
    anchors_cfg = [int(a) for a in (cfg.get("anchors") or [0])]
    if any(a >= block for a in anchors_cfg):
        raise ValueError("anchors 必须 < block（负值表示块首之前的行）")
    # r3 causal padding: for the data-dependent tail selector with only causal anchors (all <= 0)
    # pad the exact set of every block of a frac bucket to the grid maximum; r2 padded to the maximum
    # over the blocks currently in the bucket (kept for all other configurations, e.g. the e2e_r2 arms
    # and pred, which looks ahead through its amp_lin features anyway).
    causal_pad = cfg.get("causal_pad")
    if causal_pad is None:
        causal_pad = selector == "tail" and max(anchors_cfg) <= 0
    causal_pad = bool(causal_pad)
    abs_m = None
    if selector == "fixed_abs":
        abs_m = int(round(level))
        if abs_m < 1 or abs(level - abs_m) > 1e-9:
            raise ValueError("fixed_abs 的 level 必须是正整数 M")
    if progressive:
        if selector not in ("fixed", "fixed_abs"):
            raise ValueError("progressive 只支持 fixed / fixed_abs 选择器")
        if 0 not in anchors_cfg or any(a < 0 for a in anchors_cfg):
            raise ValueError("progressive 的 anchors 是子块起点：必须含 0 且全部落在 [0, block)")
    # ---- S57 options ----
    sel_rows = cfg.get("sel_rows", "anchors") or "anchors"
    quoka = sel_rows == "quoka"
    new_rem = remainder in ("m1u", "rk")
    if sel_rows not in ("anchors", "quoka"):
        raise ValueError("sel_rows 必须是 anchors 或 quoka")
    _ci = lambda key, dflt: int(dflt if cfg.get(key) is None else cfg.get(key))
    quoka_rows = _ci("quoka_rows", 4)
    quoka_mode = cfg.get("quoka_score", "cos") or "cos"
    rk_r = _ci("cluster_r", 16)
    rk_gate = bool(True if cfg.get("cluster_gate") is None else cfg.get("cluster_gate"))
    rk_fit = _ci("cluster_fit", 2048)
    rk_iters = _ci("cluster_iters", 4)
    if quoka or new_rem:
        if selector not in ("fixed", "fixed_abs") or progressive:
            raise ValueError("S57 选择器/余项只支持 fixed / fixed_abs，且不支持 progressive")
    if quoka:
        if anchors_cfg != [0]:
            raise ValueError("quoka 选择器不接受 anchors（代表行逐 (head, block) 动态选取）")
        if not 1 <= quoka_rows <= block or quoka_mode not in ("cos", "dot"):
            raise ValueError("quoka_rows 必须在 [1, block]，quoka_score 必须是 cos 或 dot")
    if new_rem:
        if center != "full" or tail_direct:
            raise ValueError("m1u / rk 余项不接受 center=remainder 或 tail_sum=direct（它们只作用于零阶余项）")
        if rk_r < 1 or rk_iters < 1 or rk_fit < 1:
            raise ValueError("cluster_r / cluster_iters / cluster_fit 必须为正")
    s57_diag = dict(quoka_hist=[0] * block, n_quoka=0, entry_w=0.0, entry_rows=0, gate_sum=0.0,
                    nonempty_sum=0.0, nonempty_cnt=0, rk_early=0, rk_late=0, rk_F=None)
    dev = q.device
    ninf = float("-inf")
    out = torch.zeros(Hq, N, d, device=dev, dtype=torch.float32)

    # S73: grid with offset (offset 0 = r2: L0 = min(block, N), nb_full = N // block)
    L0, nb_full, tail_len = _grid(N, block, offset)
    B2 = max(nb_full - 1, 0)                      # 候选（可门控）块数：起点 > 0 的完整块
    s_t = offset + nb_full * block                # 末尾不足 block 的块的起点（tail_len > 0 时）
    tail_gated = gate_tail and tail_len > 0       # S73：末尾残块按门控处理
    summary_pairs = (d + 1) / (2.0 * d) if remainder == "mean" else 0.0
    cost = 0.0
    exact_pairs = float(Hq) * N * (N + 1) / 2.0
    frac_hist = {f"{f:.6f}": 0 for f in FRACS}
    frac_hist["dense"] = 0
    if selector == "fixed":
        frac_hist.setdefault(f"{level:.6f}", 0)      # fixed 允许网格外的 frac，单列一项
    elif selector == "fixed_abs":
        frac_hist.setdefault(f"abs{abs_m}", 0)
    forced_dense = 0
    m_sum, m_cnt, tail_sum_acc = 0.0, 0, 0.0

    # ---- 起点 0 的块：无历史，直接因果精算（S73：长度 offset + block）----
    out[:, :L0] = _dense_block(q[:, :L0], k[:, :L0], v[:, :L0], scale, 0)
    cost += Hq * (L0 * (L0 + 1) / 2.0)
    frac_hist["dense"] += Hq
    forced_dense += Hq

    # ---- 末尾不足 block 的块：也直接 dense（S73：gate_tail 时改为门控，见下方 groups）----
    # r3: when N < block (nb_full == 0) the first block above already covers every row; r2 charged
    # the same rows a second time here (output identical, cost/frac_hist/forced_dense doubled).
    if tail_len > 0 and not tail_gated:
        out[:, s_t:] = _dense_block(q[:, s_t:], k, v, scale, s_t)
        cost += Hq * (tail_len * s_t + tail_len * (tail_len + 1) / 2.0)
        frac_hist["dense"] += Hq
        forced_dense += Hq

    # gated groups: (starts [B2g], rows per block L, anchors).  Group 1 = the full candidate blocks
    # (exactly the r2 / S15 computation when offset = 0); group 2 (S73 gate_tail) = the partial tail block
    # with the anchors that exist in it.
    groups = []
    if B2 > 0:
        starts_full = torch.arange(1, nb_full, device=dev, dtype=torch.int64) * block
        if offset:
            starts_full = starts_full + offset
        groups.append((starts_full, block, anchors_cfg))
    if tail_gated:
        anc_t = [a for a in anchors_cfg if a < tail_len] or [0]
        groups.append((torch.tensor([s_t], device=dev, dtype=torch.int64), tail_len, anc_t))

    if groups:
        m_grid = None
        vnorm2_all = (v * v).sum(dim=-1)                                           # [Hq,N]
        vmax_all = torch.cummax(torch.sqrt(vnorm2_all), dim=1).values              # [Hq,N]
        budget = float(cfg.get("elem_budget", 4.0e7))

    for starts, L, anchors in groups:
        B2g = int(starts.numel())
        r_lo, r_hi = int(starts[0]), int(starts[-1]) + L                           # rows of this group
        m_grid = torch.stack([_m_for_frac(starts, f) for f in FRACS])              # [6,B2g]
        hc = cfg.get("head_chunk") or max(1, min(Hq, int(budget // max(B2g * N, 1))))
        tri = torch.ones(L, L, dtype=torch.bool, device=dev).tril()

        for h0 in range(0, Hq, hc):
            h1 = min(h0 + hc, Hq)
            Hc = h1 - h0
            kk, vv = k[h0:h1], v[h0:h1]                                            # [Hc,N,d]
            qb = q[h0:h1, r_lo:r_hi].reshape(Hc, B2g, L, d)
            kb = kk[:, r_lo:r_hi].reshape(Hc, B2g, L, d)
            vb = vv[:, r_lo:r_hi].reshape(Hc, B2g, L, d)
            qa = qb[:, :, 0, :].contiguous()                                       # [Hc,B2g,d]
            dq = qb - qa.unsqueeze(2)                                              # [Hc,B2g,L,d]

            # ---- anchor 行（块首 anchor 给余项倾斜；多 anchor 只用于选精算集合）----
            colj = torch.arange(N, device=dev)
            hist_ok = colj.unsqueeze(0) < starts.unsqueeze(1)                      # [B2g,N]
            A = torch.bmm(qa, kk.transpose(1, 2)) * scale                          # [Hc,B2g,N]
            A.masked_fill_(~hist_ok.unsqueeze(0), ninf)
            lse = torch.logsumexp(A, dim=-1)                                       # [Hc,B2g]
            p = A.sub_(lse.unsqueeze(-1)).exp_()                                   # [Hc,B2g,N] = p_a（块首）
            del A
            neg = [a for a in anchors if a < 0]
            # r3: negative anchors use q[s_b + a]; a block with s_b + min(a) < 0 falls back to [0]
            block_ok = ((starts + min(neg)) >= 0) if neg else None                 # [B2g] or None
            n_rows_r3 = len(set(anchors) | {0})                                    # 块首行总要算（倾斜）
            nrows_vec = None                                                       # 逐块行数（仅有回退块时）
            if block_ok is not None and not bool(block_ok.all()):
                nrows_vec = torch.where(block_ok, torch.full_like(starts, n_rows_r3),
                                        torch.ones_like(starts)).to(torch.float64)

            if progressive:
                # ---- r3 progressive branch (own code path; r2 arms never enter it) ----
                if selector == "fixed":
                    m_sel = _m_for_frac(starts, level).expand(Hc, B2g).clone()
                    hist_key = f"{level:.6f}"
                else:
                    m_sel = torch.full_like(starts, abs_m).minimum(starts).expand(Hc, B2g).clone()
                    hist_key = f"abs{abs_m}"
                ob, tail_acc = _progressive_chunk(
                    qb, kb, vb, kk, vv, vnorm2_all[h0:h1], p, lse, dq, hist_ok, starts, anchors,
                    m_sel, remainder, center, scale, budget, tail_direct=tail_direct)
                n_g = Hc * B2g
                cost += float((starts.unsqueeze(0).expand(Hc, B2g).to(torch.float64)
                               * (float(n_rows_r3) + summary_pairs)).sum())
                cost += float(L * m_sel.to(torch.float64).sum())
                cost += float(n_g) * (L * (L + 1) / 2.0)
                frac_hist[hist_key] += n_g
                m_sum += float(m_sel.to(torch.float64).sum())
                m_cnt += n_g
                tail_sum_acc += float(tail_acc.sum())
                out[h0:h1, r_lo:r_hi] = ob.reshape(Hc, B2g * L, d)
                del p, ob, qb, kb, vb, dq, tail_acc
                continue

            score = p
            csum_extra = []                                                        # 其它 anchor 的尾质量前缀和
            if quoka:
                # ---- S57 QuoKA-style selector (own branch; the r3 anchor branch below is untouched) ----
                n_q = min(quoka_rows, L)
                reps = quoka_rows_of(qb, n_q)                                      # [Hc,B2g,n_q]
                score = quoka_scores(qb, reps, kk, hist_ok, quoka_mode, scale)     # [Hc,B2g,N]
                if n_q > 1:
                    hq = torch.bincount(reps[..., 1:].reshape(-1), minlength=block)[:block]
                    for i_, c_ in enumerate(hq.tolist()):
                        s57_diag["quoka_hist"][i_] += int(c_)
                s57_diag["n_quoka"] += Hc * B2g
                del reps
            elif len(anchors) > 1 or anchors[0] != 0:
                # r2 path for anchor sets that contain 0 (identical ops); r3 fix when 0 is absent:
                # score = max over the listed anchors only (r2 subtracted p_0 from max(p_0, ...)).
                score = p.clone() if 0 in anchors else None
                for a in anchors:
                    if a == 0:
                        continue
                    if a > 0:
                        qrow = qb[:, :, a, :].contiguous()
                    else:
                        qrow = q[h0:h1][:, (starts + a).clamp_min(0)].contiguous()   # [Hc,B2g,d]
                    Aa = torch.bmm(qrow, kk.transpose(1, 2)) * scale
                    Aa.masked_fill_(~hist_ok.unsqueeze(0), ninf)
                    pa = torch.softmax(Aa, dim=-1)
                    del Aa
                    if block_ok is not None:
                        pa = torch.where(block_ok.view(1, B2g, 1), pa, p)          # 回退块只用 [0]
                    score = pa if score is None else torch.maximum(score, pa)
                    csum_extra.append(pa)
            n_anchor_rows = n_rows_r3                                              # r2 臂：= len(anchors)
            if quoka:
                n_anchor_rows = min(quoka_rows, L)                                 # S57: the n_a QK rows (q_0 included)

            log_ess = -torch.log((p * p).sum(dim=-1).clamp_min(1e-30))
            entropy = -(p * torch.log(p.clamp_min(1e-30))).sum(dim=-1)

            _, sidx = torch.sort(score, dim=-1, descending=True)
            csum = p.gather(-1, sidx).cumsum(dim=-1)                               # 块首 anchor 在并集排序下的前缀质量
            csum_extra = [pa.gather(-1, sidx).cumsum(dim=-1) for pa in csum_extra]
            del score
            rank = torch.empty_like(sidx, dtype=torch.int32)
            rank.scatter_(-1, sidx, torch.arange(N, device=dev, dtype=torch.int32).expand_as(sidx))

            KV = torch.cat([kk, vv, vnorm2_all[h0:h1].unsqueeze(-1)], dim=-1)      # [Hc,N,2d+1]
            tot = torch.bmm(p, KV)                                                 # [Hc,B2g,2d+1]
            kbar = tot[..., :d]
            c_i = torch.einsum("hbld,hbd->hbl", dq, kbar) * scale                  # [Hc,B2g,L]
            vmax = vmax_all[h0:h1][:, starts].clamp_min(1e-30)                     # [Hc,B2g]

            def tail_at(m, conservative=False):
                """m [.,B2] 或 [Hc,B2] → 块首 anchor 的尾质量 T [Hc,B2]（m ≥ s_b 时强制 0）；
                conservative=True 时取所有 anchor 下尾质量的最大值（tail 选择器用）。"""
                mm = m.expand(Hc, B2g) if m.dim() == 1 else m
                gi = (mm - 1).clamp_min(0).unsqueeze(-1)
                t = 1.0 - csum.gather(-1, gi).squeeze(-1)
                if conservative:
                    for ce in csum_extra:
                        t = torch.maximum(t, 1.0 - ce.gather(-1, gi).squeeze(-1))
                return torch.where(mm >= starts.unsqueeze(0), torch.zeros_like(t), t.clamp_min(0.0))

            def sums_at(m):
                """m [Hc,B2] → 余项统计 (T, sum_out [Hc,B2,2d+1])。S73 tail_sum="direct"：两者都用
                j∉H 的直接掩码求和（不经 1 − 前缀和 / total − sum_H 的相消）。"""
                mm = m.expand(Hc, B2g) if m.dim() == 1 else m
                if tail_direct:
                    po = p * (rank >= mm.unsqueeze(-1).to(torch.int32))            # j 不在 H
                    Td = torch.where(mm >= starts.unsqueeze(0), torch.zeros_like(lse), po.sum(dim=-1))
                    return Td, torch.bmm(po, KV)
                mask = rank < mm.unsqueeze(-1).to(torch.int32)
                return tail_at(mm), tot - torch.bmm(p * mask, KV)

            # ---- 预算选择 ----
            if selector == "fixed":
                m_sel = _m_for_frac(starts, level).expand(Hc, B2g).clone()
                try:
                    sel_idx = torch.full((Hc, B2g), FRACS.index(level), device=dev, dtype=torch.int64)
                except ValueError:                    # 非网格 frac：单独记为一个桶
                    sel_idx = torch.zeros((Hc, B2g), device=dev, dtype=torch.int64)
                is_dense = torch.zeros((Hc, B2g), device=dev, dtype=torch.bool)
            elif selector == "fixed_abs":
                m_sel = torch.full_like(starts, abs_m).minimum(starts).expand(Hc, B2g).clone()
                sel_idx = torch.zeros((Hc, B2g), device=dev, dtype=torch.int64)
                is_dense = torch.zeros((Hc, B2g), device=dev, dtype=torch.bool)
            else:
                if selector == "tail":
                    ok = torch.stack([tail_at(m_grid[fi], conservative=True) <= level for fi in range(len(FRACS))])
                else:
                    pr = cfg.get("predictor")
                    if not pr:
                        raise ValueError("pred 选择器需要 CONFIG['predictor']")
                    names = list(pr["feature_names"])
                    mean = torch.as_tensor(pr["mean"], device=dev, dtype=torch.float32)
                    sd = torch.as_tensor(pr["sd"], device=dev, dtype=torch.float32).clamp_min(1e-12)
                    coef = torch.as_tensor(pr["coef"], device=dev, dtype=torch.float32)
                    if len(coef) != len(names) + 1 or len(mean) != len(names) or len(sd) != len(names):
                        raise ValueError("predictor 的 coef/mean/sd 与 feature_names 长度不匹配")
                    target = math.log(level + 1e-4) - float(pr.get("margin", 0.0))
                    log_n = torch.log(starts.to(torch.float32)).expand(Hc, B2g)
                    ok = []
                    for fi, frac in enumerate(FRACS):
                        T, s_out = sums_at(m_grid[fi])
                        Tc = T.clamp_min(1e-30)
                        k_out = s_out[..., :d] / Tc.unsqueeze(-1)
                        mu_out = s_out[..., d:2 * d] / Tc.unsqueeze(-1)
                        q2_out = s_out[..., 2 * d] / Tc
                        disp = torch.sqrt((q2_out - (mu_out * mu_out).sum(-1)).clamp_min(0.0)) / vmax
                        amp = torch.einsum("hbld,hbd->hbl", dq, k_out - kbar) * scale
                        pos = T > 0
                        disp = torch.where(pos, disp, torch.zeros_like(disp))
                        amp = torch.where(pos.unsqueeze(-1), amp, torch.zeros_like(amp))
                        fmap = {"log_n": log_n, "log_ess": log_ess, "entropy": entropy,
                                "log_tail": torch.log(T + 1e-9), "disp": disp,
                                "amp_lin_mean": amp.mean(-1), "amp_lin_max": amp.amax(-1),
                                "log_frac": torch.full_like(log_n, math.log(frac))}
                        pred = torch.full_like(log_n, float(coef[0]))
                        for ci, nm in enumerate(names):
                            if nm not in fmap:
                                raise ValueError(f"未知特征 {nm}")
                            pred = pred + coef[1 + ci] * (fmap[nm] - mean[ci]) / sd[ci]
                        ok.append(pred <= target)
                    ok = torch.stack(ok)
                any_ok = ok.any(dim=0)
                sel_idx = torch.where(any_ok, ok.to(torch.int8).argmax(dim=0).to(torch.int64),
                                      torch.zeros_like(any_ok, dtype=torch.int64))
                is_dense = ~any_ok
                m_sel = torch.gather(m_grid.unsqueeze(1).expand(len(FRACS), Hc, B2g).contiguous(),
                                     0, sel_idx.unsqueeze(0)).squeeze(0)
                m_sel = torch.where(is_dense, starts.unsqueeze(0).expand(Hc, B2g), m_sel)

            T_sel, s_out_sel = sums_at(m_sel)
            if center == "remainder":                                              # r3：k̄_O 居中
                kc, _ = _kbar_remainder(p, rank, m_sel, kk, kbar)
                c_i = torch.einsum("hbld,hbd->hbl", dq, kc) * scale
                del kc
            Tc = T_sel.clamp_min(1e-30)
            mu_out = torch.where((T_sel > 0).unsqueeze(-1),
                                 s_out_sel[..., d:2 * d] / Tc.unsqueeze(-1),
                                 torch.zeros_like(kbar))
            logS0 = lse + torch.log(T_sel)                                         # T=0 → -inf
            del tot, s_out_sel, KV

            # ---- 成本账（S73：L = 本组每块行数；完整块 L = block）----
            gated = ~is_dense
            if nrows_vec is None:                                                  # r2 表达式（逐位不变）
                cost += float((starts.unsqueeze(0).expand(Hc, B2g)[gated].to(torch.float64)
                               * (float(n_anchor_rows) + summary_pairs)).sum())
            else:                                                                  # 有回退块的负偏移 anchor
                cost += float((starts.unsqueeze(0).expand(Hc, B2g)[gated].to(torch.float64)
                               * (nrows_vec.unsqueeze(0).expand(Hc, B2g)[gated] + summary_pairs)).sum())
            cost += float(L * m_sel[gated].to(torch.float64).sum())
            cost += float(gated.sum()) * (L * (L + 1) / 2.0)
            cost += float((L * starts.unsqueeze(0).expand(Hc, B2g)[is_dense].to(torch.float64)).sum())
            cost += float(is_dense.sum()) * (L * (L + 1) / 2.0)
            # ---- S57 cost terms (key pairs = MACs / 2d; budget_map.pairs_terms of S72; every gated block) ----
            n_gated = float(gated.sum())
            if quoka:        # representative-row subselection (2L+1)d, key normalisation L d, row normalisation n_a d
                cost += n_gated * ((2 * L + 1) / 2.0 + L / 2.0 + n_anchor_rows / 2.0)
            if remainder == "m1u":
                # moment maintenance (new + m) d dv, rank-1 correction d dv, per-query S~ q and q.kbar L (d dv + d)
                first = offset + block                                          # first gated block start
                new_k = torch.where(starts == first, starts, torch.full_like(starts, block)).to(torch.float64)
                cost += float(((new_k.unsqueeze(0) + m_sel.to(torch.float64))[gated] * (d / 2.0)).sum())
                cost += n_gated * (d / 2.0 + L * (d + 1) / 2.0)
            elif remainder == "rk":
                Fg = cluster_fit_F(offset, block, rk_fit)
                st64 = starts.to(torch.float64).unsqueeze(0).expand(Hc, B2g)
                early_b = (starts <= Fg).unsqueeze(0).expand(Hc, B2g)
                fit_c = torch.where(early_b, rk_iters * rk_r * st64 / 2.0,
                                    torch.full_like(st64, block * rk_r / 2.0))
                cost += float(fit_c[gated].sum())
                cost += n_gated * (L * rk_r)
            frac_hist["dense"] += int(is_dense.sum())
            if selector == "fixed":
                frac_hist[f"{level:.6f}"] += int(gated.sum())
            elif selector == "fixed_abs":
                frac_hist[f"abs{abs_m}"] += int(gated.sum())
            else:
                for fi, f in enumerate(FRACS):
                    frac_hist[f"{f:.6f}"] += int(((sel_idx == fi) & gated).sum())
            m_sum += float(m_sel[gated].to(torch.float64).sum())
            m_cnt += int(gated.sum())
            tail_sum_acc += float(T_sel[gated].to(torch.float64).sum())

            # ---- S57: history statistics of the new remainders (float64, per (head, block)) ----
            m1u_hist = rk = None
            if remainder == "m1u":
                hk, hv, hP = m1u_history(kk, vv, starts, block)
                m1u_hist = (hk.reshape(Hc * B2g, d), hv.reshape(Hc * B2g, d), hP.reshape(Hc * B2g, d, d))
                del hk, hv, hP
            elif remainder == "rk":
                rk = rk_history(kk, vv, starts, block, offset, rk_r, rk_iters, rk_fit)
                rk["hist_f"] = rk["hist"].reshape(Hc * B2g, rk_r, -1)
                rk["eidx_f"] = rk["eidx"].unsqueeze(0).expand(Hc, B2g).reshape(-1)
                s57_diag["rk_early"] += Hc * int(rk["n_early"])
                s57_diag["rk_late"] += Hc * (B2g - int(rk["n_early"]))
                s57_diag["rk_F"] = int(rk["F"])

            # ---- 精算 ----
            ob = torch.empty(Hc * B2g, L, d, device=dev, dtype=torch.float32)
            flat_m = m_sel.reshape(-1)
            flat_sel = torch.where(is_dense, torch.full_like(sel_idx, -1), sel_idx).reshape(-1)
            sidx_f = sidx.reshape(Hc * B2g, N)
            qb_f = qb.reshape(Hc * B2g, L, d)
            kb_f = kb.reshape(Hc * B2g, L, d)
            vb_f = vb.reshape(Hc * B2g, L, d)
            logS0_f, mu_f, c_f = logS0.reshape(-1), mu_out.reshape(-1, d), c_i.reshape(-1, L)
            starts_f = starts.unsqueeze(0).expand(Hc, B2g).reshape(-1)

            for bucket in range(len(FRACS)):
                g_all = (flat_sel == bucket).nonzero(as_tuple=True)[0]
                if g_all.numel() == 0:
                    continue
                M = int(flat_m[g_all].max())
                if causal_pad:
                    # r3: data-independent padding width (largest m of this frac over all candidate
                    # blocks), so a block's output cannot depend on which *later* blocks share its
                    # bucket (r2 padding made earlier rows differ at ~1e-7 under tail@a1).
                    M = int(m_grid[bucket].max())
                per = max(M * (2 * d + 2 * L + 2), 1)
                gs = max(1, int(budget // per))
                for gi0 in range(0, g_all.numel(), gs):
                    g = g_all[gi0:gi0 + gs]
                    hl = torch.div(g, B2g, rounding_mode="floor")
                    idx = sidx_f[g][:, :M]                                          # [G,M]
                    kH = kk[hl.unsqueeze(1), idx]
                    vH = vv[hl.unsqueeze(1), idx]
                    qg = qb_f[g]
                    lH = torch.bmm(qg, kH.transpose(1, 2)) * scale                  # [G,L,M]
                    colok = torch.arange(M, device=dev).unsqueeze(0) < flat_m[g].unsqueeze(1)
                    lH.masked_fill_(~colok.unsqueeze(1), ninf)
                    lC = torch.bmm(qg, kb_f[g].transpose(1, 2)) * scale
                    lC.masked_fill_(~tri, ninf)
                    if remainder == "mean":
                        lR = (logS0_f[g].unsqueeze(1) + c_f[g]).unsqueeze(-1)       # [G,L,1]
                        logits = torch.cat([lH, lC, lR], dim=-1)
                        vals = torch.cat([vH, vb_f[g], mu_f[g].unsqueeze(1)], dim=1)
                    elif remainder == "drop":
                        logits = torch.cat([lH, lC], dim=-1)
                        vals = torch.cat([vH, vb_f[g]], dim=1)
                    elif remainder == "m1u":
                        # ---- S57 MomentKV-style first order (float64 sums; one entry per query) ----
                        cm = colok.unsqueeze(-1).to(torch.float64)
                        kHd, vHd = kH.double() * cm, vH.double() * cm                 # H members only
                        n_o = (starts_f[g] - flat_m[g]).to(torch.float64)             # [G] = |O|
                        nc = n_o.clamp_min(1.0)
                        skO = m1u_hist[0][g] - kHd.sum(1)                             # [G,d]
                        svO = m1u_hist[1][g] - vHd.sum(1)                             # [G,dv]
                        kbu = skO / nc.unsqueeze(-1)
                        vbu = svO / nc.unsqueeze(-1)
                        qd = qg.double()
                        SOq = (torch.bmm(qd, m1u_hist[2][g].transpose(1, 2))           # S_O q_i = P q_i - sum_H v (k.q)
                               - torch.bmm(torch.bmm(qd, kHd.transpose(1, 2)), vHd))  # [G,L,dv]
                        qk = torch.bmm(qd, kbu.unsqueeze(-1)).squeeze(-1)             # [G,L] = q_i.kbar
                        Stq = SOq - svO.unsqueeze(1) * qk.unsqueeze(-1)               # S~ q_i = S_O q_i - sv (kbar.q_i)
                        vE = (vbu.unsqueeze(1) + scale * Stq / nc.view(-1, 1, 1)).float()          # [G,L,dv]
                        lE = torch.where((n_o > 0.5).unsqueeze(-1), torch.log(nc).unsqueeze(-1) + scale * qk,
                                         torch.full_like(qk, ninf)).float().unsqueeze(-1)       # [G,L,1]
                        logits = torch.cat([lH, lC, lE], dim=-1)
                        logits = logits - logits.max(dim=-1, keepdim=True).values
                        w = torch.exp(logits)
                        MX = lH.shape[-1] + lC.shape[-1]
                        den = w.sum(dim=-1, keepdim=True)
                        ob[g] = (torch.bmm(w[..., :MX], torch.cat([vH, vb_f[g]], dim=1)) + w[..., MX:] * vE) / den
                        s57_diag["entry_w"] += float((w[..., MX:] / den).sum())
                        s57_diag["entry_rows"] += int(w.shape[0] * w.shape[1])
                        del kH, vH, lH, lC, logits, w, kHd, vHd, SOq, Stq, vE, lE, den
                        continue
                    else:
                        # ---- S57 ResKV-style r cluster entries of O (prefix fit; float64 sums) ----
                        a = rk["frozen"][hl.unsqueeze(1), idx] if rk["frozen"] is not None else None
                        if rk["n_early"] > 0:
                            e_g = rk["eidx_f"][g]
                            Fm = rk["assign_fit"].shape[-1]
                            a_e = rk["assign_fit"][hl.unsqueeze(1), e_g.clamp_min(0).unsqueeze(1), idx.clamp_max(Fm - 1)]
                            a = a_e if a is None else torch.where((e_g >= 0).unsqueeze(1), a_e, a)
                        oh = torch.nn.functional.one_hot(a, rk_r).to(torch.float64) * colok.unsqueeze(-1)
                        XH = torch.bmm(oh.transpose(1, 2),
                                       torch.cat([torch.ones_like(kH[..., :1]), kH, vH], dim=-1).double())
                        XO = rk["hist_f"][g] - XH                                     # [G,r,1+2d] over O
                        cnt = XO[..., 0]
                        ne = cnt > 0.5
                        cc = cnt.clamp_min(1.0)
                        kc_ = (XO[..., 1:1 + d] / cc.unsqueeze(-1)).float()
                        vc_ = (XO[..., 1 + d:] / cc.unsqueeze(-1)).float()
                        lX = torch.cat([lH, lC], dim=-1)
                        lE = (torch.bmm(qg, kc_.transpose(1, 2)) * scale
                              + torch.where(ne, torch.log(cc), torch.full_like(cc, ninf)).float().unsqueeze(1))  # [G,L,r]
                        if rk_gate:
                            mX = lX.max(dim=-1, keepdim=True).values
                            pmax = 1.0 / torch.exp(lX - mX).sum(dim=-1)              # [G,L]
                            gv = torch.clamp(torch.sigmoid(RESKV_ALPHA * (RESKV_TAU - pmax)), min=RESKV_GMIN)
                            lE = lE + torch.log(gv).unsqueeze(-1)
                            s57_diag["gate_sum"] += float(gv.to(torch.float64).sum())
                        s57_diag["nonempty_sum"] += float(ne.to(torch.float64).sum())
                        s57_diag["nonempty_cnt"] += int(ne.shape[0])
                        logits = torch.cat([lX, lE], dim=-1)
                        vals = torch.cat([vH, vb_f[g], vc_], dim=1)
                        del oh, XH, XO, kc_, vc_, lX, lE, a
                    logits = logits - logits.max(dim=-1, keepdim=True).values
                    w = torch.exp(logits)
                    ob[g] = torch.bmm(w, vals) / w.sum(dim=-1, keepdim=True)
                    if remainder == "rk":
                        MX = lH.shape[-1] + lC.shape[-1]
                        s57_diag["entry_w"] += float((w[..., MX:].sum(-1) / w.sum(-1)).sum())
                        s57_diag["entry_rows"] += int(w.shape[0] * w.shape[1])
                    del kH, vH, lH, lC, logits, w, vals

            # dense 回退：按块下标分组，历史是连续前缀，直接精算
            dense_bs = is_dense.any(dim=0).nonzero(as_tuple=True)[0]
            for b in dense_bs.tolist():
                hl = is_dense[:, b].nonzero(as_tuple=True)[0]
                s = int(starts[b])
                kd = kk[:, :s + L].index_select(0, hl)
                vd = vv[:, :s + L].index_select(0, hl)
                o = _dense_block(qb[hl, b], kd, vd, scale, s)
                ob[hl * B2g + b] = o
                del kd, vd

            out[h0:h1, r_lo:r_hi] = ob.reshape(Hc, B2g * L, d)
            del p, sidx, rank, csum, csum_extra, ob, qb, kb, vb, dq, c_i, m1u_hist, rk

    # ---- 参照与误差 ----
    deliver = cfg.get("deliver_dtype")
    delivered = out.to(deliver).float() if deliver is not None else out
    eps_del, verify_rel = [], 0.0
    rel_report, rel_report_max = [], []
    abs_report, vrms_report, rel_q = [], [], []                  # r3 新字段
    if cfg.get("log_reference", True):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.to(torch.bfloat16).unsqueeze(0), k.to(torch.bfloat16).unsqueeze(0),
            v.to(torch.bfloat16).unsqueeze(0), is_causal=True).float().squeeze(0)
        rn = ref.norm(dim=-1).clamp_min(1e-9)
        rel_rows_all = (delivered - ref).norm(dim=-1) / rn                            # [Hq,N]
        eps_del = [_r(x) for x in rel_rows_all.mean(dim=1).tolist()]
        rr = cfg.get("report_rows")
        if rr is not None:
            r0, r1 = max(0, int(rr[0])), min(N, int(rr[1]))
            if r1 > r0:
                rel_report = [_r(x) for x in rel_rows_all[:, r0:r1].mean(dim=1).tolist()]
                rel_report_max = [_r(x) for x in rel_rows_all[:, r0:r1].amax(dim=1).tolist()]
                # ---- r3 new fields (old fields above are untouched) ----
                abs_rows = (delivered[:, r0:r1] - ref[:, r0:r1]).norm(dim=-1).to(torch.float64)   # [Hq,nq]
                cum_v2 = torch.cumsum((v.to(torch.float64) ** 2).sum(dim=-1), dim=1)            # [Hq,N]
                cnt = torch.arange(r0 + 1, r1 + 1, device=dev, dtype=torch.float64)
                rms = torch.sqrt(cum_v2[:, r0:r1] / cnt).clamp_min(1e-30)                        # 逐行因果 RMS
                abs_report = [_r(x, 8) for x in abs_rows.mean(dim=1).tolist()]
                vrms_report = [_r(x, 8) for x in (abs_rows / rms).mean(dim=1).tolist()]
                pooled = rel_rows_all[:, r0:r1].reshape(-1).to(torch.float64)
                qv = torch.quantile(pooled, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64,
                                                         device=pooled.device))
                rel_q = [_r(x, 8) for x in qv.tolist()]
                del abs_rows, cum_v2, rms, pooled
        del rel_rows_all
        vs = offset + (nb_full - 1) * block if nb_full >= 1 else 0
        ve = vs + (block if nb_full >= 1 else N)
        dref = _dense_block(q[:, vs:ve], k[:, :ve], v[:, :ve], scale, vs)
        verify_rel = _r((dref - ref[:, vs:ve]).norm() / ref[:, vs:ve].norm().clamp_min(1e-30))
        del ref, dref

    n_cand = B2 + (1 if tail_gated else 0)
    stats = dict(
        layer=None, N=int(N), Hq=int(Hq), block=block, selector=selector, level=level,
        remainder=remainder,
        cost_pairs=float(cost), exact_pairs=float(exact_pairs),
        cost_frac=_r(cost / exact_pairs), fallback_frac=_r(frac_hist["dense"] / max(sum(frac_hist.values()), 1)),
        fallback_frac_candidate=_r((frac_hist["dense"] - forced_dense) / max(Hq * n_cand, 1)),
        forced_dense_blocks=int(forced_dense), frac_hist=frac_hist,
        m_mean=_r(m_sum / m_cnt) if m_cnt else 0.0,
        tail_mean=_r(tail_sum_acc / m_cnt) if m_cnt else 0.0,
        eps_del=eps_del, verify_rel=verify_rel,
        rel_report=rel_report, rel_report_max=rel_report_max, report_rows=list(cfg.get("report_rows") or []),
        anchors=list(cfg.get("anchors") or [0]),
        # ---- r3 additions (new keys only) ----
        gate_version=R3_VERSION, center=center, progressive=progressive, causal_pad=causal_pad,
        n_anchor_rows=(len(set(anchors_cfg) | {0})),
        abs_report=abs_report, vrms_report=vrms_report,
        rel_report_p50=(rel_q[0] if rel_q else None), rel_report_p90=(rel_q[1] if rel_q else None),
        rel_report_p99=(rel_q[2] if rel_q else None),
        r3_fields_note=("abs_report/vrms_report: per-head mean over report_rows of ||o_hat-o|| and "
                        "||o_hat-o||/sqrt(mean_{j<=i}||v_j||^2); rel_report_p*: linear quantiles of the "
                        "per-row relative error pooled over (head, report row); o = bf16 SDPA reference"),
        eps_del_note="对 bf16 SDPA 参照的每头逐行相对 L2 均值，含 bf16 底噪（约 1e-3 量级），不是 fp32 误差",
        verify_note="本函数 dense 路径（最后一个完整块）与 bf16 SDPA 的相对 F 范数差，同样由 bf16 底噪主导",
        cost_scope="只计因果键对与摘要建设；anchor 行的排序/前缀和（选择成本）未计入，也不是实测加速比",
        # ---- S73 additions (new keys only, appended) ----
        block_offset=offset, gate_tail=gate_tail, tail_sum=tail_sum,
        tail_block=(dict(start=int(s_t), rows=int(tail_len), gated=bool(tail_gated),
                         anchors=(sorted(set(groups[-1][2])) if tail_gated else None))
                    if tail_len > 0 else None),
        n_candidate_blocks=int(n_cand),
    )
    # ---- S57 additions (new keys only, appended) ----
    rem_family = dict(mean="zero_order", drop="drop", m1u="momentkv_style_first_order_untilted",
                      rk="reskv_style_clusters_prefix_fit")[remainder]
    er = s57_diag["entry_rows"]
    stats.update(
        s57_version=S57_VERSION, sel_rows=sel_rows, remainder_family=rem_family,
        quoka=(dict(rows=int(quoka_rows), score=quoka_mode, rule="q_0 + (n_a-1) lowest-cosine rows (S72 11.2 (b))",
                    rows_hist=list(s57_diag["quoka_hist"]), n_head_blocks=int(s57_diag["n_quoka"]))
               if quoka else None),
        cluster=(dict(r=rk_r, gate=rk_gate, fit=rk_fit, iters=rk_iters, F=s57_diag["rk_F"],
                      head_blocks_early_refit=int(s57_diag["rk_early"]), head_blocks_frozen=int(s57_diag["rk_late"]),
                      nonempty_mean=(_r(s57_diag["nonempty_sum"] / s57_diag["nonempty_cnt"])
                                     if s57_diag["nonempty_cnt"] else None),
                      gate_mean=(_r(s57_diag["gate_sum"] / er) if (rk_gate and er) else None))
                 if remainder == "rk" else None),
        entry_weight_mean=(_r(s57_diag["entry_w"] / er) if (new_rem and er) else None),
        s57_cost_note=("key pairs of budget_map.pairs_terms (S72): quoka_style / momentkv_prefix / reskv_prefix terms "
                       "added to the r3 ledger; MACs of baseline-only parts at 1 pair = 2d MACs; unweighted sums, "
                       "sorting, argmin not counted" if (quoka or new_rem) else None),
    )
    return out, stats


# ----------------------------------------------------------------------------- HF 接口
def anchor_gate_attention(module, query, key, value, attention_mask, scaling=None,
                          dropout=0.0, **kwargs):
    """AttentionInterface entry。query [B,Hq,Nq,d]，key/value [B,Hkv,Nk,d]（post-RoPE、
    已更新 cache）。返回 (attn_output [B,Nq,Hq,d]，query dtype, None)。分支与掩码校验
    与 code/fulldepth.py 的 oracle_cut_attention 一致。"""
    import torch
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    B, Hq, Nq, d = query.shape
    Nk = key.shape[2]
    if dropout != 0:
        raise ValueError("工作点测量必须关闭 dropout")
    li = int(module.layer_idx)
    CONFIG["decode_layers" if Nq == 1 else "prefill_layers"].append(li)
    if Nq == 1 or CONFIG["mode"] == "sdpa":               # decode step / exact arm
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    if B != 1 or Nq != Nk or Nq < 2:
        raise ValueError(f"只支持单条完整 prefill，实际 B={B}, Nq={Nq}, Nk={Nk}")
    if kwargs.get("is_causal", getattr(module, "is_causal", True)) is False:
        raise ValueError("压缩前向仅支持因果自注意力")
    _validate_causal_mask(attention_mask, Nq, query.device)
    Hkv = key.shape[1]
    if Hkv < 1 or Hq % Hkv or value.shape != key.shape:
        raise ValueError("GQA 维度不匹配")
    rep = Hq // Hkv
    scale = float(scaling) if scaling is not None else d ** -0.5
    kf = key[0].float()
    vf = value[0].float()
    if rep > 1:
        kf = kf.repeat_interleave(rep, dim=0)
        vf = vf.repeat_interleave(rep, dim=0)
    cfg = dict(CONFIG)
    cfg["deliver_dtype"] = query.dtype
    y, st = gate_layer(query[0].float(), kf, vf, scale, cfg)
    st["layer"] = li
    CONFIG["log"].append(st)
    out = y.permute(1, 0, 2).unsqueeze(0).to(query.dtype).contiguous()   # [1,Nq,Hq,d]
    del y, kf, vf
    return out, None


def attach(model):
    """注册接口并切换模型；掩码函数沿用 sdpa 的（缺这一步新版 HF 会静默跳过掩码生成）。"""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if getattr(model, "_anchor_gate_attached", False):
        return model
    if getattr(model.config, "model_type", None) not in ("llama", "qwen3"):
        raise ValueError("本轮只验证 Llama 与 Qwen3；其他架构需单独验证后开放")
    if getattr(model.config, "sliding_window", None) or getattr(model.config, "use_sliding_window", False):
        raise ValueError("本轮不支持 sliding-window 注意力")
    AttentionInterface.register("anchor_gate", anchor_gate_attention)
    AttentionMaskInterface.register("anchor_gate", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation("anchor_gate")
    assert model.config._attn_implementation == "anchor_gate", model.config._attn_implementation
    model._anchor_gate_attached = True
    # 让 fulldepth.run_unit 的结构门禁（"压缩臂必须安装 override"）通过；本后端不需要
    # 残差 pre-hook（不产出 resid_* 统计），因此只置标志，不注册 hook。
    model._fulldepth_attached = True
    return model


def bind_state(state):
    """把 CONFIG 的日志列表指向 fulldepth.STATE 的同名列表，使 run_unit 的逐层门禁可用。
    run_unit 每个单位会 STATE.update(log=[], ...) 重新绑定，所以必须在其后调用。"""
    CONFIG["log"] = state["log"]
    CONFIG["prefill_layers"] = state["prefill_layers"]
    CONFIG["decode_layers"] = state["decode_layers"]
    return CONFIG
