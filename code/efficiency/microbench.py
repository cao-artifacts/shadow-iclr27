#!/usr/bin/env python3
"""Component microbenchmark of the unfused anchor-gated prefill layer vs dense attention on one GPU
(round-1 plan step S45, step 1).

What is measured (one attention layer at the real shapes of the two models, batch 1, bf16 inputs):

  (a) dense causal prefill: torch SDPA with the FLASH and the CUDNN backend (EFFICIENT as a third
      reference), optional FlexAttention; FA3 only if a prebuilt wheel installs within 5 minutes
      (probed separately, see --stage probe).
  (b) anchor rows of every block: scaled Q rows of the n_a anchors x K of the history (bf16 GEMM,
      fp32 output), causal history mask, logsumexp, softmax (fp32 scores written to memory).
  (b') combine: score = max over the n_a anchor softmax rows (n_a > 1 only; S30 counts it under
      selection).
  (c) selection of the exact set: torch.topk (indices), torch.sort (indices), torch.kthvalue
      threshold (+ score >= t mask), a pure-torch two-pass 11-bit histogram threshold (+ mask), and
      the compaction of a threshold mask to M indices (cumsum + scatter), timed separately.
  (d) remainder: full-history state tot = p_a [K|V] (bf16 GEMM, fp32 out), exact-set part
      p_a(H) V(H) (bmm on the gathered set) subtracted, T = 1 - sum_H p_a, mu_out, log S0, and the
      per-query tilt c_i = scale (q_i - q_a) . kbar (the zero-order remainder of anchor_gate.py).
  (e) exact-set attention: gather of the m selected K and V rows per (head, block) with
      index_select (e1, timed alone), then (e2) FlashAttention (torch's aten flash kernel, which
      returns the logsumexp) of the L block queries over the gathered set, in-block causal part by
      bmm, the remainder key merged analytically, rows written to the output.
  dense_prefix: rows before the first gated block (block 0; and blocks with s_b <= m for the
      absolute budgets) by causal SDPA (FLASH).
  (f) anchor_gate_r3.gate_layer, the fp32 reference implementation of the paper (GQA expanded),
      only for N <= 32K, 5 repetitions.
  progressive (S15 r3, @prog4): 4 sub-blocks per block, each with its own top-m (cumulative max
      of the anchor rows up to its start), own remainder state and own gather; attention over the
      sub-block rows.  @prev4 has exactly the @a4 shapes (4 anchor rows per block, same GEMM) and
      is not timed separately.

All steps are grouped: every head of the layer at once, consecutive gated blocks in groups (target
16 groups, fewer blocks per group when a memory budget or the validity rule M_g <= s_first binds).
Within a group every block uses the group maximum M_g = max_b m_b (frac budgets: a superset of at
most ~1/16 more exact pairs, recorded as pad_factor); absolute budgets have M_g = m exactly.

Timing: CUDA events around every component inside each group, summed over groups = one "pass";
warm-up passes, then --reps passes; median and IQR over passes.  One extra pass runs under
torch.profiler to get the summed kernel time per component (no launch gaps) and the peak temporary
memory per component (allocator peak above the level at the component start).

Precision labels: bf16 inputs, fp32 accumulate everywhere; fp32 anchor scores and softmax; the
remainder GEMM casts p_a to bf16.  gate_layer runs in fp32 (label "fp32 reference").
Causality labels: n_a = 1 and progressive are strictly causal; n_a = 4 (@a4 anchors
[0,10,21,31] at L = 32) looks ahead inside the block; dense is causal.

Outputs JSON lines (one record per measurement) to --out/records.jsonl plus env.json; the report
script code/efficiency/microbench_report.py assembles results/efficiency/microbench.json.

CPU self-test (no GPU): python3 microbench.py --selftest-cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "anchor"), os.path.join(HERE, "..", "main_campaign", "code"), HERE):
    _p = os.path.normpath(_p)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)

MODELS = {
    "llama": dict(name="Llama-3.2-3B", Hq=24, Hkv=8, d=128),
    "qwen": dict(name="Qwen3-8B-Base", Hq=32, Hkv=8, d=128),
}
M_SPECS = {"N/4": dict(frac=0.25), "N/8": dict(frac=0.125), "1024": dict(m_abs=1024), "4096": dict(m_abs=4096)}
PREC = dict(
    dense="bf16 in/out, fp32 softmax accumulate (SDPA kernel)",
    anchor="bf16 GEMM with fp32 output, scale in the GEMM epilogue (baddbmm alpha, out_dtype fp32); fp32 mask/logsumexp/softmax",
    combine="fp32",
    select="fp32 scores",
    gather="bf16: one index_select of 512-byte [K|V] rows per selected key (K,V stored adjacently)",
    remainder="bf16 GEMM (p_a cast to bf16) with fp32 output; fp32 T/mu_out/log S0/tilt",
    attention="bf16 flash (fp32 logsumexp) over the gathered set; in-block part bf16 bmm fp32 out; fp32 merge",
    dense_prefix="bf16 SDPA FLASH causal",
    gate_layer="fp32 reference (anchor_gate_r3.gate_layer, GQA expanded)",
)
CAUSAL = {1: "strictly causal (block-first anchor only)",
          4: "block-internal lookahead (anchors after the block start select the set for earlier rows)",
          "prog": "strictly causal (progressive sub-blocks, @prog4)",
          "dense": "causal"}


def anchors_for(L, n_a):
    """ANCHOR_SETS of fd_anchor_run_r3 generalised to block L: round(i (L-1)/(n_a-1))."""
    if n_a == 1:
        return [0]
    return [int(round(i * (L - 1) / (n_a - 1))) for i in range(n_a)]


def m_for_frac(s, frac):
    """cost_ledger.m_for_frac / anchor_gate._m_for_frac: max(1, round(frac s)) capped at s."""
    return min(max(1, int(round(float(s) * float(frac)))), s)


# ------------------------------------------------------------------ group plan
def plan_groups(N, L, mspec, Hq, d=128, n_a_max=4, score_budget=16e9, gather_budget=16e9, target_groups=16):
    """Gated blocks b >= 1 (s_b = b L) with m_b; rows [0, prefix) are dense.  Groups of consecutive
    blocks: at most ceil(n/target_groups) blocks, M_g = max m_b <= s_first (every gathered key is a
    real history key of every block of the group), score and gather temporaries within budget."""
    spec = M_SPECS[mspec] if isinstance(mspec, str) else mspec
    nb = N // L
    blocks = []
    for b in range(1, nb):
        s = b * L
        if "m_abs" in spec:
            if s <= spec["m_abs"]:
                continue
            m = spec["m_abs"]
        else:
            m = m_for_frac(s, spec["frac"])
        blocks.append((b, s, m))
    prefix = blocks[0][1] if blocks else nb * L
    tail = N - nb * L
    groups = []
    if blocks:
        n0 = max(1, math.ceil(len(blocks) / target_groups))
        i = 0
        while i < len(blocks):
            s0 = blocks[i][1]
            j = i
            while j + 1 < len(blocks) and (j + 1 - i) < n0:
                _, ss, mm = blocks[j + 1]
                Bg = j + 2 - i
                if mm > s0:
                    break
                if Hq * Bg * ss * (4 * n_a_max + 16) > score_budget:
                    break
                if Hq * Bg * mm * 4 * d > gather_budget:
                    break
                j += 1
            grp = blocks[i:j + 1]
            groups.append(dict(b0=grp[0][0], b1=grp[-1][0] + 1, S=grp[-1][1], M=max(x[2] for x in grp),
                               ms=[x[2] for x in grp], s0=grp[0][1]))
            i = j + 1
    sum_m = sum(x[2] for x in blocks)
    sum_M = sum(g["M"] * (g["b1"] - g["b0"]) for g in groups)
    sum_s = sum(x[1] for x in blocks)
    sum_S = sum(g["S"] * (g["b1"] - g["b0"]) for g in groups)
    return dict(groups=groups, prefix_rows=prefix, tail_rows=tail, n_gated_blocks=len(blocks),
                pad_factor=(sum_M / sum_m) if sum_m else 1.0, score_range_factor=(sum_S / sum_s) if sum_s else 1.0,
                sum_m=sum_m, sum_s=sum_s)


# ------------------------------------------------------------------ timing helpers
class CompTimer:
    """Per-component timing of one pass: CUDA events (GPU) or perf_counter (CPU); optional
    record_function ranges (profiler pass) and per-component allocator peaks (memory pass)."""

    def __init__(self, dev, profile=False, memory=False):
        self.cuda = dev.type == "cuda"
        self.profile = profile
        self.memory = memory and self.cuda
        self.marks = []
        self.cur = None
        self.mem = {}
        self._rf = None

    def start(self, name):
        if self.cur is not None:
            self.stop()
        if self.memory:
            torch.cuda.reset_peak_memory_stats()
            self._base = torch.cuda.memory_allocated()
        if self.profile:
            self._rf = torch.profiler.record_function("mb::" + name)
            self._rf.__enter__()
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
        else:
            e = time.perf_counter()
        self.cur = (name, e)

    def stop(self):
        if self.cur is None:
            return
        name, e0 = self.cur
        if self.cuda:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
        else:
            e1 = time.perf_counter()
        if self.profile and self._rf is not None:
            self._rf.__exit__(None, None, None)
            self._rf = None
        if self.memory:
            pk = torch.cuda.max_memory_allocated() - self._base
            self.mem[name] = max(self.mem.get(name, 0), int(pk))
        self.marks.append((name, e0, e1))
        self.cur = None

    def totals_ms(self):
        self.stop()
        if self.cuda:
            torch.cuda.synchronize()
        out = {}
        for name, e0, e1 in self.marks:
            dt = e0.elapsed_time(e1) if self.cuda else (e1 - e0) * 1e3
            out[name] = out.get(name, 0.0) + dt
        return out


def med_iqr(xs):
    xs = sorted(xs)
    if not xs:
        return None
    if len(xs) == 1:
        return dict(median=xs[0], q1=xs[0], q3=xs[0], iqr=0.0, n=1, min=xs[0], max=xs[0])
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return dict(median=statistics.median(xs), q1=q[0], q3=q[2], iqr=q[2] - q[0], n=len(xs), min=xs[0], max=xs[-1])


def kernel_ms_from_trace(path):
    """Sum of GPU kernel (+memcpy/memset) durations inside each mb::<component> GPU annotation of a
    chrome trace exported by torch.profiler.  Returns {component: ms} or {} if the trace lacks GPU
    annotations."""
    try:
        tr = json.load(open(path))
    except Exception:  # noqa: BLE001
        return {}
    ev = tr.get("traceEvents", tr if isinstance(tr, list) else [])
    ann = [(e["ts"], e["ts"] + e.get("dur", 0), e["name"][4:]) for e in ev
           if e.get("cat") == "gpu_user_annotation" and str(e.get("name", "")).startswith("mb::")]
    ker = [(e["ts"], e.get("dur", 0)) for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not ann:
        return {}
    ann.sort()
    ker.sort()
    import bisect
    starts = [a[0] for a in ann]
    out = {}
    for ts, dur in ker:
        i = bisect.bisect_right(starts, ts) - 1
        if i >= 0 and ts <= ann[i][1] + 1e-3:
            out[ann[i][2]] = out.get(ann[i][2], 0.0) + dur / 1e3
    return out


# ------------------------------------------------------------------ primitive ops
def bmm32(a, b, alpha=None):
    """bf16 x bf16 -> fp32 output (fp32 accumulate); alpha scales in the GEMM epilogue (baddbmm with
    beta = 0), so the scaled logits are not rounded to bf16.  CPU / fp32: plain fp32 bmm."""
    if a.is_cuda and a.dtype in (torch.bfloat16, torch.float16):
        if alpha is None:
            return torch.bmm(a, b, out_dtype=torch.float32)
        z = torch.zeros((), device=a.device, dtype=torch.float32).expand(a.shape[0], a.shape[1], b.shape[2])
        return torch.baddbmm(z, a, b, beta=0.0, alpha=alpha, out_dtype=torch.float32)
    r = torch.bmm(a.float(), b.float())
    return r if alpha is None else r.mul_(alpha)


_FLASH_OK = {}


def attn_lse(q, k, v, scale, impl):
    """Softmax attention (no mask) returning (out fp32 [R,Lq,d], lse fp32 [R,Lq]).
    q [R,Lq,d], k/v [R,Lk,d] (same dtype).  impl 'flash' = aten flash kernel, 'manual' = bmm."""
    if impl == "flash":
        res = torch.ops.aten._scaled_dot_product_flash_attention(
            q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), 0.0, False, False, scale=scale)
        return res[0].squeeze(1).float(), res[1].squeeze(1)
    s = bmm32(q, k.transpose(1, 2), alpha=scale)
    lse = torch.logsumexp(s, dim=-1)
    w = torch.exp(s - lse.unsqueeze(-1))
    return bmm32(w.to(v.dtype), v) if v.dtype != torch.float32 else torch.bmm(w, v), lse


def inblock_lse(q, k, v, scale, row0):
    """Causal in-block part: q rows [row0, row0+Lq) of the block, keys [0, Lk) of the block, key j
    visible to row i iff j <= i.  Returns (out fp32, lse fp32)."""
    s = bmm32(q, k.transpose(1, 2), alpha=scale)
    Lq, Lk = q.shape[1], k.shape[1]
    rows = torch.arange(Lq, device=q.device).unsqueeze(1) + row0
    cols = torch.arange(Lk, device=q.device).unsqueeze(0)
    s.masked_fill_((cols > rows).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    w = torch.exp(s - lse.unsqueeze(-1))
    o = bmm32(w.to(v.dtype), v) if v.dtype != torch.float32 else torch.bmm(w, v)
    return o, lse


def merge3(o1, l1, o2, l2, mu, lv):
    """Merge history-exact part, in-block part and the remainder key (value mu [R,d], logit lv [R,Lq])."""
    lm = torch.maximum(torch.maximum(l1, l2), torch.nan_to_num(lv, neginf=-1e30))
    w1 = torch.exp(l1 - lm)
    w2 = torch.exp(l2 - lm)
    wv = torch.exp(lv - lm)
    num = o1 * w1.unsqueeze(-1) + o2 * w2.unsqueeze(-1) + mu.unsqueeze(1) * wv.unsqueeze(-1)
    return num / (w1 + w2 + wv).unsqueeze(-1)


def sel_topk(score, M):
    return torch.topk(score, M, dim=-1, largest=True, sorted=False).indices


def sel_sort(score, M):
    return torch.sort(score, dim=-1, descending=True).indices[..., :M]


def sel_kth(score, M):
    S = score.shape[-1]
    thr = torch.kthvalue(score, S - M + 1, dim=-1).values
    return score >= thr.unsqueeze(-1)


def sel_hist2(score, M, nbits=11):
    """Two-pass per-row histogram threshold on the fp32 bit pattern of non-negative scores (11-bit
    digits: pass 1 bits 31..21, pass 2 bits 20..10 of the boundary bucket).  Returns the mask
    score >= t with t resolved to 22 bits (the count can exceed M by ties in the last 10 bits)."""
    R, S = score.shape[0] * (score.shape[1] if score.dim() == 3 else 1), score.shape[-1]
    bits = score.reshape(R, S).contiguous().view(torch.int32)
    NB = 1 << nbits
    dev = score.device
    one = torch.ones((), device=dev, dtype=torch.int32).expand(R, S)
    # per-row histograms with scatter_add_ (torch.bincount would force a device-to-host sync)
    b1 = (bits >> 21).to(torch.int64)
    h1 = torch.zeros(R, NB, device=dev, dtype=torch.int32).scatter_add_(1, b1, one)
    cge = h1.flip(-1).cumsum(-1, dtype=torch.int32).flip(-1)
    B1 = (cge >= M).sum(-1) - 1
    nxt = (B1 + 1).clamp(max=NB - 1)
    above = torch.where(B1 + 1 < NB, cge.gather(-1, nxt.unsqueeze(1)).squeeze(1).to(torch.int64), torch.zeros_like(B1))
    need = M - above
    inb = b1 == B1.unsqueeze(1)
    b2 = ((bits >> 10) & (NB - 1)).to(torch.int64)
    h2 = torch.zeros(R, NB, device=dev, dtype=torch.int32).scatter_add_(1, b2, inb.to(torch.int32))
    cge2 = h2.flip(-1).cumsum(-1, dtype=torch.int32).flip(-1)
    B2 = (cge2 >= need.unsqueeze(1)).sum(-1) - 1
    thr = (B1 << 21) | (B2.clamp_min(0) << 10)
    mask = bits >= thr.to(torch.int32).unsqueeze(1)
    return mask.view(score.shape)


def compact(mask, M):
    """Mask [.., S] -> first M set positions [.., M] (cumsum + scatter)."""
    shp = mask.shape
    S = shp[-1]
    mk = mask.reshape(-1, S)
    pos = mk.to(torch.int32).cumsum(-1, dtype=torch.int32)
    keep = mk & (pos <= M)
    dst = torch.where(keep, pos - 1, torch.full_like(pos, M)).to(torch.int64)
    out = torch.zeros(mk.shape[0], M + 1, dtype=torch.int64, device=mask.device)
    out.scatter_(-1, dst, torch.arange(S, device=mask.device, dtype=torch.int64).expand(mk.shape[0], S))
    return out[:, :M].reshape(*shp[:-1], M)


SEL_METHODS = ("topk", "sort", "kthvalue", "hist2")


# ------------------------------------------------------------------ the unfused gated layer
def gated_layer(q, k, v, L, anchors, plan, timer, sel_methods=("topk",), attn_impl="flash",
                progressive=False, out=None, kvcat=None, sel_stats=None):
    """One layer of the anchor-gated operator (zero-order mean remainder, center = full).
    q [Hq,N,d], k/v [Hkv,N,d].  Returns out [Hq,N,d] (q dtype).  Components are timed through
    `timer`; the first entry of sel_methods produces the indices used downstream (must be an index
    method: topk or sort).  progressive=True: anchors are sub-block starts (@prog4)."""
    Hq, N, d = q.shape
    Hkv = k.shape[0]
    gq = Hq // Hkv
    dt = q.dtype
    dev = q.device
    scale = 1.0 / math.sqrt(d)
    ninf = float("-inf")
    if out is None:
        out = torch.empty_like(q)
    if kvcat is None:
        kvcat = torch.cat([k, v], dim=-1)            # [Hkv,N,2d] layout choice, built once per layer
    KVf = kvcat.reshape(Hkv * N, 2 * d)             # one 512-byte [K|V] row per key and KV head
    kvoff = (torch.arange(Hq, device=dev, dtype=torch.int64) // gq * N).view(Hq, 1, 1)
    q5 = q.view(Hkv, gq, N, d)
    n_a = len(anchors)
    anc = torch.tensor(anchors, device=dev, dtype=torch.int64)
    main = sel_methods[0]
    assert main in ("topk", "sort")

    # ---- dense prefix rows [0, P) ----
    P = plan["prefix_rows"]
    timer.start("dense_prefix")
    if P > 0:
        if dev.type == "cuda" and dt in (torch.bfloat16, torch.float16):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                o = F.scaled_dot_product_attention(q[None, :, :P], k[None, :, :P], v[None, :, :P],
                                                   is_causal=True, enable_gqa=True)
        else:   # fp32 validation path (CPU or GPU): math/efficient backend, K/V expanded
            o = F.scaled_dot_product_attention(q[None, :, :P].float(), k[None, :, :P].float().repeat_interleave(gq, 1),
                                               v[None, :, :P].float().repeat_interleave(gq, 1), is_causal=True)
        out[:, :P] = o[0].to(dt)
    tail = plan["tail_rows"]
    if tail > 0:
        s_t = N - tail
        rows = torch.arange(s_t, N, device=dev)
        o = F.scaled_dot_product_attention(q[None, :, s_t:].float(), k[None].float().repeat_interleave(gq, 1),
                                           v[None].float().repeat_interleave(gq, 1),
                                           attn_mask=(torch.arange(N, device=dev)[None, :] <= rows[:, None]))
        # (tail rows only when N is not a multiple of L; never in the S45 grid)
        out[:, s_t:] = o[0].to(dt)
    timer.stop()

    for g in plan["groups"]:
        b0, b1, S, M = g["b0"], g["b1"], g["S"], g["M"]
        Bg = b1 - b0
        R = Hq * Bg
        # ---- (b) anchor rows ----
        timer.start("anchor")
        starts = torch.arange(b0, b1, device=dev, dtype=torch.int64) * L
        rows = (starts.unsqueeze(1) + anc.unsqueeze(0)).view(-1)                      # [Bg*n_a]
        qa = q5[:, :, rows].reshape(Hkv, gq * Bg * n_a, d)
        A = bmm32(qa, k[:, :S].transpose(1, 2), alpha=scale).view(Hq, Bg, n_a, S)
        fut = torch.arange(S, device=dev).unsqueeze(0) >= starts.unsqueeze(1)          # [Bg,S] j >= s_b
        A.masked_fill_(fut.view(1, Bg, 1, S), ninf)
        lse = torch.logsumexp(A, dim=-1)                                               # [Hq,Bg,n_a]
        A.sub_(lse.unsqueeze(-1)).exp_()                                               # softmax rows
        del qa
        p0 = A[:, :, 0]
        lse0 = lse[:, :, 0].reshape(R)
        # ---- (d, part 1) full-history state: kbar and S1 of the block-first anchor ----
        timer.start("remainder")
        tot = bmm32(p0.to(dt).reshape(Hkv, gq * Bg, S) if dt != torch.float32 else p0.reshape(Hkv, gq * Bg, S),
                    kvcat[:, :S]).view(R, 2 * d)
        kbar, s1 = tot[:, :d], tot[:, d:]
        qblk = q5[:, :, b0 * L:b1 * L].reshape(R, L, d)
        c_all = (qblk - qblk[:, :1]).float() @ kbar.unsqueeze(-1)                       # [R,L,1]
        c_all = c_all.squeeze(-1) * scale
        nbL = (N // L) * L
        kin = k[:, :nbL].view(Hkv, 1, N // L, L, d)[:, :, b0:b1].expand(Hkv, gq, Bg, L, d).reshape(R, L, d)
        vin = v[:, :nbL].view(Hkv, 1, N // L, L, d)[:, :, b0:b1].expand(Hkv, gq, Bg, L, d).reshape(R, L, d)
        timer.stop()

        subs = [(0, L, 0)] if not progressive else [
            (a, (anchors[j + 1] if j + 1 < n_a else L), j) for j, a in enumerate(anchors)]
        score = None
        ob = torch.empty(R, L, d, device=dev, dtype=torch.float32)
        for (r0, r1, j) in subs:
            # ---- (b') combine ----
            if progressive:
                timer.start("combine")
                score = A[:, :, 0] if j == 0 else torch.maximum(score, A[:, :, j])
                if score.stride(-1) != 1 or not score.is_contiguous():
                    score = score.contiguous()
            else:
                if n_a > 1:
                    timer.start("combine")
                    score = A.amax(dim=2)
                else:
                    timer.start("combine")
                    score = A[:, :, 0].contiguous()
            timer.stop()
            # ---- (c) selection ----
            idx = None
            for meth in sel_methods:
                timer.start("select_" + meth)
                if meth == "topk":
                    r = sel_topk(score, M)
                elif meth == "sort":
                    r = sel_sort(score, M)
                elif meth == "kthvalue":
                    r = sel_kth(score, M)
                elif meth == "hist2":
                    r = sel_hist2(score, M)
                else:
                    raise ValueError(meth)
                timer.stop()
                if meth in ("kthvalue", "hist2"):
                    if sel_stats is not None:
                        cnt = r.reshape(R, S).sum(-1).float() / M
                        sel_stats.setdefault(meth, []).append((float(cnt.mean()), float(cnt.max()), float(cnt.min())))
                    timer.start("compact_" + meth)
                    ci = compact(r, M)
                    timer.stop()
                    del ci
                if meth == main:
                    idx = r
                else:
                    del r
            # ---- (e1) gather ----
            timer.start("gather")
            gidx = (idx + kvoff).reshape(-1)
            KVH = KVf.index_select(0, gidx).view(R, M, 2 * d)
            kH, vH = KVH[..., :d], KVH[..., d:]                  # strided views (flash accepts them)
            timer.stop()
            # ---- (d, part 2) exact-set part, T, mu_out, log S0 ----
            timer.start("remainder")
            pH = p0.gather(-1, idx).reshape(R, M)
            exv = bmm32(pH.to(dt).unsqueeze(1) if dt != torch.float32 else pH.unsqueeze(1), vH).squeeze(1)
            T = (1.0 - pH.sum(-1)).clamp_min(0.0)
            mu = torch.where((T > 0).unsqueeze(-1), (s1 - exv) / T.clamp_min(1e-30).unsqueeze(-1),
                             torch.zeros_like(exv))
            logS0 = lse0 + torch.log(T)
            lv = logS0.unsqueeze(1) + c_all[:, r0:r1]
            timer.stop()
            # ---- (e2) attention over the exact set ----
            timer.start("attention")
            qs = qblk[:, r0:r1]
            if qs.stride(-1) != 1 or not qs.is_contiguous():
                qs = qs.contiguous()
            o1, l1 = attn_lse(qs, kH, vH, scale, attn_impl)
            o2, l2 = inblock_lse(qs, kin[:, :r1], vin[:, :r1], scale, r0)
            ob[:, r0:r1] = merge3(o1, l1, o2, l2, mu, lv)
            timer.stop()
            del kH, vH, KVH, idx, gidx, pH
        timer.start("attention")
        out[:, b0 * L:b1 * L] = ob.view(Hkv, gq, Bg * L, d).reshape(Hq, Bg * L, d).to(dt)
        timer.stop()
        del A, p0, tot, ob, score
    return out


# ------------------------------------------------------------------ gate_layer reference
def gate_ref(q, k, v, L, anchors, mspec, progressive=False):
    import anchor_gate_r3 as ag
    Hq, N, d = q.shape
    gq = Hq // k.shape[0]
    spec = M_SPECS[mspec]
    cfg = dict(ag.CONFIG)
    cfg.update(block=L, remainder="mean", anchors=list(anchors), center="full", progressive=progressive,
               log=[], prefill_layers=[], decode_layers=[])
    if "frac" in spec:
        cfg.update(selector="fixed", level=spec["frac"])
    else:
        cfg.update(selector="fixed_abs", level=float(spec["m_abs"]))
    q32 = q.float()
    k32 = k.float().repeat_interleave(gq, 0)
    v32 = v.float().repeat_interleave(gq, 0)
    return (lambda: ag.gate_layer(q32, k32, v32, 1.0 / math.sqrt(d), cfg)), cfg


# ------------------------------------------------------------------ measurement drivers
def rand_qkv(Hq, Hkv, N, d, dev, dtype=torch.bfloat16, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    q = torch.randn(Hq, N, d, device=dev, dtype=torch.float32, generator=g).to(dtype)
    k = torch.randn(Hkv, N, d, device=dev, dtype=torch.float32, generator=g).to(dtype)
    v = torch.randn(Hkv, N, d, device=dev, dtype=torch.float32, generator=g).to(dtype)
    return q, k, v


def time_passes(fn, dev, reps, warmup, max_pass_s=None):
    """Run fn(timer) warmup + reps times; returns (per-component lists of ms, total list, n_reps, note)."""
    note = None
    t0 = time.time()
    for _ in range(warmup):
        tm = CompTimer(dev)
        fn(tm)
        tm.totals_ms()
    t_warm = (time.time() - t0) / max(warmup, 1)
    n = reps
    if max_pass_s is not None and t_warm * reps > max_pass_s:
        n = max(5, int(max_pass_s // max(t_warm, 1e-9)))
        n = min(n, reps)
        if n < reps:
            note = f"reps reduced from {reps} to {n}: one pass takes {t_warm:.2f} s (cap {max_pass_s:.0f} s per record)"
    comps, totals = {}, []
    for _ in range(n):
        tm = CompTimer(dev)
        fn(tm)
        r = tm.totals_ms()
        for kk, vv in r.items():
            comps.setdefault(kk, []).append(vv)
        totals.append(sum(r.values()))
    return comps, totals, n, note, t_warm


def profile_pass(fn, dev, tag, tmpdir):
    """One pass under torch.profiler (kernel-sum per component) with allocator peaks per component."""
    if dev.type != "cuda":
        return {}, {}
    path = os.path.join(tmpdir, f"trace_{tag}.json")
    tm = CompTimer(dev, profile=True, memory=True)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn(tm)
            tm.totals_ms()
        prof.export_chrome_trace(path)
        km = kernel_ms_from_trace(path)
    except Exception as e:  # noqa: BLE001
        km = {"error": repr(e)[:300]}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return km, tm.mem


class Recorder:
    def __init__(self, path):
        self.path = path
        self.done = set()
        if os.path.exists(path):
            for line in open(path):
                try:
                    r = json.loads(line)
                    self.done.add(r["key"])
                except Exception:  # noqa: BLE001
                    pass

    def has(self, key):
        return key in self.done

    def put(self, rec):
        rec["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.done.add(rec["key"])


def summarize(comps):
    return {k: med_iqr(v) for k, v in comps.items()}


def env_info(dev):
    info = dict(host=socket.gethostname(), python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                pod_id=os.environ.get("RUNPOD_POD_ID"), image=os.environ.get("RUNPOD_IMAGE_NAME"))
    if dev.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory
        try:
            info["nvidia_smi"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                 "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            info["nvidia_smi"] = repr(e)
    return info


def stage_dense(args, rec, dev):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    backends = [("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION),
                ("efficient", SDPBackend.EFFICIENT_ATTENTION)]
    for mk in args.models:
        mc = MODELS[mk]
        for N in args.N:
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            gq = mc["Hq"] // mc["Hkv"]
            for bname, be in backends:
                key = f"dense|{mk}|{N}|{bname}"
                if rec.has(key):
                    continue
                gqa_mode = "enable_gqa"
                q4, k4, v4 = q[None], k[None], v[None]

                def run(tm, q4=q4, k4=k4, v4=v4, be=be, gqa=True):
                    tm.start("dense")
                    with sdpa_kernel([be]):
                        F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=gqa)
                    tm.stop()
                err = None
                try:
                    tm = CompTimer(dev)
                    run(tm)
                    tm.totals_ms()
                    fn = run
                except Exception as e:  # noqa: BLE001
                    k4e, v4e = k4.repeat_interleave(gq, 1), v4.repeat_interleave(gq, 1)
                    gqa_mode = f"expanded K/V (enable_gqa failed: {repr(e)[:160]})"

                    def fn(tm, q4=q4, k4=k4e, v4=v4e, be=be):
                        tm.start("dense")
                        with sdpa_kernel([be]):
                            F.scaled_dot_product_attention(q4, k4, v4, is_causal=True)
                        tm.stop()
                    try:
                        tm = CompTimer(dev)
                        fn(tm)
                        tm.totals_ms()
                    except Exception as e2:  # noqa: BLE001
                        err = repr(e2)[:300]
                if err:
                    rec.put(dict(key=key, kind="dense", model=mk, N=N, backend=bname, error=err))
                    torch.cuda.empty_cache()
                    continue
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                comps, totals, n, note, _ = time_passes(fn, dev, args.reps, args.warmup)
                peak = torch.cuda.max_memory_allocated() - base
                flops = 4.0 * mc["Hq"] * mc["d"] * (N * (N + 1) / 2.0)
                st = med_iqr(comps["dense"])
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend=bname, gqa_mode=gqa_mode, ms=st,
                             n_reps=n, note=note, temp_bytes=int(peak), causal_flops=flops,
                             tflops=flops / (st["median"] * 1e-3) / 1e12, precision=PREC["dense"],
                             causality=CAUSAL["dense"]))
                print(f"[dense] {mk} N={N} {bname}: {st['median']:.3f} ms ({gqa_mode[:20]})", flush=True)
            del q, k, v
            torch.cuda.empty_cache()


def stage_sdpa_default(args, rec, dev):
    """Dense causal SDPA with torch's default backend choice, as the e2e exact arm calls it
    (transformers sdpa_attention_forward, batch 1, no padding: attention_mask None, is_causal=True,
    enable_gqa=True), plus the repeat_kv variant; records torch._fused_sdp_choice."""
    from torch.nn.attention import SDPBackend
    names = {}
    for nm in ("ERROR", "MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "OVERRIDEABLE"):
        if hasattr(SDPBackend, nm):
            names[int(getattr(SDPBackend, nm))] = nm
    for mk in args.models:
        mc = MODELS[mk]
        gq = mc["Hq"] // mc["Hkv"]
        for N in args.N:
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            for var in ("enable_gqa", "repeat_kv"):
                key = f"dense|{mk}|{N}|sdpa_default_{var}"
                if rec.has(key):
                    continue
                if var == "enable_gqa":
                    q4, k4, v4, gqa = q[None], k[None], v[None], True
                else:
                    q4, k4, v4, gqa = q[None], k[None].repeat_interleave(gq, 1), v[None].repeat_interleave(gq, 1), False
                try:
                    choice = torch._fused_sdp_choice(q4, k4, v4, None, 0.0, True, enable_gqa=gqa)
                    choice = names.get(int(choice), str(choice))
                except Exception as e:  # noqa: BLE001
                    choice = f"unknown ({repr(e)[:120]})"

                def fn(tm, q4=q4, k4=k4, v4=v4, gqa=gqa):
                    tm.start("dense")
                    F.scaled_dot_product_attention(q4, k4, v4, is_causal=True, enable_gqa=gqa)
                    tm.stop()
                comps, totals, n, note, _ = time_passes(fn, dev, args.reps, args.warmup)
                st = med_iqr(comps["dense"])
                flops = 4.0 * mc["Hq"] * mc["d"] * (N * (N + 1) / 2.0)
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend=f"sdpa_default_{var}", gqa_mode=var,
                             fused_sdp_choice=choice, ms=st, n_reps=n, note=note, causal_flops=flops,
                             tflops=flops / (st["median"] * 1e-3) / 1e12, precision=PREC["dense"], causality=CAUSAL["dense"]))
                print(f"[sdpa_default] {mk} N={N} {var}: {st['median']:.3f} ms choice={choice}", flush=True)
                del q4, k4, v4
            del q, k, v
            torch.cuda.empty_cache()


def stage_flex(args, rec, dev, deadline=float("inf")):
    if time.time() > deadline:
        print("[flex] deadline reached; skipped", flush=True)
        return
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception as e:  # noqa: BLE001
        rec.put(dict(key="flex|import", kind="flex", error=repr(e)[:300]))
        return
    cflex = torch.compile(flex_attention, dynamic=False)
    for mk in args.models:
        mc = MODELS[mk]
        for N in args.N:
            key = f"dense|{mk}|{N}|flex"
            if rec.has(key):
                continue
            if time.time() > deadline:
                return
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            try:
                t0 = time.time()
                bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, B=None, H=None, Q_LEN=N, KV_LEN=N, device="cuda",
                                       _compile=N > 65536)   # the eager mask at 128K would materialize N x N

                def fn(tm):
                    tm.start("dense")
                    cflex(q[None], k[None], v[None], block_mask=bm, enable_gqa=True)
                    tm.stop()
                tm = CompTimer(dev)
                fn(tm)
                tm.totals_ms()
                t_compile = time.time() - t0
                comps, totals, n, note, _ = time_passes(fn, dev, args.reps, args.warmup)
                st = med_iqr(comps["dense"])
                flops = 4.0 * mc["Hq"] * mc["d"] * (N * (N + 1) / 2.0)
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend="flex", gqa_mode="enable_gqa", ms=st,
                             n_reps=n, note=note, compile_s=t_compile, causal_flops=flops,
                             tflops=flops / (st["median"] * 1e-3) / 1e12, precision=PREC["dense"],
                             causality=CAUSAL["dense"]))
                print(f"[flex] {mk} N={N}: {st['median']:.3f} ms (compile {t_compile:.1f}s)", flush=True)
            except Exception as e:  # noqa: BLE001
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend="flex", error=repr(e)[:300]))
            del q, k, v
            torch.cuda.empty_cache()


def stage_fa3(args, rec, dev):
    """FA3 dense causal prefill through the prebuilt Hub kernel kernels-community/flash-attn3 (the probe
    found no pip wheel; torch's FA3 SDPA hook needs the flash_attn_interface module)."""
    k3, ver, err = None, None, None
    try:
        from kernels import get_kernel
        for kw in (dict(version=2), dict(version=1)):
            try:
                k3 = get_kernel("kernels-community/flash-attn3", **kw)
                ver = kw
                break
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:300]
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:300]
    if k3 is None:
        rec.put(dict(key="fa3|load", kind="fa3", error=err))
        return
    for mk in args.models:
        mc = MODELS[mk]
        for N in args.N:
            key = f"dense|{mk}|{N}|fa3"
            if rec.has(key):
                continue
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            qt, kt, vt = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v))   # [1,N,H,d]

            def fn(tm):
                tm.start("dense")
                k3.flash_attn_func(qt, kt, vt, causal=True)
                tm.stop()
            try:
                tm = CompTimer(dev)
                fn(tm)
                tm.totals_ms()
                comps, totals, n, note, _ = time_passes(fn, dev, args.reps, args.warmup)
                st = med_iqr(comps["dense"])
                flops = 4.0 * mc["Hq"] * mc["d"] * (N * (N + 1) / 2.0)
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend="fa3", gqa_mode="native (Hkv < Hq)",
                             kernel=f"kernels-community/flash-attn3 {ver}", ms=st, n_reps=n, note=note,
                             causal_flops=flops, tflops=flops / (st["median"] * 1e-3) / 1e12,
                             precision=PREC["dense"], causality=CAUSAL["dense"]))
                print(f"[fa3] {mk} N={N}: {st['median']:.3f} ms", flush=True)
            except Exception as e:  # noqa: BLE001
                rec.put(dict(key=key, kind="dense", model=mk, N=N, backend="fa3", error=repr(e)[:300]))
            del q, k, v, qt, kt, vt
            torch.cuda.empty_cache()


def plan_summary(plan):
    gs = plan["groups"]
    sizes = [g["b1"] - g["b0"] for g in gs]
    return dict(n_groups=len(gs), blocks_per_group=dict(min=min(sizes) if sizes else 0,
                                                         median=statistics.median(sizes) if sizes else 0,
                                                         max=max(sizes) if sizes else 0),
                max_M=max((g["M"] for g in gs), default=0), prefix_rows=plan["prefix_rows"],
                n_gated_blocks=plan["n_gated_blocks"], pad_factor=plan["pad_factor"],
                score_range_factor=plan["score_range_factor"], sum_m=plan["sum_m"], sum_s=plan["sum_s"])


def stage_grid(args, rec, dev, tmpdir, deadline):
    for N in args.N:
        for mk in args.models:
            mc = MODELS[mk]
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            kvcat = torch.cat([k, v], dim=-1)
            out = torch.empty_like(q)
            for L in args.L:
                for ms in args.m:
                    plan = plan_groups(N, L, ms, mc["Hq"], mc["d"], score_budget=args.score_budget,
                                       gather_budget=args.gather_budget, target_groups=args.target_groups)
                    ps = plan_summary(plan)
                    if not plan["groups"]:
                        continue
                    jobs = [("a1", [0], False, SEL_METHODS), ("a4", anchors_for(L, 4), False, ("topk",)),
                            ("prog4", anchors_for(L, 4), True, ("topk",))]
                    for tag, anchors, prog, meths in jobs:
                        key = f"gated|{mk}|{N}|{L}|{ms}|{tag}"
                        if rec.has(key):
                            continue
                        if time.time() > deadline:
                            print("[grid] deadline reached; stopping", flush=True)
                            return False
                        sel_stats = {}

                        def fn(tm, anchors=anchors, prog=prog, meths=meths, L=L, plan=plan):
                            gated_layer(q, k, v, L, anchors, plan, tm, sel_methods=meths, attn_impl="flash",
                                        progressive=prog, out=out, kvcat=kvcat)
                        try:
                            torch.cuda.reset_peak_memory_stats()
                            base = torch.cuda.memory_allocated()
                            comps, totals, n, note, t_pass = time_passes(fn, dev, args.reps, args.warmup,
                                                                         max_pass_s=args.max_record_s)
                            peak = torch.cuda.max_memory_allocated() - base
                            km, mem = profile_pass(fn, dev, key.replace("|", "_").replace("/", "-"), tmpdir)
                            # selection-count statistics of the threshold methods (untimed pass)
                            if "kthvalue" in meths or "hist2" in meths:
                                gated_layer(q, k, v, L, anchors, plan, CompTimer(dev), sel_methods=meths,
                                            attn_impl="flash", progressive=prog, out=out, kvcat=kvcat,
                                            sel_stats=sel_stats)
                                torch.cuda.synchronize()
                        except Exception as e:  # noqa: BLE001
                            traceback.print_exc()
                            rec.put(dict(key=key, kind="gated", model=mk, N=N, L=L, m=ms, variant=tag,
                                         error=repr(e)[:400]))
                            torch.cuda.empty_cache()
                            continue
                        n_a = len(anchors)
                        rec.put(dict(
                            key=key, kind="gated", model=mk, N=N, L=L, m=ms, variant=tag, anchors=anchors,
                            n_a=n_a, progressive=prog, sel_methods=list(meths), main_selector="topk",
                            ms_components=summarize(comps), ms_total=med_iqr(totals), n_reps=n, note=note,
                            pass_s=t_pass, kernel_ms=km, temp_bytes_by_component=mem,
                            temp_bytes_total_peak=int(peak), plan=ps,
                            sel_count_ratio={kk: dict(mean=statistics.mean(x[0] for x in vv),
                                                      max=max(x[1] for x in vv), min=min(x[2] for x in vv))
                                             for kk, vv in sel_stats.items()},
                            precision=PREC, causality=CAUSAL["prog"] if prog else CAUSAL[n_a],
                            same_shape_note=("@prev4 (anchors [0,-1,-11,-22]) has exactly these shapes (4 anchor rows "
                                             "per block, one selection); not timed separately") if (tag == "a4") else None))
                        tot = med_iqr(totals)["median"]
                        print(f"[grid] {mk} N={N} L={L} m={ms} {tag}: total {tot:.2f} ms  groups={ps['n_groups']} "
                              f"reps={n} pass={t_pass:.2f}s", flush=True)
                        torch.cuda.empty_cache()
            del q, k, v, kvcat, out
            torch.cuda.empty_cache()
    return True


def stage_ref(args, rec, dev, deadline):
    for N in [n for n in args.N if n <= args.ref_max_N]:
        for mk in args.models:
            mc = MODELS[mk]
            q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev)
            for L in args.L:
                for ms in args.m:
                    for tag, n_a, prog in (("a1", 1, False), ("a4", 4, False), ("prog4", 4, True)):
                        if prog and N > args.ref_prog_max_N:
                            continue
                        key = f"ref|{mk}|{N}|{L}|{ms}|{tag}"
                        if rec.has(key):
                            continue
                        if time.time() > deadline:
                            return False
                        anchors = anchors_for(L, n_a)
                        try:
                            call, cfg = gate_ref(q, k, v, L, anchors, ms, progressive=prog)

                            def fn(tm, call=call):
                                tm.start("gate_layer")
                                o, _ = call()
                                tm.stop()
                                del o
                            torch.cuda.reset_peak_memory_stats()
                            base = torch.cuda.memory_allocated()
                            comps, totals, n, note, t_pass = time_passes(fn, dev, args.ref_reps, 1)
                            peak = torch.cuda.max_memory_allocated() - base
                        except Exception as e:  # noqa: BLE001
                            traceback.print_exc()
                            rec.put(dict(key=key, kind="ref", model=mk, N=N, L=L, m=ms, variant=tag, error=repr(e)[:400]))
                            torch.cuda.empty_cache()
                            continue
                        st = med_iqr(comps["gate_layer"])
                        rec.put(dict(key=key, kind="ref", model=mk, N=N, L=L, m=ms, variant=tag, anchors=anchors,
                                     progressive=prog, ms=st, n_reps=n, temp_bytes=int(peak),
                                     precision=PREC["gate_layer"], causality=CAUSAL["prog"] if prog else CAUSAL[n_a],
                                     note="q/k/v cast to fp32 and K/V GQA-expanded before timing (not included)"))
                        print(f"[ref] {mk} N={N} L={L} m={ms} {tag}: {st['median']:.1f} ms", flush=True)
                        torch.cuda.empty_cache()
            del q, k, v
            torch.cuda.empty_cache()
    return True


def stage_validate(args, rec, dev):
    """Numerical check of the timed pipeline against anchor_gate_r3.gate_layer (fp32) at small N."""
    N = args.validate_N
    for mk in args.models:
        mc = MODELS[mk]
        q, k, v = rand_qkv(mc["Hq"], mc["Hkv"], N, mc["d"], dev, seed=7)
        for L in args.L:
            for ms in args.m:
                for tag, n_a, prog in (("a1", 1, False), ("a4", 4, False), ("prog4", 4, True)):
                    key = f"validate|{mk}|{N}|{L}|{ms}|{tag}"
                    if rec.has(key):
                        continue
                    anchors = anchors_for(L, n_a)
                    try:
                        call, _ = gate_ref(q, k, v, L, anchors, ms, progressive=prog)
                        ref, _ = call()
                        res = {}
                        # exact per-block m: target_groups large and validity => groups of equal m for abs
                        # budgets; frac budgets get one block per group (pad_factor 1)
                        plan = plan_groups(N, L, ms, mc["Hq"], mc["d"], target_groups=10 ** 9)
                        for mode, dtp, impl in (("fp32_manual", torch.float32, "manual"),
                                                ("bf16_flash", torch.bfloat16, "flash")):
                            o = gated_layer(q.to(dtp), k.to(dtp), v.to(dtp), L, anchors, plan, CompTimer(dev),
                                            sel_methods=("sort",) if mode == "fp32_manual" else ("topk",),
                                            attn_impl=impl, progressive=prog)
                            diff = (o.float() - ref).norm(dim=-1)
                            rel = diff / ref.norm(dim=-1).clamp_min(1e-12)
                            res[mode] = dict(max_abs=float((o.float() - ref).abs().max()), rel_row_max=float(rel.max()),
                                             rel_row_mean=float(rel.mean()), pad_factor=plan["pad_factor"],
                                             rel_fro=float((o.float() - ref).norm() / ref.norm()),
                                             frac_rows_rel_gt_0p05=float((rel > 0.05).float().mean()))
                        # timed plan (padded groups) for the record
                        plan_t = plan_groups(N, L, ms, mc["Hq"], mc["d"], score_budget=args.score_budget,
                                             gather_budget=args.gather_budget, target_groups=args.target_groups)
                        o = gated_layer(q, k, v, L, anchors, plan_t, CompTimer(dev), sel_methods=("topk",),
                                        attn_impl="flash", progressive=prog)
                        diff = (o.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
                        res["bf16_flash_timed_plan"] = dict(rel_row_max=float(diff.max()), rel_row_mean=float(diff.mean()),
                                                            pad_factor=plan_t["pad_factor"],
                                                            rel_fro=float((o.float() - ref).norm() / ref.norm()))
                        # yardstick: bf16 flash SDPA vs fp32 dense on the same inputs
                        d32 = F.scaled_dot_product_attention(q.float()[None], k.float().repeat_interleave(mc["Hq"] // mc["Hkv"], 0)[None],
                                                             v.float().repeat_interleave(mc["Hq"] // mc["Hkv"], 0)[None], is_causal=True)[0]
                        d16 = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True, enable_gqa=True)[0].float()
                        res["yardstick_bf16_sdpa_vs_fp32_dense"] = dict(rel_fro=float((d16 - d32).norm() / d32.norm()))
                        res["gate_vs_dense_fp32"] = dict(rel_fro=float((ref - d32).norm() / d32.norm()))
                        rec.put(dict(key=key, kind="validate", model=mk, N=N, L=L, m=ms, variant=tag, result=res))
                        print(f"[validate] {mk} N={N} L={L} m={ms} {tag}: " +
                              " ".join(f"{kk}:fro={vv['rel_fro']:.2e}" for kk, vv in res.items()), flush=True)
                    except Exception as e:  # noqa: BLE001
                        traceback.print_exc()
                        rec.put(dict(key=key, kind="validate", model=mk, N=N, L=L, m=ms, variant=tag, error=repr(e)[:400]))
                    torch.cuda.empty_cache()
        del q, k, v


def stage_real(args, rec, dev):
    """Selection kernels on real 16K anchor scores (captures, 2 query heads) vs random tensors of the
    same shape (2 heads, GQA expanded as in the captures)."""
    for path in args.real_files:
        tagf = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)
        cap = torch.load(path, map_location="cpu", weights_only=False)
        Q, K, V = cap["Q"].to(dev), cap["K"].to(dev), cap["V"].to(dev)
        H, N, d = Q.shape
        qr, kr, vr = rand_qkv(H, H, N, d, dev, seed=11)
        for L in args.L:
            for ms in args.m:
                plan = plan_groups(N, L, ms, H, d, score_budget=args.score_budget, gather_budget=args.gather_budget,
                                   target_groups=args.target_groups)
                if not plan["groups"]:
                    continue
                for n_a in (1, 4):
                    key = f"real|{tagf}|{L}|{ms}|a{n_a}"
                    if rec.has(key):
                        continue
                    anchors = anchors_for(L, n_a)
                    res = {}
                    for src, (q, k, v) in (("real", (Q, K, V)), ("random", (qr, kr, vr))):
                        def fn(tm, q=q, k=k, v=v, anchors=anchors, plan=plan, L=L):
                            gated_layer(q, k, v, L, anchors, plan, tm, sel_methods=SEL_METHODS, attn_impl="flash")
                        comps, totals, n, note, _ = time_passes(fn, dev, args.reps, args.warmup)
                        res[src] = {kk: med_iqr(vv) for kk, vv in comps.items() if kk.startswith(("select_", "compact_"))}
                    ratio = {kk: res["real"][kk]["median"] / res["random"][kk]["median"] for kk in res["real"]}
                    rec.put(dict(key=key, kind="real", file=tagf, N=N, heads=H, L=L, m=ms, n_a=n_a, ms=res,
                                 real_over_random=ratio, plan=plan_summary(plan), n_reps=n))
                    print(f"[real] {tagf} L={L} m={ms} a{n_a}: " +
                          " ".join(f"{kk[7:]}={vv:.2f}" for kk, vv in ratio.items() if kk.startswith("select_")), flush=True)
                    torch.cuda.empty_cache()
        del Q, K, V, qr, kr, vr
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ CPU self-test
def selftest_cpu():
    torch.manual_seed(0)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    dev = torch.device("cpu")
    ok = True
    Hq, Hkv, d = 4, 2, 32
    for N, L in ((512, 32), (1024, 128)):
        q, k, v = rand_qkv(Hq, Hkv, N, d, dev, dtype=torch.float32, seed=3)
        for ms_name, spec in (("frac1/4", dict(frac=0.25)), ("frac1/8", dict(frac=0.125)), ("abs64", dict(m_abs=64)),
                              ("abs300", dict(m_abs=300))):
            M_SPECS[ms_name] = spec
            for tag, n_a, prog in (("a1", 1, False), ("a4", 4, False), ("prog4", 4, True)):
                anchors = anchors_for(L, n_a)
                call, _ = gate_ref(q, k, v, L, anchors, ms_name, progressive=prog)
                ref, st = call()
                plan = plan_groups(N, L, ms_name, Hq, d, target_groups=10 ** 9)
                o = gated_layer(q, k, v, L, anchors, plan, CompTimer(dev), sel_methods=("sort", "topk", "kthvalue", "hist2"),
                                attn_impl="manual", progressive=prog)
                err = float((o - ref).abs().max())
                # padded plan (16 groups): superset exact sets -> small deviation, must stay finite/causal
                plan16 = plan_groups(N, L, ms_name, Hq, d, target_groups=4)
                o16 = gated_layer(q, k, v, L, anchors, plan16, CompTimer(dev), sel_methods=("topk",),
                                  attn_impl="manual", progressive=prog)
                err16 = float((o16 - ref).abs().max())
                good = err < 2e-5 and math.isfinite(err16)
                ok &= good
                print(f"N={N} L={L} {ms_name:8s} {tag:5s} exact-plan max|diff|={err:.2e}  padded-plan={err16:.2e} "
                      f"pad={plan16['pad_factor']:.3f} groups={len(plan16['groups'])} {'OK' if good else 'FAIL'}")
    # selection primitives
    s = torch.rand(6, 1000)
    s[:, 900:] = 0.0
    for M in (1, 17, 250, 899):
        top = set(map(tuple, [(r, int(c)) for r in range(6) for c in torch.topk(s[r], M).indices]))
        for name, fn in (("kth", sel_kth), ("hist2", sel_hist2)):
            mask = fn(s.view(6, 1, 1000), M).view(6, 1000)
            cnt = mask.sum(-1)
            contains = all(mask[r, c] for r, c in top)
            good = bool((cnt >= M).all()) and contains
            ok &= good
            ci = compact(mask, M)
            good2 = bool(mask.gather(-1, ci).all()) if M <= 899 else True
            ok &= good2
            print(f"select {name} M={M}: count/M max {float(cnt.max()) / M:.3f} contains-top={contains} compact-ok={good2}")
    # plan checks: validity (M_g <= s_first), pad factor
    for N in (8192, 131072):
        for L in (32, 128):
            for ms in ("N/4", "N/8", "1024", "4096"):
                for Hq in (24, 32):
                    p = plan_groups(N, L, ms, Hq)
                    good = all(g["M"] <= g["s0"] for g in p["groups"]) and p["pad_factor"] < 1.07
                    ok &= good
            print(f"plan N={N} L={L}: groups(N/4,qwen)={len(plan_groups(N, L, 'N/4', 32)['groups'])} "
                  f"pad={plan_groups(N, L, 'N/4', 32)['pad_factor']:.4f}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest-cpu", action="store_true")
    ap.add_argument("--out", default="mb_out")
    ap.add_argument("--stages", default="validate,dense,grid,ref,real")
    ap.add_argument("--models", default="llama,qwen")
    ap.add_argument("--N", default="8192,16384,32768,65536,131072")
    ap.add_argument("--L", default="32,128")
    ap.add_argument("--m", default="N/4,N/8,1024,4096")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--ref-reps", type=int, default=5)
    ap.add_argument("--ref-max-N", type=int, default=32768)
    ap.add_argument("--ref-prog-max-N", type=int, default=16384)
    ap.add_argument("--validate-N", type=int, default=4096)
    ap.add_argument("--score-budget", type=float, default=16e9)
    ap.add_argument("--gather-budget", type=float, default=16e9)
    ap.add_argument("--target-groups", type=int, default=16)
    ap.add_argument("--max-record-s", type=float, default=240.0)
    ap.add_argument("--deadline-min", type=float, default=1e9, help="stop starting new records after this many minutes")
    ap.add_argument("--real-files", default="")
    args = ap.parse_args()
    if args.selftest_cpu:
        sys.exit(0 if selftest_cpu() else 1)
    args.models = [x for x in args.models.split(",") if x]
    args.N = [int(x) for x in args.N.split(",") if x]
    args.L = [int(x) for x in args.L.split(",") if x]
    args.m = [x for x in args.m.split(",") if x]
    args.real_files = [x for x in args.real_files.split(",") if x]
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)
    tmpdir = os.path.join(args.out, "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    deadline = time.time() + args.deadline_min * 60
    json.dump(dict(env_info(dev), argv=sys.argv, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              open(os.path.join(args.out, f"env_{int(time.time())}.json"), "w"), indent=1)
    rec = Recorder(os.path.join(args.out, "records.jsonl"))
    for st in args.stages.split(","):
        t0 = time.time()
        print(f"=== stage {st} ===", flush=True)
        if st == "validate":
            stage_validate(args, rec, dev)
        elif st == "dense":
            stage_dense(args, rec, dev)
        elif st == "sdpa_default":
            stage_sdpa_default(args, rec, dev)
        elif st == "fa3":
            stage_fa3(args, rec, dev)
        elif st == "flex":
            stage_flex(args, rec, dev, deadline)
        elif st == "grid":
            stage_grid(args, rec, dev, tmpdir, deadline)
        elif st == "ref":
            stage_ref(args, rec, dev, deadline)
        elif st == "real":
            stage_real(args, rec, dev)
        print(f"=== stage {st} done in {time.time() - t0:.1f} s ===", flush=True)
    open(os.path.join(args.out, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")


if __name__ == "__main__":
    main()
