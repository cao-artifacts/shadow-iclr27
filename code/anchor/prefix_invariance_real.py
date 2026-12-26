#!/usr/bin/env python3
"""prefix_invariance_real -- token-level prefix-invariance test of the anchor-gate selectors inside a
whole model (round-1 plan step S33, parts 0a and 0b; reviews/round1_steps.md "### S33", review2 amendment).

S15 checked causality on synthetic tensors (one layer) and on tiny random models.  This script measures, in
the model itself, whether the attention outputs and the key/value cache of the rows of one 32-query block
depend on the prompt tokens that come later in the same block, under four selectors:

  fixed_mean_1/4          one anchor (block-first row)                         strictly causal
  fixed_mean_1/4@a4       rows 0, 10, 21, 31 of the block (look-ahead)          NOT causal
  fixed_mean_1/4@prev4    block-first row + rows 31, 21, 10 of the previous block strictly causal
  fixed_mean_1/4@prog4    progressive sub-blocks [0,10),[10,21),[21,31),[31,32) strictly causal
  (+ exact, SDPA, as a control)

Protocol (fixed before any GPU run; no randomness):
  * perturbed block: the 32-row block that contains the body midpoint floor((body_start + body_stop) / 2);
    if it overlaps a definition span or the question rows [question_start, N), move to the next block until
    it overlaps neither.  It must be a gated full block (start >= 32, start + 64 <= 32 * floor(N / 32), so
    the next block is a full gated block too).
  * perturbation: the tokens at in-block positions 22..31 are replaced by the tokens at the same offsets of
    a fixed filler donor block: the first block start s = 32 k >= max(32, body_start) (k increasing) that
    overlaps no definition span and not the question, is not the perturbed block, and whose tokens at
    offsets 22..31 differ from the perturbed block's at all 10 positions.
  * per arm: run A (original prompt), run A2 (original prompt again: run-to-run noise), run B (perturbed);
    prefill only (one forward over the whole prompt), log_reference=False.
  * captured in every layer l (0-based) for the rows of the previous, the perturbed and the next block:
      attention output = the input of o_proj [rows, Hq*d] (per head: [Hq, d]);
      key, value       = post-RoPE key/value [Hkv, rows, d] as passed to the attention function (= the KV
                         cache entries of those rows).
    Relative change of a row = max over heads of ||x_B - x_A|| / ||x_A||.  Row groups of the perturbed
    block: row 0 (control), non-anchor rows 1-9 and 11-20, anchor rows 10 and 21, perturbed rows 22-31;
    plus the previous block (all arms must leave it unchanged) and the next block (descriptive).
  * selection sets of the perturbed block, recomputed from the captured q/k of every layer with the gate's
    scoring (block-first p_0 = exp(A - logsumexp A) over the history j < s_b, other anchor rows by softmax,
    score = max over the arm's anchor rows, top-m of a descending sort over all N columns, m = round(s_b/4)):
    |H delta H'| / m per head, mean and max over heads; @prog4 one set per sub-block.  (A recomputation,
    checked against the gate's own output on random tensors in --tiny mode.)

Verdicts (spec acceptance (b), (c)):
  causal arms (and exact): rows 0-21 of the perturbed block and the whole previous block are bit-identical in
    every layer for the attention output, K and V, or differ by no more than the run-to-run noise (A vs A2);
    the sets of the sub-blocks that start at or before row 21 are unchanged.
  @a4: rows 1-21 -- attention output changes in layer 0; K/V unchanged in layer 0 and changed from layer 1
    on; row 0 only at rounding level (layer 0: every element within one bf16 ulp in a bf16 model, <= 1e-5
    relative in the fp32 tiny models).

Modes
  --tiny   (0a, CPU)  tiny random Llama and Qwen3 models (fp32) + a single-layer check that the recomputed
           selection sets are the ones the gate uses.  Exit 0 iff every check passes.
  --real   (0b, GPU)  python prefix_invariance_real.py --real --base <dir with wl/<run>> --run fd_llama3b_16k
           --seqs niah_0,niah_1 --out <json> [--device cuda]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import socket
import sys
import time

import numpy as np

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
if SELF_DIR not in sys.path:
    sys.path.insert(0, SELF_DIR)

ARMS = ["exact", "fixed_mean_1/4", "fixed_mean_1/4@a4", "fixed_mean_1/4@prev4", "fixed_mean_1/4@prog4"]
CAUSAL = ("exact", "fixed_mean_1/4", "fixed_mean_1/4@prev4", "fixed_mean_1/4@prog4")
LOOKAHEAD = ("fixed_mean_1/4@a4",)
BLOCK = 32
PERT = list(range(22, 32))
GROUPS = {"row0": [0],
          "nonanchor_1_9_11_20": list(range(1, 10)) + list(range(11, 21)),
          "anchor_10_21": [10, 21],
          "rows_1_21": list(range(1, 22)),
          "rows_0_21": list(range(0, 22)),
          "perturbed_22_31": list(range(22, 32))}
BF16_ULP_REL = 2.0 ** -7          # one bf16 ulp relative to the value (worst case, values in [2^e, 2^(e+1)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- block choice
def _spans(mrow):
    sp = mrow.get("definition_spans") or []
    if isinstance(sp, str):
        sp = ast.literal_eval(sp)
    return [(int(s["start"]), int(s["stop"])) for s in sp]


def _overlaps(a0, a1, spans):
    return any(a0 < s1 and s0 < a1 for s0, s1 in spans)


def choose_blocks(ids, mrow, block=BLOCK):
    """(perturbed block start, donor block start, info) by the fixed rule in the module docstring."""
    n = int(len(ids))
    q0 = int(mrow.get("question_start", n))
    bs, be = int(mrow.get("body_start", 0)), int(mrow.get("body_stop", q0))
    forbidden = _spans(mrow) + [(q0, n)]
    last_ok = (n // block) * block - 2 * block          # start + 64 <= floor(N/32)*32
    mid = (bs + be) // 2
    s = (mid // block) * block
    moved = 0
    while _overlaps(s, s + block, forbidden) or s < block:
        s += block
        moved += 1
    if s > last_ok:
        raise ValueError(f"no admissible perturbed block (start {s} > {last_ok})")
    tgt = np.asarray(ids[s + PERT[0]:s + PERT[-1] + 1])
    d = ((max(block, bs) + block - 1) // block) * block
    while True:
        if d + block > q0:
            raise ValueError("no admissible donor block")
        if d != s and not _overlaps(d, d + block, forbidden):
            don = np.asarray(ids[d + PERT[0]:d + PERT[-1] + 1])
            if bool((don != tgt).all()):
                break
        d += block
    info = dict(body_start=bs, body_stop=be, body_mid=mid, block_of_mid=(mid // block) * block,
                moved_blocks=moved, perturbed_block=[s, s + block], donor_block=[d, d + block],
                perturbed_positions=[s + PERT[0], s + PERT[-1]], question_start=q0, N=n,
                definition_spans=[list(x) for x in _spans(mrow)])
    return s, d, info


def perturb(ids, s, d):
    x2 = np.array(ids, copy=True)
    x2[s + PERT[0]:s + PERT[-1] + 1] = np.asarray(ids)[d + PERT[0]:d + PERT[-1] + 1]
    return x2


# ----------------------------------------------------------------------------- selection recomputation
def block_sets(q, k, scale, s0, anchors, frac, progressive):
    """Selection sets of the block starting at s0, recomputed with the gate's scoring.
    q, k: [Hq, N, d] fp32 (GQA expanded).  Returns (m, {set_name: LongTensor [Hq, m] sorted}, any_future)."""
    import torch
    import anchor_gate_r3 as G
    Hq, N, d = q.shape
    dev = q.device
    hist_ok = torch.arange(N, device=dev) < s0

    def logits(r):
        A = torch.bmm(q[:, r:r + 1, :].contiguous(), k.transpose(1, 2)) * scale      # [Hq,1,N]
        return A.masked_fill_(~hist_ok.view(1, 1, N), float("-inf"))

    def p_first():
        A = logits(s0)
        lse = torch.logsumexp(A, dim=-1)
        return A.sub_(lse.unsqueeze(-1)).exp_()[:, 0]

    def p_other(r):
        return torch.softmax(logits(r), dim=-1)[:, 0]

    m = int(G._m_for_frac(torch.tensor([s0], dtype=torch.int64), frac)[0])
    out, fut = {}, False
    if progressive:
        score = None
        for a in sorted(set(int(x) for x in anchors)):
            pa = p_first() if a == 0 else p_other(s0 + a)
            score = pa if score is None else torch.maximum(score, pa)
            _, sidx = torch.sort(score, dim=-1, descending=True)
            top = sidx[:, :m]
            fut = fut or bool((top >= s0).any())
            out[f"sub{a}"] = torch.sort(top, dim=-1).values.cpu()
    else:
        score = p_first()
        for a in anchors:
            if a == 0:
                continue
            score = torch.maximum(score, p_other(s0 + a))
        _, sidx = torch.sort(score, dim=-1, descending=True)
        top = sidx[:, :m]
        fut = bool((top >= s0).any())
        out["set"] = torch.sort(top, dim=-1).values.cpu()
    return m, out, fut


def set_change(a, b, m):
    """|H delta H'| / m per head for index tensors [Hq, m]."""
    import torch
    res = []
    for h in range(a.shape[0]):
        inter = np.intersect1d(a[h].numpy(), b[h].numpy(), assume_unique=True).size
        res.append(2.0 * (m - inter) / m)
    return torch.tensor(res, dtype=torch.float64)


# ----------------------------------------------------------------------------- capture
class Capture:
    """Hooks: o_proj input (attention output) and the attention function's post-RoPE key/value for rows
    [s0 - 32, s0 + 64); the recomputed selection sets of the block at s0 (gated arms)."""

    def __init__(self, model, gate, s0, spec):
        self.model, self.gate, self.s0, self.spec = model, gate, int(s0), spec
        self.lo, self.hi = self.s0 - BLOCK, self.s0 + 2 * BLOCK
        self.attn, self.k, self.v, self.sets, self.m, self.future = {}, {}, {}, {}, None, False
        self.handles = []
        for li, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.o_proj.register_forward_pre_hook(self._pre(li)))

    def _pre(self, li):
        def fn(mod, args):
            x = args[0]
            if x.shape[1] > 1:
                self.attn[li] = x[0, self.lo:self.hi].detach().float().cpu()
        return fn

    def on_attn(self, module, query, key, value, scaling):
        import torch
        li = int(module.layer_idx)
        self.k[li] = key[0, :, self.lo:self.hi].detach().float().cpu()
        self.v[li] = value[0, :, self.lo:self.hi].detach().float().cpu()
        sp = self.spec
        if sp["mode"] == "cut":
            Hq, d = query.shape[1], query.shape[3]
            rep = Hq // key.shape[1]
            with torch.no_grad():
                q = query[0].float()
                k = key[0].float()
                if rep > 1:
                    k = k.repeat_interleave(rep, dim=0)
                scale = float(scaling) if scaling is not None else d ** -0.5
                m, sets, fut = block_sets(q, k, scale, self.s0, sp["anchors"], float(sp["level"]),
                                          bool(sp["progressive"]))
            self.m, self.sets[li] = m, sets
            self.future = self.future or fut

    def close(self):
        for h in self.handles:
            h.remove()


def install(model, gate, holder):
    """attach the gate and register a wrapper under the same interface name that feeds the capture."""
    from transformers import AttentionInterface
    gate.attach(model)

    def wrapped(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        cap = holder.get("cap")
        if cap is not None and query.shape[2] > 1:
            cap.on_attn(module, query, key, value, scaling)
        return gate.anchor_gate_attention(module, query, key, value, attention_mask, scaling=scaling,
                                          dropout=dropout, **kw)
    AttentionInterface.register("anchor_gate", wrapped)
    return model


def forward(model, gate, R, holder, ids, arm, s0, device):
    """One prefill over the whole prompt under `arm`; returns the Capture."""
    import torch
    spec = R.apply_config(gate, arm, log_reference=False)
    gate.CONFIG["report_rows"] = None
    cap = Capture(model, gate, s0, spec)
    holder["cap"] = cap
    try:
        x = torch.as_tensor(np.asarray(ids, dtype=np.int64)).view(1, -1).to(device)
        with torch.no_grad():
            o = model(input_ids=x, use_cache=True, logits_to_keep=1)
        if device != "cpu":
            torch.cuda.synchronize()
        n_layers = len(model.model.layers)
        if gate.CONFIG["prefill_layers"] != list(range(n_layers)):
            raise RuntimeError(f"prefill layers {gate.CONFIG['prefill_layers']}")
        if spec["mode"] == "cut" and [r["layer"] for r in gate.CONFIG["log"]] != list(range(n_layers)):
            raise RuntimeError("gate log incomplete")
        # captured K/V must be the cache entries
        pkv = o.past_key_values
        kc = [lay.keys for lay in pkv.layers] if hasattr(pkv, "layers") else list(pkv.key_cache)
        vc = [lay.values for lay in pkv.layers] if hasattr(pkv, "layers") else list(pkv.value_cache)
        for li in (0, n_layers - 1):
            if not (torch.equal(kc[li][0, :, cap.lo:cap.hi].float().cpu(), cap.k[li])
                    and torch.equal(vc[li][0, :, cap.lo:cap.hi].float().cpu(), cap.v[li])):
                raise RuntimeError("captured K/V differ from the cache")
        cap.logits_last = o.logits[0, -1].float().cpu()
        cap.hist = [r.get("frac_hist") for r in gate.CONFIG["log"]]
        del o, pkv, kc, vc
    finally:
        cap.close()
        holder["cap"] = None
    return cap


# ----------------------------------------------------------------------------- comparison
def _rel_rows(xa, xb, heads, dim):
    """per-row max-over-heads relative change and per-row max elementwise |d|/|x| (float64).
    attention output: x [rows, Hq*d] -> [rows, Hq, d]; K/V: x [Hkv, rows, d] -> [rows, Hkv, d]."""
    import torch
    if dim == "attn":
        a = xa.double().view(xa.shape[0], heads, -1)
        b = xb.double().view(xb.shape[0], heads, -1)
    else:
        a = xa.double().transpose(0, 1)
        b = xb.double().transpose(0, 1)
    dn = (b - a).norm(dim=-1)
    rel = dn / a.norm(dim=-1).clamp_min(1e-30)
    # distance in bf16 ulps of the larger magnitude: ulp(x) = 2^(floor(log2|x|) - 7)
    mag = torch.maximum(a.abs(), b.abs())
    ulp = torch.exp2(torch.floor(torch.log2(mag.clamp_min(1e-300))) - 7)
    ulps = ((b - a).abs() / ulp).masked_fill(mag == 0, 0.0)
    return rel.amax(dim=1), (b - a).abs().amax(dim=(1, 2)), ulps.amax(dim=(1, 2))


def compare(ca, cb, n_layers, heads_q):
    """Per-layer comparison of two captures (rows: 0..31 previous block, 32..63 perturbed, 64..95 next)."""
    import torch
    layers = []
    for li in range(n_layers):
        row = {}
        for name, xa, xb, h in (("attn", ca.attn[li], cb.attn[li], heads_q),
                                ("k", ca.k[li], cb.k[li], None), ("v", ca.v[li], cb.v[li], None)):
            rel, absd, elem = _rel_rows(xa, xb, h, "attn" if name == "attn" else "kv")
            tb = rel[BLOCK:2 * BLOCK]
            if name == "attn":
                eq_rows = [bool(torch.equal(xa[r], xb[r])) for r in range(3 * BLOCK)]
            else:
                eq_rows = [bool(torch.equal(xa[:, r], xb[:, r])) for r in range(3 * BLOCK)]
            ent = dict(target_rel=[float(x) for x in tb.tolist()],
                       target_abs=[float(x) for x in absd[BLOCK:2 * BLOCK].tolist()],
                       target_max_bf16_ulps=[float(x) for x in elem[BLOCK:2 * BLOCK].tolist()],
                       target_bitequal=eq_rows[BLOCK:2 * BLOCK],
                       prev_block_rel_max=float(rel[:BLOCK].max()),
                       prev_block_bitequal=all(eq_rows[:BLOCK]),
                       next_block_rel_max=float(rel[2 * BLOCK:].max()),
                       next_block_bitequal=all(eq_rows[2 * BLOCK:]))
            for g, rows in GROUPS.items():
                ent[f"{g}_rel_max"] = float(max(tb[r] for r in rows))
                ent[f"{g}_bitequal"] = all(eq_rows[BLOCK + r] for r in rows)
            row[name] = ent
        if ca.sets.get(li) is not None and cb.sets.get(li) is not None:
            sc = {}
            for key in ca.sets[li]:
                ch = set_change(ca.sets[li][key], cb.sets[li][key], ca.m)
                sc[key] = dict(mean=float(ch.mean()), max=float(ch.max()), n_heads_changed=int((ch > 0).sum()))
            row["set_change"] = sc
        layers.append(row)
    return layers


def _max_over_layers(layers, name, key, start=0):
    return max(lay[name][key] for lay in layers[start:])


def verdict(arm, cmp_pert, cmp_noise, precision):
    """Acceptance (b)/(c) of the spec for one (input, arm)."""
    nl = len(cmp_pert)
    res = dict(arm=arm)
    if arm in CAUSAL:
        per = {}
        for name in ("attn", "k", "v"):
            eq = all(lay[name]["rows_0_21_bitequal"] and lay[name]["prev_block_bitequal"] for lay in cmp_pert)
            mx = max(max(lay[name]["rows_0_21_rel_max"], lay[name]["prev_block_rel_max"]) for lay in cmp_pert)
            noise = max(max(lay[name]["rows_0_21_rel_max"], lay[name]["prev_block_rel_max"]) for lay in cmp_noise)
            per[name] = dict(bit_identical=eq, max_rel=mx, noise_max_rel=noise, within_noise=bool(mx <= noise))
        sets_ok = True
        for lay in cmp_pert:
            for key, sc in (lay.get("set_change") or {}).items():
                if key in ("set", "sub0", "sub10", "sub21") and sc["max"] != 0.0:
                    sets_ok = False
        res.update(kind="causal", per_tensor=per, early_sets_unchanged=sets_ok,
                   passed=bool(all(v["bit_identical"] or v["within_noise"] for v in per.values()) and sets_ok))
    else:
        a0 = cmp_pert[0]["attn"]
        kv0 = max(cmp_pert[0]["k"]["rows_1_21_rel_max"], cmp_pert[0]["v"]["rows_1_21_rel_max"])
        kv_later = [max(lay["k"]["rows_1_21_rel_max"], lay["v"]["rows_1_21_rel_max"]) for lay in cmp_pert[1:]]
        attn_l = [lay["attn"]["rows_1_21_rel_max"] for lay in cmp_pert]
        row0_l0_ulps = cmp_pert[0]["attn"]["target_max_bf16_ulps"][0]
        if precision == "bf16":
            row0_ok = row0_l0_ulps <= 1.0
        else:
            row0_ok = cmp_pert[0]["attn"]["row0_rel_max"] <= 1e-5
        noise_attn = max(lay["attn"]["rows_1_21_rel_max"] for lay in cmp_noise)
        changed = [i for i, x in enumerate(attn_l) if x > noise_attn]
        res.update(kind="lookahead",
                   layer0_attn_rows_1_21_rel_max=a0["rows_1_21_rel_max"],
                   layer0_attn_nonanchor_rel_max=a0["nonanchor_1_9_11_20_rel_max"],
                   layer0_attn_anchor_10_21_rel_max=a0["anchor_10_21_rel_max"],
                   layer0_kv_rows_1_21_rel_max=kv0,
                   kv_rows_1_21_rel_max_from_layer1=max(kv_later) if kv_later else None,
                   kv_rows_1_21_rel_max_per_layer=[kv0] + kv_later,
                   attn_rows_1_21_rel_max_per_layer=attn_l,
                   attn_nonanchor_rel_max_per_layer=[lay["attn"]["nonanchor_1_9_11_20_rel_max"] for lay in cmp_pert],
                   attn_anchor_10_21_rel_max_per_layer=[lay["attn"]["anchor_10_21_rel_max"] for lay in cmp_pert],
                   row0_attn_rel_per_layer=[lay["attn"]["row0_rel_max"] for lay in cmp_pert],
                   row0_kv_rel_per_layer=[max(lay["k"]["row0_rel_max"], lay["v"]["row0_rel_max"]) for lay in cmp_pert],
                   row0_layer0_attn_max_bf16_ulps=row0_l0_ulps, row0_layer0_rounding_level=bool(row0_ok),
                   set_change_per_layer=[(lay.get("set_change") or {}).get("set") for lay in cmp_pert],
                   noise_attn_rows_1_21_max=noise_attn,
                   first_layer_attn_rows_1_21_changed=(changed[0] if changed else None),
                   changed_layer0=bool(attn_l[0] > noise_attn),
                   kv_unchanged_layer0=bool(cmp_pert[0]["k"]["rows_1_21_bitequal"] and cmp_pert[0]["v"]["rows_1_21_bitequal"]),
                   kv_changed_from_layer1=bool(nl > 1 and min(kv_later) > 0.0),
                   kv_changed_some_layer_ge1=bool(nl > 1 and max(kv_later) > 0.0))
        # detection (descriptive for S51; the 0b gate is the causal arms): rows 1-21 change somewhere beyond the
        # noise, K/V of rows 1-21 are unchanged in layer 0, row 0 changes only at rounding level in layer 0
        res["detected"] = bool(changed and res["kv_unchanged_layer0"] and row0_ok)
        res["passed"] = res["detected"]
        res["all_zero_change"] = bool(not changed and not res["kv_changed_some_layer_ge1"])
    return res


def run_input(model, gate, R, holder, ids, s0, d0, device, heads_q, precision, arms=ARMS, log=print):
    x2 = perturb(ids, s0, d0)
    n_layers = len(model.model.layers)
    out = {}
    for arm in arms:
        t0 = time.time()
        ca = forward(model, gate, R, holder, ids, arm, s0, device)
        ca2 = forward(model, gate, R, holder, ids, arm, s0, device)
        cb = forward(model, gate, R, holder, x2, arm, s0, device)
        cmp_noise = compare(ca, ca2, n_layers, heads_q)
        cmp_pert = compare(ca, cb, n_layers, heads_q)
        v = verdict(arm, cmp_pert, cmp_noise, precision)
        noise_zero = all(lay[n]["prev_block_bitequal"] and all(lay[n]["target_bitequal"]) and lay[n]["next_block_bitequal"]
                         for lay in cmp_noise for n in ("attn", "k", "v"))
        out[arm] = dict(verdict=v, noise_bit_identical=bool(noise_zero),
                        logits_last_noise_equal=bool(np.array_equal(ca.logits_last.numpy(), ca2.logits_last.numpy())),
                        m=ca.m, future_index_in_set=bool(ca.future or cb.future),
                        per_layer_perturbed=cmp_pert, per_layer_noise=cmp_noise,
                        seconds=round(time.time() - t0, 2))
        log(f"  {arm}: passed={v['passed']} noise_bit_identical={noise_zero} ({time.time() - t0:.1f}s)")
    return out


# ----------------------------------------------------------------------------- tiny mode (0a)
def _tiny_model(family, layers=3):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
    common = dict(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                  attn_implementation="sdpa")
    torch.manual_seed(0)
    model = (LlamaForCausalLM(LlamaConfig(**common)) if family == "llama"
             else Qwen3ForCausalLM(Qwen3Config(head_dim=16, **common)))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def selection_check(gate, R):
    """The recomputed sets are the gate's: with remainder "drop" the gate's output for the rows of a block is
    softmax attention over H (from block_sets) and the causal in-block keys.  Random [Hq, N, d] tensors."""
    import torch
    out = []
    g = torch.Generator().manual_seed(20260925)
    Hq, N, d = 4, 8 * 32 + 10, 16
    q = torch.randn(Hq, N, d, generator=g)
    k = torch.randn(Hq, N, d, generator=g)
    v = torch.randn(Hq, N, d, generator=g)
    scale = d ** -0.5
    for arm in ("fixed_drop_1/4", "fixed_drop_1/4@a4", "fixed_drop_1/4@prev4", "fixed_drop_1/4@prog4"):
        spec = R.parse_arm(arm)
        cfg = dict(gate.CONFIG, mode="cut", block=32, selector="fixed", level=0.25, remainder="drop",
                   anchors=spec["anchors"], progressive=spec["progressive"], center="full",
                   log_reference=False, report_rows=None, causal_pad=None, block_offset=0,
                   gate_tail=False, tail_sum="prefix", log=[], prefill_layers=[], decode_layers=[])
        y, _ = gate.gate_layer(q, k, v, scale, cfg)
        worst = 0.0
        for s0 in (96, 160, 224):
            m, sets, fut = block_sets(q, k, scale, s0, spec["anchors"], 0.25, spec["progressive"])
            subs = sorted(spec["anchors"]) if spec["progressive"] else [0]
            bounds = subs + [32]
            for j, r0 in enumerate(subs):
                idx = sets[f"sub{r0}"] if spec["progressive"] else sets["set"]
                for i in range(r0, bounds[j + 1]):
                    r = s0 + i
                    for h in range(Hq):
                        keys = torch.cat([idx[h], torch.arange(s0, r + 1)])
                        w = torch.softmax((q[h, r] @ k[h, keys].T) * scale, dim=0)
                        o = w @ v[h, keys]
                        worst = max(worst, float((o - y[h, r]).abs().max()))
        out.append(dict(arm=arm, max_abs_dev=worst, passed=bool(worst <= 1e-5), future_index=bool(fut)))
    return out


def tiny_main(args):
    import torch
    import transformers
    import fd_anchor_run_r3 as R
    R.add_project_code_path()
    gate = R.load_gate("anchor_gate_r3")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    checks = []

    def check(name, cond, extra=""):
        checks.append(dict(name=name, passed=bool(cond), detail=str(extra)))
        print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra else ""), flush=True)

    for rec in selection_check(gate, R):
        check(f"recomputed selection sets = gate's sets ({rec['arm']}, drop reconstruction)", rec["passed"],
              f"max|d|={rec['max_abs_dev']:.2e}")
    # tiny prompt: 9 blocks + 10 tokens, question rows after the body; block choice by the same rule
    n_tok = 9 * 32 + 10
    rng = np.random.default_rng(20260925)
    ids = rng.integers(3, 250, size=n_tok).astype(np.int64)
    mrow = dict(body_start=1, body_stop=n_tok - 12, question_start=n_tok - 12,
                definition_spans=[dict(label="x", start=140, stop=146)])
    s0, d0, info = choose_blocks(ids, mrow)
    check("block rule: body midpoint block overlapping a span moves to the next block",
          info["moved_blocks"] == 1 and s0 == 160, info)
    records = {}
    for fam in ("llama", "qwen3"):
        holder = {}
        model = install(_tiny_model(fam), gate, holder)
        heads_q = model.config.num_attention_heads
        print(f"[tiny {fam}] block {s0} donor {d0}", flush=True)
        res = run_input(model, gate, R, holder, ids, s0, d0, "cpu", heads_q, "fp32")
        records[fam] = res
        for arm, r in res.items():
            v = r["verdict"]
            check(f"{fam} {arm}: run-to-run noise is zero", r["noise_bit_identical"])
            check(f"{fam} {arm}: no selected index >= s_b", not r["future_index_in_set"])
            if arm in CAUSAL:
                check(f"{fam} {arm}: rows 0-21 and the previous block bit-identical in every layer (attn, K, V)",
                      all(v["per_tensor"][n]["bit_identical"] for n in ("attn", "k", "v")) and v["early_sets_unchanged"],
                      {n: v["per_tensor"][n]["max_rel"] for n in ("attn", "k", "v")})
            else:
                check(f"{fam} {arm}: rows 1-21 attention output changes in layer 0, K/V unchanged in layer 0 and "
                      f"changed from layer 1 on, row 0 float-level",
                      v["passed"] and v["changed_layer0"] and v["kv_changed_from_layer1"],
                      dict(l0_attn=v["layer0_attn_rows_1_21_rel_max"], kv_l1=v["kv_rows_1_21_rel_max_from_layer1"],
                           row0_l0=v["row0_attn_rel_per_layer"][0], sets=v["set_change_per_layer"][0]))
            # every arm leaves the previous block unchanged; perturbed rows change
            check(f"{fam} {arm}: perturbed rows 22-31 change (K in layer 0)",
                  r["per_layer_perturbed"][0]["k"]["perturbed_22_31_rel_max"] > 0)
    n_pass = sum(c["passed"] for c in checks)
    meta = dict(mode="tiny", torch=torch.__version__, transformers=transformers.__version__,
                source_sha256={f: sha256_file(os.path.join(SELF_DIR, f)) for f in
                               ("prefix_invariance_real.py", "anchor_gate_r3.py", "fd_anchor_run_r3.py")},
                config=dict(layers=3, hidden=64, q_heads=4, kv_heads=2, head_dim=16, vocab=256, n_tokens=n_tok,
                            dtype="float32", device="cpu", seed_tokens=20260925), block_choice=info)
    summary = {fam: {arm: r["verdict"] for arm, r in res.items()} for fam, res in records.items()}
    js = dict(meta=meta, checks=checks, passed=n_pass, total=len(checks), ok=n_pass == len(checks),
              summary=summary)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(js, f, indent=1)
    print(f"TINY {n_pass}/{len(checks)} {'ALL PASS' if js['ok'] else 'FAILURES'}", flush=True)
    return 0 if js["ok"] else 1


# ----------------------------------------------------------------------------- real mode (0b)
def real_main(args):
    import torch
    import transformers
    import fd_anchor_run_r3 as R
    code_dir = R.add_project_code_path(args.code_dir)
    gate = R.load_gate("anchor_gate_r3")
    wl_dir, meta, manifest = R.load_inputs(args.base, args.run)
    by_id = {m["seq_id"]: m for m in meta}
    model, tok = R.load_model(manifest, args.device)
    holder = {}
    install(model, gate, holder)
    heads_q = model.config.num_attention_heads
    precision = "bf16" if next(model.parameters()).dtype == torch.bfloat16 else "fp32"
    res = dict(meta=dict(mode="real", run=args.run, host=socket.gethostname(), torch=torch.__version__,
                         transformers=transformers.__version__, numpy=np.__version__,
                         gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                         model_snapshot=manifest.get("model_snapshot"), precision=precision,
                         source_sha256={os.path.basename(p): sha256_file(p) for p in
                                        (os.path.join(SELF_DIR, "prefix_invariance_real.py"),
                                         os.path.join(SELF_DIR, "anchor_gate_r3.py"),
                                         os.path.join(SELF_DIR, "fd_anchor_run_r3.py"),
                                         os.path.join(code_dir, "fulldepth.py"),
                                         os.path.join(code_dir, "fulldepth_models.py"))},
                         arms=ARMS, perturbed_positions_in_block=[PERT[0], PERT[-1]],
                         started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
               inputs={})
    for sid in args.seqs.split(","):
        path = os.path.join(wl_dir, sid + ".npy")
        ids = np.load(path, allow_pickle=False)
        s0, d0, info = choose_blocks(ids, by_id[sid])
        info.update(input_sha256=sha256_file(path),
                    replaced_tokens=[int(t) for t in ids[s0 + 22:s0 + 32]],
                    donor_tokens=[int(t) for t in ids[d0 + 22:d0 + 32]],
                    replaced_text=tok.decode([int(t) for t in ids[s0 + 22:s0 + 32]]),
                    donor_text=tok.decode([int(t) for t in ids[d0 + 22:d0 + 32]]),
                    block_text=tok.decode([int(t) for t in ids[s0:s0 + 32]]))
        print(f"[{args.run} {sid}] perturbed block {s0} (moved {info['moved_blocks']}), donor {d0}", flush=True)
        r = run_input(model, gate, R, holder, ids, s0, d0, args.device, heads_q, precision)
        res["inputs"][sid] = dict(block=info, arms=r)
        torch.cuda.empty_cache()
    res["meta"]["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ok = all(a["verdict"]["passed"] for inp in res["inputs"].values() for arm, a in inp["arms"].items()
             if arm in CAUSAL)
    res["causal_arms_passed"] = bool(ok)          # the 0b gate of the main run (spec acceptance (b))
    res["lookahead_detected"] = {sid: {arm: a["verdict"]["detected"] for arm, a in inp["arms"].items()
                                       if arm in LOOKAHEAD} for sid, inp in res["inputs"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, args.out)
    print(f"REAL {args.run} causal_arms_passed={ok} lookahead_detected={res['lookahead_detected']}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--base")
    ap.add_argument("--run")
    ap.add_argument("--seqs", default="niah_0,niah_1")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--code-dir")
    a = ap.parse_args(argv)
    if a.tiny == a.real:
        ap.error("exactly one of --tiny / --real")
    if a.tiny:
        return tiny_main(a)
    if not (a.base and a.run and a.out):
        ap.error("--real needs --base, --run, --out")
    return real_main(a)


if __name__ == "__main__":
    sys.exit(main())
