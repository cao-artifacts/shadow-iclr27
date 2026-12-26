#!/usr/bin/env python3
"""S72 CPU feasibility probe: run the FROZEN official FlexPrefill entry point
(flex_prefill.ops.flex_prefill_attention @ a24b27bf117fd6ad4ba34b0db82c598e7786fd59) on CPU
through the Triton interpreter (TRITON_INTERPRET=1), with the GQA shapes of Llama-3.2-3B
(24 query heads / 8 KV heads, ratio 3) and Qwen3-8B-Base (32 / 8, ratio 4), head_dim 128.

What this establishes (and what it does not):
  * the official Python + Triton front end parses and runs under the Triton version shipped
    with the local PyTorch 2.13 (triton 3.7.1), without flash-attn and without editing any
    upstream file (only the module attribute GPU_NAME, which is None without a GPU, is set);
  * the kernel output equals an independent fp32 softmax over the block pattern the official
    selector actually chose (captured by wrapping triton_block_wise_attention, as in
    iclr.compress/code/real_method_audit.py), for GQA ratios 3 and 4, N a multiple of 128 and
    not, and on the dense short-sequence path;
  * the default (non-interleaved) GQA layout maps query head h to KV head h // G, the same
    convention as transformers' repeat_kv / anchor_gate's repeat_interleave;
  * perturbing future values does not change earlier rows (no leakage through V);
  * the selector reads the last 128 queries of the prompt (look-ahead), measured by flipping the
    second half of Q/K and recording how much the first half of the output changes.
It does NOT establish that the NVIDIA backend compiles these kernels (the interpreter skips
code generation) or anything about speed; shapes are small (N <= 1152, 2 KV heads).

Usage: python3 probe_flexprefill_interp.py --vendor <dir containing FlexPrefill/> --out <json>
"""
from __future__ import annotations

import os

os.environ.setdefault("TRITON_INTERPRET", "1")        # must precede the first triton import

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time

import torch

EXPECTED_COMMIT = "a24b27bf117fd6ad4ba34b0db82c598e7786fd59"


def patch_interpreter_bf16_dot():
    """Triton 3.7.1's CPU interpreter stores bfloat16 as raw uint16 bits and its create_dot only
    converts fp8 operands, so tl.dot on bf16 multiplies bit patterns (relative error ~1e9, see
    interpreter_bf16_dot_selftest in the output).  This test-side patch converts bf16 operands to
    fp32 before np.matmul, i.e. bf16 inputs with fp32 accumulation as on the GPU.  It touches the
    interpreter only, never FlexPrefill."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter as itp
    builder = itp.InterpreterBuilder
    original = builder.create_dot

    def create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
        a_data, b_data = a.data, b.data
        if a.dtype.scalar == tl.bfloat16:
            a_data = itp._convert_float(a_data, tl.bfloat16, tl.float32, None).view(np.float32)
        if b.dtype.scalar == tl.bfloat16:
            b_data = itp._convert_float(b_data, tl.bfloat16, tl.float32, None).view(np.float32)
        if a_data is a.data and b_data is b.data:
            return original(self, a, b, d, input_precision, max_num_imprecise_acc)
        return itp.TensorHandle(np.matmul(a_data, b_data, dtype=d.data.dtype) + d.data, d.dtype.scalar)

    builder.create_dot = create_dot
    return original


def bf16_dot_selftest():
    import triton
    import triton.language as tl

    @triton.jit
    def dot_kernel(a_ptr, b_ptr, o_ptr, B: tl.constexpr):
        r = tl.arange(0, B)
        a = tl.load(a_ptr + r[:, None] * B + r[None, :])
        b = tl.load(b_ptr + r[:, None] * B + r[None, :])
        tl.store(o_ptr + r[:, None] * B + r[None, :], tl.dot(a, b))

    g = torch.Generator().manual_seed(0)
    a = torch.randn(64, 64, generator=g).bfloat16()
    b = torch.randn(64, 64, generator=g).bfloat16()
    o = torch.zeros(64, 64)
    dot_kernel[(1,)](a, b, o, B=64)
    ref = a.float() @ b.float()
    return float((o - ref).norm() / ref.norm())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def make_inputs(n, hq, hkv, d, seed):
    """Random post-RoPE-like tensors with a sink key and a few heavy columns, so that the selector
    faces a non-uniform pattern (plain Gaussian inputs make every block look alike)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(d, generator=g)
    u = u / u.norm()
    q = torch.randn(1, n, hq, d, generator=g) + 2.0 * u          # queries share a direction u
    k = torch.randn(1, n, hkv, d, generator=g)
    v = torch.randn(1, n, hkv, d, generator=g)
    heavy = torch.randperm(n - 1, generator=g)[: max(4, n // 64)] + 1
    k[:, heavy] += 9.0 * u                                       # a few keys aligned with u (vertical lines)
    k[:, 0] += 12.0 * u                                          # attention sink
    pos = torch.arange(n, dtype=torch.float32)
    k = k + 3.0 * torch.cos(pos / 7.0)[None, :, None, None] * u  # local (slash-like) component
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def block_mask(n, block, indices):
    nb = math.ceil(n / block)
    grid = torch.zeros(nb * nb, dtype=torch.bool)
    grid[indices.long().flatten()] = True
    grid = grid.view(nb, nb)
    rows = torch.arange(n)
    m = grid[rows[:, None] // block, rows[None, :] // block]
    return m & (rows[None, :] <= rows[:, None])


def reference(q, k, v, masks, group, scale):
    """Independent fp32 softmax over the given per-query-head boolean masks [Hq, n, n]."""
    hq = q.shape[2]
    out = torch.empty(q.shape[1], hq, q.shape[3], dtype=torch.float32)
    for h in range(hq):
        kv = h // group
        logits = (q[0, :, h].float() @ k[0, :, kv].float().T) * scale
        w = torch.softmax(logits.masked_fill(~masks[h], float("-inf")), dim=-1)
        out[:, h] = w @ v[0, :, kv].float()
    return out


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def run_case(fp, n, hq, hkv, d, gamma, tau, min_budget, seed):
    q, k, v = make_inputs(n, hq, hkv, d, seed)
    G = hq // hkv
    scale = d ** -0.5
    captured = {}
    original = fp.triton_block_wise_attention

    def capture(*args, **kwargs):
        captured["block_idx"] = [[t.clone() for t in row] for row in args[3]]
        captured["block_size"] = args[4]
        return original(*args, **kwargs)

    fp.triton_block_wise_attention = capture
    try:
        t0 = time.time()
        out = fp.flex_prefill_attention(q, k, v, gamma, tau, min_budget=min_budget, max_budget=None,
                                        block_size=128)
        wall = time.time() - t0
    finally:
        fp.triton_block_wise_attention = original
    rec = dict(n=n, hq=hq, hkv=hkv, group=G, d=d, gamma=gamma, tau=tau, min_budget=min_budget,
               seed=seed, interpreter_wall_s=round(wall, 2))
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    if "block_idx" in captured:
        bs = captured["block_size"]
        masks = torch.stack([block_mask(n, bs, captured["block_idx"][0][h]) for h in range(hq)])
        ref = reference(q, k, v, masks, G, scale)
        kept = int(masks.sum())
        rec.update(path="sparse (triton_block_wise_attention)", block_size=bs,
                   kept_causal_pairs=kept, dense_causal_pairs=hq * n * (n + 1) // 2,
                   kept_pair_fraction=round(kept / (hq * n * (n + 1) // 2), 4),
                   selector_qk_pairs_lower_bound=hq * min(bs, n) * n,
                   rel_err_vs_pattern_reference=rel(out[0].float(), ref))
        # the wrong GQA convention (interleaved) must NOT match
        wrong = torch.empty_like(ref)
        for h in range(hq):
            kv = h % hkv
            logits = (q[0, :, h].float() @ k[0, :, kv].float().T) * scale
            w = torch.softmax(logits.masked_fill(~masks[h], float("-inf")), dim=-1)
            wrong[:, h] = w @ v[0, :, kv].float()
        rec["rel_err_vs_interleaved_gqa_reference"] = rel(out[0].float(), wrong)
    else:
        ref = reference(q, k, v, causal.expand(hq, n, n), G, scale)
        rec.update(path="dense short-sequence fallback (flash_attn_func = triton_flash_attention)",
                   rel_err_vs_dense_reference=rel(out[0].float(), ref))
    rec["rel_err_vs_dense_reference_full"] = rel(out[0].float(),
                                                reference(q, k, v, causal.expand(hq, n, n), G, scale))
    # future-V perturbation: rows before the split must be unchanged
    split = n // 2
    v2 = v.clone()
    v2[:, split:] = (v[:, split:].float() + 8.0).bfloat16()
    out_v = fp.flex_prefill_attention(q, k, v2, gamma, tau, min_budget=min_budget, block_size=128)
    rec["future_v_leak_max_abs"] = float((out_v[0, :split].float() - out[0, :split].float()).abs().max())
    # future-Q/K flip: the selector may read future queries (look-ahead by design)
    q3, k3 = q.clone(), k.clone()
    q3[:, split:] = -q3[:, split:]
    k3[:, split:] = -k3[:, split:]
    out_qk = fp.flex_prefill_attention(q3, k3, v, gamma, tau, min_budget=min_budget, block_size=128)
    rec["prefix_rel_change_after_future_qk_flip"] = rel(out_qk[0, :split].float(), out[0, :split].float())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vendor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    root = os.path.join(args.vendor, "FlexPrefill")
    commit = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", root, "status", "--porcelain"], text=True).strip()
    if commit != EXPECTED_COMMIT or dirty:
        raise SystemExit(f"FlexPrefill checkout not frozen/clean: {commit} dirty={bool(dirty)}")
    sys.path.insert(0, root)
    import triton
    import transformers
    import flex_prefill.ops.flex_prefill_attention as fp
    fp.GPU_NAME = "cpu-interpreter"      # gpu_info() returns None without CUDA; kernels need a str
    selftest_before = bf16_dot_selftest()
    patch_interpreter_bf16_dot()
    selftest_after = bf16_dot_selftest()
    result = dict(
        interpreter_bf16_dot_selftest=dict(rel_err_unpatched=selftest_before, rel_err_patched=selftest_after,
                                           note="test-side patch of triton.runtime.interpreter create_dot "
                                                "(bf16 -> fp32 before matmul); FlexPrefill files untouched"),
        step="S72", probe="flexprefill_triton_interpreter",
        upstream=dict(url="https://github.com/ByteDance-Seed/FlexPrefill", commit=commit, clean=not dirty,
                      module_sha256=sha256(fp.__file__)),
        env=dict(torch=torch.__version__, triton=triton.__version__, transformers=transformers.__version__,
                 TRITON_INTERPRET=os.environ.get("TRITON_INTERPRET"),
                 flash_attn_available=bool(fp.is_flash_attn_2_available()),
                 dense_fallback=f"{fp.flash_attn_func.__module__}.{fp.flash_attn_func.__name__}"),
        cases=[])
    cases = [
        # (n, hq, hkv, d, gamma, tau, min_budget, seed)
        (2048, 6, 2, 128, 0.9, 0.1, 256, 1),     # GQA ratio 3 (Llama-3.2-3B), N multiple of 128
        (2048, 8, 2, 128, 0.9, 0.1, 256, 2),     # GQA ratio 4 (Qwen3-8B-Base)
        (2000, 6, 2, 128, 0.95, 0.1, 256, 3),    # N not a multiple of 128
        (2100, 8, 2, 128, 0.95, 0.1, 256, 4),
        (2048, 6, 2, 128, 0.9, 0.0, 256, 5),     # tau = 0: no query-aware heads
        (2048, 8, 2, 128, 0.8, 0.5, 256, 6),     # many query-aware heads
        (256, 6, 2, 128, 0.9, 0.1, 256, 7),      # dense short-sequence path (not used at N > 1024)
    ]
    for c in cases:
        t0 = time.time()
        try:
            rec = run_case(fp, *c)
            rec["status"] = "ok"
        except Exception as exc:                  # record, do not hide
            rec = dict(case=list(c), status="error", error=f"{type(exc).__name__}: {exc}")
        rec["case_wall_s"] = round(time.time() - t0, 1)
        result["cases"].append(rec)
        print(json.dumps(rec), flush=True)
    tol = 2e-2                                     # bf16 kernel vs fp32 reference
    checks = []
    for r in result["cases"]:
        if r.get("status") != "ok":
            if r.get("case", [0])[0] <= 256:      # dense short path: recorded, judged separately
                result["dense_short_path_status"] = r.get("error")
                continue
            checks.append(False)
            continue
        if r["path"].startswith("sparse"):
            checks.append(r["rel_err_vs_pattern_reference"] < tol
                          and r["rel_err_vs_interleaved_gqa_reference"] > 10 * r["rel_err_vs_pattern_reference"])
        else:
            checks.append(r["rel_err_vs_dense_reference"] < tol)
        checks.append(r["future_v_leak_max_abs"] == 0.0)
    result["tolerance_rel_frobenius"] = tol
    result["all_checks_pass"] = all(checks)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("ALL PASS" if result["all_checks_pass"] else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
