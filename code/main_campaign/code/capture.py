"""Capture post-RoPE Q, K, V per (seq, layer) plus phase-0 verification.

Verification gate (discussion.md 阶段0): the attention output recomputed in fp32 from
captured Q,K,V must match the model's own attention branch output (o_proj input) within
bf16 kernel noise. Per-layer relative Frobenius error is recorded; > FAIL_TOL aborts.
"""
import argparse
import gc
import json
import os

import numpy as np
import torch

WARN_TOL = 5e-3
FAIL_TOL = 5e-2


def pick_layers(n_layers: int):
    fr = [0.0, 0.25, 0.5, 0.75, 1.0]
    return sorted({round(f * (n_layers - 1)) for f in fr})


def load_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    # no device_map: avoids the hard `accelerate` dependency (review finding)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda")
    model.eval()
    return model, tok


def recompute_qkv(attn, hidden_states: torch.Tensor, position_embeddings):
    """Replicate the model's own Q/K/V path (incl. per-arch norm + RoPE). Returns
    q [Hq,N,d], k [Hkv,N,d], v [Hkv,N,d] on GPU in model dtype."""
    cfg_head_dim = getattr(attn, "head_dim", None) or attn.config.head_dim
    B, N, _ = hidden_states.shape
    assert B == 1
    arch = type(attn).__name__
    q = attn.q_proj(hidden_states).view(1, N, -1, cfg_head_dim)
    k = attn.k_proj(hidden_states).view(1, N, -1, cfg_head_dim)
    v = attn.v_proj(hidden_states).view(1, N, -1, cfg_head_dim)
    if arch.startswith("Qwen3"):
        q = attn.q_norm(q)
        k = attn.k_norm(k)
    elif not arch.startswith(("Llama", "Mistral")):
        raise RuntimeError(f"unsupported attention arch: {arch}")
    q = q.transpose(1, 2)  # [1,Hq,N,d]
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    cos, sin = position_embeddings
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q[0], k[0], v[0]


def verify_attention(q, k, v, y_ref, scale=None, tile=4096):
    """fp32 causal attention from captured q,k,v vs model's o_proj input y_ref [N, Hq*d].
    Manual tiled implementation (no SDPA backend dependence; the MATH backend would
    materialize [Hq,N,N] fp32 — 100+ GB at 32K). Returns relative Frobenius error."""
    Hq, N, d = q.shape
    Hkv = k.shape[0]
    rep = Hq // Hkv
    scale = scale if scale is not None else d ** -0.5
    err2, ref2 = 0.0, 0.0
    ref = y_ref.float().view(N, Hq, d)
    cols = torch.arange(N, device=q.device)
    for h in range(Hq):
        qf = q[h].float()
        kf = k[h // rep].float()
        vf = v[h // rep].float()
        for t0 in range(0, N, tile):
            t1 = min(t0 + tile, N)
            S = (qf[t0:t1] @ kf.T) * scale
            S.masked_fill_(cols.unsqueeze(0) > torch.arange(t0, t1, device=q.device)
                           .unsqueeze(1), float("-inf"))
            w = torch.softmax(S, dim=1)
            y = w @ vf
            diff = y - ref[t0:t1, h]
            err2 += (diff * diff).sum().item()
            ref2 += (ref[t0:t1, h] ** 2).sum().item()
            del S, w, y
    return (err2 / max(ref2, 1e-24)) ** 0.5


def capture_model(model_name: str, model_tag: str, wl_dir: str, out_dir: str,
                  layers=None, seq_filter=None):
    model, _ = load_model(model_name)
    lcfg = model.config
    n_layers = lcfg.num_hidden_layers
    layer_ids = layers if layers is not None else pick_layers(n_layers)
    print(f"[capture] {model_tag}: {n_layers} layers -> {layer_ids}")

    meta = json.load(open(os.path.join(wl_dir, "meta.json")))
    decoder = model.model.layers
    report = {}

    for m in meta:
        sid = m["seq_id"]
        if seq_filter and not any(sid.startswith(s) for s in seq_filter):
            continue
        done_marker = os.path.join(out_dir, f"{sid}.done.json")
        if os.path.exists(done_marker):
            print(f"[capture] skip {sid} (done)")
            continue
        ids = np.load(os.path.join(wl_dir, sid + ".npy"))
        input_ids = torch.from_numpy(ids).unsqueeze(0).cuda()

        stash = {}
        hooks = []
        for li in layer_ids:
            attn = decoder[li].self_attn

            def pre_hook(module, args, kwargs, li=li):
                hs = kwargs.get("hidden_states", args[0] if args else None)
                pe = kwargs.get("position_embeddings")
                if pe is None:
                    for a in args:
                        if isinstance(a, tuple) and len(a) == 2 and torch.is_tensor(a[0]):
                            pe = a
                            break
                stash[("in", li)] = (hs.detach(), tuple(t.detach() for t in pe))

            def oproj_hook(module, args, li=li):
                stash[("y", li)] = args[0].detach()

            hooks.append(attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
            hooks.append(attn.o_proj.register_forward_pre_hook(oproj_hook))

        with torch.no_grad():
            try:  # avoid materializing full-vocab logits (name changed across versions)
                model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
            except TypeError:
                try:
                    model(input_ids=input_ids, use_cache=False, num_logits_to_keep=1)
                except TypeError:
                    model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        verrs = {}
        os.makedirs(out_dir, exist_ok=True)
        for li in layer_ids:
            hs, pe = stash[("in", li)]
            with torch.no_grad():
                q, k, v = recompute_qkv(decoder[li].self_attn, hs, pe)
                scale = getattr(decoder[li].self_attn, "scaling", None)
                verr = verify_attention(q, k, v, stash[("y", li)][0], scale=scale)
            verrs[str(li)] = verr
            flag = "OK" if verr < WARN_TOL else ("WARN" if verr < FAIL_TOL else "FAIL")
            print(f"[capture] {sid} L{li}: verify rel err {verr:.2e} [{flag}]")
            if verr >= FAIL_TOL:
                raise RuntimeError(f"phase-0 verification FAILED {sid} L{li}: {verr}")
            torch.save({"Q": q.to(torch.bfloat16).cpu(), "K": k.to(torch.bfloat16).cpu(),
                        "V": v.to(torch.bfloat16).cpu(), "scale": scale or q.shape[-1] ** -0.5,
                        "verify_rel_err": verr},
                       os.path.join(out_dir, f"{sid}.L{li}.pt"))
        del stash
        gc.collect()
        torch.cuda.empty_cache()
        with open(done_marker, "w") as f:
            json.dump({"seq_id": sid, "verify": verrs, "layers": layer_ids}, f)
        report[sid] = verrs

    with open(os.path.join(out_dir, "capture_report.json"), "w") as f:
        json.dump({"model": model_name, "layers": layer_ids, "verify": report}, f, indent=1)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return layer_ids


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--wl-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    args = ap.parse_args()
    capture_model(args.model, args.tag, args.wl_dir, args.out_dir, layers=args.layers)
