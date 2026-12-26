"""anchor_gate_r3f: anchor_gate_r3 (S15 + S73 version) plus the step-0 attach patch of round-1 plan step S56.

Only `attach` changes.  Every computation is the unchanged code of anchor_gate_r3.py: this module imports it,
checks its sha256 (the version bound by the S33/S34 GPU runs, d7cad7b1...) and re-exports its whole namespace,
so `CONFIG` is the very same dict object and `gate_layer`, `anchor_gate_attention`, `row_block_position`,
`R3_VERSION` and `R3_OPTIONS` are the base objects.  r2 / S15 / S73 arms therefore give identical outputs on
Llama and Qwen3 by construction (checked on CPU by tests_s56_patch.py and on the GPU by the S56 golden
regression against archived units).

Patch (S56 spec, step 0; 17a sec. 6.1):
  * model_type whitelist: llama and qwen3 as before, plus mistral (the S18 new model, Mistral-7B-v0.3).
    The fallback unsloth/Meta-Llama-3.1-8B has model_type llama.
  * sliding-window criterion: the model is refused when any layer actually uses sliding-window attention,
    judged by (a) config.use_sliding_window, (b) config.layer_types entries equal to "sliding_attention",
    (c) a non-None `sliding_window` attribute on a decoder layer's attention module (Qwen3 sets it per layer),
    and (d) for mistral, whose attention forwards config.sliding_window to the kernel on every layer and
    whose mask switches to the sliding-window mask when it is set, a non-None config.sliding_window.
    A non-None config.sliding_window alone no longer refuses a model whose layers are all full attention
    (the r3 check looked only at that field and at use_sliding_window).
  * runtime guard: the attention entry registered by this attach refuses a call that carries a non-None
    `sliding_window` keyword (the gate has no sliding-window path), then calls the base entry unchanged.
"""
from __future__ import annotations

import hashlib
import os

import anchor_gate_r3 as _base

BASE_MODULE = "anchor_gate_r3"
BASE_SHA256 = "d7cad7b1ae05e69f05dd6401b9c2b11cf726c4e18247704e03fc869c2a69fb1f"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BASE_PATH = os.path.abspath(_base.__file__)
if _sha256_file(BASE_PATH) != BASE_SHA256 and os.environ.get("S56_ALLOW_BASE_MISMATCH") != "1":
    raise ImportError(f"{BASE_PATH} is not the bound anchor_gate_r3 (sha256 {BASE_SHA256[:8]}...)")

# re-export the base namespace (same objects; CONFIG is shared with the base module)
for _k, _v in list(vars(_base).items()):
    if not (_k.startswith("__") and _k.endswith("__")):
        globals()[_k] = _v
del _k, _v

R3F_VERSION = "r3f-S56"
ALLOWED_MODEL_TYPES = ("llama", "qwen3", "mistral")


def sliding_layers(model):
    """Indices of decoder layers that use sliding-window attention (empty list = all full attention),
    and the reasons found.  Criteria (a)-(d) of the module docstring."""
    cfg = model.config
    layers = list(model.model.layers)
    n = len(layers)
    hits, why = set(), []
    if getattr(cfg, "use_sliding_window", False):
        hits.update(range(n))
        why.append("config.use_sliding_window")
    lt = getattr(cfg, "layer_types", None)
    if lt:
        s = [i for i, t in enumerate(lt) if t == "sliding_attention"]
        if s:
            hits.update(s)
            why.append(f"config.layer_types sliding at {s[:4]}")
    s = [i for i, layer in enumerate(layers)
         if getattr(getattr(layer, "self_attn", None), "sliding_window", None) is not None]
    if s:
        hits.update(s)
        why.append(f"self_attn.sliding_window set on layers {s[:4]}")
    if getattr(cfg, "model_type", None) == "mistral" and getattr(cfg, "sliding_window", None) is not None:
        hits.update(range(n))
        why.append(f"mistral config.sliding_window={cfg.sliding_window}")
    return sorted(hits), why


def anchor_gate_attention_r3f(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Base AttentionInterface entry behind a guard against sliding-window calls."""
    if kwargs.get("sliding_window") is not None:
        raise ValueError(f"anchor_gate_r3f: sliding_window={kwargs.get('sliding_window')} is not supported")
    return _base.anchor_gate_attention(module, query, key, value, attention_mask, scaling=scaling,
                                       dropout=dropout, **kwargs)


def attach(model):
    """As anchor_gate_r3.attach, with the S56 whitelist and sliding-window criterion."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    if getattr(model, "_anchor_gate_attached", False):
        return model
    if getattr(model.config, "model_type", None) not in ALLOWED_MODEL_TYPES:
        raise ValueError(f"anchor_gate_r3f: model_type {getattr(model.config, 'model_type', None)!r} "
                         f"is not in {ALLOWED_MODEL_TYPES}")
    sl, why = sliding_layers(model)
    if sl:
        raise ValueError(f"anchor_gate_r3f: sliding-window attention on {len(sl)} layers ({'; '.join(why)})")
    AttentionInterface.register("anchor_gate", anchor_gate_attention_r3f)
    AttentionMaskInterface.register("anchor_gate", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation("anchor_gate")
    assert model.config._attn_implementation == "anchor_gate", model.config._attn_implementation
    model._anchor_gate_attached = True
    model._fulldepth_attached = True
    return model
