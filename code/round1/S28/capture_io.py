"""Round-1 step S28: readers and geometry helpers for captures written by runpod_capture_r3.py.

* load_capture(path, head_index, device, dtype)  - drop-in for h2lab.load_capture that also reads the
  --dedup-kv layout (K_kv/V_kv + kv_tensor_index).  For the expanded layout it calls h2lab.load_capture
  itself, so results are identical to the archived reader.
* open_capture / head_tensors / tensor_index_of - one torch.load per file for all-head captures.
* build_h2_manifest + fit_geometry - the train-split geometry of structure_h2.fit_geometry (items 0-1,
  windows of structure_campaign_common.positions) for any head set; keys are rekeyed to original head
  ids ('<model>.L<l>.oh<orig>'; legacy_keys=True keeps the archived '<model>.L<l>.h<tensor index>').
* GeometryAccumulator - the same fit, accumulated in float64 torch from in-memory layers
  (runpod_capture_r3.capture_sequence(..., persist=False, layer_sink=...)), for all-head fits on a pod
  without writing the raw captures.  Tested equal to fit_geometry.
* write_geometry_npz / principal_angles_deg / bf16_ulp_distance / capture_file_bytes.
"""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
import re
import sys

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parents[1] / "main_campaign" / "code", _HERE.parents[1] / "anchor"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import numpy as np
import torch

FIELDS = ("root", "invroot", "global_basis", "global_spectrum")
FILE_RE = re.compile(r"(.+)_(\d+)\.L(\d+)\.pt")
PT_OVERHEAD_BYTES = 3553  # archived 2-head 16K file: 25,169,377 B - 3*2*16384*128*2 B


# ------------------------------------------------------------------------------------------ reading
def open_capture(path, mmap=False):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


def layout(obj):
    return "dedup_kv" if "K_kv" in obj else "expanded"


def tensor_index_of(obj, original_head_id):
    ids = [int(x) for x in obj["original_head_ids"]]
    if int(original_head_id) not in ids:
        raise KeyError(f"原始 head {original_head_id} 不在该捕获中：{ids}")
    return ids.index(int(original_head_id))


def head_tensors(obj, head_index):
    """(q, k, v) of tensor head index head_index (CPU, stored dtype), for either layout."""
    head_index = int(head_index)
    if not 0 <= head_index < obj["Q"].shape[0]:
        raise IndexError("head_index 越界")
    if layout(obj) == "dedup_kv":
        ki = int(obj["kv_tensor_index"][head_index])
        if int(obj["stored_kv_ids"][ki]) != int(obj["original_kv_ids"][head_index]):
            raise ValueError("kv_tensor_index 与 original_kv_ids 不一致")
        return obj["Q"][head_index], obj["K_kv"][ki], obj["V_kv"][ki]
    return obj["Q"][head_index], obj["K"][head_index], obj["V"][head_index]


def load_capture(path, head_index, device, dtype=torch.float32):
    """Same return value as h2lab.load_capture: q, k, v, scale, meta."""
    obj = open_capture(path, mmap=True)  # layout probe; tensor bytes are read only when used
    if layout(obj) == "expanded":
        import h2lab
        del obj
        return h2lab.load_capture(path, head_index, device, dtype)
    q, k, v = (t.to(device=device, dtype=dtype) for t in head_tensors(obj, head_index))
    meta = dict(seq_id=obj["seq_id"], layer=int(obj["layer"]), model_family=obj["model_family"],
                original_head_id=int(obj["original_head_ids"][head_index]),
                input_tokens=int(obj["input_tokens"]), head_dim=int(obj["head_dim"]))
    return q, k, v, float(obj["scale"]), meta


# ----------------------------------------------------------------------------------------- geometry
def _windows(n, windows_fn=None):
    if windows_fn is not None:
        return windows_fn(n)
    import structure_campaign_common as common
    return common.positions(n)[2]


def build_h2_manifest(capture_dir, model, items=(0, 1), split="train", windows_fn=None, layers=None):
    """Units (one per file x tensor head) in the archived order (seq_id, layer, head) for fit_geometry."""
    root = Path(capture_dir).resolve()
    files = []
    for path in root.glob("*.pt"):
        m = FILE_RE.fullmatch(path.name)
        if m and int(m.group(2)) in set(items) and (layers is None or int(m.group(3)) in set(layers)):
            files.append((m.group(1) + "_" + m.group(2), int(m.group(3)), m.group(1), int(m.group(2)), path))
    if not files:
        raise ValueError(f"{root} 中没有条目 {items} 的捕获")
    units = []
    for sid, layer, task, index, path in sorted(files, key=lambda f: (f[0], f[1])):
        receipt = json.loads(path.with_suffix(".ok.json").read_text())
        obj = open_capture(path, mmap=True)
        heads = [int(x) for x in obj["original_head_ids"]]
        kv = [int(x) for x in obj["original_kv_ids"]]
        n, d = int(obj["input_tokens"]), int(obj["head_dim"])
        if obj["seq_id"] != sid or int(obj["layer"]) != layer:
            raise ValueError(f"文件名与捕获元数据不符：{path.name}")
        windows = _windows(n, windows_fn)
        del obj
        for hi, orig in enumerate(heads):
            units.append(dict(unit_id=f"{model}.{sid}.L{layer}.oh{orig}", model=model, model_family=model,
                              task=task, seq_id=sid, seq_index=index, layer=layer, head_index=hi,
                              original_head_id=orig, original_kv_id=kv[hi], capture_path=str(path),
                              capture_relpath=f"{model}/{path.name}", capture_sha256=receipt["artifact_sha256"],
                              input_tokens=n, head_dim=d, split=split, windows=windows))
    return dict(schema="s28-capture-geometry-manifest-v1", units=units)


def _load_capture_any_layout(original):
    """structure_h2.load_capture with the dedup layout mapped; expanded files go to the original."""
    def patched(unit, manifest_path, cache):
        import structure_h2 as h2
        path = h2.common.capture_path(unit)
        if not path.is_absolute():
            path = manifest_path.parent / path
        if str(path) not in cache:
            if h2.sha256(path) != unit.get("capture_sha256"):
                raise ValueError(f"捕获 SHA 不匹配：{path}")
            cache.clear()
            cache[str(path)] = open_capture(path)
        obj = cache[str(path)]
        if layout(obj) == "expanded":
            return original(unit, manifest_path, cache)
        hi = int(unit["head_index"])
        if int(obj["original_head_ids"][hi]) != int(unit["original_head_id"]):
            raise ValueError("捕获原始 head 映射错误")
        if int(obj["original_kv_ids"][hi]) != int(unit["original_kv_id"]):
            raise ValueError("捕获 GQA KV head 映射错误")
        if unit["layer"] != obj["layer"] or unit["seq_id"] != obj["seq_id"]:
            raise ValueError("捕获元数据不匹配")
        q, k, v = (t.double().numpy() for t in head_tensors(obj, hi))
        if q.shape[0] != unit["input_tokens"] or q.shape[1] != unit["head_dim"] or k.shape != q.shape:
            raise ValueError("捕获QKV形状与清单不一致")
        return q, k, v, float(obj["scale"])
    return patched


@contextlib.contextmanager
def _dedup_aware_structure_h2():
    import structure_h2 as h2
    original = h2.load_capture
    h2.load_capture = _load_capture_any_layout(original)
    try:
        yield h2
    finally:
        h2.load_capture = original


def fit_geometry(manifest, manifest_path=".", legacy_keys=False):
    """structure_h2.fit_geometry on a build_h2_manifest manifest; rekeyed to original head ids."""
    with _dedup_aware_structure_h2() as h2:
        raw = h2.fit_geometry(manifest, Path(manifest_path))
    if legacy_keys:
        return raw
    orig = {}
    for unit in manifest["units"]:
        key = f"{unit['model']}.L{unit['layer']}.h{unit['head_index']}"
        new = f"{unit['model']}.L{unit['layer']}.oh{unit['original_head_id']}"
        if orig.setdefault(key, new) != new:
            raise ValueError(f"同一张量头在不同文件对应不同原始头：{key}")
    return {orig[key]: value for key, value in raw.items()}


class GeometryAccumulator:
    """Streaming version of structure_h2.fit_geometry (same sums, float64 torch, batched over heads).

    add(model, layer, heads, q, k, scale, n): q [H,N,d], k [H,N,d] (expanded per query head), any device.
    finalize() -> {'<model>.L<l>.oh<orig>': dict(root, invroot, global_basis, global_spectrum, ...)}."""

    def __init__(self, windows_fn=None):
        self.windows_fn = windows_fn
        self.acc = {}

    def add(self, model, layer, heads, q, k, scale, sources=None):
        if q.ndim != 3 or k.shape != q.shape or len(heads) != q.shape[0]:
            raise ValueError("q/k 须为按查询头展开的 [H,N,d]")
        n, d = q.shape[1], q.shape[2]
        qd, kd = q.to(torch.float64), k.to(torch.float64)
        for w in _windows(n, self.windows_fn):
            start, length = int(w["q_start"]), int(w["q_length"])
            qwin = qd[:, start:start + length]
            residual = qwin - qwin[:, :1]
            qcov = residual.transpose(1, 2) @ residual
            keys = kd[:, :start]
            scores = torch.einsum("hnd,hd->hn", keys, qwin[:, 0]) * scale
            weights = torch.exp(scores - scores.max(dim=1, keepdim=True).values)
            probs = weights / weights.sum(dim=1, keepdim=True)
            center = torch.einsum("hn,hnd->hd", probs, keys)
            centered = keys - center[:, None, :]
            kcov = (centered * probs[:, :, None]).transpose(1, 2) @ centered
            qcov_c, kcov_c = qcov.cpu().numpy(), kcov.cpu().numpy()
            for i, orig in enumerate(heads):
                key = f"{model}.L{layer}.oh{int(orig)}"
                a = self.acc.setdefault(key, dict(qcov=np.zeros((d, d)), kcov=np.zeros((d, d)), windows=0,
                                                  queries=0, sources=[], scale=float(scale)))
                if a["scale"] != float(scale):
                    raise ValueError("同一 head 的 scale 不一致")
                a["qcov"] += qcov_c[i]
                a["kcov"] += kcov_c[i]
                a["queries"] += length
                a["windows"] += 1
        for orig in heads:
            self.acc[f"{model}.L{layer}.oh{int(orig)}"]["sources"].append(sources)

    def finalize(self):
        import structure_h2 as h2
        out = {}
        for key, a in sorted(self.acc.items()):
            qcov, kcov = a["qcov"] / a["queries"], a["kcov"] / a["windows"]
            root, invroot, ridge = h2.whitening(qcov)
            basis, spectrum = h2.eigenbasis(a["scale"] ** 2 * root @ kcov @ root)
            out[key] = dict(root=root, invroot=invroot, global_basis=basis, global_spectrum=spectrum,
                            training_windows=a["windows"], training_queries=a["queries"],
                            training_units=a["sources"], ridge_absolute=ridge, scale=a["scale"])
        return out


def write_geometry_npz(geoms, path):
    """b0_sweep.load_geometry format: '<unit>.<field>' float64, units in sorted order."""
    arrays = {}
    for unit in sorted(geoms):
        for field in FIELDS:
            arrays[f"{unit}.{field}"] = np.asarray(geoms[unit][field], dtype=np.float64)
    np.savez_compressed(path, **arrays)
    return len(arrays)


def principal_angles_deg(a, b, r=8):
    """Principal angles (degrees, ascending) between span(a[:, :r]) and span(b[:, :r])."""
    qa, _ = np.linalg.qr(np.asarray(a, dtype=np.float64)[:, :r])
    qb, _ = np.linalg.qr(np.asarray(b, dtype=np.float64)[:, :r])
    s = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), -1.0, 1.0)
    return np.sort(np.degrees(np.arccos(s)))


# ------------------------------------------------------------------------------------ comparisons
def bf16_ulp_distance(a, b):
    """Elementwise distance in bf16 units in the last place (sign-magnitude ordered int16 view)."""
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.shape != b.shape:
        raise ValueError("需要形状相同的 bf16 张量")

    def ordered(x):
        i = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (ordered(a) - ordered(b)).abs()


def capture_file_bytes(n_tokens, head_dim, n_query_heads, n_kv_stored):
    """Bytes of one per-layer .pt file: Q (n_query_heads) + K and V (n_kv_stored each), bf16."""
    return (n_query_heads + 2 * n_kv_stored) * n_tokens * head_dim * 2 + PT_OVERHEAD_BYTES


def kv_stored(heads, hq, hkv, dedup_kv):
    if not dedup_kv:
        return len(heads)
    return len({h // (hq // hkv) for h in heads})
