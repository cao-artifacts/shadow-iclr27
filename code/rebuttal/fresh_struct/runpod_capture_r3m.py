#!/usr/bin/env python3
"""Rebuttal (fresh_struct): runpod_capture_r3m = byte copy of code/round1/S28/runpod_capture_r3.py with ONE functional
change: the family whitelist of build_plan also maps model_type "mistral" -> family "mistral" (Mistral-7B-v0.3).
capture.recompute_qkv already handles Mistral attention (no q/k norm, llama RoPE).  Other edits are relocation only
(source key name, TOOL string; same directory depth as code/round1/S28).  The archived S28 file is unchanged.

Round-1 step S28: extended copy of code/main_campaign/code/runpod_capture.py (archived file unchanged).

What is new (every option defaults to the archived behaviour):
  --heads SPEC       query heads per layer: '0,Hq/2' (default, = archived capture), 'all', 'random:K:SEED'
                     (per layer, K heads drawn with numpy.random.default_rng(SEED) from the heads other than
                     the check heads 0 and Hq/2, which are always kept), or an explicit comma list
                     (tokens are ints or 'Hq/2', order kept).  Heads go into capture_plan.json, so a new head
                     set has a new protocol_hash and must be written to a new directory.
  --dedup-kv         store K/V once per KV head ('K_kv'/'V_kv' + 'kv_tensor_index' + 'stored_kv_ids') instead
                     of expanded per query head ('K'/'V').  The archived loader h2lab.load_capture fails loudly
                     (KeyError) on such files; read them with capture_io.load_capture.
  --synthetic-only   frozen NIAH/VT/FWE-only inputs without LongBench manifests (S16 long-context runs).
  --tasks / --items  task subset and per-task item indices (e.g. --items 0,1,4,5,6,7); item i of a task
                     must be the row '<task>_<i>' at position i of that task in meta.json.
  TF32 is forced off (and asserted) before loading; numerics, software versions and GPU name are part of
  the plan (protocol_hash), so a capture directory is never resumed under another environment.
  capture_sequence(..., persist=False, layer_sink=fn) hands every verified layer to an in-process analyser
  (GPU tensors, bf16, same values that would be saved) without writing anything - for on-pod analysis of
  all-head / 128K captures that are too large to keep (S36, S37).

Unchanged: one native bf16/sdpa prefill per sequence, recompute of post-RoPE Q/K/V in a pre-hook, the
independent fp32 tiled causal verification against the native o_proj input (tile 256, FAIL_TOL 5e-2),
atomic per-layer files, receipts, resume and budget logic.  With default options the per-layer blob,
receipt and manifest entry have exactly the archived fields and values (tests: byte-identical .pt files).
"""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import platform
import re
import signal
import sys
import time

_HERE = Path(__file__).resolve().parent
_MC = _HERE.parents[1] / "main_campaign" / "code"
if _MC.is_dir() and str(_MC) not in sys.path:
    sys.path.append(str(_MC))

import numpy as np
import torch

import capture as _capture_mod
from capture import FAIL_TOL, WARN_TOL, recompute_qkv, verify_attention
import fulldepth_models as fm
import fulldepth_workloads as _fw_mod
import runpod_capture as rc0
from runpod_capture import (CaptureStopped, SCHEMA, TASKS, _layer_identity, _safe_sid, atomic_json,
                            digest, object_digest, read_json)

load_inputs = rc0.load_inputs              # archived five-task loader (with LongBench), unchanged
select_sequences = rc0.select_sequences    # archived selection, unchanged

SYNTHETIC_TASKS = ("niah", "vt", "fwe")
DEFAULT_HEADS = "0,Hq/2"
TOOL = "runpod_capture_r3m (rebuttal fresh_struct; S28 r3 + mistral family)"
VERIFY_SCOPE_2 = "两个选定头的全部因果查询行，相对原生 o_proj 输入的 Frobenius 误差"


def source_paths():
    """Every source file whose bytes define the capture protocol (name -> path)."""
    return {"runpod_capture_r3m.py": Path(__file__).resolve(),
            "runpod_capture.py": Path(rc0.__file__).resolve(),
            "capture.py": Path(_capture_mod.__file__).resolve(),
            "fulldepth_models.py": Path(fm.__file__).resolve(),
            "fulldepth_workloads.py": Path(_fw_mod.__file__).resolve()}


def source_digests():
    return {name: digest(path) for name, path in source_paths().items()}


# ----------------------------------------------------------------------------------------------- heads
def parse_heads(spec, hq, n_layers):
    """Head plan {layer: [original query head ids]} for layers 0..n_layers-1, plus a descriptor."""
    if not isinstance(hq, int) or hq < 1 or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError("查询头数与层数必须为正整数")
    spec = DEFAULT_HEADS if spec is None else str(spec).strip()
    if spec == "all":
        heads = list(range(hq))
        return {li: list(heads) for li in range(n_layers)}, dict(spec=spec, kind="all")
    match = re.fullmatch(r"random:(\d+):(\d+)", spec)
    if match:
        k, seed = int(match.group(1)), int(match.group(2))
        check = [0, hq // 2]
        if len(set(check)) != 2:
            raise ValueError("random 模式需要两个不同的核对头 0 与 Hq/2")
        pool = [h for h in range(hq) if h not in check]
        if not 1 <= k <= len(pool):
            raise ValueError(f"random:K 需 1 <= K <= {len(pool)}")
        rng = np.random.default_rng(seed)
        plan = {}
        for li in range(n_layers):  # drawn for every model layer, independent of --layers
            draw = rng.choice(len(pool), size=k, replace=False)
            plan[li] = sorted(set(check) | {pool[int(i)] for i in draw})
        return plan, dict(spec=spec, kind="random", k=k, seed=seed, check_heads=check,
                          rng="numpy.random.default_rng(seed).choice(pool, k, replace=False) per layer 0..L-1",
                          numpy=np.__version__)
    heads = []
    for token in spec.split(","):
        token = token.strip()
        if token == "Hq/2":
            heads.append(hq // 2)
        elif re.fullmatch(r"\d+", token):
            heads.append(int(token))
        else:
            raise ValueError(f"无法解析的 head 记号：{token!r}")
    _check_heads(heads, hq)
    kind = "default" if heads == [0, hq // 2] else "explicit"
    return {li: list(heads) for li in range(n_layers)}, dict(spec=spec, kind=kind)


def _check_heads(heads, hq):
    if (not heads or len(set(heads)) != len(heads)
            or any(not isinstance(h, int) or isinstance(h, bool) or not 0 <= h < hq for h in heads)):
        raise ValueError("必须选择至少一个、互不相同的合法原始查询头")


def select_heads(q, k, v, heads=None, dedup_kv=False):
    """Real GQA map kv = h // (Hq/Hkv).  Always returns K/V expanded per selected query head (used for
    verification); with dedup_kv also the unique KV heads to store and the per-head tensor index."""
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape[1:] != k.shape[1:]:
        raise ValueError("Q/K/V 必须具有兼容的 [H,N,d] 形状")
    hq, hkv = q.shape[0], k.shape[0]
    if hq < 1 or hkv < 1 or hq % hkv:
        raise ValueError("查询头数量或 GQA 分组无效")
    heads = [0, hq // 2] if heads is None else list(heads)
    _check_heads(heads, hq)
    kv_ids = [head // (hq // hkv) for head in heads]
    out = dict(q=q[heads].contiguous(), k=k[kv_ids].contiguous(), v=v[kv_ids].contiguous(),
               heads=heads, kv_ids=kv_ids, hq=hq, hkv=hkv)
    if dedup_kv:
        stored = sorted(set(kv_ids))
        out.update(k_kv=k[stored].contiguous(), v_kv=v[stored].contiguous(), stored_kv_ids=stored,
                   kv_tensor_index=[stored.index(x) for x in kv_ids])
    return out


def selected_qkv(q, k, v, original_head_ids=None):
    """Archived signature; the 'exactly two heads' check is relaxed to 'at least one distinct head'."""
    s = select_heads(q, k, v, original_head_ids)
    return s["q"], s["k"], s["v"], s["heads"], s["kv_ids"]


# ---------------------------------------------------------------------------------------------- inputs
def load_inputs_synthetic(wl_dir):
    """Frozen NIAH/VT/FWE-only inputs (built with --no-lb, e.g. data/wl/fd_llama3b_128k): same byte-level
    checks as runpod_capture.load_inputs minus the LongBench part."""
    from fulldepth_workloads import validate_manifest
    root = Path(wl_dir).resolve()
    if (root / "longbench_manifest.json").exists() or (root / "meta_lb.json").exists():
        raise ValueError("目录含 LongBench 清单：请用默认装载（可配 --tasks 只取合成任务）")
    required = ("model_manifest.json", "workload_manifest.json", "meta.json")
    for filename in required:
        if not (root / filename).is_file() or (root / filename).is_symlink():
            raise ValueError(f"缺少独立冻结来源清单，或输入为符号链接：{filename}")
    model = read_json(root / "model_manifest.json")
    fm.validate_manifest(model, model["model"], model["model_revision"], model["tokenizer_revision"])
    identity_sha = object_digest(model)
    workloads = read_json(root / "workload_manifest.json")
    if workloads.get("model_manifest_sha256") != identity_sha:
        raise ValueError("合成工作负载未绑定当前固定模型/tokenizer")
    rows = validate_manifest(root, model_name=model["model"])
    if len(rows) != len({row["seq_id"] for row in rows}):
        raise ValueError("工作负载含重复 seq_id")
    files = {name: digest(root / name) for name in required}
    for row in rows:
        sid = _safe_sid(row["seq_id"])
        path = root / (sid + ".npy")
        if path.is_symlink():
            raise ValueError("工作负载 token 文件禁止符号链接")
        if row["workload"] not in SYNTHETIC_TASKS or row.get("model") != model["model"]:
            raise ValueError("逐序列任务或模型身份与冻结输入不符")
        ids = np.load(path, allow_pickle=False)
        if ids.ndim != 1 or ids.dtype != np.int64 or len(ids) != row["N"] or len(ids) < 2:
            raise ValueError(f"输入 token 维度、dtype 或长度不匹配：{sid}")
        files[path.name] = digest(path)
    return model, rows, files


def select_sequences_r3(rows, tasks=None, items=None, max_seqs=None):
    """tasks/items both None and max_seqs in 1..40 -> archived runpod_capture.select_sequences.
    Otherwise items (default 0..7) x tasks (default the five archived tasks), interleaved by item as in
    the archive; item i of a task must be its i-th row and be named '<task>_<i>'."""
    if tasks is None and items is None:
        return rc0.select_sequences(rows, 40 if max_seqs is None else max_seqs)
    tasks = tuple(TASKS if tasks is None else tasks)
    items = list(range(8) if items is None else items)
    if (not tasks or len(set(tasks)) != len(tasks) or any(t not in TASKS for t in tasks)
            or not items or len(set(items)) != len(items)
            or any(not isinstance(i, int) or i < 0 for i in items)):
        raise ValueError("--tasks/--items 必须是无重复的合法任务与非负条目号")
    if len(rows) != len({row["seq_id"] for row in rows}):
        raise ValueError("工作负载含重复序列")
    grouped = {task: [row for row in rows if row["workload"] == task] for task in tasks}
    selected = []
    for i in items:
        for task in tasks:
            if i >= len(grouped[task]):
                raise ValueError(f"任务 {task} 没有条目 {i}")
            row = grouped[task][i]
            if row["seq_id"] != f"{task}_{i}":
                raise ValueError(f"条目顺序与 seq_id 不符：{row['seq_id']} != {task}_{i}")
            selected.append(row)
    if max_seqs is not None:
        if not isinstance(max_seqs, int) or not 1 <= max_seqs <= len(selected):
            raise ValueError("--max-seqs 超出所选序列数")
        selected = selected[:max_seqs]
    return selected


# ------------------------------------------------------------------------------------- numerics/env
def force_numerics():
    """TF32 off for every fp32 matmul (the verification and any on-pod analyser); bf16 flags untouched
    (the native forward must see the archived defaults)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    state = numerics_state()
    if state["cuda_matmul_allow_tf32"] or state["cudnn_allow_tf32"] or state["float32_matmul_precision"] != "highest":
        raise RuntimeError(f"TF32 未能关闭：{state}")
    return state


def numerics_state():
    return dict(cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_bf16_reduced_precision_reduction=bool(
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction))


def software_state(device=None):
    import transformers
    out = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               numpy=np.__version__, cuda=torch.version.cuda)
    if device is not None and torch.cuda.is_available():
        out["gpu_name"] = torch.cuda.get_device_name(device)
        out["gpu_capability"] = list(torch.cuda.get_device_capability(device))
    return out


# ------------------------------------------------------------------------------------ artifacts
def _manifest_entry(path, expected, sha, n_heads=2):
    return dict(path=path.name, model_family=expected["model_family"], seq_id=expected["seq_id"],
                layer=expected["layer"], heads=list(range(n_heads)), model_revision=expected["model_revision"],
                provenance="real_postrope_capture", artifact_sha256=sha,
                protocol_hash=expected["protocol_hash"])


def _artifact_record(path, expected, n_heads=2, dedup_kv=False):
    """Archived logic; the orphan check uses the planned head count and layout instead of '2'."""
    if not path.exists():
        return None
    if path.is_symlink():
        raise ValueError("捕获输出不接受符号链接")
    receipt_path = path.with_suffix(".ok.json")
    sha = digest(path)
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("artifact_sha256") != sha or receipt.get("identity") != expected:
            raise ValueError(f"旧捕获文件 SHA 或 source 身份不匹配，禁止覆盖：{path.name}")
        if receipt.get("entry") != _manifest_entry(path, expected, sha, n_heads):
            raise ValueError("逐层收据的 manifest 条目与 source 身份不符")
        return receipt["entry"]
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if any(blob.get(key) != value for key, value in expected.items()):
        raise ValueError(f"旧捕获 source 身份不匹配，禁止覆盖：{path.name}")
    q = blob.get("Q")
    k, v = (blob.get("K_kv"), blob.get("V_kv")) if dedup_kv else (blob.get("K"), blob.get("V"))
    ok = all(isinstance(x, torch.Tensor) and x.ndim == 3 and x.dtype == torch.bfloat16 for x in (q, k, v))
    if ok:
        if dedup_kv:
            ok = ("K" not in blob and k.shape == v.shape and k.shape[1:] == q.shape[1:]
                  and k.shape[0] == len(blob.get("stored_kv_ids", ()))
                  and len(blob.get("kv_tensor_index", ())) == q.shape[0])
        else:
            ok = q.shape == k.shape == v.shape
        ok = ok and q.shape[0] == n_heads and all(torch.isfinite(x).all().item() for x in (q, k, v))
    if not ok:
        raise ValueError("孤立捕获文件张量无效，不允许恢复")
    err = blob.get("verify_rel_err", math.nan)
    if not math.isfinite(err) or not 0 <= err < FAIL_TOL:
        raise ValueError("孤立捕获文件没有通过真实输出核验")
    if not (math.isfinite(blob.get("scale", math.nan)) and blob["scale"] > 0):
        raise ValueError("孤立捕获文件 scale 无效")
    entry = _manifest_entry(path, expected, sha, n_heads)
    atomic_json(receipt_path, dict(identity=expected, artifact_sha256=sha, entry=entry))
    return entry


def _save_layer(path, blob, expected, n_heads=2):
    import uuid
    if path.exists():
        raise FileExistsError(f"禁止覆盖已有捕获文件：{path}")
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with tmp.open("wb") as handle:
        torch.save(blob, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(tmp, path)
    tmp.unlink()
    sha = digest(path)
    entry = _manifest_entry(path, expected, sha, n_heads)
    atomic_json(path.with_suffix(".ok.json"), dict(identity=expected, artifact_sha256=sha, entry=entry))
    return entry


def _heads_for(head_plan, li, hq):
    if head_plan is None:
        return [0, hq // 2]
    if isinstance(head_plan, dict):
        return list(head_plan[li])
    return list(head_plan)


def _planned_count(head_plan, li):
    """Head count known before the forward (for resume checks); None -> archived default 2."""
    if head_plan is None:
        return 2
    return len(head_plan[li]) if isinstance(head_plan, dict) else len(head_plan)


# -------------------------------------------------------------------------------------- capture
def capture_sequence(model, ids, row, layer_ids, out_dir, identity, check_stop=lambda: None, on_saved=None,
                     verify_tile=256, head_plan=None, dedup_kv=False, persist=True, layer_sink=None):
    """One native prefill.  head_plan: None (archived [0, Hq/2]), a list for every layer, or {layer: list}.
    persist=False writes nothing (no files, markers or resume) and needs layer_sink; layer_sink(record)
    gets, per verified layer, GPU bf16 tensors q [H,N,d], k/v expanded [H,N,d] (and k_kv/v_kv with
    dedup_kv) plus heads, kv_ids, scale, verify_rel_err, layer, seq_id; it runs before the layer is saved."""
    if not persist and layer_sink is None:
        raise ValueError("persist=False 需要 layer_sink，否则捕获没有去处")
    root = Path(out_dir) if persist else None
    if persist:
        root.mkdir(parents=True, exist_ok=True)
    if getattr(model, "_fulldepth_attached", False):
        raise ValueError("捕获必须使用未安装压缩接口的原生模型")
    decoder = model.model.layers
    if not layer_ids or len(set(layer_ids)) != len(layer_ids) or any(not 0 <= li < len(decoder) for li in layer_ids):
        raise ValueError("捕获层必须是无重复合法层号")
    if isinstance(head_plan, dict) and any(li not in head_plan for li in layer_ids):
        raise ValueError("head_plan 缺少所捕获层")
    if verify_tile < 1:
        raise ValueError("verify_tile 必须为正")
    arr = np.asarray(ids)
    if arr.ndim != 1 or arr.dtype != np.int64 or len(arr) != row["N"]:
        raise ValueError("逐序列 token 形状或长度与元数据不符")
    sid = _safe_sid(row["seq_id"])
    identities = {li: _layer_identity(identity, row, li) for li in layer_ids}
    existing, entries, summaries = {}, [], []
    done_path = root / f"{sid}.done.json" if persist else None
    if persist:
        for li in layer_ids:
            record = _artifact_record(root / f"{sid}.L{li}.pt", identities[li],
                                      _planned_count(head_plan, li), dedup_kv)
            if record is not None:
                existing[li] = record
                entries.append(record)
        if done_path.exists():
            done = read_json(done_path)
            if done.get("protocol_hash") != identity["protocol_hash"] or done.get("layers") != list(layer_ids):
                raise ValueError("序列完成标记与冻结 source 或层集合不匹配")
            if len(existing) != len(layer_ids):
                raise ValueError("序列完成标记存在，但对应逐层捕获丢失")
            return entries
    hooks, pending, seen = [], {}, []
    device = next(model.parameters()).device
    start = time.monotonic()
    try:
        for li in layer_ids:
            attn = decoder[li].self_attn

            def before_attention(module, args, kwargs, li=li):
                check_stop()
                if li in seen or li in pending:
                    raise RuntimeError("同一序列 attention 层被执行多次")
                seen.append(li)
                if li in existing:
                    return
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                pe = kwargs.get("position_embeddings")
                if pe is None:
                    pe = next((a for a in args if isinstance(a, tuple) and len(a) == 2
                               and all(torch.is_tensor(x) for x in a)), None)
                if hidden is None or pe is None:
                    raise RuntimeError("原生层未提供 hidden_states 或 position_embeddings")
                q, k, v = recompute_qkv(module, hidden, pe)
                sel = select_heads(q, k, v, _heads_for(head_plan, li, q.shape[0]), dedup_kv)
                scale = float(getattr(module, "scaling", q.shape[-1] ** -0.5))
                if not math.isfinite(scale) or scale <= 0:
                    raise RuntimeError("原生 attention scale 无效")
                sel["scale"] = scale
                pending[li] = sel

            def before_oproj(module, args, li=li):
                check_stop()
                if li in existing:
                    return
                if li not in pending:
                    raise RuntimeError("o_proj 没有对应原生 QKV 输入")
                saved = pending.pop(li)
                q, k, v = (saved[key] for key in ("q", "k", "v"))
                heads = saved["heads"]
                n, d = q.shape[1:]
                reference = args[0]
                if reference.shape != (1, n, saved["hq"] * d):
                    raise RuntimeError("原生 o_proj 输入形状不符")
                reference = reference[0].reshape(n, saved["hq"], d)[:, heads, :].reshape(n, len(heads) * d)
                if not all(torch.isfinite(x).all().item() for x in (q, k, v, reference)):
                    raise RuntimeError("捕获 QKV 或原生输出非有限")
                # 独立 fp32 因果密集乘法，不读取原生 SDPA 的权重或输出作重建（K/V 按查询头展开核验）。
                error = verify_attention(q, k, v, reference, scale=saved["scale"], tile=verify_tile)
                check_stop()
                if not math.isfinite(error) or not 0 <= error < FAIL_TOL:
                    raise RuntimeError(f"真实原生输出核验失败：{sid} L{li} rel={error}")
                bf = torch.bfloat16
                if layer_sink is not None:
                    rec = dict(seq_id=sid, layer=li, heads=list(heads), kv_ids=list(saved["kv_ids"]),
                               hq=saved["hq"], hkv=saved["hkv"], scale=saved["scale"], verify_rel_err=error,
                               q=q.detach().to(dtype=bf), k=k.detach().to(dtype=bf), v=v.detach().to(dtype=bf))
                    if dedup_kv:
                        rec.update(k_kv=saved["k_kv"].detach().to(dtype=bf), v_kv=saved["v_kv"].detach().to(dtype=bf),
                                   stored_kv_ids=list(saved["stored_kv_ids"]),
                                   kv_tensor_index=list(saved["kv_tensor_index"]))
                    layer_sink(rec)
                    del rec
                summaries.append(dict(seq_id=sid, layer=li, heads=list(heads), verify_rel_err=error))
                if not persist:
                    print(f"[S28 捕获/内存] {sid} L{li}: 核验={error:.3g} heads={len(heads)}", flush=True)
                    return
                cpu = dict(device="cpu", dtype=bf)
                blob = dict(identities[li], Q=q.detach().to(**cpu).contiguous())
                if dedup_kv:
                    blob.update(K_kv=saved["k_kv"].detach().to(**cpu).contiguous(),
                                V_kv=saved["v_kv"].detach().to(**cpu).contiguous())
                else:
                    blob.update(K=k.detach().to(**cpu).contiguous(), V=v.detach().to(**cpu).contiguous())
                scope = VERIFY_SCOPE_2 if len(heads) == 2 else (
                    f"{len(heads)} 个选定头的全部因果查询行，相对原生 o_proj 输入的 Frobenius 误差")
                blob.update(scale=saved["scale"], verify_rel_err=error, verify_scope=scope,
                            verify_kernel="独立分块 fp32 QK-softmax-V", verify_tile=verify_tile,
                            verify_warning=error >= WARN_TOL, original_head_ids=list(heads),
                            original_kv_ids=list(saved["kv_ids"]), original_num_query_heads=saved["hq"],
                            original_num_kv_heads=saved["hkv"], gqa_expanded=not dedup_kv,
                            input_tokens=n, head_dim=d)
                if dedup_kv:
                    blob.update(capture_layout="dedup_kv", stored_kv_ids=list(saved["stored_kv_ids"]),
                                kv_tensor_index=list(saved["kv_tensor_index"]))
                entry = _save_layer(root / f"{sid}.L{li}.pt", blob, identities[li], len(heads))
                entries.append(entry)
                if on_saved is not None:
                    on_saved(entry)
                print(f"[真实捕获] {sid} L{li}: 核验={error:.3g} heads={heads} kv={saved['kv_ids']}", flush=True)

            hooks.append(attn.register_forward_pre_hook(before_attention, with_kwargs=True))
            hooks.append(attn.o_proj.register_forward_pre_hook(before_oproj))
        check_stop()
        with torch.inference_mode():
            output = model(input_ids=torch.from_numpy(arr).to(device).unsqueeze(0),
                           use_cache=False, logits_to_keep=1)
            if hasattr(output, "logits") and not torch.isfinite(output.logits).all().item():
                raise RuntimeError("原生模型 logits 非有限")
        check_stop()
        if not persist:
            if sorted(seen) != sorted(layer_ids) or pending or len(summaries) != len(layer_ids):
                raise RuntimeError("原生全层遍历不完整")
            return summaries
        if sorted(seen) != sorted(layer_ids) or pending or len(entries) != len(layer_ids):
            raise RuntimeError("原生全层遍历不完整，禁止序列完成标记")
        atomic_json(done_path, dict(seq_id=sid, layers=list(layer_ids), protocol_hash=identity["protocol_hash"],
                    elapsed_s=time.monotonic()-start, status="complete", native_forward=True))
        failure_path = root / f"{sid}.failure.json"
        if failure_path.exists():
            prior = read_json(failure_path)
            if prior.get("protocol_hash") != identity["protocol_hash"]:
                raise ValueError("旧失败记录的 source 身份不同，禁止改写")
            atomic_json(failure_path, dict(prior, status="recovered", recovered_layers=list(layer_ids)))
        return entries
    except BaseException as exc:
        if persist:
            atomic_json(root / f"{sid}.failure.json", dict(seq_id=sid, protocol_hash=identity["protocol_hash"],
                        status="stopped" if isinstance(exc, CaptureStopped) else "failed",
                        error=str(exc), exception_type=type(exc).__name__,
                        completed_layers=[e["layer"] for e in entries]))
        raise
    finally:
        for handle in hooks:
            handle.remove()
        pending.clear()


# ------------------------------------------------------------------------------------------- plan
def build_plan(args, model_manifest, selected, inputs, software, numerics):
    """Archived plan fields (same values for the same selection) + the S28 fields."""
    config = model_manifest["config"]
    n_layers = config["num_hidden_layers"]
    hq = config["num_attention_heads"]
    layers = list(range(n_layers)) if args.layers is None else sorted(args.layers)
    if not layers or len(layers) != len(set(layers)) or any(not 0 <= li < n_layers for li in layers):
        raise ValueError("--layers 必须是无重复的合法层号")
    family = {"llama": "llama", "qwen3": "qwen", "mistral": "mistral"}.get(config["model_type"])
    if family is None:
        raise ValueError("正式捕获只支持已验证的 Llama/Qwen3/Mistral 架构")
    full_plan, head_desc = parse_heads(args.heads, hq, n_layers)
    head_plan = {li: full_plan[li] for li in layers}
    uniform = all(head_plan[li] == head_plan[layers[0]] for li in layers)
    plan = dict(schema=SCHEMA, model=model_manifest["model"], model_family=family,
                model_revision=model_manifest["model_revision"], model_manifest_sha256=object_digest(model_manifest),
                source_sha256=source_digests(), frozen_input_files_sha256=inputs,
                input_sha256={r["seq_id"]: inputs[r["seq_id"] + ".npy"] for r in selected},
                selected_sequences=[r["seq_id"] for r in selected], layers=layers,
                original_head_ids=head_plan[layers[0]] if uniform else "per_layer",
                verify_tile=args.verify_tile, verify_fail_tolerance=FAIL_TOL,
                capture_tool=TOOL, head_spec=head_desc,
                head_plan={str(li): head_plan[li] for li in layers},
                kv_layout="dedup_kv" if args.dedup_kv else "expanded",
                input_mode="synthetic_only" if args.synthetic_only else "frozen_with_longbench",
                tasks=None if args.tasks is None else list(args.tasks),
                items=None if args.items is None else list(args.items),
                numerics=numerics, software=software)
    plan["protocol_hash"] = object_digest(plan)
    return plan, layers, head_plan


def run(args):
    if not math.isfinite(args.budget_hours) or args.budget_hours <= 0:
        raise ValueError("预算必须为有限正小时数")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("正式捕获只接受 CUDA；CPU 仅通过测试注入小模型")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，禁止用 CPU 冒充正式 GPU 捕获")
    if device.index is not None:
        torch.cuda.set_device(device)
    numerics = force_numerics()
    software = software_state(device)
    source = Path(args.wl_dir).resolve()
    root = Path(args.out_dir).resolve()
    if root == source or root in source.parents or source in root.parents:
        raise ValueError("输入和捕获输出目录必须相互独立")
    if args.synthetic_only:
        model_manifest, rows, inputs = load_inputs_synthetic(source)
        tasks = SYNTHETIC_TASKS if args.tasks is None else args.tasks
        selected = select_sequences_r3(rows, tasks, args.items, args.max_seqs)
    else:
        model_manifest, rows, inputs = rc0.load_inputs(source)
        selected = select_sequences_r3(rows, args.tasks, args.items, args.max_seqs)
    plan, layers, head_plan = build_plan(args, model_manifest, selected, inputs, software, numerics)
    source_sha = plan["source_sha256"]
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "capture_plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("旧捕获计划与当前输入、源码、head 集合或环境不同；禁止覆盖，请新建输出目录")
        else:
            if any(p.name != ".capture.lock" for p in root.iterdir()):
                raise ValueError("非空输出目录没有可信捕获计划，禁止覆盖")
            atomic_json(plan_path, plan)
        state_path = root / "capture_state.json"
        old = read_json(state_path) if state_path.exists() else {}
        spent = float(old.get("spent_seconds", 0))
        if old.get("active_since_unix") is not None:
            spent += max(0, time.time() - old["active_since_unix"])
        if not math.isfinite(spent) or spent < 0:
            raise ValueError("累计捕获预算账本无效")
        start = time.monotonic()
        start_wall = time.time()
        entries = {}
        stopped = {"signal": None}
        previous_handlers = {}

        def check_stop():
            if stopped["signal"] is not None:
                raise CaptureStopped(f"收到停止信号 {stopped['signal']}")
            if args.stop_file and Path(args.stop_file).exists():
                raise CaptureStopped("外部 STOP 文件存在")
            if spent + time.monotonic() - start >= args.budget_hours * 3600:
                raise CaptureStopped("累计捕获预算耗尽")

        def state(status, active=True, **extra):
            atomic_json(state_path, dict(schema=SCHEMA, protocol_hash=plan["protocol_hash"], status=status,
                spent_seconds=spent if active else spent + time.monotonic() - start,
                active_since_unix=start_wall if active else None,
                elapsed_seconds=spent + time.monotonic() - start,
                budget_seconds=args.budget_hours*3600, completed_layer_files=len(entries),
                expected_layer_files=len(selected)*len(layers), **extra))

        def saved(entry):
            entries[(entry["seq_id"], entry["layer"])] = entry
            atomic_json(root / "manifest.json", sorted(entries.values(), key=lambda e: (e["seq_id"], e["layer"])))
            state("running")

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda signum, frame: stopped.update(signal=signum))
        model = None
        try:
            for row in selected:
                for li in layers:
                    check_stop()
                    entry = _artifact_record(root / f"{row['seq_id']}.L{li}.pt", _layer_identity(plan, row, li),
                                             len(head_plan[li]), args.dedup_kv)
                    if entry is not None:
                        entries[(entry["seq_id"], li)] = entry
            atomic_json(root / "manifest.json", sorted(entries.values(), key=lambda e: (e["seq_id"], e["layer"])))
            all_done = all((root / f"{row['seq_id']}.done.json").exists() for row in selected)
            if all_done and len(entries) == len(selected)*len(layers):
                for row in selected:
                    done = read_json(root / f"{row['seq_id']}.done.json")
                    if done.get("protocol_hash") != plan["protocol_hash"] or done.get("layers") != layers:
                        raise ValueError("完成标记与捕获计划不匹配")
                state("complete", active=False)
                return 0
            check_stop()
            state("loading")
            model, _ = fm.load_model(model_manifest)
            if getattr(model.config, "_attn_implementation", None) != "sdpa":
                raise RuntimeError("实际模型不是冻结的原生 sdpa")
            if numerics_state() != numerics:
                raise RuntimeError("加载模型后数值设置被改变")
            for row in selected:
                check_stop()
                path = source / (row["seq_id"] + ".npy")
                if digest(path) != plan["input_sha256"][row["seq_id"]]:
                    raise ValueError("捕获期间输入 SHA 漂移")
                capture_sequence(model, np.load(path, allow_pickle=False), row, layers, root, plan,
                                 check_stop=check_stop, on_saved=saved, verify_tile=args.verify_tile,
                                 head_plan=head_plan, dedup_kv=args.dedup_kv)
            if source_digests() != source_sha:
                raise ValueError("捕获期间源码漂移，禁止标记本轮完成")
            if {name: digest(source / name) for name in inputs} != inputs:
                raise ValueError("捕获期间冻结输入或元数据漂移，禁止标记本轮完成")
            state("complete", active=False)
            return 0
        except CaptureStopped as exc:
            state("stopped", active=False, reason=str(exc))
            print(f"[真实捕获] 已保留 {len(entries)} 个层文件：{exc}", flush=True)
            return 2
        except BaseException as exc:
            state("failed", active=False, error=str(exc), exception_type=type(exc).__name__)
            raise
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            del model
            torch.cuda.empty_cache()


def _csv_ints(text):
    return [int(x) for x in text.split(",") if x.strip() != ""]


def _csv_str(text):
    return [x.strip() for x in text.split(",") if x.strip()]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wl-dir", required=True, help="冻结的 data/wl/<run> 目录")
    parser.add_argument("--out-dir", required=True, help="单模型、单 head 集合的独立捕获输出目录")
    parser.add_argument("--max-seqs", type=int, default=None, help="默认：无 --tasks/--items 时 40，否则全部所选")
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--budget-hours", type=float, default=1.0)
    parser.add_argument("--stop-file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-tile", type=int, default=256)
    parser.add_argument("--heads", default=None, help="'0,Hq/2'（默认）| all | random:K:SEED | 显式列表")
    parser.add_argument("--dedup-kv", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--tasks", type=_csv_str, default=None, help="逗号分隔，如 niah,vt,fwe")
    parser.add_argument("--items", type=_csv_ints, default=None, help="逗号分隔条目号，如 0,1,4,5,6,7")
    return parser


def main():
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
