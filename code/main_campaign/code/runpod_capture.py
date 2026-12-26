#!/usr/bin/env python3
"""从冻结工作负载捕获真实原生全层 post-RoPE Q/K/V；不安装压缩接口。

每模型默认五任务各前八条唯一序列、所有层、两个原始查询头 0/Hq//2。
K/V 按真实 GQA 映射选取并展开到这两个头；逐层与原生 o_proj 输入独立
密集核验后转 CPU 原子保存。一次进程仅加载一次固定 bf16/sdpa 模型。

正式入口仅支持 CUDA；CPU 回归通过注入小模型调用 capture_sequence。
--budget-hours 限制此输出目录的累计执行时间，不是云资源计费监管器。
失败保留逐层成功文件及失败标记；只允许完全相同源码与输入的断点恢复。
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import time
import uuid

import numpy as np
import torch

from capture import FAIL_TOL, WARN_TOL, recompute_qkv, verify_attention
import fulldepth_models as fm

SCHEMA = "runpod-real-postrope-capture-v1"
TASKS = ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")
SOURCE_FILES = ("runpod_capture.py", "capture.py", "fulldepth_models.py", "fulldepth_workloads.py")


class CaptureStopped(RuntimeError):
    """已到累计预算、收到信号或外部停止文件；已成功的层仍可恢复。"""


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    def reject(value):
        raise ValueError(f"非法 JSON 数值：{value}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _safe_sid(sid):
    if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", sid):
        raise ValueError("序列标识必须是安全的单段文件名")
    return sid


def load_inputs(wl_dir):
    """逐字节核验冻结模型、合成题和 LongBench 来源，不下载或重建输入。"""
    from fulldepth_workloads import validate_manifest
    root = Path(wl_dir).resolve()
    required = ("model_manifest.json", "workload_manifest.json", "longbench_manifest.json",
                "meta.json", "meta_lb.json")
    for filename in required:
        if not (root / filename).is_file() or (root / filename).is_symlink():
            raise ValueError(f"缺少独立冻结来源清单，或输入为符号链接：{filename}")
    model = read_json(root / "model_manifest.json")
    fm.validate_manifest(model, model["model"], model["model_revision"], model["tokenizer_revision"])
    identity_sha = object_digest(model)
    workloads = read_json(root / "workload_manifest.json")
    if workloads.get("model_manifest_sha256") != identity_sha:
        raise ValueError("合成工作负载未绑定当前固定模型/tokenizer")
    synthetic = validate_manifest(root, model_name=model["model"])
    seq_len = workloads["config"]["seq_len"]
    lb = read_json(root / "longbench_manifest.json")
    lb_rows = read_json(root / "meta_lb.json")
    if (lb.get("model") != model["model"] or lb.get("seq_len") != seq_len
            or lb.get("model_manifest_sha256") != identity_sha
            or lb.get("meta_sha256") != digest(root / "meta_lb.json")):
        raise ValueError("LongBench 来源身份或元数据 SHA 与冻结输入不符")
    if set(lb.get("input_sha256", {})) != {row["seq_id"] for row in lb_rows}:
        raise ValueError("LongBench 来源清单未完整覆盖样本")
    rows = synthetic + lb_rows
    if len(rows) != len({row["seq_id"] for row in rows}):
        raise ValueError("工作负载含重复 seq_id")
    files = {name: digest(root / name) for name in required}
    for row in rows:
        sid = _safe_sid(row["seq_id"])
        path = root / (sid + ".npy")
        if path.is_symlink():
            raise ValueError("工作负载 token 文件禁止符号链接")
        if row["workload"] not in TASKS or row.get("model") != model["model"]:
            raise ValueError("逐序列任务或模型身份与冻结输入不符")
        ids = np.load(path, allow_pickle=False)
        if ids.ndim != 1 or ids.dtype != np.int64 or len(ids) != row["N"] or len(ids) < 2:
            raise ValueError(f"输入 token 维度、dtype 或长度不匹配：{sid}")
        sha = digest(path)
        if row["workload"].startswith("lb_") and sha != lb["input_sha256"][sid]:
            raise ValueError(f"LongBench token SHA 不匹配：{sid}")
        files[path.name] = sha
    return model, rows, files


def select_sequences(rows, max_seqs=40):
    """按任务交错排列，预算提前用尽时不先偏向单一任务。"""
    if not isinstance(max_seqs, int) or not 1 <= max_seqs <= 40:
        raise ValueError("--max-seqs 必须在 1..40，默认五任务各前八条")
    if len(rows) != len({row["seq_id"] for row in rows}):
        raise ValueError("工作负载含重复序列")
    grouped = {task: [row for row in rows if row["workload"] == task][:8] for task in TASKS}
    if any(not values for values in grouped.values()):
        raise ValueError("捕获计划必须具有完整五任务输入")
    selected = [grouped[task][i] for i in range(8) for task in TASKS if i < len(grouped[task])]
    if len(selected) < max_seqs:
        raise ValueError("五任务输入不足以提供请求的唯一序列数量")
    return selected[:max_seqs]


def selected_qkv(q, k, v, original_head_ids=None):
    """真实 GQA 为 query_head // (Hq/Hkv)，不把截取后头号用于映射。"""
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or q.shape[1:] != k.shape[1:]:
        raise ValueError("Q/K/V 必须具有兼容的 [H,N,d] 形状")
    hq, hkv = q.shape[0], k.shape[0]
    if hq < 2 or hkv < 1 or hq % hkv:
        raise ValueError("查询头数量或 GQA 分组无效")
    heads = [0, hq // 2] if original_head_ids is None else list(original_head_ids)
    if len(heads) != 2 or len(set(heads)) != 2 or any(not isinstance(h, int) or not 0 <= h < hq for h in heads):
        raise ValueError("必须选择两个不同的合法原始查询头")
    kv_ids = [head // (hq // hkv) for head in heads]
    return q[heads].contiguous(), k[kv_ids].contiguous(), v[kv_ids].contiguous(), heads, kv_ids


def _layer_identity(identity, row, li):
    sid = _safe_sid(row["seq_id"])
    return dict(schema=SCHEMA, provenance="real_postrope_capture", seq_id=sid,
        workload=row["workload"], layer=int(li), model=identity["model"],
        model_family=identity["model_family"], model_revision=identity["model_revision"],
        model_manifest_sha256=identity["model_manifest_sha256"],
        source_sha256=identity["source_sha256"], input_sha256=identity["input_sha256"][sid],
        metadata_sha256=object_digest(row), protocol_hash=identity["protocol_hash"])


def _artifact_record(path, expected):
    """存在文件只在身份与内容完整核验后复用，孤立 pt 可原子恢复收据。"""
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
        if receipt.get("entry") != _manifest_entry(path, expected, sha):
            raise ValueError("逐层收据的 manifest 条目与 source 身份不符")
        return receipt["entry"]
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if any(blob.get(key) != value for key, value in expected.items()):
        raise ValueError(f"旧捕获 source 身份不匹配，禁止覆盖：{path.name}")
    q, k, v = (blob.get(name) for name in ("Q", "K", "V"))
    if (not all(isinstance(x, torch.Tensor) and x.ndim == 3 and x.dtype == torch.bfloat16
                for x in (q, k, v)) or q.shape != k.shape or q.shape != v.shape
            or q.shape[0] != 2 or not all(torch.isfinite(x).all().item() for x in (q, k, v))):
        raise ValueError("孤立捕获文件张量无效，不允许恢复")
    err = blob.get("verify_rel_err", math.nan)
    if not math.isfinite(err) or not 0 <= err < FAIL_TOL:
        raise ValueError("孤立捕获文件没有通过真实输出核验")
    if not (math.isfinite(blob.get("scale", math.nan)) and blob["scale"] > 0):
        raise ValueError("孤立捕获文件 scale 无效")
    entry = _manifest_entry(path, expected, sha)
    atomic_json(receipt_path, dict(identity=expected, artifact_sha256=sha, entry=entry))
    return entry


def _manifest_entry(path, expected, sha):
    return dict(path=path.name, model_family=expected["model_family"], seq_id=expected["seq_id"],
                layer=expected["layer"], heads=[0, 1], model_revision=expected["model_revision"],
                provenance="real_postrope_capture", artifact_sha256=sha,
                protocol_hash=expected["protocol_hash"])


def _save_layer(path, blob, expected):
    if path.exists():
        raise FileExistsError(f"禁止覆盖已有捕获文件：{path}")
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with tmp.open("wb") as handle:
        torch.save(blob, handle)
        handle.flush()
        os.fsync(handle.fileno())
    # 排他硬链接保证不会覆盖另一个写者；目录级 flock 是第二道护栏。
    os.link(tmp, path)
    tmp.unlink()
    sha = digest(path)
    entry = _manifest_entry(path, expected, sha)
    atomic_json(path.with_suffix(".ok.json"), dict(identity=expected, artifact_sha256=sha, entry=entry))
    return entry


def capture_sequence(model, ids, row, layer_ids, out_dir, identity,
                     check_stop=lambda: None, on_saved=None, verify_tile=256):
    """单次原生 prefill；每层只保留两头 GPU 缓冲，核验后立即移到 CPU 落盘。"""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if getattr(model, "_fulldepth_attached", False):
        raise ValueError("捕获必须使用未安装压缩接口的原生模型")
    decoder = model.model.layers
    if not layer_ids or len(set(layer_ids)) != len(layer_ids) or any(not 0 <= li < len(decoder) for li in layer_ids):
        raise ValueError("捕获层必须是无重复合法层号")
    if verify_tile < 1:
        raise ValueError("verify_tile 必须为正")
    arr = np.asarray(ids)
    if arr.ndim != 1 or arr.dtype != np.int64 or len(arr) != row["N"]:
        raise ValueError("逐序列 token 形状或长度与元数据不符")
    sid = _safe_sid(row["seq_id"])
    identities = {li: _layer_identity(identity, row, li) for li in layer_ids}
    existing, entries = {}, []
    for li in layer_ids:
        record = _artifact_record(root / f"{sid}.L{li}.pt", identities[li])
        if record is not None:
            existing[li] = record
            entries.append(record)
    done_path = root / f"{sid}.done.json"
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
                qs, ks, vs, heads, kv_ids = selected_qkv(q, k, v)
                scale = float(getattr(module, "scaling", q.shape[-1] ** -0.5))
                if not math.isfinite(scale) or scale <= 0:
                    raise RuntimeError("原生 attention scale 无效")
                pending[li] = dict(q=qs, k=ks, v=vs, heads=heads, kv_ids=kv_ids,
                                   hq=q.shape[0], hkv=k.shape[0], scale=scale)

            def before_oproj(module, args, li=li):
                check_stop()
                if li in existing:
                    return
                if li not in pending:
                    raise RuntimeError("o_proj 没有对应原生 QKV 输入")
                saved = pending.pop(li)
                q, k, v = (saved[key] for key in ("q", "k", "v"))
                n, d = q.shape[1:]
                reference = args[0]
                if reference.shape != (1, n, saved["hq"] * d):
                    raise RuntimeError("原生 o_proj 输入形状不符")
                reference = reference[0].reshape(n, saved["hq"], d)[:, saved["heads"], :].reshape(n, 2*d)
                if not all(torch.isfinite(x).all().item() for x in (q, k, v, reference)):
                    raise RuntimeError("捕获 QKV 或原生输出非有限")
                # 独立 fp32 因果密集乘法，不读取原生 SDPA 的权重或输出作重建。
                error = verify_attention(q, k, v, reference, scale=saved["scale"], tile=verify_tile)
                check_stop()
                if not math.isfinite(error) or not 0 <= error < FAIL_TOL:
                    raise RuntimeError(f"真实原生输出核验失败：{sid} L{li} rel={error}")
                blob = dict(identities[li], Q=q.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                            K=k.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                            V=v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                            scale=saved["scale"], verify_rel_err=error,
                            verify_scope="两个选定头的全部因果查询行，相对原生 o_proj 输入的 Frobenius 误差",
                            verify_kernel="独立分块 fp32 QK-softmax-V", verify_tile=verify_tile,
                            verify_warning=error >= WARN_TOL, original_head_ids=saved["heads"],
                            original_kv_ids=saved["kv_ids"], original_num_query_heads=saved["hq"],
                            original_num_kv_heads=saved["hkv"], gqa_expanded=True,
                            input_tokens=n, head_dim=d)
                entry = _save_layer(root / f"{sid}.L{li}.pt", blob, identities[li])
                entries.append(entry)
                if on_saved is not None:
                    on_saved(entry)
                print(f"[真实捕获] {sid} L{li}: 核验={error:.3g} heads={saved['heads']} kv={saved['kv_ids']}", flush=True)

            hooks.append(attn.register_forward_pre_hook(before_attention, with_kwargs=True))
            hooks.append(attn.o_proj.register_forward_pre_hook(before_oproj))
        check_stop()
        with torch.inference_mode():
            output = model(input_ids=torch.from_numpy(arr).to(device).unsqueeze(0),
                           use_cache=False, logits_to_keep=1)
            if hasattr(output, "logits") and not torch.isfinite(output.logits).all().item():
                raise RuntimeError("原生模型 logits 非有限")
        check_stop()
        if sorted(seen) != sorted(layer_ids) or pending or len(entries) != len(layer_ids):
            raise RuntimeError("原生全层遍历不完整，禁止序列完成标记")
        atomic_json(done_path, dict(seq_id=sid, layers=list(layer_ids), protocol_hash=identity["protocol_hash"],
                    elapsed_s=time.monotonic()-start, status="complete", native_forward=True))
        failure_path = root / f"{sid}.failure.json"
        if failure_path.exists():
            prior = read_json(failure_path)
            if prior.get("protocol_hash") != identity["protocol_hash"]:
                raise ValueError("旧失败记录的 source 身份不同，禁止改写")
            # 保留原始错误证据，只补充本轮已恢复，避免扫文件时误判仍然失败。
            atomic_json(failure_path, dict(prior, status="recovered", recovered_layers=list(layer_ids)))
        return entries
    except BaseException as exc:
        atomic_json(root / f"{sid}.failure.json", dict(seq_id=sid, protocol_hash=identity["protocol_hash"],
                    status="stopped" if isinstance(exc, CaptureStopped) else "failed",
                    error=str(exc), exception_type=type(exc).__name__, completed_layers=[e["layer"] for e in entries]))
        raise
    finally:
        for handle in hooks:
            handle.remove()
        pending.clear()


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
    source = Path(args.wl_dir).resolve()
    root = Path(args.out_dir).resolve()
    if root == source or root in source.parents or source in root.parents:
        raise ValueError("输入和捕获输出目录必须相互独立")
    model_manifest, rows, inputs = load_inputs(source)
    selected = select_sequences(rows, args.max_seqs)
    config = model_manifest["config"]
    n_layers = config["num_hidden_layers"]
    layers = list(range(n_layers)) if args.layers is None else sorted(args.layers)
    if not layers or len(layers) != len(set(layers)) or any(not 0 <= li < n_layers for li in layers):
        raise ValueError("--layers 必须是无重复的合法层号")
    family = {"llama": "llama", "qwen3": "qwen"}.get(config["model_type"])
    if family is None:
        raise ValueError("正式捕获只支持已验证的 Llama/Qwen3 架构")
    source_sha = {name: digest(Path(__file__).parent / name) for name in SOURCE_FILES}
    plan = dict(schema=SCHEMA, model=model_manifest["model"], model_family=family,
        model_revision=model_manifest["model_revision"], model_manifest_sha256=object_digest(model_manifest),
        source_sha256=source_sha, frozen_input_files_sha256=inputs,
        input_sha256={r["seq_id"]: inputs[r["seq_id"] + ".npy"] for r in selected},
        selected_sequences=[r["seq_id"] for r in selected], layers=layers,
        original_head_ids=[0, config["num_attention_heads"] // 2],
        verify_tile=args.verify_tile, verify_fail_tolerance=FAIL_TOL)
    plan["protocol_hash"] = object_digest(plan)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = root / "capture_plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("旧捕获计划与当前输入、源码或选择不同；禁止覆盖，请新建输出目录")
        else:
            if any(p.name != ".capture.lock" for p in root.iterdir()):
                raise ValueError("非空输出目录没有可信捕获计划，禁止覆盖")
            atomic_json(plan_path, plan)
        state_path = root / "capture_state.json"
        old = read_json(state_path) if state_path.exists() else {}
        spent = float(old.get("spent_seconds", 0))
        if old.get("active_since_unix") is not None:
            # 异常失联无法证明真实停机时刻，保守计入全部间隔，绝不重置预算。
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
                    entry = _artifact_record(root / f"{row['seq_id']}.L{li}.pt", _layer_identity(plan, row, li))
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
            for row in selected:
                check_stop()
                path = source / (row["seq_id"] + ".npy")
                if digest(path) != plan["input_sha256"][row["seq_id"]]:
                    raise ValueError("捕获期间输入 SHA 漂移")
                capture_sequence(model, np.load(path, allow_pickle=False), row, layers, root, plan,
                                 check_stop=check_stop, on_saved=saved, verify_tile=args.verify_tile)
            if {name: digest(Path(__file__).parent / name) for name in SOURCE_FILES} != source_sha:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wl-dir", required=True, help="冻结的 prepared/exp/wl/<run> 目录")
    parser.add_argument("--out-dir", required=True, help="单模型独立捕获输出目录")
    parser.add_argument("--max-seqs", type=int, default=40)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--budget-hours", type=float, default=1.0)
    parser.add_argument("--stop-file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify-tile", type=int, default=256)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
