"""端到端运行器：把 anchor 门控 + 零阶倾斜摘要接进全模型装置，逐单位跑任务分数与成本。

一个"单位" = (seq_id, arm)：用压缩 prefill 生成自己的 KV cache，之后逐 token 精确解码
（接口在 Nq==1 时自动走 sdpa），按 code/fulldepth.score 打分，写一个 JSON。

臂名：
  exact                      精确基线（CONFIG.mode="sdpa"）
  pred_eps<ε>                selector="pred"，level=ε（需要 --predictor）
  fixed_<mean|drop>_<frac>   selector="fixed"，level=frac（frac 写成 1/128 这种分数）
  tail_mean_<τ>              selector="tail"，level=τ，remainder="mean"
文件名里的 "/" 写成 "-"：fixed_mean_1/128 -> <seq_id>.fixed_mean_1-128.json。

结构门禁与 code/fulldepth.run_unit 一致：每层恰好一次 prefill；decode 每步每层一次；
压缩臂每层必须有且只有一条 stats。任一门禁不过就算这个单位失败（写 .failed 继续下一个）。
成本口径来自接口的 cost_pairs/exact_pairs（pair = 一个 query 对一个 key 的 QK+AV），
不含选择/排序成本，也不是实测加速比。

用法见文件末尾 main()；单位分片是静态的：按 (arm, seq_id) 排序后 index % nshards == shard。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import sys
import time
import uuid

import numpy as np

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
BOOT_ARMS = "exact"


# ----------------------------------------------------------------------------- 环境
def add_project_code_path(extra=None):
    """把项目 code/（fulldepth*.py）所在目录放进 sys.path。

    pod 上代码是拍平的（自己就在同一个目录）；仓库里则在 ../../code。"""
    cands = []
    if extra:
        cands.append(extra)
    if os.environ.get("FD_CODE_DIR"):
        cands.append(os.environ["FD_CODE_DIR"])
    cands += [SELF_DIR, os.path.join(SELF_DIR, "..", "..", "code"),
              os.path.join(SELF_DIR, "..", "code")]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.isfile(os.path.join(c, "fulldepth.py")):
            if c not in sys.path:
                sys.path.insert(0, c)
            return c
    raise RuntimeError("找不到项目 code/ 目录（需要 fulldepth.py）：用 --code-dir 或 FD_CODE_DIR 指定")


def load_gate(module_name="anchor_gate"):
    """导入接口模块；只有显式要求时才允许用桩。"""
    if SELF_DIR not in sys.path:
        sys.path.insert(0, SELF_DIR)
    gate = __import__(module_name)
    for key in ("CONFIG", "attach"):
        if not hasattr(gate, key):
            raise RuntimeError(f"{module_name} 缺少 {key}")
    return gate


# ----------------------------------------------------------------------------- 臂
FRAC_RE = r"(?:\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)"


def _num(text):
    if "/" in text:
        a, b = text.split("/", 1)
        return float(a) / float(b)
    return float(text)


ANCHOR_SETS = {1: [0], 2: [0, 31], 4: [0, 10, 21, 31], 8: [0, 4, 9, 13, 18, 22, 27, 31]}


def parse_arm(arm):
    """臂名 -> CONFIG 片段。非法臂名直接报错，不猜。后缀 @aK 表示块内用 K 个 anchor 选精算集合。"""
    anchors = [0]
    m = re.fullmatch(r"(.+)@a(\d+)", arm)
    if m:
        arm, k = m.group(1), int(m.group(2))
        if k not in ANCHOR_SETS:
            raise ValueError(f"不支持的 anchor 数：{k}")
        anchors = ANCHOR_SETS[k]
    spec = _parse_arm_core(arm)
    spec["anchors"] = anchors
    return spec


def _parse_arm_core(arm):
    if arm == "exact":
        return dict(mode="sdpa", selector="exact", level=None, remainder="exact")
    m = re.fullmatch(r"pred_eps(" + FRAC_RE + r")", arm)
    if m:
        eps = _num(m.group(1))
        if not (0 < eps < 1):
            raise ValueError(f"ε 必须落在 (0,1)：{arm}")
        return dict(mode="cut", selector="pred", level=eps, remainder="mean")
    m = re.fullmatch(r"fixed_(mean|drop)_(" + FRAC_RE + r")", arm)
    if m:
        frac = _num(m.group(2))
        if not (0 < frac <= 1):
            raise ValueError(f"frac 必须落在 (0,1]：{arm}")
        return dict(mode="cut", selector="fixed", level=frac, remainder=m.group(1))
    m = re.fullmatch(r"tail_(mean|drop)_(" + FRAC_RE + r")", arm)
    if m:
        tau = _num(m.group(2))
        if not (0 < tau < 1):
            raise ValueError(f"τ 必须落在 (0,1)：{arm}")
        return dict(mode="cut", selector="tail", level=tau, remainder=m.group(1))
    raise ValueError(f"无法解析的臂名：{arm}")


def arm_filename(arm):
    return arm.replace("/", "-").replace("@", "_")


def apply_config(gate, arm, predictor=None, block=32, log_reference=True):
    """把臂写进 gate.CONFIG，并清空上一单位的日志/层序。"""
    spec = parse_arm(arm)
    if spec["selector"] == "pred" and not predictor:
        raise ValueError("pred_* 臂需要 --predictor 提供 ridge 系数")
    gate.CONFIG.update(mode=spec["mode"], block=int(block), selector=spec["selector"],
                       level=spec["level"], remainder=spec["remainder"],
                       predictor=predictor, log_reference=bool(log_reference),
                       anchors=list(spec.get("anchors", [0])))
    for key in ("log", "prefill_layers", "decode_layers"):
        cur = gate.CONFIG.get(key)
        if isinstance(cur, list):
            cur.clear()
        else:
            gate.CONFIG[key] = []
    return spec


# ----------------------------------------------------------------------------- 工具
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + "." + uuid.uuid4().hex + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _finite(x, default=None):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if x == x and abs(x) != float("inf") else default


def merge_frac_hist(log):
    """把每层的 frac 直方图合起来（键统一成字符串），没有就返回空表。"""
    total = {}
    for row in log:
        hist = row.get("frac_hist") or row.get("frac_counts") or {}
        if isinstance(hist, dict):
            for key, cnt in hist.items():
                total[str(key)] = total.get(str(key), 0) + int(cnt)
    return dict(sorted(total.items()))


def unit_list(meta, arms, shard=0, nshards=1, limit=None, reverse=False):
    """静态分片；顺序固定为 (arm, seq_id) 排序。"""
    if nshards < 1 or not (0 <= shard < nshards):
        raise ValueError("shard/nshards 无效")
    units = sorted(((arm, row["seq_id"]) for arm in arms for row in meta))
    units = [u for i, u in enumerate(units) if i % nshards == shard]
    if reverse:
        # 镜像 worker：从分片末尾往前跑，与正向 worker 在中间会合（已有输出会被跳过）
        units = units[::-1]
    return units[:limit] if limit else units


# ----------------------------------------------------------------------------- 一个单位
def run_unit(model, tok, ids_np, mrow, arm, gate, predictor=None, block=32,
             log_reference=True, max_new=None):
    """压缩 prefill + 逐 token 精确解码；返回结果 dict（不含 provenance）。"""
    import torch
    import fulldepth

    dev = next(model.parameters()).device
    if model.training:
        raise ValueError("测量必须使用 eval() 模型")
    wl = mrow["workload"]
    if max_new is None:
        max_new = fulldepth.MAX_NEW["lb" if wl.startswith("lb_") else wl]
    arr = np.asarray(ids_np)
    if arr.ndim != 1 or len(arr) < 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("输入必须是一维、至少两个 token 的整数数组")
    spec = apply_config(gate, arm, predictor=predictor, block=block,
                        log_reference=log_reference)
    # 题级终点：合成任务用 meta 的 question_start；LongBench 用最后 48 个 token
    n_all = int(len(arr))
    q_start = mrow.get("question_start")
    q_start = int(q_start) if q_start is not None else max(0, n_all - 48)
    gate.CONFIG["report_rows"] = (q_start, n_all)
    eos = {tok.eos_token_id} - {None}
    ids = torch.from_numpy(arr.astype(np.int64, copy=False)).to(dev).unsqueeze(0)
    n_tok = int(ids.shape[1])
    t0 = time.time()
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_pre = time.time() - t0
        pkv = o.past_key_values
        if pkv is None or pkv.get_seq_length() != n_tok:
            raise RuntimeError("prefill 没有产生长度匹配的自身 KV cache")
        if not torch.isfinite(o.logits).all():
            raise RuntimeError("prefill logits 非有限")
        nxt = o.logits[0, -1].argmax()
        gen = [int(nxt)]
        for step in range(max_new - 1):
            if gen[-1] in eos or "\n" in tok.decode(gen, skip_special_tokens=True):
                break
            o = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True,
                      cache_position=torch.tensor([n_tok + step], device=dev))
            pkv = o.past_key_values
            if pkv.get_seq_length() != n_tok + step + 1:
                raise RuntimeError("自回归 KV 长度未按一步一 token 增长")
            if not torch.isfinite(o.logits).all():
                raise RuntimeError("decode logits 非有限")
            nxt = o.logits[0, -1].argmax()
            gen.append(int(nxt))
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_tot = time.time() - t0
    text = tok.decode(gen, skip_special_tokens=True)
    sc = fulldepth.score(mrow, text)

    log = list(gate.CONFIG["log"])
    n_layers = len(model.model.layers)
    expected = list(range(n_layers))
    prefill_layers = list(gate.CONFIG["prefill_layers"])
    decode_layers = list(gate.CONFIG["decode_layers"])
    if not prefill_layers and not decode_layers:
        raise RuntimeError("接口没有记录层序（CONFIG.prefill_layers/decode_layers 都是空）："
                           "attach 是否生效？sdpa 模式下也必须记录")
    if prefill_layers != expected:
        raise RuntimeError(f"并非所有层恰好执行一次 prefill：{prefill_layers}")
    if decode_layers != expected * (len(gen) - 1):
        raise RuntimeError("decode 未逐层使用精确后端")
    if spec["mode"] == "cut":
        if [row["layer"] for row in log] != expected:
            raise RuntimeError("压缩臂存在遗漏层或重复层，拒绝成功输出")
    elif log:
        raise RuntimeError("精确臂不应存在压缩层日志")

    cost = sum(float(row["cost_pairs"]) for row in log)
    exact = sum(float(row["exact_pairs"]) for row in log)
    fallback = [float(row["fallback_frac"]) for row in log if row.get("fallback_frac") is not None]
    # eps_del 是每头列表；层级汇总取头均值
    eps_layer = [_finite(np.mean([float(v) for v in row["eps_del"]])) if row.get("eps_del") else None
                 for row in log]
    eps_ok = [e for e in eps_layer if e is not None]
    res = dict(
        seq_id=mrow["seq_id"], workload=wl, model=mrow.get("model"), arm=arm,
        selector=spec["selector"], level=spec["level"], remainder=spec["remainder"],
        block=int(block), log_reference=bool(log_reference),
        **sc,
        N=n_tok, gen_ids=gen, gen_text=text,
        n_layers_logged=len(log), decode_calls=len(decode_layers),
        cost_frac=(cost / exact) if exact else 1.0,
        cost_ratio=(exact / cost) if cost else 1.0,
        cost_pairs=cost, exact_pairs=exact,
        fallback_frac=float(np.mean(fallback)) if fallback else (0.0 if log else 1.0),
        frac_hist=merge_frac_hist(log),
        eps_del_mean=float(np.mean(eps_ok)) if eps_ok else None,
        rel_question_mean=(float(np.mean([np.mean(row["rel_report"]) for row in log if row.get("rel_report")]))
                           if any(row.get("rel_report") for row in log) else None),
        rel_question_max=(float(np.max([np.max(row["rel_report_max"]) for row in log if row.get("rel_report_max")]))
                          if any(row.get("rel_report_max") for row in log) else None),
        question_rows=[q_start, n_all], anchors=list(spec.get("anchors", [0])),
        eps_del_max=float(np.max(eps_ok)) if eps_ok else None,
        eps_del_per_layer=eps_layer,
        impl=getattr(model.config, "_attn_implementation", None),
        validation=dict(passed=True, n_expected_layers=n_layers,
                        n_prefill_calls=len(prefill_layers),
                        prefill_layers=prefill_layers, decode_layers=decode_layers,
                        own_prefill_cache=True, decode_exact=True,
                        gen_tokens=len(gen), max_new=int(max_new)),
        timing=dict(prefill_s=round(t_pre, 4), decode_s=round(t_tot - t_pre, 4),
                    total_s=round(t_tot, 4)),
        cost_scope="pair = 一个 query 对一个 key 的 QK+AV；不含选择/排序成本，不是实测加速比",
        per_layer=log)
    return res


# ----------------------------------------------------------------------------- 驱动
def load_inputs(base, run):
    """返回 (wl_dir, meta 列表, model_manifest)。"""
    import fulldepth
    wl_dir = os.path.join(base, "wl", run)
    if not os.path.isdir(wl_dir):
        raise FileNotFoundError(f"缺少输入目录 {wl_dir}")
    meta = fulldepth.load_meta(wl_dir)
    if not meta:
        raise RuntimeError(f"{wl_dir} 里没有 meta")
    if len({m["seq_id"] for m in meta}) != len(meta):
        raise RuntimeError("工作负载中出现重复 seq_id")
    with open(os.path.join(wl_dir, "model_manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    return wl_dir, meta, manifest


def load_model(manifest, device="cuda"):
    import torch
    import fulldepth_models
    model, tok = fulldepth_models.load_model(manifest)
    if str(device) != "cuda":
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model, tok


def source_sha256(code_dir, gate_module="anchor_gate"):
    """记录真正参与本次运行的源码指纹。"""
    out = {}
    for path in (os.path.join(SELF_DIR, "fd_anchor_run.py"),
                 os.path.join(SELF_DIR, gate_module + ".py")):
        if os.path.isfile(path):
            out[os.path.basename(path)] = sha256_file(path)
    for name in ("fulldepth.py", "fulldepth_models.py"):
        path = os.path.join(code_dir, name)
        if os.path.isfile(path):
            out[name] = sha256_file(path)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="anchor 门控端到端运行器")
    ap.add_argument("--base", required=True, help="含 wl/<run>/ 的数据目录")
    ap.add_argument("--run", required=True, choices=["fd_llama3b_16k", "fd_qwen8b_16k", "fd_smoke"])
    ap.add_argument("--out", required=True, help="本 run 的输出目录")
    ap.add_argument("--arms", default=BOOT_ARMS, help="逗号分隔臂名")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="从分片末尾往前跑（镜像 worker）")
    ap.add_argument("--predictor", help="ridge 预测器 JSON 路径（pred_* 臂必需）")
    ap.add_argument("--limit", type=int, help="本 worker 最多跑多少单位")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--gate-module", default="anchor_gate")
    ap.add_argument("--code-dir", help="项目 code/ 目录（默认自动定位）")
    ap.add_argument("--tasks", help="逗号分隔任务过滤，调试用")
    ap.add_argument("--no-log-reference", action="store_true",
                    help="不算 dense 参照（eps_del 会是空）")
    args = ap.parse_args(argv)

    code_dir = add_project_code_path(args.code_dir)
    import torch
    import transformers
    gate = load_gate(args.gate_module)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        parse_arm(arm)
    predictor = None
    if args.predictor:
        with open(args.predictor, encoding="utf-8") as f:
            predictor = json.load(f)
        # 预测器 JSON 按模型分层（llama/qwen）；接口只需要本模型那一份
        if "feature_names" not in predictor:
            model_key = "llama" if "llama" in args.run else "qwen"
            if model_key not in predictor:
                raise KeyError(f"预测器 JSON 缺少模型键 {model_key}")
            predictor = predictor[model_key]
    wl_dir, meta, manifest = load_inputs(args.base, args.run)
    if args.tasks:
        keep = set(args.tasks.split(","))
        meta = [m for m in meta if m["workload"] in keep]
    by_id = {m["seq_id"]: m for m in meta}
    units = unit_list(meta, arms, args.shard, args.nshards, args.limit, reverse=args.reverse)
    who = f"{socket.gethostname()}/shard{args.shard}of{args.nshards}"
    os.makedirs(args.out, exist_ok=True)

    def out_path(seq_id, arm, suffix="json"):
        return os.path.join(args.out, f"{seq_id}.{arm_filename(arm)}.{suffix}")

    todo = [(arm, sid) for arm, sid in units if not os.path.exists(out_path(sid, arm))]
    print(f"[e2e {who}] 单位 {len(units)}，待跑 {len(todo)}，臂 {arms}", flush=True)
    if not todo:
        print(f"WORKER-DONE {who} units=0", flush=True)
        return 0

    model, tok = load_model(manifest, args.device)
    gate.attach(model)
    versions = dict(torch=torch.__version__, transformers=transformers.__version__,
                    numpy=np.__version__)
    sources = source_sha256(code_dir, args.gate_module)
    n_done = n_fail = 0
    t_start = time.time()
    for arm, sid in todo:
        path = out_path(sid, arm)
        if os.path.exists(path):
            continue
        in_path = os.path.join(wl_dir, sid + ".npy")
        try:
            if args.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ids = np.load(in_path, allow_pickle=False)
            t_unit = time.time()
            res = run_unit(model, tok, ids, by_id[sid], arm, gate, predictor=predictor,
                           block=args.block, log_reference=not args.no_log_reference)
            res.update(run=args.run, job=who, code_dir=code_dir,
                       gate_module=args.gate_module,
                       gate_stub=bool(getattr(gate, "STUB", False)),
                       versions=versions,
                       provenance=dict(source_sha256=sources,
                                       input_sha256=sha256_file(in_path),
                                       model_manifest=manifest.get("model_snapshot"),
                                       predictor=args.predictor))
            if args.device.startswith("cuda") and torch.cuda.is_available():
                res["gpu_memory"] = dict(
                    peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                    peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                    scope="本单位峰值，包含常驻模型；不包含其他进程")
            save_json_atomic(path, res)
            n_done += 1
            print(f"[e2e {who}] {sid}.{arm} correct={res['correct']} "
                  f"partial={res['partial']:.3f} cost_frac={res['cost_frac']:.4f} "
                  f"fallback={res['fallback_frac']:.3f} {time.time() - t_unit:.1f}s", flush=True)
        except Exception as exc:      # 单位失败不打断整个 worker
            n_fail += 1
            save_json_atomic(out_path(sid, arm, "failed"),
                             dict(seq_id=sid, arm=arm, run=args.run, job=who,
                                  error=type(exc).__name__ + ": " + str(exc)))
            print(f"[e2e {who}] FAILED {sid}.{arm}: {type(exc).__name__}: {exc}", flush=True)
    print(f"WORKER-DONE {who} units={n_done} failed={n_fail} "
          f"elapsed={time.time() - t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
