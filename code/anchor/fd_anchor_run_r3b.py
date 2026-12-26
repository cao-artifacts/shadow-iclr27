"""fd_anchor_run_r3b — end-to-end runner for anchor_gate_r3b (round-1 plan step S57).

Copied from fd_anchor_run_r3.py at sha256 a4c3d26b… (S15 + S73 version, frozen in code/round1/S57/frozen_r3_s73/)
and extended; every r2 / S15 / S73 arm name parses to the same CONFIG as in r3 (plus the S57 defaults) and a unit
of such an arm has every r3 field identical (code/round1/S57/tests_s57_baselines.py).  Default gate module:
anchor_gate_r3b.

S57 arm grammar (baseline arms, our reimplementations adapted to prefill blocks; docs/planning/baseline_specs.md 11):
  quoka[<n>]_<rem>_<frac>        QuoKA-style selector (anchor_gate_r3b sel_rows="quoka"): n_a = n rows (default 4) =
                                 q_0 + the n_a-1 rows least similar (cosine) to the block-mean query, cosine key scores,
                                 max over rows, top m_b = max(1, round(frac s_b)); e.g. quoka_mean_1/4, quoka_drop_1/4
                                 (the registered S60 arms, 17b).  Accepts @b<B> (block size), _ctr/_dsum (mean only),
                                 @o<k>, @gt; not @a/@prev/@prog.
  fixed_<rem>_<frac>, fixed_abs_<rem>_<M>   with the new remainders <rem> in
      m1u                        MomentKV-style untilted first-order remainder (S72 11.4)
      rk<r> / rk<r>off           ResKV-style r cluster entries, prefix fit (S72 11.5), gate on / off (r in 1..64)
                                 and any r3 anchor spec except @prog (e.g. fixed_rk16off_1/4@a4, fixed_m1u_1/4@prev4).
  <rem> of quoka arms: mean | drop | m1u | rk<r>[off].
File names as r3: quoka_mean_1/4 -> <seq>.quoka_mean_1-4.json; fixed_rk16off_1/4@a4 -> <seq>.fixed_rk16off_1-4_a4.json.
Units record sel_rows, quoka_rows, cluster (r, gate, fit, iters), causality ("strictly_causal" | "block_lookahead" |
"exact"), cost_note, and provenance.prereg = {path: sha256} of every --prereg file (S60: the 17a/17b notes and the
binding record, before the first unit).

Original r3 documentation follows (unchanged).

fd_anchor_run_r3 — end-to-end runner for anchor_gate_r3 (round-1 plan step S15).

Copied from fd_anchor_run.py (r2, sha256 50d1b854…, frozen in frozen_r2/; e2e_r2 units record that
sha) and extended; the r2 file is not modified.  Default gate module: anchor_gate_r3.
r2 arm names parse to the same CONFIG as in r2 (plus the r3 defaults center="full",
progressive=False), so r2 arms reproduce the e2e_r2 computation.

New arm grammar (r3):  <core>[_ctr][@<anchor spec>]
  core            exact | pred_eps<e> | fixed_<mean|drop>_<frac> | tail_<mean|drop>_<tau>
                  | fixed_abs_<M> (= fixed_abs_mean_<M>) | fixed_abs_<mean|drop>_<M>   (m = min(M, s_b))
  _ctr            center="remainder" (kbar_O centering, fallback to kbar when T < 1e-6)
  @a<K>           K in {1,2,4,8}: in-block anchors (r2; K>1 looks ahead inside the block)
  @prev4          anchors [0,-1,-11,-22] (strictly causal, QK-row-matched to @a4)
  @prog4          progressive sub-blocks [0,10),[10,21),[21,31),[31,32) (strictly causal; fixed selectors)
  @b<B>           block = B, anchors [0] (e.g. @b8); the file name carries "_b<B>"
File names: "/" -> "-", "@" -> "_" (as r2): fixed_mean_1/4_ctr@prev4 -> <seq>.fixed_mean_1-4_ctr_prev4.json

S73 options (round-1 plan step S73; r2 and S15 arm names parse exactly as before, with the options off):
  full grammar    <core>[_ctr][_dsum][@<anchor spec>][@o<k>][@gt]   (modifiers in this order, each at most once)
  _dsum           tail_sum="direct": zero-order remainder T / S0 / mu_out by direct masked sums (mean only)
  @o<k>           block_offset = k, 1 <= k < block: first block [0, k+block) dense, blocks start at k + b*block
  @gt             gate_tail: the final partial block is gated (anchors truncated to the rows that exist)
  e.g. fixed_mean_1/4@prev4@o13@gt -> <seq>.fixed_mean_1-4_prev4_o13_gt.json
Units record block_offset, gate_tail, tail_sum and question_block (block of the first and the last
question row under the grid used: block_start, block_len, pos_in_block = (row - offset) mod block, kind).

--teacher-force {none,exact_gen,gold}: after greedy decoding, the cache is cropped back to the
prompt (DynamicCache.crop), attention is switched to exact SDPA and the target sequence is fed
in one forward pass; per-token log-probs are recorded under "teacher_force".  The first target
token is scored by the (compressed-prefill) last prompt logits.  exact_gen = the gen_ids of the
e2e_r2 exact unit of the same prompt (--tf-exact-dir; input sha256 must match); gold = the
tokens of " " + str(answer) (no terminator; leading space as in every e2e_r2 exact output),
defined for niah/vt only.

Original r2 documentation follows.

端到端运行器：把 anchor 门控 + 零阶倾斜摘要接进全模型装置，逐单位跑任务分数与成本。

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
SELF_NAME = os.path.basename(os.path.abspath(__file__))
BOOT_ARMS = "exact"
DEFAULT_GATE = "anchor_gate_r3b"
REM_RE = r"(mean|drop|m1u|rk\d+(?:off)?)"          # S57 remainder tokens
NEW_REM_RE = r"(m1u|rk\d+(?:off)?)"
S57_CONFIG_DEFAULTS = dict(sel_rows="anchors", quoka_rows=4, quoka_score="cos", cluster_r=16, cluster_gate=True,
                           cluster_fit=2048, cluster_iters=4)
RUN_RE = r"fd_[A-Za-z0-9_]+"          # r2 allowed only fd_llama3b_16k / fd_qwen8b_16k / fd_smoke
TF_MODES = ("none", "exact_gen", "gold")
GOLD_TEMPLATE = " {answer}"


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


def load_gate(module_name=DEFAULT_GATE):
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
PREV_SETS = {4: [0, -1, -11, -22]}     # rows 31, 21, 10 of the previous block: QK-row-matched to @a4
PROG_SETS = {4: [0, 10, 21, 31]}       # sub-block starts of @prog4


def parse_arm(arm):
    """臂名 -> CONFIG 片段。非法臂名直接报错，不猜。r3 grammar: <core>[_ctr][@a<K>|@prev<K>|@prog<K>|@b<B>];
    S73: <core>[_ctr][_dsum][@<anchor spec>][@o<k>][@gt]."""
    anchors = [0]
    block = None
    progressive = False
    center = "full"
    suffix = None
    offset, gate_tail, tail_sum = 0, False, "prefix"
    full_name = arm
    parts = arm.split("@")
    if len(parts) > 1 and parts[0]:
        mods, stage = [], 0
        for mod in parts[1:]:
            if stage < 1 and re.fullmatch(r"(a|prev|prog|b)(\d+)", mod):
                stage = 1
                mods.append(mod)
            elif stage < 2 and re.fullmatch(r"o[1-9]\d*", mod):
                stage = 2
                offset = int(mod[1:])
            elif stage < 3 and mod == "gt":
                stage = 3
                gate_tail = True
            else:
                raise ValueError(f"无法解析的臂名修饰 @{mod}（顺序 @<anchor>、@o<k>(k>=1)、@gt，各至多一次）：{full_name}")
        arm = parts[0] + "".join("@" + m_ for m_ in mods)
    m = re.fullmatch(r"(.+)@(a|prev|prog|b)(\d+)", arm)
    if m:
        arm, kind, k = m.group(1), m.group(2), int(m.group(3))
        suffix = kind
        if kind == "a":
            if k not in ANCHOR_SETS:
                raise ValueError(f"不支持的 anchor 数：{k}")
            anchors = ANCHOR_SETS[k]
        elif kind == "prev":
            if k not in PREV_SETS:
                raise ValueError(f"不支持的 prev anchor 数：{k}")
            anchors = PREV_SETS[k]
        elif kind == "prog":
            if k not in PROG_SETS:
                raise ValueError(f"不支持的 progressive 子块数：{k}")
            anchors = PROG_SETS[k]
            progressive = True
        else:
            if k < 2:
                raise ValueError(f"block 必须 >= 2：@b{k}")
            block = k
    if arm.endswith("_dsum"):
        arm = arm[:-len("_dsum")]
        tail_sum = "direct"
    if arm.endswith("_ctr"):
        arm = arm[:-len("_ctr")]
        center = "remainder"
    spec = _parse_arm_core(arm)
    # ---- S57 checks ----
    quoka = spec.get("sel_rows") == "quoka"
    new_rem = spec["remainder"] in ("m1u", "rk")
    if quoka and suffix not in (None, "b"):
        raise ValueError(f"quoka 臂只接受 @b<B>（代表行逐块动态选取，不接受 @a/@prev/@prog）：{full_name}")
    if new_rem and progressive:
        raise ValueError(f"m1u / rk 余项不支持 @prog：{full_name}")
    s73 = bool(offset or gate_tail or tail_sum != "prefix")
    if spec["mode"] == "sdpa" and (suffix not in (None, "a") or center != "full" or s73):
        raise ValueError("exact 臂不接受 r3 修饰")
    if center == "remainder" and spec["remainder"] != "mean":
        raise ValueError("_ctr 只对 mean 余项有意义")
    if tail_sum == "direct" and spec["remainder"] != "mean":
        raise ValueError("_dsum 只对 mean 余项有意义")
    if progressive and spec["selector"] not in ("fixed", "fixed_abs"):
        raise ValueError("@prog 只支持 fixed / fixed_abs 选择器")
    if block is not None and offset >= block:
        raise ValueError(f"@o{offset} 必须小于块长 {block}")
    spec["anchors"] = anchors
    spec["block"] = block
    spec["center"] = center
    spec["progressive"] = progressive
    spec["block_offset"] = offset
    spec["gate_tail"] = gate_tail
    spec["tail_sum"] = tail_sum
    spec["s73_only"] = s73
    spec["r3_only"] = bool(progressive or center != "full" or block is not None
                           or any(a < 0 for a in anchors) or spec["selector"] == "fixed_abs" or s73)
    spec["s57_only"] = bool(quoka or new_rem)
    if spec["mode"] == "sdpa":
        spec["causality"] = "exact"
    elif quoka or spec["selector"] == "pred" or (not progressive and max(anchors) > 0):
        spec["causality"] = "block_lookahead"
    else:
        spec["causality"] = "strictly_causal"
    return spec


def _rem_token(tok):
    """S57 remainder token -> (remainder, cluster_r, cluster_gate)."""
    if tok in ("mean", "drop", "m1u"):
        return tok, None, None
    m = re.fullmatch(r"rk(\d+)(off)?", tok)
    if not m:
        raise ValueError(f"无法解析的余项：{tok}")
    r = int(m.group(1))
    if not 1 <= r <= 64:
        raise ValueError(f"rk 的簇数必须在 1..64：{tok}")
    return "rk", r, m.group(2) is None


def _parse_arm_core(arm):
    spec = _parse_arm_core_r3(arm)
    if not spec.pop("_s57", False):
        spec.update(sel_rows="anchors", quoka_rows=None, cluster_r=None, cluster_gate=None,
                    rem_token=spec["remainder"])
    return spec


def _parse_arm_core_r3(arm):
    # ---- S57 cores (checked first; none of them matches an r3 core name) ----
    m = re.fullmatch(r"quoka(\d*)_" + REM_RE + r"_(" + FRAC_RE + r")", arm)
    if m:
        n_a = int(m.group(1)) if m.group(1) else 4
        frac = _num(m.group(3))
        if n_a < 1 or not (0 < frac <= 1):
            raise ValueError(f"quoka 臂的 n_a >= 1、frac 落在 (0,1]：{arm}")
        rem, r, gate = _rem_token(m.group(2))
        return dict(mode="cut", selector="fixed", level=frac, remainder=rem, sel_rows="quoka", quoka_rows=n_a,
                    cluster_r=r, cluster_gate=gate, rem_token=m.group(2), _s57=True)
    m = re.fullmatch(r"fixed_abs_" + NEW_REM_RE + r"_(\d+)", arm)
    if m:
        mabs = int(m.group(2))
        if mabs < 1:
            raise ValueError(f"M 必须为正整数：{arm}")
        rem, r, gate = _rem_token(m.group(1))
        return dict(mode="cut", selector="fixed_abs", level=float(mabs), remainder=rem, sel_rows="anchors",
                    quoka_rows=None, cluster_r=r, cluster_gate=gate, rem_token=m.group(1), _s57=True)
    m = re.fullmatch(r"fixed_" + NEW_REM_RE + r"_(" + FRAC_RE + r")", arm)
    if m:
        frac = _num(m.group(2))
        if not (0 < frac <= 1):
            raise ValueError(f"frac 必须落在 (0,1]：{arm}")
        rem, r, gate = _rem_token(m.group(1))
        return dict(mode="cut", selector="fixed", level=frac, remainder=rem, sel_rows="anchors",
                    quoka_rows=None, cluster_r=r, cluster_gate=gate, rem_token=m.group(1), _s57=True)
    return _parse_arm_core_old(arm)


def _parse_arm_core_old(arm):
    if arm == "exact":
        return dict(mode="sdpa", selector="exact", level=None, remainder="exact")
    m = re.fullmatch(r"pred_eps(" + FRAC_RE + r")", arm)
    if m:
        eps = _num(m.group(1))
        if not (0 < eps < 1):
            raise ValueError(f"ε 必须落在 (0,1)：{arm}")
        return dict(mode="cut", selector="pred", level=eps, remainder="mean")
    m = re.fullmatch(r"fixed_abs_(?:(mean|drop)_)?(\d+)", arm)
    if m:
        mabs = int(m.group(2))
        if mabs < 1:
            raise ValueError(f"M 必须为正整数：{arm}")
        return dict(mode="cut", selector="fixed_abs", level=float(mabs), remainder=m.group(1) or "mean")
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
    """把臂写进 gate.CONFIG，并清空上一单位的日志/层序。块大小：臂的 @b<B> 覆盖 --block。"""
    spec = parse_arm(arm)
    if spec["selector"] == "pred" and not predictor:
        raise ValueError("pred_* 臂需要 --predictor 提供 ridge 系数")
    if spec["r3_only"] and not hasattr(gate, "R3_VERSION"):
        raise ValueError(f"臂 {arm} 需要 anchor_gate_r3（当前接口模块没有 r3 功能）")
    if spec["s73_only"] and not hasattr(gate, "R3_OPTIONS"):
        raise ValueError(f"臂 {arm} 需要带 S73 选项（block_offset/gate_tail/tail_sum）的 anchor_gate_r3")
    eff_block = int(spec["block"]) if spec.get("block") else int(block)
    spec["block_eff"] = eff_block
    if not 0 <= spec["block_offset"] < eff_block:
        raise ValueError(f"block_offset {spec['block_offset']} 必须小于块长 {eff_block}")
    if spec["s57_only"] and not hasattr(gate, "S57_OPTIONS"):     # S57: checked before CONFIG is touched
        raise ValueError(f"臂 {arm} 需要 anchor_gate_r3b（S57 基线臂）")
    if spec["sel_rows"] == "quoka" and not 1 <= int(spec["quoka_rows"]) <= eff_block:
        raise ValueError(f"quoka 的 n_a={spec['quoka_rows']} 必须在 [1, 块长 {eff_block}]")
    gate.CONFIG.update(mode=spec["mode"], block=eff_block, selector=spec["selector"],
                       level=spec["level"], remainder=spec["remainder"],
                       predictor=predictor, log_reference=bool(log_reference),
                       anchors=list(spec.get("anchors", [0])),
                       center=spec["center"], progressive=bool(spec["progressive"]),
                       causal_pad=None)
    if hasattr(gate, "R3_OPTIONS"):          # S73: always (re)set, so no option leaks into the next unit
        gate.CONFIG.update(block_offset=int(spec["block_offset"]), gate_tail=bool(spec["gate_tail"]),
                           tail_sum=spec["tail_sum"])
    if hasattr(gate, "S57_OPTIONS"):         # S57: always (re)set to the arm's values or the defaults
        s57 = dict(S57_CONFIG_DEFAULTS)
        if spec["sel_rows"] == "quoka":
            s57.update(sel_rows="quoka", quoka_rows=int(spec["quoka_rows"]))
        if spec["remainder"] == "rk":
            s57.update(cluster_r=int(spec["cluster_r"]), cluster_gate=bool(spec["cluster_gate"]))
        gate.CONFIG.update(**s57)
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
def gold_target(tok, mrow):
    """Gold teacher-forcing target: tokens of GOLD_TEMPLATE (" {answer}", no terminator) for
    niah/vt; None for other workloads (gold log-likelihood undefined there)."""
    if mrow.get("workload") not in ("niah", "vt"):
        return None
    text = GOLD_TEMPLATE.format(answer=mrow["answer"])
    ids = list(tok.encode(text, add_special_tokens=False))
    if not ids:
        raise ValueError("gold 目标为空")
    return [int(i) for i in ids]


def _cache_crop(pkv, n):
    if not hasattr(pkv, "crop"):
        raise RuntimeError("KV cache 不支持 crop（需要 DynamicCache）")
    pkv.crop(n)
    if pkv.get_seq_length() != n:
        raise RuntimeError("crop 后 cache 长度不对")


def teacher_force(model, gate, pkv, first_logits, target, n_tok, dev):
    """Crop the cache back to the prompt, switch the gate to exact SDPA and feed target[:-1] in one
    forward pass.  Returns per-token log-probs of target (the first token from first_logits, the
    last-prompt-position logits of the compressed prefill) and the argmax ids at every position.
    The gate's layer logs appended by this pass are checked (each layer exactly once, no
    compressed-layer stats) and then removed, so the unit's structural record is unchanged."""
    import torch
    target = [int(t) for t in target]
    if not target:
        raise ValueError("teacher-forcing 目标为空")
    _cache_crop(pkv, n_tok)
    lp_first = torch.log_softmax(first_logits.float(), dim=-1)
    lps = [float(lp_first[target[0]])]
    amax = [int(first_logits.argmax())]
    cfg = gate.CONFIG
    saved_mode = cfg["mode"]
    n_pf, n_dc, n_log = len(cfg["prefill_layers"]), len(cfg["decode_layers"]), len(cfg["log"])
    n_layers = len(model.model.layers)
    try:
        cfg["mode"] = "sdpa"
        if len(target) > 1:
            inp = torch.tensor(target[:-1], dtype=torch.long, device=dev).view(1, -1)
            pos = torch.arange(n_tok, n_tok + len(target) - 1, device=dev)
            with torch.no_grad():
                o = model(input_ids=inp, past_key_values=pkv, use_cache=True, cache_position=pos)
            lg = o.logits[0].float()
            if not torch.isfinite(lg).all():
                raise RuntimeError("teacher-forcing logits 非有限")
            lsm = torch.log_softmax(lg, dim=-1)
            tgt = torch.tensor(target[1:], dtype=torch.long, device=lg.device)
            lps += [float(x) for x in lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).tolist()]
            amax += [int(x) for x in lg.argmax(dim=-1).tolist()]
            got = (cfg["prefill_layers"][n_pf:] if len(target) > 2 else cfg["decode_layers"][n_dc:])
            if got != list(range(n_layers)):
                raise RuntimeError(f"teacher-forcing 前向没有逐层恰好一次：{got}")
            if len(cfg["log"]) != n_log:
                raise RuntimeError("teacher-forcing 前向不应产生压缩层日志")
    finally:
        cfg["mode"] = saved_mode
        del cfg["prefill_layers"][n_pf:]
        del cfg["decode_layers"][n_dc:]
        del cfg["log"][n_log:]
    return dict(target_ids=target, n=len(target), logprobs=lps, sum_logprob=float(np.sum(lps)),
                mean_logprob=float(np.mean(lps)), argmax_ids=amax,
                argmax_match=float(np.mean([a == t for a, t in zip(amax, target)])),
                attn="sdpa (exact) over the compressed-prefill KV cache; first token from the prefill logits")


def run_unit(model, tok, ids_np, mrow, arm, gate, predictor=None, block=32,
             log_reference=True, max_new=None, teacher_force_mode="none", tf_target=None,
             tf_meta=None):
    """压缩 prefill + 逐 token 精确解码；返回结果 dict（不含 provenance）。
    r3: optional teacher forcing (teacher_force_mode exact_gen needs tf_target; gold builds it)."""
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
    if teacher_force_mode not in TF_MODES:
        raise ValueError(f"teacher_force_mode 必须是 {TF_MODES}")
    if teacher_force_mode == "exact_gen" and not tf_target:
        raise ValueError("exact_gen 需要 tf_target（e2e_r2 exact 臂的 gen_ids）")
    spec = apply_config(gate, arm, predictor=predictor, block=block,
                        log_reference=log_reference)
    block = spec["block_eff"]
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
        first_logits = o.logits[0, -1].detach().float().clone()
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

    # ---- r3: teacher forcing (after the structural checks above; its own layer check inside) ----
    tf = None
    if teacher_force_mode != "none":
        target = tf_target if teacher_force_mode == "exact_gen" else gold_target(tok, mrow)
        if target is None:
            tf = dict(mode=teacher_force_mode, defined=False,
                      note="gold log-likelihood is defined for niah/vt only")
        else:
            tf = teacher_force(model, gate, pkv, first_logits, target, n_tok, dev)
            tf.update(mode=teacher_force_mode, defined=True)
            if teacher_force_mode == "gold":
                tf["template"] = GOLD_TEMPLATE
            if tf_meta:
                tf.update(tf_meta)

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
    # ---- r3 additions (new keys only; the r2 keys above are computed exactly as in r2) ----
    def _mean_of(key):
        vals = [float(np.mean(row[key])) for row in log if row.get(key)]
        return float(np.mean(vals)) if vals else None

    def _layer_vals(key):
        return [float(row[key]) for row in log if row.get(key) is not None]
    q50, q90, q99 = _layer_vals("rel_report_p50"), _layer_vals("rel_report_p90"), _layer_vals("rel_report_p99")
    res.update(
        gate_version=getattr(gate, "R3_VERSION", None), center=spec["center"],
        progressive=bool(spec["progressive"]),
        abs_question_mean=_mean_of("abs_report"), vrms_question_mean=_mean_of("vrms_report"),
        rel_question_p50_mean=float(np.mean(q50)) if q50 else None,
        rel_question_p90_mean=float(np.mean(q90)) if q90 else None,
        rel_question_p99_mean=float(np.mean(q99)) if q99 else None,
        rel_question_p99_max=float(np.max(q99)) if q99 else None,
        r3_question_note=("abs/vrms: layer mean of per-head means over question rows; rel_question_p*_mean/max: "
                          "mean/max over layers of the per-layer quantile pooled over (head, question row)"),
        teacher_force=tf)
    # ---- S73 additions (new keys only) ----
    qblock = None
    if hasattr(gate, "row_block_position") and n_all > q_start:
        pos = lambda i: gate.row_block_position(i, n_all, int(block), int(spec["block_offset"]),
                                                bool(spec["gate_tail"]))
        qblock = dict(first_row=pos(q_start), last_row=pos(n_all - 1))
    res.update(block_offset=int(spec["block_offset"]), gate_tail=bool(spec["gate_tail"]),
               tail_sum=spec["tail_sum"], question_block=qblock)
    # ---- S57 additions (new keys only) ----
    cfg = gate.CONFIG
    qhist = None
    if spec["sel_rows"] == "quoka":
        qhist = [0] * int(block)
        for row in log:
            for i, c in enumerate((row.get("quoka") or {}).get("rows_hist") or []):
                qhist[i] += int(c)
    ew = [float(row["entry_weight_mean"]) for row in log if row.get("entry_weight_mean") is not None]
    gm = [float(row["cluster"]["gate_mean"]) for row in log
          if row.get("cluster") and row["cluster"].get("gate_mean") is not None]
    ne = [float(row["cluster"]["nonempty_mean"]) for row in log
          if row.get("cluster") and row["cluster"].get("nonempty_mean") is not None]
    notes = []
    if spec["sel_rows"] == "quoka":
        notes.append("QuoKA-style selector (our reimplementation, S72 11.2 rule (b)): cost_pairs include "
                     "(2L+1)/2 + L/2 + n_a/2 pairs per gated block")
    if spec["remainder"] == "m1u":
        notes.append("MomentKV-style untilted first-order remainder (S72 11.4): budget_map momentkv_prefix terms")
    if spec["remainder"] == "rk":
        notes.append("ResKV-style r cluster entries, prefix fit (S72 11.5): budget_map reskv_prefix terms, "
                     "per-block refit charged for blocks starting at or before F")
    res.update(
        s57_version=getattr(gate, "S57_VERSION", None), sel_rows=spec["sel_rows"],
        quoka_rows=(int(spec["quoka_rows"]) if spec["sel_rows"] == "quoka" else None),
        quoka_rows_hist=qhist, remainder_token=spec["rem_token"],
        cluster=(dict(r=int(spec["cluster_r"]), gate=bool(spec["cluster_gate"]), fit=int(cfg.get("cluster_fit", 2048)),
                      iters=int(cfg.get("cluster_iters", 4)), gate_mean=(float(np.mean(gm)) if gm else None),
                      nonempty_mean=(float(np.mean(ne)) if ne else None))
                 if spec["remainder"] == "rk" else None),
        entry_weight_mean=(float(np.mean(ew)) if ew else None),
        causality=spec["causality"], cost_note=("; ".join(notes) if notes else None))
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


def source_sha256(code_dir, gate_module=DEFAULT_GATE):
    """记录真正参与本次运行的源码指纹（r3：记录本文件自身的名字与 hash）。"""
    out = {}
    for path in (os.path.join(SELF_DIR, SELF_NAME),
                 os.path.join(SELF_DIR, gate_module + ".py")):
        if os.path.isfile(path):
            out[os.path.basename(path)] = sha256_file(path)
    for name in ("fulldepth.py", "fulldepth_models.py"):
        path = os.path.join(code_dir, name)
        if os.path.isfile(path):
            out[name] = sha256_file(path)
    return out


def load_exact_gen(tf_dir, seq_id, input_sha):
    """gen_ids of the e2e_r2 exact unit of the same prompt; the unit's input sha256 must match."""
    path = os.path.join(tf_dir, f"{seq_id}.exact.json")
    with open(path, encoding="utf-8") as f:
        row = json.load(f)
    if row.get("seq_id") != seq_id or row.get("arm") != "exact":
        raise ValueError(f"{path} 不是 {seq_id} 的 exact 单位")
    rec = (row.get("provenance") or {}).get("input_sha256")
    if rec != input_sha:
        raise ValueError(f"{path} 的 input_sha256 与当前输入不一致")
    ids = [int(t) for t in row["gen_ids"]]
    return ids, dict(source=os.path.basename(path), source_sha256=sha256_file(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="anchor 门控端到端运行器")
    ap.add_argument("--base", required=True, help="含 wl/<run>/ 的数据目录")
    ap.add_argument("--run", required=True, help="wl/<run> 目录名（fd_*；r2 只接受三个 16k/smoke 名）")
    ap.add_argument("--out", required=True, help="本 run 的输出目录")
    ap.add_argument("--arms", default=BOOT_ARMS, help="逗号分隔臂名")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reverse", action="store_true", help="从分片末尾往前跑（镜像 worker）")
    ap.add_argument("--predictor", help="ridge 预测器 JSON 路径（pred_* 臂必需）")
    ap.add_argument("--limit", type=int, help="本 worker 最多跑多少单位")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--gate-module", default=DEFAULT_GATE)
    ap.add_argument("--teacher-force", default="none", choices=list(TF_MODES),
                    help="贪心解码后的 teacher-forcing 连续终点（r3）")
    ap.add_argument("--tf-exact-dir", help="exact_gen 的目标来源：含 <seq_id>.exact.json 的目录"
                                          "（默认 <repo>/results/e2e_r2/<run>）")
    ap.add_argument("--code-dir", help="项目 code/ 目录（默认自动定位）")
    ap.add_argument("--tasks", help="逗号分隔任务过滤，调试用")
    ap.add_argument("--no-log-reference", action="store_true",
                    help="不算 dense 参照（eps_del 会是空）")
    ap.add_argument("--prereg", action="append", default=[],
                    help="S57/S60: preregistration file (17a/17b note, binding record); repeatable.  Its sha256 is "
                         "computed before the first unit and written to every unit as provenance.prereg")
    args = ap.parse_args(argv)
    prereg = {}
    for path in args.prereg:
        if not os.path.isfile(path):
            raise SystemExit(f"--prereg 文件不存在：{path}")
        prereg[path] = sha256_file(path)
    if not re.fullmatch(RUN_RE, args.run):
        raise SystemExit(f"--run 不合法：{args.run}")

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
    tf_dir = None
    if args.teacher_force == "exact_gen":
        tf_dir = args.tf_exact_dir or os.path.join(SELF_DIR, "..", "..", "results", "e2e_r2", args.run)
        if not os.path.isdir(tf_dir):
            raise SystemExit(f"exact_gen 需要 --tf-exact-dir（找不到 {tf_dir}）")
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
    if prereg:
        print(f"[e2e {who}] prereg sha256: " + ", ".join(f"{k}={v[:12]}" for k, v in prereg.items()), flush=True)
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
            in_sha = sha256_file(in_path)
            tf_target, tf_meta = None, None
            if tf_dir is not None:
                tf_target, tf_meta = load_exact_gen(tf_dir, sid, in_sha)
            t_unit = time.time()
            res = run_unit(model, tok, ids, by_id[sid], arm, gate, predictor=predictor,
                           block=args.block, log_reference=not args.no_log_reference,
                           teacher_force_mode=args.teacher_force, tf_target=tf_target,
                           tf_meta=tf_meta)
            res.update(run=args.run, job=who, code_dir=code_dir,
                       gate_module=args.gate_module,
                       gate_stub=bool(getattr(gate, "STUB", False)),
                       versions=versions,
                       provenance=dict(source_sha256=sources,
                                       input_sha256=in_sha,
                                       model_manifest=manifest.get("model_snapshot"),
                                       predictor=args.predictor,
                                       prereg=(dict(prereg) if prereg else None)))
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
