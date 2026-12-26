"""全深度试验的保守统计；描述性区间不能代替完整性与有限样本推断门。

正式界来自 Hoeffding 不等式：每个独立配对差属于 [-1, 1]，
P(mean - E(mean) >= r) <= exp(-n*r*r/2)。对预定比较及两尾取并集界。
这不是任意依赖样本、可选停止或整个 LongBench 总体的无条件保证。
"""
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

STATS_PROTOCOL_VERSION = "fulldepth-stats-v2"
MARGIN = 0.03
ALPHA = 0.05
B_BOOT = 2000
BOOT_SEED = 20260726
MIN_INFERENCE_PAIRS = 40
BASELINE_FLOOR = 0.10


def protocol_constants():
    """供冻结计划记录，必须在观察试验结果之前固定，不能逐次调参。"""
    return dict(version=STATS_PROTOCOL_VERSION, margin=MARGIN, alpha=ALPHA,
                bootstrap_replicates=B_BOOT, bootstrap_seed=BOOT_SEED,
                min_inference_pairs=MIN_INFERENCE_PAIRS, baseline_floor=BASELINE_FLOOR,
                interval="hoeffding_bonferroni_two_sided", bootstrap="descriptive_only",
                family="all_planned_task_arm_and_pooled_arm_comparisons",
                sampling_assumption="independent_prompts_fixed_task_mixture")


def paired_bootstrap(strata, B=B_BOOT, seed=BOOT_SEED, alpha=ALPHA):
    """按任务分层、有放回重采样；返回描述性差值与百分位区间，空集为 null。"""
    if not isinstance(B, (int, np.integer)) or isinstance(B, bool) or B < 1:
        raise ValueError("bootstrap 次数必须是正整数")
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须在 (0, 1) 内")
    arrays = []
    for values in strata:
        s = np.asarray(values, dtype=float)
        if s.ndim != 1 or not np.isfinite(s).all():
            raise ValueError("配对差必须是一维有限数组")
        if len(s):
            arrays.append(s)
    n = sum(map(len, arrays))
    if not n:
        return None, None, None
    rng = np.random.RandomState(seed)
    total = np.zeros(B)
    # 分批限制辅助内存；固定种子保证同样输入可复现。
    for s in arrays:
        for start in range(0, B, 128):
            size = min(128, B - start)
            total[start:start + size] += s[rng.randint(0, len(s), (size, len(s)))].sum(1)
    lo, hi = np.percentile(total / n, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(sum(s.sum() for s in arrays) / n), float(lo), float(hi)


def mcnemar_exact(n01, n10):
    """双侧精确 McNemar；整数比避免 2**n 转浮点时溢出。"""
    if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0
           for x in (n01, n10)):
        raise ValueError("不一致配对计数必须是非负整数")
    n = int(n01 + n10)
    if not n:
        return 1.0
    numerator = 2 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1))
    return min(1.0, numerator / (1 << n))


def hoeffding_interval(differences, family_size, alpha=ALPHA):
    """覆盖冻结比较家族的同时双侧界；相关比较之间不要求独立。"""
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or not np.isfinite(d).all() or np.any(np.abs(d) > 1):
        raise ValueError("配对差须属于 [-1, 1]")
    if family_size < 1 or not 0 < alpha < 1:
        raise ValueError("比较家族大小或 alpha 不合法")
    if not len(d):
        return dict(lower=None, upper=None, radius=None)
    radius = math.sqrt(2 * math.log(2 * family_size / alpha) / len(d))
    mean = float(d.mean())
    return dict(lower=max(-1.0, mean - radius), upper=min(1.0, mean + radius), radius=radius)


def contiguous_boundary(arms, conclusions):
    """只接受从最小正 eps 开始的连续 NI；后面孤立通过不补回缺口。"""
    ordered = sorted((a for a in arms if a not in ("exact", "eps0") and float(a) > 0),
                     key=float)
    prefix = []
    blocked = None
    for arm in ordered:
        if conclusions.get(arm) != "noninferior":
            blocked = arm
            break
        prefix.append(arm)
    later = ordered[len(prefix) + (1 if blocked else 0):]
    return dict(arm=prefix[-1] if prefix else None,
                epsilon=float(prefix[-1]) if prefix else None,
                continuous_passed_arms=prefix, tested_arms=ordered,
                first_unconfirmed_arm=blocked,
                first_unconfirmed_conclusion=conclusions.get(blocked) if blocked else None,
                right_censored=bool(ordered and blocked is None),
                status=("right_censored" if ordered and blocked is None else
                        "lower_bound_only" if prefix else "inconclusive"),
                nonmonotone_passes=[a for a in later if conclusions.get(a) == "noninferior"],
                note="未确认 NI 不等于已证明劣化；网格之外的边界未测得。")


def _strict_json(path):
    def invalid(value):
        raise ValueError(f"JSON 含非有限数值 {value}")
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"JSON 含重复键 {key}")
            out[key] = value
        return out
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, parse_constant=invalid, object_pairs_hook=unique)


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(x) for x in value.values())
    if isinstance(value, list):
        return all(_finite(x) for x in value)
    return not isinstance(value, float) or math.isfinite(value)


def _mean(values):
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def _summary(values):
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return dict(n=0, mean=None, p50=None, p90=None, p99=None, max=None)
    q = np.percentile(xs, [50, 90, 99])
    return dict(n=len(xs), mean=float(np.mean(xs)), p50=float(q[0]), p90=float(q[1]),
                p99=float(q[2]), max=max(xs))


def _score_valid(row, task, primary):
    if row.get("workload") != task:
        return "任务与冻结元数据不一致"
    for metric in {"correct", "partial", primary}:
        value = row.get(metric)
        if not isinstance(value, (int, float, bool)) or not math.isfinite(value):
            return f"缺失或非有限分数 {metric}"
        if not 0 <= value <= 1:
            return f"分数 {metric} 不在 [0, 1]"
    if row["correct"] not in (0, 1):
        return "correct 必须是二元分数"
    if not _finite(row):
        return "结果包含非有限数值"
    for key in ("cost_ratio", "cost_frac", "fallback_frac", "verify_rel_max"):
        value = row.get(key)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            return f"诊断数值 {key} 非法"
    layers = row.get("per_layer", [])
    if not isinstance(layers, list) or any(not isinstance(layer, dict) for layer in layers):
        return "per_layer 必须是对象列表"
    for layer in layers:
        if not isinstance(layer.get("layer"), int) or isinstance(layer["layer"], bool) or layer["layer"] < 0:
            return "层日志缺少非负整数 layer"
        for key in ("cost_pairs", "exact_pairs"):
            value = layer.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                return f"层日志缺少有效正数 {key}"
        if layer["cost_pairs"] > layer["exact_pairs"]:
            return "稀疏键对数大于精确键对数"
        for key in ("layer", "cost_pairs", "exact_pairs", "rel_F", "post_rel_F", "resid_rel_F",
                    "attn_share_F", "resid_row_mean", "resid_row_p50", "resid_row_p90",
                    "resid_row_p99", "verify_rel", "cost_frac", "fallback_frac"):
            value = layer.get(key)
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                return f"层级数值 {key} 非法"
        for key in ("k", "eps_del", "eps_sel", "relF_head", "p50", "p90", "p99"):
            value = layer.get(key, [])
            if not isinstance(value, list) or any(not isinstance(v, (int, float)) or v < 0 for v in value):
                return f"层级数组 {key} 非法"
    return None


def _load_results(out_dir, expected_units, meta, primary, validator=None):
    """只接纳计划单位；重复结果两份都排除，错误日志只作为诊断列出。"""
    expected = set(expected_units)
    candidates = defaultdict(list)
    audit = dict(invalid_results=[], duplicate_results=[], unexpected_results=[],
                 error_artifacts=[p.name for p in sorted(Path(out_dir).glob("*.failed"))],
                 ignored_artifacts=[])
    for path in sorted(Path(out_dir).glob("*.json")):
        name = path.name
        if name in {"stats.json", "plan.json", "run_plan.json", "workload_manifest.json"}:
            audit["ignored_artifacts"].append(name)
            continue
        if name.endswith((".error.json", ".errors.json")) or name in {"errors.json", "error.json"}:
            audit["error_artifacts"].append(name)
            continue
        try:
            row = _strict_json(path)
            if not isinstance(row, dict):
                raise ValueError("结果必须是 JSON 对象")
            key = (row.get("seq_id"), row.get("arm"))
            if not all(isinstance(x, str) for x in key):
                raise ValueError("缺少 seq_id/arm 字符串")
            if key not in expected:
                audit["unexpected_results"].append(dict(file=name, seq_id=key[0], arm=key[1]))
                continue
            task = meta[key[0]]["workload"]
            error = _score_valid(row, task, primary[task])
            if error:
                raise ValueError(error)
            if validator is not None:
                validator(row, key)
            candidates[key].append((name, row))
        except Exception as exc:
            audit["invalid_results"].append(dict(file=name, reason=str(exc)))
    valid = {}
    for key, matches in candidates.items():
        if len(matches) != 1:
            audit["duplicate_results"].append(dict(seq_id=key[0], arm=key[1],
                                                   files=[p for p, _ in matches]))
        elif matches[0][0] != f"{key[0]}.{key[1]}.json":
            audit["invalid_results"].append(dict(file=matches[0][0], reason="单位文件名与身份不一致"))
        else:
            valid[key] = matches[0][1]
    audit["missing_units"] = [dict(seq_id=sid, arm=arm, workload=meta[sid]["workload"])
                               for sid, arm in expected_units if (sid, arm) not in valid]
    audit["expected_units"] = len(expected)
    audit["valid_units"] = len(valid)
    audit["complete"] = not any(audit[k] for k in
                                ("missing_units", "invalid_results", "duplicate_results", "unexpected_results"))
    return valid, audit


def _comparison(pairs, expected_n, family_size, complete, reasons=()):
    """无论推断门是否通过，真实配对分数与描述性统计均保留。"""
    raw = [dict(seq_id=x["seq_id"], exact_primary=float(x[metric]),
                arm_primary=float(y[metric]), exact_correct=x["correct"],
                arm_correct=y["correct"], exact_partial=x["partial"],
                arm_partial=y["partial"])
           for x, y, metric in pairs]
    differences = [r["arm_primary"] - r["exact_primary"] for r in raw]
    strata = defaultdict(list)
    for (x, y, metric), difference in zip(pairs, differences):
        strata[x["workload"]].append(difference)
    point, lo, hi = paired_bootstrap(list(strata.values()))
    interval = hoeffding_interval(differences, family_size)
    exact_mean = _mean(r["exact_primary"] for r in raw)
    gate_reasons = list(reasons)
    if not complete or len(pairs) != expected_n:
        gate_reasons.append("冻结计划或预期配对不完整")
    if len(pairs) < MIN_INFERENCE_PAIRS:
        gate_reasons.append(f"配对数不足 {MIN_INFERENCE_PAIRS}")
    if exact_mean is None or exact_mean < BASELINE_FLOOR:
        gate_reasons.append(f"exact 主指标低于基线地板 {BASELINE_FLOOR}")
    inferential = not gate_reasons
    conclusion = "inconclusive"
    if inferential and interval["lower"] > -MARGIN:
        conclusion = "noninferior"
    elif inferential and interval["upper"] < -MARGIN:
        conclusion = "inferior"
    n01 = sum(bool(r["exact_correct"]) and not bool(r["arm_correct"]) for r in raw)
    n10 = sum(bool(r["arm_correct"]) and not bool(r["exact_correct"]) for r in raw)
    return dict(n=len(pairs), expected_n=expected_n,
                primary_exact=exact_mean, primary_arm=_mean(r["arm_primary"] for r in raw),
                acc_exact=_mean(r["exact_correct"] for r in raw),
                acc_arm=_mean(r["arm_correct"] for r in raw),
                score_exact=_mean(r["exact_partial"] for r in raw),
                score_arm=_mean(r["arm_partial"] for r in raw),
                diff=point, ci=[lo, hi], bootstrap_descriptive_only=True,
                simultaneous_ci=interval, inference_eligible=inferential,
                gate_reasons=list(dict.fromkeys(gate_reasons)), conclusion=conclusion,
                noninferior=conclusion == "noninferior", n_exact_only=n01, n_arm_only=n10,
                mcnemar_p=mcnemar_exact(n01, n10), mcnemar_descriptive_only=True,
                flipped_exact_only=[r["seq_id"] for r in raw
                                    if r["exact_correct"] and not r["arm_correct"]],
                flipped_arm_only=[r["seq_id"] for r in raw
                                  if r["arm_correct"] and not r["exact_correct"]],
                cost_ratio=_mean(y.get("cost_ratio") for _, y, _ in pairs),
                fallback_frac=_mean(y.get("fallback_frac") for _, y, _ in pairs),
                raw_pairs=raw)


def _distortion(rows):
    """保留层级均值与尾部；层内 p99 的跨样本分布不是全 token 的 p99。"""
    by_layer = defaultdict(list)
    for row in rows:
        for index, layer in enumerate(row.get("per_layer", [])):
            by_layer[layer.get("layer", index)].append(layer)
    if not by_layer:
        return None
    scalar_keys = ["rel_F", "post_rel_F", "resid_rel_F", "attn_share_F", "resid_row_mean",
                   "resid_row_p50", "resid_row_p90", "resid_row_p99", "verify_rel", "cost_frac",
                   "fallback_frac"]
    vector_keys = ["k", "eps_del", "eps_sel", "relF_head", "p50", "p90", "p99"]
    layers = []
    for index, samples in sorted(by_layer.items()):
        entry = dict(layer=index, n=len(samples))
        entry["scalar_distributions"] = {key: _summary(s.get(key) for s in samples)
                                          for key in scalar_keys}
        entry["head_distributions"] = {key: _summary(v for s in samples for v in s.get(key, []))
                                        for key in vector_keys}
        entry.update({key: entry["scalar_distributions"][key]["mean"] for key in scalar_keys})
        entry["k_mean"] = entry["head_distributions"]["k"]["mean"]
        entry["k_median_head"] = entry["head_distributions"]["k"]["p50"]
        entry["eps_del_mean"] = entry["head_distributions"]["eps_del"]["mean"]
        entry["eps_sel_mean"] = entry["head_distributions"]["eps_sel"]["mean"]
        layers.append(entry)
    all_layers = [layer for samples in by_layer.values() for layer in samples]
    cost = sum(l.get("cost_pairs", 0) for l in all_layers)
    exact = sum(l.get("exact_pairs", 0) for l in all_layers)
    verify = [l["verify_rel"] for l in all_layers if l.get("verify_rel") is not None]
    return dict(n=len(rows), cost_ratio_total=exact / cost if cost else None,
                fallback_frac=_mean(l.get("fallback_frac") for l in all_layers),
                verify_rel_max=max(verify) if verify else None,
                post_rel_F_mean=_mean(l.get("post_rel_F") for l in all_layers),
                resid_rel_F_mean=_mean(l.get("resid_rel_F") for l in all_layers),
                resid_row_mean=_mean(l.get("resid_row_mean") for l in all_layers),
                resid_row_p99_distribution=_summary(l.get("resid_row_p99") for l in all_layers),
                head_row_p99_distribution=_summary(v for l in all_layers for v in l.get("p99", [])),
                tail_interpretation="层/头内行分位数的跨样本分布，非全部 token 的总体分位数",
                per_layer=layers)


def _load_plan(fd, args, dirs, metadata):
    """冻结计划缺失时仍提供诊断，不把当前已完成数据反推成计划。"""
    meta = {}
    reasons = []
    for row in metadata:
        sid = row.get("seq_id")
        if not isinstance(sid, str) or row.get("workload") not in fd.PRIMARY:
            reasons.append(f"元数据单位非法：{sid!r}")
            continue
        if sid in meta:
            reasons.append(f"元数据 seq_id 重复：{sid}")
        else:
            meta[sid] = row
    plan_path = Path(dirs["out"]) / "plan.json"
    plan = None
    try:
        plan = _strict_json(plan_path)
        if not isinstance(plan, dict) or not _finite(plan):
            raise ValueError("计划不是有限 JSON 对象")
        import hashlib
        payload = {k: v for k, v in plan.items() if k != "protocol_hash"}
        # 与 harness 的规范序列化相同；不依赖当前 CLI 过滤参数。
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                           ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if digest != plan.get("protocol_hash"):
            reasons.append("冻结计划 protocol_hash 不匹配")
        if plan.get("run") != args.run or plan.get("rule") != args.rule:
            reasons.append("冻结计划 run/rule 不匹配")
        if plan.get("schema_version") != 2:
            reasons.append("冻结计划版本未被此统计器支持")
        if plan.get("stats_protocol") != protocol_constants():
            reasons.append("统计协议未在本轮计划中冻结或与当前版本不同")
        sources = plan.get("source_sha256", {})
        if not isinstance(sources, dict) or "fulldepth_stats.py" not in sources:
            reasons.append("冻结计划缺统计器源码指纹")
        else:
            for name, expected_digest in sources.items():
                source = Path(fd.__file__).parent / name
                if Path(name).name != name or not source.is_file() or fd._file_sha256(source) != expected_digest:
                    reasons.append(f"冻结源码缺失或哈希不匹配：{name}；请使用原始冻结快照分析")
        if plan.get("inference", {}).get("PRIMARY") != fd.PRIMARY:
            reasons.append("冻结主指标定义与当前统计器不匹配")
        full = plan["arms_full"]
        subset = plan["arms_subset"]
        tasks = plan["tasks"]
        if not isinstance(tasks, list) or len(tasks) != len(set(tasks)) or any(t not in fd.PRIMARY for t in tasks):
            raise ValueError("冻结任务列表非法")
        if not isinstance(full, list) or not isinstance(subset, list):
            raise ValueError("冻结 arm 列表非法")
        for arm in full + subset:
            if not isinstance(arm, str):
                raise ValueError("冻结 arm 必须为字符串")
            fd.arm_eps(arm)
        units = []
        for item in plan["units"]:
            sid, arm, task = item["seq_id"], item["arm"], item["workload"]
            if sid not in meta:
                # 冻结任务身份可用于诊断，但缺少真实元数据必须阻断推断。
                reasons.append(f"计划单位缺元数据：{sid}")
                meta[sid] = dict(seq_id=sid, workload=task)
            if task not in fd.PRIMARY or meta[sid]["workload"] != task:
                raise ValueError(f"冻结单位任务不匹配：{sid}")
            if task not in tasks or arm not in full + subset + ["exact"]:
                raise ValueError(f"冻结单位未属于声明的任务/arm：{sid}/{arm}")
            units.append((sid, arm))
        if len(set(units)) != len(units):
            reasons.append("冻结单位重复")
            units = list(dict.fromkeys(units))
        if not units:
            reasons.append("冻结计划无单位")
        if set(tasks) != {meta[sid]["workload"] for sid, _ in units}:
            reasons.append("冻结任务列表与单位不一致")
        for sid in {sid for sid, _ in units}:
            if fd._object_sha256(meta[sid]) != plan.get("metadata_sha256", {}).get(sid):
                reasons.append(f"冻结元数据哈希不匹配：{sid}")
            token_path = Path(dirs["wl"]) / f"{sid}.npy"
            if not token_path.is_file() or fd._file_sha256(token_path) != plan.get("input_sha256", {}).get(sid):
                reasons.append(f"冻结 token 文件缺失或哈希不匹配：{sid}")
            if (sid, "exact") not in units:
                reasons.append(f"冻结计划缺 exact 单位：{sid}")
        return plan, meta, units, tasks, full, subset, reasons
    except Exception as exc:
        reasons.append(f"冻结计划不可用：{type(exc).__name__}: {exc}")
        tasks = sorted(fd.PRIMARY)
        full, subset = list(fd.ARMS_FULL), list(fd.ARMS_SUBSET)
        units = fd.unit_list(list(meta.values()), full, subset, fd.SUBSET_N)
        for task in tasks:
            n = sum(m["workload"] == task for m in meta.values())
            if not n:
                reasons.append(f"默认计划缺任务元数据：{task}")
        return None, meta, units, tasks, full, subset, reasons


def _render_markdown(out):
    def fmt(value, signed=False):
        return "—" if value is None else f"{value:+.4f}" if signed else f"{value:.4f}"
    audit = out["completeness"]
    lines = [f"# 全深度统计：{out['run']}（规则 {out['rule']}）", "",
             "## 判读限制", "",
             "- 当前为筛查 pilot；配对 bootstrap 的 95% 区间仅供描述，退化为 [0, 0] 不构成非劣证据。",
             "- 正式比较采用配对差 ∈ [-1, 1] 的 Hoeffding 同时双侧界；"
             f"家族大小 {out['family_size']}，家族错误率 α={ALPHA}，非劣界限 {MARGIN}。",
             "- 仅在固定协议、各 prompt 独立抽样、固定任务混合的条件下具有覆盖率保证；"
             "对固定前 N 项 LongBench 子集不得外推整个 benchmark，对可选停止不保证覆盖。",
             f"- 每比较至少 {MIN_INFERENCE_PAIRS} 对，且冻结计划全部单位有效齐备才允许推断；"
             "n=40 且差值接近零通常无法确认 3 个百分点非劣。",
             f"- exact 主指标地板 {BASELINE_FLOOR} 是本轮新增装置检查门，非历史预注册、"
             "非任务公认质量线，超过该线也不表示模型实用。",
             "- 所有分数保留原任务定义：NIAH/VT/FWE 主指标 correct；LongBench 主指标 partial（F1）。"
             " pooled 是冻结样本数加权混合，不能替代逐任务结论。", "",
             "## 完整性", "",
             f"- 有效 {audit['valid_units']} / 预期 {audit['expected_units']}；"
             f"推断完整性门：{'通过' if audit['complete'] else '未通过'}。"]
    for reason in audit["plan_issues"]:
        lines.append(f"- 计划问题：{reason}")
    for key, label in [("missing_units", "缺失单位"), ("invalid_results", "损坏/无效结果"),
                       ("duplicate_results", "重复结果"), ("unexpected_results", "计划外结果"),
                       ("error_artifacts", "错误日志（不混入样本）")]:
        lines.append(f"- {label}：{len(audit[key])}。")
        if audit[key]:
            lines += ["<details>", f"<summary>{label}完整清单</summary>", "", "```json",
                      json.dumps(audit[key], ensure_ascii=False, indent=2, allow_nan=False),
                      "```", "</details>"]
    lines += ["", "## 逐任务配对结果", "",
              "| 任务 | arm | 主指标 | n / 预期 | exact 主分数 | arm 主分数 | 差值 | 描述性 bootstrap CI | 同时 Hoeffding CI | 结论 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for task, row in out["tasks"].items():
        for arm, entry in row["arms"].items():
            ci, hci = entry["ci"], entry["simultaneous_ci"]
            lines.append(f"| {task} | {arm} | {entry['metric']} | {entry['n']} / {entry['expected_n']} | "
                         f"{fmt(entry['primary_exact'])} | {fmt(entry['primary_arm'])} | {fmt(entry['diff'], True)} | "
                         f"[{fmt(ci[0], True)}, {fmt(ci[1], True)}] | "
                         f"[{fmt(hci['lower'], True)}, {fmt(hci['upper'], True)}] | {entry['conclusion']} |")
    lines += ["", "## 推断门原因", ""]
    for task, row in out["tasks"].items():
        for arm, entry in row["arms"].items():
            if entry["gate_reasons"]:
                lines.append(f"- {task}/{arm}：{'；'.join(entry['gate_reasons'])}。")
    lines += ["", "## 任务分层合并（描述性）", ""]
    for arm, entry in out["pooled"].items():
        ci = entry["ci"]
        lines.append(f"- {arm}：n={entry['n']}/{entry['expected_n']}，差={fmt(entry['diff'], True)}，"
                     f"bootstrap=[{fmt(ci[0], True)}, {fmt(ci[1], True)}]，结论 {entry['conclusion']}。")
    lines += ["", "## 质量边界", "",
              "只纳入同一完整样本队列的正 eps 主扫描；eps0/0.003 小子集不拼接到主边界。"
              "必须从最小 eps 连续通过。未确认非劣不是已证明劣化；最大测试 eps 仍通过则右删失。"]
    for task, boundary in out["boundary"].items():
        lines.append(f"- {task}：连续通过 {boundary['continuous_passed_arms']}；"
                     f"首个未确认 {boundary['first_unconfirmed_arm']}；"
                     f"右删失={boundary['right_censored']}；状态={boundary['status']}。")
    lines += ["", "## 扰动与尾部（描述性）", "",
              "成本比是 oracle 所选稀疏注意力边数之比，不是实际加速或端到端 FLOPs 比。"
              "层/头内行 p99 的跨样本分布不等于全部 token 的总体 p99。"]
    for arm, entry in out["distortion"].items():
        tails = entry["resid_row_p99_distribution"]
        lines.append(f"- {arm}：n={entry['n']}，oracle 成本比={fmt(entry['cost_ratio_total'])}，"
                     f"W_O 后相对范数均值={fmt(entry['post_rel_F_mean'])}，"
                     f"扰动/残差流范数均值={fmt(entry['resid_rel_F_mean'])}，"
                     f"层内行 p99 的跨样本最大值={fmt(tails['max'])}。")
    lines += ["", "完整原始配对分数、翻转样本、McNemar 描述性 p 值、完整性清单和层级尾部见 stats.json。"]
    return "\n".join(lines) + "\n"


def stage_stats(args):
    """仅 CPU；即使全无结果也写出缺失清单与 inconclusive，而非静默返回。"""
    import fulldepth as fd
    dirs = fd.fd_dirs(args.base, args.run, args.rule)
    metadata_errors = []
    try:
        metadata = fd.load_meta(dirs["wl"])
    except Exception as exc:
        metadata = []
        metadata_errors.append(f"元数据读取失败：{type(exc).__name__}: {exc}")
    plan, meta, units, tasks, full, subset, issues = _load_plan(fd, args, dirs, metadata)
    issues = metadata_errors + issues
    def validator(row, key):
        if plan is not None:
            if not fd.result_matches(row, plan, key[0], key[1]):
                raise ValueError("结果来源哈希或运行验证与冻结计划不匹配")
            validation = row["validation"]
            n_layers = validation.get("n_expected_layers")
            if not isinstance(n_layers, int) or n_layers < 1:
                raise ValueError("运行验证缺少正整数层数")
            if validation.get("prefill_layers") != list(range(n_layers)):
                raise ValueError("运行验证不是每层恰好一次 prefill")
            if validation.get("own_prefill_cache") is not True or validation.get("decode_exact") is not True:
                raise ValueError("未验证自身 prefill KV cache 或精确 decode")
            layers = row.get("per_layer")
            expected_layers = [] if key[1] == "exact" else list(range(n_layers))
            if not isinstance(layers, list) or [l.get("layer") for l in layers] != expected_layers:
                raise ValueError("成功结果存在缺失/重复/错误顺序的层日志")
            if row.get("n_layers_logged") != len(layers):
                raise ValueError("层日志计数不匹配")
    rows, audit = _load_results(dirs["out"], units, meta, fd.PRIMARY,
                                validator if plan is not None else None)
    audit["plan_issues"] = issues
    audit["complete"] = audit["complete"] and not issues
    arms = list(dict.fromkeys(a for a in full + subset if a != "exact"))
    expected = defaultdict(list)
    for sid, arm in units:
        expected[(meta[sid]["workload"], arm)].append(sid)
    family_size = max(1, sum(bool(expected[(task, arm)]) for task in tasks for arm in arms)
                      + sum(any(expected[(task, arm)] for task in tasks) for arm in arms))
    out = dict(run=args.run, rule=args.rule, stats_protocol=protocol_constants(),
               protocol_hash=plan.get("protocol_hash") if plan else None,
               constants=dict(MARGIN=MARGIN, ALPHA=ALPHA, B=B_BOOT, BOOT_SEED=BOOT_SEED,
                              K_GRID=fd.K_GRID, SUBSET_N=fd.SUBSET_N, PRIMARY=fd.PRIMARY),
               family_size=family_size, family_scope="本 run / rule 的冻结任务及合并比较；跨模型/规则需另行校正",
               n_results=len(rows), completeness=audit, tasks={}, pooled={}, boundary={}, distortion={},
               observations=[dict(seq_id=sid, arm=arm, workload=row["workload"],
                                  primary_metric=fd.PRIMARY[row["workload"]],
                                  primary=row[fd.PRIMARY[row["workload"]]],
                                  correct=row["correct"], partial=row["partial"])
                             for (sid, arm), row in rows.items()])
    all_pairs = defaultdict(list)
    for task in tasks:
        metric = fd.PRIMARY[task]
        base = [rows[(sid, "exact")] for sid in expected[(task, "exact")]
                if (sid, "exact") in rows]
        task_out = dict(metric=metric, n_exact=len(base), expected_exact=len(expected[(task, "exact")]),
                        primary_exact=_mean(row[metric] for row in base),
                        acc_exact=_mean(row["correct"] for row in base),
                        score_exact=_mean(row["partial"] for row in base), arms={})
        for arm in arms:
            sids = expected[(task, arm)]
            if not sids:
                continue
            pairs = [(rows[(sid, "exact")], rows[(sid, arm)], metric) for sid in sids
                     if (sid, "exact") in rows and (sid, arm) in rows]
            entry = _comparison(pairs, len(sids), family_size, audit["complete"])
            entry["metric"] = metric
            task_out["arms"][arm] = entry
            all_pairs[arm].extend(pairs)
        out["tasks"][task] = task_out
    for arm in arms:
        n = sum(len(expected[(task, arm)]) for task in tasks)
        if not n:
            continue
        # 合并均值不能掩盖任何任务样本不足或 exact 地板失败。
        reasons = [f"任务 {task} 推断门未通过" for task in tasks
                   if arm in out["tasks"][task]["arms"]
                   and not out["tasks"][task]["arms"][arm]["inference_eligible"]]
        out["pooled"][arm] = _comparison(all_pairs[arm], n, family_size, audit["complete"], reasons)
        summary = _distortion([row for (sid, a), row in rows.items() if a == arm])
        if summary:
            out["distortion"][arm] = summary
    boundary_arms = [a for a in full if a != "exact"]
    for task in tasks:
        out["boundary"][task] = contiguous_boundary(boundary_arms,
                                  {a: e["conclusion"] for a, e in out["tasks"][task]["arms"].items()})
    joint = {}
    for arm in boundary_arms:
        statuses = [out["tasks"][task]["arms"].get(arm, {}).get("conclusion") for task in tasks]
        joint[arm] = ("noninferior" if statuses and all(s == "noninferior" for s in statuses)
                      else "inferior" if "inferior" in statuses else "inconclusive")
    out["boundary"]["all_tasks"] = contiguous_boundary(boundary_arms, joint)
    out["conclusion"] = ("noninferior" if out["boundary"]["all_tasks"]["arm"] is not None
                          else "inconclusive")
    markdown = _render_markdown(out)
    # 不通过旧 JSON 写入器，保证 null 且绝不写出 NaN / Infinity。
    for name, content in (("stats.json", json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                          ("stats.md", markdown)):
        path = Path(dirs["out"]) / name
        temporary = path.with_name(name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    print(markdown)
    return out
