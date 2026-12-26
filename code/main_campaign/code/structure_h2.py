#!/usr/bin/env python3
"""H2：局部少模态与正二阶分离核；真实运行必须通过 H1 门。

该模块真正以分离特征建设 KV 摘要并应用到 query，不把低维 logits 的
逐对指数计算冒充压缩。完整核只出现在标有「离线审计」的独立路径。
所有公式的保证针对捕获张量的实数算术；浮点核验不是严格浮点证明。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import structure_campaign_common as common

SCHEMA = "h2-positive-separable-quadratic-v1"
RANKS = (1, 2, 4, 8)
MODES = ("global", "local_tilted", "random")
EPSILONS = (.001, .003, .01, .03, .05, .1)
SEED = 20260910
FEATURE_NAMES = (
    "log_query_whitened_norm", "log_tail_trace", "log_residual_radius",
    "log_projected_radius", "log_safe_bound", "log_history_length",
    "log_rank", "log_degree_state_count",
)


def sha256(path):
    """原始张量、训练模型和协议均保留内容哈希。"""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n")
    os.replace(temp, path)


def frozen_json(path, data):
    path = Path(path)
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2,
                         allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"禁止覆盖不同的冻结制品：{path}")
    else:
        with path.open("x") as stream:
            stream.write(payload)


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    if not x.size:
        return {"n": 0}
    if not np.isfinite(x).all():
        raise ValueError("结果包含非有限数，不能悄悄写入 JSON")
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                p90=float(np.quantile(x, .9)), p99=float(np.quantile(x, .99)),
                min=float(x.min()), max=float(x.max()))


def stable_softmax(logits, axis=-1):
    z = logits - np.max(logits, axis=axis, keepdims=True)
    w = np.exp(z)
    return w / w.sum(axis=axis, keepdims=True)


def logsumexp(a, axis=-1):
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True)), axis=axis)


def quadratic_features(x):
    """内积严格等于 1+t+t²/2；状态数为 1+r+r(r+1)/2。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("特征输入必须是二维矩阵")
    _, r = x.shape
    columns = [np.ones(len(x))]
    columns.extend(x[:, i] for i in range(r))
    for i in range(r):
        for j in range(i, r):
            columns.append(x[:, i] * x[:, j] / (math.sqrt(2) if i == j else 1))
    return np.column_stack(columns)


def feature_count(r):
    return 1 + r + r * (r + 1) // 2


def quadratic_log_defect(t):
    """f(t)=t−log P₂(t)，导数非负；端点可给整个区间的界。"""
    t = np.asarray(t, dtype=np.float64)
    return t - np.log1p(t + .5 * t * t)


def whitening(cov, ridge_relative=1e-6):
    """使用训练协方差；岭强度是明示的坐标依赖，不称一般仿射不变量。"""
    cov = np.asarray(cov, dtype=np.float64)
    cov = (cov + cov.T) / 2
    values, vectors = np.linalg.eigh(cov)
    floor = max(float(np.trace(cov)) / len(cov) * ridge_relative, 1e-12)
    values = np.maximum(values, floor)
    root = (vectors * np.sqrt(values)) @ vectors.T
    invroot = (vectors / np.sqrt(values)) @ vectors.T
    return root, invroot, floor


def weighted_key_stats(keys, anchor, scale):
    """只读窗口开始以前的合法历史；不读取未来 query。"""
    scores = keys @ anchor * scale
    maximum = float(scores.max())
    weights = np.exp(scores - maximum)
    probs = weights / weights.sum()
    center = probs @ keys
    centered = keys - center
    cov = (centered.T * probs) @ centered
    return center, cov, scores, weights, maximum


def eigenbasis(cov):
    values, basis = np.linalg.eigh((cov + cov.T) / 2)
    order = np.argsort(values)[::-1]
    return basis[:, order], np.maximum(values[order], 0)


def random_basis(dim, identity, seed=SEED):
    suffix = int(hashlib.sha256(identity.encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng((seed + suffix) % 2**63)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q


def causal_reference(qwindow, keys, values, scale, start):
    """离线 dense 参照；query 使用原始坐标，保留全部合法历史。"""
    stop = start + len(qwindow)
    logits = qwindow @ keys[:stop].T * scale
    valid = np.arange(stop)[None, :] <= np.arange(start, stop)[:, None]
    logits = np.where(valid, logits, -np.inf)
    probs = stable_softmax(logits)
    return probs @ values[:stop], probs, logits, valid


def prepare_prefix(keys, values, anchor, scale, root):
    """冻结网格评估中复用同一前缀统计；单候选算法仍须支付一次建设费。"""
    center, cov, anchor_logits, weight, anchor_max = weighted_key_stats(keys, anchor, scale)
    joint = np.column_stack((np.ones(len(values)), values))
    return dict(center=center, covariance=cov, anchor_logits=anchor_logits,
                anchor_max=anchor_max,
                transformed_keys=(keys-center) @ root * math.sqrt(scale),
                weighted_joint=joint*weight[:, None], history_size=len(keys))


def build_summary(keys, values, anchor, scale, root, invroot, basis, rank, prefix_cache=None):
    """真正建设历史 KV 分离摘要。anchor 及坐标发现费用在成本账另列。"""
    cache = prefix_cache if prefix_cache is not None else prepare_prefix(keys, values, anchor, scale, root)
    if cache["history_size"] != len(keys):
        raise ValueError("共享前缀缓存长度与候选不一致")
    center, cov = cache["center"], cache["covariance"]
    anchor_logits, anchor_max = cache["anchor_logits"], cache["anchor_max"]
    b = basis[:, :rank]
    transformed_keys = cache["transformed_keys"]
    reduced_keys = transformed_keys @ b
    features = quadratic_features(reduced_keys)
    state = features.T @ cache["weighted_joint"]
    residual_keys = transformed_keys - reduced_keys @ b.T
    return dict(center=center, covariance=cov, anchor_logits=anchor_logits,
                anchor_max=anchor_max, state=state, basis=b, root=root, invroot=invroot,
                rank=rank, scale=scale, reduced_keys=reduced_keys,
                max_key_residual=float(np.linalg.norm(residual_keys, axis=1).max()),
                max_key_projected=float(np.linalg.norm(reduced_keys, axis=1).max()),
                history_size=len(keys), feature_count=features.shape[1])


def apply_summary(state, qwindow, keys, values, anchor, start):
    """摘要应用加当前窗口精算。稳定缩放只用摘要和当前已合法 logits。"""
    qwindow = np.asarray(qwindow, dtype=np.float64)
    stop, scale = start + len(qwindow), state["scale"]
    delta = qwindow - anchor
    u = delta @ state["invroot"] * math.sqrt(scale)
    projected = u @ state["basis"]
    qfeatures = quadratic_features(projected)
    bg = qfeatures @ state["state"]
    if np.any(bg[:, 0] <= 0) or not np.isfinite(bg).all():
        raise FloatingPointError("正核摘要的数值分母无效；禁止静默回退冒充成功")
    row_offset = state["anchor_max"] + delta @ state["center"] * scale
    current_logits = qwindow @ keys[start:stop].T * scale
    legal = np.arange(len(qwindow))[None, :] <= np.arange(len(qwindow))[:, None]
    current_shifted = np.where(legal, current_logits - row_offset[:, None], -np.inf)
    stabilizer = np.maximum(0, current_shifted.max(axis=1))
    weights = np.exp(current_shifted - stabilizer[:, None])
    combined = bg * np.exp(-stabilizer[:, None])
    combined[:, 0] += weights.sum(axis=1)
    combined[:, 1:] += weights @ values[start:stop]
    if np.any(combined[:, 0] <= 0) or not np.isfinite(combined).all():
        raise FloatingPointError("完整近似分母无效")
    output = combined[:, 1:] / combined[:, :1]
    residual_u = u - projected @ state["basis"].T
    residual_radius = np.linalg.norm(residual_u, axis=1) * state["max_key_residual"]
    projected_radius = np.linalg.norm(projected, axis=1) * state["max_key_projected"]
    lower = -residual_radius + quadratic_log_defect(-projected_radius)
    upper = residual_radius + quadratic_log_defect(projected_radius)
    # 当前块是 exact，其 logratio 为零，因此必须把零加入整个合法行的范围。
    lower, upper = np.minimum(lower, 0), np.maximum(upper, 0)
    safe_tv = np.tanh((upper - lower) / 4)
    return dict(output=output, denominator=combined[:, 0], transformed_queries=u,
                projected_queries=projected, row_offset=row_offset,
                residual_radius=residual_radius, projected_radius=projected_radius,
                total_logratio_lower=lower, total_logratio_upper=upper,
                safe_tv_bound=safe_tv, normalizer_stabilizer=stabilizer)


def audit_candidate(state, application, qwindow, keys, values, anchor, start, reference=None):
    """离线逐对独立核重建，total ratio 包含投影残差和多项式截断。

    x=log(w/w_hat), p_hat=w_hat/Z_hat 时
    log E_p_hat exp(x−E_p_hat x)=KL(p_hat||p)。这不是廉价在线证书。
    """
    stop = start + len(qwindow)
    if reference is None:
        reference = causal_reference(qwindow, keys, values, state["scale"], start)
    exact, p, logits, valid = reference
    t = application["projected_queries"] @ state["reduced_keys"].T
    polynomial = 1 + t + .5 * t * t
    if np.min(polynomial) < .5 - 1e-10:
        raise AssertionError("二阶多项式失去全局正性")
    approximate_logits = logits.copy()
    approximate_logits[:, :start] = (state["anchor_logits"][None, :]
        + (qwindow - anchor) @ state["center"][:, None] * state["scale"] + np.log(polynomial))
    ph = stable_softmax(approximate_logits)
    rebuilt = ph @ values[:stop]
    vmax = np.maximum.accumulate(np.linalg.norm(values[:stop], axis=1))[start:stop]
    tol = 2e-9 * np.maximum(vmax, 1)
    reconstruction_delta = np.linalg.norm(rebuilt - application["output"], axis=1)
    if np.any(reconstruction_delta > tol):
        raise AssertionError("分离摘要与独立逐对正核重建不一致")
    x = np.where(valid, np.where(valid, logits, 0) - np.where(valid, approximate_logits, 0), 0)
    truncation = quadratic_log_defect(t)
    projection = x[:, :start] - truncation
    # 此中间核只用于诊断方向截断，仍逐对取指数，不能作为可部署分离方法计费。
    projected_logits = approximate_logits.copy()
    projected_logits[:, :start] += truncation
    projected_probs = stable_softmax(projected_logits)
    projected_output = projected_probs @ values[:stop]
    mean_x = (ph * x).sum(axis=1)
    centered_log_mgf = (logsumexp(logits, axis=1) - logsumexp(approximate_logits, axis=1)) - mean_x
    centered_log_mgf = np.maximum(centered_log_mgf, 0)
    logp = np.where(valid, logits - logsumexp(logits, 1)[:, None], 0)
    logph = np.where(valid, approximate_logits - logsumexp(approximate_logits, 1)[:, None], 0)
    explicit_kl = np.maximum((ph * (logph - logp)).sum(axis=1), 0)
    centered_variance = (ph * (x - mean_x[:, None])**2).sum(axis=1)
    if np.max(np.abs(centered_log_mgf - explicit_kl)) > 1e-8:
        raise AssertionError("完整 logratio 的指数矩与 KL 恒等式失败")
    tv = .5 * np.abs(p - ph).sum(axis=1)
    # 真 Gamma 采用共同真实行尺度；即使界很松也保留，溢出则明确失败。
    gauge = logits.max(axis=1)
    w, wh = np.exp(logits - gauge[:, None]), np.exp(approximate_logits - gauge[:, None])
    gamma = np.abs(w - wh).sum(axis=1) / w.sum(axis=1)
    if not np.isfinite(gamma).all():
        raise FloatingPointError("真 Gamma 超出 float64 动态范围")
    error = np.linalg.norm(application["output"] - exact, axis=1)
    kl_bound = np.minimum(1, np.sqrt(centered_log_mgf / 2))
    gamma_bound = np.minimum(1, gamma)
    safe_tv = application["safe_tv_bound"]
    if np.any(tv > np.minimum(np.minimum(kl_bound, gamma_bound), safe_tv) + 2e-9):
        raise AssertionError("TV 超出 KL/Gamma/可计算区间中的至少一个合法界")
    if np.any(error > 2 * vmax * np.minimum(np.minimum(kl_bound, gamma_bound), safe_tv) + tol):
        raise AssertionError("输出误差超过直径上界 2Vmax 所给包络")
    if np.any(x.min(axis=1) < application["total_logratio_lower"] - 1e-8) or np.any(x.max(axis=1) > application["total_logratio_upper"] + 1e-8):
        raise AssertionError("完整 logratio 不在可计算区间内")
    denom = np.maximum(vmax, 1e-30)
    return dict(output_error=error, normalized_error=error / denom,
                relative_error=error / np.maximum(np.linalg.norm(exact, axis=1), 1e-12),
                vmax=vmax, tv=tv, gamma=gamma, centered_log_mgf=centered_log_mgf,
                total_logratio_mean=mean_x, total_logratio_variance=centered_variance,
                total_logratio_positive_tail=np.max(x - mean_x[:, None], axis=1),
                explicit_kl=explicit_kl, projection_abs_max=np.max(np.abs(projection), axis=1),
                truncation_abs_max=np.max(np.abs(truncation), axis=1),
                total_logratio_width=np.max(x, axis=1) - np.min(x, axis=1),
                reconstruction_delta=reconstruction_delta, min_polynomial=polynomial.min(axis=1),
                output_bound_kl=2 * vmax * kl_bound,
                output_bound_gamma=2 * vmax * gamma_bound,
                output_bound_computable=2 * vmax * safe_tv,
                projected_exact_exp_normalized_error=np.linalg.norm(projected_output - exact, axis=1) / denom,
                polynomial_vs_projected_normalized_error=np.linalg.norm(application["output"] - projected_output, axis=1) / denom,
                approximate_output=application["output"], reference_output=exact)


def cost_ledger(nhistory, nqueries, dim, value_dim, rank, mode, feature_size=8):
    """显式算法账本：MAC 不是运行时间；验证、预处理与计费口径分开。"""
    f = feature_count(rank)
    current_pairs = nqueries * (nqueries + 1) // 2
    dense_pairs = nhistory * nqueries + current_pairs
    components = {
        "anchor_logits_mac": nhistory * dim,
        "center_mac": nhistory * dim,
        "query_whitening_mac": nqueries * dim * dim,
        "key_whitening_mac": nhistory * dim * dim,
        "query_projection_mac": nqueries * dim * rank,
        "key_projection_mac": nhistory * dim * rank,
        "summary_build_mac": nhistory * f * (value_dim + 1),
        "summary_apply_mac": nqueries * f * (value_dim + 1),
        "current_exact_mac": current_pairs * (dim + value_dim),
        "history_radius_mac": nhistory * dim * rank + nhistory * dim,
        "history_covariance_mac": nhistory * dim * dim,
        "value_norm_operations": (nhistory + nqueries) * value_dim,
        "local_joint_covariance_mac": 2 * dim**3 if mode == "local_tilted" else 0,
    }
    return dict(rank=rank, degree=2, feature_count=f, state_scalars=f * (value_dim + 1),
        state_bytes=f * (value_dim + 1) * feature_size,
        geometry_state_bytes=(2 * dim * dim + dim * rank + 2 * dim + 2) * feature_size,
        input_qkv_bytes=(nqueries * dim + (nhistory + nqueries) * (dim + value_dim)) * feature_size,
        feature_materialization_bytes=(nhistory + nqueries) * f * feature_size,
        exact_pairs=current_pairs, dense_pairs=dense_pairs,
        representation_interaction_proxy=current_pairs + (nhistory + nqueries) * f,
        dense_qk_av_mac=dense_pairs * (dim + value_dim), components=components,
        algorithm_accounted_mac=sum(components.values()),
        eigendecomposition_scale_dim_cubed=dim**3 if mode == "local_tilted" else 0,
        nonlinear_scalar_operations=dict(anchor_exp=nhistory,
            feature_products=(nhistory + nqueries) * rank * (rank + 1) // 2,
            current_exp=current_pairs, output_division=nqueries * value_dim),
        scope="每窗口每候选独立建设的保守 MAC/状态账；训练发现、特征计算、eigh及离线验证另列；不是GPU加速",
        reuse="仅当前声明连续query窗口内复用；不假设跨窗口免费摊销")


def structure_features(application, spectral_tail, history, rank):
    """只使用声明时可见的 Q、前缀 K 和训练几何；不输入真实输出误差。"""
    qnorm = np.linalg.norm(application["transformed_queries"], axis=1)
    data = np.column_stack((qnorm, np.full(len(qnorm), spectral_tail),
        application["residual_radius"], application["projected_radius"],
        2 * application["safe_tv_bound"], np.full(len(qnorm), history),
        np.full(len(qnorm), rank), np.full(len(qnorm), feature_count(rank))))
    return np.log1p(data)


def probe_window(q, k, v, scale, start, length, geometry, identity, ranks=RANKS):
    """同一窗口、同 r/degree/状态比较；方向与预测器不能从测试误差选择。"""
    if start <= 0 or length <= 0 or start + length > min(len(q), len(k), len(v)):
        raise ValueError("H2 需要非空共同历史及合法连续 query 窗口")
    stop = start + length
    qwindow, keys, values = np.asarray(q[start:stop], dtype=np.float64), np.asarray(k[:stop], dtype=np.float64), np.asarray(v[:stop], dtype=np.float64)
    anchor = qwindow[0].copy()
    root, invroot = np.asarray(geometry["root"]), np.asarray(geometry["invroot"])
    if root.shape != (q.shape[1], q.shape[1]):
        raise ValueError("冻结训练几何维度不匹配")
    geometry_start = time.perf_counter()
    prefix_cache = prepare_prefix(keys[:start], values[:start], anchor, scale, root)
    covariance = prefix_cache["covariance"]
    # C_Q 是原 query 残余二阶矩；交互方差尺度必须含 beta²，不只是 beta。
    joint = scale**2 * root @ covariance @ root
    local_basis, local_spectrum = eigenbasis(joint)
    bases = dict(global_=np.asarray(geometry["global_basis"]), local_tilted=local_basis,
                 random=random_basis(q.shape[1], identity))
    geometry_elapsed = time.perf_counter() - geometry_start
    reference_start = time.perf_counter()
    reference = causal_reference(qwindow, keys, values, scale, start)
    reference_elapsed = time.perf_counter() - reference_start
    records, arrays = [], {"reference_output": reference[0], "query_indices": np.arange(start, stop)}
    for mode in MODES:
        basis = bases["global_" if mode == "global" else mode]
        for rank in ranks:
            if rank > q.shape[1]:
                continue
            before = time.perf_counter()
            state = build_summary(keys[:start], values[:start], anchor, scale, root, invroot, basis, rank, prefix_cache)
            app = apply_summary(state, qwindow, keys, values, anchor, start)
            algorithm_elapsed = time.perf_counter() - before
            audit_start = time.perf_counter()
            audit = audit_candidate(state, app, qwindow, keys, values, anchor, start, reference)
            audit_elapsed = time.perf_counter() - audit_start
            b = basis[:, :rank]
            tail = max(0., float(np.trace(joint) - np.trace(b.T @ joint @ b)))
            feats = structure_features(app, tail, start, rank)
            key = f"{mode}.r{rank}"
            for name, value in audit.items():
                if name != "reference_output":
                    arrays[f"{key}.{name}"] = value
            arrays[f"{key}.features"] = feats
            arrays[f"{key}.safe_bound"] = 2 * app["safe_tv_bound"]
            arrays[f"{key}.residual_radius"] = app["residual_radius"]
            arrays[f"{key}.projected_radius"] = app["projected_radius"]
            record = dict(candidate_id=key, mode=mode, rank=rank, degree=2,
                spectral_tail_trace=tail, spectrum_top_16=local_spectrum[:16].tolist(),
                summary_output_error=summary(audit["normalized_error"]),
                summary_relative_error=summary(audit["relative_error"]),
                summary_tv=summary(audit["tv"]), summary_gamma=summary(audit["gamma"]),
                summary_total_log_mgf=summary(audit["centered_log_mgf"]),
                summary_total_logratio_variance=summary(audit["total_logratio_variance"]),
                summary_projected_exact_exp_error=summary(audit["projected_exact_exp_normalized_error"]),
                summary_polynomial_vs_projected_error=summary(audit["polynomial_vs_projected_normalized_error"]),
                summary_projection_residual=summary(audit["projection_abs_max"]),
                summary_truncation_residual=summary(audit["truncation_abs_max"]),
                summary_computable_bound=summary(2 * app["safe_tv_bound"]),
                minimum_polynomial=float(audit["min_polynomial"].min()),
                minimum_delivered_denominator=float(app["denominator"].min()),
                maximum_reconstruction_delta=float(audit["reconstruction_delta"].max()),
                algorithm_wall_seconds=algorithm_elapsed, offline_audit_wall_seconds=audit_elapsed,
                cost=cost_ledger(start, length, q.shape[1], v.shape[1], rank, mode))
            records.append(record)
    return dict(schema=SCHEMA, q_start=start, q_length=length, legal_key_stop=stop,
                anchor_original_query_index=start, feature_names=FEATURE_NAMES,
                shared_geometry_wall_seconds=geometry_elapsed,
                offline_dense_reference_wall_seconds=reference_elapsed,
                grid_cache_scope="同窗口12候选共享prefix统计/白化；单候选成本账仍包含完整建设，不把网格摊销当算法净收益",
                error_scope="每行||近似输出−同捕获dense输出||/该行全部合法V的最大范数",
                trajectory_scope="旧dense轨迹BF16捕获转float64，非新全模型确认",
                candidates=records), arrays


def group_key(unit):
    return f"{unit['model']}.L{unit['layer']}.h{unit.get('head_index', unit.get('tensor_head_index', 0))}"


def split_name(unit):
    aliases = {"development": "train", "training": "train", "cal": "calibration", "heldout": "test"}
    value = unit["split"]
    return aliases.get(value, value)


def window_spec(unit):
    windows = unit.get("windows")
    if not windows:
        n = int(unit.get("input_tokens", unit.get("n_tokens", 0)))
        if n < 128:
            raise ValueError("无窗口且序列长度不充分")
        windows = [{"q_start": n // 4, "q_length": 32}, {"q_start": n - 32, "q_length": 32}]
    return [(int(w["q_start"]), int(w["q_length"])) for w in windows]


def load_capture(unit, manifest_path, cache):
    path = common.capture_path(unit)
    if not path.is_absolute():
        path = manifest_path.parent / path
    expected = unit.get("capture_sha256", unit.get("artifact_sha256"))
    if str(path) not in cache:
        if expected is None or sha256(path) != expected:
            raise ValueError(f"捕获 SHA 不匹配：{path}")
        import torch
        torch.set_num_threads(2)
        obj = torch.load(path, map_location="cpu", weights_only=False)
        cache.clear()
        cache[str(path)] = obj
    obj = cache[str(path)]
    hi = int(unit.get("head_index", unit.get("tensor_head_index", 0)))
    if "original_head_id" in unit and int(obj["original_head_ids"][hi]) != int(unit["original_head_id"]):
        raise ValueError("捕获原始 head 映射错误")
    if "original_kv_id" in unit and int(obj["original_kv_ids"][hi]) != int(unit["original_kv_id"]):
        raise ValueError("捕获 GQA KV head 映射错误")
    for field, original in (("layer", "layer"), ("seq_id", "seq_id")):
        if field in unit and original in obj and unit[field] != obj[original]:
            raise ValueError(f"捕获元数据不匹配：{field}")
    q, k, v = (obj[name][hi].double().numpy() for name in ("Q", "K", "V"))
    if q.shape != k.shape or len(v) != len(k) or q.shape[0] != unit["input_tokens"] or q.shape[1] != unit["head_dim"]:
        raise ValueError("捕获QKV形状与冻结清单不一致")
    return q, k, v, float(obj["scale"])


def require_h1_gate(path):
    """真实 H2 的硬执行门；仅合成单元测试不需门文件。"""
    p = Path(path)
    if not p.is_file():
        raise RuntimeError("缺少 H1_GATE_PASS；禁止开始真实 H2")
    gate = json.loads(p.read_text())
    if gate.get("status") != "complete_verified":
        raise RuntimeError("H1 尚未完成独立核验")
    return {"path": str(p.resolve()), "sha256": sha256(p)}


def fit_geometry(manifest, manifest_path):
    """只用 train 构造 C_Q 和跨开发窗口倾斜 K 协方差；绝不读取测试误差。"""
    accum, cache = {}, {}
    for unit in manifest["units"]:
        if split_name(unit) != "train":
            continue
        q, k, v, scale = load_capture(unit, manifest_path, cache)
        identity = group_key(unit)
        if identity not in accum:
            accum[identity] = dict(qcov=np.zeros((q.shape[1], q.shape[1])),
                kcov=np.zeros((q.shape[1], q.shape[1])), windows=0, queries=0, sources=[],
                preprocessing_mac=0, scale=scale)
        a = accum[identity]
        a["sources"].append(unit["unit_id"])
        for start, length in window_spec(unit):
            qwin = q[start:start + length]
            residual = qwin - qwin[0]
            _, cov, _, _, _ = weighted_key_stats(k[:start], qwin[0], scale)
            a["qcov"] += residual.T @ residual
            a["kcov"] += cov
            a["queries"] += length
            a["windows"] += 1
            a["preprocessing_mac"] += (start + length) * q.shape[1] ** 2 + 2 * start * q.shape[1]
    result = {}
    for key, a in accum.items():
        qcov, kcov = a["qcov"] / a["queries"], a["kcov"] / a["windows"]
        root, invroot, ridge = whitening(qcov)
        basis, spectrum = eigenbasis(a["scale"]**2 * root @ kcov @ root)
        result[key] = dict(root=root.tolist(), invroot=invroot.tolist(), global_basis=basis.tolist(),
            training_qcov=qcov.tolist(), training_tilted_kcov=kcov.tolist(),
            global_spectrum=spectrum.tolist(), ridge_absolute=ridge, ridge_relative=1e-6,
            training_units=a["sources"], training_windows=a["windows"], training_queries=a["queries"],
            preprocessing_mac=a["preprocessing_mac"], scale=a["scale"])
    if not result:
        raise ValueError("清单没有训练单位")
    return result


def run_units(manifest, manifest_path, outdir, geometries, geometry_sha, split, limit=None, shard_index=0, shard_count=1):
    cache, processed = {}, []
    units = [u for u in manifest["units"] if split_name(u) == split]
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("非法 shard 参数")
    units = [u for index, u in enumerate(units) if index % shard_count == shard_index]
    if limit is not None:
        units = units[:limit]
    for unit in units:
        stem = unit["unit_id"].replace("/", "_")
        target = outdir / "raw" / f"{stem}.json"
        if target.exists():
            prior = json.loads(target.read_text())
            if prior.get("geometry_sha256") != geometry_sha or prior.get("manifest_sha256") != sha256(manifest_path) or prior.get("producer_sha256") != sha256(__file__):
                raise ValueError("已有 H2 记录来源不同，禁止混合续跑")
            for window in prior["windows"]:
                artifact = outdir / window["array_path"]
                if sha256(artifact) != window["array_sha256"]:
                    raise ValueError("已有逐行数组丢失或损坏")
            processed.append(stem)
            continue
        q, k, v, scale = load_capture(unit, manifest_path, cache)
        geometry = geometries[group_key(unit)]
        windows = []
        for index, (start, length) in enumerate(window_spec(unit)):
            report, arrays = probe_window(q, k, v, scale, start, length, geometry, group_key(unit))
            array_path = Path("arrays") / f"{stem}.w{index}.npz"
            destination = outdir / array_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **arrays)
            os.replace(temp, destination)
            report.update(array_path=str(array_path), array_sha256=sha256(destination))
            windows.append(report)
        atomic_json(target, dict(schema=SCHEMA, unit=unit, split=split,
            producer_sha256=sha256(__file__), manifest_sha256=sha256(manifest_path),
            geometry_sha256=geometry_sha, windows=windows))
        processed.append(stem)
        print(json.dumps({"完成单位": stem, "当前split": split, "单位进度": len(processed), "单位总数": len(units)}, ensure_ascii=False), flush=True)
    return processed


def raw_records(outdir, split):
    for path in sorted((outdir / "raw").glob("*.json")):
        item = json.loads(path.read_text())
        if item["split"] != split:
            continue
        for window in item["windows"]:
            arrays_path = outdir / window["array_path"]
            if sha256(arrays_path) != window["array_sha256"]:
                raise ValueError("逐行制品哈希不匹配")
            with np.load(arrays_path) as arrays:
                yield item, window, {name: arrays[name] for name in arrays.files}


def fit_predictor(outdir):
    """开发集拟合 log1p(error)，校准按序列最大残差；只是经验校准，不冒充证书。"""
    buckets = {}
    for item, window, arrays in raw_records(outdir, "train"):
        for candidate in window["candidates"]:
            cid = candidate["candidate_id"]
            key = f"{item['unit']['model']}.{candidate['mode']}"
            bucket = buckets.setdefault(key, {"x": [], "y": []})
            bucket["x"].append(arrays[f"{cid}.features"])
            bucket["y"].append(np.log1p(arrays[f"{cid}.normalized_error"]))
    models = {}
    for key, data in buckets.items():
        x, y = np.vstack(data["x"]), np.concatenate(data["y"])
        mean, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd < 1e-12] = 1
        design = np.column_stack((np.ones(len(x)), (x - mean) / sd))
        reg = np.eye(design.shape[1]); reg[0, 0] = 0
        coef = np.linalg.solve(design.T @ design + reg, design.T @ y)
        models[key] = dict(mean=mean.tolist(), sd=sd.tolist(), coefficient=coef.tolist(),
                           training_rows=len(y), calibration_groups={})
    if not models:
        raise ValueError("没有已完成的 train 原始结果")
    for item, window, arrays in raw_records(outdir, "calibration"):
        for candidate in window["candidates"]:
            cid = candidate["candidate_id"]
            model = models[f"{item['unit']['model']}.{candidate['mode']}"]
            pred = predict_log(model, arrays[f"{cid}.features"])
            residual = float(np.max(np.log1p(arrays[f"{cid}.normalized_error"]) - pred))
            group = item["unit"]["seq_id"]
            model["calibration_groups"][group] = max(model["calibration_groups"].get(group, -1e100), residual)
    for model in models.values():
        if not model["calibration_groups"]:
            raise ValueError("没有 calibration 序列，禁止伪造校准成功")
        scores = sorted(model["calibration_groups"].values())
        model["empirical_max_residual"] = max(0, scores[-1])
        model["calibration_group_count"] = len(scores)
    return dict(schema=SCHEMA, feature_names=FEATURE_NAMES, models=models,
        calibration_scope="开发拟合＋校准序列最大残差；仅经验预测上界，不声称分布无关安全证书",
        exact_fallback_scope="完整当前合法注意力；不是已证明原配置必须精算")


def predict_log(model, x):
    design = np.column_stack((np.ones(len(x)), (x - model["mean"]) / model["sd"]))
    return np.maximum(0, design @ model["coefficient"])


def evaluate_predictions(outdir, predictor):
    """每行独立选择，禁止未来 query 的平均误差给较早行提供选择信息。"""
    rows, artifacts = [], []
    for item, window, arrays in raw_records(outdir, "test"):
        decisions = {"query_indices": arrays["query_indices"]}
        for mode in MODES:
            candidates = sorted([c for c in window["candidates"] if c["mode"] == mode], key=lambda c: c["rank"])
            actual = np.vstack([arrays[f"{c['candidate_id']}.normalized_error"] for c in candidates])
            computable = np.vstack([arrays[f"{c['candidate_id']}.safe_bound"] for c in candidates])
            model = predictor["models"][f"{item['unit']['model']}.{mode}"]
            predicted = np.vstack([np.expm1(predict_log(model, arrays[f"{c['candidate_id']}.features"])) for c in candidates])
            calibrated = np.vstack([np.expm1(predict_log(model, arrays[f"{c['candidate_id']}.features"]) + model["empirical_max_residual"]) for c in candidates])
            for policy, estimates in (("raw_structure_prediction", predicted), ("empirical_calibrated_prediction", calibrated), ("computable_deterministic_bound", computable), ("offline_candidate_oracle", actual)):
                for epsilon in EPSILONS:
                    ranks, errors, predictions, fallbacks, violations, mac_ratios = [], [], [], [], [], []
                    for qi, original_q in enumerate(arrays["query_indices"]):
                        feasible = np.flatnonzero(estimates[:, qi] <= epsilon)
                        choice = int(feasible[0]) if len(feasible) else -1
                        candidate = candidates[choice] if choice >= 0 else None
                        err = float(actual[choice, qi]) if choice >= 0 else 0.
                        ranks.append(candidate["rank"] if candidate else 0)
                        errors.append(err)
                        predictions.append(float(estimates[choice, qi]) if choice >= 0 else 0.)
                        fallbacks.append(choice < 0)
                        violations.append(err > epsilon)
                        mac_ratios.append(candidate["cost"]["algorithm_accounted_mac"] / candidate["cost"]["dense_qk_av_mac"] if candidate else 1.)
                    prefix = f"{mode}.{policy}.eps{epsilon}"
                    decisions[prefix + ".rank"] = np.asarray(ranks, dtype=np.int16)
                    decisions[prefix + ".error"] = np.asarray(errors)
                    decisions[prefix + ".prediction"] = np.asarray(predictions)
                    decisions[prefix + ".fallback"] = np.asarray(fallbacks)
                    decisions[prefix + ".violation"] = np.asarray(violations)
                    rows.append(dict(unit_id=item["unit"]["unit_id"], model=item["unit"]["model"],
                        seq_id=item["unit"]["seq_id"], cluster_id=item["unit"].get("cluster_id"),
                        task=item["unit"].get("task"), mode=mode, q_start=window["q_start"],
                        policy=policy, epsilon=epsilon, queries=len(ranks), fallback_count=sum(fallbacks),
                        violation_count=sum(violations), mean_error=float(np.mean(errors)),
                        max_error=max(errors), mean_selected_rank=float(np.mean(ranks)),
                        selected_rank_histogram={str(r): ranks.count(r) for r in (0,) + RANKS},
                        mean_standalone_window_mac_ratio=float(np.mean(mac_ratios)),
                        policy_scope="逐当前query结构决策；rank0=dense；oracle单列；MAC比为选定配置独立窗口账，非在线多rank联合执行耗时"))
        identity = item["unit"]["unit_id"]
        relative = Path("prediction_arrays") / f"{identity}.q{window['q_start']}.npz"
        destination = outdir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **decisions)
        os.replace(temp, destination)
        artifacts.append({"path": str(relative), "sha256": sha256(destination)})
    return dict(schema=SCHEMA, prediction_rows=rows,
                prediction_artifacts=artifacts,
                limitation="不把5120head当独立样本；描述统计须按序列聚合；不是全模型性能或净加速")


def require_complete(outdir, splits):
    """按照冻结manifest逐单位核对，不能仅凭行数巧合宣布完整。"""
    geometry = json.loads((outdir / "geometry.json").read_text())
    expected = {uid for split in splits for uid in geometry["expected_units_by_split"][split]}
    actual = set()
    for path in (outdir / "raw").glob("*.json"):
        item = json.loads(path.read_text())
        if item["split"] in splits:
            if item["unit"]["unit_id"] in actual:
                raise ValueError("原始单位重复")
            actual.add(item["unit"]["unit_id"])
            if item["geometry_sha256"] != sha256(outdir / "geometry.json"):
                raise ValueError("原始结果来自不同训练几何")
            if item["producer_sha256"] != sha256(__file__):
                raise ValueError("producer 已变化，禁止混合解释旧记录")
            for window in item["windows"]:
                if sha256(outdir / window["array_path"]) != window["array_sha256"]:
                    raise ValueError("原始数组身份不匹配")
    if actual != expected:
        raise RuntimeError(f"阶段单位不完整：缺少{len(expected-actual)}，多出{len(actual-expected)}")
    return len(actual)


def validate_outputs(outdir):
    """机械验证完整性、数组协议和数值门；不替代外部独立重建。"""
    expected = require_complete(outdir, ("train", "calibration", "test"))
    windows, candidates, queries = 0, 0, 0
    maximum_rebuild, maximum_kl_delta, minimum_poly = 0., 0., float("inf")
    for split in ("train", "calibration", "test"):
        for item, window, arrays in raw_records(outdir, split):
            windows += 1
            indices = arrays["query_indices"]
            if not np.array_equal(indices, np.arange(window["q_start"], window["q_start"]+window["q_length"])):
                raise ValueError("query不是原始合法连续坐标")
            cids = {c["candidate_id"] for c in window["candidates"]}
            if cids != {f"{m}.r{r}" for m in MODES for r in RANKS}:
                raise ValueError("候选列表不完整或被事后改变")
            for candidate in window["candidates"]:
                candidates += 1
                queries += len(indices)
                cid = candidate["candidate_id"]
                output = arrays[cid+".approximate_output"]
                actual = np.linalg.norm(output-arrays["reference_output"], axis=1)
                saved = arrays[cid+".output_error"]
                if not np.allclose(actual, saved, atol=1e-11, rtol=1e-10):
                    raise ValueError("保存的输出与误差不相符")
                mean_error = float(arrays[cid+".normalized_error"].mean())
                if abs(mean_error-candidate["summary_output_error"]["mean"]) > 1e-12:
                    raise ValueError("汇总均值与逐行数组不一致")
                maximum_rebuild = max(maximum_rebuild, float(arrays[cid+".reconstruction_delta"].max()))
                maximum_kl_delta = max(maximum_kl_delta, float(np.abs(arrays[cid+".centered_log_mgf"]-arrays[cid+".explicit_kl"]).max()))
                minimum_poly = min(minimum_poly, float(arrays[cid+".min_polynomial"].min()))
    if windows != expected * 2:
        raise ValueError("每head必须完整保留两个窗口")
    predictions = json.loads((outdir/"predictions.json").read_text())
    if predictions["predictor_sha256"] != sha256(outdir/"predictor.json"):
        raise ValueError("预测结果模型来源不同")
    for artifact in predictions["prediction_artifacts"]:
        if sha256(outdir/artifact["path"]) != artifact["sha256"]:
            raise ValueError("逐行决策数组身份不同")
    return dict(schema=SCHEMA, status="mechanical_checks_passed", head_units=expected,
        windows=windows, candidates=candidates, query_candidate_evaluations=queries,
        maximum_separable_reconstruction_delta=maximum_rebuild,
        maximum_mgf_kl_identity_delta=maximum_kl_delta, minimum_polynomial=minimum_poly,
        independent_verification=False,
        scope="本producer机械核验，不生成下一阶段GATE；独立审查仍须另行完成")


def protocol():
    return dict(schema=SCHEMA, modes=MODES, ranks=RANKS, degree=2,
        state_counts={str(r): feature_count(r) for r in RANKS}, epsilons=EPSILONS,
        training_split="每任务seq0/1", calibration_split="每任务seq2/3", test_split="每任务seq4..7",
        historical_exposure="全部来自旧dense捕获；本轮协议留出不等于从未使用的新全模型输入",
        anchor="窗口第一query，严格只用其以前K建设共同历史摘要",
        exact_region="当前query窗口内的合法因果下三角；所有更早keys完整进入摘要",
        kernel="exp(beta*qanchor*k+beta*(q-qanchor)*kbar)*P2(projected_interaction)",
        positivity="P2(t)=1+t+t²/2>=1/2；特征可带符号，核值严格正",
        geometry="train冻结query covariance whitening/global tilted K；local仅当前合法历史倾斜Kcov",
        oracle_audit="完整QK只用于独立误差/指数矩/界审计；不进入结构预测特征",
        numerical_scope="float64计算既有BF16捕获；精确实数数学+经验数值核验，非严格浮点证书",
        predictor={"features": FEATURE_NAMES, "target": "log1p(每行Vmax归一化绝对输出误差)",
            "fit": "每model/mode相同8特征、相同ridge=1、相同train行，global基线不削减拟合预算",
            "calibration": "相同cal序列上跨层head/r/query最大正残差；经验上界，不声称分布无关证书",
            "decision": "每query依次取最小预测可行r，否则dense；不跨mode读取测试误差选模式",
            "forbidden_features": "测试真实输出、真实核残差、真实MGF/KL/Gamma、未来query统计",
            "baseline": "global与local_tilted同rank、degree、状态数与预测模型自由度",
            "accuracy_vs_cost": "预测可行与含建设成本划算分开报告；没有廉价配置时不声称压缩加速"},
        cost_scope="MAC、状态、字节、非线性操作和eigh独立列账；不是GPU加速",
        sequential_gate="真实H2必须通过common.check_gate(campaign_root,'h2')，H1/GATE.json.status=complete_verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("protocol", "fit-geometry", "run", "fit-predictor", "predict", "validate"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--h1-gate", type=Path)
    parser.add_argument("--split", choices=("train", "calibration", "test"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "protocol":
        spec = protocol()
        common_protocol = args.out_dir.parent / "protocol.json"
        if common_protocol.is_file():
            spec["common_protocol_sha256"] = sha256(common_protocol)
        frozen_json(args.out_dir / "protocol.json", spec)
        return
    common.check_gate(args.out_dir.parent, "h2")
    gate = require_h1_gate(args.h1_gate or args.out_dir.parent / "h1/GATE.json")
    before = time.perf_counter()
    if args.stage in ("fit-geometry", "run"):
        if args.manifest is None:
            parser.error("必须提供 --manifest")
        manifest = json.loads(args.manifest.read_text())
        if args.stage == "fit-geometry":
            geometry = fit_geometry(manifest, args.manifest)
            frozen_json(args.out_dir / "geometry.json", dict(schema=SCHEMA, geometries=geometry,
                manifest_sha256=sha256(args.manifest), producer_sha256=sha256(__file__), h1_gate=gate,
                expected_units_by_split={s: [u["unit_id"] for u in manifest["units"] if split_name(u) == s]
                                         for s in ("train", "calibration", "test")}))
        else:
            if args.split is None:
                parser.error("run 必须指定 --split")
            path = args.out_dir / "geometry.json"
            item = json.loads(path.read_text())
            if item["manifest_sha256"] != sha256(args.manifest):
                raise ValueError("训练几何与当前清单不同")
            if args.split == "test" and not (args.out_dir / "predictor.json").is_file():
                raise RuntimeError("必须在首次test运行前冻结开发/校准预测器")
            run_units(manifest, args.manifest, args.out_dir, item["geometries"], sha256(path), args.split,
                      args.limit, args.shard_index, args.shard_count)
    elif args.stage == "fit-predictor":
        require_complete(args.out_dir, ("train", "calibration"))
        frozen_json(args.out_dir / "predictor.json", fit_predictor(args.out_dir))
    elif args.stage == "predict":
        require_complete(args.out_dir, ("test",))
        path = args.out_dir / "predictor.json"
        result = evaluate_predictions(args.out_dir, json.loads(path.read_text()))
        result["predictor_sha256"] = sha256(path)
        atomic_json(args.out_dir / "predictions.json", result)
    else:
        atomic_json(args.out_dir / "validation.json", validate_outputs(args.out_dir))
    atomic_json(args.out_dir / f"stage_{args.stage}_{args.split or 'all'}_shard{args.shard_index}.json", dict(
        stage=args.stage, split=args.split, limit=args.limit, h1_gate=gate,
        shard_index=args.shard_index, shard_count=args.shard_count,
        wall_seconds=time.perf_counter() - before, producer_sha256=sha256(__file__)))


if __name__ == "__main__":
    main()
