#!/usr/bin/env python3
"""B3 预算预测器。

目标：只用"摘要时可见的便宜量"预测 anchor 质量门控 + 零阶倾斜摘要在精算比例 f 下的
窗口均值误差，进而给出每窗口达到 ε 所需的最小 f。

数据：claude.private/results/b0/{model}/summary_shard0.jsonl（每窗口一行）
      claude.private/results/b0/{model}/{unit}.{window}.npz（逐 query 向量）
      claude.private/results/b1/{model}/summary.jsonl（length=32 的行 = B0 quarter 窗口，
      提供 first.f{frac}.anchor_tail_mass）

禁止使用任何含真实 p / 真实输出的量：vec.ref_history_mass、vec.gate.*.outside_mass、
scalars.ref_mass_history、gate.oracle_* 一律不进特征。

用法：
    python3 claude.private/code/b3_predictor.py cache      # 建特征缓存（约 20 s）
    python3 claude.private/code/b3_predictor.py fit        # 拟合 + 预算规则 + 写 JSON
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # claude.private
B0 = os.path.join(ROOT, "results", "b0")
B1 = os.path.join(ROOT, "results", "b1")
OUT = os.path.join(ROOT, "results", "b3")
MODELS = ("llama", "qwen")

FRACS = (1.0 / 128, 1.0 / 64, 1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4)
FSTR = tuple("f%.6f" % f for f in FRACS)
# B1 的尾质量网格与 B0 共有的部分（B1 到 1/8 为止）
N_TAIL = 5

EPS_FLOOR = 1e-4
TRAIN_SEQ = (0, 1)
EVAL_SEQ = (2, 3)

# ---------------------------------------------------------------- 特征定义
# 每组特征的计算成本（每块 B=32 个 query、N 个历史 key、d=d_v=128）：
#   core   : anchor 一行 QK（N·d）之后的 O(N) 统计 —— ESS、熵、排序取前 m。几乎免费。
#   spec   : anchor 倾斜二阶矩 Σ_j p_a(j) z_j z_j^T（N·d，与零阶摘要同一遍扫描）
#            + 一次 d×d 特征分解（d³，每块一次，与 N 无关）。
#   local  : 同上那次特征分解的副产品（anchor 加权的 r=8 投影二阶矩）。
#   perq   : 块内每 query 在已有 r=8 基上的投影，B·d·r。与 N 无关。
#   tail   : anchor 前 m 之外的质量，排序时顺带得到，O(N)。免费。
GROUP_CORE = ["log_history", "log_ess", "log_ess_over_n", "anchor_entropy",
              "entropy_minus_logn", "log_f", "log_m"]
GROUP_TAIL = ["log_tail_mass", "log_tail_over_f"]
GROUP_SPEC = (["log_eig%02d" % k for k in range(32)] +
              ["log_joint_trace"] +
              ["log_cumratio%d" % k for k in (1, 2, 4, 8, 16, 32)])
GROUP_LOCAL = ["log_local8_znorm_wa_m2"]
GROUP_PERQ = ["log_qwn_mean", "log_qwn_max", "log_cnorm_mean", "log_cnorm_max",
              "log_twa_mean", "log_twa_max"]

FEATSETS = {
    "ess_only": ["log_ess", "log_f"],
    "tail_only": ["log_tail_mass", "log_f"],
    "full_notail": GROUP_CORE + GROUP_SPEC + GROUP_LOCAL + GROUP_PERQ,
    "full": GROUP_CORE + GROUP_TAIL + GROUP_SPEC + GROUP_LOCAL + GROUP_PERQ,
}


def _log(x, floor=1e-12):
    return float(np.log(max(float(x), floor)))


def build_cache(model):
    t0 = time.time()
    # --- B1 尾质量（length=32 == B0 quarter）
    tail = {}
    with open(os.path.join(B1, model, "summary.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r["length"] != 32:
                continue
            s = r["scalars"]
            tail[r["unit"]] = [s["first.%s.anchor_tail_mass" % fs] for fs in FSTR[:N_TAIL]]

    names = None
    feats, targ, tails, meta, aux = [], [], [], [], []
    with open(os.path.join(B0, model, "summary_shard0.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            s = r["scalars"]
            npz_path = os.path.join(B0, model, "%s.%s.npz" % (r["unit"], r["window"]))
            z = np.load(npz_path)
            qwn = z["vec.query_whitened_norm"]
            cn = z["vec.local.r8.c_norm"]
            twa = z["vec.local.r8.t_wa_m2"]
            spec = np.asarray(z["vec.local_spectrum_top32"], dtype=np.float64)
            z.close()

            n = float(s["history"])
            ess = float(s["ess"])
            d = {}
            d["log_history"] = _log(n)
            d["log_ess"] = _log(ess)
            d["log_ess_over_n"] = _log(ess / n)
            d["anchor_entropy"] = float(s["anchor_entropy"])
            d["entropy_minus_logn"] = float(s["anchor_entropy"]) - math.log(n)
            eig = np.maximum(spec, 0.0)
            tot = float(eig.sum()) + 1e-12
            for k in range(32):
                d["log_eig%02d" % k] = _log(eig[k])
            d["log_joint_trace"] = _log(s["joint_trace"])
            cs = np.cumsum(eig)
            for k in (1, 2, 4, 8, 16, 32):
                d["log_cumratio%d" % k] = _log(cs[k - 1] / tot)
            d["log_local8_znorm_wa_m2"] = _log(s["local8_znorm_wa_m2"])
            d["log_qwn_mean"] = _log(qwn.mean())
            d["log_qwn_max"] = _log(qwn.max())
            d["log_cnorm_mean"] = _log(cn.mean())
            d["log_cnorm_max"] = _log(cn.max())
            d["log_twa_mean"] = _log(twa.mean())
            d["log_twa_max"] = _log(twa.max())

            if names is None:
                names = [k for k in d]
            feats.append([d[k] for k in names])
            targ.append([r["err_mean"]["gate.anchor_mass.%s.anchor_only" % fs] for fs in FSTR])
            aux.append([r["err_mean"]["local.r8.exactexp"],
                        r["err_mean"]["global.r8.exactexp"],
                        r["err_mean"]["anchor_only.r0"],
                        r["err_mean"]["gate.query_own_topk.f0.007812.drop"]])
            tv = tail.get(r["unit"]) if r["window"] == "quarter" else None
            tails.append(tv + [np.nan] if tv is not None else [np.nan] * (N_TAIL + 1))
            meta.append((r["unit"], r["window"], r["task"], r["seq_index"],
                         r["layer"], r["head"], int(s["history"])))

    out = os.path.join(OUT, "cache.%s.npz" % model)
    np.savez_compressed(
        out,
        feat=np.asarray(feats, dtype=np.float64),
        feat_names=np.asarray(names),
        target=np.asarray(targ, dtype=np.float64),
        aux=np.asarray(aux, dtype=np.float64),
        tail=np.asarray(tails, dtype=np.float64),
        unit=np.asarray([m[0] for m in meta]),
        window=np.asarray([m[1] for m in meta]),
        task=np.asarray([m[2] for m in meta]),
        seq=np.asarray([m[3] for m in meta], dtype=np.int64),
        layer=np.asarray([m[4] for m in meta], dtype=np.int64),
        head=np.asarray([m[5] for m in meta], dtype=np.int64),
        history=np.asarray([m[6] for m in meta], dtype=np.int64),
    )
    print("[cache] %s: %d windows, %d window-features, %.1f s -> %s"
          % (model, len(feats), len(names), time.time() - t0, out))


# ---------------------------------------------------------------- 行表
def make_rows(cache, subset, nfrac):
    """把 窗口 × f 展开成行。subset='quarter' 或 'all'。"""
    feat = cache["feat"]
    names = [str(x) for x in cache["feat_names"]]
    tgt = cache["target"]
    tail = cache["tail"]
    win = np.asarray([str(x) for x in cache["window"]])
    keep = np.ones(len(win), bool) if subset == "all" else (win == subset)
    idx = np.nonzero(keep)[0]

    cols = {n: [] for n in names}
    cols.update({n: [] for n in GROUP_CORE + GROUP_TAIL})
    y, wid, seq, task, fidx = [], [], [], [], []
    base = {n: feat[:, j] for j, n in enumerate(names)}
    hist = cache["history"].astype(np.float64)
    for fi in range(nfrac):
        f = FRACS[fi]
        for i in idx:
            for n in names:
                cols[n].append(base[n][i])
            cols["log_f"].append(math.log(f))
            cols["log_m"].append(math.log(max(f * hist[i], 1.0)))
            tm = tail[i, fi] if fi < N_TAIL else np.nan
            cols["log_tail_mass"].append(_log(tm) if np.isfinite(tm) else np.nan)
            cols["log_tail_over_f"].append(_log(tm / f) if np.isfinite(tm) else np.nan)
            y.append(tgt[i, fi])
            wid.append(i)
            fidx.append(fi)
    rows = {
        "y": np.asarray(y),
        "window_row": np.asarray(wid),
        "fidx": np.asarray(fidx),
        "seq": cache["seq"][np.asarray(wid)],
        "task": np.asarray([str(x) for x in cache["task"]])[np.asarray(wid)],
        "unit": np.asarray([str(x) for x in cache["unit"]])[np.asarray(wid)],
    }
    for n, v in cols.items():
        rows[n] = np.asarray(v, dtype=np.float64)
    return rows


def design(rows, feats):
    return np.column_stack([rows[n] for n in feats])


# ---------------------------------------------------------------- 模型
GROUPS_OF = {"core": GROUP_CORE, "tail": GROUP_TAIL, "spec": GROUP_SPEC,
             "local": GROUP_LOCAL, "perq": GROUP_PERQ}


def fit_ridge(Xtr, ytr, Xev, alphas=(0.1, 1.0, 10.0, 100.0, 300.0, 1000.0), groups=None, seed=0):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Ztr = (Xtr - mu) / sd
    Zev = (Xev - mu) / sd
    best, best_a = None, alphas[0]
    if groups is not None and len(np.unique(groups)) >= 5:
        gkf = GroupKFold(n_splits=5)
        for a in alphas:
            errs = []
            for tr, va in gkf.split(Ztr, ytr, groups):
                m = Ridge(alpha=a).fit(Ztr[tr], ytr[tr])
                errs.append(np.mean(np.abs(m.predict(Ztr[va]) - ytr[va])))
            e = float(np.mean(errs))
            if best is None or e < best:
                best, best_a = e, a
    m = Ridge(alpha=best_a).fit(Ztr, ytr)
    return m.predict(Ztr), m.predict(Zev), {"alpha": best_a, "coef_std": m.coef_.tolist()}


def fit_hgb(Xtr, ytr, Xev, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=False, random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict(Xtr), m.predict(Xev), {"max_iter": 300, "learning_rate": 0.06,
                                            "_model": m}


def oof_predict(X, y, groups, kind, seed=0, alphas=None):
    """train 内 5 折（按 unit 分组）的 out-of-fold 预测，用来标定 margin。
    直接用 train 残差会让 HGB 这类低偏差模型的 margin 被严重低估。"""
    from sklearn.model_selection import GroupKFold
    oof = np.empty_like(y)
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(X, y, groups):
        if kind == "ridge":
            _, p, _ = fit_ridge(X[tr], y[tr], X[va], groups=groups[tr])
        else:
            _, p, _ = fit_hgb(X[tr], y[tr], X[va], seed=seed)
        oof[va] = p
    return oof


def r2(pred, true):
    ss = np.sum((true - pred) ** 2)
    st = np.sum((true - true.mean()) ** 2)
    return float(1.0 - ss / st) if st > 0 else float("nan")


# ---------------------------------------------------------------- 预算规则
def budget_rule(pred_log, y, wid, fidx, nfrac, eps, margin_log):
    """pred_log/y/wid/fidx 是同一个 split 的行。返回规则选出的 f 下标（nfrac=dense）。"""
    nw = int(wid.max()) + 1
    P = np.full((nw, nfrac), np.inf)
    Y = np.full((nw, nfrac), np.inf)
    for k in range(len(y)):
        P[wid[k], fidx[k]] = pred_log[k]
        Y[wid[k], fidx[k]] = y[k]
    rows = np.unique(wid)
    thr = math.log(eps + EPS_FLOOR)
    ub = P + margin_log
    sel = np.full(nw, nfrac, dtype=np.int64)
    ora = np.full(nw, nfrac, dtype=np.int64)
    for i in rows:
        ok = np.nonzero(ub[i] <= thr)[0]
        if len(ok):
            sel[i] = ok[0]
        ok2 = np.nonzero(Y[i] <= eps)[0]
        if len(ok2):
            ora[i] = ok2[0]
    return sel[rows], ora[rows], Y[rows], rows


def rule_report(sel, ora, Y, nfrac, eps):
    grid = np.array(list(FRACS[:nfrac]) + [1.0])
    fsel = grid[sel]
    fora = grid[ora]
    dense = sel == nfrac
    err_sel = Y[np.arange(len(sel)), np.minimum(sel, nfrac - 1)]
    achieved = np.where(dense, True, err_sel <= eps)
    nd = ~dense
    return {
        "eps": eps,
        "n_windows": int(len(sel)),
        "mean_frac": float(fsel.mean()),
        "median_frac": float(np.median(fsel)),
        "dense_rate": float(dense.mean()),
        "achieved_rate": float(achieved.mean()),
        "oracle_mean_frac": float(fora.mean()),
        "oracle_dense_rate": float((ora == nfrac).mean()),
        "ratio_to_oracle_mean": float(np.mean(fsel / fora)),
        "ratio_to_oracle_median": float(np.median(fsel / fora)),
        "mean_frac_over_oracle_mean": float(fsel.mean() / fora.mean()),
        "underspend_rate": float(np.mean(fsel < fora)),
        "achieved_rate_nondense": float(achieved[nd].mean()) if nd.any() else float("nan"),
        "mean_err_nondense": float(err_sel[nd].mean()) if nd.any() else float("nan"),
    }


def tailmass_rule(rows_all, cache, nfrac, eps, tau, split_mask):
    """B1 的尾质量规则：取最小 f 使 anchor 尾质量 ≤ τ，否则 dense。"""
    wid = rows_all["window_row"][split_mask]
    fidx = rows_all["fidx"][split_mask]
    tm = rows_all["log_tail_mass"][split_mask]
    y = rows_all["y"][split_mask]
    nw = int(rows_all["window_row"].max()) + 1
    T = np.full((nw, nfrac), np.inf)
    Y = np.full((nw, nfrac), np.inf)
    for k in range(len(y)):
        T[wid[k], fidx[k]] = tm[k]
        Y[wid[k], fidx[k]] = y[k]
    urows = np.unique(wid)
    sel = np.full(nw, nfrac, dtype=np.int64)
    ora = np.full(nw, nfrac, dtype=np.int64)
    lt = math.log(tau)
    for i in urows:
        ok = np.nonzero(T[i] <= lt)[0]
        if len(ok):
            sel[i] = ok[0]
        ok2 = np.nonzero(Y[i] <= eps)[0]
        if len(ok2):
            ora[i] = ok2[0]
    rep = rule_report(sel[urows], ora[urows], Y[urows], nfrac, eps)
    rep["tau"] = tau
    return rep


# ---------------------------------------------------------------- 主流程
def run_block(cache, subset, nfrac, methods, tag, seed=0):
    rows = make_rows(cache, subset, nfrac)
    tr = np.isin(rows["seq"], TRAIN_SEQ)
    ev = np.isin(rows["seq"], EVAL_SEQ)
    ylog = np.log(rows["y"] + EPS_FLOOR)
    out = {"tag": tag, "subset": subset, "nfrac": nfrac,
           "n_rows_train": int(tr.sum()), "n_rows_eval": int(ev.sum()),
           "n_windows_train": int(len(np.unique(rows["window_row"][tr]))),
           "n_windows_eval": int(len(np.unique(rows["window_row"][ev]))),
           "target_stats": {
               "median_err_by_f": [float(np.median(rows["y"][rows["fidx"] == i])) for i in range(nfrac)],
               "mean_err_by_f": [float(np.mean(rows["y"][rows["fidx"] == i])) for i in range(nfrac)],
           },
           "methods": {}}
    for name, (kind, fs) in methods.items():
        feats = FEATSETS[fs]
        X = design(rows, feats)
        if not np.isfinite(X).all():
            raise RuntimeError("非有限特征值出现在 %s/%s" % (tag, name))
        if kind == "ridge":
            ptr, pev, info = fit_ridge(X[tr], ylog[tr], X[ev], groups=rows["unit"][tr])
        elif kind == "hgb":
            ptr, pev, info = fit_hgb(X[tr], ylog[tr], X[ev], seed=seed)
        else:
            raise ValueError(kind)
        res_tr = ylog[tr] - ptr
        oof = oof_predict(X[tr], ylog[tr], rows["unit"][tr], kind, seed=seed)
        res_oof = ylog[tr] - oof
        margins = {"q90": float(np.quantile(res_oof, 0.90)),
                   "q50": float(np.quantile(res_oof, 0.50))}
        margin_log = margins["q90"]
        rec = {
            "kind": kind, "featset": fs, "n_features": len(feats), "info": info,
            "margin_log": margin_log, "margin_mult": float(math.exp(margin_log)),
            "margin_source": "train 内 5 折 GroupKFold(unit) 的 out-of-fold 残差 90% 分位",
            "train": {"r2": r2(ptr, ylog[tr]), "mean_abs_log": float(np.mean(np.abs(res_tr))),
                      "oof_r2": r2(oof, ylog[tr]), "oof_mean_abs_log": float(np.mean(np.abs(res_oof))),
                      "in_sample_margin_mult": float(math.exp(np.quantile(res_tr, 0.90)))},
            "eval": {"r2": r2(pev, ylog[ev]), "mean_abs_log": float(np.mean(np.abs(ylog[ev] - pev))),
                     "median_abs_log": float(np.median(np.abs(ylog[ev] - pev)))},
            "eval_by_f": [], "budget": {},
        }
        for i in range(nfrac):
            m = ev & (rows["fidx"] == i)
            rec["eval_by_f"].append({
                "frac": FRACS[i],
                "r2": r2(pev[rows["fidx"][ev] == i], ylog[m]),
                "mean_abs_log": float(np.mean(np.abs(ylog[m] - pev[rows["fidx"][ev] == i]))),
            })
        rec["margins"] = {k: float(math.exp(v)) for k, v in margins.items()}
        for qn, ml in margins.items():
            for eps in (0.01, 0.03):
                sel, ora, Y, _ = budget_rule(pev, rows["y"][ev], rows["window_row"][ev],
                                             rows["fidx"][ev], nfrac, eps, ml)
                key = "eps%.2f" % eps if qn == "q90" else "eps%.2f_%s" % (eps, qn)
                rec["budget"][key] = rule_report(sel, ora, Y, nfrac, eps)
        if kind == "ridge" and "coef_std" in info:
            co = np.abs(np.asarray(info.pop("coef_std")))
            order = np.argsort(-co)[:12]
            rec["top_abs_std_coef"] = [[feats[j], float(co[j])] for j in order]
        if kind == "hgb":
            mdl = info.pop("_model")
            rng = np.random.default_rng(seed)
            base = float(np.mean(np.abs(ylog[ev] - pev)))
            gi = {}
            for gname, gfeat in GROUPS_OF.items():
                cols = [feats.index(f) for f in gfeat if f in feats]
                if not cols:
                    continue
                vals = []
                for _ in range(3):
                    Xp = X[ev].copy()
                    perm = rng.permutation(Xp.shape[0])
                    Xp[:, cols] = Xp[perm][:, cols]
                    vals.append(float(np.mean(np.abs(ylog[ev] - mdl.predict(Xp)))))
                gi[gname] = float(np.mean(vals) - base)
            rec["group_permutation_delta_mean_abs_log"] = gi
        out["methods"][name] = rec

    # 尾质量规则对照（只有 quarter 子集有尾质量）
    if subset == "quarter" and nfrac <= N_TAIL:
        out["tailmass_rule"] = {}
        for tau in (0.02, 0.05, 0.1, 0.2):
            for eps in (0.01, 0.03):
                out["tailmass_rule"]["tau%.2f_eps%.2f" % (tau, eps)] = \
                    tailmass_rule(rows, cache, nfrac, eps, tau, ev)
    return out


def crosscheck(cache):
    """H2 假设的旁证：anchor 门控误差与 local r=8 精确指数误差是否同涨同落，
    以及两者与 anchor 集中度（ESS）的关系。全部是窗口层面的对数相关。"""
    names = [str(x) for x in cache["feat_names"]]
    ess = cache["feat"][:, names.index("log_ess")]
    aux = cache["aux"]
    tgt = cache["target"]
    lg = lambda v: np.log(np.asarray(v) + EPS_FLOOR)
    out = {}
    for i, fs in enumerate(FSTR):
        out["corr_log_gate_%s_vs_log_local8_exactexp" % fs] = \
            float(np.corrcoef(lg(tgt[:, i]), lg(aux[:, 0]))[0, 1])
    out["corr_log_gate_f0.015625_vs_log_ess"] = float(np.corrcoef(lg(tgt[:, 1]), ess)[0, 1])
    out["corr_log_local8_exactexp_vs_log_ess"] = float(np.corrcoef(lg(aux[:, 0]), ess)[0, 1])
    out["corr_log_anchor_only_r0_vs_log_ess"] = float(np.corrcoef(lg(aux[:, 2]), ess)[0, 1])
    out["corr_log_gate_f0.007812_vs_log_query_own_topk_f0.007812_drop"] = \
        float(np.corrcoef(lg(tgt[:, 0]), lg(aux[:, 3]))[0, 1])
    out["median_err"] = {"gate_f0.015625": float(np.median(tgt[:, 1])),
                         "local8_exactexp": float(np.median(aux[:, 0])),
                         "global8_exactexp": float(np.median(aux[:, 1])),
                         "anchor_only_r0": float(np.median(aux[:, 2]))}
    return out


def print_tables():
    r = json.load(open(os.path.join(OUT, "B3_predictor.json")))
    lab = {"a_ess_only": "(a) 只用 ESS", "b_tail_only": "(b) 只用尾质量",
           "c_ridge_full": "(c) ridge 全特征", "d_hgb_full": "(d) HGB 全特征",
           "c0_ridge_notail": "(c-) ridge 去尾质量", "d0_hgb_notail": "(d-) HGB 去尾质量"}
    print("### 表 1 预测精度（eval = seq 2/3，quarter 窗口，f ∈ 1/128…1/8）\n")
    print("| 模型 | 方法 | 特征数 | eval R² | eval 平均\\|log 比\\| | eval 中位\\|log 比\\| | train OOF R² |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for m in MODELS:
        b = r["models"][m]["quarter_5f"]
        for k in ["a_ess_only", "b_tail_only", "c_ridge_full", "d_hgb_full",
                  "c0_ridge_notail", "d0_hgb_notail"]:
            v = b["methods"][k]
            print("| %s | %s | %d | %.3f | %.3f | %.3f | %.3f |" %
                  (m, lab[k], v["n_features"], v["eval"]["r2"], v["eval"]["mean_abs_log"],
                   v["eval"]["median_abs_log"], v["train"]["oof_r2"]))
    print("\n### 表 2 分 f 的 eval R²（quarter）\n")
    print("| 模型 | 方法 | 1/128 | 1/64 | 1/32 | 1/16 | 1/8 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for m in MODELS:
        b = r["models"][m]["quarter_5f"]
        for k in ["a_ess_only", "b_tail_only", "c_ridge_full", "d_hgb_full"]:
            v = b["methods"][k]
            print("| %s | %s | %s |" % (m, lab[k],
                  " | ".join("%.3f" % x["r2"] for x in v["eval_by_f"])))
    print("\n### 表 3 预算规则（margin = train OOF 残差 90% 分位）\n")
    print("| 模型 | 子集 | 规则 | ε | 平均精算比例 | 回退 dense | 实测 ≤ε 比例 | oracle 平均比例 | 比例/oracle（均值） | 中位比值 |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODELS:
        for blk, sub in (("quarter_5f", "quarter"), ("late_5f", "late")):
            b = r["models"][m][blk]
            for k in b["methods"]:
                for e in ("0.01", "0.03"):
                    z = b["methods"][k]["budget"]["eps" + e]
                    print("| %s | %s | %s | %s%% | %.3f | %.1f%% | %.1f%% | %.3f | %.2f | %.0f |" %
                          (m, sub, lab[k], float(e) * 100, z["mean_frac"], 100 * z["dense_rate"],
                           100 * z["achieved_rate"], z["oracle_mean_frac"],
                           z["mean_frac_over_oracle_mean"], z["ratio_to_oracle_median"]))
            if "tailmass_rule" in b:
                for tau in ("0.02", "0.05", "0.10", "0.20"):
                    for e in ("0.01", "0.03"):
                        z = b["tailmass_rule"]["tau%s_eps%s" % (tau, e)]
                        print("| %s | %s | B1 尾质量 τ=%s | %s%% | %.3f | %.1f%% | %.1f%% | %.3f | %.2f | %.0f |" %
                              (m, sub, tau, float(e) * 100, z["mean_frac"], 100 * z["dense_rate"],
                               100 * z["achieved_rate"], z["oracle_mean_frac"],
                               z["mean_frac_over_oracle_mean"], z["ratio_to_oracle_median"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "fit", "all", "table"])
    ap.add_argument("--seed", type=int, default=20260910)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "table":
        print_tables()
        return
    if a.cmd in ("cache", "all"):
        for m in MODELS:
            build_cache(m)
    if a.cmd in ("fit", "all"):
        report = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "target": "err_mean['gate.anchor_mass.f{frac}.anchor_only']（窗口 32 个 query 的均值误差，L2/Vmax）",
                  "target_space": "log(err + 1e-4)",
                  "split": {"train_seq": list(TRAIN_SEQ), "eval_seq": list(EVAL_SEQ)},
                  "fracs": list(FRACS), "featsets": FEATSETS, "models": {}}
        methods_main = {
            "a_ess_only": ("ridge", "ess_only"),
            "b_tail_only": ("ridge", "tail_only"),
            "c_ridge_full": ("ridge", "full"),
            "d_hgb_full": ("hgb", "full"),
            "c0_ridge_notail": ("ridge", "full_notail"),
            "d0_hgb_notail": ("hgb", "full_notail"),
        }
        methods_dep = {
            "a_ess_only": ("ridge", "ess_only"),
            "c0_ridge_notail": ("ridge", "full_notail"),
            "d0_hgb_notail": ("hgb", "full_notail"),
        }
        for m in MODELS:
            cache = np.load(os.path.join(OUT, "cache.%s.npz" % m), allow_pickle=False)
            report.setdefault("hypothesis_crosscheck", {})[m] = crosscheck(cache)
            t0 = time.time()
            blocks = {}
            blocks["quarter_5f"] = run_block(cache, "quarter", N_TAIL, methods_main,
                                             "%s.quarter_5f" % m, seed=a.seed)
            blocks["late_5f"] = run_block(cache, "late", N_TAIL, methods_dep,
                                          "%s.late_5f" % m, seed=a.seed)
            blocks["all_6f"] = run_block(cache, "all", len(FRACS), methods_dep,
                                         "%s.all_6f" % m, seed=a.seed)
            report["models"][m] = blocks
            print("[fit] %s done %.1f s" % (m, time.time() - t0))
        path = os.path.join(OUT, "B3_predictor.json")
        with open(path, "w") as fh:
            json.dump(report, fh, indent=1, ensure_ascii=False)
        print("wrote", path)


if __name__ == "__main__":
    main()
