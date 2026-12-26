"""B5：重拟合部署用的预算预测器，并导出 JSON。

与 b4_aggregate.py 的 T4 同口径，区别是特征集固定为端到端部署时真的能算出来的量：
  log_n, log_ess, entropy, log_tail, disp, amp_lin_mean, amp_lin_max, log_frac
去掉了 amp_gauss（需要余项倾斜协方差，块内每 query 一次 d² 乘法）和 query_whitened_norm（需要白化矩阵）。

amp_lin 在 b4_confirm.py 里写成白化坐标下的 u·m_out；白化在点积里抵消，等于部署时的原坐标表达式
  amp_lin_i = scale·(q_i − q_a)·(k̄_out − k̄)，
其中 k̄ = Σ_j p_a(j) k_j（全历史倾斜均值），k̄_out = Σ_{j∉H} p_a(j) k_j / T。所以这个特征部署可得。

目标 log(err + 1e-4)，err = gate.anchor_mass.f{frac}.anchor_only 的窗口平均（L2/Vmax 口径）。
行 = 窗口 × frac。ridge λ=1，标准化后拟合，截距不正则。
预算规则：网格里最小的 frac 使 pred + margin ≤ log(ε+1e-4)，否则该窗口回退 dense。

用法：
  python b5_predictor_e2e.py --root results/b4_dev2 --out results/predictor_e2e.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
EPS = (0.01, 0.03, 0.05)
APPROX = "anchor_only"

# 部署可得的特征集（本任务固定用这一组导出）
DEPLOY_FEATURES = ["log_n", "log_ess", "entropy", "log_tail", "disp", "amp_lin_mean", "amp_lin_max", "log_frac"]
FEATURE_SETS = {
    "deploy": DEPLOY_FEATURES,
    "tail_only": ["log_tail", "log_frac"],
    "all_cheap": ["log_n", "log_ess", "entropy", "log_tail", "disp", "amp_gauss_mean", "amp_gauss_max",
                  "amp_lin_mean", "amp_lin_max", "qnorm_mean", "qnorm_max", "log_frac"],
}


def load(root):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "*", "summary.jsonl"))):
        with open(path) as f:
            rows.extend(json.loads(line) for line in f)
    return rows


def features(r, frac):
    tag = f"f{frac:.6f}"
    s, vm, vx = r["scalars"], r["vec_mean"], r["vec_max"]
    return dict(
        log_n=np.log(s["history"]),
        log_ess=np.log(s["ess"]),
        entropy=s["anchor_entropy"],
        log_tail=np.log(max(s[f"{tag}.tail_mass"], 1e-9)),
        disp=s[f"{tag}.rem_value_dispersion"],
        amp_lin_mean=vm[f"{tag}.amp_lin"],
        amp_lin_max=vx[f"{tag}.amp_lin"],
        amp_gauss_mean=vm[f"{tag}.amp_gauss"],
        amp_gauss_max=vx[f"{tag}.amp_gauss"],
        qnorm_mean=vm["query_whitened_norm"],
        qnorm_max=vx["query_whitened_norm"],
        log_frac=np.log(frac),
    )


def design(rows, names):
    x = np.asarray([[features(r, f)[k] for k in names] for r in rows for f in FRACS], dtype=float)
    y = np.asarray([np.log(r["err_mean"][f"gate.anchor_mass.f{f:.6f}.{APPROX}"] + 1e-4)
                    for r in rows for f in FRACS], dtype=float)
    return x, y


def ridge_fit(x, y, lam=1.0):
    mean, sd = x.mean(0), x.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    xs = np.column_stack((np.ones(len(x)), (x - mean) / sd))
    reg = lam * np.eye(xs.shape[1])
    reg[0, 0] = 0.0
    coef = np.linalg.solve(xs.T @ xs + reg, xs.T @ y)
    return dict(mean=mean.tolist(), sd=sd.tolist(), coef=coef.tolist())


def ridge_predict(model, x):
    xs = np.column_stack((np.ones(len(x)), (x - np.asarray(model["mean"])) / np.asarray(model["sd"])))
    return xs @ np.asarray(model["coef"])


def budget_rule(pred_mat, true_mat, margin, eps):
    """对每个窗口选最小达标 frac；返回达标率、平均精算比例、dense 回退率，以及 oracle 对照。"""
    target = np.log(eps + 1e-4)
    n = pred_mat.shape[0]
    chosen, ok, oracle = np.ones(n), np.ones(n, dtype=bool), np.ones(n)
    for i in range(n):
        for j, f in enumerate(FRACS):
            if pred_mat[i, j] + margin <= target:
                chosen[i] = f
                ok[i] = true_mat[i, j] <= target
                break
        for j, f in enumerate(FRACS):
            if true_mat[i, j] <= target:
                oracle[i] = f
                break
    return dict(ok=float(ok.mean()), frac=float(chosen.mean()), dense=float((chosen == 1).mean()),
                oracle_frac=float(oracle.mean()), oracle_dense=float((oracle == 1).mean()))


def table(title, header, lines):
    out = [f"\n### {title}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit-seqs", default="0,1")
    ap.add_argument("--eval-seqs", default="2,3")
    ap.add_argument("--final-seqs", default="0,1,2,3")
    args = ap.parse_args()

    rows = load(args.root)
    fit_seqs = {int(s) for s in args.fit_seqs.split(",")}
    eval_seqs = {int(s) for s in args.eval_seqs.split(",")}
    final_seqs = {int(s) for s in args.final_seqs.split(",")}
    models = sorted({r["model"] for r in rows})

    md = [f"# B5 部署用预算预测器（窗口 {len(rows)}；fit {sorted(fit_seqs)} → eval {sorted(eval_seqs)}）"]
    holdout, export = [], {}

    for m in models:
        fr = [r for r in rows if r["model"] == m and r["seq_index"] in fit_seqs]
        er = [r for r in rows if r["model"] == m and r["seq_index"] in eval_seqs]
        for fs_name, names in FEATURE_SETS.items():
            xf, yf = design(fr, names)
            model = ridge_fit(xf, yf)
            margin = float(np.quantile(yf - ridge_predict(model, xf), 0.9))
            xe, ye = design(er, names)
            pe = ridge_predict(model, xe)
            r2 = float(1 - np.sum((ye - pe) ** 2) / np.sum((ye - ye.mean()) ** 2))
            absl = float(np.mean(np.abs(ye - pe)))
            pm, tm = pe.reshape(len(er), len(FRACS)), ye.reshape(len(er), len(FRACS))
            line = [m, fs_name, f"{r2:.3f}", f"{absl:.3f}", f"{margin:.3f}"]
            for eps in EPS:
                b = budget_rule(pm, tm, margin, eps)
                line += [f"{b['ok']:.3f}", f"{b['frac']:.4f}", f"{b['dense']:.3f}", f"{b['oracle_frac']:.4f}"]
            holdout.append(line)

    header = ["model", "features", "R2", "absL", "margin"]
    for eps in EPS:
        p = f"{int(eps * 100)}%"
        header += [f"ok@{p}", f"frac@{p}", f"dense@{p}", f"orc@{p}"]
    md.append(table("留出评估（fit seq 0/1 → eval seq 2/3）：R²、平均 |Δlog|、margin；每个 ε 给 达标率/平均精算比例/dense 回退/oracle 平均比例",
                    header, holdout))

    # 最终模型：seq 0–3 全部拟合，只导出部署特征集
    for m in models:
        ar = [r for r in rows if r["model"] == m and r["seq_index"] in final_seqs]
        x, y = design(ar, DEPLOY_FEATURES)
        model = ridge_fit(x, y)
        resid = y - ridge_predict(model, x)
        margin = float(np.quantile(resid, 0.9))
        insample = float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2))
        export[m] = dict(feature_names=DEPLOY_FEATURES, mean=model["mean"], sd=model["sd"],
                         coef=model["coef"], margin=margin, fit_rows=int(len(x)),
                         note=("ridge λ=1，标准化后拟合，coef[0] 为截距（不正则）；"
                               "拟合数据 = b4_dev2 每层两个固定 head 的窗口 × frac，seq 0–3；"
                               f"in-sample R²={insample:.3f}；目标是 anchor 门控+零阶摘要的 L2/Vmax 窗口平均误差"))
        md.append(f"\n最终 {m}：fit_rows={len(x)}，in-sample R²={insample:.3f}，margin={margin:.3f}")

    payload = dict(llama=export.get("llama"), qwen=export.get("qwen"),
                   frac_grid=list(FRACS), target="log(window_mean_error+1e-4)",
                   rule="smallest frac with pred+margin <= log(eps+1e-4) else dense")
    payload = {k: v for k, v in payload.items() if v is not None}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
