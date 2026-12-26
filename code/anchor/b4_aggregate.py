"""汇总 B4（dev 或 test）：候选误差表、放大量估计的质量、便宜特征预算预测器（fit seq 0/1 → eval seq 2/3，或 dev → test）。

用法：
  python b4_aggregate.py --root results/b4_dev2 --out results/b4_dev2/aggregate.json --fit-seqs 0,1 --eval-seqs 2,3
  python b4_aggregate.py --root results/b4_dev2 --test-root results/b4_test --out ... --fit-seqs 0,1,2,3 --eval-seqs 4,5,6,7
统计口径与主战役一致：题目 cluster（task:seq）内先平均，任务等权；bootstrap 在任务内对 cluster 重采样 2000 次，seed 202609102。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)
EPS = (0.01, 0.03)
TASKS = ("fwe", "niah", "vt", "lb_hotpotqa", "lb_2wikimqa")


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx, ry = x[ok].argsort().argsort(), y[ok].argsort().argsort()
    return float(np.corrcoef(rx, ry)[0, 1])


def table(title, header, lines):
    out = [f"\n### {title}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def load(root):
    rows = []
    for path in glob.glob(os.path.join(root, "*", "summary.jsonl")):
        with open(path) as f:
            rows.extend(json.loads(line) for line in f)
    return rows


def cluster_task_mean(values_by_cluster):
    """values_by_cluster: {cluster: value}；任务内 cluster 等权，再任务等权。"""
    tasks = defaultdict(list)
    for c, v in values_by_cluster.items():
        tasks[c.split(":")[0]].append(v)
    return float(np.mean([np.mean(v) for v in tasks.values()]))


def cluster_bootstrap(values_by_cluster, reps=2000, seed=202609102):
    tasks = defaultdict(list)
    for c, v in sorted(values_by_cluster.items()):
        tasks[c.split(":")[0]].append(float(v))
    rng = np.random.default_rng(seed)
    samples = []
    for task, data in sorted(tasks.items()):
        data = np.asarray(data)
        idx = rng.integers(0, len(data), size=(reps, len(data)))
        samples.append(data[idx].mean(axis=1))
    s = np.mean(samples, axis=0)
    est = float(np.mean([np.mean(d) for d in tasks.values()]))
    degenerate = any(len(d) < 2 for d in tasks.values())
    return dict(estimate=est, ci95=None if degenerate else np.quantile(s, [.025, .975]).tolist(), clusters=len(values_by_cluster))


def paired_cluster_stat(rows, key_a, key_b, field="err_mean"):
    """每 cluster 内对窗口取 (a−b) 的平均，再任务等权 + bootstrap。"""
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append(r[field][key_a] - r[field][key_b])
    return cluster_bootstrap({c: np.mean(v) for c, v in per.items()})


def level_cluster_stat(rows, key, field="err_mean"):
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append(r[field][key])
    return cluster_bootstrap({c: np.mean(v) for c, v in per.items()})


def features(r, frac):
    tag = f"f{frac:.6f}"
    s, vm, vx = r["scalars"], r["vec_mean"], r["vec_max"]
    return dict(log_n=np.log(s["history"]), log_ess=np.log(s["ess"]), entropy=s["anchor_entropy"],
                log_tail=np.log(max(s[f"{tag}.tail_mass"], 1e-9)), disp=s[f"{tag}.rem_value_dispersion"],
                amp_gauss_mean=vm[f"{tag}.amp_gauss"], amp_gauss_max=vx[f"{tag}.amp_gauss"],
                amp_lin_mean=vm[f"{tag}.amp_lin"], amp_lin_max=vx[f"{tag}.amp_lin"],
                amp_hat_mean=vm[f"{tag}.amp_hat"], amp_hat_max=vx[f"{tag}.amp_hat"],
                qnorm_mean=vm["query_whitened_norm"], qnorm_max=vx["query_whitened_norm"],
                log_frac=np.log(frac))


FEATURE_SETS = {
    "ess_only": ["log_ess", "log_frac"],
    "tail_only": ["log_tail", "log_frac"],
    "tail_amp_gauss": ["log_tail", "amp_gauss_mean", "amp_gauss_max", "log_frac"],
    "tail_amp_disp": ["log_tail", "amp_gauss_mean", "amp_gauss_max", "disp", "log_frac"],
    "all_cheap": ["log_n", "log_ess", "entropy", "log_tail", "disp", "amp_gauss_mean", "amp_gauss_max", "amp_lin_mean", "amp_lin_max", "qnorm_mean", "qnorm_max", "log_frac"],
    "all_cheap_plus_hat": ["log_n", "log_ess", "entropy", "log_tail", "disp", "amp_gauss_mean", "amp_gauss_max", "amp_lin_mean", "amp_lin_max", "amp_hat_mean", "amp_hat_max", "qnorm_mean", "qnorm_max", "log_frac"],
}


def ridge_fit(x, y, lam=1.0):
    mean, sd = x.mean(0), x.std(0)
    sd[sd < 1e-12] = 1
    xs = np.column_stack((np.ones(len(x)), (x - mean) / sd))
    reg = lam * np.eye(xs.shape[1])
    reg[0, 0] = 0
    coef = np.linalg.solve(xs.T @ xs + reg, xs.T @ y)
    return dict(mean=mean.tolist(), sd=sd.tolist(), coef=coef.tolist())


def ridge_predict(model, x):
    xs = np.column_stack((np.ones(len(x)), (x - np.asarray(model["mean"])) / np.asarray(model["sd"])))
    return xs @ np.asarray(model["coef"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--test-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fit-seqs", default="0,1")
    ap.add_argument("--eval-seqs", default="2,3")
    ap.add_argument("--approx", default="anchor_only")
    args = ap.parse_args()
    rows = load(args.root) + (load(args.test_root) if args.test_root else [])
    fit_seqs = {int(s) for s in args.fit_seqs.split(",")}
    eval_seqs = {int(s) for s in args.eval_seqs.split(",")}
    models = sorted({r["model"] for r in rows})
    report, md = {"windows": len(rows), "fit_seqs": sorted(fit_seqs), "eval_seqs": sorted(eval_seqs)}, [f"窗口数 {len(rows)}；fit {sorted(fit_seqs)}，eval {sorted(eval_seqs)}"]
    ev_rows = [r for r in rows if r["seq_index"] in eval_seqs]

    # T1 eval 上的候选误差（cluster/任务等权 + bootstrap 区间）
    t1 = []
    keys = ["anchor_only.r0", "random.r8.exactexp", "global.r8.exactexp", "local.r8.exactexp", "local.r8.exactexp.restricted_f128", "local.r8.p2"]
    keys += [f"gate.anchor_mass.f{f:.6f}.{a}" for f in (1 / 128, 1 / 16) for a in ("drop", "anchor_only", "local8_p2", "local8_exactexp")]
    keys += [f"gate.query_own_topk.f{f:.6f}.drop" for f in (1 / 128, 1 / 16)]
    for m in models:
        rs = [r for r in ev_rows if r["model"] == m]
        for key in keys:
            st = level_cluster_stat(rs, key)
            le = level_cluster_stat(rs, key, "err_le03")
            t1.append([m, key, f"{st['estimate']:.4f}", f"[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}]" if st["ci95"] else "-", f"{le['estimate']:.3f}"])
    report["levels"] = t1
    md.append(table("T1 eval 候选误差：任务等权 cluster 均值 [95% cluster bootstrap]，行≤3% 比例", ["model", "candidate", "mean", "ci95", "le3%"], t1))

    # T2 预注册的配对比较
    t2 = []
    pairs = [("gate.anchor_mass.f0.007812.anchor_only", "gate.anchor_mass.f0.007812.drop", "1/128：零阶摘要 vs 丢弃"),
             ("gate.anchor_mass.f0.062500.anchor_only", "gate.anchor_mass.f0.062500.drop", "1/16：零阶摘要 vs 丢弃"),
             ("gate.anchor_mass.f0.007812.anchor_only", "local.r8.p2", "1/128 门控+摘要 vs 主战役 local r8 P₂"),
             ("gate.anchor_mass.f0.007812.anchor_only", "gate.query_own_topk.f0.007812.drop", "1/128 门控+摘要 vs 逐query top-k 丢弃"),
             ("local.r8.exactexp.restricted_f128", "local.r8.exactexp", "受限基 vs 全历史 local 基（精确指数）"),
             ("local.r8.exactexp.restricted_f128", "global.r8.exactexp", "受限基 vs global 基（精确指数）"),
             ("local.r8.exactexp", "global.r8.exactexp", "local vs global（精确指数）")]
    for m in models + ["joint"]:
        rs = ev_rows if m == "joint" else [r for r in ev_rows if r["model"] == m]
        for a, b, label in pairs:
            if m == "joint":
                per = defaultdict(lambda: defaultdict(list))
                for r in rs:
                    per[r["cluster"]][r["model"]].append(r["err_mean"][a] - r["err_mean"][b])
                st = cluster_bootstrap({c: np.mean([np.mean(v) for v in d.values()]) for c, d in per.items()})
            else:
                st = paired_cluster_stat(rs, a, b)
            t2.append([m, label, f"{st['estimate']:.4f}", f"[{st['ci95'][0]:.4f},{st['ci95'][1]:.4f}]" if st["ci95"] else "-"])
    report["paired"] = t2
    md.append(table("T2 配对差（a−b，负值为 a 更好）", ["model", "comparison", "estimate", "ci95"], t2))

    # T3 机制相关（eval）
    t3 = []
    for m in models:
        rs = [r for r in ev_rows if r["model"] == m]
        l8 = np.asarray([r["err_mean"]["local.r8.exactexp"] for r in rs])
        g = np.asarray([r["err_mean"]["gate.anchor_mass.f0.015625.anchor_only"] for r in rs])
        ess = np.asarray([r["scalars"]["ess"] for r in rs])
        line = [m, f"{spearman(l8, g):.3f}", f"{spearman(np.log(ess), l8):.3f}", f"{spearman(np.log(ess), g):.3f}"]
        for frac in (1 / 128, 1 / 16):
            tag = f"f{frac:.6f}"
            at = np.asarray([r["vec_mean"][f"{tag}.amp_true"] for r in rs])
            ag = np.asarray([r["vec_mean"][f"{tag}.amp_gauss"] for r in rs])
            al = np.asarray([r["vec_mean"][f"{tag}.amp_lin"] for r in rs])
            ah = np.asarray([r["vec_mean"][f"{tag}.amp_hat"] for r in rs])
            tail = np.asarray([r["scalars"][f"{tag}.tail_mass"] for r in rs])
            e = np.asarray([r["err_mean"][f"gate.anchor_mass.{tag}.{args.approx}"] for r in rs])
            line += [f"{spearman(at, ag):.3f}", f"{spearman(at, al):.3f}", f"{spearman(at, ah):.3f}",
                     f"{spearman(np.log(tail), e):.3f}", f"{spearman(np.log(tail) + at, e):.3f}", f"{spearman(np.log(tail) + ag, e):.3f}"]
        t3.append(line)
    report["mechanism"] = t3
    md.append(table("T3 机制相关（eval）：ρ(local8, gate1/64) ρ(logESS,local8) ρ(logESS,gate)；对 m=1/128 与 1/16：ρ(amp_true,amp_gauss) ρ(amp_true,amp_lin) ρ(amp_true,amp_hat[r8投影]) ρ(log tail,err) ρ(log tail+amp_true,err) ρ(log tail+amp_gauss,err)",
                    ["model", "l8~gate", "ESS~l8", "ESS~gate", "g128", "lin128", "hat128", "t128", "t+at128", "t+ag128", "g16", "lin16", "hat16", "t16", "t+at16", "t+ag16"], t3))

    # T4 预算预测器：fit 在 fit_seqs，eval 在 eval_seqs；目标 log(err+1e-4)，行 = 窗口×frac
    t4 = []
    preds_store = {}
    for m in models:
        fit_rows = [r for r in rows if r["model"] == m and r["seq_index"] in fit_seqs]
        eval_rows = [r for r in rows if r["model"] == m and r["seq_index"] in eval_seqs]
        for fs_name, fs in FEATURE_SETS.items():
            xf = np.asarray([[features(r, f)[k] for k in fs] for r in fit_rows for f in FRACS])
            yf = np.asarray([np.log(r["err_mean"][f"gate.anchor_mass.f{f:.6f}.{args.approx}"] + 1e-4) for r in fit_rows for f in FRACS])
            model = ridge_fit(xf, yf)
            resid = yf - ridge_predict(model, xf)
            margin = float(np.quantile(resid, 0.9))
            xe = np.asarray([[features(r, f)[k] for k in fs] for r in eval_rows for f in FRACS])
            ye = np.asarray([np.log(r["err_mean"][f"gate.anchor_mass.f{f:.6f}.{args.approx}"] + 1e-4) for r in eval_rows for f in FRACS])
            pe = ridge_predict(model, xe)
            r2 = 1 - np.sum((ye - pe) ** 2) / np.sum((ye - ye.mean()) ** 2)
            absl = float(np.mean(np.abs(ye - pe)))
            pe_m = pe.reshape(len(eval_rows), len(FRACS))
            ye_m = ye.reshape(len(eval_rows), len(FRACS))
            preds_store[(m, fs_name)] = dict(model=model, margin=margin)
            line = [m, fs_name, f"{r2:.3f}", f"{absl:.3f}"]
            for eps in EPS:
                target = np.log(eps + 1e-4)
                chosen, ok, used = [], [], []
                for i in range(len(eval_rows)):
                    sel = None
                    for j, f in enumerate(FRACS):
                        if pe_m[i, j] + margin <= target:
                            sel = j
                            break
                    if sel is None:
                        chosen.append(1.0); ok.append(True); used.append(1.0)
                    else:
                        chosen.append(FRACS[sel]); ok.append(ye_m[i, sel] <= target); used.append(FRACS[sel])
                # oracle 最小比例
                oracle = []
                for i in range(len(eval_rows)):
                    o = 1.0
                    for j, f in enumerate(FRACS):
                        if ye_m[i, j] <= target:
                            o = f
                            break
                    oracle.append(o)
                chosen, oracle = np.asarray(chosen), np.asarray(oracle)
                line += [f"{np.mean(chosen):.4f}", f"{(chosen == 1).mean():.3f}", f"{np.mean(ok):.3f}", f"{np.mean(oracle):.4f}", f"{(oracle == 1).mean():.3f}"]
            t4.append(line)
    report["budget_predictor"] = t4
    md.append(table("T4 预算预测器（ridge，目标 log(err+1e-4)，margin=fit 残差 90% 分位）：eval R² / 平均绝对 log 误差；对 ε=1%,3%：平均精算比例 / 回退 dense / 达标率 / oracle 平均比例 / oracle dense",
                    ["model", "features", "R2", "absL", "frac@1%", "dense@1%", "ok@1%", "orc@1%", "orcd@1%", "frac@3%", "dense@3%", "ok@3%", "orc@3%", "orcd@3%"], t4))
    report["predictor_models"] = {f"{m}.{fs}": v for (m, fs), v in preds_store.items()}

    with open(args.out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
