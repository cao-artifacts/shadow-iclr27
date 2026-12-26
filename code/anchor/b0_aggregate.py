"""汇总 B0 扫描：方向结果、门控混合的误差–精算数曲线、所需精算数的可预测性。

用法：python b0_aggregate.py --root <b0 结果根目录，含 llama/ qwen/> --out aggregate.json
输出 JSON 与 Markdown 表（stdout）。误差口径与主战役一致：||近似−dense||/Vmax。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

EPS = (0.01, 0.03)
FRACS = (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def load_rows(root):
    rows = []
    for path in glob.glob(os.path.join(root, "*", "summary_shard*.jsonl")):
        with open(path) as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-npz", action="store_true", help="读取逐窗口 npz 取 outside_mass 与逐行分位数")
    args = ap.parse_args()
    rows = load_rows(args.root)
    models = sorted({r["model"] for r in rows})
    report = {"windows": len(rows), "per_model_windows": {m: sum(r["model"] == m for r in rows) for m in models}}
    md = [f"窗口数：{len(rows)}（{report['per_model_windows']}）"]

    # T1 方向结果
    t1 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for basis in ("local", "global", "random"):
            for r_ in (1, 2, 4, 8, 16):
                for impl in ("exactexp", "p2", "p4"):
                    key = f"{basis}.r{r_}.{impl}"
                    if key not in rs[0]["err_mean"]:
                        continue
                    mean = np.mean([r["err_mean"][key] for r in rs])
                    med = np.median([r["err_median"][key] for r in rs])
                    le = np.mean([r["err_le03"][key] for r in rs])
                    t1.append([m, basis, r_, impl, f"{mean:.4f}", f"{med:.4f}", f"{le:.3f}"])
        key = "anchor_only.r0"
        t1.append([m, "anchor_only", 0, "-", f"{np.mean([r['err_mean'][key] for r in rs]):.4f}",
                   f"{np.median([r['err_median'][key] for r in rs]):.4f}", f"{np.mean([r['err_le03'][key] for r in rs]):.3f}"])
    report["direction_table"] = t1
    md.append(table("T1 方向结果（窗口均值的平均 / 窗口中位数的中位 / 行≤3% 比例）", ["model", "basis", "r", "impl", "mean", "median", "le3%"], t1))

    # T2 门控曲线
    t2 = []
    gate_keys = sorted({k for k in rows[0]["err_mean"] if k.startswith("gate.")})
    rules = sorted({k.split(".")[1] for k in gate_keys})
    approxs = sorted({k.rsplit(".", 1)[1] for k in gate_keys})
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for rule in rules:
            for approx in approxs:
                line = [m, rule, approx]
                for frac in FRACS:
                    key = f"gate.{rule}.f{frac:.6f}.{approx}"
                    line.append(f"{np.mean([r['err_mean'][key] for r in rs]):.4f}/{np.mean([r['err_le03'][key] for r in rs]):.2f}")
                t2.append(line)
    report["gate_table"] = t2
    md.append(table("T2 门控混合：mean 误差/行≤3% 比例，列为精算比例 1/128…1/4", ["model", "rule", "approx"] + [f"1/{int(round(1/f))}" for f in FRACS], t2))

    # T3 所需精算比例（窗口均值误差 ≤ ε 的最小比例）及其可预测性
    t3, needed = [], defaultdict(list)
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for approx in ("drop", "anchor_only", "local8_p2"):
            for eps in EPS:
                fr = []
                for r in rs:
                    need = None
                    for frac in FRACS:
                        if r["err_mean"][f"gate.anchor_mass.f{frac:.6f}.{approx}"] <= eps:
                            need = frac
                            break
                    fr.append(need if need is not None else 1.0)
                    needed[(m, approx, eps)].append((need if need is not None else 1.0, r))
                fr = np.asarray(fr)
                hist = {f"1/{int(round(1/f))}": int((fr == f).sum()) for f in FRACS}
                hist["dense"] = int((fr == 1.0).sum())
                ess = np.asarray([r["scalars"]["ess"] for r in rs])
                nh = np.asarray([r["scalars"]["history"] for r in rs])
                ent = np.asarray([r["scalars"]["anchor_entropy"] for r in rs])
                m_needed = fr * nh
                t3.append([m, approx, eps, f"{np.median(fr):.5f}", f"{(fr < 1).mean():.3f}", json.dumps(hist),
                           f"{spearman(np.log(m_needed), np.log(ess)):.3f}", f"{spearman(np.log(m_needed), ent):.3f}",
                           f"{spearman(np.log(m_needed), np.log(nh)):.3f}"])
    report["needed_table"] = t3
    md.append(table("T3 anchor_mass 门控下达到 ε 所需最小精算比例（窗口均值）：中位比例 / 可达比例 / 直方图 / 与 log ESS、anchor 熵、log N 的 Spearman",
                    ["model", "approx", "eps", "median frac", "reachable", "hist", "rho(logm,logESS)", "rho(logm,H)", "rho(logm,logN)"], t3))

    # T4 层剖面（anchor_mass 1/64 + anchor_only vs local r8 exactexp vs local r8 p2）
    t4 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        layers = sorted({r["layer"] for r in rs})
        for L in layers:
            rl = [r for r in rs if r["layer"] == L]
            t4.append([m, L, f"{np.median([r['err_median']['local.r8.exactexp'] for r in rl]):.4f}",
                       f"{np.median([r['err_median']['local.r8.p2'] for r in rl]):.4f}",
                       f"{np.median([r['err_median']['gate.anchor_mass.f0.015625.anchor_only'] for r in rl]):.4f}",
                       f"{np.median([r['err_median']['gate.anchor_mass.f0.015625.drop'] for r in rl]):.4f}",
                       f"{np.median([r['scalars']['ess'] for r in rl]):.1f}"])
    report["layer_table"] = t4
    md.append(table("T4 层剖面（中位数）：local r8 exactexp / local r8 p2 / anchor_mass 1/64+anchor_only / 1/64+drop / ESS", ["model", "layer", "loc8 exact", "loc8 p2", "gate1/64+anchor", "gate1/64+drop", "ESS"], t4))

    # T5 窗口位置与任务
    t5 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for w in ("quarter", "late"):
            for task in sorted({r["task"] for r in rs}):
                rl = [r for r in rs if r["window"] == w and r["task"] == task]
                if not rl:
                    continue
                t5.append([m, w, task, f"{np.median([r['err_median']['local.r8.exactexp'] for r in rl]):.4f}",
                           f"{np.median([r['err_median']['gate.anchor_mass.f0.007812.anchor_only'] for r in rl]):.4f}",
                           f"{np.median([r['err_median']['gate.anchor_mass.f0.015625.anchor_only'] for r in rl]):.4f}",
                           f"{np.median([r['err_median']['gate.query_own_topk.f0.015625.drop'] for r in rl]):.4f}"])
    report["task_window_table"] = t5
    md.append(table("T5 任务×窗口（中位数）：local r8 exact / anchor 1/128+anchor_only / anchor 1/64+anchor_only / 逐query自身top-k 1/64 drop", ["model", "window", "task", "loc8 exact", "a1/128", "a1/64", "own1/64 drop"], t5))

    if args.load_npz:
        om = defaultdict(list)
        for r in rows:
            path = os.path.join(args.root, r["model"], f"{r['unit']}.{r['window']}.npz")
            with np.load(path) as z:
                for frac in FRACS:
                    om[(r["model"], frac)].append(float(np.mean(z[f"vec.gate.anchor_mass.f{frac:.6f}.outside_mass"])))
        t6 = [[m] + [f"{np.median(om[(m, f)]):.4f}" for f in FRACS] for m in models]
        report["outside_mass_table"] = t6
        md.append(table("T6 anchor_mass 精算集合之外的真实 softmax 质量（窗口均值的中位）", ["model"] + [f"1/{int(round(1/f))}" for f in FRACS], t6))

    with open(args.out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
