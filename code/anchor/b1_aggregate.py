"""汇总 B1：块长、anchor 选法、精算比例下的误差；误差随离 anchor 距离的衰减；anchor top-m 与各 query 自身 top-m 的重合度；
所需精算比例与 anchor 尾质量/ESS 的关系。"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

FRACS = (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8)
LENGTHS = (32, 64, 128, 256)
ANCHORS = ("first", "prev", "prevmean")


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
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
    args = ap.parse_args()
    rows = []
    for path in glob.glob(os.path.join(args.root, "*", "summary.jsonl")):
        with open(path) as f:
            rows.extend(json.loads(line) for line in f)
    models = sorted({r["model"] for r in rows})
    report, md = {"blocks": len(rows)}, [f"块数：{len(rows)}"]

    # T1 块长 × anchor × 精算比例（anchor_only 余项）：mean 误差 / 行≤3%
    t1 = []
    for m in models:
        for L in LENGTHS:
            rs = [r for r in rows if r["model"] == m and r["length"] == L]
            if not rs:
                continue
            for an in ANCHORS:
                for approx in ("anchor_only", "drop"):
                    line = [m, L, an, approx]
                    for frac in FRACS:
                        key = f"{an}.f{frac:.6f}.{approx}"
                        line.append(f"{np.mean([r['err_mean'][key] for r in rs]):.4f}/{np.mean([r['err_le03'][key] for r in rs]):.2f}")
                    t1.append(line)
            line = [m, L, "own(per-query)", "drop"]
            for frac in FRACS:
                key = f"own.f{frac:.6f}.drop"
                line.append(f"{np.mean([r['err_mean'][key] for r in rs]):.4f}/{np.mean([r['err_le03'][key] for r in rs]):.2f}")
            t1.append(line)
    report["length_anchor_table"] = t1
    md.append(table("T1 块长×anchor×余项：mean/行≤3%，列为精算比例 1/256…1/8", ["model", "L", "anchor", "approx"] + [f"1/{int(round(1/f))}" for f in FRACS], t1))

    # T2 误差随块内位置（四等分）衰减：first anchor, 1/64, anchor_only
    t2 = []
    for m in models:
        for L in LENGTHS:
            rs = [r for r in rows if r["model"] == m and r["length"] == L]
            if not rs:
                continue
            for an in ("first", "prev"):
                key = f"{an}.f0.015625.anchor_only"
                q = np.mean([r["err_by_quarter"][key] for r in rs], axis=0)
                t2.append([m, L, an] + [f"{x:.4f}" for x in q])
    report["decay_table"] = t2
    md.append(table("T2 误差随块内位置衰减（块四等分的均值），1/64 精算 + anchor_only", ["model", "L", "anchor", "Q1", "Q2", "Q3", "Q4"], t2))

    # T3 重合度：anchor top-m 覆盖各 query 自身 top-m 的比例
    t3 = []
    for m in models:
        for L in LENGTHS:
            rs = [r for r in rows if r["model"] == m and r["length"] == L]
            if not rs:
                continue
            for an in ANCHORS:
                t3.append([m, L, an] + [f"{np.mean([r['overlap_mean'][f'{an}.f{frac:.6f}.overlap_with_own'] for r in rs]):.3f}" for frac in FRACS])
    report["overlap_table"] = t3
    md.append(table("T3 anchor top-m 与 query 自身 top-m 的平均重合比例", ["model", "L", "anchor"] + [f"1/{int(round(1/f))}" for f in FRACS], t3))

    # T4 所需精算比例的可预测性（L=32, first anchor, anchor_only, ε=3%）：与 anchor 尾质量、ESS 的关系
    t4 = []
    for m in models:
        for L in (32, 128):
            rs = [r for r in rows if r["model"] == m and r["length"] == L]
            if not rs:
                continue
            for eps in (0.01, 0.03):
                need, tail_at_need, ess, nh = [], [], [], []
                for r in rs:
                    f_need = None
                    for frac in FRACS:
                        if r["err_mean"][f"first.f{frac:.6f}.anchor_only"] <= eps:
                            f_need = frac
                            break
                    need.append(f_need if f_need else 1.0)
                    ess.append(r["scalars"]["first.ess"])
                    nh.append(r["scalars"]["history"])
                    tail_at_need.append(r["scalars"][f"first.f{f_need:.6f}.anchor_tail_mass"] if f_need else 0.0)
                need, ess, nh, tail = map(np.asarray, (need, ess, nh, tail_at_need))
                # 用 anchor 尾质量阈值规则预测：取最小 frac 使尾质量 ≤ τ；τ 取使中位精算比例匹配的值
                t4.append([m, L, eps, f"{np.median(need):.5f}", f"{(need < 1).mean():.3f}",
                           f"{spearman(np.log(need * nh), np.log(ess)):.3f}",
                           f"{np.median(tail[need < 1]):.3f}" if (need < 1).any() else "-"])
    report["predictability_table"] = t4
    md.append(table("T4 所需精算比例（first anchor + anchor_only）：中位 / 可达 / rho(log m, log ESS) / 达标时 anchor 尾质量中位", ["model", "L", "eps", "median frac", "reachable", "rho", "tail@need"], t4))

    # T5 尾质量规则：m = 最小 frac 使 anchor 尾质量 ≤ τ；在 seq 0/1 上看规则，在 seq 2/3 上评估（同一 τ 网格，不选择）
    t5 = []
    for m in models:
        for L in (32, 128):
            for an in ("first", "prev"):
                for split_name, seq_set in (("seq01", {0, 1}), ("seq23", {2, 3})):
                    rs = [r for r in rows if r["model"] == m and r["length"] == L and r["seq_index"] in seq_set]
                    if not rs:
                        continue
                    for tau in (0.02, 0.05, 0.1, 0.2):
                        chosen, errs, le3, le1 = [], [], [], []
                        for r in rs:
                            f_sel = 1.0
                            for frac in FRACS:
                                if r["scalars"][f"{an}.f{frac:.6f}.anchor_tail_mass"] <= tau:
                                    f_sel = frac
                                    break
                            chosen.append(f_sel)
                            e = r["err_mean"][f"{an}.f{f_sel:.6f}.anchor_only"] if f_sel < 1 else 0.0
                            errs.append(e)
                            le3.append(e <= 0.03)
                            le1.append(e <= 0.01)
                        chosen = np.asarray(chosen)
                        t5.append([m, L, an, split_name, tau, f"{np.mean(chosen):.4f}", f"{(chosen == 1).mean():.3f}",
                                   f"{np.mean(errs):.4f}", f"{np.mean(le3):.3f}", f"{np.mean(le1):.3f}"])
    report["tail_rule_table"] = t5
    md.append(table("T5 尾质量规则（anchor 尾质量 ≤ τ 决定 m）：平均精算比例 / 回退 dense 比例 / 平均误差 / 窗口均值≤3% / ≤1%",
                    ["model", "L", "anchor", "split", "tau", "mean frac", "dense", "mean err", "≤3%", "≤1%"], t5))

    with open(args.out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
