"""汇总 B2 机制检验。"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

FRACS = (1 / 128, 1 / 64, 1 / 16)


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
    report, md = {"windows": len(rows)}, [f"窗口数：{len(rows)}"]

    # T1 受限基 vs 全基 vs global；前 8 方向能量来自前 m 个 key 的比例
    t1 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        line = [m, f"{np.mean([r['err_mean']['local8_full'] for r in rs]):.4f}/{np.median([r['err_median']['local8_full'] for r in rs]):.4f}",
                f"{np.mean([r['err_mean']['global8'] for r in rs]):.4f}/{np.median([r['err_median']['global8'] for r in rs]):.4f}",
                f"{np.mean([r['err_mean']['anchor_only'] for r in rs]):.4f}"]
        for frac in FRACS:
            tag = f"f{frac:.6f}"
            line.append(f"{np.mean([r['err_mean'][f'{tag}.local8_restricted'] for r in rs]):.4f}/{np.median([r['err_median'][f'{tag}.local8_restricted'] for r in rs]):.4f}")
        for frac in FRACS:
            tag = f"f{frac:.6f}"
            line.append(f"{np.median([r['scalars'][f'{tag}.top8_energy_from_topm'] for r in rs]):.3f}")
        t1.append(line)
    md.append(table("T1 local r=8 精确指数：全基 / global / anchor_only；只用前 m 个 key 的受限基（1/128,1/64,1/16）；前 8 方向能量来自前 m 个 key 的比例中位",
                    ["model", "local8 full", "global8", "anchor_only", "restr 1/128", "restr 1/64", "restr 1/16", "E 1/128", "E 1/64", "E 1/16"], t1))
    report["restricted_basis"] = t1

    # T2 余项误差拆分
    t2 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for frac in FRACS:
            tag = f"f{frac:.6f}"
            t2.append([m, f"1/{int(round(1/frac))}",
                       f"{np.mean([r['err_mean'][f'{tag}.gate_drop'] for r in rs]):.4f}",
                       f"{np.mean([r['err_mean'][f'{tag}.gate_anchor_only'] for r in rs]):.4f}",
                       f"{np.mean([r['err_mean'][f'{tag}.cf_true_mass_anchor_mean'] for r in rs]):.4f}",
                       f"{np.mean([r['err_mean'][f'{tag}.cf_anchor_mass_true_mean'] for r in rs]):.4f}",
                       f"{np.median([r['vec_mean'][f'{tag}.p_out_true'] for r in rs]):.3f}",
                       f"{np.median([r['vec_mean'][f'{tag}.p_out_hat'] for r in rs]):.3f}",
                       f"{np.median([r['vec_mean'][f'{tag}.mean_gap_norm'] for r in rs]):.3f}"])
    md.append(table("T2 余项拆分（mean 误差）：丢弃 / anchor 零阶摘要 / 真实质量+anchor均值 / anchor质量+真实均值；余项真实质量、anchor 估计质量、余项均值差/Vmax 的中位",
                    ["model", "m", "drop", "anchor_only", "true mass+anchor mean", "anchor mass+true mean", "p_out true", "p_out hat", "|mu gap|"], t2))
    report["remainder_split"] = t2

    # T3 尾部放大与预测：log_amplification 分布；outside_share_true vs anchor_tail_mass
    t3 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        for frac in FRACS:
            tag = f"f{frac:.6f}"
            amp_mean = np.asarray([r["vec_mean"][f"{tag}.log_amplification"] for r in rs])
            amp_max = np.asarray([r["vec_max"][f"{tag}.log_amplification"] for r in rs])
            tail = np.asarray([r["scalars"][f"{tag}.anchor_tail_mass"] for r in rs])
            share = np.asarray([r["vec_mean"][f"{tag}.outside_share_true"] for r in rs])
            err_ao = np.asarray([r["err_mean"][f"{tag}.gate_anchor_only"] for r in rs])
            t3.append([m, f"1/{int(round(1/frac))}", f"{np.median(amp_mean):.3f}", f"{np.quantile(amp_mean, .9):.3f}", f"{np.median(amp_max):.3f}",
                       f"{np.median(tail):.3f}", f"{np.median(share):.3f}", f"{spearman(tail, share):.3f}", f"{spearman(tail, err_ao):.3f}",
                       f"{spearman(share, err_ao):.3f}", f"{spearman(np.log(tail + 1e-9) + amp_mean, np.log(err_ao + 1e-9)):.3f}"])
    md.append(table("T3 尾部放大：块内 log 放大均值中位/90%、块内最大值中位；anchor 尾质量中位；真实 H 外份额中位；ρ(尾,份额) ρ(尾,误差) ρ(份额,误差) ρ(log尾+放大,log误差)",
                    ["model", "m", "amp med", "amp p90", "ampmax med", "tail", "share", "rho(t,s)", "rho(t,e)", "rho(s,e)", "rho(t·amp,e)"], t3))
    report["tail_amplification"] = t3

    # T4 逐窗口配对：local8_full vs gate 1/64 anchor_only
    t4 = []
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        a = np.asarray([r["err_mean"]["local8_full"] for r in rs])
        b = np.asarray([r["err_mean"]["f0.015625.gate_anchor_only"] for r in rs])
        c = np.asarray([r["scalars"]["ess"] for r in rs])
        t4.append([m, f"{spearman(a, b):.3f}", f"{spearman(np.log(c), a):.3f}", f"{spearman(np.log(c), b):.3f}", f"{np.mean(b < a):.3f}"])
    md.append(table("T4 逐窗口配对：ρ(local8 exact, gate1/64+anchor_only) / ρ(log ESS, local8) / ρ(log ESS, gate) / gate 优于 local8 的窗口比例", ["model", "rho(l8,gate)", "rho(ESS,l8)", "rho(ESS,gate)", "gate<l8"], t4))
    report["pairing"] = t4

    with open(args.out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
