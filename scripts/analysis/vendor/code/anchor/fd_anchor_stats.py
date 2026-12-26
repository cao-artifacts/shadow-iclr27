"""汇总端到端结果：按臂给出每任务分数、任务等权总分、相对 exact 的配对差与 bootstrap 区间。

主指标同 code/fulldepth.PRIMARY：niah/vt/fwe 用 correct 均值，lb_* 用 partial（F1）均值。
任务等权总分 = 五个任务分数的算术平均。配对差 = 同一 seq_id 上（臂 − exact），
2000 次 bootstrap 按题目重采样（每个任务内独立重采样），取 95% 百分位区间，seed 20260726。

天花板行来自旧的 oracle-top-k 结果（*.0.03.json / *.exact.json），只读 correct/partial/cost_frac。
那是每 query 用全量 dense 打分挑 key 的在线 oracle，不含选择成本，不能与本文表示同口径比成本，
只作为"同一装置上误差受控稀疏能做到多少"的参照。

输出：Markdown 表 + 一张 PNG（横轴 cost_frac、纵轴任务等权总分，exact 画成水平线）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

BOOT_SEED = 20260726
B_BOOT = 2000
ALPHA = 0.05
PRIMARY = {"niah": "correct", "vt": "correct", "fwe": "correct",
           "lb_hotpotqa": "partial", "lb_2wikimqa": "partial"}
TASK_ORDER = ["niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"]
ORACLE_DEFAULT = ("results/runpod_20260908/full_recovery/pods/m0yhkkqf8y3o49/snapshots/"
                  "d2e324da19464c37a5f26ac09e5d3e99/data/full/exp/fd/{run}")


def metric(row):
    """把一条结果折成主指标标量。"""
    key = PRIMARY.get(row["workload"])
    if key is None:
        raise ValueError(f"未知任务 {row['workload']}")
    return float(row[key])


def load_results(run_dir):
    """-> arm -> seq_id -> dict(workload, score, cost_frac, fallback_frac)。"""
    data = {}
    meta = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        if "arm" not in row or "workload" not in row:
            continue
        arm = row["arm"]
        data.setdefault(arm, {})[row["seq_id"]] = dict(
            workload=row["workload"], score=metric(row),
            cost_frac=float(row.get("cost_frac", 1.0)),
            fallback_frac=float(row.get("fallback_frac", 1.0)),
            eps_del_max=row.get("eps_del_max"),
            eps_del_mean=row.get("eps_del_mean"),
            rel_q=row.get("rel_question_mean"))
        meta.setdefault(arm, dict(selector=row.get("selector"), level=row.get("level"),
                                  remainder=row.get("remainder"),
                                  stub=bool(row.get("gate_stub", False))))
    return data, meta


def load_oracle(oracle_dir, arms=("0.03", "exact")):
    """旧 oracle-top-k 结果：文件名 <seq_id>.<arm>.json。"""
    out = {}
    for arm in arms:
        rows = {}
        for path in sorted(glob.glob(os.path.join(oracle_dir, f"*.{arm}.json"))):
            name = os.path.basename(path)
            seq_id = name[: -len(f".{arm}.json")]
            with open(path, encoding="utf-8") as f:
                row = json.load(f)
            if row.get("arm") != arm:
                continue
            rows[seq_id] = dict(workload=row["workload"], score=metric(row),
                                cost_frac=float(row.get("cost_frac", 1.0)),
                                fallback_frac=float(row.get("fallback_frac", 1.0)))
        if rows:
            out["oracle_" + arm] = rows
    return out


def by_task(rows):
    tasks = {}
    for seq_id, row in rows.items():
        tasks.setdefault(row["workload"], {})[seq_id] = row["score"]
    return tasks


def summarize(rows):
    """每任务均值 + 任务等权总分 + 平均成本。"""
    tasks = by_task(rows)
    per_task = {t: float(np.mean(list(v.values()))) for t, v in tasks.items()}
    total = float(np.mean([per_task[t] for t in sorted(per_task)])) if per_task else float("nan")
    return dict(per_task=per_task, n_task={t: len(v) for t, v in tasks.items()},
                total=total, n=len(rows),
                cost_frac=float(np.mean([r["cost_frac"] for r in rows.values()])),
                fallback_frac=float(np.mean([r["fallback_frac"] for r in rows.values()])),
                rel_all=(float(np.mean([r["eps_del_mean"] for r in rows.values() if r.get("eps_del_mean") is not None]))
                         if any(r.get("eps_del_mean") is not None for r in rows.values()) else None),
                rel_q=(float(np.mean([r["rel_q"] for r in rows.values() if r.get("rel_q") is not None]))
                       if any(r.get("rel_q") is not None for r in rows.values()) else None))


def paired_bootstrap(arm_rows, exact_rows, b=B_BOOT, seed=BOOT_SEED, alpha=ALPHA):
    """任务等权总分的配对差与百分位区间；每个任务内按题目重采样。"""
    a_tasks, e_tasks = by_task(arm_rows), by_task(exact_rows)
    tasks = sorted(set(a_tasks) & set(e_tasks))
    diffs, boots = [], []
    rng = np.random.default_rng(seed)
    for task in tasks:
        ids = sorted(set(a_tasks[task]) & set(e_tasks[task]))
        if not ids:
            continue
        d = np.array([a_tasks[task][i] - e_tasks[task][i] for i in ids], dtype=float)
        diffs.append(d.mean())
        idx = rng.integers(0, len(d), size=(b, len(d)))
        boots.append(d[idx].mean(axis=1))
    if not diffs:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), n_pairs=0)
    total_boot = np.mean(np.stack(boots, axis=0), axis=0)
    lo, hi = np.percentile(total_boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    n_pairs = sum(len(set(a_tasks[t]) & set(e_tasks[t])) for t in tasks)
    return dict(diff=float(np.mean(diffs)), lo=float(lo), hi=float(hi), n_pairs=int(n_pairs))


def arm_sort_key(arm):
    order = {"exact": 0, "oracle_exact": 90, "oracle_0.03": 91}
    return (order.get(arm, 50), arm)


def build_table(data, meta, exact_arm="exact"):
    exact_rows = data.get(exact_arm, {})
    table = []
    for arm in sorted(data, key=arm_sort_key):
        s = summarize(data[arm])
        info = meta.get(arm, {})
        row = dict(arm=arm, selector=info.get("selector"), level=info.get("level"),
                   remainder=info.get("remainder"), stub=info.get("stub", False), **s)
        if exact_rows and arm != exact_arm:
            row.update(paired_bootstrap(data[arm], exact_rows))
        table.append(row)
    return table


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x:.{nd}f}"


def render_markdown(table, run, oracle_dir=None):
    tasks = TASK_ORDER
    head = ["arm", "n"] + tasks + ["total", "Δ vs exact", "95% CI", "cost_frac", "fallback", "rel_all", "rel_q"]
    lines = [f"# 端到端 anchor 门控结果：{run}", "",
             "主指标：niah/vt/fwe = correct 均值；lb_* = partial（F1）均值；total = 五任务等权平均。",
             f"Δ 为同题配对差，区间为 {B_BOOT} 次按题目重采样的 95% 百分位（seed {BOOT_SEED}）。",
             "cost_frac 只统计表示保留的因果键对，不含选择/排序成本，不是实测加速比。",
             "rel_all = 各层各头逐行相对 L2 误差均值（对 bf16 SDPA 参照）；rel_q = 只取问题行（合成任务 question_start 起，LongBench 末 48 token）。", ""]
    if oracle_dir:
        lines += [f"oracle_* 行来自旧的 oracle-top-k 结果（{oracle_dir}），"
                  "其选择需要全量 dense 打分，成本列不与本表其余行同口径。", ""]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "---|" * len(head))
    for row in table:
        cells = [row["arm"] + (" (stub!)" if row.get("stub") else ""), str(row["n"])]
        cells += [_fmt(row["per_task"].get(t)) for t in tasks]
        cells.append(_fmt(row["total"]))
        cells.append(_fmt(row.get("diff")) if "diff" in row else "-")
        cells.append(f"[{_fmt(row['lo'])}, {_fmt(row['hi'])}]" if "lo" in row else "-")
        cells.append(_fmt(row["cost_frac"], 4))
        cells.append(_fmt(row["fallback_frac"]))
        cells.append(_fmt(row.get("rel_all")) if row.get("rel_all") is not None else "-")
        cells.append(_fmt(row.get("rel_q")) if row.get("rel_q") is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_png(table, path, run, exact_arm="exact"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=160)
    exact_total = next((r["total"] for r in table if r["arm"] == exact_arm), None)
    if exact_total is not None:
        ax.axhline(exact_total, color="0.35", lw=1.2, ls="--", label=f"exact = {exact_total:.3f}")
    groups = {"pred": ("tab:blue", "o"), "fixed": ("tab:orange", "s"),
              "tail": ("tab:green", "^"), "oracle": ("tab:red", "*"), "other": ("0.5", "x")}
    seen = set()
    for row in table:
        if row["arm"] == exact_arm:
            continue
        if row["arm"].startswith("oracle"):
            key = "oracle"
        else:
            key = row.get("selector") if row.get("selector") in groups else "other"
        color, marker = groups[key]
        ax.scatter(row["cost_frac"], row["total"], c=color, marker=marker,
                   s=110 if key == "oracle" else 45,
                   label=key if key not in seen else None, zorder=3)
        seen.add(key)
        ax.annotate(row["arm"].replace("fixed_", "").replace("tail_", "t").replace("pred_eps", "ε"),
                    (row["cost_frac"], row["total"]), textcoords="offset points",
                    xytext=(4, 4), fontsize=6.5, color="0.25")
    ax.set_xscale("log")
    ax.set_xlabel("cost_frac  (kept causal pairs / dense; selection cost excluded)")
    ax.set_ylabel("task-equal-weight score")
    ax.set_title(run)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="端到端结果汇总")
    ap.add_argument("--out", required=True, help="结果根目录（含 <run>/）或直接是 run 目录")
    ap.add_argument("--run", required=True)
    ap.add_argument("--oracle", help=f"旧 oracle 结果目录，默认 <repo>/{ORACLE_DEFAULT}")
    ap.add_argument("--repo", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "..", ".."))
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--md", help="Markdown 输出路径，默认 <run 目录>/summary.md")
    ap.add_argument("--png", help="PNG 输出路径，默认 <run 目录>/summary.png")
    ap.add_argument("--json", help="额外写一份汇总 JSON")
    args = ap.parse_args(argv)

    run_dir = os.path.join(args.out, args.run)
    if not os.path.isdir(run_dir):      # --out 也可以直接就是 run 目录
        run_dir = args.out
    data, meta = load_results(run_dir)
    if not data:
        raise SystemExit(f"{run_dir} 里没有结果 JSON")
    oracle_dir = None
    if not args.no_oracle:
        oracle_dir = args.oracle or os.path.abspath(
            os.path.join(args.repo, ORACLE_DEFAULT.format(run=args.run)))
        if os.path.isdir(oracle_dir):
            data.update(load_oracle(oracle_dir))
        else:
            print(f"[stats] 找不到 oracle 目录，跳过天花板行：{oracle_dir}")
            oracle_dir = None
    table = build_table(data, meta)
    md = render_markdown(table, args.run, oracle_dir)
    md_path = args.md or os.path.join(run_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    png_path = args.png or os.path.join(run_dir, "summary.png")
    try:
        render_png(table, png_path, args.run)
    except Exception as exc:
        print(f"[stats] 画图失败（表已写出）：{type(exc).__name__}: {exc}")
        png_path = None
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=1, ensure_ascii=False)
    print(md)
    print(f"[stats] 表 -> {md_path}" + (f"；图 -> {png_path}" if png_path else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
