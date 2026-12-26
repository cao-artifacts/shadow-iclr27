"""同存储与同算术预算的配对误差分布；只读取新工作区中的既有汇总。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


MODELS = ("llama", "qwen")
MODEL_LABELS = {"llama": "Llama", "qwen": "Qwen"}
MODEL_MARKERS = {"llama": "o", "qwen": "s"}
DEFAULT_PALETTE = {"llama": "#0072B2", "qwen": "#D55E00"}


def extract(root) -> dict:
    """提取全部 112 个判定格，不纳入仅供参照的全历史局部基。"""
    root = Path(root)
    source = root / "results/round1/S75/aggregate.json"
    raw = json.loads(source.read_text())
    cells = sorted(raw["judgment"]["per_cell"])
    expected = {
        f"{selector}.{budget}.{basis}.r{rank}"
        for selector in ("a1", "a4")
        for budget in ("f0.007812", "f0.062500", "f0.250000", "m8", "m16", "m32", "m64")
        for basis in ("G", "H")
        for rank in (1, 2, 4, 8)
    }
    assert set(cells) == expected and len(cells) == 112
    out = {
        "source": str(source.relative_to(root)),
        "convention": raw["convention"],
        "judgment_rule": raw["judgment"]["rule"],
        "cells": cells,
        "n_cells_per_model": len(cells),
        "clusters": raw["clusters"],
        "windows": raw["windows"],
        "axes": {},
    }
    for axis in ("B", "MAC"):
        rows_by_model = {}
        for model in MODELS:
            rows = []
            for cell in cells:
                row = raw["matched"][f"{model}|eq{axis}.{cell}"]
                diff = row["diff"]
                estimate = float(diff["estimate"])
                lo, hi = map(float, diff["ci95"])
                assert np.isfinite([estimate, lo, hi]).all()
                assert lo <= estimate <= hi
                assert row["axis"] == axis
                rows.append({
                    "cell": cell,
                    "estimate": estimate,
                    "ci95": [lo, hi],
                    "clusters": int(diff["clusters"]),
                    "capped": float(row["capped"]),
                    "floored": float(row["floored"]),
                })
            rows_by_model[model] = rows
        # 格级获胜必须同时在两个模型上满足原有配对区间上界小于零。
        winners = [
            cell for i, cell in enumerate(cells)
            if all(rows_by_model[model][i]["ci95"][1] < 0 for model in MODELS)
        ]
        assert set(winners) == set(raw["judgment"][f"cells_winning_{axis}"])
        out["axes"][axis] = {
            "models": rows_by_model,
            "winners_both_models": winners,
            "n_winners_both_models": len(winners),
        }
    assert out["axes"]["B"]["n_winners_both_models"] == 78
    assert out["axes"]["MAC"]["n_winners_both_models"] == 0
    out["legend"] = {
        "models": [{"key": model, "label": MODEL_LABELS[model], "marker": MODEL_MARKERS[model]} for model in MODELS]
    }
    out["caption"] = (
        "Empirical CDFs of paired L2/Vmax output-error differences (low-rank tail minus "
        "a larger exact-key gate with a zero-order remainder) at matched storage (left) "
        "and matched multiply--accumulate counts (right). Negative differences favor the "
        "low-rank tail. Each model contributes all 112 design settings: two selectors, "
        "seven exact-set budgets, frozen-global or exact-set bases, and ranks 1, 2, 4, 8. "
        "The curves describe the design grid, not a sampling distribution. A setting is "
        "counted as a win only when its existing paired 95% cluster-bootstrap interval "
        "lies below zero in both models: 78/112 at matched storage and 0/112 at matched "
        "MACs. Each cell uses 20 task--sequence clusters per model, with tasks equally "
        "weighted. Horizontal ranges differ; units are identical. MAC comparisons cap "
        "the comparator at full exact history when necessary."
    )
    return out


def draw(axes, data: dict, palette: dict | None = None) -> None:
    """绘制描述性经验分布；不重算区间，也不把设计格当独立重复。"""
    assert len(axes) == 2
    palette = {**DEFAULT_PALETTE, **(palette or {})}
    for ax, axis, title in zip(axes, ("B", "MAC"), ("Equal storage", "Equal MACs")):
        section = data["axes"][axis]
        for model in MODELS:
            values = np.sort([row["estimate"] * 1000 for row in section["models"][model]])
            cdf = np.arange(1, len(values) + 1, dtype=float) / len(values)
            # 小圆/方块只提供冗余模型身份，不另代表观测子集。
            ax.step(values, cdf, where="post", color=palette[model], linewidth=1.15,
                    marker=MODEL_MARKERS[model], markersize=2.2, markevery=14,
                    markerfacecolor="white", markeredgewidth=0.65,
                    label=MODEL_LABELS[model], zorder=3)
        ax.axvline(0, color="#626262", linewidth=0.65, linestyle=(0, (2, 2)), zorder=1)
        ax.set_title(title, loc="left", pad=5)
        ax.set_ylim(-0.025, 1.04)
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlabel(r"Error difference ($\times 10^{-3}$)")
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.4, zorder=0)
        ax.text(0.98, 0.07,
                f'{section["n_winners_both_models"]}/112 wins',
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(direction="out")
    axes[0].set_xlim(-3.1, 8.3)
    axes[0].set_xticks([-3, 0, 3, 6])
    axes[1].set_xlim(-1.5, 43)
    axes[1].set_xticks([0, 10, 20, 30, 40])
    axes[0].set_ylabel("Fraction of settings")
    axes[1].tick_params(labelleft=False)
    axes[0].text(0.02, 0.07, "negative = tail better", transform=axes[0].transAxes,
                 ha="left", va="bottom", fontsize=7)
