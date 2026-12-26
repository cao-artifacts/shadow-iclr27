"""fig_app_budget_scaling: exact budget for a fixed operator error vs history length (plan step S27).

Reads results/round1/S27/aggregate.json and writes fig_app_budget_scaling.{pdf,png} into --outdir
(default results/round1/S27/; figures/ belongs to the writing step S46, which moves this function into
figures/make_appendix_figures.py). Style: the vendored figures/style/kernel.py.

  (a) m_eps(N) for relative L2, eps = .05 (the preregistered primary for the decision), zero-order remainder,
      block-first anchor (solid) and four anchor rows (dashed), both models; bars = 95% cluster-bootstrap
      interval; open markers at the grid bound = censored; dotted grey = slope 1 through N = 4096.
  (b) the fitted exponent alpha (95% interval) against the error target: relative L2 at eps = .05, .10 and
      L2/Vmax at eps = .01, .02, .03 (eps = .02 relative is right-censored at most N and is left out); grey band
      = [0.8, 1.2], the preregistered 'proportional' zone; a missing point = not estimable (censored).
  (c) error at a fixed m = 1024 (relative L2, zero-order) vs N on the synthetic filler windows, with the
      question rows of the final block (N = 16352) as separate star markers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "figures", "style"))
from kernel import apply_figure_style, panel_letter, META_GREY  # noqa: E402

apply_figure_style(frame="open", sizes=(8, 7, 6))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

C = {"llama": "#1f77b4", "qwen": "#d95f02"}
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
LS = {"first": "-", "max4": "--"}
SELNAME = {"first": "1 anchor", "max4": "4 anchors"}
MK = {"first": dict(marker="o"), "max4": dict(marker="s", mfc="white")}
N_GRID = (1024, 2048, 4096, 8192, 12288, 16320)


def num(x):
    if x is None:
        return np.nan
    if isinstance(x, str):
        return np.inf if x == "inf" else -np.inf
    return float(x)


def log_ticks(ax, axis, ticks, labels):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FixedFormatter(labels))
    a.set_minor_locator(NullLocator())


def panel_meps(ax, agg, met, eps, setname):
    ymax = 0
    for model in ("llama", "qwen"):
        for sel in ("first", "max4"):
            r = agg["scaling"].get(f"{model}|{setname}|{sel}.zero.{met}|eps{eps:g}")
            if r is None:
                continue
            ns = np.array([int(n) for n in r["N"]], dtype=float)
            m = np.array([num(r["m_eps"][str(int(n))]) for n in ns])
            flags = [r["flag"][str(int(n))] for n in ns]
            ci = [r["m_eps_ci95"][str(int(n))] or [None, None] for n in ns]
            ok = np.array([f == "ok" for f in flags])
            off = 1.03 if sel == "max4" else 0.97
            ax.plot(ns[ok] * off, m[ok], LS[sel], color=C[model], lw=1.2, ms=3, **MK[sel])
            for x, mv, (lo, hi), f in zip(ns, m, ci, flags):
                lo, hi = num(lo), num(hi)
                if f == "ok" and np.isfinite(lo) and np.isfinite(hi):
                    ax.plot([x * off, x * off], [lo, hi], color=C[model], lw=0.7, alpha=0.7)
                elif f == "right":
                    grid_max = min(4096, x / 2)   # largest grid budget below N
                    ax.plot([x * off], [grid_max], marker="^", mfc="none", color=C[model], ms=4)
                elif f == "left":
                    ax.plot([x * off], [mv], marker="v", mfc="none", color=C[model], ms=4)
                if np.isfinite(hi):
                    ymax = max(ymax, hi)
    # slope-1 reference
    ax.plot([1024, 16320], [1024 / 5, 16320 / 5], ":", color=META_GREY, lw=0.8)
    ax.text(12000, 12000 / 5 * 0.62, r"$m\propto N$", color=META_GREY, ha="left", va="top", fontsize=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", [1024, 2048, 4096, 8192, 16384], ["1K", "2K", "4K", "8K", "16K"])
    log_ticks(ax, "y", [300, 1000, 3000], ["300", "1000", "3000"])
    ax.set_xlabel("history length $N$")


TARGETS = (("rel", 0.05, "rel\n.05"), ("rel", 0.10, "rel\n.10"), ("l2v", 0.01, "L2/V\n.01"),
           ("l2v", 0.02, "L2/V\n.02"), ("l2v", 0.03, "L2/V\n.03"))


def panel_alpha(ax, agg, setname):
    ax.axhspan(0.8, 1.2, color=META_GREY, alpha=0.15, lw=0)
    ax.axhline(1.0, color=META_GREY, lw=0.6, ls=":")
    offs = {("llama", "first"): -0.21, ("llama", "max4"): -0.07, ("qwen", "first"): 0.07, ("qwen", "max4"): 0.21}
    for (model, sel), dx in offs.items():
        xs, ys = [], []
        for i, (met, eps, _) in enumerate(TARGETS):
            r = agg["scaling"].get(f"{model}|{setname}|{sel}.zero.{met}|eps{eps:g}")
            if not r or r.get("alpha") is None or r.get("alpha_ci95") is None:
                continue
            lo, hi = r["alpha_ci95"]
            ax.plot([i + dx, i + dx], [lo, hi], color=C[model], lw=0.9)
            ax.plot([i + dx], [r["alpha"]], marker="o" if sel == "first" else "s", ms=3.2, color=C[model],
                    mfc=C[model] if sel == "first" else "white")
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([t[2] for t in TARGETS], fontsize=6)
    ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel(r"exponent $\alpha$ in $m_\varepsilon\propto N^\alpha$")
    ax.set_xlabel(r"error target $\varepsilon$")


def panel_fixed(ax, agg, m=1024):
    for model in ("llama", "qwen"):
        fm = agg["fixed_m"][model]
        for sel in ("first", "max4"):
            pts = fm.get(f"synthetic|{sel}.zero.rel|m{m}", {})
            ns = [n for n in N_GRID if str(n) in pts and not pts[str(n)]["dense"]]
            y = [pts[str(n)]["mean"] for n in ns]
            ax.plot(ns, y, LS[sel], color=C[model], lw=1.2, ms=3, **MK[sel])
            for n in ns:
                lo, hi = pts[str(n)]["ci95"]
                ax.plot([n, n], [lo, hi], color=C[model], lw=0.7, alpha=0.7)
            q = fm.get(f"question_block_question_rows|{sel}.zero.rel|m{m}", {}).get("16352")
            if q:
                x = 16352 * (1.08 if sel == "max4" else 1.04)
                ax.plot([x], [q["mean"]], marker="*", ms=6, color=C[model], mfc=C[model] if sel == "first" else "none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", [2048, 4096, 8192, 16384], ["2K", "4K", "8K", "16K"])
    ax.set_xlabel("history length $N$")
    ax.set_ylabel(f"relative L2 at $m={m}$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", default=os.path.join(REPO, "results", "round1", "S27", "aggregate.json"))
    ap.add_argument("--outdir", default=os.path.join(REPO, "results", "round1", "S27"))
    ap.add_argument("--set", default="all", choices=("all", "synthetic"))
    args = ap.parse_args()
    agg = json.load(open(args.agg))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.4))
    panel_meps(axes[0], agg, "rel", 0.05, args.set)
    axes[0].set_ylabel(r"$m_\varepsilon(N)$")
    axes[0].set_title(r"relative L2, $\varepsilon=.05$", fontsize=7)
    panel_alpha(axes[1], agg, args.set)
    axes[1].set_title("exponent vs error target", fontsize=7)
    panel_fixed(axes[2], agg, 1024)
    axes[2].set_title(r"fixed $m=1024$ ($\star$: question rows)", fontsize=7)
    for i, ax in enumerate(axes):
        panel_letter(ax, "abc"[i], dx=-0.2, dy=1.06)
    handles = [Line2D([], [], color=C[m], lw=1.4, label=NAME[m]) for m in ("llama", "qwen")]
    handles += [Line2D([], [], color="k", ls=LS[s], lw=1.0, ms=3.5, label=SELNAME[s], **MK[s]) for s in ("first", "max4")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(args.outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"fig_app_budget_scaling.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(args.outdir, "fig_app_budget_scaling.{pdf,png}"))


if __name__ == "__main__":
    main()
