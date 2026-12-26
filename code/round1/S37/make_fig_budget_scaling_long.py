"""fig_app_budget_scaling (long-history version, plan step S37).

Reads results/round1/S37/aggregate.json (and S27's aggregate.json for the 16K-input reference points) and
writes fig_app_budget_scaling_long.{pdf,png} into --outdir (default results/round1/S37/; figures/ belongs to
the writing steps, which move this function into figures/make_appendix_figures.py).  Style: figures/style/kernel.py.

  (a) m_eps(N), relative L2 eps = .05, zero-order remainder, filler windows of the 24 long inputs
      (Llama 1K-128K, Qwen 1K-32K): 1 anchor (solid, filled) and 4 anchors (dashed, open); bars = 95% cluster
      interval; open triangles = right-censored (not reached within the grid); dotted grey = slope 1.
  (b) the exponent alpha (primary N, 95% interval) against the error target (rel .05/.10, L2/Vmax .01/.02/.03);
      grey line at 1, band [0.9, 1.1] for orientation; a missing point = not estimable.
  (c) relative L2 at fixed m = 1024 (lines) and m = 4096 (thin) vs N on the filler windows; stars = question rows
      of the final block of each input length (different sequences per N).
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
XT = [1024, 4096, 16384, 65536, 131072]
XL = ["1K", "4K", "16K", "64K", "128K"]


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


def grid_max(N):
    ms = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384} | {max(1, int(round(f * N))) for f in
                                                                        (1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4)}
    return max(m for m in ms if m < N)


def panel_meps(ax, agg, met, eps):
    for model in ("llama", "qwen"):
        for sel in ("first", "max4"):
            r = agg["scaling"].get(f"{model}|all|{sel}.zero.{met}|eps{eps:g}|spec")
            if r is None:
                continue
            ns = np.array([int(n) for n in r["N"]], dtype=float)
            m = np.array([num(r["m_eps"][str(int(n))]) for n in ns])
            flags = [r["flag"][str(int(n))] for n in ns]
            ci = [r["m_eps_ci95"][str(int(n))] or [None, None] for n in ns]
            ok = np.array([f == "ok" for f in flags])
            off = 1.04 if sel == "max4" else 0.96
            ax.plot(ns[ok] * off, m[ok], LS[sel], color=C[model], lw=1.2, ms=3, **MK[sel])
            for x, mv, (lo, hi), f in zip(ns, m, ci, flags):
                lo, hi = num(lo), num(hi)
                if f == "ok" and np.isfinite(lo):
                    ax.plot([x * off, x * off], [lo, hi if np.isfinite(hi) else grid_max(x)], color=C[model],
                            lw=0.7, alpha=0.7)
                elif f == "right":
                    ax.plot([x * off], [grid_max(x)], marker="^", mfc="none", color=C[model], ms=4)
                elif f == "left":
                    ax.plot([x * off], [mv], marker="v", mfc="none", color=C[model], ms=4)
    ax.plot([1024, 131072], [1024 / 5, 131072 / 5], ":", color=META_GREY, lw=0.8)
    ax.text(40000, 40000 / 5 * 0.45, r"$m\propto N$", color=META_GREY, ha="left", va="top", fontsize=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", XT, XL)
    log_ticks(ax, "y", [100, 1000, 10000], ["100", "1000", "10000"])
    ax.set_xlabel("history length $N$")


TARGETS = (("rel", 0.05, "rel\n.05"), ("rel", 0.10, "rel\n.10"), ("l2v", 0.01, "L2/V\n.01"),
           ("l2v", 0.02, "L2/V\n.02"), ("l2v", 0.03, "L2/V\n.03"))


def panel_alpha(ax, agg):
    ax.axhspan(0.9, 1.1, color=META_GREY, alpha=0.15, lw=0)
    ax.axhline(1.0, color=META_GREY, lw=0.6, ls=":")
    offs = {("llama", "first"): -0.21, ("llama", "max4"): -0.07, ("qwen", "first"): 0.07, ("qwen", "max4"): 0.21}
    for (model, sel), dx in offs.items():
        for i, (met, eps, _) in enumerate(TARGETS):
            r = agg["scaling"].get(f"{model}|primary|{sel}.zero.{met}|eps{eps:g}|spec")
            if not r or r.get("alpha") is None or r.get("alpha_ci95") is None:
                continue
            lo, hi = r["alpha_ci95"]
            ax.plot([i + dx, i + dx], [lo, hi], color=C[model], lw=0.9)
            ax.plot([i + dx], [r["alpha"]], marker="o" if sel == "first" else "s", ms=3.2, color=C[model],
                    mfc=C[model] if sel == "first" else "white")
    ax.set_xticks(range(len(TARGETS)))
    ax.set_xticklabels([t[2] for t in TARGETS], fontsize=6)
    ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax.set_ylim(0, 1.4)
    ax.set_ylabel(r"exponent $\alpha$ in $m_\varepsilon\propto N^\alpha$")
    ax.set_xlabel(r"error target $\varepsilon$")


def panel_fixed(ax, agg):
    for model in ("llama", "qwen"):
        fm = agg["fixed_m"].get(model, {})
        for sel in ("first", "max4"):
            for m, lw, alpha in ((1024, 1.2, 1.0), (4096, 0.7, 0.55)):
                pts = fm.get(f"filler|{sel}.zero.rel|m{m}", {})
                ns = sorted(int(n) for n in pts if not pts[n]["dense"])
                if not ns:
                    continue
                y = [pts[str(n)]["mean"] for n in ns]
                kw = dict(MK[sel]) if m == 1024 else {}
                ax.plot(ns, y, LS[sel], color=C[model], lw=lw, ms=3, alpha=alpha, **kw)
                if m == 1024:
                    for n in ns:
                        lo, hi = pts[str(n)]["ci95"]
                        ax.plot([n, n], [lo, hi], color=C[model], lw=0.7, alpha=0.7)
            q = agg["question"][model]["per_N"]
            qs = sorted(int(n) for n in q)
            ys = [(q[str(n)].get(f"{sel}.zero.rel_q|m1024") or {}).get("mean") for n in qs]
            xs = [n * (1.1 if sel == "max4" else 1.05) for n, yv in zip(qs, ys) if yv is not None]
            ys = [yv for yv in ys if yv is not None]
            ax.plot(xs, ys, ls="none", marker="*", ms=5, color=C[model], mfc=C[model] if sel == "first" else "none")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax, "x", XT, XL)
    ax.set_xlabel("history length $N$")
    ax.set_ylabel("relative L2 at fixed $m$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", default=os.path.join(REPO, "results", "round1", "S37", "aggregate.json"))
    ap.add_argument("--outdir", default=os.path.join(REPO, "results", "round1", "S37"))
    args = ap.parse_args()
    agg = json.load(open(args.agg))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
    panel_meps(axes[0], agg, "rel", 0.05)
    axes[0].set_ylabel(r"$m_\varepsilon(N)$")
    axes[0].set_title(r"relative L2, $\varepsilon=.05$", fontsize=7)
    panel_alpha(axes[1], agg)
    axes[1].set_title("exponent vs error target", fontsize=7)
    panel_fixed(axes[2], agg)
    axes[2].set_title(r"fixed $m=1024$ (thin: 4096; $\star$ question rows)", fontsize=7)
    for i, ax in enumerate(axes):
        panel_letter(ax, "abc"[i], dx=-0.2, dy=1.06)
    handles = [Line2D([], [], color=C[m], lw=1.4, label=NAME[m]) for m in ("llama", "qwen")]
    handles += [Line2D([], [], color="k", ls=LS[s], lw=1.0, ms=3.5, label=SELNAME[s], **MK[s]) for s in ("first", "max4")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(args.outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.outdir, f"fig_app_budget_scaling_long.{ext}"))
    plt.close(fig)
    print("wrote", os.path.join(args.outdir, "fig_app_budget_scaling_long.{pdf,png}"))


if __name__ == "__main__":
    main()
