"""fig_app_head_spread: ECDFs over the 128 captured head-layer pairs (plan step S12).

Reads only <aggregate.json> written by code/anchor/mech_head_breakdown.py and draws three panels
(test split, window-mean error weighted as fig. 3(b), one value per head-layer pair):
  (a) restricted basis (top 1/128 keys) - full-history local basis
  (b) restricted basis - global basis
  (c) full-history local basis - global basis
The function fig_app_head_spread() follows figures/make_appendix_figures.py (same style kernel, colours,
names, panel letters) so that the figure-owning writing step can paste it there unchanged except for
the input path (RESULTS/round1/S12/aggregate.json) and save().

Run:  python3 code/round1/S12/fig_app_head_spread.py --agg results/round1/S12/aggregate.json --out results/round1/S12
Writes fig_app_head_spread.{pdf,png}; the PDF carries no creation date, so a rerun is byte-identical.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "figures", "style"))  # read-only import of the vendored style kernel
from kernel import apply_figure_style, panel_letter  # noqa: E402

apply_figure_style(frame="open", sizes=(8, 7, 6))

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

C = {"llama": "#1f77b4", "qwen": "#d95f02"}
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
MODELS = ["llama", "qwen"]


def ecdf(ax, vals, color):
    v = np.sort(np.asarray(vals, float))
    y = np.arange(1, v.size + 1) / v.size
    ax.step(np.concatenate(([v[0]], v)), np.concatenate(([0.0], y)), where="post", color=color, lw=1.2)


def fig_app_head_spread(agg, out_dir):
    pairs = agg["pairs"]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.45))
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.99, top=0.80, bottom=0.19)
    panels = [("d_rf", "restricted $-$ full-history", "Restricted basis stays close\nto the full-history basis"),
              ("d_rg", "restricted $-$ global", "Restricted basis beats the\nglobal basis in most pairs"),
              ("d_fg", "full-history $-$ global", "Full-history basis beats the\nglobal basis in every pair")]
    for i, (key, xlabel, title) in enumerate(panels):
        ax = axes[i]
        for m in MODELS:
            ecdf(ax, [p["test"][key] for p in pairs if p["model"] == m], C[m])
        ax.axvline(0.0, color="#888888", lw=0.6, ls=":")
        if key == "d_rf":
            ax.axvline(0.005, color="#888888", lw=0.6, ls="--")
            for m in MODELS:
                w = max((p for p in pairs if p["model"] == m), key=lambda p: p["test"]["d_rf"])
                ax.plot([w["test"]["d_rf"]], [1.0], "o", ms=2.5, color=C[m], clip_on=False)
                ax.annotate("L%d h%d" % (w["layer"], w["q_head"]), xy=(w["test"]["d_rf"], 1.0),
                            xytext=(2, -8) if m == "llama" else (0, 7), textcoords="offset points",
                            ha="right", va="center", fontsize=6, color=C[m])
        ax.set_ylim(0, 1.09)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("error, " + xlabel)
        if i == 0:
            ax.set_ylabel("fraction of head-layer pairs")
        ax.set_title(title)
        panel_letter(ax, chr(ord("a") + i), dx=-0.16, dy=1.06)
    axes[1].legend(handles=[Line2D([], [], color=C[m], lw=1.4, label="%s (%d)" % (NAME[m], sum(p["model"] == m for p in pairs)))
                            for m in MODELS], loc="upper left", borderaxespad=0.1, labelspacing=0.25)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, "fig_app_head_spread.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(out_dir, "fig_app_head_spread.png"))
    plt.close(fig)
    print("wrote fig_app_head_spread.pdf / .png in", out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.agg) as f:
        fig_app_head_spread(json.load(f), a.out)


if __name__ == "__main__":
    main()
