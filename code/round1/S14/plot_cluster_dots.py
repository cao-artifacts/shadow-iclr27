"""Preview of the per-item dot plot for the appendix subsection 'Sensitivity to the 20 test items'.

Reads results/round1/S14/cluster_sensitivity.json (written by code/anchor/b4_cluster_sensitivity.py)
and writes results/round1/S14/fig_cluster_dots_preview.{pdf,png}. This is a preview for the writing
step S43; it is not a paper figure and does not touch figures/.

Run:  python code/round1/S14/plot_cluster_dots.py [--json J] [--out-prefix P]
"""
import argparse
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "figures", "style"))  # read-only use of the vendored style kernel
from kernel import apply_figure_style, panel_letter, META_GREY  # noqa: E402

apply_figure_style(frame="open", sizes=(8, 7, 6))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

PANELS = [
    ("gate_vs_p2", "gate 1/128 + zero-order\nvs local $r{=}8$ $P_2$"),
    ("zo_vs_drop_128", "zero-order vs drop\n$m=N/128$"),
    ("zo_vs_drop_16", "zero-order vs drop\n$m=N/16$"),
    ("gate_vs_ownk", "gate 1/128 + zero-order\nvs per-query top-$k$ + drop"),
    ("anchorset_vs_ownset_drop_128", "drop, 1/128: anchor's set\nvs per-query set"),
    ("restricted_vs_local", "restricted basis\nvs full-history local"),
    ("restricted_vs_global", "restricted basis\nvs global"),
    ("local_vs_global", "local basis\nvs global"),
]
TASKS = ["fwe", "niah", "vt", "lb_hotpotqa", "lb_2wikimqa"]
TASK_NAME = {"fwe": "FWE", "niah": "NIAH", "vt": "VT", "lb_hotpotqa": "HotpotQA", "lb_2wikimqa": "2WikiMQA"}
TASK_C = {"fwe": "#1b9e77", "niah": "#7570b3", "vt": "#e7298a", "lb_hotpotqa": "#66a61e", "lb_2wikimqa": "#e6ab02"}
MODELS = [("llama", "Llama"), ("qwen", "Qwen")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(REPO, "results", "round1", "S14", "cluster_sensitivity.json"))
    ap.add_argument("--out-prefix", default=os.path.join(REPO, "results", "round1", "S14", "fig_cluster_dots_preview"))
    args = ap.parse_args()
    with open(args.json) as f:
        rep = json.load(f)
    by = {(r["model"], r["id"]): r for r in rep["results"]}

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6))
    for k, (ax, (pid, title)) in enumerate(zip(axes.ravel(), PANELS)):
        for xi, (m, mname) in enumerate(MODELS):
            r = by[(m, pid)]
            for ti, t in enumerate(TASKS):
                ys = [c["diff"] for c in r["clusters"] if c["cluster"].split(":")[0] == t]
                xs = xi + (ti - 2) * 0.09 + np.linspace(-0.02, 0.02, len(ys))
                ax.scatter(xs, ys, s=7, color=TASK_C[t], lw=0, zorder=3)
            xe = xi + 0.36
            ax.plot([xe, xe], r["t_ci95"], color=META_GREY, lw=0.8, zorder=2)
            ax.plot([xe, xe], r["boot_ci95"], color="black", lw=2.2, zorder=2, solid_capstyle="butt")
            ax.plot([xe], [r["estimate"]], marker="o", ms=3, color="white", mec="black", mew=0.8, zorder=4)
            ax.text(xi, 1.0, f"{r['n_consistent']}/20", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=6, color=META_GREY)
        ax.axhline(0, color=META_GREY, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.set_xticks([0.15, 1.15])
        ax.set_xticklabels([mn for _, mn in MODELS])
        ax.set_xlim(-0.4, 1.6)
        ax.set_title(title, fontsize=7, pad=9)
        ax.tick_params(axis="y", labelsize=6)
        panel_letter(ax, "abcdefgh"[k], dx=-0.30, dy=1.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("per-item difference\n(L2/Vmax, a $-$ b)", fontsize=7)
    handles = [Line2D([], [], marker="o", ls="", ms=3.5, color=TASK_C[t], label=TASK_NAME[t]) for t in TASKS]
    handles += [Line2D([], [], color="black", lw=2.2, label="bootstrap 95%"),
                Line2D([], [], color=META_GREY, lw=0.8, label="stratified $t$ 95% (df 15)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.04), fontsize=6,
               handletextpad=0.3, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6, w_pad=0.8)
    fig.savefig(args.out_prefix + ".pdf", metadata={"CreationDate": None})
    fig.savefig(args.out_prefix + ".png")
    print("wrote", args.out_prefix + ".{pdf,png}")


if __name__ == "__main__":
    main()
