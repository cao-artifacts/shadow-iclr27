"""Draw fig_app_theory_links from results/round1/S42/theory_links/figdata.json (plan step S42).

Run:  python3 code/round1/S42/make_fig_theory_links.py [--data FIGDATA_JSON] [--outdir DIR]
Default output: results/round1/S42/fig_app_theory_links.{pdf,png}. The function fig_app_theory_links() only reads
the JSON, so it can be moved into figures/make_appendix_figures.py (the manuscript's figure script, owned by the
writing steps) unchanged; the figure then lands in figures/ like the other appendix figures.

Rows: (a) Davis-Kahan ratio eta/gamma_8 against ||sin Theta||_2 and against the restricted basis' extra error;
(b) actual error against prop:normbound (hexbin, colour = median chi^2 percentile);
(c) delta against delta_hat and A against A_hat (hexbin, colour = count).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "figures", "style"))
from kernel import apply_figure_style, panel_letter, META_GREY  # noqa: E402

apply_figure_style(frame="open", sizes=(8, 7, 6))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

C = {"llama": "#1f77b4", "qwen": "#d95f02"}
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
MODELS = ["llama", "qwen"]
HEX = np.array([[.5, -.5], [.5, .5], [0., 1.], [-.5, .5], [-.5, -.5], [0., -1.]])


def draw_hex(ax, h, values, cmap, norm):
    cx, cy = np.asarray(h["cx"]), np.asarray(h["cy"])
    off = HEX * np.array([h["sx"], h["sy"] / 3.0])
    verts = np.stack([cx[:, None] + off[None, :, 0], cy[:, None] + off[None, :, 1]], axis=-1)
    if h["xlog"]:
        verts[..., 0] = 10.0 ** verts[..., 0]
    if h["ylog"]:
        verts[..., 1] = 10.0 ** verts[..., 1]
    pc = PolyCollection(verts, array=np.asarray(values, float), cmap=cmap, norm=norm, edgecolors="face",
                        linewidths=0.2)
    ax.add_collection(pc)
    x0, x1, y0, y1 = h["extent"]
    if h["xlog"]:
        ax.set_xscale("log")
        x0, x1 = 10 ** x0, 10 ** x1
    if h["ylog"]:
        ax.set_yscale("log")
        y0, y1 = 10 ** y0, 10 ** y1
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    return pc


def fmt_ci(ci):
    return "[%.2f, %.2f]" % (ci[0], ci[1])


def fig_app_theory_links(data_path, outdir):
    with open(data_path) as fh:
        D = json.load(fh)
    agg_path = os.path.join(os.path.dirname(data_path), "aggregate.json")
    with open(agg_path) as fh:
        A = json.load(fh)

    fig, axes = plt.subplots(3, 4, figsize=(6.8, 6.6))
    fig.subplots_adjust(left=0.08, right=0.905, top=0.95, bottom=0.115, wspace=0.45, hspace=0.66)

    # ------------------------------------------------------------------ row (a)
    depth_cmap = plt.get_cmap("viridis")
    depth_norm = Normalize(0, 1)
    for j, m in enumerate(MODELS):
        a = D["a"][m]
        x = np.asarray(a["x"], float)
        depth = np.asarray(a["layer"], float) / (a["n_layers"] - 1)
        order = np.argsort(depth)
        st = A["panel_a"][m]
        # (a) sin Theta against the Davis-Kahan ratio
        ax = axes[0, j]
        ax.scatter(x[order], np.asarray(a["y1"])[order], c=depth[order], cmap=depth_cmap, norm=depth_norm, s=1.2,
                   lw=0, alpha=.6, rasterized=True)
        xs = np.logspace(np.log10(min(.3, x.min())), np.log10(x.max() * 1.2), 200)
        ax.plot(xs, np.minimum(xs, 1.0), color="k", lw=.8, ls="--")
        ax.axvline(1.0, color=META_GREY, lw=.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r"$\Vert J - J_{H}\Vert_2/\gamma_8$", fontsize=6.5)
        if j == 0:
            ax.set_ylabel(r"$\Vert\sin\Theta(U_8(J), U_8(J_H))\Vert_2$", fontsize=6.5)
        ax.set_title("%s: angle" % NAME[m], color=C[m], fontsize=6.5)
        ax.text(.03, .05, "ratio < 1: %.1f%%\nmedian ratio %.0f" % (100 * st["eta_over_gap8"]["frac_lt_1"],
                                                                   st["eta_over_gap8"]["median"]),
                transform=ax.transAxes, fontsize=5.5, va="bottom", bbox=dict(fc="white", ec="none", alpha=.75, pad=.8))
        # (a) extra error of the restricted basis against the ratio
        ax = axes[0, 2 + j]
        y2 = np.asarray(a["y2"], float)
        ax.scatter(x[order], y2[order], c=depth[order], cmap=depth_cmap, norm=depth_norm, s=1.2, lw=0, alpha=.6,
                   rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-3, linscale=.6)
        ax.axhline(0, color=META_GREY, lw=.6)
        ax.axvline(1.0, color=META_GREY, lw=.6, ls=":")
        ax.set_xlim(xs[0], xs[-1])
        lim = np.quantile(np.abs(y2), .999) * 1.3
        ax.set_ylim(-max(lim / 10, 3e-3), lim)
        ax.set_xlabel(r"$\Vert J - J_{H}\Vert_2/\gamma_8$", fontsize=6.5)
        if j == 0:
            ax.set_ylabel("extra error of the\nrestricted basis", fontsize=6.5)
        ax.set_title("%s: extra error" % NAME[m], color=C[m], fontsize=6.5)
        s = st["spearman_y2_x"]
        ax.text(.03, .97, r"$\rho$ = %.2f %s" % (s["rho"], fmt_ci(s["ci95"])), transform=ax.transAxes,
                fontsize=5.5, va="top", bbox=dict(fc="white", ec="none", alpha=.75, pad=.8))
    panel_letter(axes[0, 0], "a", dx=-0.42, dy=1.08)
    pos = axes[0, 3].get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.010, pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=depth_norm, cmap=depth_cmap), cax=cax)
    cb.set_label("layer depth", fontsize=6)
    cb.set_ticks([0, .5, 1])
    cb.ax.tick_params(labelsize=5.5)

    # ------------------------------------------------------------------ row (b)
    chi_cmap = plt.get_cmap("magma_r")
    chi_norm = Normalize(0, 100)
    k = 0
    for m in MODELS:
        for b in ("1/128", "1/16"):
            ax = axes[1, k]
            h = D["b"][m][b]
            draw_hex(ax, h, h["cmed"], chi_cmap, chi_norm)
            x0, x1 = ax.get_xlim()
            xs = np.logspace(np.log10(x0), np.log10(x1), 50)
            ax.plot(xs, xs, color=META_GREY, lw=.8, ls=":")
            ax.plot(xs, h["slack_median"] * xs, color="k", lw=.7, ls="-.")
            ax.set_xlabel("actual error", fontsize=6.5)
            if k == 0:
                ax.set_ylabel("norm bound", fontsize=6.5)
            ax.set_title("%s, $m = N/%s$" % (NAME[m].split("-")[0], b.split("/")[1]), color=C[m], fontsize=6.5)
            c = A["panel_b"][m][b]
            ax.text(.97, .04, "slack median %.1f\n90th pct. %.0f\nviolations %d" % (
                h["slack_median"], h["slack_q90"], c["violations_rel_1e9"]), transform=ax.transAxes, fontsize=5.5,
                ha="right", va="bottom", bbox=dict(fc="white", ec="none", alpha=.75, pad=.8))
            k += 1
    panel_letter(axes[1, 0], "b", dx=-0.42, dy=1.08)
    pos = axes[1, 3].get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.010, pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=chi_norm, cmap=chi_cmap), cax=cax)
    cb.set_label(r"$\chi^2$ percentile", fontsize=6)
    cb.set_ticks([0, 50, 100])
    cb.ax.tick_params(labelsize=5.5)

    # ------------------------------------------------------------------ row (c)
    cnt_cmap = plt.get_cmap("Greys")
    vmax = max(max(D["c_delta"][m]["hex"]["count"]) for m in MODELS)
    vmax = max(vmax, max(max(D["c_amp"][m]["hex"]["count"]) for m in MODELS))
    cnt_norm = LogNorm(1, vmax)
    for j, m in enumerate(MODELS):
        # delta against its estimates
        ax = axes[2, j]
        cd = D["c_delta"][m]
        draw_hex(ax, cd["hex"], cd["hex"]["count"], cnt_cmap, cnt_norm)
        lo = max(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = min(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=META_GREY, lw=.7, ls=":")
        lg, ll = np.asarray(cd["line_gauss"]), np.asarray(cd["line_lin"])
        ax.plot(lg[:, 0], lg[:, 1], color=C[m], lw=1.1, marker="o", ms=1.8)
        ax.plot(ll[:, 0], ll[:, 1], color=C[m], lw=.9, ls="--", marker="^", ms=1.8)
        ax.set_xlabel(r"estimate $\hat\delta_i$", fontsize=6.5)
        if j == 0:
            ax.set_ylabel(r"log-odds distortion $\delta_i$", fontsize=6.5)
        ax.set_title("%s: log-odds" % NAME[m], color=C[m], fontsize=6.5)
        ax.text(.03, .97, "Spearman\nGaussian %.2f\nlinear %.2f" % (cd["rho_gauss"], cd["rho_lin"]),
                transform=ax.transAxes, fontsize=5.5, va="top", bbox=dict(fc="white", ec="none", alpha=.75, pad=.8))
        # A against A_hat
        ax = axes[2, 2 + j]
        ca = D["c_amp"][m]
        draw_hex(ax, ca["hex"], ca["hex"]["count"], cnt_cmap, cnt_norm)
        lo = max(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = min(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=META_GREY, lw=.7, ls=":")
        lr, lw_ = np.asarray(ca["line_row"]), np.asarray(ca["line_window"])
        ax.plot(lr[:, 0], lr[:, 1], color=C[m], lw=.9, ls="--")
        ax.plot(lw_[:, 0], lw_[:, 1], color=C[m], lw=1.1, marker="o", ms=1.8)
        o = ca["ols_window"]
        xl = np.array(ax.get_xlim())
        ax.plot(xl, o["intercept"] + o["slope"] * xl, color="k", lw=.7)
        ax.set_xlabel(r"Gaussian estimate $\hat A_i$", fontsize=6.5)
        if j == 0:
            ax.set_ylabel(r"amplification $A_i$", fontsize=6.5)
        ax.set_title("%s: amplification" % NAME[m], color=C[m], fontsize=6.5)
        ax.text(.03, .97, "window $\\rho$ %.3f\nOLS slope %.2f %s" % (ca["rho_window"], o["slope"], fmt_ci(o["ci"])),
                transform=ax.transAxes, fontsize=5.5, va="top", bbox=dict(fc="white", ec="none", alpha=.75, pad=.8))
    panel_letter(axes[2, 0], "c", dx=-0.42, dy=1.08)
    pos = axes[2, 3].get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.010, pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=cnt_norm, cmap=cnt_cmap), cax=cax)
    cb.set_label("rows per bin", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    handles = [Line2D([], [], color="#555555", lw=1.1, marker="o", ms=1.8, label=r"(c) decile medians: $\delta_i$ vs Gaussian $\hat\delta_i$ (rows); $A_i$ vs $\hat A_i$ (window means)"),
               Line2D([], [], color="#555555", lw=.9, ls="--", label=r"(c) decile medians: $\delta_i$ vs linear $\hat\delta_i=\bar x_i$ (rows); $A_i$ vs $\hat A_i$ (rows)"),
               Line2D([], [], color="k", lw=.7, label=r"(c) OLS of window-mean $A_i$ on $\hat A_i$"),
               Line2D([], [], color="k", lw=.8, ls="--", label=r"(a) Davis–Kahan reference $\min(1, \mathrm{ratio})$"),
               Line2D([], [], color="k", lw=.7, ls="-.", label="(b) median slack $\\times$ actual error"),
               Line2D([], [], color=META_GREY, lw=.7, ls=":", label="$y = x$")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.5, frameon=False, bbox_to_anchor=(.5, 0.0),
               columnspacing=1.5, handlelength=2.2)

    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "fig_app_theory_links.%s" % ext), metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print("wrote %s/fig_app_theory_links.{pdf,png}" % outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(REPO, "results", "round1", "S42", "theory_links", "figdata.json"))
    ap.add_argument("--outdir", default=os.path.join(REPO, "results", "round1", "S42"))
    args = ap.parse_args()
    fig_app_theory_links(args.data, args.outdir)


if __name__ == "__main__":
    main()
