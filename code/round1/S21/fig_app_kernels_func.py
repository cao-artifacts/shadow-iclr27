# ================================================================ Fig A.x: Other separable realizations (plan step S21)
# This block is written to be appended verbatim to figures/make_appendix_figures.py (it uses that script's
# load_json, save, C, NAME, MODELS, panel_letter, log_ticks, plt, np and Line2D), with `fig_app_kernels()` added
# to its __main__ block. code/round1/S21/make_fig_app_kernels.py runs it standalone into results/round1/S21/.
def fig_app_kernels():
    agg = load_json("round1/S21/e3_kernels/aggregate.json")
    lv, cost, dens = agg["levels"], agg["cost_points"], agg["densities"]

    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.35), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    fig.subplots_adjust(wspace=0.5, left=0.07, right=0.985, top=0.74, bottom=0.20)

    # (a) log(P(t)/e^t) with the empirical density of t
    ax = axes[0]
    t = np.linspace(-15, 15, 1201)

    def p2(x):
        return 1 + x + x * x / 2

    def taylor(x, n):
        s, term = np.ones_like(x), np.ones_like(x)
        for k in range(1, n + 1):
            term = term * x / k
            s = s + term
        return s

    curves = [(np.log(p2(t)), "$P_2(t)$", "#222222", "-"),
              (2 * np.log(p2(t / 2)), "$P_2(t/2)^2$", "#777777", "-"),
              (4 * np.log(p2(t / 4)), "$P_2(t/4)^4$", "#b0b0b0", "-"),
              (np.log(taylor(t, 4)), "$T_4$", "#1b7837", "--"),
              (np.log(taylor(t, 6)), "$T_6$", "#5aae61", "--"),
              (np.log(taylor(t, 8)), "$T_8$", "#a6dba0", "--")]
    for y, lab, col, ls in curves:
        ax.plot(t, y - t, color=col, ls=ls, lw=1.0, label=lab, zorder=3)
    ax.axhline(0, color="#cccccc", lw=0.5, zorder=1)
    ax.set_xlim(-15, 15)
    ax.set_ylim(-8, 12)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_xlabel("projected interaction $t$")
    ax.set_ylabel(r"$\log P(t) - t$")
    ax.legend(loc="upper right", borderaxespad=0.1, labelspacing=0.15, ncol=2, columnspacing=0.8, handlelength=1.6, fontsize=5.5)
    tw = ax.twinx()
    edges = np.asarray(dens["edges"])
    mids = (edges[:-1] + edges[1:]) / 2
    for m in MODELS:
        tw.plot(mids, dens[m]["count"]["inner_density"], color=C[m], lw=0.7, alpha=0.55, ls="-")
        tw.plot(mids, dens[m]["attn"]["inner_density"], color=C[m], lw=0.7, alpha=0.9, ls=":")
    tw.set_ylim(0, None)
    tw.tick_params(labelsize=5, length=2, pad=1)
    for side in ("top",):
        tw.spines[side].set_visible(False)
    tw.spines["right"].set_visible(True)
    dens_h = [Line2D([], [], color="#555555", lw=0.7, ls="-", label="density of $t$, by count"),
              Line2D([], [], color="#555555", lw=0.7, ls=":", label="by attention (right axis)")] + \
             [Line2D([], [], color=C[m], lw=1.0, label=NAME[m]) for m in MODELS]
    fig.legend(handles=dens_h, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=2, columnspacing=1.0, borderaxespad=0.1, labelspacing=0.15, fontsize=5.5, handlelength=1.8)
    panel_letter(ax, "a", dx=-0.2, dy=1.08)

    # (b), (c) mean error against floats per block
    fam = [("scaled", ["p2", "p2s2", "p2s4"], "#222222", "o", "-", "$P_2(t/s)^s$"),
           ("taylor", ["taylor4", "taylor6", "taylor8"], "#1b7837", "s", "--", "Taylor $T_n$"),
           ("favor", ["favor_r8_M45", "favor_r8_M495", "favor_r8_M3003"], "#7b3294", "^", "-", "FAVOR+ ($r=8$)"),
           ("sqcheb", ["sqcheb_fixed4", "sqcheb_fixed6", "sqcheb_fixed8"], "#a6611a", "D", ":", "squared Chebyshev"),
           ("shift", ["shift_gauss"], "#666666", "v", "", "shifted $P_2$")]
    for i, m in enumerate(MODELS):
        ax = axes[i + 1]
        for _, keys, col, mk, ls, lab in fam:
            xs = [lv[k]["floats_per_block"] for k in keys]
            ys = [lv[k][m]["mean"] for k in keys]
            ax.plot(xs, ys, color=col, marker=mk, ms=2.8, lw=0.9, ls=ls if ls else "none", label=lab)
        g = cost[m]["gate"]
        ax.plot([p["floats_per_block_mean"] for p in g], [p["mean"] for p in g], color="#d7191c", marker="x", ms=3.2, lw=0.9,
                label="gate, zero order")
        ax.axhline(lv["diag"][m]["mean"], color="#555555", lw=0.7, ls="--")
        ax.text(2.8e3, lv["diag"][m]["mean"] * 0.93, "exact $e^t$ on $r=8$", fontsize=5.5, color="#555555", va="top", ha="left")
        ax.axvline(cost[m]["dense_floats_per_block_mean"], color="#999999", lw=0.7, ls=":")
        ax.text(cost[m]["dense_floats_per_block_mean"] * 0.85, 0.29, "dense", fontsize=5.5, color="#777777", ha="right", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_ticks(ax, "y", [0.01, 0.02, 0.05, 0.1, 0.2])
        ax.set_ylim(0.01, 0.3)
        ax.set_xlim(2.5e3, 5e6)
        ax.set_xlabel("floats per block")
        if i == 0:
            ax.set_ylabel("mean error (L2/Vmax)")
            fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.43, 1.0), ncol=3,
                       borderaxespad=0.1, labelspacing=0.15, columnspacing=1.0, fontsize=5.5, handlelength=1.8)
        ax.set_title(NAME[m], fontsize=7, pad=2)
        panel_letter(ax, "bc"[i], dx=-0.2, dy=1.08)

    save(fig, "fig_app_kernels")
