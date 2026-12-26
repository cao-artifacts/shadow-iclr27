#!/usr/bin/env python3
"""S36 draft figure for S53 (not a paper figure): all-head distributions from results/round1/S36/allhead/*/pairs.jsonl.

(a) ECDF over head-layer pairs of d_rf = restricted(N/128) - full-history error (test), all heads (solid) and the two
    fixed heads (dashed), threshold +.003; (b) the same for d_rg = restricted - global, threshold 0;
(c) per-layer share of pairs meeting both (X) against relative depth; (d) share meeting both by test-ESS stratum.
    python3 code/round1/S36/fig_allhead_draft.py   ->  results/round1/S36/fig_allhead_draft.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "results/round1/S36"
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
COL = {"llama": "#1f77b4", "qwen": "#d62728"}
BINS = [1, 2, 4, 8, 16, 32, np.inf]


def load(model):
    with open(RES / "allhead" / model / "pairs.jsonl") as fh:
        return [json.loads(line) for line in fh]


def ecdf(ax, v, **kw):
    v = np.sort(np.asarray(v, float))
    ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", **kw)


def main():
    plt.rcParams.update({"font.size": 8})
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), constrained_layout=True)
    for m in ("llama", "qwen"):
        prs = load(m)
        fx = [p for p in prs if p["fixed_head"]]
        for ax, key, thr in ((axs[0], "d_rf", 0.003), (axs[1], "d_rg", 0.0)):
            ecdf(ax, [p[key] for p in prs], color=COL[m], lw=1.2, label=f"{NAME[m]} all ({len(prs)})")
            ecdf(ax, [p[key] for p in fx], color=COL[m], lw=1.0, ls="--", label=f"{NAME[m]} fixed ({len(fx)})")
            ax.axvline(thr, color="k", lw=0.6, ls=":")
        layers = sorted({p["layer"] for p in prs})
        x = [np.mean([p["ok_A"] and p["ok_B"] for p in prs if p["layer"] == li]) for li in layers]
        axs[2].plot(np.array(layers) / (len(layers) - 1), x, color=COL[m], marker="o", ms=2, lw=1, label=NAME[m])
        ess = np.array([p["ess_test_p50"] for p in prs])
        ok = np.array([p["ok_A"] and p["ok_B"] for p in prs])
        share = [ok[(ess >= lo) & (ess < hi)].mean() if ((ess >= lo) & (ess < hi)).any() else np.nan for lo, hi in zip(BINS[:-1], BINS[1:])]
        axs[3].plot(range(len(share)), share, color=COL[m], marker="o", ms=3, lw=1, label=NAME[m])
    axs[0].set_xlabel("restricted − full-history error (test)")
    axs[0].set_xlim(-0.01, 0.02)
    axs[0].set_xticks([-0.01, 0.0, 0.01, 0.02])
    axs[1].set_xlabel("restricted − global error (test)")
    axs[1].set_xlim(-0.08, 0.02)
    for ax in axs[:2]:
        ax.set_ylabel("share of pairs ≤ x")
    axs[0].legend(fontsize=6, frameon=False, loc="lower right")
    axs[2].set_xlabel("relative layer depth")
    axs[2].set_ylabel("share meeting both")
    axs[2].set_ylim(0, 1.02)
    axs[3].set_xticks(range(len(BINS) - 1))
    axs[3].set_xticklabels(["1–2", "2–4", "4–8", "8–16", "16–32", "≥32"])
    axs[3].set_xlabel("anchor ESS (pair median, test)")
    axs[3].set_ylabel("share meeting both")
    axs[3].set_ylim(0, 1.02)
    axs[3].legend(fontsize=6, frameon=False)
    for ax, lab in zip(axs, "abcd"):
        ax.set_title(f"({lab})", loc="left", fontsize=8)
    fig.savefig(RES / "fig_allhead_draft.png", dpi=200)
    fig.savefig(RES / "fig_allhead_draft.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
