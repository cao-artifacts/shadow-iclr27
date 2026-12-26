#!/usr/bin/env python3
"""Write the pair files that S43 feeds to code/anchor/b4_cluster_sensitivity.py.

  pairs_b6_center.json  comparisons on the S24 capsweep rows (results/round1/S24/b6_center/test):
                        k-bar_O vs k-bar, zero-order vs equal-cost drop (key-pair and MAC count),
                        zero-order vs drop at the same m, k-bar_O + M1 vs k-bar_O; single anchor at the six
                        budgets, four anchors at 1/16 and 1/4.
  pairs_b6_metrics.json zero-order vs drop at the same m under the relative, value-RMS and absolute error
                        (S24 rows, field vec_mean), every budget, one and four anchors.
  pairs_sec45.json      comparisons of Sections 4/5 that the S14 set does not cover, on the S20 b0-format
                        test rows (results/round1/S20/b0_test): the cross-section list for S38/S39/S40/S65.

set = "paper": quoted in Sec. 6 (gated.tex) or, in pairs_sec45.json, in Secs. 4/5; "text": appendix tables;
"supplementary": cross-checks. (b4_cluster_sensitivity.py writes its per-item Markdown only for "paper" pairs.)
Run:  python3 code/round1/S43/make_pairs.py   (rewrites both files next to this script; deterministic)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FRACS = [(1 / 128, "128"), (1 / 64, "64"), (1 / 32, "32"), (1 / 16, "16"), (1 / 8, "8"), (1 / 4, "4")]


def b6_pairs():
    out = []
    for sel, fr in (("a1", FRACS), ("a4", [(1 / 16, "16"), (1 / 4, "4")])):
        for f, n in fr:
            k = f"{sel}.f{f:.6f}"
            tag = f"{sel}_{n}"
            quoted = sel == "a1" and n in ("128", "4")
            out += [
                dict(id=f"kbarO_vs_kbar_{tag}", set="paper" if quoted else "text", a=f"{k}.kbarO", b=f"{k}.kbar",
                     label=f"{sel} 1/{n}: zero-order centered at kbar_O vs at kbar",
                     source="S24 (ii); gated.tex centering sentence, tab:app_centering"),
                dict(id=f"eqcost_kp_{tag}", set="paper" if n == "128" and sel == "a1" else "text",
                     a=f"{k}.kbar", b=f"{k}.drop_kp",
                     label=f"{sel} 1/{n}: zero-order at m vs drop at equal key-pair cost m_kp",
                     source="S24 (vi); gated.tex equal-cost sentence, tab:app_equal_cost"),
                dict(id=f"eqcost_mac_{tag}", set="paper" if n == "128" and sel == "a1" else "text",
                     a=f"{k}.kbar", b=f"{k}.drop_mac",
                     label=f"{sel} 1/{n}: zero-order at m vs drop at equal MAC count m_mac",
                     source="S24 (vi); gated.tex equal-cost sentence, tab:app_equal_cost"),
                dict(id=f"zo_vs_drop_{tag}", set="supplementary", a=f"{k}.kbar", b=f"{k}.drop",
                     label=f"{sel} 1/{n}: zero-order vs drop at the same m",
                     source="cross-check of S14 zo_vs_drop_* (a1) / 4-anchor same-m reading"),
                dict(id=f"m1_vs_kbarO_{tag}", set="text", a=f"{k}.kbarO_m1", b=f"{k}.kbarO",
                     label=f"{sel} 1/{n}: kbar_O + first moment M1 (diagnostic) vs kbar_O",
                     source="S24 (4)-(3); tab:app_centering"),
            ]
    return out


def metric_pairs():
    """zero-order vs drop at the same m under the three further error measures of S24 (field vec_mean,
    keys <variant>.{rel,vrms,abs}); run with --field vec_mean."""
    out = []
    for sel, fr in (("a1", FRACS), ("a4", [(1 / 16, "16"), (1 / 4, "4")])):
        for f, n in fr:
            k = f"{sel}.f{f:.6f}"
            for meas in ("rel", "vrms", "abs"):
                out.append(dict(id=f"zo_vs_drop_{meas}_{sel}_{n}", set="paper" if (sel == "a1" and n == "128") else "text",
                                a=f"{k}.kbar.{meas}", b=f"{k}.drop.{meas}",
                                label=f"{sel} 1/{n}: zero-order vs drop at the same m, {meas} error",
                                source="S24 (1) multi-metric; gated.tex reading 1, tab:app_metrics"))
    return out


def sec45_pairs():
    return [
        dict(id="p2_local8_vs_global1", set="paper", a="local.r8.p2", b="global.r1.p2",
             label="P2 on every key: local r8 vs global r1", source="paradox.tex '.0806 to .0695' / '.0810 to .0653'"),
        dict(id="exact_local8_vs_global1", set="paper", a="local.r8.exactexp", b="global.r1.exactexp",
             label="exact-exp diagnostic: local r8 vs global r1", source="paradox.tex '.0701 to .0205' / '.0749 to .0268'"),
        dict(id="p2_local8_vs_global8", set="paper", a="local.r8.p2", b="global.r8.p2",
             label="P2 on every key: local r8 vs global r8", source="paradox.tex 'close to global P2'"),
        dict(id="exact_global8_vs_random8", set="paper", a="global.r8.exactexp", b="random.r8.exactexp",
             label="exact-exp diagnostic: global r8 vs random r8", source="paradox.tex basis ordering"),
        dict(id="exact_random8_vs_r0", set="paper", a="random.r8.exactexp", b="anchor_only.r0",
             label="exact-exp diagnostic random r8 vs anchor only r0", source="paradox.tex 'random basis reproduces the r=0 baseline'"),
        dict(id="p2_vs_exact_local8", set="paper", a="local.r8.p2", b="local.r8.exactexp",
             label="every key, local r8: P2 vs exact exp", source="paradox.tex (.0695 vs .0205); = S14 p2all_vs_exactall"),
        dict(id="p2_vs_exact_global1", set="paper", a="global.r1.p2", b="global.r1.exactexp",
             label="every key, global r1: P2 vs exact exp", source="paradox.tex gap '.0105 to .0490' (start point)"),
    ]


if __name__ == "__main__":
    for name, pairs in (("pairs_b6_center.json", b6_pairs()), ("pairs_sec45.json", sec45_pairs()),
                        ("pairs_b6_metrics.json", metric_pairs())):
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(pairs, f, indent=1)
            f.write("\n")
        print(f"{name}: {len(pairs)} pairs")
