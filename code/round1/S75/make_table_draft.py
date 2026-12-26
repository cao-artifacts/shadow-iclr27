"""Draft appendix table of S75 (for S64) from results/round1/S75/aggregate.json -> appendix_table_draft.tex.

Rows: single anchor at m = N/128 (drop, zero-order, P2_r on the exact-set basis H, on the frozen global basis G, and the
full-history local reference L), four anchor rows at m = N/4 (the end-to-end operating point), standalone P2 against the
single-anchor gate. Columns per model: error at the same m, paired difference to the zero-order gate at equal storage
and at equal tight MACs (95% cluster-bootstrap CI). Resource columns at N = 16352 (tab:operator length of S09).
Usage: python3 code/round1/S75/make_table_draft.py [--agg results/round1/S75/aggregate.json] [--out ...tex]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def ci(s):
    e, (lo, hi) = s["estimate"], s["ci95"]
    f = lambda x: f"{x:+.4f}".replace("+", "+").replace("-", "-")
    return f"${f(e)}$ {{\\scriptsize $[{f(lo)},{f(hi)}]$}}"


def cell(ent):
    """Paired difference with its CI; a dagger when the matched zero-order gate is capped at m' = N (exact attention,
    its cost exceeds dense) on most windows, a double dagger when it is floored at m' = 1."""
    mark = "$^\\dagger$" if ent["capped"] >= 0.5 else ("$^\\ddagger$" if ent["floored"] >= 0.5 else "")
    return ci(ent["diff"]) + mark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agg", default=str(REPO / "results" / "round1" / "S75" / "aggregate.json"))
    ap.add_argument("--out", default=str(REPO / "results" / "round1" / "S75" / "appendix_table_draft.tex"))
    a = ap.parse_args()
    agg = json.load(open(a.agg))
    lv, mt, co = agg["levels"], agg["matched"], agg["costs"]
    N = 16352
    lines = [
        "% S75 draft (not in the paper yet): few-direction remainder next to the exact set at equal resources.",
        "% Source: results/round1/S75/aggregate.json (levels, matched, costs); test split, cluster bootstrap 2000, seed 202609102.",
        "\\begin{tabular}{@{}llrrlllll@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{per block, $N{=}16352$} & error & \\multicolumn{2}{c}{Llama-3.2-3B} & \\multicolumn{2}{c}{Qwen3-8B-Base} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
        "set & remainder & storage & MAC/dense & Llama / Qwen & $\\Delta$ equal storage & $\\Delta$ equal MAC & $\\Delta$ equal storage & $\\Delta$ equal MAC \\\\",
        "\\midrule",
    ]

    def gate_row(sel, tag, label_set, rem, label_rem):
        key = f"{sel}.{tag}.{rem}"
        c = co[f"N={N}|{key}"] if rem in ("zo", "drop") else co[f"N={N}|{key}"]
        cells = [label_set, label_rem, f"{c['storage_numbers']:,}".replace(",", "{,}"), f"{c['mac_over_dense']:.3f}"]
        err = f"{lv['llama|' + key]['estimate']:.4f} / {lv['qwen|' + key]['estimate']:.4f}"
        if rem.startswith("p2"):
            b, r = rem[2], rem.split(".r")[1]
            base = f"{sel}.{tag}.{b}.r{r}"
            dl = [cell(mt[f"llama|eq{ax}.{base}"]) for ax in ("B", "MAC")]
            dq = [cell(mt[f"qwen|eq{ax}.{base}"]) for ax in ("B", "MAC")]
        else:
            dl = dq = ["--", "--"]
        return " & ".join(cells + [err] + dl + dq) + " \\\\"

    for rem, lab in (("drop", "drop"), ("zo", "zero-order"), ("p2H.r1", "$P_2$, $r{=}1$, exact-set basis"),
                     ("p2H.r2", "$P_2$, $r{=}2$, exact-set basis"), ("p2H.r4", "$P_2$, $r{=}4$, exact-set basis"),
                     ("p2H.r8", "$P_2$, $r{=}8$, exact-set basis"), ("p2G.r1", "$P_2$, $r{=}1$, global basis"),
                     ("p2G.r8", "$P_2$, $r{=}8$, global basis"),
                     ("p2L.r8", "$P_2$, $r{=}8$, full-history local (reference)")):
        lines.append(gate_row("a1", "f0.007812", "1 anchor, $N/128$", rem, lab))
    lines.append("\\midrule")
    for rem, lab in (("zo", "zero-order"), ("p2H.r8", "$P_2$, $r{=}8$, exact-set basis"),
                     ("p2G.r1", "$P_2$, $r{=}1$, global basis"), ("p2G.r8", "$P_2$, $r{=}8$, global basis")):
        lines.append(gate_row("a4", "f0.250000", "4 anchors, $N/4$", rem, lab))
    lines.append("\\midrule")
    for b, r, lab in (("L", 8, "$P_2$, $r{=}8$, full-history local"), ("G", 1, "$P_2$, $r{=}1$, global basis"),
                      ("G", 8, "$P_2$, $r{=}8$, global basis")):
        key = f"solo.{b}.r{r}"
        c = co[f"N={N}|{key}"]
        base = f"a1.solo.{b}.r{r}"
        cells = ["none (every key)", lab, f"{c['storage_numbers']:,}".replace(",", "{,}"), f"{c['mac_over_dense']:.3f}",
                 f"{lv['llama|' + key]['estimate']:.4f} / {lv['qwen|' + key]['estimate']:.4f}"]
        cells += [cell(mt[f"llama|eq{ax}.{base}"]) for ax in ("B", "MAC")]
        cells += [cell(mt[f"qwen|eq{ax}.{base}"]) for ax in ("B", "MAC")]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "% Delta = error of the row minus the zero-order gate (same anchor rows) whose exact set m' gives the same "
              "per-block storage or tight MACs (window by window; paired 95% cluster-bootstrap CI); negative favours the row.",
              "% dagger: the matched gate reaches m' = N on most windows (the row costs more than dense attention), so the "
              "matched arm is exact attention; double dagger: m' = 1 (the gate cannot be made as cheap).", ""]
    Path(a.out).write_text("\n".join(lines))
    print(a.out)


if __name__ == "__main__":
    main()
