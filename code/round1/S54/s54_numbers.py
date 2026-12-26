#!/usr/bin/env python3
"""S54: every number that plan step S54 writes into the manuscript (efficiency statements in abstract, intro,
setup, gated, e2e, conclusion; App. G subsections app:timing and app:budget_long and their three tables), with
its source, and the three generated table blocks.

Sources (all produced by scripts under code/):
  results/round1/S37/aggregate.json     code/round1/S37/s37_aggregate.py: m_eps(N), alpha and CIs, fixed-m
                                        errors and ratios, question rows, table8 (MAC ratio at m_eps)
  results/round1/S37/consistency.json   code/round1/S37/s37_consistency.py: re-capture vs archive (16K control)
  results/round1/S37/prereg.json        written before the S37 run: input lengths, windows, decision rule
  results/round1/S37/pod_env_versions.json   S19 pod setup record of the S37 pod (GPU type)
  results/efficiency/microbench.json    code/efficiency/microbench_report.py (S45): component times, roofline
                                        ratios, gate_layer reference, attention share of prefill, validation
  results/efficiency/e2e_timing.json    code/efficiency/e2e_timing_extract.py (S45): e2e_r2 prefill times
  results/cost/cost_ledger.json         code/tools/cost_ledger.py (S09): fixed-m share, tab:app_cost ratios
  code/tools/cost_ledger.py             eq_app_cost_ours(): recomputes the MAC ratio at m_eps (cross-check)

Writes (default results/round1/S54/):
  s54_numbers.json   numbers: key -> {value, display, source}; tables: name -> LaTeX block; decision: rules
  tex/<name>.tex     the generated table blocks (tab_app_microbench, tab_app_e2e_timing, tab_app_budget_long)
Deterministic; a rerun is byte-identical.

  --apply-tex   replace the text between '% S54:BEGIN <name>' and '% S54:END <name>' in tex/appendix.tex by
                the generated block (the markers must exist)
  --check-tex   exit 1 if any generated block differs from the manuscript

Usage: python3 code/round1/S54/s54_numbers.py [--repo R] [--out DIR] [--apply-tex | --check-tex]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
SELS = ("first", "max4")
SELNAME = {"first": "1 anchor", "max4": "4 anchors"}
LAST = {"llama": 130944, "qwen": 32640}          # last filler window (input length - 64)
NUM = {}
DECISION = {}


# ------------------------------------------------------------------ display helpers
def f2(x):
    return f"{x:.2f}"


def f1(x):
    return f"{x:.1f}"


def fz(x, nd):
    s = f"{x:.{nd}f}"
    return s[1:] if s.startswith("0.") else s


def ci2(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def kilo(x):
    return f"{x / 1000:.1f}K"


def pct0(x):
    return f"{100 * x:.0f}\\%"


def put(key, value, display, source):
    NUM[key] = dict(value=value, display=display, source=source)
    return display


def rng(lo, hi, fmt):
    a, b = fmt(lo), fmt(hi)
    return a if a == b else f"{a} to {b}"


def load(repo, rel):
    with open(os.path.join(repo, rel)) as f:
        return json.load(f)


# ------------------------------------------------------------------ S37: long-history budget scaling
S37 = "results/round1/S37/aggregate.json"


def s37_numbers(repo):
    agg = load(repo, S37)
    sc = agg["scaling"]

    def akey(m, setname, sel, met, eps):
        return f"{m}|{setname}|{sel}.zero.{met}|eps{eps:g}|spec"

    # alpha table (primary fit and the two segments), decision rule of the S37 prereg (== S54 rule (a)/(b))
    cols = (("primary", "rel", 0.05), ("primary", "rel", 0.10), ("primary", "l2v", 0.01), ("primary", "l2v", 0.02),
            ("short_1K_16K", "rel", 0.05), ("long_16K_128K", "rel", 0.05))
    cells = {}
    for m in MODELS:
        for s in SELS:
            for (st, met, eps) in cols:
                k = akey(m, st, s, met, eps)
                r = sc.get(k)
                if r is None or r.get("alpha") is None or r.get("alpha_ci95") is None:
                    cells[(m, s, st, met, eps)] = None
                    continue
                a, ci = r["alpha"], r["alpha_ci95"]
                disp = f"{f2(a)} {ci2(ci)}"
                put(f"alpha.{m}.{s}.{st}.{met}{eps:g}", dict(alpha=a, ci95=ci, category=r["category"]), disp,
                    f"{S37} -> scaling['{k}'] alpha, alpha_ci95, category")
                cells[(m, s, st, met, eps)] = (a, ci, r["category"])
    # rule over every estimable cell of the main fit (4K up): upper end < 0.9 -> 'grows more slowly than N'
    main_cells = {k: v for k, v in cells.items() if k[2] == "primary" and v is not None}
    DECISION["alpha_main_all_upper_below_0.9"] = all(v[1][1] < 0.9 for v in main_cells.values())
    DECISION["alpha_main_categories"] = sorted({v[2] for v in main_cells.values()})
    DECISION["alpha_rule"] = ("S37 prereg (== S54 spec rule): linear if the CI contains 1 or its lower end >= 0.9 "
                              "(write a constant-factor saving); sublinear if the upper end < 0.9 (write the measured "
                              "alpha and its range); between otherwise")
    DECISION["llama_1K_16K_first_category"] = cells[("llama", "first", "short_1K_16K", "rel", 0.05)][2]
    DECISION["llama_1K_16K_max4_category"] = cells[("llama", "max4", "short_1K_16K", "rel", 0.05)][2]
    prim = [cells[(m, s, "primary", "rel", 0.05)] for m in MODELS for s in SELS]
    put("alpha.rel05.range_point", [min(p[0] for p in prim), max(p[0] for p in prim)],
        f"{f2(min(p[0] for p in prim))} to {f2(max(p[0] for p in prim))}",
        f"{S37} -> scaling[<m>|primary|<sel>.zero.rel|eps0.05|spec].alpha, min/max over 2 models x 2 selectors")
    dif = [abs(sc[akey(m, "primary", s, "rel", 0.05)]["alpha"] - sc[akey(m, "primary", s, "rel", 0.05)[:-4] + "s27"]["alpha"])
           for m in MODELS for s in SELS]
    put("alpha.rel05.s27_rule_maxdiff", max(dif), fz(math.ceil(max(dif) * 100) / 100, 2),
        f"{S37} -> scaling[<m>|primary|<sel>.zero.rel|eps0.05|spec vs |s27].alpha: max abs difference (rounded up)")
    put("alpha.rel05.ci_envelope", [min(p[1][0] for p in prim), max(p[1][1] for p in prim)],
        ci2([min(p[1][0] for p in prim), max(p[1][1] for p in prim)]),
        f"{S37} -> same keys, alpha_ci95: smallest lower end, largest upper end")
    # per-task spread (primary fit, rel .05)
    for m in MODELS:
        vals = []
        for t in ("fwe", "niah", "vt"):
            for s in SELS:
                r = sc[f"{m}|primary_task_{t}|{s}.zero.rel|eps0.05|spec"]
                vals.append(r["alpha"])
        put(f"alpha.pertask.{m}.range", [min(vals), max(vals)], f"{f2(min(vals))} to {f2(max(vals))}",
            f"{S37} -> scaling['{m}|primary_task_<fwe|niah|vt>|<first|max4>.zero.rel|eps0.05|spec'].alpha, min/max")

    # m_eps at rel .05 (all windows set; values for the text)
    for m in MODELS:
        for s in SELS:
            r = sc[akey(m, "all", s, "rel", 0.05)]
            for n in r["N"]:
                v = r["m_eps"][str(n)]
                put(f"meps.{m}.{s}.{n}", v, kilo(v), f"{S37} -> scaling['{akey(m, 'all', s, 'rel', 0.05)}'].m_eps['{n}']")
                put(f"meps_over_N.{m}.{s}.{n}", r["m_over_N"][str(n)],
                    fz(r["m_over_N"][str(n)], 3 if r["m_over_N"][str(n)] < 0.1 else 2),
                    f"{S37} -> scaling['{akey(m, 'all', s, 'rel', 0.05)}'].m_over_N['{n}']")
                if r["flag"][str(n)] != "ok":
                    raise SystemExit(f"censored m_eps {m} {s} {n}")

    # fixed m = 1024 (filler, zero, rel): values and paired ratios
    fm = agg["fixed_m"]
    for m in MODELS:
        for s in SELS:
            pts = fm[m][f"filler|{s}.zero.rel|m1024"]
            for n, p in pts.items():
                if not p["dense"]:
                    put(f"fixed1024.{m}.{s}.{n}", p["mean"], fz(p["mean"], 3),
                        f"{S37} -> fixed_m['{m}']['filler|{s}.zero.rel|m1024']['{n}'].mean")
    fr = agg["fixed_m_ratios"]
    for m, den in (("llama", 16384), ("qwen", 16384)):
        for s in SELS:
            k = f"{s}.zero.rel|m1024|{LAST[m]}/{den}"
            r = fr[m][k]
            put(f"ratio1024.{m}.{s}", dict(ratio=r["ratio"], ci95=r["ci95"]), f"{f2(r['ratio'])} {ci2(r['ci95'])}",
                f"{S37} -> fixed_m_ratios['{m}']['{k}']")
    rule = agg["fixed_m_rule"]["llama"]
    DECISION["fixed_m_rule_triggered"] = rule["triggered"]
    DECISION["fixed_m_rule"] = rule["rule"]

    # question rows
    q = agg["question"]
    for m in MODELS:
        for n, v in q[m]["per_N"].items():
            t = v["m_to_target_a4|max4"]
            put(f"q.mtarget.{m}.max4.{n}", t["m_over_N"], fz(t["m_over_N"], 2),
                f"{S37} -> question['{m}'].per_N['{n}']['m_to_target_a4|max4'].m_over_N")
            if v["m_to_target_a4|first"]["flag"] != "right":
                raise SystemExit("first reaches the target: text says it does not")
            put(f"q.target.{m}", t["target"], fz(t["target"], 3),
                f"{S37} -> question['{m}'].per_N[*]['m_to_target_a4|max4'].target")
            put(f"q.m1024.{m}.first.{n}", v["first.zero.rel_q|m1024"]["mean"], fz(v["first.zero.rel_q|m1024"]["mean"], 2),
                f"{S37} -> question['{m}'].per_N['{n}']['first.zero.rel_q|m1024'].mean")
    DECISION["q_first_never_reaches_target"] = all(
        v["m_to_target_a4|first"]["flag"] == "right" for m in MODELS for v in q[m]["per_N"].values())
    short = [q[m]["per_N"][n]["m_to_target_a4|max4"]["m_over_N"] for m in MODELS for n in ("4064", "8160", "16352")]
    put("q.mtarget.max4.upto16k.range", [min(short), max(short)], f"{fz(min(short), 2)}N and {fz(max(short), 2)}N",
        f"{S37} -> question[<m>].per_N[4064|8160|16352]['m_to_target_a4|max4'].m_over_N, min/max over both models")

    # table8: MAC ratio (eq:app_cost_ours) at m_eps, rel .05, per block
    sys.path.insert(0, os.path.join(repo, "code", "tools"))
    import cost_ledger as cl  # noqa: E402
    t8 = agg["table8"]
    for m in MODELS:
        for s, na in (("first", 1), ("max4", 4)):
            k = f"{s}(n_a={na})|rel0.05"
            for n, v in t8[m][k].items():
                n_i = int(n)
                dense = 64 * 128 * n_i + 1056 * 128
                rec = cl.eq_app_cost_ours(n_i, v["m_eps"], na) / dense
                if abs(rec - v["mac_ratio_at_m_eps"]) > 6e-5:
                    raise SystemExit(f"table8 MAC ratio mismatch {m} {k} {n}: {rec} vs {v['mac_ratio_at_m_eps']}")
                put(f"mac_at_meps.{m}.{s}.{n}", v["mac_ratio_at_m_eps"], fz(v["mac_ratio_at_m_eps"], 2),
                    f"{S37} -> table8['{m}']['{k}']['{n}'].mac_ratio_at_m_eps (== cost_ledger.eq_app_cost_ours / dense)")
                put(f"mac_at_N4.{s}.{n}", v["mac_ratio_at_N4"], fz(v["mac_ratio_at_N4"], 2),
                    f"{S37} -> table8['{m}']['{k}']['{n}'].mac_ratio_at_N4")
    led = load(repo, "results/cost/cost_ledger.json")["fixed_m_share"]
    for na in (1, 4):
        v = led[f"n_a={na}"]["value"]
        put(f"fixed_m_share.n_a{na}", v, fz(v, 3), f"results/cost/cost_ledger.json -> fixed_m_share['n_a={na}'].value")

    # inputs, windows, re-capture check
    pre = load(repo, "results/round1/S37/prereg.json")
    for m, key in (("llama", "main_llama"), ("qwen", "main_qwen")):
        mm = re.search(r"\((\d{1,3}(?:,\d{3})+) tokens", pre["data"][key])
        n_in = int(mm.group(1).replace(",", ""))
        put(f"input_len.{m}", n_in, f"{n_in:,}".replace(",", "{,}"),
            f"results/round1/S37/prereg.json -> data.{key}")
        prim = pre["windows"][f"{m}_{'128k' if m == 'llama' else '32k'}_filler_primary"]
        if prim[-1] != n_in - 64 or prim[-1] != LAST[m]:
            raise SystemExit("last filler window != input length - 64")
        put(f"last_window.{m}", prim[-1], f"{prim[-1]:,}".replace(",", "{,}"),
            f"results/round1/S37/prereg.json -> windows.{m}_*_filler_primary[-1]")
    con = load(repo, "results/round1/S37/consistency.json")
    mx = max(con["models"][m]["max_abs_diff"] for m in MODELS)
    ok = all(con["models"][m]["qkv_all_bit_equal"] and con["models"][m]["fingerprints"] == con["models"][m]["fingerprints_equal"]
             and con["models"][m]["windows_pass"] == con["models"][m]["windows_compared"] for m in MODELS)
    if not ok or mx > 1e-10 + 1e-15:
        raise SystemExit("S37 consistency not as stated")
    put("recapture.max_abs_diff", mx, "10^{-10}",
        "results/round1/S37/consistency.json -> models.<m>.max_abs_diff (max over both models <= 1e-10); "
        "qkv_all_bit_equal, fingerprints_equal == fingerprints")
    gpu = load(repo, "results/round1/S37/pod_env_versions.json")["gpu_torch"][0]
    put("s37.gpu", gpu, "H200" if "H200" in gpu else gpu, "results/round1/S37/pod_env_versions.json -> gpu_torch[0]")
    return agg, cells


def tab_budget_long(cells):
    colhead = ["rel .05", "rel .10", "L2/Vmax .01", "L2/Vmax .02", "rel .05, 1K--16K", "rel .05, 16K--128K"]
    order = (("primary", "rel", 0.05), ("primary", "rel", 0.10), ("primary", "l2v", 0.01), ("primary", "l2v", 0.02),
             ("short_1K_16K", "rel", 0.05), ("long_16K_128K", "rel", 0.05))
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{\\textbf{Exponent $\\alpha$ of $m_\\varepsilon(N) \\propto N^{\\alpha}$ on long synthetic inputs} "
        "(zero-order remainder; least-squares fit over the filler windows, 95\\% cluster-bootstrap intervals over the 24 "
        "inputs). The first four columns fit $N$ from 4K to 128K on Llama-3.2-3B and from 4K to 32K on Qwen3-8B-Base, one "
        "column per error target; the last two split the relative-L2 fit at 16K, with the windows at 1K and 2K included. "
        "A dash marks a range that the Qwen3-8B-Base inputs do not reach. The intervals describe resampling of the "
        "inputs only.}",
        "\\label{tab:app_budget_long}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}ll" + "c" * len(order) + "@{}}",
        "\\toprule",
        " & & " + " & ".join(colhead) + " \\\\",
        "\\midrule",
    ]
    for m in MODELS:
        for s in SELS:
            row = [NAME[m] if s == "first" else "", SELNAME[s] + (" row" if s == "first" else " rows")]
            for st, met, eps in order:
                c = cells.get((m, s, st, met, eps))
                row.append("--" if c is None else f"{f2(c[0])} {ci2(c[1])}")
            lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ S45: measured times
MB = "results/efficiency/microbench.json"
E2E = "results/efficiency/e2e_timing.json"


def s45_numbers(repo):
    mb = load(repo, MB)
    rows = mb["rows"]
    hl = mb["headline"]

    def row(mk, N, L, m, v):
        r = [x for x in rows if x["model_key"] == mk and x["N"] == N and x["L"] == L and x["m"] == m and x["variant"] == v]
        assert len(r) == 1, (mk, N, L, m, v)
        return r[0]

    gpu = mb["env"][0]["gpu"]
    put("mb.gpu", gpu, "H100 (80 GB HBM3)" if "H100 80GB HBM3" in gpu else gpu, f"{MB} -> env[0].gpu")
    put("mb.reps", mb["rows"][0]["n_reps"], str(mb["rows"][0]["n_reps"]), f"{MB} -> rows[*].n_reps")
    # at the paper's operating point L = 32, m = N/4
    for mk in MODELS:
        for N in (16384, 131072):
            for v in ("a1", "a4", "prog4"):
                h = hl[f"{mk}|N={N}|L=32|{v}"]
                src = f"{MB} -> headline['{mk}|N={N}|L=32|{v}']"
                put(f"hl.{mk}.{N}.{v}.layer", h["pipeline_over_dense"], f"{h['pipeline_over_dense']:.0f}", src + ".pipeline_over_dense")
                put(f"hl.{mk}.{N}.{v}.select", h["selection_over_dense"], f1(h["selection_over_dense"]), src + ".selection_over_dense")
                put(f"hl.{mk}.{N}.{v}.topk", h["topk_alone_over_dense"],
                    f"{h['topk_alone_over_dense']:.2f}" if h["topk_alone_over_dense"] < 1 else f1(h["topk_alone_over_dense"]),
                    src + ".topk_alone_over_dense")
                put(f"hl.{mk}.{N}.{v}.gather", h["gather_over_dense"], f1(h["gather_over_dense"]), src + ".gather_over_dense")
                put(f"hl.{mk}.{N}.{v}.bytes_union", h["gathered_bytes_over_dense_bytes_best"],
                    f2(h["gathered_bytes_over_dense_bytes_best"]), src + ".gathered_bytes_over_dense_bytes_best")
                put(f"hl.{mk}.{N}.{v}.bytes_exec", h["gathered_bytes_over_dense_bytes_executed"],
                    f1(h["gathered_bytes_over_dense_bytes_executed"]), src + ".gathered_bytes_over_dense_bytes_executed")
            r = row(mk, N, 32, "N/4", "a1")
            put(f"dense_best.{mk}.{N}", dict(ms=r["dense_best_ms"], backend=r["dense_best_backend"]),
                f"{r['dense_best_backend']} {r['dense_best_ms']:.1f} ms", f"{MB} -> rows[{mk},{N},L=32,N/4,a1].dense_best_*")
    # ranges quoted in the text
    v128 = [hl[f"{mk}|N=131072|L=32|a1"]["topk_alone_over_dense"] for mk in MODELS]
    put("hl.128k.topk.range", v128, rng(min(v128), max(v128), lambda x: f1(x)),
        f"{MB} -> headline[<m>|N=131072|L=32|a1].topk_alone_over_dense")
    g128 = [hl[f"{mk}|N=131072|L=32|a4"]["gather_over_dense"] for mk in MODELS]
    put("hl.128k.gather.range", g128, rng(min(g128), max(g128), f1), f"{MB} -> headline[<m>|N=131072|L=32|a4].gather_over_dense")
    l128 = [hl[f"{mk}|N=131072|L=32|a4"]["pipeline_over_dense"] for mk in MODELS]
    put("hl.128k.layer.range", l128, rng(min(l128), max(l128), lambda x: f"{x:.0f}"),
        f"{MB} -> headline[<m>|N=131072|L=32|a4].pipeline_over_dense")
    bu = [hl[f"{mk}|N=16384|L=32|a4"]["gathered_bytes_over_dense_bytes_best"] for mk in MODELS]
    put("hl.16k.bytes_union.range", bu, rng(min(bu), max(bu), f2), f"{MB} -> headline[<m>|N=16384|L=32|a4].gathered_bytes_over_dense_bytes_best")
    be = [hl[f"{mk}|N=16384|L=32|a4"]["gathered_bytes_over_dense_bytes_executed"] for mk in MODELS]
    put("hl.16k.bytes_exec.range", be, rng(min(be), max(be), f1), f"{MB} -> headline[<m>|N=16384|L=32|a4].gathered_bytes_over_dense_bytes_executed")
    # progressive vs four-anchor union (same m, L = 32, N/4, all N from 16K up)
    sel_r, gat_r, lay = [], [], []
    for mk in MODELS:
        for N in (16384, 32768, 65536, 131072):
            a4, p4 = row(mk, N, 32, "N/4", "a4"), row(mk, N, 32, "N/4", "prog4")
            sel_r.append(p4["roofline_components"]["selection"]["measured_ms"] / a4["roofline_components"]["selection"]["measured_ms"])
            gat_r.append(p4["roofline_components"]["gather"]["measured_ms"] / a4["roofline_components"]["gather"]["measured_ms"])
            lay.append(p4["pipeline_over_dense_best"])
    sel16 = [row(mk, 16384, 32, "N/4", "prog4")["roofline_components"]["selection"]["measured_ms"]
             / row(mk, 16384, 32, "N/4", "a4")["roofline_components"]["selection"]["measured_ms"] for mk in MODELS]
    put("prog.select_over_a4.16k", sel16, rng(min(sel16), max(sel16), f1),
        f"{MB} -> rows[L=32,N=16384,N/4]: prog4 / a4 roofline_components.selection.measured_ms")
    put("prog.gather_over_a4", [min(gat_r), max(gat_r)], rng(min(gat_r), max(gat_r), lambda x: f"{x:.0f}"),
        f"{MB} -> rows[L=32,N>=16K,N/4]: prog4 / a4 roofline_components.gather.measured_ms")
    put("prog.layer_over_dense", [min(lay), max(lay)], rng(min(lay), max(lay), lambda x: f"{x:.0f}"),
        f"{MB} -> rows[L=32,N>=16K,N/4,prog4].pipeline_over_dense_best")
    # roofline: four components always > 3x their bound; selection closest (L = 32, a4, N >= 32K)
    comp_min = min(r["roofline_components"][c]["ratio_to_worst"] for r in rows for c in ("anchor", "gather", "remainder", "attention"))
    put("roof.components_min", comp_min, "three", f"{MB} -> rows[*].roofline_components.<anchor|gather|remainder|attention>.ratio_to_worst, min over 240 rows (> 3)")
    if not comp_min > 3:
        raise SystemExit("component roofline claim fails")
    sa = [r["roofline_components"]["selection"]["ratio_to_worst"] for r in rows if r["L"] == 32 and r["variant"] == "a4" and r["N"] >= 32768]
    put("roof.select_a4_from32k", [min(sa), max(sa)], rng(min(sa), max(sa), f1),
        f"{MB} -> rows[L=32,a4,N>=32768].roofline_components.selection.ratio_to_worst")
    sb = [r["roofline_components"]["selection"]["ratio_to_worst"] for r in rows if r["L"] == 32 and r["variant"] == "a4" and r["N"] < 32768]
    DECISION["select_a4_below_32k_min_ratio"] = min(sb)
    if not min(sb) > max(sa):
        raise SystemExit("selection closest from 32K claim fails")
    put("mb.n_rows", len(rows), str(len(rows)), f"{MB} -> len(rows)")
    # rule (c)/(d): is any timed configuration faster than dense?
    faster = sorted((r for r in rows if r["pipeline_over_dense_best"] < 1), key=lambda r: r["pipeline_over_dense_best"])
    DECISION["faster_than_dense_rows"] = [dict(model=r["model_key"], N=r["N"], L=r["L"], m=r["m"], variant=r["variant"],
                                               ratio=r["pipeline_over_dense_best"]) for r in faster]
    DECISION["timing_rule"] = ("(c) at the operating point (L=32, m=N/4) every selector is slower than the fastest dense "
                               "kernel -> report measured multiples; key-pair count is not a measured saving. (d) the only "
                               "configurations below the dense time are listed in faster_than_dense_rows; they are reported "
                               "with their conditions, without the word speedup (positioning A)")
    if {(r["N"], r["L"], r["m"], r["variant"]) for r in faster} != {(131072, 128, "1024", "a1")}:
        raise SystemExit("faster-than-dense rows changed: " + str(DECISION["faster_than_dense_rows"]))
    fr = {r["model_key"]: r["pipeline_over_dense_best"] for r in faster}
    put("faster.ratio.llama", fr["llama"], f2(fr["llama"]), f"{MB} -> rows[llama,131072,L=128,m=1024,a1].pipeline_over_dense_best")
    put("faster.ratio.qwen", fr["qwen"], f2(fr["qwen"]), f"{MB} -> rows[qwen,131072,L=128,m=1024,a1].pipeline_over_dense_best")
    op = [r["pipeline_over_dense_best"] for r in rows if r["L"] == 32 and r["m"] == "N/4"]
    DECISION["operating_point_min_layer_over_dense"] = min(op)
    if not min(op) > 1:
        raise SystemExit("an operating-point row is faster than dense")
    # validation of the timed code path
    vs = mb["validation_summary"]
    put("val.bf16.max", vs["bf16_pipeline_rel_fro_max"], f"{vs['bf16_pipeline_rel_fro_max'] * 1e3:.1f} \\times 10^{{-3}}",
        f"{MB} -> validation_summary.bf16_pipeline_rel_fro_max")
    put("val.bf16.yard", vs["yardstick_bf16_sdpa_rel_fro"], f"{vs['yardstick_bf16_sdpa_rel_fro'] * 1e3:.1f} \\times 10^{{-3}}",
        f"{MB} -> validation_summary.yardstick_bf16_sdpa_rel_fro")
    # fp32 reference (the e2e implementation)
    for mk in MODELS:
        g = [x for x in mb["gate_layer_reference"] if x["model"] == mk and x["N"] == 16384 and x["L"] == 32 and x["m"] == "N/4" and x["variant"] == "a4"]
        assert len(g) == 1
        g = g[0]
        put(f"ref.{mk}.ms", g["ms"]["median"], f"{g['ms']['median']:.0f}", f"{MB} -> gate_layer_reference[{mk},16384,L=32,N/4,a4].ms.median")
        put(f"ref.{mk}.over_dense", g["over_dense_best"], f"{g['over_dense_best']:.0f}", f"{MB} -> gate_layer_reference[{mk},16384,L=32,N/4,a4].over_dense_best")
        nl = {"llama": 28, "qwen": 36}[mk]
        put(f"ref.{mk}.times_layers", g["ms"]["median"] * nl / 1000, f1(g["ms"]["median"] * nl / 1000),
            f"{MB} -> gate_layer_reference[{mk},16384,L=32,N/4,a4].ms.median x {nl} layers / 1000")
    # attention share of the exact prefill (time) and the bounds
    for mk in MODELS:
        a = mb["attention_share_of_prefill"]["rows"][NAME[mk]]
        src = f"{MB} -> attention_share_of_prefill.rows['{NAME[mk]}']"
        put(f"share.{mk}", a["attention_share"], pct0(a["attention_share"]), src + ".attention_share")
        c = a["prefill_time_ratio_if_attention_cost_c"]["c=0.392"]
        put(f"share.{mk}.kp_bound", 1 - c, pct0(1 - c), src + ".prefill_time_ratio_if_attention_cost_c['c=0.392'] (1 - value)")
    return mb


def tab_microbench(mb):
    lab = {"a1": "1 anchor", "a4": "4 anchors$^\\dagger$", "prog4": "progressive"}
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{\\textbf{Measured times of one gated layer in our unfused implementation}, in milliseconds, at "
        "$L = 32$ and $m = N/4$: one H100 (80 GB HBM3), batch 1, bf16 random inputs with the query and key-value head "
        "counts of each model, CUDA events, medians of 20 runs after 2 warm-up runs. Dense is the fastest dense kernel with a "
        "causal mask that we timed. The components are the anchor rows (scores and softmax), the selection (combining the anchor "
        "rows and the top-$m$ selection), the gather of the exact keys and values, the remainder states, and the "
        "attention over the exact set, the causal block and the remainder key; the last column is the whole layer, "
        "including the rows before the first gated block, divided by the dense time. $^\\dagger$~Looks ahead within "
        "the block; the progressive selector is strictly causal. These are times of an unfused reference written to "
        "measure error, not of a deployable kernel.}",
        "\\label{tab:app_microbench}",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "Model & Selector & $N$ & Dense & Anchor & Select & Gather & Remainder & Exact attn. & Layer / dense \\\\",
        "\\midrule",
    ]
    rows = mb["rows"]
    for mk in MODELS:
        first = True
        for N in (16384, 131072):
            for v in ("a1", "a4", "prog4"):
                r = [x for x in rows if x["model_key"] == mk and x["N"] == N and x["L"] == 32 and x["m"] == "N/4" and x["variant"] == v][0]
                cr = r["roofline_components"]
                cells = [NAME[mk] if first else "", lab[v], f"{N // 1024}K", f1(r["dense_best_ms"])]
                cells += [f1(cr[k]["measured_ms"]) for k in ("anchor", "selection", "gather", "remainder", "attention")]
                cells.append(f1(r["pipeline_over_dense_best"]))
                lines.append(" & ".join(cells) + " \\\\")
                first = False
        if mk == "llama":
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    return "\n".join(lines)


E2E_ARMS = (("exact", "Exact attention", "--"), ("fixed_mean_1/4", "1 anchor", "$N/4$"),
            ("fixed_mean_1/4@a4", "4 anchors", "$N/4$"), ("fixed_mean_1/8@a4", "4 anchors", "$N/8$"),
            ("fixed_drop_1/8@a4", "4 anchors, drop", "$N/8$"), ("fixed_mean_1/32@a4", "4 anchors", "$N/32$"),
            ("tail_mean_0.05@a4", "4 anchors, tail $\\tau{=}.05$", "adaptive"),
            ("tail_mean_0.1@a4", "4 anchors, tail $\\tau{=}.1$", "adaptive"))


def e2e_numbers(repo):
    et = load(repo, E2E)
    R = {(r["model"], r["arm"], r["gpu"]): r for r in et["rows"] if r["subset"] == "N16384"}
    ns = [R[(NAME[m], a, g)]["n_units"] for m in MODELS for a, _, _ in E2E_ARMS for g in ("H100", "H200")]
    put("e2e.n.range", [min(ns), max(ns)], f"{min(ns)} to {max(ns)}", f"{E2E} -> rows[subset=N16384].n_units, min/max")
    for m in MODELS:
        for a in ("exact", "fixed_mean_1/4@a4"):
            v = R[(NAME[m], a, "H100")]["prefill_s"]["median"]
            put(f"e2e.{m}.{a}.H100", v, f"{v:.3f}" if v < 1 else (f1(v) if v >= 10 else f"{v:.2f}"),
                f"{E2E} -> rows[{NAME[m]},{a},H100,N16384].prefill_s.median")
        ex = R[(NAME[m], "exact", "H100")]["prefill_s"]["median"]
        a4 = R[(NAME[m], "fixed_mean_1/4@a4", "H100")]["prefill_s"]["median"]
        put(f"e2e.{m}.ratio", a4 / ex, f"{a4 / ex:.0f}", f"{E2E} -> prefill_s.median fixed_mean_1/4@a4 / exact (H100, N16384)")
        put(f"e2e.{m}.peak.exact", R[(NAME[m], "exact", "H100")]["peak_allocated_bytes"]["median"] / 2 ** 30,
            f1(R[(NAME[m], "exact", "H100")]["peak_allocated_bytes"]["median"] / 2 ** 30),
            f"{E2E} -> rows[{NAME[m]},exact,H100].peak_allocated_bytes.median / 2^30")
        put(f"e2e.{m}.peak.a4", R[(NAME[m], "fixed_mean_1/4@a4", "H100")]["peak_allocated_bytes"]["median"] / 2 ** 30,
            f1(R[(NAME[m], "fixed_mean_1/4@a4", "H100")]["peak_allocated_bytes"]["median"] / 2 ** 30),
            f"{E2E} -> rows[{NAME[m]},fixed_mean_1/4@a4,H100].peak_allocated_bytes.median / 2^30")
    return et, R


def tab_e2e_timing(R, nrange):
    def t(x):
        return f"{x:.2f}" if x < 1 else f1(x)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{\\textbf{Prefill times recorded with the end-to-end run} of \\cref{tab:app_e2e_breakdown}: medians in "
        f"seconds over the synthetic inputs of 16,384 tokens on each GPU type ({nrange} inputs per arm and GPU), and the "
        "peak allocated GPU memory in GiB, model weights included. Every gated arm runs our fp32 reference "
        "implementation of the gated layer and also computes a bf16 reference output in every layer for the per-layer "
        "error; the exact arm computes neither. The times describe that reference implementation, not the "
        "representation, and are not times to first token.}",
        "\\label{tab:app_e2e_timing}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}llrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Llama-3.2-3B} & \\multicolumn{3}{c}{Qwen3-8B-Base} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
        "Arm & $m$ & H100 & H200 & GiB & H100 & H200 & GiB \\\\",
        "\\midrule",
    ]
    for a, name, mm in E2E_ARMS:
        cells = [name, mm]
        for m in MODELS:
            cells += [t(R[(NAME[m], a, "H100")]["prefill_s"]["median"]), t(R[(NAME[m], a, "H200")]["prefill_s"]["median"]),
                      f1(R[(NAME[m], a, "H100")]["peak_allocated_bytes"]["median"] / 2 ** 30)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ tex blocks
def marker(name):
    return (f"% S54:BEGIN {name} (generated by code/round1/S54/s54_numbers.py --apply-tex; edit the script, not this block)",
            f"% S54:END {name}")


def apply_or_check(repo, tables, apply):
    p = os.path.join(repo, "tex", "appendix.tex")
    s = open(p).read()
    bad = []
    for name, body in tables.items():
        b, e = marker(name)
        i, j = s.find(b), s.find(e)
        if i < 0 or j < 0:
            bad.append(f"{name}: markers missing")
            continue
        cur = s[i + len(b) + 1: j]
        want = body + "\n"
        if cur != want:
            if apply:
                s = s[:i + len(b) + 1] + want + s[j:]
            else:
                bad.append(f"{name}: block differs from the generated one")
    if apply:
        open(p, "w").write(s)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply-tex", action="store_true")
    g.add_argument("--check-tex", action="store_true")
    a = ap.parse_args()
    repo = a.repo
    out = a.out or os.path.join(repo, "results", "round1", "S54")
    _, cells = s37_numbers(repo)
    mb = s45_numbers(repo)
    et, R = e2e_numbers(repo)
    tables = dict(tab_app_budget_long=tab_budget_long(cells), tab_app_microbench=tab_microbench(mb),
                  tab_app_e2e_timing=tab_e2e_timing(R, NUM["e2e.n.range"]["display"]))
    os.makedirs(os.path.join(out, "tex"), exist_ok=True)
    doc = dict(step="S54", generated_by="code/round1/S54/s54_numbers.py",
               sources=[S37, "results/round1/S37/consistency.json", "results/round1/S37/prereg.json",
                        "results/round1/S37/pod_env_versions.json", MB, E2E, "results/cost/cost_ledger.json",
                        "code/tools/cost_ledger.py"],
               decision=DECISION, numbers=dict(sorted(NUM.items())), tables=tables)
    with open(os.path.join(out, "s54_numbers.json"), "w") as f:
        json.dump(doc, f, indent=1, sort_keys=False)
        f.write("\n")
    for name, body in tables.items():
        with open(os.path.join(out, "tex", name + ".tex"), "w") as f:
            f.write(body + "\n")
    print(f"{len(NUM)} numbers, {len(tables)} tables -> {out}")
    if a.apply_tex or a.check_tex:
        bad = apply_or_check(repo, tables, a.apply_tex)
        for b in bad:
            print("TEX:", b)
        if bad:
            return 1
        print("tex blocks", "applied" if a.apply_tex else "match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
