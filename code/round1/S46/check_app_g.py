#!/usr/bin/env python3
"""S46 acceptance checks on the manuscript: Appendix G (tex/appendix.tex, app:cost_ledger with the S46 blocks
app:traffic_model and app:budget_scaling) and the pointer sentence of tex/gated.tex.

  (1) tab:app_cost rows == code/tools/cost_ledger.py tab_app_cost() LaTeX rows (strict); eq:app_cost_ours at
      N=16384, m=N/4, n_a=4 == 45,768,736 == the 45.8 M cell
  (2) Proposition E: tests_cost_propE.test_draft (S30) run on the landed App G text -> every roofline number
      and the fallback sentence are present and equal results/efficiency/roofline.json
  (3) budget-scaling subsection: every quoted number == results/round1/S46/app_g_numbers.json (which is built
      from results/round1/S27/aggregate.json); wording follows the preregistered decision rule of S27
      (proportional / too_short; 'sublinear' only where no interval contains 1)
  (4) prefill-share sentence: shares .333/.258 and bounds X, Y agree to two significant digits, and the
      sentence names the key-pair account; .047/.094 == fixed_m_share
  (5) gated.tex pointer sentence present, refers to app:budget_scaling, numbers == app_g_numbers
  (6) scope rules: the S27 sentences only in App G (not in e2e.tex / gated.tex / intro.tex); intro.tex has no
      prefill-share sentence (positioning A); setup.tex (8n_a+4)N + 256m == cost_ledger text_claims
  (7) 'speedup' anywhere in tex/ only in the allowed negative / conditional phrases
  (8) figure: tex includes figures/fig_app_budget_scaling.pdf, the file exists, figures/make_appendix_figures.py
      defines and calls fig_app_budget_scaling

Usage: python3 code/round1/S46/check_app_g.py [--repo R] [--numbers JSON] [--out DIR]
Exit 0 = all PASS.  Writes DIR/check_app_g.json (and the App G extract that (2) reads).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(name=name, ok=bool(ok), detail=detail))
    print(f"{name}: {detail} -> {'PASS' if ok else 'FAIL'}")


def flat(s):
    s = "\n".join(line for line in s.split("\n") if not line.lstrip().startswith("%"))
    return re.sub(r"\s+", " ", s)


def block(s, start, end_pats):
    i = s.index(start)
    ends = [s.find(p, i + len(start)) for p in end_pats]
    ends = [e for e in ends if e > 0]
    return s[i:min(ends) if ends else len(s)]


def two_sig(display, value, scale=1.0):
    """display (e.g. '.33', '20\\%') agrees with value to two significant digits"""
    x = float(display.replace("\\%", "")) / scale
    from math import floor, log10
    e = floor(log10(abs(value))) - 1
    return round(value / 10 ** e) == round(x / 10 ** e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--numbers", default=None, help="app_g_numbers.json (default results/round1/S46/app_g_numbers.json)")
    ap.add_argument("--out", default=None, help="directory for check_app_g.json and the App G extract")
    a = ap.parse_args()
    repo = a.repo
    sys.path.insert(0, os.path.join(repo, "code", "tools"))
    import cost_ledger as cl  # noqa: E402
    nb = json.load(open(a.numbers or os.path.join(repo, "results", "round1", "S46", "app_g_numbers.json")))["numbers"]
    D = {k: v["display"] for k, v in nb.items()}
    V = {k: v["value"] for k, v in nb.items()}
    out = a.out or os.path.join(repo, "results", "round1", "S46")
    os.makedirs(out, exist_ok=True)

    tex = {f: open(os.path.join(repo, "tex", f)).read() for f in os.listdir(os.path.join(repo, "tex")) if f.endswith(".tex")}
    app = tex["appendix.tex"]
    appg = block(app, r"\label{app:cost_ledger}", [r"\section{"])
    appg_f = flat(appg)
    bs = flat(block(app, r"\label{app:budget_scaling}", [r"\section{", r"\subsection{", "% S46:END"]))
    neither = flat(block(app, r"\paragraph{What neither account includes.}", [r"\begin{table}", r"\subsection{", r"\section{"]))

    # (1) table 8 and eq:app_cost_ours
    rows = cl.tab_app_cost()["latex_rows"]
    body = block(app, r"\label{tab:app_cost}", [r"\bottomrule"]).split(r"\midrule")[1]
    tex_rows = [ln.strip() for ln in body.split("\n") if ln.strip()]
    check("(1) tab:app_cost rows == cost_ledger.py", tex_rows == [r.strip() for r in rows], f"{len(tex_rows)} rows")
    eq = cl.eq_app_cost_ours(16384, 4096, 4)
    check("(1) eq:app_cost_ours(16384, N/4, 4) == 45,768,736 == table cell 45.8 M",
          eq == 45768736 == V["eq_app_cost_ours_16384_a4"] and "45.8 M" in tex_rows[1], f"{eq:,}")
    check("(1) numbers file tab rows == script", V["tab_app_cost_latex_rows"] == rows, "")

    # (2) Proposition E through the S30 test
    extract = os.path.join(out, "appendix_G_extract.tex")
    with open(extract, "w") as f:
        f.write(appg)
    import tests_cost_propE as tp  # noqa: E402
    led = json.load(open(os.path.join(repo, "results", "efficiency", "roofline.json")))
    n0 = len(tp.FAILS)
    tp.test_draft(led, extract)
    check("(2) Proposition E numbers and conditions in App G == roofline.json (tests_cost_propE.test_draft)",
          len(tp.FAILS) == n0 and r"\label{prop:cost}" in appg and r"\label{app:traffic_model}" in appg,
          f"S30 draft checks failed: {tp.FAILS[n0:]}")
    # the landed text is the S30 draft verbatim (only its \paragraph heading became the \subsection heading)
    d = open(os.path.join(repo, "results", "round1", "S30", "propE_draft.tex")).read()
    dbody = "\n".join(ln for ln in d.split("\n") if not ln.startswith("%")).strip("\n").split("\n", 1)[1]
    head = "\\subsection{A traffic model for a fused kernel}\\label{app:traffic_model}\n\n"
    i0 = app.find(head)
    check("(2) landed Proposition E == results/round1/S30/propE_draft.tex (heading aside)",
          i0 >= 0 and app[i0 + len(head): i0 + len(head) + len(dbody)] == dbody, "")
    # Prop E sits after tab:app_cost and before the budget-scaling subsection
    i_tab, i_prop, i_bs = app.index(r"\label{tab:app_cost}"), app.index(r"\label{prop:cost}"), app.index(r"\label{app:budget_scaling}")
    check("(2) order: tab:app_cost < prop:cost < app:budget_scaling", i_tab < i_prop < i_bs, "")

    # (3) budget-scaling subsection
    exp = []
    for m, name in (("llama", "Llama-3.2-3B"), ("qwen", "Qwen3-8B-Base")):
        pass
    exp += [f"the slope is {D['alpha.rel05.llama.first']} with the block-first anchor and {D['alpha.rel05.llama.max4']} with four anchor rows",
            f"On Qwen3-8B-Base the slopes are {D['alpha.rel05.qwen.first']} and {D['alpha.rel05.qwen.max4']}; both intervals cross the 0.8 boundary, so four octaves are too short to call this growth sublinear, although neither interval contains 1",
            f"falls only from {D['m_over_N.rel05.llama.max4.N1024']} to {D['m_over_N.rel05.llama.max4.N16320']} of the history on Llama-3.2-3B and from {D['m_over_N.rel05.qwen.max4.N1024']} to {D['m_over_N.rel05.qwen.max4.N16320']} on Qwen3-8B-Base",
            f"{D['l2v03.qwen.first.m_eps_range']} keys suffice at every length on Qwen3-8B-Base",
            f"$N^{{{D['alpha.l2v03.qwen.first'].split()[0]}}}$ [{D['alpha.l2v03.qwen.first'].split('[')[1]} with one anchor row and $N^{{{D['alpha.l2v03.qwen.max4'].split()[0]}}}$ [{D['alpha.l2v03.qwen.max4'].split('[')[1]} with four",
            f"the smallest grid budget, {D['grid_smallest_budget']} keys, already meets this level at {D['l2v03.left_censored.llama.first']} of the 6 lengths with one anchor row and at {D['l2v03.left_censored.llama.max4']} with four, so the exponent is not estimable with four rows",
            f"raises the slopes to {D['alpha.l2v01.llama.first'].split()[0]} and {D['alpha.l2v01.llama.max4'].split()[0]} on Llama-3.2-3B and to {D['alpha.l2v01.qwen.first'].split()[0]} and {D['alpha.l2v01.qwen.max4'].split()[0]} on Qwen3-8B-Base",
            f"of {D['onorm_over_vmax.range.llama']} (Llama-3.2-3B) and {D['onorm_over_vmax.range.qwen']} (Qwen3-8B-Base)",
            f"is a relative error of {D['l2v03_as_rel']}",
            f"changes by less than {D['onorm_over_vmax.max_spread']} across the six lengths",
            f"the slopes are {D['alpha.rel05.synthetic.llama.first']} and {D['alpha.rel05.synthetic.llama.max4']} on Llama-3.2-3B and {D['alpha.rel05.synthetic.qwen.first']} and {D['alpha.rel05.synthetic.qwen.max4']} on Qwen3-8B-Base",
            f"gives slopes of {D['alpha.rel05.drop.range']}",
            f"by a factor of {D['q19.llama.first']} on Llama-3.2-3B and {D['q19.qwen.first']} on Qwen3-8B-Base with the block-first anchor, and by {D['q19.llama.max4']} and {D['q19.qwen.max4']} with four anchor rows",
            f"it is {D['qrows_m1024.llama.first']} and {D['qrows_m1024.qwen.first']} with one anchor row and {D['qrows_m1024.llama.max4']} on both models with four",
            f"their relative error is {D['q.a_N4.llama.first']} on Llama-3.2-3B and {D['q.a_N4.qwen.first']} on Qwen3-8B-Base with the block-first anchor, against {D['q.a_N4.llama.max4']} and {D['q.a_N4.qwen.max4']} with four anchor rows",
            f"On the same {D['q.clusters.llama']} synthetic inputs",
            f"question-row error of {D['q.b_target_a4.llama']} and {D['q.b_target_a4.qwen']}",
            f"takes $m = {D['q.d_m.max4.llama']}$ and ${D['q.d_m.max4.qwen']}$ with four anchor rows, about $N/4$ (on Llama-3.2-3B, {D['q.d_boot_censored.max4.llama']} of the bootstrap replicates",
            f"a single block-first anchor {D['q.d_first_censored.llama']}",
            f"is already {D['q.Z.l2v.llama']} and {D['q.Z.l2v.qwen']} at $m = N/128$, which is a relative error of {D['q.Z.rel.llama']} and {D['q.Z.rel.qwen']}",
            f"the ratio of the means is {D['q.c_ratio.max4.llama']} and {D['q.c_ratio.max4.qwen']} with four anchor rows, and {D['q.c_ratio.first.llama']} on both models for one anchor row",
            "Neither captures the drift that the errors of all layers accumulate in the residual stream",
            "against bf16 SDPA on each layer's own, already perturbed, inputs",
            "against a float64 dense computation on the captures of the exact model",
            "Everything in this subsection is limited to histories of at most 16K keys",
            r"\includegraphics[width=0.95\linewidth]{figures/fig_app_budget_scaling.pdf}"]
    miss = [e for e in exp if e not in bs]
    check("(3) budget-scaling numbers == app_g_numbers.json", not miss, f"{len(exp)} phrases" + (f"; MISSING {miss}" if miss else ""))
    # equal displays that the text states as 'on both models'
    check("(3) 'on both models' claims hold", D["qrows_m1024.llama.max4"] == D["qrows_m1024.qwen.max4"]
          and D["q.c_ratio.first.llama"] == D["q.c_ratio.first.qwen"], "")
    # decision rule (S27 prereg): categories behind the wording
    cat = {(m, s): V[f"alpha.rel05.{m}.{s}"]["category"] for m in ("llama", "qwen") for s in ("first", "max4")}
    ci = {(m, s): V[f"alpha.rel05.{m}.{s}"]["ci95"] for m in ("llama", "qwen") for s in ("first", "max4")}
    ok_rule = (cat[("llama", "first")] == cat[("llama", "max4")] == "proportional"
               and cat[("qwen", "first")] == cat[("qwen", "max4")] == "too_short"
               and all(c[0] < 0.8 < c[1] and c[1] < 1 for k, c in ci.items() if k[0] == "qwen")
               and all(0.8 <= c[0] and c[1] <= 1.2 for k, c in ci.items() if k[0] == "llama"))
    check("(3) wording matches the preregistered categories (Llama proportional; Qwen too_short, CI crosses 0.8, excludes 1)",
          ok_rule, f"{cat}")
    # censored lengths named in the text == flags
    fl = {m: V[f"flags.rel05.{m}.first"] for m in ("llama", "qwen")}
    ok_cens = ([n for n, f in fl["llama"].items() if f == "right"] == ["12288", "16320"]
               and [n for n, f in fl["qwen"].items() if f == "right"] == ["16320"]
               and all(f == "ok" for m in ("llama", "qwen") for f in V[f"flags.rel05.{m}.max4"].values())
               and "even 4096 keys miss the target at $N = 12288$ and 16320 on Llama-3.2-3B and at 16320 on Qwen3-8B-Base" in bs)
    check("(3) censored lengths in the text == flags", ok_cens, "")
    # 'sublinear' only in allowed phrases, never for an interval that contains 1
    allowed_sub = ["below 0.8 sublinear growth", "too short to call this growth sublinear"]
    bad = []
    for f, s in tex.items():
        fs = flat(s)
        for mt in re.finditer(r"sublinear", fs, re.I):
            ctx = fs[max(0, mt.start() - 60): mt.end() + 20]
            if not any(p in ctx for p in allowed_sub):
                bad.append(f"{f}: ...{ctx}...")
    check("(3) 'sublinear' only in the rule statement and the too-short sentence (no CI containing 1 is called sublinear)",
          not bad, "; ".join(bad))

    # (4) prefill share and fixed-m share
    sent = [s for s in re.split(r"(?<=\.)\s(?=[A-Z])", neither) if "Attention is also only part of prefill" in s]
    s0 = sent[0] if sent else ""
    exp4 = [f"it accounts for {D['prefill_share_16k.llama']} of the multiply-accumulates of a 16K-token prefill in Llama-3.2-3B and {D['prefill_share_16k.qwen']} in Qwen3-8B-Base",
            f"at the key-pair fraction of {D['keypair_frac_16k_a4']} that \\cref{{tab:app_cost}} gives at 16K, the key-pair account bounds the saving on the whole prefill by about {D['saving_bound_keypair_16k.llama']} and {D['saving_bound_keypair_16k.qwen']}",
            f"({D['saving_bound_tight_mac_16k.llama']} and {D['saving_bound_tight_mac_16k.qwen']} with the MAC count of \\cref{{eq:app_cost_ours}} summed over the same prefill, a fraction of {D['tight_mac_frac_16k_a4']})"]
    miss4 = [e for e in exp4 if e not in s0]
    check("(4) prefill-share sentence present, names the key-pair account, numbers == ledger", bool(s0) and not miss4,
          "MISSING " + str(miss4) if miss4 else s0[:80] + "...")
    ok2 = all(two_sig(D[k], V[k]) for k in ("prefill_share_16k.llama", "prefill_share_16k.qwen"))
    ok2 &= all(two_sig(D[k], V[k], scale=100) for k in ("saving_bound_keypair_16k.llama", "saving_bound_keypair_16k.qwen",
                                                         "saving_bound_tight_mac_16k.llama", "saving_bound_tight_mac_16k.qwen"))
    ok2 &= abs(V["prefill_share_16k.llama"] - 1 / 3) < 1e-12 and abs(V["prefill_share_16k.qwen"] - 0.2580645) < 1e-6
    check("(4) shares .333/.258 and X, Y agree with the ledger to two significant digits", ok2,
          f"{V['prefill_share_16k.llama']:.4f}/{V['prefill_share_16k.qwen']:.4f}, X {V['saving_bound_keypair_16k.llama']:.4f}, "
          f"Y {V['saving_bound_keypair_16k.qwen']:.4f}")
    fm = f"a fraction $\\big((n_a + 1)d + d_v + 1\\big)/(64 d)$ of dense attention, ${D['fixed_m_share.n_a1']}$ with one anchor row and ${D['fixed_m_share.n_a4']}$ with four"
    check("(4) .047/.094 == cost_ledger fixed_m_share", fm in neither and (V["fixed_m_share.n_a1"], V["fixed_m_share.n_a4"]) == (385 / 8192, 769 / 8192),
          f"{D['fixed_m_share.n_a1']}/{D['fixed_m_share.n_a4']}")
    check("(4) pointer from App G intro to the traffic model and the provenance sentence",
          r"\cref{app:traffic_model} counts them for one fused design" in appg_f and r"(\texttt{cost\_ledger.py})" in appg_f, "")

    # (5) gated.tex pointer
    g = flat(tex["gated.tex"])
    lo = min(V["alpha.rel05.qwen.first"]["alpha"], V["alpha.rel05.qwen.max4"]["alpha"])
    hi = max(V["alpha.rel05.qwen.first"]["alpha"], V["alpha.rel05.qwen.max4"]["alpha"])
    # S54 (2026-09-25) extended this paragraph with the long-history result (app:budget_long, checked by
    # code/round1/S54/check_s54.py); the <=16K sentence and the order statement stay and are checked here
    ptr = (f"Up to 16K tokens, the exact budget that holds the operator error at a fixed level grows about in "
           f"proportion to $N$ on Llama-3.2-3B and with exponents of {lo:.2f} to {hi:.2f} on Qwen3-8B-Base "
           r"(\cref{app:budget_scaling}).")
    order = "the representation lowers the constant of prefill attention, not its order"
    check("(5) gated.tex pointer sentence == numbers", ptr in g and order in g, "")
    # it sits in the cost paragraph, not in the S43-owned paragraphs (tab:operator readings, same-cost sentence)
    para = [p for p in re.split(r"\n\s*\n", tex["gated.tex"]) if "app:budget_scaling" in p]
    check("(5) pointer is in the 'Cost follows the key-pair account' paragraph", len(para) == 1 and
          para[0].lstrip().startswith("Cost follows the key-pair account"), "")

    # (6) scope rules
    s27_marks = ["4064", "3955", "does not reach this level", "too short to call", "Budget scaling"]
    leaks = [(f, mk) for f in ("e2e.tex", "gated.tex", "intro.tex", "abstract.tex", "conclusion.tex", "setup.tex")
             for mk in s27_marks if mk in tex[f]]
    check("(6) S27 sentences only in App G", not leaks, str(leaks))
    intro = flat(tex["intro.tex"])
    check("(6) intro has no prefill-share sentence (positioning A)",
          not re.search(r"(a third|a quarter|\.33|\.26)[^.]*prefill", intro) and "multiply-accumulates of a 16K" not in intro, "")
    tc = json.load(open(os.path.join(repo, "results", "cost", "cost_ledger.json")))["text_claims"]["setup_per_query_key_pairs"]
    ok6 = (r"$(8n_a + 4)N + 256m$" in flat(tex["setup.tex"]) and round(tc["n_a=1"]["dense_equiv_macs_coef_N"]) == 12
           and round(tc["n_a=4"]["dense_equiv_macs_coef_N"]) == 36 and r"$12N + 256m$" in flat(tex["setup.tex"])
           and r"$36N + 256m$" in flat(tex["setup.tex"]))
    check("(6) setup.tex (8n_a+4)N + 256m (12N / 36N) == cost_ledger text_claims", ok6, "")

    # (7) 'speedup'
    allowed = ["not wall-clock speedups", "not a wall-clock speedup", "wall-clock speedup, and the full KV cache",
               "not a measured speedup", "a speedup requires serving each pass over the history"]
    badsp = []
    for f, s in tex.items():
        fs = flat(s)
        for mt in re.finditer(r"speed-?ups?", fs, re.I):
            ctx = fs[max(0, mt.start() - 40): mt.end() + 45]
            if not any(p in ctx for p in allowed):
                badsp.append(f"{f}: ...{ctx}...")
    check("(7) 'speedup' only as a negation or a condition (no unmeasured speedup claim)", not badsp, "; ".join(badsp))

    # (8) figure
    fig_src = open(os.path.join(repo, "figures", "make_appendix_figures.py")).read()
    ok8 = (os.path.exists(os.path.join(repo, "figures", "fig_app_budget_scaling.pdf"))
           and os.path.exists(os.path.join(repo, "figures", "fig_app_budget_scaling.png"))
           and "def fig_app_budget_scaling():" in fig_src and re.search(r"\n    fig_app_budget_scaling\(\)\n", fig_src)
           and 'load_json("round1/S27/aggregate.json")' in fig_src and r"\label{fig:app_budget_scaling}" in app)
    check("(8) fig_app_budget_scaling drawn by make_appendix_figures.py from results/round1/S27/aggregate.json and included",
          ok8, "")

    nfail = sum(not r["ok"] for r in RESULTS)
    with open(os.path.join(out, "check_app_g.json"), "w") as f:
        json.dump(dict(step="S46", generated_by="code/round1/S46/check_app_g.py", n_checks=len(RESULTS),
                       n_fail=nfail, checks=RESULTS), f, indent=1)
        f.write("\n")
    print("ALL PASS" if nfail == 0 else f"FAILED: {nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
