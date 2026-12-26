#!/usr/bin/env python3
"""S54 acceptance checks on the manuscript (efficiency statements; App. G subsections app:timing, app:budget_long).

  (1) the three generated table blocks in tex/appendix.tex == code/round1/S54/s54_numbers.py output
  (2) every number S54 wrote into App. G (app:timing, app:budget_long, the two edited App. G sentences) is the
      display string of results/round1/S54/s54_numbers.json (or of results/round1/S46/app_g_numbers.json for the
      <=16K values that it repeats)
  (3) the main-text efficiency sentences (abstract, intro, setup Cost accounting, gated cost paragraph, e2e
      timing sentence, conclusion limits paragraph) are present, point to App. G, and their numbers == displays
  (4) decision rules (spec S54): alpha -- every main-fit interval has its upper end < 0.9 -> the text says 'more
      slowly than N' with the measured alpha, CI and eps, and never calls the 4K-128K growth proportional; the
      <=16K Llama segment is 'linear' -> 'in proportion to N' there; fixed-m rule not triggered. Timing -- every
      operating-point configuration is slower than dense -> measured multiples are reported and the key-pair
      count is called not a measured saving; the only faster configurations (decision.faster_than_dense_rows)
      are reported with their conditions; no 'speedup' / 'TTFT' / 'throughput' claim anywhere
  (5) every alpha statement of S54 in the main text names eps (.05) and the 95% interval envelope
  (6) S44 constraints: no tail-mass proposition, no 'follows'/'implies' wording for the budget exponent, and not
      the untested fallback sentence of the S44 spec
  (7) structure: App. G order app:traffic_model < app:timing < app:budget_scaling < app:budget_long; figure
      fig_app_budget_long drawn by figures/make_appendix_figures.py from results/round1/S37/aggregate.json and
      included; tab:app_cost and Proposition E are left to S46 (checked by code/round1/S46/check_app_g.py)

Usage: python3 code/round1/S54/check_s54.py [--repo R] [--numbers JSON] [--out DIR]
Exit 0 = all PASS.  Writes DIR/check_s54.json (default results/round1/S54).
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
    s = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in s.split("\n"))
    return re.sub(r"\s+", " ", s)


def block(s, start, end):
    i = s.index(start)
    j = s.index(end, i)
    return s[i:j]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--numbers", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    repo = a.repo
    doc = json.load(open(a.numbers or os.path.join(repo, "results", "round1", "S54", "s54_numbers.json")))
    D = {k: v["display"] for k, v in doc["numbers"].items()}
    V = {k: v["value"] for k, v in doc["numbers"].items()}
    dec = doc["decision"]
    G = {k: v["display"] for k, v in json.load(open(os.path.join(repo, "results", "round1", "S46", "app_g_numbers.json")))["numbers"].items()}
    out = a.out or os.path.join(repo, "results", "round1", "S54")
    os.makedirs(out, exist_ok=True)
    tex = {f: open(os.path.join(repo, "tex", f)).read() for f in os.listdir(os.path.join(repo, "tex")) if f.endswith(".tex")}
    app = tex["appendix.tex"]

    # (1) generated blocks
    sys.path.insert(0, HERE)
    import s54_numbers as sn  # noqa: E402
    bad = []
    for name, body in doc["tables"].items():
        b, e = sn.marker(name)
        if b not in app or e not in app:
            bad.append(name + " markers missing")
            continue
        if app[app.index(b) + len(b) + 1: app.index(e)] != body + "\n":
            bad.append(name)
    check("(1) generated table blocks in appendix.tex == s54_numbers.json tables", not bad, ", ".join(bad) or "3 blocks")

    # (2) App. G prose
    tim = flat(block(app, r"\label{app:timing}", "% S54:BEGIN tab_app_microbench"))
    lng = flat(block(app, r"\label{app:budget_long}", "% S54:BEGIN tab_app_budget_long"))
    appg = flat(block(app, r"\label{app:cost_ledger}", r"\section{Experimental Apparatus"))
    L, Q = "Llama-3.2-3B", "Qwen3-8B-Base"
    exp_t = [
        f"on one {D['mb.gpu']}",
        f"medians of {D['mb.reps']} runs, in {D['mb.n_rows']} configurations",
        f"relative Frobenius norm of at most ${D['val.bf16.max']}$, against ${D['val.bf16.yard']}$ between bf16 and fp32 dense attention",
        f"selecting the top $m$ keys alone takes {D['hl.llama.16384.a1.topk']} ({L}) and {D['hl.qwen.16384.a1.topk']} ({Q}) times the time of the fastest dense kernel we timed (FlashAttention-3 or cuDNN)",
        f"the selection with four anchor rows {D['hl.llama.16384.a4.select']} and {D['hl.qwen.16384.a4.select']} times",
        f"gathering the exact sets {D['hl.llama.16384.a4.gather']} and {D['hl.qwen.16384.a4.gather']} times",
        f"the whole layer with four anchor rows {D['hl.llama.16384.a4.layer']} and {D['hl.qwen.16384.a4.layer']} times",
        f"at 128K tokens the top-$m$ selection alone takes {D['hl.128k.topk.range']} of the dense time, the gather {D['hl.128k.gather.range']} times and the whole layer {D['hl.128k.layer.range']} times",
        f"({D['hl.16k.bytes_union.range']} times at 16K), and {D['hl.16k.bytes_exec.range']} times as many when each query head gathers its own set",
        f"each take more than {D['roof.components_min']} times their bound",
        f"the selection comes closest, at {D['roof.select_a4_from32k']} times its bound with four anchor rows and $L = 32$ from 32K tokens on",
        f"at 16K its selection takes {D['prog.select_over_a4.16k']} times and its gather {D['prog.gather_over_a4']} times as long as with four anchor rows, and its whole layer takes {D['prog.layer_over_dense']} times the dense time from 16K to 128K tokens",
        f"In two of the {D['mb.n_rows']} configurations the unfused layer took less time than the fastest dense kernel: at 128K tokens with blocks of $L = 128$ queries, one anchor row and a fixed $m = 1024$, it took {D['faster.ratio.llama']} ({L}) and {D['faster.ratio.qwen']} ({Q}) of the dense time",
        f"$m = 1024$ leaves a relative L2 error of {D['fixed1024.llama.first.130944']} on the 128K filler windows of {L}",
        f"one layer of this reference takes {D['ref.llama.ms']} and {D['ref.qwen.ms']}~ms, {D['ref.llama.over_dense']} and {D['ref.qwen.over_dense']} times the fastest dense kernel",
        f"this is {D['ref.llama.times_layers']} and {D['ref.qwen.times_layers']}~s, most of the median prefill times of {D['e2e.llama.fixed_mean_1/4@a4.H100']} and {D['e2e.qwen.fixed_mean_1/4@a4.H100']}~s",
        f"against {D['e2e.llama.exact.H100']} and {D['e2e.qwen.exact.H100']}~s for exact attention",
        "they are not times to first token",
        f"Dense attention takes about {D['share.llama']} ({L}) and {D['share.qwen']} ({Q}) of the exact prefill time at 16K tokens",
        f"a kernel whose time followed the key-pair fraction of .39 by at most {D['share.llama.kp_bound']} and {D['share.qwen.kp_bound']}",
        f"the shares of {G['prefill_share_16k.llama']} and {G['prefill_share_16k.qwen']} above count multiply-accumulates",
    ]
    miss = [e for e in exp_t if e not in tim]
    check("(2) app:timing numbers == s54_numbers.json", not miss, f"{len(exp_t)} phrases" + (f"; MISSING {miss}" if miss else ""))
    ra = {k: D[f"alpha.{k}"] for k in ("llama.first.primary.rel0.05", "llama.max4.primary.rel0.05", "qwen.first.primary.rel0.05",
                                       "qwen.max4.primary.rel0.05")}
    exp_l = [
        f"inputs of {D['input_len.llama']} tokens for {L} and {D['input_len.qwen']} tokens for {Q}",
        f"on one {D['s37.gpu']}",
        f"histories from 1K to {D['last_window.llama']} keys ({L}) and to {D['last_window.qwen']} keys ({Q})",
        f"differ from the archived ones by at most ${D['recapture.max_abs_diff']}$",
        f"changes the exponents at a relative error of .05 by at most {D['alpha.rel05.s27_rule_maxdiff']}",
        "an upper end below 0.9 means that the budget grows more slowly than $N$, an interval that contains 1 or lies above 0.9 that it grows in proportion to $N$",
        "$\\alpha = {}$ [{} for the block-first anchor and {} for four anchor rows on {} (4K to 128K), and {} and {} on {} (4K to 32K)".format(
            ra["llama.first.primary.rel0.05"].split()[0], ra["llama.first.primary.rel0.05"].split("[")[1],
            ra["llama.max4.primary.rel0.05"], L, ra["qwen.first.primary.rel0.05"], ra["qwen.max4.primary.rel0.05"], Q),
        "These intervals, and those at the other targets of \\cref{tab:app_budget_long}, lie below 0.9, so by the rule fixed before the run the budget grows more slowly than $N$ on these inputs",
        f"the exponents range from {D['alpha.pertask.llama.range']} on {L} and from {D['alpha.pertask.qwen.range']} on {Q}",
        "the split at 16K below was not fixed before the run",
        f"the slope over 1K to 16K is {D['alpha.llama.first.short_1K_16K.rel0.05']} with the block-first anchor, in proportion to $N$",
        f"and {D['alpha.llama.max4.short_1K_16K.rel0.05']} with four anchor rows; over 16K to 128K it is {D['alpha.llama.first.long_16K_128K.rel0.05']} and {D['alpha.llama.max4.long_16K_128K.rel0.05']}",
        f"with one anchor row it is {D['meps.llama.first.32768']} keys at 32K, {D['meps.llama.first.65536']} at 64K and {D['meps.llama.first.130944']} at 128K ({D['meps_over_N.llama.first.32768']}N, {D['meps_over_N.llama.first.65536']}N and {D['meps_over_N.llama.first.130944']}N)",
        f"with four anchor rows {D['meps.llama.max4.32768'][:-1]}K, {D['meps.llama.max4.65536']} and {D['meps.llama.max4.130944']} ({D['meps_over_N.llama.max4.32768']}N, {D['meps_over_N.llama.max4.65536']}N and {D['meps_over_N.llama.max4.130944']}N)",
        f"the slope over 1K to 16K inside these inputs is {D['alpha.qwen.first.short_1K_16K.rel0.05']} with one anchor row, below the {G['alpha.rel05.qwen.first']} of \\cref{{app:budget_scaling}}",
        f"it is {D['fixed1024.llama.first.4096']} at 4K, {D['fixed1024.llama.first.16384']} at 16K, {D['fixed1024.llama.first.32768']} at 32K and {D['fixed1024.llama.first.130944']} at 128K",
        f"the error at 128K is {D['ratio1024.llama.first']} times the error at 16K with one anchor row and {D['ratio1024.llama.max4']} times with four",
        f"the error at 32K is {D['ratio1024.qwen.first']} and {D['ratio1024.qwen.max4']} times the error at 16K",
        "a ratio above 2 at 128K would limit every efficiency statement to 16K tokens",
        f"from {D['q.m1024.llama.first.4064']} at 4K to {D['q.m1024.llama.first.32736']} at 32K and {D['q.m1024.llama.first.130976']} at 128K",
        f"({D['q.target.llama']} on {L} and {D['q.target.qwen']} on {Q}, \\cref{{app:budget_scaling}})",
        f"four anchor rows need $m$ between {D['q.mtarget.max4.upto16k.range']} up to 16K tokens, {D['q.mtarget.llama.max4.32736']}N and {D['q.mtarget.qwen.max4.32672']}N at 32K, {D['q.mtarget.llama.max4.65504']}N at 64K and {D['q.mtarget.llama.max4.130976']}N at 128K",
        "a single block-first anchor does not reach this error within the grid at any length",
        "are {} of dense attention at 4K, 16K, 32K, 64K and 128K with one anchor row on {} and {} with four".format(
            ", ".join(D[f"mac_at_meps.llama.first.{n}"] for n in (4096, 16384, 32768, 65536)) + " and " + D["mac_at_meps.llama.first.130944"], L,
            ", ".join(D[f"mac_at_meps.llama.max4.{n}"] for n in (4096, 16384, 32768, 65536)) + " and " + D["mac_at_meps.llama.max4.130944"]),
        "on {} they are {} with one anchor row and {} with four at 4K, 16K and 32K".format(
            Q, ", ".join(D[f"mac_at_meps.qwen.first.{n}"] for n in (4096, 16384)) + " and " + D["mac_at_meps.qwen.first.32640"],
            ", ".join(D[f"mac_at_meps.qwen.max4.{n}"] for n in (4096, 16384)) + " and " + D["mac_at_meps.qwen.max4.32640"]),
        f"the ratio is {D['mac_at_N4.first.16384']} with one anchor row and {D['mac_at_N4.max4.16384']} with four at every length",
        f"{D['fixed_m_share.n_a1']} and {D['fixed_m_share.n_a4']} of dense attention (the fixed-$m$ share above)",
        "a slower-growing budget lowers its constant at long histories and does not change its order",
        "They do not show that a given fraction of the history preserves task scores at these lengths",
    ]
    miss = [e for e in exp_l if e not in lng]
    check("(2) app:budget_long numbers == s54_numbers.json", not miss, f"{len(exp_l)} phrases" + (f"; MISSING {miss}" if miss else ""))
    # facts behind the wording
    fac = [
        ("m_eps > N/4 for Llama one anchor row up to 32K ('N/4 keys miss this error')",
         all(V[f"meps_over_N.llama.first.{n}"] > 0.25 for n in (4096, 8192, 16384, 32768))),
        ("tab:app_cost N/4 ratio constant to two digits over N", len({D[f"mac_at_N4.first.{n}"] for n in (16384, 32768, 65536, 130944)}) == 1
         and len({D[f"mac_at_N4.max4.{n}"] for n in (4096, 8192, 16384, 32768, 65536, 130944)}) == 1),
        ("Llama cost at m_eps nearly constant to 32K, falling beyond", max(V[f"mac_at_meps.llama.first.{n}"] for n in (4096, 8192, 16384, 32768))
         - min(V[f"mac_at_meps.llama.first.{n}"] for n in (4096, 8192, 16384, 32768)) < 0.05
         and V["mac_at_meps.llama.first.65536"] < V["mac_at_meps.llama.first.16384"] and V["mac_at_meps.llama.first.130944"] < V["mac_at_meps.llama.first.65536"]),
        ("Qwen cost at m_eps falls 4K -> 16K", V["mac_at_meps.qwen.first.16384"] < V["mac_at_meps.qwen.first.4096"]
         and V["mac_at_meps.qwen.max4.16384"] < V["mac_at_meps.qwen.max4.4096"]),
        ("fixed m=1024 error rises 4K->32K and changes little after (Llama, both selectors)",
         all(V[f"fixed1024.llama.{s}.4096"] < V[f"fixed1024.llama.{s}.16384"] < V[f"fixed1024.llama.{s}.32768"] + 1e-9
             and abs(V[f"fixed1024.llama.{s}.130944"] - V[f"fixed1024.llama.{s}.32768"]) < 0.01 for s in ("first", "max4"))),
        ("fixed-m ratios < 2 (rule not triggered)", not dec["fixed_m_rule_triggered"]
         and all(V[f"ratio1024.llama.{s}"]["ratio"] < 2 for s in ("first", "max4"))),
        ("question-row error at m=1024 keeps rising (Llama one anchor row)",
         all(V[f"q.m1024.llama.first.{a}"] < V[f"q.m1024.llama.first.{b}"] for a, b in
             (("4064", "8160"), ("8160", "16352"), ("16352", "32736"), ("32736", "65504"), ("65504", "130976")))),
        ("first never reaches the e2e question-row target", dec["q_first_never_reaches_target"]),
        ("Llama 1K-16K segment: first 'linear', max4 'between' (text: in proportion / 0.90)",
         dec["llama_1K_16K_first_category"] == "linear" and dec["llama_1K_16K_max4_category"] == "between"),
    ]
    for n, ok in fac:
        check("(2) fact: " + n, ok, "")
    ed = [r"\cref{app:traffic_model} counts them for one fused design, and \cref{app:timing} reports measured times.",
          r"it is slower than dense attention (\cref{app:timing}), and its run times say nothing about attainable speed",
          r"\Cref{app:budget_long} extends the measurement to longer histories on synthetic inputs.",
          "Up to 16K keys, the budget that holds the operator error at a fixed level therefore grows"]
    miss = [e for e in ed if e not in appg]
    check("(2) the four edited App. G sentences outside the new subsections", not miss, str(miss))

    # (3) main text
    rng = D["alpha.rel05.range_point"]
    env = D["alpha.rel05.ci_envelope"]
    main_exp = {
        "abstract.tex": ["We report operator-level error and key-pair cost, not wall-clock speedups (our unfused implementation is slower than dense attention)"],
        "intro.tex": [r"not a wall-clock speedup (our unfused implementation is slower than dense attention, \cref{app:timing})"],
        "setup.tex": [f"at a relative error of .05 the needed $m$ grows nearly in proportion to $N$ up to 16K tokens (\\cref{{app:budget_scaling}})",
                      f"it grows as $N^{{\\alpha}}$ with $\\alpha$ from {rng} from 4K on (95\\% intervals within ${env}$), close to proportionally up to 32K on {L} and more slowly beyond (\\cref{{app:budget_long}})",
                      "these longer inputs enter only this operator-level measurement",
                      f"one gated layer with four anchor rows takes {D['hl.llama.16384.a4.layer']} and {D['hl.qwen.16384.a4.layer']} times the time of the fastest dense kernel on an H100 ({L}, {Q}; \\cref{{app:timing}})",
                      "the key-pair fraction is arithmetic that a kernel would still have to turn into time, not a measured saving",
                      "This is a count of key pairs, not a measured speedup"],
        "gated.tex": [f"it grows as $N^{{\\alpha}}$ with $\\alpha$ from {rng} from 4K on, at a relative error of .05 (95\\% intervals within ${env}$): close to proportionally up to 32K on {L} and more slowly beyond (\\cref{{app:budget_long}})",
                      "the representation lowers the constant of prefill attention, not its order; our unfused implementation of it is slower than dense attention (\\cref{app:timing})"],
        "e2e.tex": [f"Finally, we timed no optimized kernel: the prefill times recorded with these runs (with four anchor rows at $m = N/4$, {D['e2e.llama.ratio']} and {D['e2e.qwen.ratio']} times those of exact attention) are those of our fp32 reference implementation",
                    r"they measure neither the representation nor the time to first token (\cref{app:timing})"],
        "conclusion.tex": ["The cost we report counts key pairs: our unfused implementation is slower than dense attention, and every block still reads the whole history, so prefill attention stays quadratic in the prompt length",
                           r"At a fixed operator error the exact-set size grew more slowly than the history on synthetic inputs of up to 128K tokens, close to proportionally up to 32K on Llama-3.2-3B, but this is a per-layer error, not a task score (\cref{app:budget_long})",
                           "GPU timing of a fused kernel"],
    }
    for f, phrases in main_exp.items():
        s = flat(tex[f])
        miss = [p for p in phrases if p not in s]
        check(f"(3) {f}: S54 efficiency sentences present, numbers == displays", not miss, f"{len(phrases)} phrases" + (f"; MISSING {miss}" if miss else ""))
    # e2e ratios recompute from the displayed times
    check("(3) e2e ratio display == prefill a4 / exact", D["e2e.llama.ratio"] == f"{V['e2e.llama.fixed_mean_1/4@a4.H100'] / V['e2e.llama.exact.H100']:.0f}", "")

    # (4) decision rules
    check("(4) alpha rule: every main-fit interval (4K up) has its upper end < 0.9 -> 'more slowly than N'",
          dec["alpha_main_all_upper_below_0.9"] and dec["alpha_main_categories"] == ["sublinear"], str(dec["alpha_main_categories"]))
    allt = " ".join(flat(t) for t in tex.values())
    bad = [m.group(0) for m in re.finditer(r"[^.]*(4K to 128K|4K on)[^.]*in proportion to \$N\$[^.]*\.", allt)
           if "close to proportionally up to 32K" not in m.group(0) and "contains 1" not in m.group(0)]
    check("(4) the 4K-128K growth is never called proportional", not bad, str(bad)[:300])
    check("(4) timing rule (c): the operating point is slower than dense in every configuration",
          dec["operating_point_min_layer_over_dense"] > 1, f"min layer/dense at L=32, m=N/4: {dec['operating_point_min_layer_over_dense']:.1f}")
    fr = dec["faster_than_dense_rows"]
    check("(4) timing rule (d): the only faster configurations are the two reported ones",
          len(fr) == 2 and all(r["N"] == 131072 and r["L"] == 128 and r["m"] == "1024" and r["variant"] == "a1" for r in fr), str(fr))
    sp = []
    for f, s in tex.items():
        fs = flat(s)
        for m in re.finditer(r"speed-?ups?|TTFT|throughput|time[- ]to[- ]first[- ]token", fs, re.I):
            ctx = fs[max(0, m.start() - 60): m.end() + 40]
            if not re.search(r"not (wall-clock )?speedups?|not a (wall-clock|measured) speedup|a speedup requires|neither the representation nor the time to first token|not times to first token|they are not times to first token|wall-clock speedup, and the full", ctx):
                sp.append(f"{f}: ...{ctx}...")
    check("(4) no speedup / TTFT / throughput claim (only negations and the Prop. E condition)", not sp, "; ".join(sp)[:400])

    # (5) eps and interval with every alpha statement of S54 in the main text
    ok5 = all(("relative error of .05" in flat(tex[f]) and "95\\% intervals within" in flat(tex[f])) for f in ("setup.tex", "gated.tex"))
    check("(5) main-text alpha statements name eps = .05 and the 95% interval envelope", ok5, "setup.tex, gated.tex")

    # (6) S44 constraints
    s44 = [p for p in ("gives a sufficient budget but does not predict it", "tail-mass bound", "implies the order")
           if p in allt]
    s44 += [m.group(0) for m in re.finditer(r"[^.]*m_\\varepsilon[^.]*\bfollows\b[^.]*\.", allt)]
    check("(6) S44 constraints (no proposition, no 'follows'/'implies', no untested fallback sentence)", not s44, str(s44)[:300])

    # (7) structure and figure
    idx = [app.index(x) for x in (r"\label{app:cost_ledger}", r"\label{app:traffic_model}", r"\label{app:timing}",
                                  r"\label{app:budget_scaling}", r"\label{app:budget_long}", r"\label{app:protocol}")]
    check("(7) App. G order: traffic model < timing < budget scaling < longer histories, before App. H", idx == sorted(idx), str(idx))
    fig_src = open(os.path.join(repo, "figures", "make_appendix_figures.py")).read()
    ok7 = ("def fig_app_budget_long():" in fig_src and re.search(r"\n    fig_app_budget_long\(\)\n", fig_src)
           and 'load_json("round1/S37/aggregate.json")' in fig_src
           and os.path.exists(os.path.join(repo, "figures", "fig_app_budget_long.pdf"))
           and r"\includegraphics[width=0.95\linewidth]{figures/fig_app_budget_long.pdf}" in app
           and r"\label{fig:app_budget_long}" in app)
    check("(7) fig_app_budget_long drawn by make_appendix_figures.py from results/round1/S37 and included", ok7, "")

    nfail = sum(not r["ok"] for r in RESULTS)
    with open(os.path.join(out, "check_s54.json"), "w") as f:
        json.dump(dict(step="S54", generated_by="code/round1/S54/check_s54.py", n_checks=len(RESULTS), n_fail=nfail,
                       checks=RESULTS), f, indent=1)
        f.write("\n")
    print("ALL PASS" if nfail == 0 else f"FAILED: {nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
