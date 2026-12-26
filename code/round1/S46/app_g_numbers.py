#!/usr/bin/env python3
"""S46: every number that plan step S46 writes into Appendix G (tex/appendix.tex, app:cost_ledger and its
subsection app:budget_scaling) and into the pointer sentence of tex/gated.tex, with its source.

Sources (all produced by scripts under code/):
  results/cost/cost_ledger.json        code/tools/cost_ledger.py (S09): prefill MAC share, fixed-m share
  code/tools/cost_ledger.py            prefill_saving_bound(): share x (1 - cost fraction) at N = 16384
                                       (printed by `cost_ledger.py --prefill-share`)
  results/efficiency/roofline.json     code/tools/cost_propE.py (S30): Proposition E; its display strings
                                       are checked by code/round1/S46/check_app_g.py through
                                       tests_cost_propE.test_draft on the landed text
  results/round1/S27/aggregate.json    code/round1/S27/b6_aggregate.py: alpha, CIs, m_eps, Q19, question rows
  results/round1/S27/per_window.jsonl  code/round1/S27/b6_aggregate.py: ||o|| / Vmax per window (the only
                                       statistic aggregated here, with the b4 weighting of S27)

Writes one JSON (--out, default results/round1/S46/app_g_numbers.json): for every key the raw value, the
display string used in the text, and the source (file -> key path).  Deterministic; a rerun is
byte-identical.

Usage: python3 code/round1/S46/app_g_numbers.py [--repo R] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

MODELS = ("llama", "qwen")
RUN = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
N_GRID = (1024, 2048, 4096, 8192, 12288, 16320)


def f2(x):
    """exponent / ratio style: 0.98"""
    return f"{x:.2f}"


def f3z(x):
    """error style without leading zero: .124"""
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


def f2z(x):
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0.") else s


def ci2(ci):
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def pct0(x):
    return f"{100 * x:.0f}\\%"


class Book:
    def __init__(self):
        self.d = {}

    def add(self, key, value, display, source):
        assert key not in self.d, key
        self.d[key] = dict(value=value, display=display, source=source)


def cost_numbers(repo, bk):
    sys.path.insert(0, os.path.join(repo, "code", "tools"))
    import cost_ledger as cl  # noqa: E402
    src = "results/cost/cost_ledger.json"
    led = json.load(open(os.path.join(repo, src)))
    ps = led["prefill_share"]
    # prefill_share section must equal what cost_ledger computes now (guards against a stale JSON)
    fresh = cl.prefill_share(repo)
    assert json.dumps(fresh, sort_keys=True) == json.dumps(ps, sort_keys=True), "prefill_share of cost_ledger.json is stale"
    sb = cl.prefill_saving_bound(ps, N=16384, frac=0.25, n_a=4, remainder="mean")
    for m in MODELS:
        row = sb["models"][RUN[m]]
        bk.add(f"prefill_share_16k.{m}", row["attention_mac_share"], f2z(row["attention_mac_share"]),
               f"{src} -> prefill_share.{RUN[m]}.per_n.16384.share")
        bk.add(f"saving_bound_keypair_16k.{m}", row["saving_bound_keypair"], pct0(row["saving_bound_keypair"]),
               "code/tools/cost_ledger.py prefill_saving_bound (N=16384, n_a=4, m=N/4, mean): share x (1 - key-pair fraction)")
        bk.add(f"saving_bound_tight_mac_16k.{m}", row["saving_bound_tight_mac"], pct0(row["saving_bound_tight_mac"]),
               "code/tools/cost_ledger.py prefill_saving_bound: share x (1 - tight MAC fraction of the whole prefill)")
    bk.add("keypair_frac_16k_a4", sb["keypair_frac"], f2z(sb["keypair_frac"]),
           "code/tools/cost_ledger.py keypair_prefill_frac(16384, 1/4, 4) (= tab:app_cost last column .392)")
    bk.add("tight_mac_frac_16k_a4", sb["tight_mac_frac"], f2z(sb["tight_mac_frac"]),
           "code/tools/cost_ledger.py prefill_tight_macs(16384, 4, mean, frac=1/4) ours/dense")
    # tab:app_cost key-pair column at 16,384 must be the same fraction (the sentence says 'a key-pair fraction of .39')
    row16 = [r for r in led["tab_app_cost"]["rows"] if r["N"] == 16384][0]
    assert abs(row16["keypair_prefill_frac_4_anchor_rows"] - sb["keypair_frac"]) < 1e-12
    fm = led["fixed_m_share"]
    for n_a in (1, 4):
        v = fm[f"n_a={n_a}"]["value"]
        bk.add(f"fixed_m_share.n_a{n_a}", v, f3z(v), f"{src} -> fixed_m_share.n_a={n_a}.value")
    # eq:app_cost_ours at N=16384, m=N/4, n_a=4 (S09 acceptance (b))
    v = cl.eq_app_cost_ours(16384, 4096, 4)
    bk.add("eq_app_cost_ours_16384_a4", v, f"{v:,}", "code/tools/cost_ledger.py eq_app_cost_ours(16384, 4096, 4)")
    bk.add("tab_app_cost_latex_rows", cl.tab_app_cost()["latex_rows"], None, "code/tools/cost_ledger.py tab_app_cost()")


def onorm_over_vmax(repo):
    """Per window onorm_mean / vmax_mean, averaged as b4 / S27 (window mean within cluster, clusters equal
    within task, tasks equal), 'all' set (filler + valid LongBench windows), per model and N."""
    path = os.path.join(repo, "results", "round1", "S27", "per_window.jsonl")
    acc = defaultdict(list)  # (model, N, task, cluster) -> ratios
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["kind"] not in ("filler", "lb") or r["N"] not in N_GRID:
                continue
            acc[(r["model"], r["N"], r["task"], r["cluster"])].append(r["onorm_mean"] / r["vmax_mean"])
    out = {}
    for m in MODELS:
        out[m] = {}
        for n in N_GRID:
            tasks = defaultdict(list)
            for (mm, nn, t, c), v in acc.items():
                if mm == m and nn == n:
                    tasks[t].append(sum(v) / len(v))
            out[m][str(n)] = sum(sum(c) / len(c) for c in tasks.values()) / len(tasks)
    return out


def s27_numbers(repo, bk):
    src = "results/round1/S27/aggregate.json"
    a = json.load(open(os.path.join(repo, src)))
    sc, dp = a["scaling"], a["decision_primary"]

    def alpha(model, sel, met, eps, rem="zero", setname="all"):
        k = f"{model}|{setname}|{sel}.{rem}.{met}|eps{eps:g}"
        r = sc[k]
        return r["alpha"], r["alpha_ci95"], f"{src} -> scaling['{k}'].alpha / alpha_ci95"

    # primary: relative L2, eps .05, zero-order, set all
    for m in MODELS:
        for sel in ("first", "max4"):
            al, ci, s = alpha(m, sel, "rel", 0.05)
            cat = dp[f"{m}|{sel}|rel"]["category"]
            bk.add(f"alpha.rel05.{m}.{sel}", dict(alpha=al, ci95=ci, category=cat), f"{f2(al)} {ci2(ci)}", s)
            # synthetic-only robustness
            d = dp[f"{m}|{sel}|rel"]
            bk.add(f"alpha.rel05.synthetic.{m}.{sel}",
                   dict(alpha=d["synthetic_alpha"], ci95=d["synthetic_ci95"], category=d["synthetic_category"]),
                   f"{f2(d['synthetic_alpha'])} {ci2(d['synthetic_ci95'])}",
                   f"{src} -> decision_primary['{m}|{sel}|rel'].synthetic_alpha / synthetic_ci95")
            # drop remainder
            al_d, ci_d, s_d = alpha(m, sel, "rel", 0.05, rem="drop")
            bk.add(f"alpha.rel05.drop.{m}.{sel}", al_d, f2(al_d), s_d)
            # m_eps / N at the ends of the range (max4 has no censored length at eps .05)
            k = f"{m}|all|{sel}.zero.rel|eps0.05"
            me = sc[k]["m_eps"]
            for n in (1024, 16320):
                v = me[str(n)]
                if isinstance(v, (int, float)):
                    bk.add(f"m_over_N.rel05.{m}.{sel}.N{n}", v / n, f2z(v / n), f"{src} -> scaling['{k}'].m_eps['{n}'] / {n}")
            bk.add(f"flags.rel05.{m}.{sel}", sc[k]["flag"], None, f"{src} -> scaling['{k}'].flag")
    lo = min(bk.d[f"alpha.rel05.drop.{m}.{s}"]["value"] for m in MODELS for s in ("first", "max4"))
    hi = max(bk.d[f"alpha.rel05.drop.{m}.{s}"]["value"] for m in MODELS for s in ("first", "max4"))
    bk.add("alpha.rel05.drop.range", [lo, hi], f"{f2(lo)} to {f2(hi)}", "min/max of alpha.rel05.drop.*")

    # L2/Vmax .03 (preregistered primary of that metric) and .01
    for m in MODELS:
        for sel in ("first", "max4"):
            for eps in (0.03, 0.01):
                k = f"{m}|all|{sel}.zero.l2v|eps{eps:g}"
                r = sc[k]
                tag = f"alpha.l2v{int(round(eps * 100)):02d}.{m}.{sel}"
                if r.get("alpha") is None:
                    bk.add(tag, None, "not estimable", f"{src} -> scaling['{k}'] (censored)")
                else:
                    bk.add(tag, dict(alpha=r["alpha"], ci95=r["alpha_ci95"]), f"{f2(r['alpha'])} {ci2(r['alpha_ci95'])}",
                           f"{src} -> scaling['{k}'].alpha / alpha_ci95")
                if eps == 0.03:
                    nleft = sum(1 for v in r["flag"].values() if v == "left")
                    bk.add(f"l2v03.left_censored.{m}.{sel}", nleft, str(nleft), f"{src} -> scaling['{k}'].flag")
    k = "qwen|all|first.zero.l2v|eps0.03"
    ms = [v for v in sc[k]["m_eps"].values()]
    bk.add("l2v03.qwen.first.m_eps_range", [min(ms), max(ms)], f"{min(ms):.0f} to {max(ms):.0f}",
           f"{src} -> scaling['{k}'].m_eps (all six lengths uncensored)")
    # smallest grid budget: min(N/128, 16) -> 8 at N=1024, 16 otherwise (prereg budgets)
    bk.add("grid_smallest_budget", [8, 16], "8 to 16", "results/round1/S27/prereg.json -> budgets (N/128 = 8 at N = 1024)")

    # ||o|| / Vmax
    on = onorm_over_vmax(repo)
    vals = [on[m][str(n)] for m in MODELS for n in N_GRID]
    bk.add("onorm_over_vmax.range", [min(vals), max(vals)], f"{f2z(min(vals))} to {f2z(max(vals))}",
           "results/round1/S27/per_window.jsonl onorm_mean/vmax_mean, b4 weighting, set all (this script)")
    bk.add("onorm_over_vmax.per_N", on, None, "this script")
    for m in MODELS:
        v = [on[m][str(n)] for n in N_GRID]
        bk.add(f"onorm_over_vmax.range.{m}", [min(v), max(v)], f"{f2z(min(v))} to {f2z(max(v))}",
               "min/max over the six lengths of onorm_over_vmax.per_N")
    spread = max(max(on[m].values()) / min(on[m].values()) - 1 for m in MODELS)
    bk.add("onorm_over_vmax.max_spread", spread, f"{math.ceil(100 * spread):d}\\%",
           "max over models of (max/min - 1) across the six lengths, rounded up to a whole percent")
    # .03 L2/Vmax expressed in relative L2 at the typical ratio: .03 / ratio
    rel_equiv = [0.03 / max(vals), 0.03 / min(vals)]
    bk.add("l2v03_as_rel", rel_equiv, "about .2", ".03 / (||o||/Vmax) over the range above")

    # Q19 (synthetic filler windows, m = 1024, N = 4096 -> 16320)
    for m in MODELS:
        for sel in ("first", "max4"):
            k = f"synthetic|{sel}.zero.rel|m1024|16320/4096"
            r = a["q19"][m][k]
            bk.add(f"q19.{m}.{sel}", dict(ratio=r["ratio"], ci95=r["ci95"]), f"{f2(r['ratio'])} {ci2(r['ci95'])}",
                   f"{src} -> q19.{m}['{k}']")
            fk = f"question_block_question_rows|{sel}.zero.rel|m1024"
            q = a["fixed_m"][m][fk]["16352"]
            bk.add(f"qrows_m1024.{m}.{sel}", q["mean"], f2z(q["mean"]), f"{src} -> fixed_m.{m}['{fk}']['16352'].mean")

    # question rows (S27 review2 part)
    for m in MODELS:
        q = a["question"][m]
        bk.add(f"q.clusters.{m}", q["clusters"], str(q["clusters"]), f"{src} -> question.{m}.clusters")
        for sel in ("first", "max4"):
            v = q["a_at_N4"][f"{sel}.zero.rel_q"]["mean"]
            bk.add(f"q.a_N4.{m}.{sel}", v, f3z(v), f"{src} -> question.{m}.a_at_N4['{sel}.zero.rel_q'].mean")
        t = q["b_e2e_target"]["fixed_mean_1/4@a4"]["matched_mean"]
        bk.add(f"q.b_target_a4.{m}", t, f3z(t), f"{src} -> question.{m}.b_e2e_target['fixed_mean_1/4@a4'].matched_mean")
        d = q["d_m_to_target"]
        bk.add(f"q.d_m.max4.{m}", d["max4"]["m"], f"{d['max4']['m']:.0f}", f"{src} -> question.{m}.d_m_to_target.max4.m")
        bk.add(f"q.d_m_over_N.max4.{m}", d["max4"]["m_over_N"], f2z(d["max4"]["m_over_N"]),
               f"{src} -> question.{m}.d_m_to_target.max4.m_over_N")
        bk.add(f"q.d_boot_censored.max4.{m}", d["max4"]["boot_right_censored_share"],
               pct0(d["max4"]["boot_right_censored_share"]),
               f"{src} -> question.{m}.d_m_to_target.max4.boot_right_censored_share")
        bk.add(f"q.d_first_censored.{m}", d["first"]["flag"] == "right" and not d["first"]["reaches_within_N4"],
               "does not reach this level within $m \\le N/4$", f"{src} -> question.{m}.d_m_to_target.first")
        for met in ("l2v", "rel"):
            z = q["Z_filler_16320_N128"][f"first.zero.{met}"]["mean"]
            bk.add(f"q.Z.{met}.{m}", z, f3z(z) if met == "l2v" else f2z(z),
                   f"{src} -> question.{m}.Z_filler_16320_N128['first.zero.{met}'].mean")
        c4 = q["c_calibration"]["max4_vs_fixed_mean_1/4@a4"]
        bk.add(f"q.c_ratio.max4.{m}", dict(ratio=c4["ratio_of_means"], ci95=c4["ratio_of_means_ci95"],
                                           layers_lt_0_7=c4["layers_ratio_lt_0_7"]),
               f"{f2(c4['ratio_of_means'])} {ci2(c4['ratio_of_means_ci95'])}",
               f"{src} -> question.{m}.c_calibration['max4_vs_fixed_mean_1/4@a4'].ratio_of_means(_ci95)")
        c1 = q["c_calibration"]["first_vs_fixed_mean_1/4"]
        bk.add(f"q.c_ratio.first.{m}", dict(ratio=c1["ratio_of_means"], ci95=c1["ratio_of_means_ci95"]),
               f2(c1["ratio_of_means"]), f"{src} -> question.{m}.c_calibration['first_vs_fixed_mean_1/4'].ratio_of_means")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S46", "app_g_numbers.json"))
    a = ap.parse_args()
    bk = Book()
    cost_numbers(a.repo, bk)
    s27_numbers(a.repo, bk)
    out = dict(step="S46", generated_by="code/round1/S46/app_g_numbers.py",
               note="value = raw number; display = string written in tex (None = not quoted); source = file -> key",
               numbers=bk.d)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for k, v in bk.d.items():
        if v["display"] is not None:
            print(f"{k:45s} {v['display']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
