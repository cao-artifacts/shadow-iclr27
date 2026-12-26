#!/usr/bin/env python3
"""tests_cost_ledger.py - acceptance and regression tests of code/tools/cost_ledger.py.

  (a) closed-form cost_frac of all 2000 fixed-selector unit JSONs of results/e2e_r2 (5 arms x 200
      inputs x 2 models) within 1e-12, cost_pairs bit-exact, arm means as reported
  (b) eq:app_cost_ours at N=16384, m=N/4, n_a=4; tab:app_cost LaTeX rows verbatim vs tex/appendix.tex
  (c) operator rows: P2 build terms, gate 1/128 single anchor, term sums, diagnostic rows cost-free,
      labels verbatim vs tab:operator in tex/gated.tex (table order of cl.tab_operator_rows, which adds
      the two S43 rows), formulas of the S43 rows
  (d) fixed-m share, (e) prefill MAC share at 16K, (f) equal-cost m' (and the gated.tex sentence)
  (g) itemized sums, prose numbers of App. G / setup, ledger naming (key pairs never called MACs)
  (h) thin CPU test: anchor_gate.gate_layer cost_pairs == closed form on small random tensors
  (i) optional --against FILE [FILE ...]: the regenerated ledger JSON equals each FILE (byte-identical)
  (j) cost columns of tab:e2e (tex/e2e.tex) and tab:app_e2e_breakdown (tex/appendix.tex): the
      1-anchor and 4-anchor rows quote the 3-decimal ledger means of fixed_mean_1/4 and _1/4@a4

Every check prints one line ending in "-> PASS", "-> FAIL" or (only with --soft-tex) "-> WARN";
exit status 0 iff no check FAILs.
--soft-tex turns the checks that read manuscript *prose or row labels* (tab:operator labels, the
gated.tex equal-cost sentence, the e2e cost columns) into WARN when the text was reworded or
restructured by a later writing step; the numeric checks and the tab:app_cost rows stay strict.
reproduce_cpu.sh runs this file through code/round1/repro_hooks/S09.sh with --soft-tex.
Usage: python3 code/tools/tests_cost_ledger.py [--repo DIR] [--no-e2e] [--no-torch] [--soft-tex]
       [--against JSON ...] [--write DIR]   (write the regenerated JSON there)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cost_ledger as cl  # noqa: E402

FAILS, WARNS = [], []
SOFT_TEX = False


def check(name, ok, detail="", soft=False):
    """soft=True marks a check on manuscript prose/labels: WARN instead of FAIL under --soft-tex."""
    if ok:
        verdict = "PASS"
    elif soft and SOFT_TEX:
        verdict = "WARN"
        WARNS.append(name)
    else:
        verdict = "FAIL"
        FAILS.append(name)
    print(f"{name}: {detail} -> {verdict}")


def tex_block(path, label, start_pat, end_pat):
    s = open(path).read()
    i = s.index(label)
    j = s.index(start_pat, i) + len(start_pat)
    k = s.index(end_pat, j)
    return s[j:k]


def test_e2e(led, repo):
    e = led["e2e_fixed_arms"]
    expect = {"fd_llama3b_16k": [.2997, .3931, .2685, .1751, .2529],
              "fd_qwen8b_16k": [.2995, .3930, .2684, .1750, .2527]}
    arms = ["fixed_mean_1/4", "fixed_mean_1/4@a4", "fixed_mean_1/8@a4", "fixed_mean_1/32@a4", "fixed_drop_1/8@a4"]
    n_tot = sum(e[r]["arms"][a]["n_units"] for r in expect for a in arms)
    check("(a) units checked", n_tot == 2000, f"{n_tot} fixed-arm unit JSONs")
    mx = max(e[r]["arms"][a]["max_abs_diff"] for r in expect for a in arms)
    check("(a) max |d cost_frac|", mx <= 1e-12, f"{mx:.3g} (<= 1e-12)")
    nb = sum(e[r]["arms"][a]["n_cost_pairs_bit_exact"] for r in expect for a in arms)
    check("(a) cost_pairs bit-exact", nb == 2000, f"{nb}/2000 units: cost_pairs = layers*Hq*closed form")
    for r, vals in expect.items():
        got = [round(e[r]["arms"][a]["mean_cost_frac_closed_form"], 4) for a in arms]
        check(f"(a) arm means {r}", got == vals, f"{got} vs {vals}")
        summ = {row["arm"]: row["cost_frac"] for row in
                json.load(open(os.path.join(repo, "results", "e2e_r2", r, "summary.json")))}
        d = max(abs(summ[a] - e[r]["arms"][a]["mean_cost_frac_closed_form"]) for a in arms)
        check(f"(a) vs summary.json {r}", d <= 1e-12, f"max |d mean| {d:.3g}")


def test_tab_app_cost(led, repo):
    eqc = led["tab_app_cost"]["eq_app_cost_ours_check"]
    check("(b) eq:app_cost_ours N=16384 m=N/4 n_a=4", eqc["macs"] == 45768736 and eqc["display"] == "45.8 M",
          f"{eqc['macs']:,} ({eqc['display']})")
    check("(b) without tilt and merge", eqc["macs_without_tilt_and_merge"] == 45760512,
          f"{eqc['macs_without_tilt_and_merge']:,}")
    body = tex_block(os.path.join(repo, "tex", "appendix.tex"), r"\label{tab:app_cost}", r"\midrule", r"\bottomrule")
    tex_rows = [ln for ln in body.split("\n") if ln.strip()]
    ours = led["tab_app_cost"]["latex_rows"]
    check("(b) tab:app_cost rows verbatim", tex_rows == ours,
          f"{len(ours)} rows" + ("" if tex_rows == ours else f"; tex={tex_rows} ledger={ours}"))


def test_operator_rows(led, repo):
    N = 16384
    t, *_ = cl.operator_terms("local_r8_p2", N)
    build = t["tilted_covariance"] + t["basis_projection"] + t["feature_states"]
    check("(c) P2 build terms N=16384", build == 247152640, f"{build:,}")
    check("(c) P2 build + anchor QK + kbar", build + t["anchor_qk"] + t["kbar"] == 251346944,
          f"{build + t['anchor_qk'] + t['kbar']:,}")
    tg, *_ = cl.operator_terms("gate_1_128_zero_order", N, cl.m_for_frac(N, 1 / 128), 1)
    check("(c) gate 1/128 single anchor N=16384 m=128", sum(tg.values()) == 7483296 and cl.m_for_frac(N, 1 / 128) == 128,
          f"{sum(tg.values()):,}")
    ok_sum, ok_diag, n_rows = True, True, 0
    for key, blk in led["operator_rows"].items():
        for r in blk["rows"]:
            n_rows += 1
            if r["kind"] == "diagnostic":
                if any(k in r for k in ("terms_macs", "total_macs", "ratio_to_dense", "state_numbers_per_block",
                                        "exact_history_kv_per_block")):
                    ok_diag = False
            elif sum(r["terms_macs"].values()) != r["total_macs"]:
                ok_sum = False
        for sw in led["operator_rows_budget_sweep"][key].values():
            for r in sw["rows"].values():
                ok_sum &= sum(r["terms_macs"].values()) == r["total_macs"]
    check("(c) every row: sum of terms == total", ok_sum, f"{n_rows} rows at N=4096, 16352 + budget sweep")
    check("(c) diagnostic rows carry no cost", ok_diag, "2 diagnostic rows per N")
    body = tex_block(os.path.join(repo, "tex", "gated.tex"), r"\label{tab:operator}", r"\midrule", r"\bottomrule")
    tex_labels = [ln.split("&")[0].strip() for ln in body.split("\n") if "&" in ln]
    # table order incl. the two rows added by round-1 step S43 (cl.tab_operator_rows; not in the JSON)
    ours = [r["label"] for r in cl.tab_operator_rows(16352)["rows"]]
    check("(c) tab_operator_rows keeps the 8 ledger rows unchanged",
          [r for r in cl.tab_operator_rows(16352)["rows"] if r["id"] in {x["id"] for x in led["operator_rows"]["N=16352"]["rows"]}]
          == led["operator_rows"]["N=16352"]["rows"], "8 of 10 rows identical to operator_rows")
    check("(c) row labels vs tab:operator", tex_labels == ours,
          f"{len(ours)} rows" + ("" if tex_labels == ours else
                                 f"; tex rows without a ledger row: {[x for x in tex_labels if x not in ours]}; "
                                 f"ledger rows not in tex: {[x for x in ours if x not in tex_labels]}"), soft=True)
    # anchor-only and P2 formulas as specified, at another N
    N2 = 4096
    a0, *_ = cl.operator_terms("anchor_only_r0", N2)
    d, dv = cl.D, cl.DV
    check("(c) anchor-only formula", sum(a0.values()) == d * N2 + d * N2 + (dv + 1) * N2 + 32 * d + 32 * (dv + 1) + 1056 * d,
          f"{sum(a0.values()):,}")
    p2, st, *_ = cl.operator_terms("local_r8_p2", N2)
    r, M = 8, 45
    f = d * N2 + d * N2 + d * (d + 1) * N2 // 2 + r * d * N2 + M * (dv + 1) * N2 + 32 * (r * d + M * (dv + 1)) + 1056 * d
    check("(c) P2 formula and state", sum(p2.values()) == f and st == M * (dv + 1) + r * d + d, f"{f:,}; state {st}")
    m = 32
    dr, st, *_ = cl.operator_terms("gate_1_128_drop", N2, m, 1)
    check("(c) gate+drop formula", sum(dr.values()) == d * N2 + 64 * d * m + 1056 * d and st == 0, f"{sum(dr.values()):,}")
    pq, *_ = cl.operator_terms("per_query_topk_1_128_drop", N2, m, 1)
    check("(c) per-query top-k + drop formula", sum(pq.values()) == 32 * d * N2 + 32 * d * m + 1056 * d,
          f"{sum(pq.values()):,}")
    # rows added by S43: k-bar_O replaces k-bar (d(N-m) instead of dN, same state); per-query remainder
    ko, st_ko, kv_ko, *_ = cl.operator_terms("gate_1_128_zero_order_kbarO", N2, m, 1)
    zo, *_ = cl.operator_terms("gate_1_128_zero_order", N2, m, 1)
    check("(c) S43 gate + k-bar_O formula and state",
          sum(ko.values()) == sum(zo.values()) - d * m and st_ko == d + dv + 1 and kv_ko == m, f"{sum(ko.values()):,}")
    pz, st_pz, kv_pz, *_ = cl.operator_terms("per_query_topk_1_128_zero_order", N2, m, 1)
    fz = 32 * d * N2 + d * N2 + (dv + 1) * N2 + 32 * m * (dv + 1) + 32 * d * m + 32 * d + 32 * (dv + 1) + 1056 * d
    check("(c) S43 per-query top-k + zero-order formula and state",
          sum(pz.values()) == fz and st_pz == d + 32 * (dv + 1) and kv_pz == 32 * m, f"{fz:,}; state {st_pz}")


def test_fixed_m(led):
    fm = led["fixed_m_share"]
    a, b = fm["n_a=1"], fm["n_a=4"]
    check("(d) fixed-m share", (a["numerator"], a["denominator"], round(a["value"], 3), b["numerator"], round(b["value"], 3))
          == (385, 8192, .047, 769, .094), f"{a['numerator']}/{a['denominator']}={a['value']:.4f}, "
                                            f"{b['numerator']}/{b['denominator']}={b['value']:.4f}")
    # whole-prefill ratio tends to the share from above as n grows
    ok = True
    for key, row in fm["whole_prefill_mac_ratio"].items():
        vals = [row[str(n)] for n in cl.PREFILL_NS]
        share = fm["n_a=" + key.split(",")[0].split("=")[1]]["value"]
        ok &= all(vals[i + 1] < vals[i] for i in range(len(vals) - 1)) and vals[-1] > share
    check("(d) whole-prefill MAC ratio decreases toward the share", ok, "4 (n_a, m) rows x 6 lengths")


def test_prefill_share(led):
    ps = led["prefill_share"]
    l16, q16 = ps["fd_llama3b_16k"]["per_n"]["16384"]["share"], ps["fd_qwen8b_16k"]["per_n"]["16384"]["share"]
    check("(e) prefill share at 16K", (round(l16, 3), round(q16, 3)) == (.333, .258), f"Llama {l16:.4f}, Qwen {q16:.4f}")


def test_equal_cost(led, repo):
    ec = led["equal_cost"]
    k4, k128 = ec["key_pair"]["m=N/4"], ec["key_pair"]["m=N/128"]
    t4, t128 = ec["tight_mac"]["m=N/4"], ec["tight_mac"]["m=N/128"]
    check("(f) key-pair m=N/4", k4["nearest_k_over_64"] == "17/64" and round(k4["m_prime_over_N"], 3) == round(17 / 64, 3),
          f"m'/N = {k4['m_prime_over_N']:.5f} = {k4['m_prime_over_N_exact']} (17/64 = {17 / 64:.5f})")
    check("(f) key-pair m=N/128 ratio", round(k128["m_prime_over_m"], 1) == 3.0, f"m'/m = {k128['m_prime_over_m']:.4f}")
    check("(f) tight m=N/4", round(t4["m_prime_over_N_asymptotic"], 3) == .277 and t4["nearest_k_over_256"] == "71/256",
          f"m'/N = {t4['m_prime_over_N_asymptotic']:.5f} (~{t4['nearest_k_over_256']})")
    check("(f) tight m=N/128 ratio", round(t128["m_prime_over_m_asymptotic"], 1) == 5.0,
          f"m'/m = {t128['m_prime_over_m_asymptotic']:.4f} (N=16384: {t128['at_N']['16384']['m_prime_over_m']:.4f})")
    g = open(os.path.join(repo, "tex", "gated.tex")).read()
    g1 = " ".join(g.split())
    sp = ec["key_pair"]["summary_as_exact_keys_per_block"]["over_N"]
    ok = ("about $0.016N$ more exact keys" in g1 and "twice the exact set at $m=N/128$" in g1
          and "about three times as many exact keys" in g1 and "about five times" in g1)
    num_ok = (round(sp, 3) == .016 and round(sp * 128) == 2 and round(k128["m_prime_over_m"]) == 3
              and round(t128["m_prime_over_m_asymptotic"]) == 5)
    check("(f) equal-cost numbers of the gated.tex sentence", num_ok,
          f"summary = {sp:.4f}N = {sp * 128:.2f} x N/128; three/five times = {k128['m_prime_over_m']:.2f}/"
          f"{t128['m_prime_over_m_asymptotic']:.2f}")
    check("(f) gated.tex equal-cost sentence present", ok,
          "phrases '0.016N more exact keys', 'twice the exact set at m=N/128', 'three times', 'five times'",
          soft=True)


def test_sums_and_prose(led):
    rnd = random.Random(0)
    ok = True
    for _ in range(300):
        N = rnd.randint(1, 200000)
        m = rnd.randint(0, N)
        n_a = rnd.randint(1, 8)
        ok &= cl.eq_app_cost_ours(N, m, n_a) == cl.gate_block_macs(N, m, n_a)
    check("(g) eq:app_cost_ours == sum of App. G items", ok, "300 random (N, m, n_a)")
    ok = True
    for N in (32, 64, 4096, 16384, 4310, 4194, 1000):
        o, de = cl.prefill_tight_macs(N, 4, "mean", frac=1.0)
        ok &= de == cl.D * N * (N + 1)
        ok &= cl.keypair_prefill_pairs(N, 0.25, 1, "mean") > 0
    check("(g) dense prefill reference == d*N(N+1) MACs", ok, "7 lengths")
    tc = led["text_claims"]
    a1, a4 = tc["eq_app_cost_ours_n_a=1"], tc["eq_app_cost_ours_n_a=4"]
    ok = (a4["coef_N_per_block"] == 769 and round(a4["coef_N_per_query"]) == 24 and round(a4["coef_m_per_query"]) == 252
          and round(a4["coef_m_per_query"] / 4) == 63 and round(a4["per_query_at_m_N_over_4"]) == 87
          and round(100 * a4["share_of_dense_256N"]) == 34 and round(a1["coef_N_per_query"]) == 12
          and round(a1["per_query_at_m_N_over_4"]) == 75 and round(100 * a1["share_of_dense_256N"]) == 29)
    check("(g) App. G prose: 769, 24N, 252, 63N, 87N/34%, 12N, 75N/29%", ok,
          f"{a4['per_query_at_m_N_over_4']:.2f}N {a4['share_of_dense_256N']:.4f}; {a1['per_query_at_m_N_over_4']:.2f}N "
          f"{a1['share_of_dense_256N']:.4f}")
    ka = led["keypair_account"]
    ok = (round(ka["n_a=1"]["asymptotic_block_frac_m_N_over_4"], 3) == .297
          and round(ka["n_a=4"]["asymptotic_block_frac_m_N_over_4"], 3) == .391
          and round(ka["n_a=1"]["per_query_dense_equiv_macs_coef_N"]) == 12
          and round(ka["n_a=4"]["per_query_dense_equiv_macs_coef_N"]) == 36)
    check("(g) key-pair prose: .297/.391, 12N/36N + 256m", ok,
          f"{ka['n_a=1']['asymptotic_block_frac_m_N_over_4']:.4f}/{ka['n_a=4']['asymptotic_block_frac_m_N_over_4']:.4f}")
    p = tc["p2_covariance_vs_dense"]
    check("(g) P2 covariance ~ dense", abs(p["ratio"] - 1) < .01, f"d(d+1)/2 / 64d = {p['ratio']:.4f}")

    bad = []

    def walk(o, path, keypair):
        if isinstance(o, dict):
            for k, v in o.items():
                kp = keypair or k in ("keypair_account", "e2e_fixed_arms", "key_pair")
                if kp and re.search(r"mac", k, re.I) and "dense_equiv" not in k:
                    bad.append(path + "/" + k)
                walk(v, path + "/" + k, kp)
    walk(led, "", False)
    check("(g) key-pair keys never named MAC", not bad, "; ".join(bad) or "all key-pair MAC-like keys are dense_equiv")


def test_gate_layer(repo):
    for sub in (os.path.join(repo, "code", "anchor"), os.path.join(repo, "code", "main_campaign", "code")):
        if sub not in sys.path:
            sys.path.insert(0, sub)
    os.environ.setdefault("FD_CODE_DIR", os.path.join(repo, "code", "main_campaign", "code"))
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    import anchor_gate as ag
    g = torch.Generator().manual_seed(0)
    n, ok, worst = 0, True, ""
    for N in (32, 40, 64, 192, 205, 20):
        for frac in (1 / 4, 1 / 8, 1 / 32, 1 / 128, 71 / 256):
            for rem in ("mean", "drop"):
                for anchors in ([0], [0, 10, 21, 31]):
                    Hq, d = 2, 16
                    q, k, v = (torch.randn(Hq, N, d, generator=g) for _ in range(3))
                    cfg = dict(ag.CONFIG)
                    cfg.update(selector="fixed", level=frac, remainder=rem, anchors=anchors, block=32,
                               log_reference=False)
                    _, st = ag.gate_layer(q, k, v, d ** -0.5, cfg)
                    ref = cl.keypair_prefill_pairs(N, frac, len(anchors), rem, d=d, dv=d)
                    good = (Fraction(st["cost_pairs"]) == Hq * ref
                            and Fraction(st["exact_pairs"]) == Hq * cl.exact_pairs(N)
                            and st["cost_frac"] == ag._r(float(Hq * ref) / st["exact_pairs"]))
                    n += 1
                    if not good:
                        ok = False
                        worst = f"N={N} frac={frac} rem={rem} anchors={anchors}: {st['cost_pairs']} vs {float(Hq * ref)}"
    check("(h) gate_layer cost_pairs == closed form", ok, f"{n} configs (d=16, Hq=2, N incl. partial blocks and N<32)"
          + (f"; {worst}" if worst else ""))


def _row_cells(body, label):
    """Cells of the table row that starts with ``label`` (continuation lines joined up to \\\\)."""
    lines = body.split("\n")
    for i, ln in enumerate(lines):
        if ln.strip().startswith(label) or ("&" in ln and ln.split("&")[1].strip().startswith(label)):
            row = ln
            j = i
            while "\\\\" not in row and j + 1 < len(lines):
                j += 1
                row += " " + lines[j]
            return [c.strip() for c in row.split("\\\\")[0].split("&")]
    return None


def test_e2e_cost_columns(led, repo):
    e = led["e2e_fixed_arms"]
    want = {run: {a: cl._f3(e[run]["arms"][a]["mean_cost_frac_closed_form"])
                  for a in ("fixed_mean_1/4", "fixed_mean_1/4@a4")} for run in cl.E2E_RUNS}
    # tab:e2e: "Arm & Total & Delta & Cost & rel_q" per model, both models on one (wrapped) row
    try:
        body = tex_block(os.path.join(repo, "tex", "e2e.tex"), r"\label{tab:e2e}", r"\midrule", r"\bottomrule")
    except ValueError:
        s = open(os.path.join(repo, "tex", "e2e.tex")).read()
        i = s.index(r"\label{tab:e2e}")
        k = s.rindex(r"\begin{table", 0, i)
        body = s[k:i]
        body = body[body.index(r"\midrule") + len(r"\midrule"):body.index(r"\bottomrule")]
    got, found, ok = {}, True, True
    for label, arm in (("1 anchor", "fixed_mean_1/4"), ("4 anchors", "fixed_mean_1/4@a4")):
        c = _row_cells(body, label)
        if c is None or len(c) < 9:
            found = False
            got[label] = None
            continue
        got[label] = (c[3], c[7])
        ok &= (c[3], c[7]) == (want["fd_llama3b_16k"][arm], want["fd_qwen8b_16k"][arm])
    check("(j) tab:e2e rows '1 anchor', '4 anchors' found", found, f"tex cost cells {got}", soft=True)
    check("(j) tab:e2e cost column == ledger (rows found)", ok, f"ledger {want}")
    body = tex_block(os.path.join(repo, "tex", "appendix.tex"), r"\label{tab:app_e2e_breakdown}", r"\midrule",
                     r"\bottomrule")
    blocks = body.split(r"\midrule")
    got, found, ok = [], len(blocks) >= 2, True
    for blk, run in zip(blocks, cl.E2E_RUNS):
        for label, arm in (("1-Anchor", "fixed_mean_1/4"), ("4-Anchor", "fixed_mean_1/4@a4")):
            c = _row_cells(blk, label)
            cell = c[2] if c and len(c) > 2 else None
            got.append(cell)
            if cell is None:
                found = False
            else:
                ok &= cell == want[run][arm]
    check("(j) tab:app_e2e_breakdown rows found", found and len(got) == 4, f"tex cost cells {got}", soft=True)
    check("(j) tab:app_e2e_breakdown cost column == ledger (rows found)", ok, "1-/4-Anchor rows, both models")


def main():
    global SOFT_TEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=cl.REPO)
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--against", nargs="+", default=[],
                    help="canonical ledger JSON file(s) to compare the regenerated one with (byte-identical)")
    ap.add_argument("--soft-tex", action="store_true",
                    help="checks on manuscript prose / row labels report WARN instead of FAIL")
    ap.add_argument("--write", help="directory to write the regenerated ledger JSON into")
    a = ap.parse_args()
    SOFT_TEX = a.soft_tex
    led = cl.build(a.repo, not a.no_e2e)
    if not a.no_e2e:
        test_e2e(led, a.repo)
        test_e2e_cost_columns(led, a.repo)
    test_tab_app_cost(led, a.repo)
    test_operator_rows(led, a.repo)
    test_fixed_m(led)
    test_prefill_share(led)
    test_equal_cost(led, a.repo)
    test_sums_and_prose(led)
    if not a.no_torch:
        test_gate_layer(a.repo)
    text = json.dumps(led, indent=1) + "\n"
    if a.write:
        os.makedirs(a.write, exist_ok=True)
        with open(os.path.join(a.write, "cost_ledger.json"), "w") as f:
            f.write(text)
    for path in a.against:
        same = os.path.exists(path) and open(path).read() == text
        rel = os.path.relpath(path, a.repo)
        check("(i) regenerated JSON == canonical", same, path if rel.startswith("..") else rel)
    tail = f" (WARN: {', '.join(WARNS)})" if WARNS else ""
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}{tail}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
