#!/usr/bin/env python3
"""tests_cost_propE.py - acceptance tests of code/tools/cost_propE.py (Proposition E, step S30).

  (1)/(6) brute force == closed form, item by item: code/tools/propE_bruteforce.py executes the two-pass
          design and counts every MAC, HBM byte, exponential, row normalization, temporary allocation and
          selection pass; cost_propE.prefill_counts must give the same number for every item (random and
          structured configurations: d != d_v, B in {2,4}, n_a in {1,2,3,4}, g in {1,2,3}, G in {1,2,3},
          P in {2,3,4}, mean/drop, fixed fraction and fixed m, partial blocks, reuse variant)
      (1b) the per-block formulas as printed in the draft (propE_block) == group_terms at G = 1
      (1c) the simulated design computes the operator: its output equals anchor_gate.gate_layer (fp32)
          and does not depend on G, P or the reuse variant
      (6b) GQA gather: u in [m, min(N, g m)] in every simulated block; both ends attained
  (2)/(7) MAC ledger == eq:app_cost_ours / tab:app_cost (45,768,736 at N=16384, m=N/4, n_a=4), the reuse and
          two-pass rows listed separately; tab:app_cost rows of tex/appendix.tex unchanged (--soft-tex: WARN)
  (3)     key-pair conversion: 2d pairs = eq + (n_a-1)dN + (d_v+1)m - L(d+d_v+1) == anchor_gate account per
          block; summed over the e2e inputs it reproduces the cost column .300 / .393 (both models)
  (4)/(8) roofline JSON: every assumption present; every item has a ledger and a bound; g values present
  (5)/(9) draft text (results/round1/S30/propE_draft.tex): conclusion + conditions present, GQA gather
          written as an interval with per-head selection, every quoted number == roofline JSON
  (i)     optional --against FILE ...: regenerated JSON byte-identical to each FILE

Exit status 0 iff no check FAILs.  Usage:
  python3 code/tools/tests_cost_propE.py [--repo DIR] [--no-torch] [--no-e2e] [--soft-tex]
         [--write DIR] [--against JSON ...] [--draft TEX]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import cost_ledger as cl  # noqa: E402
import cost_propE as pe  # noqa: E402
import propE_bruteforce as bf  # noqa: E402

FAILS, WARNS = [], []
SOFT = False


def check(name, ok, detail="", soft=False):
    if ok:
        verdict = "PASS"
    elif soft and SOFT:
        verdict = "WARN"
        WARNS.append(name)
    else:
        verdict = "FAIL"
        FAILS.append(name)
    print(f"{name}: {detail} -> {verdict}")


# ------------------------------------------------------------------ (1), (6): brute force vs closed form
def _compare(tot, ctr):
    """Item-by-item differences between closed-form totals and simulator counters."""
    diffs = []
    cm = dict(tot["mac"])
    cm["exact_qk"] = cm.get("exact_qk", 0) + cm.pop("reuse_saving", 0)
    for sec, closed, sim in (("MAC", cm, ctr.mac), ("bytes", {**tot["bytes_kv"], **tot["bytes_other"]}, ctr.byt),
                             ("exp", tot["exp"], ctr.exp)):
        for key in sorted(set(closed) | set(sim)):
            if closed.get(key, 0) != sim.get(key, 0):
                diffs.append(f"{sec}:{key} closed {closed.get(key, 0)} sim {sim.get(key, 0)}")
    if tot["temp_hbm_groups"] != ctr.group_peaks:
        diffs.append(f"temp {tot['temp_hbm_groups']} vs {ctr.group_peaks}")
    if tot["n_groups"] and set(ctr.sel_passes) != {tot["selection_passes"]}:
        diffs.append(f"selection passes {tot['selection_passes']} vs {sorted(set(ctr.sel_passes))}")
    return diffs


def _anchors(L, n_a):
    return [0] if n_a == 1 else sorted({0, *[int(round(i * (L - 1) / (n_a - 1))) for i in range(1, n_a)]})


def test_bruteforce():
    rng = np.random.default_rng(12345)
    configs = []
    # structured sweep (small d to keep it fast); d != d_v and B = 4 in part of it
    for (d, dv, B), L, n_a, g, G, P, rem, reuse, msel, n in itertools.product(
            ((8, 8, 2), (8, 12, 4)), (4, 8), (1, 3), (1, 3), (1, 3), (2, 4), ("mean", "drop"), (False, True),
            (("frac", 0.25), ("frac", 71 / 256), ("abs", 9)), (37, 64)):
        if n_a > L:
            continue
        configs.append((d, dv, B, L, n_a, g, G, P, rem, reuse, msel, n))
    # a few larger / odd ones
    configs += [(16, 16, 2, 32, 4, 2, 2, 3, "mean", True, ("frac", 0.125), 205),
                (16, 16, 2, 32, 1, 1, 4, 2, "mean", False, ("abs", 40), 180),
                (6, 10, 2, 5, 2, 3, 2, 3, "mean", True, ("frac", 0.5), 53),
                (6, 10, 2, 5, 5, 2, 1, 4, "drop", False, ("frac", 1.0), 31)]
    n_ok, bad, items, hist_bits = 0, [], set(), {}
    for d, dv, B, L, n_a, g, G, P, rem, reuse, (mk, mv), n in configs:
        q = rng.standard_normal((g, n, d))
        k = rng.standard_normal((n, d))
        v = rng.standard_normal((n, dv))
        kw = dict(frac=mv) if mk == "frac" else dict(m_abs=mv)
        anchors = _anchors(L, n_a)
        _, ctr = bf.simulate(q, k, v, L=L, anchors=anchors, remainder=rem, G=G, P=P, B=B, reuse=reuse, **kw)
        c = pe.Cfg(d=d, dv=dv, L=L, n_a=len(anchors), g=g, P=P, B=B, remainder=rem, reuse=reuse)
        tot = pe.prefill_counts(n, c, G=G, union=ctr.unions, **kw)
        diffs = _compare(tot, ctr)
        items |= set(ctr.mac) | set(ctr.byt) | set(ctr.exp)
        if getattr(ctr, "hist_bits", 0):
            hist_bits[P] = max(hist_bits.get(P, 0), ctr.hist_bits)
        if diffs:
            bad.append(f"cfg d={d},dv={dv},B={B},L={L},n_a={n_a},g={g},G={G},P={P},{rem},reuse={reuse},{mk}={mv},n={n}: "
                       + "; ".join(diffs[:4]))
        else:
            n_ok += 1
    check("(1)/(6) brute force == closed form, every item (MAC, bytes, exp, temp, passes)", not bad,
          f"{n_ok}/{len(configs)} configurations, {len(items)} distinct items" + (f"; first: {bad[0]}" if bad else ""))
    check("(1) radix select over fp32 scores: digit width 32/16/11 bits for P = 2/3/4", hist_bits == {2: 32, 3: 16, 4: 11},
          f"observed {dict(sorted(hist_bits.items()))} (P = 4: 2,048 counters per pass)")
    return configs


def test_block_formula():
    """(1b) the printed per-block formulas == group_terms (G = 1), for u anywhere in the GQA interval."""
    bad, n = [], 0
    for d, dv, L, n_a, g, P, B, rem, reuse in itertools.product((8, 128), (8, 12, 128), (4, 32, 128), (1, 2, 4),
                                                              (1, 3, 4), (2, 3, 4), (2, 4), ("mean", "drop"),
                                                              (False, True)):
        c = pe.Cfg(d=d, dv=dv, L=L, n_a=n_a, g=g, P=P, B=B, remainder=rem, reuse=reuse)
        for N, m in ((100, 1), (100, 25), (4096, 1024), (16384, 4096), (1000, 1000)):
            lo, hi = pe.union_bounds(N, m, g)
            for u in sorted({lo, hi, (lo + hi) // 2}):
                t = pe.group_terms([N], [m], [u], c)
                pb = pe.propE_block(N, m, c, u=u)
                two = sum(v for key, v in t["mac"].items() if key != "reuse_saving")
                got = dict(mac_two_pass=two * 1, mac_two_pass_reuse=two + (t["mac"]["reuse_saving"] if reuse else -g * n_a * d * m),
                           mac_ledger=pe.mac_ledger_total(t["mac"], g * m, c),
                           bytes_per_kv_head=sum(t["bytes_kv"].values()) + sum(t["bytes_other"].values()),
                           exp_per_head=(t["exp"]["anchor_exp"] + t["exp"]["block_exp"]) // g,
                           row_normalizations_per_head=t["exp"]["row_normalization"] // g,
                           temp_hbm_per_head=t["temp_hbm"] // g, selection_passes=t["selection"]["passes"],
                           selection_read_per_head=t["selection"]["read_bytes"] // g,
                           selection_write_per_head=t["selection"]["write_bytes"] // g,
                           bytes_read_per_kv_head=pe.split_rw({**t["bytes_kv"], **t["bytes_other"]})[0],
                           bytes_write_per_kv_head=pe.split_rw({**t["bytes_kv"], **t["bytes_other"]})[1])
                want = dict(pb)
                for key in ("mac_two_pass", "mac_two_pass_reuse", "mac_ledger"):
                    want[key] = pb[key] * g
                for key in got:
                    if got[key] != want[key]:
                        bad.append(f"{key} d={d} dv={dv} L={L} n_a={n_a} g={g} P={P} B={B} {rem} reuse={reuse} N={N} m={m} u={u}: {got[key]} vs {want[key]}")
                n += 1
    check("(1b) printed per-block formulas == group_terms", not bad, f"{n} cases" + (f"; {bad[0]}" if bad else ""))


def test_output_vs_gate_layer(repo):
    """(1c) the simulated design computes the operator of anchor_gate.gate_layer; G/P/reuse invariant."""
    for sub in (os.path.join(repo, "code", "anchor"), os.path.join(repo, "code", "main_campaign", "code")):
        if sub not in sys.path:
            sys.path.insert(0, sub)
    os.environ.setdefault("FD_CODE_DIR", os.path.join(repo, "code", "main_campaign", "code"))
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    import anchor_gate as ag
    gen = torch.Generator().manual_seed(7)
    worst, n, bad, inv_bad = 0.0, 0, [], []
    for L, anchors in ((8, [0]), (8, [0, 3, 5, 7]), (32, [0]), (32, [0, 10, 21, 31])):
        for n_tok in (40, 100, 205):
            for frac in (0.25, 0.125, 71 / 256):
                for rem in ("mean", "drop"):
                    for g in (1, 3):
                        d = 16
                        q = torch.randn(g, n_tok, d, generator=gen)
                        k = torch.randn(n_tok, d, generator=gen)
                        v = torch.randn(n_tok, d, generator=gen)
                        cfg = dict(ag.CONFIG)
                        cfg.update(selector="fixed", level=frac, remainder=rem, anchors=anchors, block=L, log_reference=False)
                        ref, _ = ag.gate_layer(q, k.expand(g, -1, -1).contiguous(), v.expand(g, -1, -1).contiguous(),
                                               d ** -0.5, cfg)
                        ref = ref.double().numpy()
                        outs = []
                        for G, P, reuse in ((1, 2, False), (3, 4, True), (2, 3, False)):
                            o, _ = bf.simulate(q.double().numpy(), k.double().numpy(), v.double().numpy(), L=L,
                                               anchors=anchors, frac=frac, remainder=rem, G=G, P=P, reuse=reuse)
                            outs.append(o)
                        err = float(np.abs(outs[0] - ref).max())
                        worst = max(worst, err)
                        inv = max(float(np.abs(outs[i] - outs[0]).max()) for i in (1, 2))
                        n += 1
                        if err > 1e-4:
                            bad.append(f"L={L} anchors={anchors} n={n_tok} frac={frac} {rem} g={g}: {err:.2e}")
                        if inv > 1e-10:
                            inv_bad.append(f"L={L} n={n_tok} {rem} g={g}: {inv:.1e}")
    check("(1c) simulated two-pass design == anchor_gate.gate_layer output", not bad,
          f"{n} configs, max |diff| {worst:.2e} (fp32 reference)" + (f"; {bad[0]}" if bad else ""))
    check("(1c) output invariant under G, P and the reuse variant", not inv_bad, "; ".join(inv_bad[:2]) or "max diff <= 1e-10")


def test_gqa_interval():
    """(6b) m <= u <= min(N, g m) always; lower end (identical heads) and upper ends (disjoint sets; N cap) attained."""
    rng = np.random.default_rng(3)
    ok, detail = True, []
    # random: inside the interval
    for g in (2, 3, 4):
        q = rng.standard_normal((g, 96, 8))
        k = rng.standard_normal((96, 8))
        v = rng.standard_normal((96, 8))
        _, ctr = bf.simulate(q, k, v, L=8, anchors=[0, 4], frac=0.25)
        for s, u in ctr.unions.items():
            m = cl.m_for_frac(s, 0.25)
            ok &= m <= u <= min(s, g * m)
    detail.append("random: inside")
    # identical heads -> u = m
    q1 = rng.standard_normal((1, 96, 8))
    _, ctr = bf.simulate(np.repeat(q1, 3, axis=0), k, v, L=8, anchors=[0, 4], frac=0.25)
    lo = all(u == cl.m_for_frac(s, 0.25) for s, u in ctr.unions.items())
    detail.append(f"identical heads u=m: {lo}")
    # disjoint sets: head h prefers keys j = h mod g -> u = g m
    g, n, d = 3, 96, 8
    kk = 0.01 * rng.standard_normal((n, d))
    for j in range(n):
        kk[j, j % g] += 5.0 + 0.1 * rng.standard_normal()
    qq = 0.01 * rng.standard_normal((g, n, d))
    for h in range(g):
        qq[h, :, h] += 5.0
    _, ctr = bf.simulate(qq, kk, rng.standard_normal((n, d)), L=8, anchors=[0], frac=0.25)
    hi = all(u == min(s, g * cl.m_for_frac(s, 0.25)) for s, u in ctr.unions.items() if s >= 16)
    detail.append(f"disjoint u=g m: {hi}")
    # N cap: m = s -> u = s = min(N, g m)
    _, ctr = bf.simulate(rng.standard_normal((3, 40, 8)), rng.standard_normal((40, 8)), rng.standard_normal((40, 8)),
                         L=8, anchors=[0], frac=1.0)
    cap = all(u == s for s, u in ctr.unions.items())
    detail.append(f"N cap u=N: {cap}")
    check("(6b) GQA gather u in [m, min(N, g m)], ends attained", ok and lo and hi and cap, "; ".join(detail))


# ------------------------------------------------------------------ (2), (7)
def test_table8(repo):
    ok, det = True, []
    for N in cl.TAB_APP_COST_NS:
        m = N // 4
        for n_a in (1, 4):
            pb = pe.propE_block(N, m, pe.Cfg(n_a=n_a))
            ok &= pb["mac_ledger"] == cl.eq_app_cost_ours(N, m, n_a) == cl.gate_block_macs(N, m, n_a)
    bc = pe.block_checks()["N=16384,m=N/4,n_a=4"]
    ok &= bc["mac_ledger_eq_app_cost_ours"] == 45768736
    det.append(f"eq:app_cost_ours(16384, 4096, 4) = {bc['mac_ledger_eq_app_cost_ours']:,}")
    reuse_ok = bc["mac_ledger_reuse"] == 45768736 - 4 * 128 * 4096 == 43671584
    two_ok = bc["mac_two_pass"] == 45768736 + 129 * 4096 == 46297120
    det.append(f"reuse row {bc['mac_ledger_reuse']:,}, two-pass row {bc['mac_two_pass']:,} (listed separately)")
    check("(2)/(7) MAC ledger reproduces eq:app_cost_ours and Table 8; reuse/two-pass rows separate",
          ok and reuse_ok and two_ok, "; ".join(det))
    # table rows as printed (S09 script) still in the tex
    body = open(os.path.join(repo, "tex", "appendix.tex")).read()
    rows = cl.tab_app_cost()["latex_rows"]
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    present = all(norm(r) in norm(body) for r in rows)
    check("(2) tab:app_cost rows of tex/appendix.tex == cost_ledger rows", present, f"{len(rows)} rows", soft=True)


# ------------------------------------------------------------------ (3)
def test_keypair(led):
    bad, n = [], 0
    for N in (33, 64, 100, 1000, 4096, 16352, 16384):
        for m in sorted({1, max(1, N // 128), N // 4, N // 2, N}):
            for n_a in (1, 2, 4):
                n += 1
                if pe.keypair_from_mac(N, m, n_a) != cl.keypair_block_pairs(N, m, n_a):
                    bad.append(f"N={N} m={m} n_a={n_a}")
    check("(3) 2d pairs = eq:app_cost_ours + (n_a-1)dN + (d_v+1)m - L(d+d_v+1) per block", not bad,
          f"{n} blocks" + (f"; {bad[0]}" if bad else ""))
    if "e2e_keypair_check" not in led:
        return
    e = led["e2e_keypair_check"]
    det, ok = [], True
    for run, row in e.items():
        for arm, want in (("fixed_mean_1/4", ".300"), ("fixed_mean_1/4@a4", ".393")):
            r = row[arm]
            ok &= (r["display"] == want and r["bit_exact_vs_cost_ledger"] and r["n_unit_json"] == 200
                   and r["max_abs_diff_mean_vs_unit_json"] < 1e-12)
            det.append(f"{row['model']} {arm} {r['mean_cost_frac']:.4f} ({r['display']})")
    check("(3) pair conversion reproduces the e2e cost column .300/.393", ok, "; ".join(det))


# ------------------------------------------------------------------ (4), (8)
def test_json(led):
    hw = led["hardware"]
    need = ("peak_flops_per_s", "hbm_bytes_per_s", "ridge_flop_per_byte", "mufu_per_s", "mufu_note", "l2_bytes",
            "peak_flops_note", "hbm_note", "l2_note")
    ok = all(k in hw for k in need) and 290 < hw["ridge_flop_per_byte"] < 300
    ok &= all(k in led["scenarios"] for k in ("no_l2_reuse", "kv_l2_resident", "bounds"))
    ok &= all(k in led["design"] for k in ("pass1", "selection", "pass2", "gqa", "dense_reference",
                                          "per_block_selection", "shared_selection"))
    check("(4) roofline.json states every assumption", ok,
          f"ridge {hw['ridge_flop_per_byte']:.1f} FLOP/B, MUFU {hw['mufu_per_s']:.3g}/s, scenarios and design listed")
    ids = {it["id"] for it in led["items"]}
    allowed = {"MAC", "bytes", "exp", "temp_memory", "not_counted"}
    ok2 = all(it["ledger"] in allowed and it["bound"] for it in led["items"])
    ok2 &= all(it.get("direction") in ("read", "write") for it in led["items"] if it["ledger"] == "bytes")
    c = pe.Cfg(n_a=4, g=3, reuse=True)
    t = pe.group_terms([100], [25], [50], c)
    used = set(t["mac"]) | set(t["bytes_kv"]) | set(t["bytes_other"]) | set(t["exp"]) | {"temp_hbm"}
    dt = pe.dense_tile(10, 4, c)
    used |= set(dt["mac"]) | set(dt["bytes_kv"]) | set(dt["bytes_other"]) | set(dt["exp"])
    missing = sorted(used - ids)
    gq = led["gqa_g_values"]
    ok2 &= not missing and gq["Llama-3.2-3B"]["g"] == 3 and gq["Qwen3-8B-Base"]["g"] == 4
    check("(8) every item has its ledger (MAC/bytes/exp/temp/not counted) and bound; g values", ok2,
          f"{len(led['items'])} items" + (f"; missing {missing}" if missing else "") + "; g = 3 (Llama), 4 (Qwen)")
    # g matches the model manifests
    okg = True
    for run, model in cl.E2E_RUNS.items():
        mp = os.path.join(cl.REPO, "data", "wl", run, "model_manifest.json")
        if os.path.exists(mp):
            cfg = json.load(open(mp))["config"]
            okg &= int(cfg["num_attention_heads"]) // int(cfg["num_key_value_heads"]) == gq[model]["g"]
    check("(8) g = H_q / H_kv from data/wl/*/model_manifest.json", okg, "Llama 24/8, Qwen 32/8")


# ------------------------------------------------------------------ (5), (9): draft text
def draft_numbers(led):
    """Display strings the draft quotes, recomputed here from the raw headline values (independently of
    cost_propE.draft_strings) and compared with the JSON's headline.draft_strings."""
    h = led["headline"]
    rng = lambda vals, fmt: (fmt.format(min(vals)), fmt.format(max(vals)))  # noqa: E731
    a = [h[f"asym_L32_G1_n_a{n}_P{P}"] for n in (1, 4) for P in (2, 4)]
    ai = [h[f"asym_L32_Ginf_n_a{n}_P{P}"] for n in (1, 4) for P in (2, 4)]
    p16 = [h[f"prefill_N16384_L32_G1_n_a{n}_g1_m=N/4"] for n in (1, 4)]
    p128 = [h[f"prefill_N131072_L32_G1_n_a{n}_g1_m=N/4"] for n in (1, 4)]
    lg = list(h["LG_for_ridge_m=N/4_g1"].values())
    gq_same = [v for g in (3, 4) for n in (1, 4)
               for v in h[f"prefill_N16384_L32_G1_n_a{n}_g{g}_m=N/4"]["bytes_ratio_no_l2_identical_sets_P2_P4"]]
    gq_disj = [v for g in (3, 4) for n in (1, 4)
               for v in h[f"prefill_N16384_L32_G1_n_a{n}_g{g}_m=N/4"]["bytes_ratio_no_l2_disjoint_sets_P2_P4"]]
    hw = led["hardware"]
    exp = dict(flops_q_1=f"{h['asym_L32_G1_n_a1_P2']['flops_per_q']:.0f}",
               flops_q_4=f"{h['asym_L32_G1_n_a4_P2']['flops_per_q']:.0f}",
               bytes_q=rng([x["bytes_per_q"] for x in a], "{:.1f}"), ai=rng([x["ai"] for x in a], "{:.1f}"),
               dense_ai=f"{h['dense_ai_g1']:.0f}", ridge=f"{hw['ridge_flop_per_byte']:.0f}",
               bytes_ratio=rng([x["bytes_ratio"] for x in a], "{:.1f}"),
               bytes_ratio_G_inf=rng([x["bytes_ratio"] for x in ai], "{:.2f}"),
               prefill16_time_no_l2=rng([v for x in p16 for v in x["time_ratio_no_l2"]], "{:.1f}"),
               prefill128_time_no_l2=rng([v for x in p128 for v in x["time_ratio_no_l2"]], "{:.1f}"),
               LG_ridge=(f"{100 * int(min(lg) // 100):,}", f"{100 * int(-(-max(lg) // 100)):,}"),
               gqa_identical_sets=rng(gq_same, "{:.1f}"), gqa_disjoint_sets=rng(gq_disj, "{:.1f}"),
               l2_time_1=rng(p16[0]["time_ratio_l2"], "{:.2f}"), l2_time_4=rng(p16[1]["time_ratio_l2"], "{:.2f}"),
               l2_bw=(f"{min(v for x in p16 for v in x['required_l2_bw_ratio']):.1f}",
                      f"{max(v for x in p16 for v in x['required_l2_bw_ratio']):.0f}"),
               kv_head_128k_mib=f"{2 * 256 * 131072 / 2 ** 20:.0f}", peak_tflops=f"{hw['peak_flops_per_s'] / 1e12:.0f}",
               breakeven_N4=f"{-(-max(h['g4_exceptions_breakeven_union_over_m'][f'N={N},m=N/4,G=16,n_a=1,g=4,P=2'] for N in (65536, 131072)) * 100 // 1) / 100:.2f}",
               breakeven_1024_64k=f"{int(h['g4_exceptions_breakeven_union_over_m']['N=65536,m=1024,G=4,n_a=1,g=4,P=2'] * 10) / 10:.1f}",
               f0_bytes_ratio=f"{min(h['asym_L32_G1_g1_m_over_N_to_0_bytes_ratio'].values()):.2f}",
               hbm_tbs=f"{hw['hbm_bytes_per_s'] / 1e12:.2f}", mufu=f"{hw['mufu_per_s'] / 1e12:.1f}")
    return {k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in exp.items()}


def test_draft(led, path):
    if not path or not os.path.exists(path):
        check("(5)/(9) draft text present", False, f"missing {path}", soft=True)
        return
    s = open(path).read()
    flat = re.sub(r"\s+", " ", s)
    ok9 = ("\\min(N, g m)" in flat or "\\min(N, gm)" in flat) and "own" in flat and "interval" in flat
    check("(9) GQA gather written as an interval [m, min(N, g m)] with per-head selection", ok9)
    ok5 = all(w in flat for w in ("memory-bound", "a speedup requires", "Under this model, with $L=32$",
                                  "and with a selection per block also a smaller $m$"))
    check("(5) proposition states the conclusion and the conditions (fallback sentence present)", ok5)
    nums = draft_numbers(led)
    js = {k: (tuple(v) if isinstance(v, list) else v) for k, v in led["headline"]["draft_strings"].items()}
    check("(5) headline.draft_strings == independent recomputation", js == nums,
          "" if js == nums else f"{sorted(set(js.items()) ^ set(nums.items()))}")
    pats = {"flops_q_1": "${}N$", "flops_q_4": "${}N$", "bytes_q": "${}N$ to ${}N$ bytes", "ai": "{} to {} FLOP/B",
            "dense_ai": "{} FLOP/B", "ridge": "{} FLOP per byte", "bytes_ratio": "{} to {} times the bytes",
            "bytes_ratio_G_inf": "{} to {} as $G", "prefill16_time_no_l2": "{} to {} times the dense kernel's",
            "prefill128_time_no_l2": "({} to {} at 128K)", "LG_ridge": "{} to {} queries per selection",
            "gqa_identical_sets": "{} to {} if the $g$ sets coincide", "gqa_disjoint_sets": "{} to {} if they are disjoint",
            "l2_time_1": "{} to {} of the dense kernel's with one anchor row", "l2_time_4": "{} to {} with four",
            "l2_bw": "{} to {} times the L2 bandwidth", "kv_head_128k_mib": "({}~MiB)", "peak_tflops": "({} TFLOPS)",
            "hbm_tbs": "{}~TB/s", "mufu": "${} \\times 10^{{12}}$ per second",
            "breakeven_N4": "a union of at most ${}m$ rows", "breakeven_1024_64k": "a union of up to ${}m$ rows at 64K",
            "f0_bytes_ratio": "(still {} times the bytes as $m/N \\to 0$)"}
    missing = []
    for k, v in nums.items():
        txt = pats[k].format(*(v if isinstance(v, tuple) else (v,)))
        if txt not in flat:
            missing.append(txt)
    check("(5) every number quoted in the draft == roofline JSON", not missing,
          f"{len(nums)} quoted values" + (f"; MISSING {missing}" if missing else ""))
    below = led["headline"]
    worst = below["L32_per_block_(N,m,G,n_a,g)_below_1_no_l2_worst_end"]
    best = below["L32_per_block_(N,m,G,n_a,g)_below_1_no_l2_best_end"]
    ok_only = (all(G == 16 and m in ("N/8", "1024") for N, m, G, n_a, g in best if g == 1)
               and all(G == 16 and m in ("N/8", "1024") for N, m, G, n_a, g in worst)
               and {(N, m, G, n_a) for N, m, G, n_a, g in best if g == 4 and not (G == 16 and m in ("N/8", "1024"))}
               == {(65536, "N/4", 16, 1), (131072, "N/4", 16, 1), (65536, "1024", 4, 1), (131072, "1024", 4, 1)})
    check("(5) 'only when 16 blocks share each pass and m <= N/8' (+ g = 4 favourable-end exceptions) == grid",
          ok_only, f"{len(best)} best-end / {len(worst)} worst-end points below 1")


def main():
    global SOFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=cl.REPO)
    ap.add_argument("--no-torch", action="store_true")
    ap.add_argument("--no-e2e", action="store_true")
    ap.add_argument("--soft-tex", action="store_true")
    ap.add_argument("--write", help="directory to write the regenerated roofline.json into")
    ap.add_argument("--against", nargs="+", default=[])
    ap.add_argument("--draft", default=os.path.join(cl.REPO, "results", "round1", "S30", "propE_draft.tex"))
    a = ap.parse_args()
    SOFT = a.soft_tex
    test_bruteforce()
    test_block_formula()
    test_gqa_interval()
    if not a.no_torch:
        test_output_vs_gate_layer(a.repo)
    test_table8(a.repo)
    led = pe.build(a.repo, not a.no_e2e)
    test_keypair(led)
    test_json(led)
    test_draft(led, a.draft)
    text = json.dumps(led, indent=1) + "\n"
    if a.write:
        os.makedirs(a.write, exist_ok=True)
        with open(os.path.join(a.write, "roofline.json"), "w") as f:
            f.write(text)
    for path in a.against:
        same = os.path.exists(path) and open(path).read() == text
        check("(i) regenerated roofline JSON == canonical", same, os.path.relpath(path, a.repo))
    tail = f" (WARN: {', '.join(WARNS)})" if WARNS else ""
    print(f"{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}{tail}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
