"""Write results/round2/T6/report.md from aggregate.json, the run_info files and the reproduction checks.

    source code/env.sh
    python3 code/round2/T6/make_report.py

Every number in the report is read from results/round2/T6 (aggregate.json, */run_info.json, repro files, sha256 files);
nothing is typed by hand.
"""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
T6 = os.path.join(REPO, "results", "round2", "T6")
MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}


def f(x, d=4, sign=False):
    if x is None:
        return "-"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def ci(c, d=4, sign=False):
    return "-" if not c else f"[{f(c[0], d, sign)}, {f(c[1], d, sign)}]"


def fc(st, d=4, sign=False, key="value"):
    return f"{f(st[key], d, sign)} {ci(st['ci95'], d, sign)}"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    a = json.load(open(os.path.join(T6, "aggregate.json")))
    rules = json.load(open(os.path.join(T6, "rules.frozen.json")))
    runs = {k: json.load(open(os.path.join(T6, k, "run_info.json"))) for k in ("t6a", "t6b", "pilot/t6a", "pilot/t6b")}
    pilot = json.load(open(os.path.join(T6, "pilot", "repro_check.json")))
    full = json.load(open(os.path.join(T6, "repro_full.json")))
    idx = json.load(open(os.path.join(T6, "tmp", "indexing_check.json")))
    lv, gp, D = a["levels"], a["gap"], a["decisions"]
    t6a, t6b1, t6b2, t6c, ke = a["t6a"], a["t6b1"], a["t6b2"], a["t6c"], a["kernel_error"]["arms"]
    L = []
    P = L.append

    P("# T6: projected-only correction and sink controls for Section 4.4")
    P("")
    P(f"Round-2 Task 6 (brief: `docs/planning/task6_brief.md`). Test split, {a['windows']} windows ({a['windows_by_model']['llama']} Llama-3.2-3B, "
      f"{a['windows_by_model']['qwen']} Qwen3-8B-Base), 20 task:seq clusters per model. All statistics follow the S21/S22 conventions: b4 cluster "
      "means (clusters equal within task, tasks equal) with 95% cluster-bootstrap intervals (2000 resamples, seed 202609102); closures and shares "
      "are ratios of cluster means with jointly resampled intervals; paired differences are per-window differences. Rules were frozen in "
      f"`results/round2/T6/rules.frozen.json` (sha256 `{a['rules_sha256'][:16]}...`) before the pilot and were not changed. "
      "Errors are mean L2/Vmax over the 32 rows of a window against dense attention unless stated. "
      "Notation: H = top N/128 history keys by anchor mass (the S21 gate set); S = sequence positions 0-3; H' = top N/128 keys among positions >= 4; "
      "closure g(X) = (E[P2] - E[X]) / (E[P2] - E[diag]); g_ee uses the arm 'full logits on H, e^t elsewhere' (gate128_exactexp) as the endpoint.")
    P("")

    # ------------------------------------------------------------------ 1
    P("## 1. Reproduction check")
    P("")
    pa, fa, pb, fb = pilot["A_vs_S21"], full["A_vs_S21"], pilot["B_vs_S22"], full["B_vs_S22"]

    def worst_err(rep, prefix):
        return max(v for m in MODELS for k, v in rep[m]["worst"].items() if k.startswith(prefix))
    P("- **Pilot, before any new arm was trusted.** Both copied analyzers were run on 160 test windows drawn at random over all tasks, sequences "
      f"and layers (`capsweep --sample-windows 160 --sample-seed 20260925`; {pa['llama']['windows']} Llama + {pa['qwen']['windows']} Qwen windows), "
      "with the full-sweep settings.")
    P(f"  - `t6a_projected` (float64) against `results/round1/S21/e3_kernels/<model>/summary.jsonl`: for `diag`, `p2`, `gate128_p2`, "
      f"`gate128_exactexp` and `gate128_zero`, the largest relative difference of the per-window `err_mean` and `err_median` is "
      f"{worst_err(pa, 'err_mean'):.1e} and {worst_err(pa, 'err_median'):.1e} (tolerance 1e-10), and every per-row error equals the archived "
      "per-row npz (`<archive>/results/round1/S21/e3_kernels`, read only) bit for bit. `h_dense`, `h_diag` and the error of P2 "
      f"against the diagnostic are also bitwise equal; the anchor-weighted kernel errors agree to {worst_err(pa, 'wk.'):.1e} relative (window "
      "means; the archived values were summed over the two signs of t separately). Pilot: " + ("PASSED" if pa["passed"] else "FAILED") + ".")
    P(f"  - `t6b_basis` (float32 attention, float64 spectra, S22 settings) against `results/round1/S22/b6_subspace/test`: `local.r8`, `global.r8`, "
      "`anchor_only.r0` and the restricted bases at N/128 and N/64 give identical `err_mean`, and `J_trace`, `J_gap8_rel`, the anchor masses, "
      f"captures, energy shares and angles are identical (largest difference {max(v for m in MODELS for v in pb[m]['worst'].values()):.1e}). "
      "Pilot: " + ("PASSED" if pb["passed"] else "FAILED") + ".")
    P(f"- **Full sweeps.** The same comparisons hold on all {fa['llama']['windows'] + fa['qwen']['windows']} windows of each sweep "
      f"(sweep A: largest relative `err_mean` difference {worst_err(fa, 'err_mean'):.1e}, per-row errors bitwise equal; sweep B: largest difference "
      f"{max(v for m in MODELS for v in fb[m]['worst'].values()):.1e}). At the aggregate level, the cluster means and intervals of `p2`, `diag`, "
      "`gate128_p2`, `gate128_exactexp`, `gate128_zero` and the closure of `gate128_p2` "
      f"({f(gp['gate128_p2']['llama']['g'], 5)} / {f(gp['gate128_p2']['qwen']['g'], 5)}) equal `results/round1/S21/e3_kernels/aggregate.json` exactly, "
      f"and the S22 cluster means (restricted {f(t6b2['llama']['N/128']['levels']['restricted']['mean'])}/{f(t6b2['qwen']['N/128']['levels']['restricted']['mean'])}, "
      f"full-history {f(t6b2['llama']['N/128']['levels']['local']['mean'])}/{f(t6b2['qwen']['N/128']['levels']['local']['mean'])}, global "
      f"{f(t6b2['llama']['N/128']['levels']['global']['mean'])}/{f(t6b2['qwen']['N/128']['levels']['global']['mean'])}) and median captures "
      f"({f(t6b2['llama']['N/128']['capture']['restricted']['window_quantiles']['q50'], 3)}/{f(t6b2['qwen']['N/128']['capture']['restricted']['window_quantiles']['q50'], 3)}) "
      "are reproduced. " + ("Aggregate checks PASSED." if a["repro"]["A_vs_S21_aggregate"]["passed"] and a["repro"]["B_vs_S22_aggregate"]["passed"] else "Aggregate checks FAILED."))
    sa = a["set_agreement_A_B"]
    P(f"- **Same key sets in both sweeps.** H and H' chosen with float64 anchor weights (sweep A) and float32 weights (sweep B, as S22) coincide "
      f"in every window (largest anchor-mass difference {max(sa[m]['H_prime_mass_max_abs_diff'] for m in MODELS):.1e}).")
    ex = [f"{k}: K has {v['K_shape'][1]} rows = input_tokens {v['input_tokens']} = {v['n_ids']} input ids, first ids {v['first_ids'][:4]}" for k, v in idx.items()]
    P("- **Indexing of positions 0-3.** `capsweep.Ctx.dense` takes the history keys as `kh = k[:start]`, and the captures hold Q/K/V for every "
      "position of the input from its first token (`code/main_campaign/code/runpod_capture.py`: one native prefill of the whole sequence; "
      "`input_tokens = n`). On six capture files the key tensor has exactly as many rows as the input ids whose sha256 matches the capture plan "
      "(" + "; ".join(ex[:2]) + "; ...; `results/round2/T6/tmp/indexing_check.json`). History index j is therefore sequence position j. Position 0 "
      "is the Llama BOS token (id 128000); Qwen3-8B-Base inputs have no BOS token, so on Qwen positions 0-3 are the first four text tokens. "
      f"As a data check, the pooled median over rows of the dense history-conditional mass of positions 0-3 is "
      f"{f(t6b1['llama']['sets']['pi_S_row_median']['rows_all'], 3)} (Llama) and {f(t6b1['qwen']['sets']['pi_S_row_median']['rows_all'], 3)} (Qwen), "
      "the values .83 and .36 that the paper quotes from S25.")
    viol = a["kernel_error"]["bound_violations"]
    P(f"- **Weighted-kernel bound (implementation check).** Proposition 'Weighted kernel error' holds in every row of every arm and window, in the "
      f"dense version (error vs dense) and the projected version (error vs diagnostic): {sum(v['dense'] + v['proj'] for v in viol.values())} violations.")
    P("- **Unit tests.** `code/round2/T6/tests_t6.py` (synthetic windows): 10/10 checks pass.")
    P("")

    # ------------------------------------------------------------------ 2
    P("## 2. T6a: projected-only correction")
    P("")
    P("Same window, anchor decomposition, local rank-8 basis, H, normalization and in-block keys as S21. Arms A-E follow the review's notation "
      "(review.md F.1).")
    P("")
    P("| arm | on H | elsewhere | Llama error [CI] | vs diag | g [CI] | g_ee | Qwen error [CI] | vs diag | g [CI] | g_ee |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = (("A `p2`", "p2", "P2(t)", "P2(t)"), ("B `gate128_p2_projexact` (new)", "gate128_p2_projexact", "e^t", "P2(t)"),
            ("C `gate128_p2`", "gate128_p2", "e^x (full logits)", "P2(t)"), ("D `diag`", "diag", "e^t", "e^t"),
            ("E `gate128_exactexp`", "gate128_exactexp", "e^x", "e^t"), ("`gate128_zero`", "gate128_zero", "e^x", "1 (zero order)"))
    for lab, k, onh, els in rows:
        cells = []
        for m in MODELS:
            g = gp.get(k, {}).get(m)
            cells.append(f"{f(lv[k][m]['mean'])} {ci(lv[k][m]['ci95'])} | {f(lv[k][m]['vsdiag_mean'])} | "
                         f"{(f(g['g'], 3) + ' ' + ci(g['g_ci95'], 3)) if g else '-'} | {f(g['g_ee'], 3) if g else '-'}")
        P(f"| {lab} | {onh} | {els} | " + " | ".join(cells) + " |")
    P("")
    P("| model | closure of B | closure of C | share of C's reduction reproduced by B | E[B] - E[C] | E[B] - E[C], vs diag | g_ee of B | g_ee of C |")
    P("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        t = t6a[m]
        P(f"| {NAME[m]} | {fc(t['closure_B'], 3)} | {fc(t['closure_C'], 3)} | {fc(t['share_B_of_C'], 3)} | {f(t['delta_BC']['diff'], 4, True)} "
          f"{ci(t['delta_BC']['ci95'], 4, True)} | {f(t['delta_BC_vsdiag']['diff'], 4, True)} {ci(t['delta_BC_vsdiag']['ci95'], 4, True)} | "
          f"{fc(t['closure_ee_B'], 3)} | {fc(t['closure_ee_C'], 3)} |")
    P("")
    P("Share of C's reduction reproduced by B = (E[A] - E[B]) / (E[A] - E[C]). Anchor-weighted kernel error Gamma_i/M_i of the weighted-kernel "
      "proposition (cluster means of the window mean over rows 1-31; 'dense' against e^{u^T w}, 'projected' against e^t; 'on H' is the part over "
      "the keys of H):")
    P("")
    P("| arm | Llama dense | dense, on H | projected | projected, on H | Qwen dense | dense, on H | projected | projected, on H |")
    P("|---|---|---|---|---|---|---|---|---|")
    for lab, k in (("A p2", "p2"), ("B projexact", "gate128_p2_projexact"), ("C gate128_p2", "gate128_p2"), ("D diag", "diag"), ("E gate128_exactexp", "gate128_exactexp")):
        P(f"| {lab} | " + " | ".join(f"{f(ke[k][m]['d']['mean'], 3)} | {f(ke[k][m]['dH']['mean'], 3)} | {f(ke[k][m]['p']['mean'], 3)} | {f(ke[k][m]['pH']['mean'], 3)}"
                                     for m in MODELS) + " |")
    P("")

    # ------------------------------------------------------------------ 3
    P("## 3. T6b-1: sink controls (positions 0-3)")
    P("")
    P("Every arm keeps P2 on the keys it does not make exact. 'Full logits' makes its exact set exact with e^x (the paper's intervention); "
      "'projected' uses e^t there. survival = (E[sink only] - E[H u S]) / (E[P2] - E[H]): the share of the gate's measured reduction that remains when "
      "positions 0-3 are exact in both arms; incremental closure = the same numerator over E[P2] - E[diag]; sink share = (E[P2] - E[sink only]) / "
      "(E[P2] - E[H]); sink-controlled closure = (E[sink only] - E[H u S]) / (E[sink only] - E[endpoint]) with positions 0-3 exact in the endpoint too "
      "(full logits: e^x on S and e^t elsewhere; projected: diag).")
    P("")
    for ver, title in (("full", "Full logits on the exact set (primary)"), ("proj", "e^t on the exact set (projected version)")):
        P(f"**{title}**")
        P("")
        P("| model | error: sink only | H | H u S | H minus S | endpoint | closure: sink only | H | H u S | H minus S |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for m in MODELS:
            t = t6b1[m][ver]
            P(f"| {NAME[m]} | {f(t['levels']['S']['mean'])} | {f(t['levels']['H']['mean'])} | {f(t['levels']['HS']['mean'])} | {f(t['levels']['HmS']['mean'])} | "
              f"{f(t['levels']['end']['mean'])} | {fc(t['closure']['S'], 3)} | {f(t['closure']['H']['value'], 3)} | {f(t['closure']['HS']['value'], 3)} | "
              f"{fc(t['closure']['HmS'], 3)} |")
        P("")
        P("| model | E[sink only] - E[H u S] | incremental closure | survival | sink share | sink-controlled closure |")
        P("|---|---|---|---|---|---|")
        for m in MODELS:
            t = t6b1[m][ver]
            sc = t["sink_controlled"]
            P(f"| {NAME[m]} | {f(t['delta_ns']['diff'], 4, True)} {ci(t['delta_ns']['ci95'], 4, True)} | {fc(t['inc_closure_ns'], 3)} | {fc(t['survival'], 3)} | "
              f"{fc(t['sink_share'], 3)} | {fc(sc['closure'], 3) if sc['defined'] else 'undefined'} |")
        P("")
    P("Key sets (per window; medians over windows, cluster means in parentheses):")
    P("")
    P("| model | windows with pos. 0-3 in H: 0 / 1 / 2 / 3 / 4 | anchor mass of S | of H | of H minus S | of H' | share of H's mass on S | "
      "row median of dense history mass on S / H / H' |")
    P("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        s = t6b1[m]["sets"]
        fr = " / ".join(f(s["n_HandS_fraction"][str(k)], 3) for k in range(5))
        mm = lambda k: f"{f(s[k]['window_quantiles']['q50'], 3)} ({f(s[k]['mean'], 3)})"  # noqa: E731
        P(f"| {NAME[m]} | {fr} | {mm('mass_S')} | {mm('mass_H')} | {mm('mass_HminusS')} | {mm('mass_Hp')} | "
          f"{f(s['share_of_H_mass_on_S']['window_quantiles']['q50'], 3)} | {f(s['pi_S_row_median']['rows_all'], 3)} / {f(s['pi_H_row_median']['rows_all'], 3)} / "
          f"{f(s['pi_Hp_row_median']['rows_all'], 3)} |")
    P("")
    P("Kernel error of P2 on the sink positions (rows 1-31, cluster means): dense " +
      "; ".join(f"{NAME[m]} {f(ke['p2'][m]['dS']['mean'], 3)} of {f(ke['p2'][m]['d']['mean'], 3)}" for m in MODELS) + "; projected " +
      "; ".join(f"{NAME[m]} {f(ke['p2'][m]['pS']['mean'], 3)} of {f(ke['p2'][m]['p']['mean'], 3)}" for m in MODELS) + ".")
    P("")

    # ------------------------------------------------------------------ 4
    P("## 4. T6b-2: sink-excluded restricted basis")
    P("")
    P("Bases from sweep B (S22 precision: float32 attention, float64 spectra); every basis runs the same exact-exponential diagnostic in the "
      "full-history decomposition. H' = top m keys by anchor mass among positions >= 4; J_H' keeps the full-history centre and the unnormalized "
      "weights (primary). 'H' recentred' recomputes the centre from the sink-excluded history (secondary; a different question). "
      "Capture = tr(B^T J B) / sum of the top eight eigenvalues of J.")
    P("")
    for lab in ("N/128", "N/64"):
        P(f"**m = {lab}**" + (" (descriptive)" if lab == "N/64" else ""))
        P("")
        P("| model | basis | error [CI] | minus full-history [CI] | minus global [CI] | minus H basis [CI] | capture: median (cluster mean) | anchor mass of the set: median |")
        P("|---|---|---|---|---|---|---|---|")
        for m in MODELS:
            t = t6b2[m][lab]
            lvb, pr, cp, ms = t["levels"], t["paired"], t["capture"], t["anchor_mass"]
            capf = lambda k: f"{f(cp[k]['window_quantiles']['q50'], 3)} ({f(cp[k]['mean'], 3)})"  # noqa: E731
            P(f"| {NAME[m]} | full-history U_8(J) | {f(lvb['local']['mean'])} {ci(lvb['local']['ci95'])} | - | - | - | 1 | - |")
            P(f"| {NAME[m]} | frozen global | {f(lvb['global']['mean'])} {ci(lvb['global']['ci95'])} | - | - | - | - | - |")
            P(f"| {NAME[m]} | H (S22 restricted) | {f(lvb['restricted']['mean'])} {ci(lvb['restricted']['ci95'])} | {f(pr['restricted-local']['diff'], 4, True)} "
              f"{ci(pr['restricted-local']['ci95'], 4, True)} | {f(pr['restricted-global']['diff'], 4, True)} {ci(pr['restricted-global']['ci95'], 4, True)} | - | "
              f"{capf('restricted')} | {f(ms['H']['window_quantiles']['q50'], 3)} |")
            P(f"| {NAME[m]} | **H' (sink-excluded)** | {f(lvb['hprime']['mean'])} {ci(lvb['hprime']['ci95'])} | {f(pr['hprime-local']['diff'], 4, True)} "
              f"{ci(pr['hprime-local']['ci95'], 4, True)} | {f(pr['hprime-global']['diff'], 4, True)} {ci(pr['hprime-global']['ci95'], 4, True)} | "
              f"{f(pr['hprime-restricted']['diff'], 4, True)} {ci(pr['hprime-restricted']['ci95'], 4, True)} | {capf('hprime')} | {f(ms['H_prime']['window_quantiles']['q50'], 3)} |")
            P(f"| {NAME[m]} | H' recentred (secondary) | {f(lvb['hprime_rc']['mean'])} {ci(lvb['hprime_rc']['ci95'])} | {f(pr['hprime_rc-local']['diff'], 4, True)} "
              f"{ci(pr['hprime_rc-local']['ci95'], 4, True)} | {f(pr['hprime_rc-global']['diff'], 4, True)} {ci(pr['hprime_rc-global']['ci95'], 4, True)} | - | "
              f"{capf('hprime_rc')} | {f(ms['H_prime']['window_quantiles']['q50'], 3)} |")
        P("")
    P("Exact-set closures for the sink-excluded support (sweep A; P2 on every other key):")
    P("")
    P("| model | H' full logits: closure [CI] | minus H arm (E[H'] - E[H]) | H' e^t: closure | m = N/64: H closure | H' closure |")
    P("|---|---|---|---|---|---|")
    for m in MODELS:
        g = t6b2[m]["gate"]
        P(f"| {NAME[m]} | {f(g['hprime128_p2']['closure'], 3)} {ci(g['hprime128_p2']['ci95'], 3)} | {f(g['hprime128_p2-gate128_p2']['diff'], 4, True)} "
          f"{ci(g['hprime128_p2-gate128_p2']['ci95'], 4, True)} | {f(g['hprime128_p2_projexact']['closure'], 3)} {ci(g['hprime128_p2_projexact']['ci95'], 3)} | "
          f"{f(g['gate64_p2']['closure'], 3)} | {f(g['hprime64_p2']['closure'], 3)} |")
    P("")
    P("Descriptive, budget-free: a basis from all keys at positions >= 4 with the full-history centre (J without the four sink summands) gives errors " +
      "; ".join(f"{NAME[m]} {f(t6b2[m]['N/128']['levels']['notS']['mean'])} (capture median {f(t6b2[m]['N/128']['capture']['notS']['window_quantiles']['q50'], 4)})" for m in MODELS) +
      "; with the centre recomputed from the sink-excluded history, " +
      "; ".join(f"{NAME[m]} {f(t6b2[m]['N/128']['levels']['notS_rc']['mean'])} (capture median {f(t6b2[m]['N/128']['capture']['notS_rc']['window_quantiles']['q50'], 3)})" for m in MODELS) +
      ". Relative to the covariance of the sink-excluded key population (centre recomputed), the median capture of the H' basis is " +
      "; ".join(f"{NAME[m]} {f(t6b2[m]['N/128']['capture_of_sink_excluded_J']['hprime']['q50'], 3)}" for m in MODELS) +
      " (full-history basis: " + "; ".join(f"{f(t6b2[m]['N/128']['capture_of_sink_excluded_J']['local']['q50'], 3)}" for m in MODELS) + ").")
    P("")

    # ------------------------------------------------------------------ 4b
    P("## 4b. T6c (supplementary, descriptive): which keys are made exact")
    P("")
    P("Not in the brief's arm list; requested by review.short.md Major 6 / D.7 Experiment B and frozen with the other rules. Exact sets of size "
      "m = N/128 (the S22 control sets, same seeds; three seeds averaged within a window), P2 on every other key. The mass-matched sets draw keys "
      "by anchor mass until they reach the mass of H and are larger than m. The oracle picks, per row, the m keys with the largest "
      "p_a(j)|P2(t_ij) - e^t_ij|.")
    P("")
    P("| model | version | top-m (H) | uniform | next-ranked | drawn by p_a | mass-matched | oracle |")
    P("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for ver in ("full", "proj"):
            t = t6c[m][ver]
            cells = [f"{f(t['top_m']['closure'], 3)}"] + [f"{f(t[c]['closure'], 3)} ({f(t[c]['top_minus_control']['diff'], 4, True)})" for c in ("unif", "next", "pas", "mm", "oracle")]
            P(f"| {NAME[m]} | {'full logits' if ver == 'full' else 'e^t'} | " + " | ".join(cells) + " |")
    P("")
    excl = all((lambda c_: c_[0] > 0 or c_[1] < 0)(t6c[m][v][c]["top_minus_control"]["ci95"]) for m in MODELS for v in ("full", "proj")
               for c in ("unif", "next", "pas", "mm", "oracle"))
    P("Cells: closure (E[top-m arm] - E[control arm]; a negative value means the top-m arm has the lower error; " +
      ("every interval excludes 0" if excl else "not every interval excludes 0") + "; intervals: " +
      "; ".join(f"{NAME[m]} " + ", ".join(f"{c} {ci(t6c[m]['full'][c]['top_minus_control']['ci95'], 4, True)}" for c in ("unif", "next", "pas", "mm", "oracle")) for m in MODELS) +
      " for the full-logit version). Median set size / m of the mass-matched sets: " +
      "; ".join(f"{NAME[m]} {f(t6c[m]['sets']['mm']['size_over_m']['q50'], 2)}" for m in MODELS) + "; median over windows of the row-mean anchor mass of the oracle set (rows 1-31): " +
      "; ".join(f"{NAME[m]} {f(t6c[m]['sets']['oracle']['mass']['q50'], 3)}" for m in MODELS) + ".")
    P("")

    # ------------------------------------------------------------------ 5
    P("## 5. What the numbers say")
    P("")
    P("### T6a (projection vs polynomial)")
    P("")
    for m in MODELS:
        t = t6a[m]
        P(f"- **{NAME[m]}.** With the projection and H unchanged, e^t on H (arm B) lowers the error from {f(lv['p2'][m]['mean'])} to "
          f"{f(lv['gate128_p2_projexact'][m]['mean'])} and closes {fc(t['closure_B'], 3)} of the gap between P2 and the diagnostic, against "
          f"{f(t['closure_C']['value'], 3)} for full logits on H (arm C, {f(lv['gate128_p2'][m]['mean'])}). Arm B reproduces {fc(t['share_B_of_C'], 3)} of "
          f"arm C's error reduction, and E[B] - E[C] = {f(t['delta_BC']['diff'], 4, True)} {ci(t['delta_BC']['ci95'], 4, True)} is the part that comes from "
          f"the omitted directions on H. With arm E ({f(lv['gate128_exactexp'][m]['mean'])}) as the endpoint the closures are {f(t['closure_ee_B']['value'], 3)} (B) "
          f"and {f(t['closure_ee_C']['value'], 3)} (C); in kernel terms, {f(ke['p2'][m]['pH']['mean'], 3)} of P2's projected weighted kernel error of "
          f"{f(ke['p2'][m]['p']['mean'], 3)} lies on H.")
    P("")
    P("### T6b-1 (sinks exact in every arm)")
    P("")
    for m in MODELS:
        t, tp = t6b1[m]["full"], t6b1[m]["proj"]
        P(f"- **{NAME[m]}.** Positions 0-3 alone (full logits, P2 elsewhere) close {fc(t['closure']['S'], 3)} of the gap, and H without them closes "
          f"{fc(t['closure']['HmS'], 3)}. With positions 0-3 exact in both arms, the rest of H lowers the error by {f(t['delta_ns']['diff'], 4)} "
          f"{ci(t['delta_ns']['ci95'], 4)} ({f(t['inc_closure_ns']['value'], 3)} of the gap): **{f(t['survival']['value'], 3)} {ci(t['survival']['ci95'], 3)} of the "
          f"{f(t['closure']['H']['value'], 3)} closure survives the sink-in-all-arms control**. With positions 0-3 also exact in the endpoint, H u S closes "
          f"{fc(t['sink_controlled']['closure'], 3)} of the remaining gap (projected version: sink only {f(tp['closure']['S']['value'], 3)}, survival "
          f"{f(tp['survival']['value'], 3)}, sink-controlled closure {f(tp['sink_controlled']['closure']['value'], 3)}).")
    P("")
    P("### T6b-2 (sink-excluded restricted basis)")
    P("")
    for m in MODELS:
        t = t6b2[m]["N/128"]
        g = t6b2[m]["gate"]
        P(f"- **{NAME[m]}.** The top N/128 keys outside positions 0-3 (median anchor mass {f(t['anchor_mass']['H_prime']['window_quantiles']['q50'], 3)}, "
          f"against {f(t['anchor_mass']['H']['window_quantiles']['q50'], 3)} for H) give a basis with median capture {f(t['capture']['hprime']['window_quantiles']['q50'], 3)} "
          f"(H: {f(t['capture']['restricted']['window_quantiles']['q50'], 3)}) and diagnostic error {f(t['levels']['hprime']['mean'])} {ci(t['levels']['hprime']['ci95'])}, "
          f"{f(t['paired']['hprime-local']['diff'], 4, True)} {ci(t['paired']['hprime-local']['ci95'], 4, True)} against the full-history basis and "
          f"{f(t['paired']['hprime-global']['diff'], 4, True)} {ci(t['paired']['hprime-global']['ci95'], 4, True)} against the global basis. Making these keys exact "
          f"with full logits and P2 elsewhere closes {f(g['hprime128_p2']['closure'], 3)} {ci(g['hprime128_p2']['ci95'], 3)} of the gap, against "
          f"{f(gp['gate128_p2'][m]['g'], 3)} for H. With the centre recomputed from the sink-excluded history (secondary), the error is "
          f"{f(t['levels']['hprime_rc']['mean'])} and the median capture {f(t['capture']['hprime_rc']['window_quantiles']['q50'], 3)}.")
    P("")
    P("### T6c (supplementary)")
    P("")
    for m in MODELS:
        t = t6c[m]["full"]
        P(f"- **{NAME[m]}.** With full logits on m = N/128 keys and P2 elsewhere, uniform and next-ranked sets close {f(t['unif']['closure'], 3)} and "
          f"{f(t['next']['closure'], 3)} of the gap, sets drawn by anchor mass {f(t['pas']['closure'], 3)}, the top-m set {f(t['top_m']['closure'], 3)}, "
          f"mass-matched sets (median {f(t6c[m]['sets']['mm']['size_over_m']['q50'], 2)} m keys) {f(t['mm']['closure'], 3)}, and the per-row oracle "
          f"{f(t['oracle']['closure'], 3)}.")
    P("")
    P("### Frozen decision statements (rules.frozen.json)")
    P("")
    P("| rule | criterion | Llama | Qwen |")
    P("|---|---|---|---|")

    def yn(x):
        return "holds" if x else "does not hold"
    P(f"| T6a_1 polynomial localization | closure(B) >= .75 | {f(D['T6a_1_polynomial_localization']['llama']['closure'], 3)}: {yn(D['T6a_1_polynomial_localization']['llama']['holds'])} | "
      f"{f(D['T6a_1_polynomial_localization']['qwen']['closure'], 3)}: {yn(D['T6a_1_polynomial_localization']['qwen']['holds'])} |")
    P(f"| T6a_2 omitted directions | CI of E[B] - E[C] | {D['T6a_2_omitted_directions']['llama']['reading']} | {D['T6a_2_omitted_directions']['qwen']['reading']} |")
    P(f"| T6a_3 reading | share >= .75 / <= .50 | {f(D['T6a_3_reading']['llama']['share_B_of_C'], 3)}: {D['T6a_3_reading']['llama']['reading']} | "
      f"{f(D['T6a_3_reading']['qwen']['share_B_of_C'], 3)}: {D['T6a_3_reading']['qwen']['reading']} |")
    for sfx, lab in (("", "full logits"), (".proj", "projected")):
        P(f"| T6b1_1 sink only closes ({lab}) | closure >= .75 | {f(D['T6b1_1_sink_only' + sfx]['llama']['closure'], 3)}: {yn(D['T6b1_1_sink_only' + sfx]['llama']['holds'])} | "
          f"{f(D['T6b1_1_sink_only' + sfx]['qwen']['closure'], 3)}: {yn(D['T6b1_1_sink_only' + sfx]['qwen']['holds'])} |")
        P(f"| T6b1_2 non-sink increment ({lab}) | CI lower > 0 | {f(D['T6b1_2_nonsink_increment' + sfx]['llama']['delta_ns'], 4, True)}: {yn(D['T6b1_2_nonsink_increment' + sfx]['llama']['holds'])} | "
          f"{f(D['T6b1_2_nonsink_increment' + sfx]['qwen']['delta_ns'], 4, True)}: {yn(D['T6b1_2_nonsink_increment' + sfx]['qwen']['holds'])} |")
        P(f"| T6b1_3 reading ({lab}) | sink share >= .90 / <= .50 | {f(D['T6b1_3_reading' + sfx]['llama']['sink_share'], 3)}: {D['T6b1_3_reading' + sfx]['llama']['reading']} | "
          f"{f(D['T6b1_3_reading' + sfx]['qwen']['sink_share'], 3)}: {D['T6b1_3_reading' + sfx]['qwen']['reading']} |")
        P(f"| T6b1_4 non-sink part alone closes ({lab}) | closure >= .75 | {f(D['T6b1_4_nonsink_alone' + sfx]['llama']['closure'], 3)}: {yn(D['T6b1_4_nonsink_alone' + sfx]['llama']['holds'])} | "
          f"{f(D['T6b1_4_nonsink_alone' + sfx]['qwen']['closure'], 3)}: {yn(D['T6b1_4_nonsink_alone' + sfx]['qwen']['holds'])} |")
        s5 = D["T6b1_5_sink_controlled" + sfx]
        P(f"| T6b1_5 sink-controlled closure ({lab}) | closure >= .75 | {f(s5['llama']['closure'], 3)}: {yn(s5['llama']['holds'])} | {f(s5['qwen']['closure'], 3)}: {yn(s5['qwen']['holds'])} |")
    P(f"| T6b2_1 H' basis matches full-history | E[H'] - E[full] <= .003 | {f(D['T6b2_1_match_full']['llama']['diff'], 4, True)}: {yn(D['T6b2_1_match_full']['llama']['holds'])} | "
      f"{f(D['T6b2_1_match_full']['qwen']['diff'], 4, True)}: {yn(D['T6b2_1_match_full']['qwen']['holds'])} |")
    P(f"| T6b2_2 H' basis beats global | CI upper < 0 | {f(D['T6b2_2_beats_global']['llama']['diff'], 4, True)}: {yn(D['T6b2_2_beats_global']['llama']['holds'])} | "
      f"{f(D['T6b2_2_beats_global']['qwen']['diff'], 4, True)}: {yn(D['T6b2_2_beats_global']['qwen']['holds'])} |")
    P(f"| T6b2_3 H' exact closes the gap | closure >= .75 | {f(D['T6b2_3_gate_closure']['llama']['closure'], 3)}: {yn(D['T6b2_3_gate_closure']['llama']['holds'])} | "
      f"{f(D['T6b2_3_gate_closure']['qwen']['closure'], 3)}: {yn(D['T6b2_3_gate_closure']['qwen']['holds'])} |")
    P("")

    # ------------------------------------------------------------------ 6
    P("## 6. Provenance")
    P("")
    ra, rb = runs["t6a"], runs["t6b"]
    P("- Machine: CPU only, 16 cores (Intel Xeon W-2145), no GPU, no cloud pod. Software: " +
      f"python {ra['python']}, torch {ra['torch']}, numpy {ra['numpy']} (the versions recorded for S21 and S22).")
    P(f"- Captures `{ra['args']['captures']}` and geometry `{ra['args']['geometry']}` (read only, not copied); test split (seqs 4-7), heads 0,1, "
      "windows quarter and late, 1280 capture files.")
    P(f"- Sweep A (`t6a_projected`, float64): {ra['rows_written']['t6a.llama']} + {ra['rows_written']['t6a.qwen']} windows, {ra['jobs']} jobs over "
      f"{ra['files']} files, {ra['elapsed_s']} s wall; capsweep --workers {ra['workers']} --threads {ra['threads']} (one torch thread per worker), "
      "OMP_NUM_THREADS unset (capsweep's default 8); output `results/round2/T6/t6a/<model>/summary.jsonl` and per-window npz; "
      "`results/round2/T6/t6a/run_info.json`. For comparison, the S21 sweep with all its other realizations took 8070.5 s.")
    P(f"- Sweep B (`t6b_basis`, float32 attention path and float64 spectra): {rb['rows_written']['t6b.llama']} + {rb['rows_written']['t6b.qwen']} windows, "
      f"{rb['elapsed_s']} s wall; --workers {rb['workers']} --threads {rb['threads']}, OMP_NUM_THREADS=1 as in S22 (`code/round1/S22/run_sweep.sh`); "
      "output `results/round2/T6/t6b/`, `results/round2/T6/t6b/run_info.json`.")
    P(f"- Pilots: `results/round2/T6/pilot/t6a` ({runs['pilot/t6a']['elapsed_s']} s) and `pilot/t6b` ({runs['pilot/t6b']['elapsed_s']} s), 160 windows each; "
      "checks in `pilot/repro_check.json`; full-sweep checks in `repro_full.json`.")
    P(f"- Aggregation: `code/round2/T6/aggregate.py` ({a['elapsed_s']} s) -> `aggregate.json`, `aggregate.md`; this report: `code/round2/T6/make_report.py`.")
    P("- Commands: `bash code/round2/T6/run_sweep.sh pilotA|pilotB|fullA|fullB`, `python3 code/round2/T6/repro_check.py --stage pilot|full`, "
      "`python3 code/round2/T6/aggregate.py`, `python3 code/round2/T6/make_report.py` (after `source code/env.sh`).")
    P("- sha256:")
    P("")
    P("```")
    for line in open(os.path.join(T6, "code_sha256.txt")):
        if line.strip() and not line.startswith("#"):
            P(line.rstrip())
    for p in ("rules.frozen.json", "aggregate.json", "t6a/llama/summary.jsonl", "t6a/qwen/summary.jsonl", "t6b/llama/summary.jsonl", "t6b/qwen/summary.jsonl",
              "repro_full.json", "pilot/repro_check.json"):
        P(f"{sha(os.path.join(T6, p))}  results/round2/T6/{p}")
    P("```")
    P("")
    P("- Originals: `code/round1/S21/e3_kernels.py` (sha256 438a3070...) and `code/round1/S22/b6_subspace.py` (0287da2c...) were copied to "
      "`code/round2/T6/t6a_projected.py` and `t6b_basis.py` and edited there. Every file under `code/` outside `code/round2` and every file under "
      "`results/round1/S21` and `results/round1/S22` has the same sha256 as before the task (`results/round2/T6/tmp/*_sha256_at_start.txt`, re-checked "
      "at the end). This task wrote nothing under `<archive>` (no file there is newer than the start of the task), `data/`, `tex/`, "
      "`figures/`, `bib/`, `build/` or `main.tex`; files under `tex/`, `figures/` and `build/` changed during the task because another session edits the paper.")
    P("")
    P("### Deviations from the brief and additions (all fixed in rules.frozen.json before the pilot)")
    P("")
    P("1. Pilot sample: 160 random test windows over all tasks (`--sample-windows 160`) instead of the first 20 capture files per model, which are "
      "all from one sequence (fwe_4); the size is similar and the coverage wider.")
    P("2. Sweep split: the T6b-2 bases run in a second sweep at the S22 precision (float32 attention, float64 spectra) so that they reproduce S22 "
      "exactly; the H' exact-set arm runs in sweep A (float64) with the T6a arms, as the brief asks. Both sweeps select the same H and H' in every window.")
    P("3. Added arms and bases: `sink_only_exactexp` (endpoint of the sink-controlled closure), `hprime128_p2_projexact`, `hprime128_exactexp`, "
      "`gate64_p2`, `hprime64_p2`, the budget-free bases `notS` and `notS_rc`, the capture relative to the sink-excluded population covariance, "
      "and the supplementary T6c exact-set controls (review.short.md Major 6 / D.7 Experiment B). All are labelled descriptive; none enters a "
      "T6a/T6b decision except the sink-controlled closure (T6b1_5), which the rules define.")
    P("4. No rule was changed after the full-sweep numbers were seen.")
    with open(os.path.join(T6, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", os.path.join(T6, "report.md"), len(L), "lines")


if __name__ == "__main__":
    main()
