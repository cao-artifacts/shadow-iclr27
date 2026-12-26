"""Write the S22 pre-registration (decision rules, thresholds, budgets, aggregation) before the full sweep.

Output: results/round1/S22/prereg.json and prereg_registration.json (UTC time, sha256, what existed at the time).
aggregate.py copies prereg.json verbatim into aggregate.json["prereg"] and checks its sha256 against the registration.
Refuses to overwrite an existing registration.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "round1" / "S22"

PREREG = {
    "step": "S22",
    "spec": "reviews/round1_steps.md, section '### S22' incl. the review-2 addendum (review-2 text governs)",
    "decision_budget": "m = N/128 (tag f0.007812) for every decision rule below; m = N/64 and N/16 are reported descriptively",
    "decision_split": "test (seqs 4-7) for every decision; dev (seqs 0-3) is reported as a replication and for the "
                      "archived dev numbers (energy share medians .699/.723). If dev and test fall in different cases, "
                      "the report says so and the paper text uses the test case.",
    "per_model": "every rule is evaluated per model (llama, qwen); when the two models fall in different cases the "
                 "statement is made per model (spec fallback).",
    "aggregation": {
        "cluster_mean": "capagg.level_cluster_stat / paired_cluster_stat (b4 convention): windows averaged within cluster "
                        "task:seq, clusters equal within task, tasks equal; 95% CI = cluster bootstrap within task, 2000 "
                        "replicates, seed 202609102",
        "paired": "per-window difference a - b of err_mean (or of the scalar), then cluster_mean",
        "seed_average": "controls drawn with 3 seeds (unif, pas, mm) and the 3 shuffles of (g) are averaged within the "
                        "window before any aggregation",
        "window_fraction": "fractions of windows (e.g. max angle < 30 deg) count every window of the split equally",
        "row_pooled_quantile": "TV quantiles pool rows 1..31 of every window of the model and split, each row equal "
                               "weight, numpy.quantile (linear); row 0 is the anchor row (u = 0, TV = 0) and is excluded",
        "error": "exact-exponential diagnostic error, err_mean over the 32 rows of the window (b4 convention, anchor "
                 "row included), float32 attention path as b4_confirm; spectral quantities float64",
    },
    "rules": {
        "R1_repro": {
            "what": "acceptance (1): re-computed values vs archived per window",
            "maps": {
                "dev_vs_results/b2": ["local.r8.exactexp~local8_full", "global.r8.exactexp~global8",
                                       "anchor_only.r0~anchor_only", "<tag>.restricted.r8~<tag>.local8_restricted",
                                       "scalar <tag>.r8.E~<tag>.top8_energy_from_topm",
                                       "scalar <tag>.T32~<tag>.anchor_tail_mass"],
                "test_vs_results/b4_test": ["local.r8.exactexp", "global.r8.exactexp", "random.r8.exactexp",
                                            "anchor_only.r0", "f0.007812.restricted.r8~local.r8.exactexp.restricted_f128",
                                            "scalar <tag>.T32~<tag>.tail_mass"],
                "dev_vs_results/b0 (extra, not in the acceptance)": ["local.r{1,2,4,16}.exactexp",
                                                                     "random.r{1,8}.{exactexp,p2}"],
            },
            "pass": "every window max|diff| <= 1e-4 over the mapped keys; >= 99% of windows <= 1e-5 (windows whose "
                    "relevant eigengap gap_8/lambda_8 < 1e-3 may exceed and are counted: J for local-basis keys and the "
                    "energy share, J_H of the same budget for restricted keys); cluster means of the restricted basis "
                    "on test print as .0223 (llama) and .0289 (qwen) at 4 decimals; dev median energy share at 1/128 "
                    "prints as .699 / .723 at 3 decimals",
        },
        "R2_subspace": {
            "what": "acceptance (2)",
            "statistic": "fraction of test windows whose largest principal angle between B8(J) and B8(J_H), m = N/128, "
                         "is below 30 degrees",
            "rule": ">= 0.50 in a model -> 'reproduce the full-history subspace' may be written for that model; "
                    "otherwise the energy-capture + near-degeneracy wording (spec fallback sentence with X = median "
                    "capture ratio tr(B_H^T J B_H)/sum_{i<=8} lambda_i(J), Y = median gap_8/lambda_8 of J, both test)",
        },
        "R3_davis_kahan": {
            "what": "acceptance (3)",
            "statistic": "fraction of test windows (m = N/128) with a non-vacuous Yu-Wang-Samworth Davis-Kahan bound "
                         "2 min(sqrt(8) eta, ||J_O||_F) / (lambda_8 - lambda_9) < sqrt(8) on ||sin Theta||_F "
                         "(eta = ||J_O||_2); also reported: eta/gap_8 < 1 (S42/S52 definition) and 2 eta/gap_8 < 1",
            "rule": "'essentially vacuous' iff the non-vacuous fraction is below 0.10 in both models -> S52 is written as "
                    "the Ky Fan energy proposition",
        },
        "R4_controls": {
            "what": "acceptance (4), main criterion = paired differences of the r=8 diagnostic error (test, m = N/128)",
            "tail_rule": "D_tail = err(tail basis B8(J_O)) - err(restricted top-m). If the CI of D_tail contains 0 or "
                         "the point estimate is below +.003, the model is 'tail_close': Sec 5.1 becomes 'the local "
                         "directions are a property of the concentrated tilted distribution' and statements about key "
                         "identity are removed (for that model if only one model is tail_close)",
            "evidence_rule": "D_c = err(top-m) - err(control) for the three equal-m controls (b) unif (seed mean), "
                             "(c) next, (d) pas (seed mean); if the CI upper bound is < 0 for all three, 'top-m beats "
                             "the three equal-m controls' is listed as evidence",
            "reported_also": "(a) tail, (e) lev and geo, (f) mm (seed mean) against top-m, same statistic",
        },
        "R5_self_centre": {
            "what": "acceptance (5), test, m = N/128, cluster means of err_mean",
            "rule_a": "if err(self) - err(local full r8) <= +.003: add 'Recomputing the center on H changes the error "
                      "by X' with X = err(self) - err(restricted) (paired, CI)",
            "rule_b": "if err(global r8) - err(self) < 0.5 * (err(global r8) - err(restricted)) (the advantage over the "
                      "global basis shrinks by more than half): write 'determined by a small exact set together with "
                      "the full-history tilted mean, which one anchor row provides'",
            "else": "numbers only",
        },
        "A_tv": {
            "what": "review-2 (A)",
            "statistic": "per-row TV between the history-conditional distributions p ∝ p_a(j) exp(t_ij) induced by the "
                         "restricted basis B8(J_H) (m = N/128) and by U_8(J), rows 1..31, pooled per model on test",
            "rule": "median <= .05 and p90 <= .15 in both models -> 'induces nearly the same attention distribution' "
                    "may be written (distribution level only, never as a subspace statement); otherwise only "
                    "'matches in diagnostic error'",
            "reference": "TV of each basis to the dense history distribution p ∝ p_a(j) exp(u_i^T w_j) is reported as scale",
        },
        "B_r_sweep": "restricted (3 budgets) vs full-history basis for r in {1,2,4,8,16}: angles, capture, energy "
                     "share, r-dim diagnostic error (descriptive; windows with m < 16 flagged for r = 16)",
        "C_lev": {
            "statistic": "E_top/E_lev per window (energy share of the top-m by mass over that of the top-m by leverage "
                         "p_a ||U_8^T w_j||^2), test, m = N/128",
            "rule": "cluster mean >= .90 in both models -> 'on average, the top keys by mass hold at least 90% of the "
                    "energy that any m keys could hold'; the fraction of windows with ratio >= .9 is reported",
            "check": "acceptance (7): E_lev >= E of top-m, unif0-2, next, pas0-2, geo in every window (tolerance 1e-12); "
                     "any failure = bug",
        },
        "C_mass_matched": "(f): size/m, overlap with H, E, r8 error, reported; disjoint mass-matched sets are feasible "
                          "only when T >= 1/2: the number of such windows is reported",
        "G_shuffle": {
            "what": "review-2 (g), m = N/128, per model, test decides, dev reported",
            "statistics": "ratio_obs = E/M; ratio_shuf = mean over 3 shuffles of E_s/M_s (M_s == M bit for bit); "
                          "Delta = ratio_obs - ratio_shuf; S = ratio_shuf - 1; cluster means and CIs",
            "case_1": "CI(S) upper < 0 and (CI(Delta) contains 0 or |Delta| <= .03): E < M is explained by the weighting "
                      "itself; keep 'consistent with high-mass keys pulling the tilted mean toward themselves' and "
                      "replace 'an energy share equal to the mass share is the natural null expectation' by the shuffle "
                      "null value",
            "case_2": "Delta < 0, CI(Delta) upper < 0, |Delta| > .03: 'high-mass keys lie closer to the tilted mean than "
                      "the same weights placed on randomly chosen keys'",
            "case_3": "Delta > 0, CI(Delta) lower > 0, |Delta| > .03: delete 'does not show that a few keys shape the "
                      "directions beyond their mass'; report the relative concentration and that E is still below M",
            "else": "numbers only",
            "check": "acceptance (8): M_shuf == M_obs bit for bit in every window and shuffle",
        },
        "D_rank_m": {
            "check": "acceptance (9): on every window with m < d (d = 128): sum_{l>m} lambda_l(J) <= span_resid <= "
                     "T max_O ||w_j||^2 (relative tolerance 1e-9 of tr J), also <= tr J_O in between",
            "also": "S52: capture ratio >= energy share E_H at r = 8 in every window (must hold 100%)",
        },
        "E_random_seeds": {
            "what": "review-2 (E), test only, seeds 20260911..20260915 (+ archived 20260910), r in {1, 8}",
            "rule": "if for any seed and model the r=8 cluster-mean error differs from anchor-only r=0 by more than .005, "
                    "or is below the global r=8 basis (.0430 / .0487), S40 rewrites 'The random basis reproduces the "
                    "$r=0$ anchor-only baseline' and lists the range; otherwise App H gets 'Five further random draws "
                    "change the random-basis diagnostic error by at most X' with X = max over the five seeds and both "
                    "models of |mean(seed) - mean(20260910)| (cluster means, r = 8)",
            "sec4_statistics": "Sec 4 convention (diag/a2_analyze.py): per cluster the median (and the share <= .03) "
                               "over all rows of both models, clusters equal within task, tasks equal; range over seeds",
        },
        "T2_for_S62": {
            "what": "data for the frozen S62 title rule T2 (decisions_round1.md section 4); S22 does not choose a title",
            "statistic": "paired difference of ||sin Theta||_F (r = 8) between B8(J_H) and U_8 minus that between the "
                         "mass-matched random subset basis (mm, seed mean) and U_8; test, m = N/128",
            "rule": "T2 holds for a model if the CI upper bound < 0 ('smaller distance, CIs separated'); the error-based "
                    "version is reported alongside",
        },
    },
    "thresholds": {"angle_deg": 30, "angle_frac": 0.5, "dk_nonvacuous_frac": 0.10, "tail_close": 0.003,
                   "self_close": 0.003, "self_half": 0.5, "tv_median": 0.05, "tv_p90": 0.15, "shuffle_delta": 0.03,
                   "lev_ratio": 0.9, "random_vs_anchor": 0.005, "global_r8_test": {"llama": 0.0430, "qwen": 0.0487}},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = OUT / "prereg_registration.json"
    if reg.exists():
        sys.exit(f"{reg} exists; the pre-registration is frozen")
    path = OUT / "prereg.json"
    text = json.dumps(PREREG, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text)
    existing = sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p != path)
    info = dict(written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                sha256=hashlib.sha256(text.encode()).hexdigest(), file=str(path.relative_to(REPO)),
                results_S22_contents_at_registration=existing,
                note="Written before the full dev/test sweeps. Seen before writing: the review audit probes quoted in "
                     "the spec (dk_probe, shuffle_probe, rankm_pilot, dk_pilot), and a timing/correctness pilot of the "
                     "analyzer on 5 test windows whose statistics were not tabulated.")
    reg.write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
