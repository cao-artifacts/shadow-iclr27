#!/usr/bin/env python3
"""S36: write results/round1/S36/prereg.json (analysis plan and decision rules) before any all-head pod run.

    python3 code/round1/S36/write_prereg.py            # refuses to overwrite; prints sha256
The registration record (UTC, sha256, what existed at that moment) goes to prereg_registration.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "round1" / "S36"

PREREG = {
    "step": "S36",
    "title": "All-head audit of the operator-level mechanism statistics (all 1,824 query-head x layer pairs)",
    "spec": "reviews/round1_steps.md '### S36' (audited round-1 text + review2 supplement); decisions: "
            "docs/planning/decisions_round1.md sec. 0 item 11 / 3.5 (all 1,824 pairs) and sec. 6.2 (test split is the "
            "primary capture; dev split only as an auxiliary extension) - confirmed by the author delegation of 2026-09-25",
    "scope": {
        "models": {"llama": "unsloth/Llama-3.2-3B, 28 layers x 24 query heads = 672 pairs (8 KV heads)",
                   "qwen": "Qwen/Qwen3-8B-Base, 36 layers x 32 query heads = 1152 pairs (8 KV heads)"},
        "pairs_total": 1824,
        "head_plan": "runpod_capture_r3 --heads all (every query head of every layer)",
        "check_heads": "0 and Hq/2 (Llama 0/12, Qwen 0/16) = the archived heads; they stay in every analysis",
        "fallback": "only if the S36 GPU cap (9 GPU-h) cannot cover the all-head test pass: every layer "
                    "random:8:20260924 (numpy.random.default_rng(20260924), 8 heads per layer drawn from the heads other "
                    "than 0 and Hq/2, layers 0..L-1 in order, plus the two check heads); decided before Pass 2 starts",
    },
    "data": {
        "inputs": "data/wl/fd_llama3b_16k and fd_qwen8b_16k, tasks niah, vt, fwe, lb_hotpotqa, lb_2wikimqa (the sequences of "
                  "data/captures); one native bf16/sdpa prefill per sequence (S19 environment, TF32 off), every layer "
                  "verified by the archived fp32 tiled check before analysis (layer_sink, nothing persisted)",
        "pass1_geometry": "items 0-1 (10 sequences per model): structure_h2.fit_geometry streamed by "
                          "capture_io.GeometryAccumulator for every head-layer pair (root, invroot, global_basis)",
        "pass2_test": "items 4-7 (20 sequences = 20 clusters task:item per model); PRIMARY - every rule below uses it",
        "pass2_dev": "items 0-3 (auxiliary; run after the test pass if the GPU cap allows; reported, never used by a rule)",
        "windows": "h2lab.window_spec: quarter (floor(N/4/32)*32) and late ((floor(N/32)-1)*32), 32 queries, anchor = first "
                   "query; 40 test windows per pair (80 with dev)",
    },
    "metrics_per_window": {
        "log_ess": "log(1/sum p_a^2)",
        "mass": "sum of p_a over the anchor's top-m keys, m = max(1, round(f N)), f in 1/128, 1/64, 1/16",
        "energy": "b2_mechanism top8_energy_from_topm: tr(B8' J_H B8)/tr(B8' J B8), B8 = top-8 local basis",
        "diagnostic_errors": "r = 8 exact-exponential L2/Vmax window-mean error of the full-history local basis "
                             "(local.r8.exactexp), the global basis (global.r8.exactexp), the restricted basis of the top N/128 "
                             "keys (local.r8.exactexp.restricted_f128); local r = 8 P2 summary error (local.r8.p2); "
                             "anchor_only.r0",
        "gate_errors": "anchor top N/64 exact + zero-order remainder (gate.anchor_mass.f0.015625.anchor_only); same set with the "
                       "rest dropped; each query's own top N/64 dropped",
        "S22": "principal angles between span B8(J) and span B8(J_H) (float64 eigenvectors): ||sin Theta||_F, max angle, "
               "8 cosines at 1/128; sinF and max angle at 1/64, 1/16",
        "S25": "first anchor, m = N/128 and N/64: history-conditional share outside H_anchor, overlap |H_anchor cap H_i|/m, "
               "per-query ratio (anchor-captured history mass)/(own top-m history mass) - window median and share >= .8, "
               "with and without the sink positions 0-3; history mass on positions 0-3",
        "GQA_optional": "per KV group: |union of the anchor top-m sets of its query heads| / m (m = N/128, N/64)",
        "implementation": "code/round1/S36/allhead_analyzer.py (b2/b4 arithmetic batched over heads; CPU-tested against "
                          "b4_confirm/b2_mechanism, results/b4_test, results/b2, S22 and S25 rows)",
    },
    "geometry_used": "the Pass-1 refit for every pair (heads 0 and Hq/2 included); the archived geometry only for check (1)(b)",
    "aggregation": {
        "pair_level": "S12 (code/anchor/mech_head_breakdown.cluster_task_mean): window err_mean -> mean within cluster "
                      "(task:item) -> clusters equal-weighted within task -> tasks equal-weighted",
        "differences": "d_rf = restricted_f128 - full (local.r8.exactexp); d_rg = restricted_f128 - global; d_fg = full - global",
        "bootstrap": "cluster bootstrap, clusters resampled with replacement within task, 2000 resamples, seed 202609102, "
                     "draws in the order of b4_aggregate.cluster_bootstrap; the same resample of the 20 clusters is applied "
                     "to every pair, so per-pair CIs and CIs of the shares A, B, X come from one set of draws",
        "distributions": "per model and pooled: quantiles over pairs; per layer: medians over the layer's heads",
    },
    "decision_rule_(3)": {
        "A": "share of pairs with test d_rf <= +.003",
        "B": "share of pairs with test d_rg < 0",
        "X": "share of pairs meeting both (d_rf <= +.003 and d_rg < 0)",
        "evaluated_on": "the pooled 1,824 pairs (the sentence says 'of all 1,824 head-layer pairs'); per-model A, B, X are "
                        "reported next to it and added to the sentence when a model falls into a lower category than the pool",
        "categories": {
            "all_heads": "A >= .80 and B >= .80 -> 'holds in X% of all 1,824 head-layer pairs'",
            "most_heads": "min(A, B) in [.50, .80) -> 'holds in most heads', naming the layers and the ESS range of the exceptions",
            "narrow": "min(A, B) < .50 -> narrow to the two heads: 'in the two heads per layer we examined first; the all-head "
                      "audit shows the pattern in X% of head-layer pairs'",
        },
        "reading_note": "the spec text assigns 'both >= 80%' and 'both in 50%-80%'; the remaining mixed case (one >= .80, the other "
                        "in [.50, .80)) is registered monotonically as 'most_heads' (a better share cannot give a weaker verdict); "
                        "the literal reading (-> narrow) is reported alongside if that case occurs",
        "exceptions": "pairs failing d_rf <= .003 or d_rg < 0: per-layer counts (layers with the highest failing share are named, "
                      "all layers with >= 50% failing pairs listed), failure rate by test-ESS stratum [1,2), [2,4), [4,8), [8,16), "
                      "[16,32), [32, inf), and the ESS median/IQR of failing vs passing pairs",
        "fixed_heads_reference": "archived b4_test (S12): A = .750 / .694, B = .964 / .986, X = .732 / .681 (Llama / Qwen); the same "
                                 "shares recomputed from this run's check heads are reported next to the all-head shares",
        "S53_note": "S53 replaces this absolute rule by criteria relative to the fixed heads (medians inside the fixed heads' "
                    "cluster-bootstrap interval or within +-.05 energy / +-.001 error; A >= fixed - .10; B >= fixed - .05); S36 "
                    "reports the inputs of those criteria but the S53 verdict and wording belong to S53",
    },
    "also_reported": [
        "energy and mass share distributions over all pairs (per pair: median over test windows; E - M and E/M at 1/128, 1/64, 1/16)",
        "Spearman (average ranks) between the gate error (gate.anchor_mass.f0.015625.anchor_only) and the diagnostic error "
        "(local.r8.exactexp): window level over all test windows per model (archived two-head values .895 / .861), pair level "
        "(pair means) and layer level (layer medians), with cluster-bootstrap CIs (window level)",
        "per-pair T3-type statistic (median over test windows of the window-median ratio anchor-captured / own top-m history "
        "mass at N/128, with and without sink) and the share of pairs >= .8; S62's T2 needs the mass-matched random control of "
        "S22, which is not run on the GPU (S22 audit: only the principal angles and ||sin Theta||_F are reused)",
        "sink mass per pair, GQA union per KV group (optional)",
    ],
    "acceptance_checks_(1)": {
        "a": "Q/K/V of heads 0 and Hq/2 re-captured in the all-head run vs the archived captures: bit-identical (sha256 of the "
             "bf16 bytes, all 40 sequences x all layers, code/round1/S36/archive_fingerprints.py) or relative Frobenius "
             "error <= 1e-3 (computed on uploaded archived files for any mismatch)",
        "b": "with the archived geometry, >= 99% of the check-head windows (128 pairs x 40 test windows vs results/b4_test; x 40 "
             "dev windows vs results/b2 when dev runs) have every common value within max(1e-4, 1% relative) of the archived row; "
             "evaluated for the new batched analyser and for the archived analyser code run on the pod",
        "c": "refit (Pass 1) top-8 global basis of heads 0 / Hq/2 vs data/geometry_compact.npz: max principal angle <= 5 deg",
    },
    "acceptance_coverage_(2)": "every registered pair completes all its windows (40 test; 80 when dev runs)",
    "outputs": "results/round1/S36/allhead/{llama,qwen}/summary.jsonl (window rows), pairs.jsonl (per pair), aggregate.json/md",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "prereg.json"
    if path.exists():
        raise SystemExit(f"{path} exists; registration is write-once")
    existing = sorted(p.name for p in OUT.iterdir())
    txt = json.dumps(PREREG, indent=1) + "\n"
    path.write_text(txt)
    sha = hashlib.sha256(txt.encode()).hexdigest()
    reg = dict(file="results/round1/S36/prereg.json", sha256=sha, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               s36_dir_contents_at_registration=existing,
               note="written before any S36 pod was acquired; no all-head capture or analysis output existed")
    (OUT / "prereg_registration.json").write_text(json.dumps(reg, indent=1) + "\n")
    print(json.dumps(reg))


if __name__ == "__main__":
    main()
