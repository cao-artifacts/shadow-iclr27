#!/usr/bin/env python3
"""Round-1 plan step S60: write the binding record of 17b sec. 5 (before the first S60 unit).

  python3 code/round1/S60/write_binding.py [--out results/e2e_r3/prereg_binding_S60.json]

The binding instantiates 17b (docs/research_notes/17b_baseline_addendum.md) for S60 without changing any of its
rules: note and analysis-code hashes (from the registration), run-code hashes, the reference-unit rule
(17b 1.2), the conditional-arm trigger results with the sha256 of their inputs (17b 1.4, recomputed here with the
registered prereg_analysis.s60_best_remainder_trigger), the arm list, the analysis, the pods and the GPU cap.
The prereg block is added afterwards by code/round1/S18/prereg_stamp.py stamp --step S60 (same file).
Refuses to overwrite an existing binding (the first write counts) unless --force.
"""
import argparse, datetime as dt, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
import prereg_analysis as P  # noqa: E402


def sha(rel):
    return hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e2e_r3/prereg_binding_S60.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out)
    if os.path.exists(out) and not a.force:
        sys.exit(f"{a.out} exists; the first binding counts")
    reg = json.load(open(os.path.join(REPO, "results/round1/S18/prereg_registration.json")))
    for k in ("17a", "17b"):
        assert sha(reg["notes"][k]["path"]) == reg["notes"][k]["sha256"], k
    s47_path = "results/round1/S47/aggregate.json"
    s47 = json.load(open(os.path.join(REPO, s47_path)))["judgments"]["s60_trigger"]
    trig = P.s60_best_remainder_trigger(s47["inputs"], s47["cost_zero_order_a4_quarter"])
    assert trig == s47["result"], (trig, s47["result"])
    wi_path = "results/round1/S57/prefix_rk_aggregate.json"
    wi = json.load(open(os.path.join(REPO, wi_path)))["s60_trigger_whatif_prefix_port"]
    trig_wi = P.s60_best_remainder_trigger(wi["inputs"], wi["cost_zero_order_a4_quarter"])
    assert trig_wi == wi["result"], (trig_wi, wi["result"])
    code = {f: sha(p) for f, p in {
        "anchor_gate_r3b.py": "code/anchor/anchor_gate_r3b.py",
        "fd_anchor_run_r3b.py": "code/anchor/fd_anchor_run_r3b.py",
        "fulldepth.py": "code/main_campaign/code/fulldepth.py",
        "fulldepth_models.py": "code/main_campaign/code/fulldepth_models.py",
        "predictor_e2e.json": "results/predictor_e2e.json",
        "make_upload.sh": "code/round1/S60/make_upload.sh",
        "pod_prep.sh": "code/round1/S60/pod_prep.sh",
        "run_s60.sh": "code/round1/S60/run_s60.sh",
        "fetch.sh": "code/round1/S60/fetch.sh",
        "write_binding.py": "code/round1/S60/write_binding.py"}.items()}
    assert code["anchor_gate_r3b.py"].startswith("5d7fccb6") and code["fd_anchor_run_r3b.py"].startswith("014f76fe")
    t = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    b = dict(
        step="S60", kind="17b sec. 5 binding record (S60)", written_utc=t,
        authority="confirmed by the author delegation of 2026-09-25 (17b; decisions_round1.md sec. 1.2, 6.2, 7)",
        rule="Instantiates 17b; changes none of its rules.  Frozen before the first S60 unit (gate, regress, main); its "
             "sha256 is written into results/e2e_r3/PLAN.json runs.S60, code/runpod/ledger_r3_S60.json and, through "
             "--prereg, into provenance.prereg of every S60 unit.",
        notes={k: reg["notes"][k] for k in ("17a", "17b")},
        analysis_code={k: reg["code"][k] for k in ("prereg_analysis.py", "fd_anchor_pertask.py")},
        code_sha256=code,
        code_note=("S57 files: every r2 / S15 / S73 arm is torch.equal to the frozen r3 (S73) version "
                   "(code/round1/S57/frozen_r3_s73/, results/round1/S57/golden_r3_s73.json); the r3 files bound by "
                   "S33/S34/S55 are not used or modified."),
        arms=dict(
            models=["fd_llama3b_16k", "fd_qwen8b_16k"], n_inputs_per_model=200,
            inputs="data/wl/<run> (frozen; the e2e_r2 inputs, input_sha256 checked per unit)",
            registered_P1=["quoka_mean_1/4", "quoka_drop_1/4"],
            registered_P1_note=("17b 1.1: per (query head, block) representative rows = q_0 + the 3 rows least similar "
                                "(cosine) to the block-mean query; cosine key scores, max over the 4 rows, top "
                                "m_b = max(1, round(s_b/4)); remainder as fixed_mean_1/4@a4 (tilted at q_0).  Cost "
                                "within 1% of the @a4 arm of the same remainder (closed form +0.049% / +0.051% at "
                                "N=16384; <= +0.20% on each of the 400 inputs, results/round1/S57/cost_table.json)."),
            conditional_own_topk_drop_1_4=dict(
                run=False,
                reason="17b 1.4: runs only if S48 decides to show the oracle row; S48 decided not to show it "
                       "(docs/planning/decisions_round1.md sec. 7, 'superseded by S60'); S57 did not implement it.",
                inputs_sha256={"docs/planning/decisions_round1.md": sha("docs/planning/decisions_round1.md"),
                               "results/round1/S48/oracle_check.json": sha("results/round1/S48/oracle_check.json")}),
            conditional_best_remainder_arm3=dict(
                registered_trigger=trig, run_as_registered_arm3=bool(trig["run_arm_3"]),
                registered_trigger_input=dict(path=s47_path, sha256=sha(s47_path),
                                              key="judgments.s60_trigger (S47 per-block rows; ResKV r=16 cost 1.127 > 1.10 x .392)"),
                whatif_prefix_port=dict(result=trig_wi, path=wi_path, sha256=sha(wi_path),
                                        key="s60_trigger_whatif_prefix_port",
                                        note=("what-if only (S57 sec. 4.3): the same registered rule applied to the "
                                              "prefix-fit port that the end-to-end arm actually runs satisfies all "
                                              "three conditions for rkp16off (19.4% / 20.3%, cost .3949 <= 1.10 x "
                                              ".3920).  This is NOT the registered trigger result, which stays false.")),
                recomputed_with="prereg_analysis.s60_best_remainder_trigger (sha in analysis_code)"),
            descriptive_reskv_style=dict(
                arm="fixed_rk16off_1/4@a4", run=True,
                basis=("docs/planning/decisions_round1.md sec. 6.2 (main-agent execution decision under the user's "
                       "instruction of 2026-09-25 05:00 UTC, written before this step): S57/S60 keep the QuoKA-style and "
                       "the ResKV-style arm.  Run as a descriptive external baseline only: it is not the registered "
                       "conditional arm (3) (whose registered trigger is false), enters no judgment branch, and is "
                       "reported with the 17b sec. 1.5 descriptives (vs exact and vs fixed_mean_1/4@a4, E4 and E5)."),
                definition=("ResKV-style remainder, our reimplementation adapted to prefill blocks (S57, baseline_specs "
                            "11.5): r = 16 k-means cluster entries of the unselected history, prefix fit on the first "
                            "2048 keys (earlier blocks refit on their own history), new keys assigned to the nearest "
                            "centre, per-cluster running sums minus the exact set H; gate off; selector @a4 at m = s_b/4. "
                            "Key-pair cost .39493 at N = 16384 (e2e mean .4143 / .4128)."),
                decisions_sha256=sha("docs/planning/decisions_round1.md")),
            not_run=["fixed_m1u_1/4@a4 (MomentKV-style; not required by decisions 6.2; key-pair cost .891)",
                     "own_topk_drop_1/4 (see above)"]),
        reference_units=dict(
            rule=("17b 1.2: the arms of the paper (fixed_mean_1/4@a4) and exact are the e2e_r2 units, provided that on "
                  "every pod used by S60 the archived arm fixed_mean_1/4@a4, run with the r3b runner on the 40 S19 smoke "
                  "inputs (20 per model), meets the S19 standard: >= 19/20 identical pred per model, cost_frac identical, "
                  "|d rel_question_mean| <= .002 (and input_sha256 equal, validation.passed).  If a pod fails, "
                  "exact, fixed_mean_1/4@a4 and fixed_drop_1/4@a4 are rerun in r3b on that pod (phase 'ours', 200 per "
                  "model) and the rerun units are the reference.  The choice depends only on this smoke and is recorded "
                  "in results/round1/S60/reference_choice.json before any new-arm unit is analysed."),
            fixed_drop_1_4_a4="results/e2e_r3/<run>/*.fixed_drop_1-4_a4.json (S32 units; r3 setup, H100)",
            a4="results/e2e_r2/<run>/*.fixed_mean_1-4_a4.json", exact="results/e2e_r2/<run>/*.exact.json"),
        first_gpu_gate=dict(
            what=("S57 hand-off: every new arm on 2 inputs of 16K tokens per model (niah_0, niah_1; --tasks niah "
                  "--limit 2) before the main phase; gpu_memory.peak_allocated_bytes must be < 70 GB (70e9 bytes); "
                  "timing.total_s recorded.  Gate units are kept apart (results/round1/S60/podcheck_units/gate/) and "
                  "never enter the analysis."),
            on_failure="stop before the main phase for that arm and report"),
        analysis=dict(
            primary=("per model: endpoint(fixed_mean_1/4@a4 - quoka_mean_1/4, E4 = PRIMARY_TASKS_DEV, delta = .05, "
                     "seed 20260726, B = 2000) -> tost_branch; two models judged separately, no cross-model correction "
                     "(17b 1.3); branch order (c) lo95 > 0, (d) hi95 < 0, (a) TOST 90% CI within (-delta, +delta), "
                     "(b) otherwise; 'on par' / 'matches' only when TOST holds"),
            descriptive=["each arm - exact and each arm - fixed_mean_1/4@a4: E4 and E5 (ci95, lb97.5), per task",
                         "quoka_drop_1/4 - fixed_drop_1/4@a4 (S32 units), same selector contrast without remainder",
                         "remainder effect quoka_mean_1/4 - quoka_drop_1/4 next to S32's fixed_mean_1/4@a4 - fixed_drop_1/4@a4",
                         "fixed_rk16off_1/4@a4 - fixed_mean_1/4@a4 (ResKV-style remainder vs zero-order, same selector)",
                         "rel_q paired differences (S08 pair), same generated text counts",
                         "cost_frac per unit vs the S09/S72 closed form (code/round1/S57/cost_table.py prefill)"],
            missing="17a sec. 4.4 (validation.passed per unit; <= 2 reruns on the same pod; dropped inputs leave every "
                    "arm of the comparison; > 2% dropped -> descriptive only)",
            tools="code/round1/S18/prereg_analysis.py (endpoint, tost_branch); code/anchor/fd_anchor_pertask.py (pair, pertask)"),
        outputs=dict(units="results/e2e_r3/<run>/<seq>.{quoka_mean_1-4,quoka_drop_1-4,fixed_rk16off_1-4_a4}.json",
                     stats="results/round1/S60/", pod_checks="results/round1/S60/podcheck_units/{gate,regress}/<run>/"),
        gpu=dict(cap_gpu_h=12.75, cap_rule="1.5 x plan estimate 8.5 GPU-h, pod-hours x GPUs while held",
                 pool="code/round1/podpool.py acquire --step S60 (H100 only; S19 note: new arms preferably on H100)",
                 never_stop_or_terminate=True),
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(b, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps(dict(written=a.out, utc=t, arm3_registered=trig, arm3_whatif=trig_wi["remainder"]), indent=1))


if __name__ == "__main__":
    main()
