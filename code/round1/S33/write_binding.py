#!/usr/bin/env python3
"""S33 binding record (frozen plan of this run), written after the 0a/0b gates and BEFORE the first
unit of a registered arm; then stamped with the registered hashes by code/round1/S18/prereg_stamp.py.

  python3 code/round1/S33/write_binding.py --pods lqs6oj3r6eppkh:1,on2sknub8y5gtp:2
"""
import argparse, datetime as dt, hashlib, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def sha(rel):
    return hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pods", required=True, help="pod_id:gpus,...")
    ap.add_argument("--out", default="results/round1/S33/binding.json")
    a = ap.parse_args()
    r0 = "results/round1/S33"
    zb = {}
    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        p = f"{r0}/prefix_real/{run}.json"
        d = json.load(open(os.path.join(REPO, p)))
        zb[run] = dict(file=p, sha256=sha(p), causal_arms_passed=d["causal_arms_passed"],
                       lookahead_detected=d["lookahead_detected"], gpu=d["meta"]["gpu"])
    za = {}
    for tag in ("tf513", "tf4576"):
        p = f"{r0}/0a/tiny_{tag}.json"
        d = json.load(open(os.path.join(REPO, p)))
        za[tag] = dict(file=p, sha256=sha(p), passed=d["passed"], total=d["total"], transformers=d["meta"]["transformers"])
    rg = json.load(open(os.path.join(REPO, f"{r0}/r3_regress.json")))
    b = dict(
        step="S33", written_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        authority="confirmed by the author delegation of 2026-09-25 (registered plan 17a sec. 5.2; S33 spec)",
        arms=dict(primary="fixed_mean_1/4@prog4",
                  secondary=["fixed_mean_11/32", "fixed_mean_1/4@prev4"],
                  conditional_d=("fixed_mean_13/64@b8: run only if the primary comparison fails on at least one "
                                 "model (s33_judgment.arm_d_triggered_if_budget_allows) and the S04 --spent balance "
                                 "allows ~5 GPU-h; exploratory, descriptive only (17a 5.2)"),
                  n_inputs_per_model=200, models=["fd_llama3b_16k", "fd_qwen8b_16k"]),
        reference_units=dict(
            choice="e2e_r2 units (exact, fixed_mean_1/4@a4, fixed_mean_1/4) -- S19 cross-pod smoke passed "
                   "(acceptance (c)(d)), so by 17a sec. 5 the archived units are the paired references; no "
                   "reference re-run.  Decided on S19 alone, before any new-arm unit exists.",
            s19_acceptance="results/round1/S19/acceptance.json",
            s19_acceptance_sha256=sha("results/round1/S19/acceptance.json"),
            dirs=["results/e2e_r2/fd_llama3b_16k", "results/e2e_r2/fd_qwen8b_16k"]),
        runner=dict(command=("fd_anchor_run_r3.py --base /runpod-volume/h2e2e/exp --run <run> --out <out> "
                             "--arms fixed_mean_1/4@prog4,fixed_mean_11/32,fixed_mean_1/4@prev4 --shard <i> "
                             "--nshards 3 --predictor predictor_e2e.json --device cuda"),
                    gate_module="anchor_gate_r3", log_reference=True, block=32, teacher_force="none",
                    teacher_force_note=("gold teacher forcing is optional for S33 (17a 3.2); not used: the paired "
                                        "reference units (e2e_r2) carry no teacher-forcing record, so no paired "
                                        "continuous endpoint could be formed"),
                    worker="code/runpod-side code/round1/S33/worker.sh",
                    gpus="H100 80GB HBM3 only (S19: new arms preferably on H100)"),
        code_sha256={"fd_anchor_run_r3.py": sha("code/anchor/fd_anchor_run_r3.py"),
                     "anchor_gate_r3.py": sha("code/anchor/anchor_gate_r3.py"),
                     "fulldepth.py": sha("code/main_campaign/code/fulldepth.py"),
                     "fulldepth_models.py": sha("code/main_campaign/code/fulldepth_models.py"),
                     "predictor_e2e.json": sha("results/predictor_e2e.json"),
                     "prefix_invariance_real.py": sha("code/anchor/prefix_invariance_real.py"),
                     "worker.sh": sha("code/round1/S33/worker.sh")},
        code_note=("anchor_gate_r3.py / fd_anchor_run_r3.py are the S73 versions (S73 options off by default; "
                   "every r2 and S15 arm torch.equal to the S15 version, S73 report sec. 3)"),
        gates=dict(zero_a=za, zero_b=zb, r3_gpu_regression=dict(
            file=f"{r0}/r3_regress.json", sha256=sha(f"{r0}/r3_regress.json"),
            all_pass_S19_d=rg["all_pass_S19_d"], gen_ids_equal=rg["gen_ids_equal"], n=rg["n"])),
        pods=[dict(pod_id=p.split(":")[0], gpus=int(p.split(":")[1])) for p in a.pods.split(",")],
        analysis=dict(registered="code/round1/S18/prereg_analysis.py (s33_judgment, ni_holm, endpoint, "
                                 "ceiling_checks, recovered_fraction)",
                      script="code/round1/S33/analyze_s33.py", primary_endpoint="E4", delta=0.05,
                      holm="across the 2 models, one-sided alpha .025 on p_ni"),
    )
    os.makedirs(os.path.dirname(os.path.join(REPO, a.out)), exist_ok=True)
    with open(os.path.join(REPO, a.out), "w") as f:
        json.dump(b, f, indent=1)
    print(json.dumps(dict(zb=zb, za=za, regress=b["gates"]["r3_gpu_regression"]), indent=1))


if __name__ == "__main__":
    main()
