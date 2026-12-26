#!/usr/bin/env python3
"""Plan step S60: write results/round1/S60/reference_choice.json from the pod regression units (17b sec. 1.2), before
any new-arm unit is analysed.

  python3 code/round1/S60/ref_choice.py [--expect-pods A,B,C]

Reads results/round1/S60/podcheck_units/regress/<pod label>/<run>/ (the archived arm fixed_mean_1/4@a4 run with the r3b
runner on the 40 S19 smoke inputs on every S60 pod) through s60_analysis.regress_check; the reference is e2e_r2 when
every pod meets the S19 standard, otherwise 'r3b_rerun' for the failing pods (phase 'ours' of run_s60.sh).
Refuses to overwrite an existing choice (the first one counts) unless --force.
"""
import argparse, datetime as dt, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s60_analysis as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-pods", default="A,B,C")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join(A.OUT_DEFAULT, "reference_choice.json")
    if os.path.exists(out) and not a.force:
        sys.exit(f"{out} exists; the first choice counts")
    reg = A.regress_check()
    labels = sorted({r["pod_label"] for r in reg["units"]})
    want = sorted(a.expect_pods.split(","))
    if labels != want:
        sys.exit(f"regression units present for pods {labels}, expected {want}")
    counts = {}
    for r in reg["units"]:
        counts[(r["pod_label"], r["run"])] = counts.get((r["pod_label"], r["run"]), 0) + 1
    if any(v != 20 for v in counts.values()) or len(counts) != 2 * len(want):
        sys.exit(f"incomplete regression: {counts}")
    fail = sorted(h for h, e in reg["per_pod"].items() if not e["passes"])
    choice = dict(
        step="S60", written_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rule="17b 1.2 (binding results/e2e_r3/prereg_binding_S60.json reference_units.rule)",
        reference="e2e_r2" if not fail else "r3b_rerun", failing_pod_hosts=fail,
        pod_labels={r["pod_label"]: r["host"] for r in reg["units"]},
        per_pod={h: {k: v for k, v in e.items()} for h, e in reg["per_pod"].items()},
        totals=dict(n=reg["n"], gen_ids_equal=reg["gen_ids_equal"], pred_equal=reg["pred_equal"],
                    score_equal=reg["score_equal"], eps_del_all_layers_equal=reg["eps_del_all_layers_equal"],
                    max_d_rel_question_mean=reg["max_d_rel_question_mean"]),
        criteria=reg["criteria"],
        note="decided from the regression units only, before any S60 new-arm unit was analysed")
    with open(out, "w") as f:
        json.dump(choice, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: choice[k] for k in ("reference", "failing_pod_hosts", "totals")}, indent=1))


if __name__ == "__main__":
    main()
