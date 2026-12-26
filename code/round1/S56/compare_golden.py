#!/usr/bin/env python3
"""S56 golden regression: units of fd_anchor_run_r3f + anchor_gate_r3f on development inputs vs the archived units.

  python3 code/round1/S56/compare_golden.py --units DIR --out results/round1/S56/golden_regress.json

DIR/<run>/<seq>.<arm>.json from the pod (make_regress_view.py inputs; arms exact, fixed_mean_1/4@a4 and
fixed_mean_1/4@prog4).  References: exact and fixed_mean_1/4@a4 from results/e2e_r2/<run>/, fixed_mean_1/4@prog4 from
results/e2e_r3/<run>/ (S33, the same gate code d7cad7b1 through fd_anchor_run_r3).
Criteria per unit (the S19 (d) / S33 standard): input_sha256 equal, cost_frac and cost_pairs identical,
|d rel_question_mean| <= .002, validation passed; reported: gen_ids / pred / score identical, per-layer eps_del
identical, every per_layer field identical.  "Old arms bit-identical" = all criteria plus identical gen_ids and
per-layer records; a near-tie generation flip is the known noise floor (S19, S33 sec. 5) and is listed separately.
Also reports the unit timing against the archived timing of the same unit (throughput under the pod's process layout).
"""
import argparse
import glob
import json
import os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
REF = {"exact": "e2e_r2", "fixed_mean_1/4@a4": "e2e_r2", "fixed_mean_1/4@prog4": "e2e_r3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, ok = [], True
    for p in sorted(glob.glob(os.path.join(a.units, "*", "*.json"))):
        u = json.load(open(p))
        run = os.path.basename(os.path.dirname(p))
        ref = json.load(open(os.path.join(REPO, "results", REF[u["arm"]], run, os.path.basename(p))))
        pl_u, pl_r = u.get("per_layer") or [], ref.get("per_layer") or []
        eps_eq = [x.get("eps_del") == y.get("eps_del") for x, y in zip(pl_u, pl_r)]
        pl_same = len(pl_u) == len(pl_r) and all(
            all(x.get(k) == y.get(k) for k in y) for x, y in zip(pl_u, pl_r))
        r = dict(run=run, seq_id=u["seq_id"], arm=u["arm"], ref=REF[u["arm"]],
                 input_sha_equal=(u["provenance"]["input_sha256"] == ref["provenance"]["input_sha256"]),
                 gen_ids_equal=(u["gen_ids"] == ref["gen_ids"]), pred_equal=(u.get("pred") == ref.get("pred")),
                 score_equal=(u.get("correct") == ref.get("correct") and u.get("partial") == ref.get("partial")),
                 cost_frac_equal=(u["cost_frac"] == ref["cost_frac"]),
                 cost_pairs_equal=(u["cost_pairs"] == ref["cost_pairs"]),
                 d_rel_question_mean=(abs(u["rel_question_mean"] - ref["rel_question_mean"])
                                      if u.get("rel_question_mean") is not None else 0.0),
                 eps_del_all_layers_equal=bool(all(eps_eq)) if eps_eq else (not pl_u and not pl_r),
                 per_layer_all_fields_equal=bool(pl_same),
                 validation_passed=bool((u.get("validation") or {}).get("passed")),
                 gate_module=u.get("gate_module"), gate_version=u.get("gate_version"),
                 teacher_force_defined=(u.get("teacher_force") or {}).get("defined"),
                 time_s=u["timing"]["total_s"], ref_time_s=(ref.get("timing") or {}).get("total_s"),
                 ref_job=ref.get("job"))
        r["passes"] = bool(r["input_sha_equal"] and r["cost_frac_equal"] and r["cost_pairs_equal"]
                           and r["d_rel_question_mean"] <= .002 and r["validation_passed"]
                           and r["gate_module"] == "anchor_gate_r3f")
        r["bit_identical"] = bool(r["passes"] and r["gen_ids_equal"] and r["per_layer_all_fields_equal"]
                                  and r["d_rel_question_mean"] == 0.0)
        ok = ok and r["passes"]
        rows.append(r)
    by_arm = {}
    for r in rows:
        b = by_arm.setdefault(r["arm"], dict(n=0, bit_identical=0, gen_ids_equal=0, time_s=0.0, ref_time_s=0.0))
        b["n"] += 1
        b["bit_identical"] += r["bit_identical"]
        b["gen_ids_equal"] += r["gen_ids_equal"]
        b["time_s"] += r["time_s"]
        b["ref_time_s"] += r["ref_time_s"] or 0.0
    for b in by_arm.values():
        b["time_ratio_vs_ref"] = round(b["time_s"] / b["ref_time_s"], 3) if b["ref_time_s"] else None
    res = dict(step="S56", kind="golden regression of the patched runner/gate on development inputs",
               n=len(rows), all_pass=bool(ok and rows), by_arm=by_arm,
               bit_identical=sum(r["bit_identical"] for r in rows),
               not_bit_identical=[(r["run"], r["seq_id"], r["arm"]) for r in rows if not r["bit_identical"]],
               max_d_rel_question_mean=max((r["d_rel_question_mean"] for r in rows), default=None), units=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, indent=1))


if __name__ == "__main__":
    main()
