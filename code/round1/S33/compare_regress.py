#!/usr/bin/env python3
"""S33 first step on the pod: compare the r3 runner's units of the archived arms fixed_mean_1/4@a4 and
fixed_mean_1/4 (10 inputs, r3_regress.sh) with the e2e_r2 units of the same inputs.

  python3 code/round1/S33/compare_regress.py --regress results/round1/S33/regress/out --out results/round1/S33/r3_regress.json

Criteria (S19 (d) standard, applied unit by unit): input_sha256 equal; cost_frac identical; |d rel_question_mean|
<= .002; gen_ids identical is reported (the S19 H100 repro reached 119/120; a near-tie flip across GPU SKUs is
the known noise floor, not a code change).  Also reports per-layer eps_del equality.
"""
import argparse, glob, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regress", required=True)
    ap.add_argument("--r2", default=os.path.join(REPO, "results", "e2e_r2"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, ok = [], True
    for p in sorted(glob.glob(os.path.join(a.regress, "*", "*.json"))):
        u = json.load(open(p))
        run = os.path.basename(os.path.dirname(p))
        ref = json.load(open(os.path.join(a.r2, run, os.path.basename(p))))
        pl_u, pl_r = u.get("per_layer") or [], ref.get("per_layer") or []
        eps_eq = [x.get("eps_del") == y.get("eps_del") for x, y in zip(pl_u, pl_r)]
        r = dict(run=run, seq_id=u["seq_id"], arm=u["arm"],
                 input_sha_equal=(u["provenance"]["input_sha256"] == ref["provenance"]["input_sha256"]),
                 gen_ids_equal=(u["gen_ids"] == ref["gen_ids"]), pred_equal=(u.get("pred") == ref.get("pred")),
                 score_equal=(u.get("correct") == ref.get("correct") and u.get("partial") == ref.get("partial")),
                 cost_frac_equal=(u["cost_frac"] == ref["cost_frac"]),
                 cost_pairs_equal=(u["cost_pairs"] == ref["cost_pairs"]),
                 d_rel_question_mean=abs(u["rel_question_mean"] - ref["rel_question_mean"]),
                 eps_del_all_layers_equal=bool(eps_eq and all(eps_eq)),
                 ref_job=ref.get("job"), validation_passed=bool((u.get("validation") or {}).get("passed")),
                 gate_module=u.get("gate_module"), gate_version=u.get("gate_version"))
        r["passes_S19_d"] = bool(r["input_sha_equal"] and r["cost_frac_equal"] and r["d_rel_question_mean"] <= .002
                                 and r["validation_passed"] and r["gate_version"] == "r3")
        ok = ok and r["passes_S19_d"]
        rows.append(r)
    res = dict(n=len(rows), all_pass_S19_d=bool(ok and len(rows) == 20),
               gen_ids_equal=sum(r["gen_ids_equal"] for r in rows),
               pred_equal=sum(r["pred_equal"] for r in rows), score_equal=sum(r["score_equal"] for r in rows),
               eps_del_all_layers_equal=sum(r["eps_del_all_layers_equal"] for r in rows),
               max_d_rel_question_mean=max((r["d_rel_question_mean"] for r in rows), default=None), units=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, indent=1))


if __name__ == "__main__":
    main()
