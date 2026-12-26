#!/usr/bin/env python3
"""S71 on-pod regression: the r3 runner on 8 original Llama inputs (niah_0-3, fwe_0-3) for exact,
fixed_mean_1/4@a4 and fixed_mean_1/4@prog4 on the S71 pod, compared unit by unit with the archived units
(e2e_r2 for exact and @a4, e2e_r3 = S33 for @prog4).

  python3 code/round1/S71/compare_regress.py --regress results/round1/S71/regress/out/fd_llama3b_16k \
      --out results/round1/S71/regress_compare.json

Criteria (S19 (d) standard): input_sha256 equal; cost_frac identical; |d rel_question_mean| <= .002 (gated
arms); validation passed.  gen_ids / score equality is reported (cross-pod near-tie flips are the known
noise floor, S19/S33).
"""
import argparse, glob, json, os

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
REF = {"exact": "results/e2e_r2", "fixed_mean_1/4@a4": "results/e2e_r2", "fixed_mean_1/4@prog4": "results/e2e_r3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regress", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, ok = [], True
    for p in sorted(glob.glob(os.path.join(a.regress, "*.json"))):
        u = json.load(open(p))
        ref = json.load(open(os.path.join(REPO, REF[u["arm"]], "fd_llama3b_16k", os.path.basename(p))))
        gated = u["arm"] != "exact"
        pl_u, pl_r = u.get("per_layer") or [], ref.get("per_layer") or []
        eps_eq = [x.get("eps_del") == y.get("eps_del") for x, y in zip(pl_u, pl_r)]
        drq = abs(u["rel_question_mean"] - ref["rel_question_mean"]) if gated else 0.0
        r = dict(seq_id=u["seq_id"], arm=u["arm"], ref_dir=REF[u["arm"]],
                 input_sha_equal=u["provenance"]["input_sha256"] == ref["provenance"]["input_sha256"],
                 gen_ids_equal=u["gen_ids"] == ref["gen_ids"], score_equal=(u.get("correct") == ref.get("correct")
                                                                           and u.get("partial") == ref.get("partial")),
                 cost_frac_equal=u["cost_frac"] == ref["cost_frac"], d_rel_question_mean=drq,
                 eps_del_all_layers_equal=bool(eps_eq and all(eps_eq)) if gated else None,
                 validation_passed=bool((u.get("validation") or {}).get("passed")))
        r["passes_S19_d"] = bool(r["input_sha_equal"] and r["cost_frac_equal"] and drq <= .002 and r["validation_passed"])
        ok = ok and r["passes_S19_d"]
        rows.append(r)
    res = dict(n=len(rows), expected=24, all_pass_S19_d=bool(ok and len(rows) == 24),
               gen_ids_equal=sum(r["gen_ids_equal"] for r in rows), score_equal=sum(r["score_equal"] for r in rows),
               eps_del_all_layers_equal=sum(bool(r["eps_del_all_layers_equal"]) for r in rows),
               max_d_rel_question_mean=max((r["d_rel_question_mean"] for r in rows), default=None), units=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, indent=1))


if __name__ == "__main__":
    main()
