#!/usr/bin/env python3
"""Plan step S32: compare the same-pod reproducibility units of pod g5oghuldht7dn5 (podcheck_s32.sh:
fixed_mean_1/4@a4 on the 20+20 S19 smoke inputs) with the archived e2e_r2 units, with the S19 (d) criteria:
pred identical on >= 19/20 per model, cost_frac identical, |d rel_question_mean| <= .002; also reports
gen_ids identity and the maximum per-layer eps_del difference.

  python3 code/round1/S32/compare_podcheck.py --units DIR --out results/round1/S32/podcheck.json
"""
import argparse, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
ARM_TAG = "fixed_mean_1-4_a4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True, help="dir with <run>/<seq>.fixed_mean_1-4_a4.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for run in ("fd_llama3b_16k", "fd_qwen8b_16k"):
        rows = []
        for f in sorted(glob.glob(os.path.join(a.units, run, f"*.{ARM_TAG}.json"))):
            u = json.load(open(f))
            r = json.load(open(os.path.join(REPO, "results", "e2e_r2", run, os.path.basename(f))))
            eps_u = [x.get("eps_del") for x in u.get("per_layer", [])]
            eps_r = [x.get("eps_del") for x in r.get("per_layer", [])]
            d_eps = 0.0
            for a_, b_ in zip(eps_u, eps_r):
                if isinstance(a_, list) and isinstance(b_, list):
                    d_eps = max([d_eps] + [abs(x - y) for x, y in zip(a_, b_) if x is not None and y is not None])
                elif isinstance(a_, (int, float)) and isinstance(b_, (int, float)):
                    d_eps = max(d_eps, abs(a_ - b_))
            rows.append(dict(seq_id=u["seq_id"], same_input=u["provenance"]["input_sha256"] == r["provenance"]["input_sha256"],
                             same_pred=u.get("pred") == r.get("pred"), same_gen_ids=u.get("gen_ids") == r.get("gen_ids"),
                             same_cost=u["cost_frac"] == r["cost_frac"], same_score=(u.get("correct"), u.get("partial")) == (r.get("correct"), r.get("partial")),
                             d_rel_q=abs(float(u["rel_question_mean"]) - float(r["rel_question_mean"])),
                             max_d_eps_del=d_eps, archived_host=r.get("job", "").split("/")[0],
                             passed=bool((u.get("validation") or {}).get("passed"))))
        n = len(rows)
        s = dict(n=n, input_same=sum(x["same_input"] for x in rows), pred_same=sum(x["same_pred"] for x in rows),
                 gen_ids_same=sum(x["same_gen_ids"] for x in rows), cost_same=sum(x["same_cost"] for x in rows),
                 score_same=sum(x["same_score"] for x in rows), max_d_rel_q=max(x["d_rel_q"] for x in rows),
                 max_d_eps_del=max(x["max_d_eps_del"] for x in rows), validation_passed=sum(x["passed"] for x in rows),
                 differing=[x["seq_id"] for x in rows if not x["same_gen_ids"]])
        s["criterion_S19_d"] = bool(n == 20 and s["pred_same"] >= 19 and s["cost_same"] == n and s["max_d_rel_q"] <= 0.002)
        res[run] = dict(summary=s, units=rows)
    res["passed"] = all(res[r]["summary"]["criterion_S19_d"] for r in ("fd_llama3b_16k", "fd_qwen8b_16k"))
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps({r: res[r]["summary"] for r in ("fd_llama3b_16k", "fd_qwen8b_16k")}, indent=1), "passed", res["passed"])


if __name__ == "__main__":
    main()
