#!/usr/bin/env python3
"""Round-1 plan step S19: compare the cross-pod smoke units with the archived e2e_r2 units (CPU).

Reads   results/e2e_r3/repro_smoke/<tag>/<run>/*.json  (downloaded from the pod)
        results/e2e_r2/<run>/*.json                     (archive, read only)
        results/round1/S19/smoke_selection.json, results/round1/S19/pod/pod_checks.json
Writes  results/e2e_r3/repro_smoke/unit_compare.json    (one row per new unit)
        results/e2e_r3/repro_smoke/summary.json         (per run x arm, noise arm, re-runs)
        results/round1/S19/acceptance.json              (criteria (a)-(e) of the S19 spec)

Acceptance (reviews/round1_steps.md S19, audited):
  (a) sha check passes and both archived tests exit 0 (pod_checks.json)
  (b) every unit's provenance.input_sha256 equals the archived unit's
  (c) exact: >= 19/20 preds equal, per model
  (d) fixed_mean_1/4@a4: >= 19/20 preds equal, cost_frac identical (all 20), |d rel_question_mean| <= .002
  (e) optional noise arm fixed_mean_1/1@a4: descriptive only
  review2: fixed_mean_1/4 is in the smoke (pairing for S32 arm (3)); reported with the (d) criteria.
Tolerances are the spec's; nothing is tuned after seeing the data.

    python3 code/round1/S19/compare_smoke.py
"""
import argparse, glob, json, math, os, statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
SMOKE = os.path.join(REPO, "results/e2e_r3/repro_smoke")
ARCH = os.path.join(REPO, "results/e2e_r2")
H200_HOST = "484b4c88e4b0"
MAIN_ARMS = ("exact", "fixed_mean_1/4@a4", "fixed_mean_1/4")
NOISE_ARM = "fixed_mean_1/1@a4"
TOL_REL = 0.002


def fn(arm):
    return arm.replace("/", "-").replace("@", "_")


def load(path):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def dmax_layers(a, b):
    """max |a-b| over per-layer per-head eps_del (both units of the same arm)."""
    if not a.get("per_layer") or not b.get("per_layer"):
        return None
    m = 0.0
    for ra, rb in zip(a["per_layer"], b["per_layer"]):
        for x, y in zip(ra.get("eps_del") or [], rb.get("eps_del") or []):
            m = max(m, abs(float(x) - float(y)))
    return m


def diff(new, old):
    def sub(k):
        x, y = new.get(k), old.get(k)
        return None if x is None or y is None else float(x) - float(y)
    return dict(
        input_sha_same=new["provenance"]["input_sha256"] == old["provenance"]["input_sha256"],
        source_sha_same=new["provenance"]["source_sha256"] == old["provenance"]["source_sha256"],
        pred_same=new["pred"] == old["pred"], gen_ids_same=new["gen_ids"] == old["gen_ids"],
        correct_same=new["correct"] == old["correct"], partial_same=new["partial"] == old["partial"],
        score_same=score(new) == score(old), d_score=score(new) - score(old),
        cost_frac_identical=new["cost_frac"] == old["cost_frac"],
        cost_pairs_identical=new["cost_pairs"] == old["cost_pairs"],
        frac_hist_identical=new.get("frac_hist") == old.get("frac_hist"),
        fallback_identical=new.get("fallback_frac") == old.get("fallback_frac"),
        d_rel_question_mean=sub("rel_question_mean"), d_rel_question_max=sub("rel_question_max"),
        d_eps_del_mean=sub("eps_del_mean"), max_abs_d_eps_del_layer_head=dmax_layers(new, old),
        new_pred=new["pred"], old_pred=old["pred"], new_correct=new["correct"], old_correct=old["correct"],
        old_gpu="H200" if old["job"].startswith(H200_HOST) else "H100", old_job=old["job"],
        new_job=new["job"], new_versions=new["versions"], old_versions=old["versions"],
        gate_stub=new["gate_stub"], validation=new["validation"]["passed"],
        new_prefill_s=new["timing"]["prefill_s"], old_prefill_s=old["timing"]["prefill_s"])


def score(u):
    """Per-unit task metric as in fd_anchor_stats: correct for synthetic tasks, partial (F1) for lb_*."""
    return float(u["partial"]) if u["workload"].startswith("lb_") else float(bool(u["correct"]))


def agg(rows):
    out = dict(n=len(rows))
    for k in ("input_sha_same", "source_sha_same", "pred_same", "gen_ids_same", "correct_same",
              "partial_same", "score_same", "cost_frac_identical", "cost_pairs_identical", "frac_hist_identical",
              "fallback_identical", "validation"):
        out["n_" + k] = sum(bool(r[k]) for r in rows)
    for k in ("d_rel_question_mean", "d_rel_question_max", "d_eps_del_mean", "max_abs_d_eps_del_layer_head"):
        v = [abs(r[k]) for r in rows if r.get(k) is not None]
        out["max_abs_" + k.replace("max_abs_", "")] = max(v) if v else None
    for g in ("H100", "H200"):
        sub = [r for r in rows if r["old_gpu"] == g]
        v = [abs(r["d_rel_question_mean"]) for r in sub if r.get("d_rel_question_mean") is not None]
        out[f"by_old_gpu_{g}"] = dict(n=len(sub), n_pred_same=sum(r["pred_same"] for r in sub),
                                      n_gen_ids_same=sum(r["gen_ids_same"] for r in sub),
                                      max_abs_d_rel_question_mean=max(v) if v else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reruns", default="rerun1,rerun2")
    ap.add_argument("--out-dir", help="write the three JSONs here instead of the repository paths")
    a = ap.parse_args()
    out_sm = a.out_dir or SMOKE
    out_acc = a.out_dir or os.path.join(REPO, "results/round1/S19")
    sel = json.load(open(os.path.join(REPO, "results/round1/S19/smoke_selection.json")))
    units, summary, missing = [], dict(main={}, noise={}, reruns={}), []
    for run, r in sel["runs"].items():
        for arm in MAIN_ARMS:
            rows = []
            for sid in r["seq_ids"]:
                new = load(os.path.join(SMOKE, "main", run, f"{sid}.{fn(arm)}.json"))
                old = load(os.path.join(ARCH, run, f"{sid}.{fn(arm)}.json"))
                if new is None:
                    missing.append(f"main/{run}/{sid}.{arm}")
                    continue
                row = dict(tag="main", run=run, seq_id=sid, arm=arm, **diff(new, old))
                rows.append(row)
                units.append(row)
            summary["main"].setdefault(run, {})[arm] = agg(rows)
        # optional noise arm: fp32 full exact set (level=1) vs the bf16 SDPA exact arm
        nrows = []
        for sid in r["seq_ids"]:
            nz = load(os.path.join(SMOKE, "noise", run, f"{sid}.{fn(NOISE_ARM)}.json"))
            if nz is None:
                continue
            ex_new = load(os.path.join(SMOKE, "main", run, f"{sid}.exact.json"))
            ex_old = load(os.path.join(ARCH, run, f"{sid}.exact.json"))
            nrows.append(dict(
                seq_id=sid, input_sha_same=nz["provenance"]["input_sha256"] == ex_old["provenance"]["input_sha256"],
                pred_same_as_exact_same_pod=(ex_new is not None and nz["pred"] == ex_new["pred"]),
                gen_ids_same_as_exact_same_pod=(ex_new is not None and nz["gen_ids"] == ex_new["gen_ids"]),
                pred_same_as_exact_archive=nz["pred"] == ex_old["pred"],
                correct_same_as_exact_same_pod=(ex_new is not None and nz["correct"] == ex_new["correct"]),
                score=score(nz), score_exact_same_pod=score(ex_new) if ex_new else None,
                rel_question_mean=nz["rel_question_mean"], rel_question_max=nz["rel_question_max"],
                eps_del_mean=nz["eps_del_mean"], eps_del_max=nz["eps_del_max"], cost_frac=nz["cost_frac"],
                fallback_frac=nz["fallback_frac"], prefill_s=nz["timing"]["prefill_s"], validation=nz["validation"]["passed"]))
        if nrows:
            q = [x["rel_question_mean"] for x in nrows]
            e = [x["eps_del_mean"] for x in nrows]
            summary["noise"][run] = dict(
                arm=NOISE_ARM, n=len(nrows),
                n_pred_same_as_exact_same_pod=sum(x["pred_same_as_exact_same_pod"] for x in nrows),
                n_gen_ids_same_as_exact_same_pod=sum(x["gen_ids_same_as_exact_same_pod"] for x in nrows),
                n_correct_same_as_exact_same_pod=sum(x["correct_same_as_exact_same_pod"] for x in nrows),
                n_score_same_as_exact_same_pod=sum(x["score"] == x["score_exact_same_pod"] for x in nrows),
                mean_score_minus_exact_same_pod=statistics.mean(x["score"] - x["score_exact_same_pod"] for x in nrows),
                score_note="score = correct (niah/vt/fwe) or partial F1 (lb_*), the fd_anchor_stats task metric",
                n_pred_same_as_exact_archive=sum(x["pred_same_as_exact_archive"] for x in nrows),
                n_input_sha_same=sum(x["input_sha_same"] for x in nrows),
                rel_question_mean_median=statistics.median(q), rel_question_mean_max=max(q),
                rel_question_mean_min=min(q), eps_del_mean_median=statistics.median(e), eps_del_mean_max=max(e),
                cost_frac_median=statistics.median(x["cost_frac"] for x in nrows),
                prefill_s_median=statistics.median(x["prefill_s"] for x in nrows), rows=nrows)
    # re-runs of mismatching units (same pod, two more times)
    for tag in [t for t in a.reruns.split(",") if t]:
        for p in sorted(glob.glob(os.path.join(SMOKE, tag, "*", "*.json"))):
            new = load(p)
            run, arm, sid = new["run"], new["arm"], new["seq_id"]
            old = load(os.path.join(ARCH, run, f"{sid}.{fn(arm)}.json"))
            first = load(os.path.join(SMOKE, "main", run, f"{sid}.{fn(arm)}.json"))
            summary["reruns"].setdefault(f"{run}/{sid}.{arm}", {})[tag] = dict(
                vs_archive=diff(new, old), vs_first_smoke=diff(new, first) if first else None)
    # acceptance
    pc = load(os.path.join(REPO, "results/round1/S19/pod/pod_checks.json")) or {}
    acc = dict(step="S19", tolerances=dict(min_pred_same=19, max_abs_d_rel_question_mean=TOL_REL))
    acc["a_sha_and_tests"] = dict(pass_=bool(pc.get("all_ok")), sha_ok=pc.get("sha_ok"),
                                  test_rc={k: v["rc"] for k, v in (pc.get("tests") or {}).items()})
    all_rows = units
    nz_sha = [x["input_sha_same"] for s in summary["noise"].values() for x in s["rows"]]
    acc["b_input_sha"] = dict(pass_=bool(all_rows) and all(r["input_sha_same"] for r in all_rows) and all(nz_sha),
                              n_units=len(all_rows) + len(nz_sha),
                              n_same=sum(r["input_sha_same"] for r in all_rows) + sum(nz_sha))
    c, d, d2 = {}, {}, {}
    for run, s in summary["main"].items():
        ex, g, g1 = s["exact"], s["fixed_mean_1/4@a4"], s["fixed_mean_1/4"]
        c[run] = dict(n=ex["n"], n_pred_same=ex["n_pred_same"], pass_=ex["n"] == 20 and ex["n_pred_same"] >= 19)
        for tgt, arm_s in ((d, g), (d2, g1)):
            mx = arm_s["max_abs_d_rel_question_mean"]
            tgt[run] = dict(n=arm_s["n"], n_pred_same=arm_s["n_pred_same"],
                            n_cost_frac_identical=arm_s["n_cost_frac_identical"], max_abs_d_rel_question_mean=mx,
                            pass_=(arm_s["n"] == 20 and arm_s["n_pred_same"] >= 19
                                   and arm_s["n_cost_frac_identical"] == 20 and mx is not None and mx <= TOL_REL))
    acc["c_exact"] = dict(per_model=c, pass_=bool(c) and all(v["pass_"] for v in c.values()))
    acc["d_fixed_mean_1/4@a4"] = dict(per_model=d, pass_=bool(d) and all(v["pass_"] for v in d.values()))
    acc["review2_fixed_mean_1/4"] = dict(per_model=d2, pass_=bool(d2) and all(v["pass_"] for v in d2.values()))
    acc["e_noise_arm"] = dict(ran=bool(summary["noise"]), descriptive_only=True,
                              per_model={k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                                         for k, v in summary["noise"].items()})
    acc["missing_units"] = missing
    acc["mismatch_units"] = [f"{r['run']}/{r['seq_id']}.{r['arm']}" for r in all_rows
                             if not r["pred_same"] or not r["cost_frac_identical"]
                             or (r["d_rel_question_mean"] is not None and abs(r["d_rel_question_mean"]) > TOL_REL)]
    acc["all_required_pass"] = all(acc[k]["pass_"] for k in ("a_sha_and_tests", "b_input_sha", "c_exact",
                                                             "d_fixed_mean_1/4@a4")) and not missing
    os.makedirs(out_sm, exist_ok=True)
    os.makedirs(out_acc, exist_ok=True)
    json.dump(units, open(os.path.join(out_sm, "unit_compare.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(summary, open(os.path.join(out_sm, "summary.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(acc, open(os.path.join(out_acc, "acceptance.json"), "w"), indent=1, ensure_ascii=False)
    for run, s in summary["main"].items():
        for arm, v in s.items():
            print(f"{run:15s} {arm:18s} n={v['n']} pred_same={v['n_pred_same']} gen_ids_same={v['n_gen_ids_same']} "
                  f"cost_frac_ident={v['n_cost_frac_identical']} input_sha={v['n_input_sha_same']} "
                  f"max|d relq_mean|={v['max_abs_d_rel_question_mean']} max|d eps_del(layer,head)|={v['max_abs_d_eps_del_layer_head']}")
    for run, s in summary["noise"].items():
        print(run, "noise", {k: v for k, v in s.items() if k != "rows"})
    print("mismatch:", acc["mismatch_units"], "missing:", len(missing))
    print("ACCEPT", {k: acc[k]["pass_"] for k in acc if isinstance(acc[k], dict) and "pass_" in acc[k]},
          "all_required_pass", acc["all_required_pass"])


if __name__ == "__main__":
    main()
