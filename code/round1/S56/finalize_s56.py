#!/usr/bin/env python3
"""S56 after the registered analysis: (A) post-hoc DESCRIPTIVE tables, (B) the published files in results/e2e_fresh/.

  source code/env.sh
  python3 code/round1/S56/finalize_s56.py --units results/e2e_fresh --s56 results/round1/S56 \
      [--posthoc-out results/round1/S56/posthoc_descriptive.json] [--publish-dir results/e2e_fresh]

Nothing here changes or re-derives a registered decision; those are in s56_analysis.json (analyze_s56.py, bound by
binding.json).  (A) is written after reading the registered result and is labelled post hoc:
  1. development (e2e_r2, n = 40 per task; results/round1/S08/pertask_stats.json) versus fresh inputs (this run) for
     the main arm fixed_mean_1/4@a4 - exact, per task and on the four development tasks;
  2. the fresh E4 restricted to the four development tasks (TREC left out), computed with the registered
     prereg_analysis.endpoint (same bootstrap), Llama and Qwen only;
  3. the within-block row of the first question token on NIAH and FWE (development versus fresh), with exact and main
     arm accuracy per row;
  4. per model: the smallest margin that the registered lower bound would pass, and whether the whole 95% interval
     lies below -delta.
(B) writes results/e2e_fresh/summary.json (key fields of s56_analysis.json), results/e2e_fresh/PREREG.json (the
hashes the units carry, stamp time, first-unit time from the pod status logs) and byte copies of the S08 per-task
tables pertask_stats_<run>_confirm.{json,md}.  All outputs are deterministic (no wall-clock time).
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
import fresh_registry  # noqa: E402

fresh_registry.register()
import prereg_analysis as P  # noqa: E402

MAIN = "fixed_mean_1/4@a4"
DEV_RUN = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
DEV_TASKS = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def r4(x):
    return None if x is None else round(float(x), 4)


def qpos(run_dir, task, arm_tag):
    """seq_id -> (row of the first question token within its 32-row block, correct)."""
    out = {}
    for p in glob.glob(os.path.join(run_dir, f"{task}_*.{arm_tag}.json")):
        r = json.load(open(p))
        qb = (r.get("question_block") or {}).get("first_row") or {}
        pos = qb.get("pos_in_block")
        if pos is None and r.get("question_rows"):
            pos = r["question_rows"][0] % 32
        out[r["seq_id"]] = (pos, bool(r["correct"]))
    return out


def posthoc(units, s56, bind):
    A = json.load(open(os.path.join(s56, "s56_analysis.json")))
    S08 = json.load(open(os.path.join(REPO, "results/round1/S08/pertask_stats.json")))
    res = dict(label="POST HOC, descriptive only: written after the registered result was read; no registered decision "
                     "depends on it", sources=dict(s56_analysis="results/round1/S56/s56_analysis.json",
                                                    development="results/round1/S08/pertask_stats.json (e2e_r2, n=40/task)"),
               dev_vs_fresh={}, fresh_E4_dev_tasks={}, question_row={}, margins={})
    for m, md in bind["models"].items():
        o = A["models"][m]
        e = o["primary_main_vs_exact"]
        res["margins"][md["label"]] = dict(
            diff=r4(e["diff"]), ci95=[r4(x) for x in e["ci95"]], lb97_5=r4(e["lb97_5"]),
            smallest_margin_passing_unadjusted=r4(-e["lb97_5"]),
            whole_ci95_below_minus_delta=bool(e["ci95"][1] < -P.DELTA),
            point_below_minus_delta=bool(e["diff"] < -P.DELTA),
            s61_branch=("pass" if e["lb97_5"] >= -P.DELTA else "inconclusive" if e["diff"] >= -P.DELTA else "fail"))
        if m in DEV_RUN:
            dv = S08[DEV_RUN[m]]
            da = dv["arms"][MAIN]
            rows = {}
            for t in DEV_TASKS + ["trec"]:
                f = e["per_task"].get(t)
                d = da["per_task"].get(t)
                row = dict(fresh=None if f is None else dict(diff=r4(f["diff"]), ci95=[r4(x) for x in f["ci95"]], n=f["n"],
                                                             exact=r4(o["task_scores"]["exact"][t]),
                                                             main=r4(o["task_scores"][MAIN][t])))
                if d is not None:
                    row["development"] = dict(diff=r4(d["diff"]), ci95=[r4(d["lo"]), r4(d["hi"])], n=d["n"],
                                              exact=r4(dv["ref_per_task"][t]), main=r4(da["arm_per_task"][t]))
                    row["fresh_diff_inside_dev_ci95"] = bool(d["lo"] <= f["diff"] <= d["hi"])
                rows[t] = row
            fs = da["floor_sensitivity"]
            U = {arm: P.load_arm(os.path.join(units, md["run_dir_name"]), arm) for arm in ("exact", MAIN)}
            e4d = P.endpoint(U[MAIN], U["exact"], DEV_TASKS)
            res["fresh_E4_dev_tasks"][md["label"]] = dict(
                tasks=DEV_TASKS, diff=r4(e4d["diff"]), ci95=[r4(x) for x in e4d["ci95"]], lb97_5=r4(e4d["lb97_5"]),
                n_per_task=e4d["n_per_task"])
            res["dev_vs_fresh"][md["label"]] = dict(
                per_task=rows,
                E4_development=dict(tasks=fs["tasks"], diff=r4(fs["diff"]), ci95=[r4(fs["lo"]), r4(fs["hi"])],
                                    lb97_5=r4(fs["lb_one_sided_97_5"]), n=fs["n"]),
                E4_fresh_registered=dict(tasks=e["tasks"], diff=r4(e["diff"]), ci95=[r4(x) for x in e["ci95"]]))
        # question row within block (NIAH, FWE): fresh and, where available, development
        qr = {}
        for task in ("niah", "fwe"):
            for name, d in (("fresh", os.path.join(units, md["run_dir_name"])),
                            ("development", os.path.join(REPO, "results/e2e_r2", DEV_RUN[m]) if m in DEV_RUN else None)):
                if d is None:
                    continue
                ex, ma = qpos(d, task, "exact"), qpos(d, task, "fixed_mean_1-4_a4")
                if not ma:
                    continue
                c = collections.defaultdict(lambda: [0, 0, 0])
                for s, (pos, ok) in ma.items():
                    c[pos][0] += 1
                    c[pos][1] += int(ex[s][1]) if s in ex else 0
                    c[pos][2] += int(ok)
                qr[f"{task}|{name}"] = {str(k): dict(n=v[0], exact_correct=v[1], main_correct=v[2])
                                        for k, v in sorted(c.items())}
        res["question_row"][md["label"]] = qr
    return res


def publish(units, s56, bind, pub):
    A = json.load(open(os.path.join(s56, "s56_analysis.json")))
    mc = json.load(open(os.path.join(s56, "merge_check.json")))
    summ = dict(
        step="S56", note="copy of the key fields of results/round1/S56/s56_analysis.json (registered analysis, "
                         "analyze_s56.py); full analysis, secondary endpoints and validation there",
        s56_analysis_sha256=sha(os.path.join(s56, "s56_analysis.json")), binding_sha256=A["binding_sha256"],
        delta=A["delta"], main_arm=bind["main_arm"], secondary_arm=bind["secondary_arm"], holm_models=bind["holm_models"],
        all_validation_ok=A["all_validation_ok"], descriptive_only=A["descriptive_only"], ni_holm=A["ni_holm"],
        ni_unadjusted=A["ni_unadjusted"], all_pass_holm=A["all_pass_holm"], sentences=A["sentences"], models={})
    for m, o in A["models"].items():
        summ["models"][m] = dict(
            label=o["label"], run=o["run"], primary_tasks=o["primary_tasks"], ceiling_tasks=o["ceiling_tasks"],
            structure_only=o["structure_only"], n_per_task=o["n_per_task"],
            primary_main_vs_exact=o["primary_main_vs_exact"], secondary_vs_exact=o["secondary_vs_exact"],
            ceiling_checks_main_vs_exact=o["ceiling_checks_main_vs_exact"], task_scores=o["task_scores"],
            confirm_exact_below_floor=o["confirm_exact_below_floor"], rel_question_mean=o["rel_question_mean"],
            cost_frac_mean=o["cost_frac_mean"], gen_identical_to_exact=o["gen_identical_to_exact"],
            descriptive={k: {kk: o["descriptive"][k][kk] for kk in ("tasks", "diff", "ci95", "lb97_5", "per_task")}
                         for k in o["descriptive"]})
    json.dump(summ, open(os.path.join(pub, "summary.json"), "w"), indent=1)
    first = {}
    for st in sorted(glob.glob(os.path.join(s56, "pod_pull", "*", "logs", "status"))):
        for line in open(st):
            p = line.split()
            if len(p) >= 4 and p[0] == "START" and p[1].startswith("confirm."):
                run = p[1].split(".")[1].rsplit("_p", 1)[0]
                first[run] = min(first.get(run, p[3]), p[3])
    pr = bind["prereg"]
    prereg = dict(
        step="S56", units_carry=dict(prereg=bind["prereg_sha256_in_units"], source_sha256=bind["code_sha256"],
                                     input_sha256="binding.json npy_sha256 (sha256 of data/wl_fresh/<run>/<seq>.npy)"),
        notes={"17a": pr["notes"]["17a"], "addendum": dict(path=pr["extra"]["addendum"], sha256=pr["extra"]["addendum_sha256"])},
        analysis_code=bind["analysis_code_sha256"], registered_utc=pr["registered_utc"], stamped_utc=pr["stamped_utc"],
        first_confirmation_unit_start_utc=dict(sorted(first.items())),
        stamped_before_first_unit=bool(pr["stamped_utc"] < min(first.values())),
        stamp_records=["results/e2e_r3/PLAN.json (runs.S56)", "results/round1/S56/binding.json (prereg)"],
        binding=dict(path="results/round1/S56/binding.json", sha256=A["binding_sha256"],
                     sha256_prestamp=pr["extra"]["binding_sha256_prestamp"]),
        parts=dict(path="results/round1/S56/parts.json", sha256=pr["extra"]["parts_sha256"]),
        smoke=bind["smoke"], golden=bind["golden"],
        merge_check=dict(path="results/round1/S56/merge_check.json", ok=mc["ok"],
                         units={r: v["n_units_merged"] for r, v in mc["runs"].items()}))
    json.dump(prereg, open(os.path.join(pub, "PREREG.json"), "w"), indent=1)
    for f in sorted(glob.glob(os.path.join(s56, "pertask_stats_*_confirm.*"))):
        shutil.copyfile(f, os.path.join(pub, os.path.basename(f)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True)
    ap.add_argument("--s56", required=True, help="directory with s56_analysis.json, binding.json, merge_check.json")
    ap.add_argument("--binding")
    ap.add_argument("--posthoc-out")
    ap.add_argument("--publish-dir")
    a = ap.parse_args()
    bind = json.load(open(a.binding or os.path.join(a.s56, "binding.json")))
    if a.posthoc_out:
        json.dump(posthoc(a.units, a.s56, bind), open(a.posthoc_out, "w"), indent=1)
    if a.publish_dir:
        publish(a.units, a.s56, bind, a.publish_dir)


if __name__ == "__main__":
    main()
