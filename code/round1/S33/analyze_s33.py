#!/usr/bin/env python3
"""S33 analysis (round-1 plan step S33): validation of the new units, the registered judgments
(code/round1/S18/prereg_analysis.py, 17a sec. 5.2) and the descriptive tables.

Never re-implements a registered rule: endpoint(), ni_holm(), ceiling_checks(), s33_judgment() and
recovered_fraction() come from prereg_analysis.py; the per-task tables come from the S08 tool
(fd_anchor_pertask.py pertask / pair) run on a merged directory of symlinks
(e2e_r2 reference units + the new e2e_r3 units).

  python3 code/round1/S33/analyze_s33.py --out results/round1/S33 [--scratch DIR] [--arms-extra fixed_mean_13/64@b8]

Outputs (under --out): validation.json, s33_analysis.json (every registered function's JSON output),
pertask_stats_<run>.{json,md} (S08 tool), pairs_<run>.json (S08 pair: new arm vs a4 / a1 / exact),
summary.json + summary.md (tables for the report).
"""
import argparse, glob, hashlib, json, os, subprocess, sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import prereg_analysis as P      # noqa: E402
import fd_anchor_pertask as T    # noqa: E402
import cost_ledger as CL         # noqa: E402

RUNS = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
TASKS5 = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]
PRIMARY = "fixed_mean_1/4@prog4"
SECONDARY = {"a": "fixed_mean_11/32", "b": "fixed_mean_1/4@prev4"}
COND_D = "fixed_mean_13/64@b8"
REFS = {"exact": "exact", "a4": "fixed_mean_1/4@a4", "a1": "fixed_mean_1/4"}
# closed-form key-pair cost: (frac, n_rows, L); selection work per 32 rows of prefill per head
ARM_COST = {"fixed_mean_1/4@prog4": (Fraction(1, 4), 4, 32), "fixed_mean_11/32": (Fraction(11, 32), 1, 32),
            "fixed_mean_1/4@prev4": (Fraction(1, 4), 4, 32), "fixed_mean_13/64@b8": (Fraction(13, 64), 1, 8),
            "fixed_mean_1/4@a4": (Fraction(1, 4), 4, 32), "fixed_mean_1/4": (Fraction(1, 4), 1, 32)}
WORK = {  # per 32 prefill rows of a gated region, per head: anchor rows scored, top-m selections (sorts),
          # zero-order remainder builds (T, S0, mu_out); cost_pairs counts the anchor rows and one summary
          # build per block, not the sorts and not the extra remainder builds / exact-set subtractions
    "fixed_mean_1/4": dict(anchor_rows=1, selections=1, remainder_builds=1),
    "fixed_mean_11/32": dict(anchor_rows=1, selections=1, remainder_builds=1),
    "fixed_mean_1/4@a4": dict(anchor_rows=4, selections=1, remainder_builds=1),
    "fixed_mean_1/4@prev4": dict(anchor_rows=4, selections=1, remainder_builds=1),
    "fixed_mean_1/4@prog4": dict(anchor_rows=4, selections=4, remainder_builds=4),
    "fixed_mean_13/64@b8": dict(anchor_rows=4, selections=4, remainder_builds=4),
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tag(arm):
    return arm.replace("/", "-").replace("@", "_")


def load_rows(d, arm):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, f"*.{tag(arm)}.json"))):
        r = json.load(open(p))
        if r.get("arm") == arm:
            out[r["seq_id"]] = (p, r)
    return out


def validate(r3dir, r2dir, arm, run, expect_sha):
    rows = load_rows(r3dir, arm)
    ref = load_rows(r2dir, "exact")
    a4 = load_rows(r2dir, "fixed_mean_1/4@a4")
    failed = sorted(os.path.basename(p) for p in glob.glob(os.path.join(r3dir, f"*.{tag(arm)}.failed")))
    frac, n_rows, L = ARM_COST[arm]
    issues, dcost_a4, dcost_cf, gate_sha = [], [], [], set()
    for sid, (p, r) in rows.items():
        v = r.get("validation") or {}
        if not v.get("passed"):
            issues.append(f"{sid}: validation.passed != True")
        ins = (r.get("provenance") or {}).get("input_sha256")
        if sid not in ref or ins != (ref[sid][1].get("provenance") or {}).get("input_sha256"):
            issues.append(f"{sid}: input_sha256 differs from the e2e_r2 exact unit")
        src = (r.get("provenance") or {}).get("source_sha256") or {}
        gate_sha.add((src.get("anchor_gate_r3.py"), src.get("fd_anchor_run_r3.py"), src.get("fulldepth.py"),
                      src.get("fulldepth_models.py")))
        if r.get("gate_version") != "r3" or r.get("gate_module") != "anchor_gate_r3":
            issues.append(f"{sid}: not an r3 unit")
        N = int(r["N"])
        cf = float(CL.keypair_prefill_frac(N, frac, n_rows, "mean", L=L))
        dcost_cf.append(abs(float(r["cost_frac"]) - cf))
        if sid in a4:
            dcost_a4.append(abs(float(r["cost_frac"]) - float(a4[sid][1]["cost_frac"])))
    shas = [dict(zip(("anchor_gate_r3.py", "fd_anchor_run_r3.py", "fulldepth.py", "fulldepth_models.py"), g))
            for g in sorted(gate_sha, key=str)]
    ok_sha = all(s == expect_sha for s in shas)
    res = dict(run=run, arm=arm, n_units=len(rows), n_failed_files=len(failed), failed_files=failed,
               n_expected=len(ref), all_passed=not issues and len(rows) == len(ref),
               issues=issues[:20], n_issues=len(issues),
               cost_frac_max_abs_dev_vs_a4=max(dcost_a4) if dcost_a4 else None,
               cost_frac_within_005_of_a4=bool(dcost_a4 and max(dcost_a4) < .005),
               cost_frac_max_abs_dev_vs_closed_form=max(dcost_cf) if dcost_cf else None,
               cost_frac_closed_form_ok=bool(dcost_cf and max(dcost_cf) <= 1e-4),
               source_sha256=shas, source_sha256_as_bound=ok_sha)
    return res


def selection_work(r3dir, arm):
    """Per-unit totals over layers and query heads, from per_layer n_candidate_blocks and Hq."""
    rows = load_rows(r3dir, arm)
    w = WORK[arm]
    per32 = dict(w)
    tot = {k: [] for k in w}
    for sid, (p, r) in rows.items():
        blocks = sum(int(pl.get("n_candidate_blocks", 0)) * int(pl["Hq"]) for pl in r["per_layer"])
        scale = 4 if arm.endswith("@b8") else 1        # an 8-row block is a quarter of 32 rows
        for k in w:
            tot[k].append(blocks * (w[k] // scale if scale > 1 else w[k]))
    return dict(per_32_rows_per_head=per32,
                per_unit_total_mean={k: float(np.mean(v)) for k, v in tot.items()} if rows else None,
                note=("counts per 32 prefill rows of a gated region and per query head; cost_pairs includes the "
                      "anchor rows and one summary build per block, not the selections (sorts) and not the "
                      "extra remainder builds / exact-set subtractions of the progressive and 8-row arms"))


def merged_dir(scratch, run, r2dir, r3dir, arms_new):
    d = os.path.join(scratch, run)
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(d, "*.json")):
        os.unlink(f)
    for arm in REFS.values():
        for p in glob.glob(os.path.join(r2dir, f"*.{tag(arm)}.json")):
            os.symlink(os.path.abspath(p), os.path.join(d, os.path.basename(p)))
    for arm in arms_new:
        for p in glob.glob(os.path.join(r3dir, f"*.{tag(arm)}.json")):
            os.symlink(os.path.abspath(p), os.path.join(d, os.path.basename(p)))
    return d


def arm_scores(units):
    by = {}
    for s, r in units.items():
        by.setdefault(r["workload"], []).append(r["score"])
    per = {t: float(np.mean(v)) for t, v in sorted(by.items())}
    return per


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S33"))
    ap.add_argument("--r3-root", default=os.path.join(REPO, "results", "e2e_r3"))
    ap.add_argument("--r2-root", default=os.path.join(REPO, "results", "e2e_r2"))
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--binding", default=os.path.join(REPO, "results", "round1", "S33", "binding.json"))
    ap.add_argument("--arms-extra", nargs="*", default=[])
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    binding = json.load(open(a.binding))
    expect_sha = {k: binding["code_sha256"][k] for k in ("anchor_gate_r3.py", "fd_anchor_run_r3.py",
                                                          "fulldepth.py", "fulldepth_models.py")}
    new_arms = [PRIMARY, SECONDARY["a"], SECONDARY["b"]] + list(a.arms_extra)

    validation, units, work = {}, {}, {}
    for run in RUNS:
        r3dir, r2dir = os.path.join(a.r3_root, run), os.path.join(a.r2_root, run)
        validation[run] = {arm: validate(r3dir, r2dir, arm, run, expect_sha) for arm in new_arms}
        work[run] = {arm: selection_work(r3dir, arm) for arm in new_arms}
        units[run] = {arm: P.load_arm(r3dir, arm) for arm in new_arms}
        for k, arm in REFS.items():
            units[run][arm] = P.load_arm(r2dir, arm)
    json.dump(validation, open(os.path.join(a.out, "validation.json"), "w"), indent=1)

    # ---------------- registered judgments (17a sec. 5.2) ----------------
    prog_vs_exact, prog_vs_a4, sec, niah, ceil = {}, {}, {}, {}, {}
    e5, e4_desc, recov = {}, {}, {}
    for run, lab in RUNS.items():
        U = units[run]
        E4 = P.PRIMARY_TASKS_DEV[run]
        prog_vs_exact[lab] = P.endpoint(U[PRIMARY], U["exact"], E4)
        prog_vs_a4[lab] = P.endpoint(U[PRIMARY], U[REFS["a4"]], E4)
        sec[lab] = {SECONDARY["a"]: P.endpoint(U[SECONDARY["a"]], U["exact"], E4),
                    SECONDARY["b"]: P.endpoint(U[SECONDARY["b"]], U["exact"], E4)}
        niah[lab] = dict(prog=arm_scores(U[PRIMARY])["niah"], a4=arm_scores(U[REFS["a4"]])["niah"],
                         a1=arm_scores(U[REFS["a1"]])["niah"])
        ceil[lab] = P.ceiling_checks(U[PRIMARY], U["exact"], P.CEILING_TASKS_DEV[run])
        # descriptive: E5 and E4 of every arm against exact, a4 and a1
        e5[lab], e4_desc[lab], recov[lab] = {}, {}, {}
        for arm in new_arms + [REFS["a4"], REFS["a1"]]:
            e5[lab][arm] = {"vs_exact": P.endpoint(U[arm], U["exact"], TASKS5)}
            e4_desc[lab][arm] = {"vs_exact": P.endpoint(U[arm], U["exact"], E4)}
            if arm != REFS["a4"]:
                e5[lab][arm]["vs_a4"] = P.endpoint(U[arm], U[REFS["a4"]], TASKS5)
                e4_desc[lab][arm]["vs_a4"] = P.endpoint(U[arm], U[REFS["a4"]], E4)
            if arm != REFS["a1"]:
                e5[lab][arm]["vs_a1"] = P.endpoint(U[arm], U[REFS["a1"]], TASKS5)
                e4_desc[lab][arm]["vs_a1"] = P.endpoint(U[arm], U[REFS["a1"]], E4)
        tot5 = {arm: float(np.mean([arm_scores(U[arm])[t] for t in TASKS5])) for arm in U}
        tot4 = {arm: float(np.mean([arm_scores(U[arm])[t] for t in E4])) for arm in U}
        for arm in new_arms + [REFS["a4"]]:
            recov[lab][arm] = dict(E5=P.recovered_fraction(tot5[arm], tot5[REFS["a1"]], tot5["exact"]),
                                   E4=P.recovered_fraction(tot4[arm], tot4[REFS["a1"]], tot4["exact"]))
    judgment = P.s33_judgment(prog_vs_exact, prog_vs_a4, niah, secondary_vs_exact=sec)
    analysis = dict(step="S33", registered_note="docs/research_notes/17a_e2e_preregistration.md sec. 5.2",
                    analysis_code_sha256={"prereg_analysis.py": sha(P.__file__),
                                          "fd_anchor_pertask.py": sha(T.__file__)},
                    arms=dict(primary=PRIMARY, secondary=SECONDARY, references=REFS, extra=a.arms_extra),
                    primary_endpoint="E4 (tasks: fwe, lb_2wikimqa, lb_hotpotqa, niah; VT excluded as floor task)",
                    s33_judgment=judgment, prog_vs_exact_E4=prog_vs_exact, prog_vs_a4_E4=prog_vs_a4,
                    secondary_vs_exact_E4=sec, niah_accuracy=niah, ceiling_checks_prog_vs_exact=ceil,
                    recovered_fraction=recov, descriptive_E5=e5, descriptive_E4=e4_desc,
                    selection_work=work)
    json.dump(analysis, open(os.path.join(a.out, "s33_analysis.json"), "w"), indent=1)

    # ---------------- S08 tool: per-task stats and pairs ----------------
    pairs = {}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for run in RUNS:
        r3dir, r2dir = os.path.join(a.r3_root, run), os.path.join(a.r2_root, run)
        md = merged_dir(a.scratch, run, r2dir, r3dir, new_arms)
        cmd = [sys.executable, T.__file__, "pertask", "--run-dir", md, "--ref", "exact",
               "--arms", *(new_arms + [REFS["a4"], REFS["a1"]]), "--summary", os.path.join(a.scratch, "none.json"),
               "--json", os.path.join(a.out, f"pertask_stats_{run}.json"),
               "--md", os.path.join(a.out, f"pertask_stats_{run}.md")]
        json.dump([], open(os.path.join(a.scratch, "none.json"), "w"))
        subprocess.run(cmd, check=True, env=env)
        allu = T.load_units(md)
        pairs[run] = {}
        for arm in new_arms:
            for ref in (REFS["a4"], REFS["a1"], "exact"):
                pairs[run][f"{arm} - {ref}"] = T.pair(allu[arm], allu[ref], arm, ref)
    json.dump(pairs, open(os.path.join(a.out, "pairs.json"), "w"), indent=1, default=float)

    # ---------------- summary tables ----------------
    rows = []
    for run, lab in RUNS.items():
        U = units[run]
        E4 = P.PRIMARY_TASKS_DEV[run]
        for arm in ["exact", REFS["a1"], REFS["a4"]] + new_arms:
            sc = arm_scores(U[arm])
            rq = [r["rel_q"] for r in U[arm].values() if r.get("rel_q") is not None]
            cf = [r["cost_frac"] for r in U[arm].values() if r.get("cost_frac") is not None]
            ent = dict(model=lab, run=run, arm=arm, n=len(U[arm]), per_task=sc,
                       E5=float(np.mean([sc[t] for t in TASKS5])), E4=float(np.mean([sc[t] for t in E4])),
                       rel_q_mean=float(np.mean(rq)) if rq else None, rel_q_median=float(np.median(rq)) if rq else None,
                       cost_frac_mean=float(np.mean(cf)) if cf else None)
            if arm != "exact":
                ent["E4_vs_exact"] = P.endpoint(U[arm], U["exact"], E4)
                ent["E5_vs_exact"] = P.endpoint(U[arm], U["exact"], TASKS5)
            rows.append(ent)
    json.dump(dict(rows=rows, judgment=judgment), open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    L = ["# S33 summary (generated by code/round1/S33/analyze_s33.py)", "",
         "Scores on the 0-1 scale (NIAH/VT/FWE accuracy, LongBench F1); E5 = equal-weight mean of 5 tasks, "
         "E4 = without VT (registered primary endpoint). Differences vs exact: paired stratified bootstrap "
         "(seed 20260726, B=2000), 95% CI; lb = one-sided 97.5% lower bound.", "",
         "| model | arm | n | NIAH | VT | FWE | Hotpot | 2Wiki | E5 | E4 | E4 - exact [95% CI] | lb97.5 | rel_q med | cost_frac |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in rows:
        s = e["per_task"]
        d = e.get("E4_vs_exact")
        dd = f"{d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "-"
        lb = f"{d['lb97_5']:+.3f}" if d else "-"
        L.append(f"| {e['model']} | {e['arm']} | {e['n']} | {s['niah']:.3f} | {s['vt']:.3f} | {s['fwe']:.3f} | "
                 f"{s['lb_hotpotqa']:.3f} | {s['lb_2wikimqa']:.3f} | {e['E5']:.3f} | {e['E4']:.3f} | {dd} | {lb} | "
                 f"{(e['rel_q_median'] or 0):.4f} | {(e['cost_frac_mean'] or 0):.4f} |")
    L += ["", "## Registered judgment (prereg_analysis.s33_judgment)", "", "```json",
          json.dumps(judgment, indent=1), "```"]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print(json.dumps(dict(validation={r: {k: v["all_passed"] for k, v in x.items()} for r, x in validation.items()},
                          causal_headline=judgment["causal_arm_is_headline"],
                          primary=judgment["primary_ni_vs_exact_holm"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
