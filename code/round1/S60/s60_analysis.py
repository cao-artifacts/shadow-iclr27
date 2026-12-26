#!/usr/bin/env python3
"""Plan step S60: analysis of the end-to-end baseline arms (17b sec. 1; binding results/e2e_r3/prereg_binding_S60.json).

Decisions only through the registered code/round1/S18/prereg_analysis.py (endpoint, tost_branch); descriptive pairing
and per-task statistics through the S08 tool code/anchor/fd_anchor_pertask.py (pair, pertask).  Reads

  results/e2e_r3/<run>/*.{quoka_mean_1-4,quoka_drop_1-4,fixed_rk16off_1-4_a4}.json   the S60 arms (200 per model)
  results/e2e_r2/<run>/                             archived exact and fixed_mean_1/4@a4 (reference, 17b 1.2)
  results/e2e_r3/<run>/*.fixed_drop_1-4_a4.json     S32 drop arm at the same m (same selector, no remainder)
  results/round1/S60/podcheck_units/gate/<run>/, regress/<pod label>/<run>/   first-GPU gate and pod regression units
  results/round1/S60/reference_choice.json          17b 1.2 reference choice (written from the regression)

and writes to --out (default results/round1/S60):
  validation.json     counts, validation.passed, .failed files, input_sha256 match, provenance (code sha, prereg sha),
                      per-unit cost_frac vs the S09/S72 closed form and vs the @a4 unit of the same remainder, GPU memory
  s60_stats.json      every comparison (registered endpoint on E4 and E5 + S08 pair description)
  judgment.json       prereg_analysis.tost_branch per model (E4 = registered; E5 variant descriptive), pasted verbatim
  regress.json        pod regression against e2e_r2 (S19 standard, per pod)
  gate.json           first GPU contact of the new arms (peak memory < 70 GB, timing), gate units vs main units
  pertask_stats.json  S08 pertask() of every arm against exact and against fixed_mean_1/4@a4 (per-task CIs, McNemar)
  summary.json        per-arm task scores, E5 total, mean cost_frac, mean rel_q, arm - exact and arm - @a4 (E5)
  summary.md          tables for the report

  python3 code/round1/S60/s60_analysis.py [--out DIR]
Deterministic (seed 20260726, B = 2000); a rerun is byte-identical.
"""
import argparse, glob, hashlib, json, os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S57"))
import fd_anchor_pertask as T  # noqa: E402
import prereg_analysis as P    # noqa: E402
import cost_table as CT        # noqa: E402

S = T.S                        # fd_anchor_stats
RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
MODEL = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
ALL5 = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]
QM, QD, RK = "quoka_mean_1/4", "quoka_drop_1/4", "fixed_rk16off_1/4@a4"
A4, D14, EXACT = "fixed_mean_1/4@a4", "fixed_drop_1/4@a4", "exact"
NEW = (QM, QD, RK)
CLOSED = {QM: "quoka_mean_1/4", QD: "quoka_drop_1/4", RK: "fixed_rk16off_1/4@a4 (= fixed_rk16_1/4@a4)",
          A4: "fixed_mean_1/4@a4", D14: "fixed_drop_1/4@a4"}
SAME_REM = {QM: A4, QD: D14, RK: A4}          # the 4-anchor arm the cost is compared with
R2_ROOT = os.path.join(REPO, "results", "e2e_r2")
R3_ROOT = os.path.join(REPO, "results", "e2e_r3")
OUT_DEFAULT = os.path.join(REPO, "results", "round1", "S60")
POD_ROOT = os.path.join(OUT_DEFAULT, "podcheck_units")
BINDING = "results/e2e_r3/prereg_binding_S60.json"
MEM_LIMIT = 70e9


def rel(p):
    return os.path.relpath(p, REPO)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def raw_units(d, arm):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"*.{T.arm_file_tag(arm)}.json"))):
        u = json.load(open(f))
        if u.get("arm") == arm:
            out[u["seq_id"]] = u
    return out


def src_dir(arm):
    return R2_ROOT if arm in (A4, EXACT) else R3_ROOT


# ------------------------------------------------------------------------------ validation
def expected_prereg():
    reg = json.load(open(os.path.join(REPO, "results/round1/S18/prereg_registration.json")))
    return {reg["notes"]["17a"]["path"]: reg["notes"]["17a"]["sha256"],
            reg["notes"]["17b"]["path"]: reg["notes"]["17b"]["sha256"],
            BINDING: sha(os.path.join(REPO, BINDING))}


def validate(run, arm, ex_raw, ref_raw):
    d = os.path.join(R3_ROOT, run)
    tag = T.arm_file_tag(arm)
    files = sorted(glob.glob(os.path.join(d, f"*.{tag}.json")))
    failed = sorted(glob.glob(os.path.join(d, f"*.{tag}.failed")))
    raw = raw_units(d, arm)
    passed = sum(int(bool((u.get("validation") or {}).get("passed"))) for u in raw.values())
    sha_ok = sum(1 for s, u in raw.items() if s in ex_raw
                 and u["provenance"]["input_sha256"] == ex_raw[s]["provenance"]["input_sha256"])
    want_pre = expected_prereg()
    bind = json.load(open(os.path.join(REPO, BINDING)))["code_sha256"]
    want_src = {k: bind[k] for k in ("anchor_gate_r3b.py", "fd_anchor_run_r3b.py", "fulldepth.py", "fulldepth_models.py")}
    pre_ok = src_ok = closed_ok = within_1pct = 0
    worst_closed = worst_rel_ref = 0.0
    rel_ref = []
    hosts, caus, peak, t_total, gate_mod, gver = {}, {}, [], [], set(), set()
    cache = {}
    for s, u in raw.items():
        pre_ok += int((u["provenance"].get("prereg") or {}) == want_pre)
        src_ok += int((u["provenance"].get("source_sha256") or {}) == want_src)
        n = int(u["N"])
        if n not in cache:
            cache[n] = CT.prefill(CLOSED[arm], n, "pairs")
        dd = abs(cache[n] - float(u["cost_frac"]))
        worst_closed = max(worst_closed, dd)
        closed_ok += int(dd <= 1e-12)
        r = ref_raw[s]
        rr = float(u["cost_frac"]) / float(r["cost_frac"]) - 1.0
        rel_ref.append(rr)
        worst_rel_ref = max(worst_rel_ref, abs(rr))
        within_1pct += int(abs(rr) <= 0.01)
        host = str(u.get("job", "")).split("/")[0]
        hosts[host] = hosts.get(host, 0) + 1
        caus[u.get("causality")] = caus.get(u.get("causality"), 0) + 1
        peak.append(int((u.get("gpu_memory") or {}).get("peak_allocated_bytes", 0)))
        t_total.append(float((u.get("timing") or {}).get("total_s", float("nan"))))
        gate_mod.add(u.get("gate_module"))
        gver.add(u.get("gate_version"))
    mean_cf = float(np.mean([raw[s]["cost_frac"] for s in sorted(raw)])) if raw else None
    mean_ref = float(np.mean([ref_raw[s]["cost_frac"] for s in sorted(raw)])) if raw else None
    ok = bool(len(files) == 200 and passed == 200 and not failed and sha_ok == 200 and set(raw) == set(ex_raw)
              and pre_ok == 200 and src_ok == 200 and closed_ok == 200
              and (within_1pct == 200 or arm == RK)          # the <= 1% cost match is required of the QuoKA arms only
              and max(peak) < MEM_LIMIT)
    return dict(arm=arm, dir=rel(d), n_json=len(files), n_passed=passed, n_failed_files=len(failed),
                n_input_sha_match_e2e_r2=sha_ok, seq_ids_equal_e2e_r2=bool(set(raw) == set(ex_raw)),
                n_prereg_sha_as_registered=pre_ok, prereg_expected=want_pre,
                n_source_sha_as_bound=src_ok, source_expected={k: v[:12] for k, v in want_src.items()},
                n_cost_frac_equal_closed_form=closed_ok, max_abs_cost_frac_diff_vs_closed_form=worst_closed,
                cost_ref_arm=SAME_REM[arm], n_cost_within_1pct_of_ref_unit=within_1pct,
                cost_1pct_rule=("required (17b 1.1)" if arm != RK else
                                "not required (descriptive ResKV-style arm; prefix refit of early blocks costs more on "
                                "short inputs, S57 sec. 4.1)"),
                cost_rel_diff_vs_ref_unit=dict(min=float(min(rel_ref)), max=float(max(rel_ref)),
                                               mean=float(np.mean(rel_ref))),
                max_abs_rel_cost_diff_vs_ref_unit=worst_rel_ref,
                mean_cost_frac=mean_cf, mean_cost_frac_ref=mean_ref,
                causality=caus, hosts=hosts, gate_module=sorted(map(str, gate_mod)), gate_version=sorted(map(str, gver)),
                gpu_peak_allocated_GB=dict(max=max(peak) / 1e9, median=float(np.median(peak)) / 1e9),
                timing_total_s=dict(mean=float(np.nanmean(t_total)), median=float(np.nanmedian(t_total)),
                                    max=float(np.nanmax(t_total)), sum_h=float(np.nansum(t_total)) / 3600),
                ok=ok)


# ------------------------------------------------------------------------------ comparisons
def ep_both(a, b, e4):
    return dict(E4=P.endpoint(a, b, e4), E5=P.endpoint(a, b, ALL5))


def pair_desc(a, b, la, lb):
    p = T.pair(a, b, la, lb)
    keep = {k: p[k] for k in ("same_gen_text", "same_gen_text_count", "same_gen_text_per_task", "n",
                              "cost_frac_a", "cost_frac_b", "rel_q")}
    keep["s08_total"] = p["total"]
    keep["s08_per_task"] = p["per_task"]
    if keep["rel_q"] is not None:
        ids = sorted(a)
        keep["rel_q_per_input"] = dict(a_lower=sum(a[s]["rel_q"] < b[s]["rel_q"] for s in ids),
                                       a_higher=sum(a[s]["rel_q"] > b[s]["rel_q"] for s in ids),
                                       equal=sum(a[s]["rel_q"] == b[s]["rel_q"] for s in ids), n=len(ids))
        keep["rel_q"]["rel_change"] = float(keep["rel_q"]["a_mean"] / keep["rel_q"]["b_mean"] - 1.0)
    return keep


def summarize_arm(u, ex, a4):
    rows = {s: dict(workload=r["workload"], score=r["score"], cost_frac=r["cost_frac"] or 0.0,
                    fallback_frac=0.0, rel_q=r["rel_q"]) for s, r in u.items()}
    sm = S.summarize(rows)
    sm.pop("fallback_frac", None)
    sm.pop("rel_all", None)
    strip = lambda x: {s: dict(workload=r["workload"], score=r["score"]) for s, r in x.items()}
    sm["vs_exact_E5"] = S.paired_bootstrap(strip(u), strip(ex))
    sm["vs_a4_E5"] = S.paired_bootstrap(strip(u), strip(a4)) if u is not a4 else None
    return sm


COMPARISONS = [   # name, a, b, role
    ("a4_minus_quoka_mean", A4, QM, "registered primary (17b 1.3): ours - QuoKA-style, TOST delta=.05"),
    ("quoka_mean_minus_exact", QM, EXACT, "descriptive (arm - exact)"),
    ("quoka_drop_minus_exact", QD, EXACT, "descriptive (arm - exact)"),
    ("rk16off_minus_exact", RK, EXACT, "descriptive (arm - exact)"),
    ("a4_minus_exact", A4, EXACT, "reference (archived headline arm - exact)"),
    ("drop_a4_minus_exact", D14, EXACT, "reference (S32 same-m drop arm - exact)"),
    ("quoka_mean_minus_a4", QM, A4, "descriptive (arm - fixed_mean_1/4@a4) = - primary"),
    ("quoka_drop_minus_a4", QD, A4, "descriptive (arm - fixed_mean_1/4@a4)"),
    ("rk16off_minus_a4", RK, A4, "descriptive (ResKV-style remainder - zero-order remainder, same @a4 selector)"),
    ("quoka_drop_minus_drop_a4", QD, D14, "descriptive (selector contrast without remainder, S32 units)"),
    ("quoka_mean_minus_quoka_drop", QM, QD, "descriptive (remainder effect under the QuoKA-style selector)"),
    ("a4_minus_drop_a4", A4, D14, "reference (remainder effect under @a4 = S32 same_m_a4)"),
    ("rk16off_minus_drop_a4", RK, D14, "descriptive (ResKV-style remainder - drop, same @a4 selector)"),
]


def load_all(run):
    return {arm: P.load_arm(os.path.join(src_dir(arm), run), arm) for arm in (EXACT, A4, D14, QM, QD, RK)}


def analyse(ref_choice):
    if ref_choice.get("reference") != "e2e_r2":
        raise SystemExit("reference_choice.json does not select e2e_r2; the r3b rerun path is not implemented here")
    stats, judg, valid, summ = {}, {"E4": {}, "E5": {}}, {}, {}
    for run in RUNS:
        e4 = P.PRIMARY_TASKS_DEV[run]
        units = load_all(run)
        ex_raw = raw_units(os.path.join(R2_ROOT, run), EXACT)
        valid[run] = {arm: validate(run, arm, ex_raw, raw_units(os.path.join(src_dir(SAME_REM[arm]), run), SAME_REM[arm]))
                      for arm in NEW}
        R = dict(sources={arm: rel(os.path.join(src_dir(arm), run)) for arm in units},
                 E4_tasks=e4, E5_tasks=ALL5, comparisons={})
        for name, a_arm, b_arm, role in COMPARISONS:
            R["comparisons"][name] = dict(a=a_arm, b=b_arm, role=role, **ep_both(units[a_arm], units[b_arm], e4),
                                          desc=pair_desc(units[a_arm], units[b_arm], a_arm, b_arm))
        c = R["comparisons"]["a4_minus_quoka_mean"]
        for ep in ("E4", "E5"):
            judg[ep][MODEL[run]] = dict(
                tost_branch=P.tost_branch(c[ep]),
                inputs=dict(diff=c[ep]["diff"], ci95=c[ep]["ci95"], ci90=c[ep]["ci90"], lb97_5=c[ep]["lb97_5"],
                            delta=c[ep]["delta"], tasks=c[ep]["tasks"], n_per_task=c[ep]["n_per_task"]),
                remainder_effect_y=dict(
                    quoka=dict(diff=R["comparisons"]["quoka_mean_minus_quoka_drop"][ep]["diff"],
                               ci95=R["comparisons"]["quoka_mean_minus_quoka_drop"][ep]["ci95"]),
                    a4=dict(diff=R["comparisons"]["a4_minus_drop_a4"][ep]["diff"],
                            ci95=R["comparisons"]["a4_minus_drop_a4"][ep]["ci95"])))
        summ[run] = {arm: summarize_arm(units[arm], units[EXACT], units[A4]) for arm in (EXACT, A4, D14, QM, QD, RK)}
        stats[run] = R
    judgment = dict(
        registered="E4", function=("code/round1/S18/prereg_analysis.py tost_branch(endpoint(fixed_mean_1/4@a4 - "
                                   "quoka_mean_1/4, E4 = PRIMARY_TASKS_DEV, delta=.05))"),
        rule_text=("17b 1.3: (c) ours better if the 95% CI lower end > 0; (d) baseline better if the 95% CI upper end "
                   "< 0; (a) equivalent if TOST holds (90% CI within (-delta, +delta)) and neither (c) nor (d); "
                   "(b) inconclusive otherwise.  Each model on its own, no cross-model correction.  'on par' / "
                   "'matches' only when TOST holds."),
        per_model=judg["E4"], E5_variant_descriptive=judg["E5"],
        branch_per_model={m: v["tost_branch"]["branch"] for m, v in judg["E4"].items()})
    return stats, judgment, valid, summ


# ------------------------------------------------------------------------------ pod checks
def regress_check():
    rows = []
    for run in RUNS:
        for p in sorted(glob.glob(os.path.join(POD_ROOT, "regress", "*", run, "*.json"))):
            u = json.load(open(p))
            ref = json.load(open(os.path.join(R2_ROOT, run, os.path.basename(p))))
            pl_u, pl_r = u.get("per_layer") or [], ref.get("per_layer") or []
            eps_eq = [x.get("eps_del") == y.get("eps_del") for x, y in zip(pl_u, pl_r)]
            r = dict(run=run, seq_id=u["seq_id"], arm=u["arm"], host=str(u.get("job", "")).split("/")[0],
                     pod_label=os.path.basename(os.path.dirname(os.path.dirname(p))),
                     input_sha_equal=(u["provenance"]["input_sha256"] == ref["provenance"]["input_sha256"]),
                     gen_ids_equal=(u["gen_ids"] == ref["gen_ids"]), pred_equal=(u.get("pred") == ref.get("pred")),
                     score_equal=(u.get("correct") == ref.get("correct") and u.get("partial") == ref.get("partial")),
                     cost_frac_equal=(u["cost_frac"] == ref["cost_frac"]), cost_pairs_equal=(u["cost_pairs"] == ref["cost_pairs"]),
                     d_rel_question_mean=abs(u["rel_question_mean"] - ref["rel_question_mean"]),
                     eps_del_all_layers_equal=bool(eps_eq and all(eps_eq) and len(pl_u) == len(pl_r)),
                     validation_passed=bool((u.get("validation") or {}).get("passed")),
                     gate_module=u.get("gate_module"), gate_version=u.get("gate_version"))
            r["passes_unit"] = bool(r["input_sha_equal"] and r["cost_frac_equal"] and r["d_rel_question_mean"] <= .002
                                    and r["validation_passed"] and r["gate_module"] == "anchor_gate_r3b")
            rows.append(r)
    per_pod = {}
    for r in rows:
        k = r["host"]
        e = per_pod.setdefault(k, dict(n=0, per_run={}, units_pass=0, gen_ids_equal=0))
        e["n"] += 1
        e["units_pass"] += int(r["passes_unit"])
        e["gen_ids_equal"] += int(r["gen_ids_equal"])
        pr = e["per_run"].setdefault(r["run"], dict(n=0, pred_equal=0))
        pr["n"] += 1
        pr["pred_equal"] += int(r["pred_equal"])
    for k, e in per_pod.items():
        # S19 standard per pod: every unit passes, and >= 19/20 identical pred per model (each pod runs all 20)
        e["pred_ok"] = all(pr["n"] == 20 and pr["pred_equal"] >= 19 for pr in e["per_run"].values())
        e["passes"] = bool(e["units_pass"] == e["n"] and e["pred_ok"])
    return dict(arm=A4, runner="fd_anchor_run_r3b.py + anchor_gate_r3b.py (S57)", n=len(rows),
                all_pass=bool(rows and all(e["passes"] for e in per_pod.values())),
                per_pod=per_pod,
                gen_ids_equal=sum(r["gen_ids_equal"] for r in rows), pred_equal=sum(r["pred_equal"] for r in rows),
                score_equal=sum(r["score_equal"] for r in rows),
                eps_del_all_layers_equal=sum(r["eps_del_all_layers_equal"] for r in rows),
                max_d_rel_question_mean=max((r["d_rel_question_mean"] for r in rows), default=None),
                criteria=("17b 1.2 / S19: per unit input_sha256 equal, cost_frac identical, |d rel_question_mean| <= .002, "
                          "validation.passed, gate anchor_gate_r3b; per pod and model >= 19/20 identical pred"),
                units=rows)


def gate_check():
    rows = []
    for run in RUNS:
        for p in sorted(glob.glob(os.path.join(POD_ROOT, "gate", run, "*.json"))):
            u = json.load(open(p))
            main = os.path.join(R3_ROOT, run, os.path.basename(p))
            m = json.load(open(main)) if os.path.exists(main) else None
            rows.append(dict(run=run, seq_id=u["seq_id"], arm=u["arm"], N=u["N"], host=str(u.get("job", "")).split("/")[0],
                             peak_allocated_GB=u["gpu_memory"]["peak_allocated_bytes"] / 1e9,
                             peak_reserved_GB=u["gpu_memory"]["peak_reserved_bytes"] / 1e9,
                             timing_total_s=u["timing"]["total_s"], validation_passed=bool(u["validation"]["passed"]),
                             cost_frac=u["cost_frac"], causality=u.get("causality"),
                             main_host=(str(m.get("job", "")).split("/")[0] if m else None),
                             gen_ids_equal_main=(u["gen_ids"] == m["gen_ids"]) if m else None,
                             rel_q_equal_main=(u["rel_question_mean"] == m["rel_question_mean"]) if m else None))
    return dict(rule="S57 hand-off: every new arm on 2 inputs of 16K tokens per model; peak_allocated < 70 GB",
                n=len(rows), all_below_70GB=bool(rows and all(r["peak_allocated_GB"] < 70 for r in rows)),
                all_passed=bool(rows and all(r["validation_passed"] for r in rows)),
                max_peak_allocated_GB=max((r["peak_allocated_GB"] for r in rows), default=None),
                gen_ids_equal_main=sum(bool(r["gen_ids_equal_main"]) for r in rows),
                rel_q_equal_main=sum(bool(r["rel_q_equal_main"]) for r in rows), units=rows)


def pertask_all():
    """S08 pertask() on a symlink view per model (exact, @a4 from e2e_r2; drop@a4 from S32; the S60 arms)."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for run in RUNS:
            v = os.path.join(tmp, run)
            os.makedirs(v)
            for arm in (EXACT, A4, D14, QM, QD, RK):
                for f in sorted(glob.glob(os.path.join(src_dir(arm), run, f"*.{T.arm_file_tag(arm)}.json"))):
                    os.symlink(f, os.path.join(v, os.path.basename(f)))
            r_ex = T.pertask(v, ref=EXACT, arms=[QM, QD, RK, A4, D14])
            r_a4 = T.pertask(v, ref=A4, arms=[QM, QD, RK])
            r_ex["run"] = r_a4["run"] = run
            out[run] = dict(ref_exact=r_ex, ref_a4=r_a4)
    return out


# ------------------------------------------------------------------------------ rendering
def pts(x):
    return f"{100 * x:+.1f}"


def ci(e):
    return f"{pts(e['diff'])} [{pts(e['ci95'][0])}, {pts(e['ci95'][1])}]"


def render(stats, judg, valid, summ, reg, gate):
    L = ["# S60 tables (generated by code/round1/S60/s60_analysis.py)", "",
         "Points = 100 x score difference. E4 = {fwe, lb_2wikimqa, lb_hotpotqa, niah} (registered primary endpoint); "
         "E5 = five tasks. 95% CI: stratified paired bootstrap (seed 20260726, B = 2000); lb97.5 = one-sided 97.5% "
         "lower bound; 90% CI for TOST. same gen = identical generated text. rel_q = mean question-row relative error; "
         "rel_q diff = S08 pair() task-equal-weight paired difference with its 95% CI.", "",
         "## Registered primary comparison (17b 1.3): fixed_mean_1/4@a4 − quoka_mean_1/4, E4, δ = 5 points", "",
         "| model | Δ E4 [95% CI] | 90% CI | branch | TOST | Δ E5 [95% CI] (descr.) |", "|---|---|---|---|---|---|"]
    for run in RUNS:
        m = MODEL[run]
        j, j5 = judg["per_model"][m], judg["E5_variant_descriptive"][m]
        L.append(f"| {m} | {pts(j['inputs']['diff'])} [{pts(j['inputs']['ci95'][0])}, {pts(j['inputs']['ci95'][1])}] | "
                 f"[{pts(j['inputs']['ci90'][0])}, {pts(j['inputs']['ci90'][1])}] | {j['tost_branch']['branch']} | "
                 f"{j['tost_branch']['tost_equivalent']} | {pts(j5['inputs']['diff'])} [{pts(j5['inputs']['ci95'][0])}, "
                 f"{pts(j5['inputs']['ci95'][1])}] |")
    L += ["", "## Comparisons", "",
          "| model | comparison | role | E4 [95% CI] | E4 lb97.5 | E5 [95% CI] | same gen | rel_q a / b | rel_q diff [95% CI] | a lower on |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for run in RUNS:
        for name, c in stats[run]["comparisons"].items():
            d = c["desc"]
            rq = d["rel_q"]
            rqs = (f"{rq['a_mean']:.4f} / {rq['b_mean']:.4f} | {rq['diff']:+.4f} [{rq['lo']:+.4f}, {rq['hi']:+.4f}] | "
                   f"{d['rel_q_per_input']['a_lower']}/{d['n']}" if rq else "– | – | –")
            L.append(f"| {MODEL[run]} | {c['a']} − {c['b']} | {c['role']} | {ci(c['E4'])} | {pts(c['E4']['lb97_5'])} | "
                     f"{ci(c['E5'])} | {d['same_gen_text_count']}/{d['n']} | {rqs} |")
    L += ["", "## Per-arm summary (E5 total = five-task equal-weight mean; Δ columns E5, fd_anchor_stats.paired_bootstrap)", "",
          "| model | arm | n | " + " | ".join(ALL5) + " | total | Δ vs exact [95% CI] | Δ vs @a4 [95% CI] | cost_frac | rel_q |",
          "|---|---|---|" + "---|" * len(ALL5) + "---|---|---|---|---|"]
    for run in RUNS:
        for arm, sm in summ[run].items():
            v, w = sm["vs_exact_E5"], sm["vs_a4_E5"]
            vx = f"{pts(v['diff'])} [{pts(v['lo'])}, {pts(v['hi'])}]" if arm != EXACT else "–"
            wx = f"{pts(w['diff'])} [{pts(w['lo'])}, {pts(w['hi'])}]" if (w and arm != A4) else "–"
            L.append(f"| {MODEL[run]} | {arm} | {sm['n']} | " + " | ".join(f"{sm['per_task'][t]:.3f}" for t in ALL5)
                     + f" | {sm['total']:.4f} | {vx} | {wx} | {sm['cost_frac']:.4f} | "
                     + (f"{sm['rel_q']:.4f}" if sm["rel_q"] is not None else "–") + " |")
    L += ["", "## Per task (E5 tasks, registered endpoint per-task CIs)", "",
          "| model | comparison | " + " | ".join(ALL5) + " |", "|---|---|" + "---|" * len(ALL5)]
    for run in RUNS:
        for name in ("a4_minus_quoka_mean", "quoka_mean_minus_exact", "quoka_drop_minus_exact", "rk16off_minus_exact",
                     "a4_minus_exact", "rk16off_minus_a4", "quoka_drop_minus_drop_a4", "quoka_mean_minus_quoka_drop"):
            c = stats[run]["comparisons"][name]
            cells = [f"{pts(c['E5']['per_task'][t]['diff'])} [{pts(c['E5']['per_task'][t]['ci95'][0])}, "
                     f"{pts(c['E5']['per_task'][t]['ci95'][1])}]" for t in ALL5]
            L.append(f"| {MODEL[run]} | {c['a']} − {c['b']} | " + " | ".join(cells) + " |")
    L += ["", "## Registered judgment (prereg_analysis.tost_branch)", "", "```json", json.dumps(judg, indent=1, sort_keys=True),
          "```", "", "## Pod regression (archived arm with the r3b runner, 40 smoke inputs per pod)", "", "```json",
          json.dumps({k: v for k, v in reg.items() if k != "units"}, indent=1, sort_keys=True), "```", "",
          "## First GPU gate (S57 hand-off)", "", "```json",
          json.dumps({k: v for k, v in gate.items() if k != "units"}, indent=1, sort_keys=True), "```", "",
          "## Validation", "", "```json", json.dumps(valid, indent=1, sort_keys=True), "```", ""]
    return "\n".join(L)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--pod-root", default=None, help="default results/round1/S60/podcheck_units")
    ap.add_argument("--runs", default="fd_llama3b_16k,fd_qwen8b_16k", help="subset of runs (tests only)")
    a = ap.parse_args()
    global POD_ROOT, RUNS
    POD_ROOT = a.pod_root or POD_ROOT
    RUNS = tuple(a.runs.split(","))
    os.makedirs(a.out, exist_ok=True)
    ref_choice = json.load(open(os.path.join(OUT_DEFAULT, "reference_choice.json")))
    stats, judg, valid, summ = analyse(ref_choice)
    reg = regress_check()
    gate = gate_check()
    pt = pertask_all()
    dump(stats, os.path.join(a.out, "s60_stats.json"))
    dump(judg, os.path.join(a.out, "judgment.json"))
    dump(valid, os.path.join(a.out, "validation.json"))
    dump(reg, os.path.join(a.out, "regress.json"))
    dump(gate, os.path.join(a.out, "gate.json"))
    dump(pt, os.path.join(a.out, "pertask_stats.json"))
    dump(dict(note=("S60 per-arm summary (code/round1/S60/s60_analysis.py): task scores, equal-weight 5-task total, "
                    "mean cost_frac (key-pair ledger of S09/S72, as reported by the gate), mean rel_question_mean, "
                    "arm - exact and arm - fixed_mean_1/4@a4 on E5 (fd_anchor_stats.paired_bootstrap).  S60 arms: "
                    "quoka_mean_1/4, quoka_drop_1/4 (registered), fixed_rk16off_1/4@a4 (descriptive); exact and "
                    "fixed_mean_1/4@a4 from results/e2e_r2, fixed_drop_1/4@a4 from S32 (results/e2e_r3)"),
              reference=ref_choice.get("reference"), runs=summ), os.path.join(a.out, "summary.json"))
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(render(stats, judg, valid, summ, reg, gate))
    print(json.dumps(judg["branch_per_model"], indent=1))
    print(json.dumps({r: {arm: v["ok"] for arm, v in valid[r].items()} for r in RUNS}), "regress", reg["all_pass"],
          reg["gen_ids_equal"], "/", reg["n"], "gate<70GB", gate["all_below_70GB"])


if __name__ == "__main__":
    main()
