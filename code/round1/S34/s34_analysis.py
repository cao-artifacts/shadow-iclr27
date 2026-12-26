#!/usr/bin/env python3
"""Plan step S34: analysis of the kbar_O-centred remainder arm fixed_mean_1/4_ctr@a4 (17a sec. 5.3).

Decisions only through the registered code/round1/S18/prereg_analysis.py (endpoint, s34_rule); descriptive
pairing through the S08 tool code/anchor/fd_anchor_pertask.py (pair).  Reads

  results/e2e_r3_center/<run>/*.fixed_mean_1-4_ctr_a4.json     the S34 arm (200 per model)
  results/e2e_r2/<run>/                                        archived exact and fixed_mean_1/4@a4
  results/e2e_r3/<run>/                                        S32 drop arms fixed_drop_1/4@a4, fixed_drop_71/256@a4
  results/round1/S34/podcheck_units/regress/<run>/             pod r3 regression (archived arm, 40 smoke inputs)
  results/round1/S34/podcheck_units/sens/<run>/                T-form sensitivity (_ctr_dsum, 40 smoke inputs)

and writes to --out (default results/round1/S34):
  validation.json    counts, validation.passed, .failed files, input_sha256 match, per-unit cost identity with
                     the archived @a4 units and with the S09 closed form, provenance, per-layer center/tail_sum
  s34_stats.json     every comparison (registered endpoint on E4 and E5 + S08 pair description)
  judgment.json      prereg_analysis.s34_rule per model (E4 = registered; E5 = App F variant), pasted verbatim
  regress.json       pod regression against e2e_r2 (S19 (d) criteria, unit by unit)
  sensitivity.json   _ctr_dsum vs _ctr on the 40 smoke inputs (descriptive)
  summary.md         tables for the report (4-anchor row with the three remainder levels drop / kbar / kbar_O)
and results/e2e_r3_center/summary.json (per-arm task scores, total, cost_frac, rel_q, arm - exact E5).

  python3 code/round1/S34/s34_analysis.py [--out DIR] [--summary PATH]
Deterministic (seed 20260726, B = 2000); a rerun is byte-identical.
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S32"))
import fd_anchor_pertask as T  # noqa: E402
import prereg_analysis as P    # noqa: E402
import cost_check as CC        # noqa: E402

S = T.S                        # fd_anchor_stats
RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
MODEL = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
ALL5 = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]
CTR = "fixed_mean_1/4_ctr@a4"
DSUM = "fixed_mean_1/4_ctr_dsum@a4"
A4 = "fixed_mean_1/4@a4"
D14 = "fixed_drop_1/4@a4"
D71 = "fixed_drop_71/256@a4"
EXACT = "exact"
CENTER_ROOT = os.path.join(REPO, "results", "e2e_r3_center")
R2_ROOT = os.path.join(REPO, "results", "e2e_r2")
R3_ROOT = os.path.join(REPO, "results", "e2e_r3")
POD_ROOT = os.path.join(REPO, "results", "round1", "S34", "podcheck_units")


def rel(p):
    return os.path.relpath(p, REPO)


def raw_units(d, arm):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"*.{T.arm_file_tag(arm)}.json"))):
        u = json.load(open(f))
        if u.get("arm") == arm:
            out[u["seq_id"]] = u
    return out


# ------------------------------------------------------------------------------ validation
def validate(run, ctr, a4_raw, ex):
    d = os.path.join(CENTER_ROOT, run)
    tag = T.arm_file_tag(CTR)
    files = sorted(glob.glob(os.path.join(d, f"*.{tag}.json")))
    failed = sorted(glob.glob(os.path.join(d, f"*.{tag}.failed")))
    raw = raw_units(d, CTR)
    passed = sum(int(bool((u.get("validation") or {}).get("passed"))) for u in raw.values())
    sha_ok = sum(1 for s in ctr if s in ex and ctr[s]["input_sha256"] == ex[s]["input_sha256"])
    Hq, nl = CC.model_dims(run)
    cf_equal = pairs_equal = closed_ok = 0
    worst_a4 = worst_closed = 0.0
    prov, hosts, per_layer_cfg = set(), {}, set()
    for s, u in raw.items():
        r = a4_raw[s]
        cf_equal += int(u["cost_frac"] == r["cost_frac"])
        pairs_equal += int(u["cost_pairs"] == r["cost_pairs"] and u["exact_pairs"] == r["exact_pairs"])
        worst_a4 = max(worst_a4, abs(float(u["cost_frac"]) - float(r["cost_frac"])))
        pairs, cf = CC.closed(int(u["N"]), A4)                     # centring is not charged: same ledger as @a4
        dd = abs(cf - float(u["cost_frac"]))
        worst_closed = max(worst_closed, dd)
        closed_ok += int(dd <= CC.TOL)
        src = (u.get("provenance") or {}).get("source_sha256") or {}
        prov.add(tuple(sorted((k, v[:8]) for k, v in src.items())) + (("torch", u["versions"]["torch"]),
                                                                        ("transformers", u["versions"]["transformers"])))
        host = str(u.get("job", "")).split("/")[0]
        hosts[host] = hosts.get(host, 0) + 1
        for pl in u.get("per_layer") or []:
            per_layer_cfg.add((pl.get("gate_version"), pl.get("center"), pl.get("tail_sum"), tuple(pl.get("anchors") or [])))
    mean_ctr = float(np.mean([raw[s]["cost_frac"] for s in sorted(raw)])) if raw else None
    mean_a4 = float(np.mean([a4_raw[s]["cost_frac"] for s in sorted(a4_raw)]))
    bind = json.load(open(os.path.join(REPO, "results", "round1", "S34", "binding.json")))["code_sha256"]
    want = {k: bind[k][:8] for k in ("anchor_gate_r3.py", "fd_anchor_run_r3.py", "fulldepth.py", "fulldepth_models.py")}
    prov_ok = bool(len(prov) == 1 and {k: v for k, v in next(iter(prov)) if k in want} == want)
    ok = bool(len(files) == 200 and passed == 200 and not failed and sha_ok == 200 and set(ctr) == set(ex)
              and cf_equal == 200 and pairs_equal == 200 and closed_ok == 200 and prov_ok
              and per_layer_cfg == {("r3", "remainder", "prefix", (0, 10, 21, 31))})
    return dict(arm=CTR, dir=rel(d), n_json=len(files), n_passed=passed, n_failed_files=len(failed),
                n_input_sha_match_e2e_r2=sha_ok, seq_ids_equal_e2e_r2=bool(set(ctr) == set(ex)),
                cost_frac_identical_to_a4_units=cf_equal, cost_pairs_identical_to_a4_units=pairs_equal,
                max_abs_cost_frac_diff_vs_a4=worst_a4, n_within_1e4_of_closed_form=closed_ok,
                max_abs_cost_frac_diff_vs_closed_form=worst_closed,
                mean_cost_frac=mean_ctr, mean_cost_frac_a4=mean_a4,
                mean_cost_frac_4dp=(f"{mean_ctr:.4f}" if mean_ctr is not None else None), mean_cost_frac_a4_4dp=f"{mean_a4:.4f}",
                provenance=[dict(p) for p in sorted(prov)], provenance_matches_binding=prov_ok, hosts=hosts,
                per_layer_gate_version_center_tail_sum_anchors=sorted(list(map(list, per_layer_cfg))),
                model_dims=dict(Hq=Hq, layers=nl), ok=ok)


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
        per_task = {}
        for t in ALL5:
            ids_t = [s for s in ids if a[s]["workload"] == t]
            if ids_t:
                ma = float(np.mean([a[s]["rel_q"] for s in ids_t]))
                mb = float(np.mean([b[s]["rel_q"] for s in ids_t]))
                per_task[t] = dict(a_mean=ma, b_mean=mb, diff=ma - mb, a_lower=sum(a[s]["rel_q"] < b[s]["rel_q"] for s in ids_t),
                                   n=len(ids_t))
        keep["rel_q_per_task"] = per_task
    return keep


def summarize_arm(u, ex):
    rows = {s: dict(workload=r["workload"], score=r["score"], cost_frac=r["cost_frac"] or 0.0,
                    fallback_frac=0.0, rel_q=r["rel_q"]) for s, r in u.items()}
    sm = S.summarize(rows)
    sm.pop("fallback_frac", None)
    sm.pop("rel_all", None)
    sm["vs_exact_E5"] = S.paired_bootstrap({s: dict(workload=r["workload"], score=r["score"]) for s, r in u.items()},
                                           {s: dict(workload=r["workload"], score=r["score"]) for s, r in ex.items()})
    return sm


# ------------------------------------------------------------------------------ pod checks
def regress_check():
    rows, ok = [], True
    for run in RUNS:
        for p in sorted(glob.glob(os.path.join(POD_ROOT, "regress", run, "*.json"))):
            u = json.load(open(p))
            ref = json.load(open(os.path.join(R2_ROOT, run, os.path.basename(p))))
            pl_u, pl_r = u.get("per_layer") or [], ref.get("per_layer") or []
            eps_eq = [x.get("eps_del") == y.get("eps_del") for x, y in zip(pl_u, pl_r)]
            r = dict(run=run, seq_id=u["seq_id"], arm=u["arm"],
                     input_sha_equal=(u["provenance"]["input_sha256"] == ref["provenance"]["input_sha256"]),
                     gen_ids_equal=(u["gen_ids"] == ref["gen_ids"]), pred_equal=(u.get("pred") == ref.get("pred")),
                     score_equal=(u.get("correct") == ref.get("correct") and u.get("partial") == ref.get("partial")),
                     cost_frac_equal=(u["cost_frac"] == ref["cost_frac"]), cost_pairs_equal=(u["cost_pairs"] == ref["cost_pairs"]),
                     d_rel_question_mean=abs(u["rel_question_mean"] - ref["rel_question_mean"]),
                     eps_del_all_layers_equal=bool(eps_eq and all(eps_eq) and len(pl_u) == len(pl_r)),
                     ref_job=ref.get("job"), job=u.get("job"),
                     validation_passed=bool((u.get("validation") or {}).get("passed")),
                     gate_module=u.get("gate_module"), gate_version=u.get("gate_version"))
            r["passes_S19_d"] = bool(r["input_sha_equal"] and r["cost_frac_equal"] and r["d_rel_question_mean"] <= .002
                                     and r["validation_passed"] and r["gate_version"] == "r3")
            ok = ok and r["passes_S19_d"]
            rows.append(r)
    return dict(arm=A4, runner="fd_anchor_run_r3.py + anchor_gate_r3.py (S73 versions)", n=len(rows),
                all_pass_S19_d=bool(ok and len(rows) == 40),
                gen_ids_equal=sum(r["gen_ids_equal"] for r in rows), pred_equal=sum(r["pred_equal"] for r in rows),
                score_equal=sum(r["score_equal"] for r in rows),
                eps_del_all_layers_equal=sum(r["eps_del_all_layers_equal"] for r in rows),
                max_d_rel_question_mean=max((r["d_rel_question_mean"] for r in rows), default=None),
                criteria="S19 (d): input_sha256 equal, cost_frac identical, |d rel_question_mean| <= .002, validation.passed, r3",
                units=rows)


def sensitivity_check():
    out, rows = {}, []
    for run in RUNS:
        d = os.path.join(POD_ROOT, "sens", run)
        dsum = raw_units(d, DSUM)
        if not dsum:
            continue
        ctr = raw_units(os.path.join(CENTER_ROOT, run), CTR)
        a4 = raw_units(os.path.join(R2_ROOT, run), A4)
        drq, dlayer, n_gen, n_score, n_gen_a4, n_cf = [], [], 0, 0, 0, 0
        for s, u in sorted(dsum.items()):
            c = ctr[s]
            assert u["provenance"]["input_sha256"] == c["provenance"]["input_sha256"], s
            ge = u["gen_ids"] == c["gen_ids"]
            se = (u.get("correct") == c.get("correct") and u.get("partial") == c.get("partial"))
            n_gen += int(ge)
            n_score += int(se)
            n_gen_a4 += int(u["gen_ids"] == a4[s]["gen_ids"])
            n_cf += int(u["cost_frac"] == c["cost_frac"])
            drq.append(u["rel_question_mean"] - c["rel_question_mean"])
            eps_u = np.array([pl["eps_del"] for pl in u["per_layer"]], dtype=float)
            eps_c = np.array([pl["eps_del"] for pl in c["per_layer"]], dtype=float)
            dlayer.append(float(np.max(np.abs(eps_u - eps_c))))
            rows.append(dict(run=run, seq_id=s, workload=u["workload"], gen_ids_equal_ctr=ge, score_equal_ctr=se,
                             gen_ids_equal_a4=u["gen_ids"] == a4[s]["gen_ids"],
                             gen_ids_equal_ctr_vs_a4=c["gen_ids"] == a4[s]["gen_ids"],
                             rel_q_dsum=u["rel_question_mean"], rel_q_ctr=c["rel_question_mean"],
                             rel_q_a4=a4[s]["rel_question_mean"],
                             max_abs_d_eps_del_layer=dlayer[-1],
                             tail_sum=sorted({pl.get("tail_sum") for pl in u["per_layer"]})))
        drq = np.asarray(drq)
        out[run] = dict(n=len(dsum), gen_ids_equal_dsum_vs_ctr=n_gen, score_equal_dsum_vs_ctr=n_score,
                        gen_ids_equal_dsum_vs_a4=n_gen_a4, cost_frac_identical_dsum_vs_ctr=n_cf,
                        rel_q_mean_dsum=float(np.mean([r["rel_q_dsum"] for r in rows if r["run"] == run])),
                        rel_q_mean_ctr=float(np.mean([r["rel_q_ctr"] for r in rows if r["run"] == run])),
                        rel_q_mean_a4=float(np.mean([r["rel_q_a4"] for r in rows if r["run"] == run])),
                        d_rel_q_mean=float(drq.mean()), d_rel_q_max_abs=float(np.max(np.abs(drq))),
                        d_rel_q_rel_max_abs=float(np.max(np.abs(drq) / np.array(
                            [r["rel_q_ctr"] for r in rows if r["run"] == run]))),
                        max_abs_d_eps_del_any_layer=float(max(dlayer)))
    return dict(arm=DSUM, compared_with=CTR,
                note=("descriptive, not registered: the same kbar_O centring with the remainder T, log S0 and mu_out "
                      "by direct masked sums (S73 tail_sum='direct') instead of the r2 prefix form; 40 S19 smoke inputs"),
                per_run=out, units=rows)


# ------------------------------------------------------------------------------ main analysis
def analyse():
    stats, judg, valid, summ = {}, {"E4": {}, "E5": {}}, {}, {}
    for run in RUNS:
        e4 = P.PRIMARY_TASKS_DEV[run]
        ctr = P.load_arm(os.path.join(CENTER_ROOT, run), CTR)
        a4 = P.load_arm(os.path.join(R2_ROOT, run), A4)
        ex = P.load_arm(os.path.join(R2_ROOT, run), EXACT)
        d14 = P.load_arm(os.path.join(R3_ROOT, run), D14)
        d71 = P.load_arm(os.path.join(R3_ROOT, run), D71)
        units = {CTR: ctr, A4: a4, EXACT: ex, D14: d14, D71: d71}
        valid[run] = validate(run, ctr, raw_units(os.path.join(R2_ROOT, run), A4), ex)
        R = dict(sources={CTR: rel(os.path.join(CENTER_ROOT, run)), A4: rel(os.path.join(R2_ROOT, run)),
                          EXACT: rel(os.path.join(R2_ROOT, run)), D14: rel(os.path.join(R3_ROOT, run)),
                          D71: rel(os.path.join(R3_ROOT, run))},
                 E4_tasks=e4, E5_tasks=ALL5, comparisons={})
        C = R["comparisons"]

        def add(name, a_arm, b_arm, role):
            C[name] = dict(a=a_arm, b=b_arm, role=role, **ep_both(units[a_arm], units[b_arm], e4),
                           desc=pair_desc(units[a_arm], units[b_arm], a_arm, b_arm))

        add("center_minus_a4", CTR, A4, "registered (17a 5.3, s34_rule input)")
        add("center_minus_exact", CTR, EXACT, "descriptive (arm - exact)")
        add("a4_minus_exact", A4, EXACT, "reference (archived headline arm - exact)")
        add("center_minus_drop_same_m", CTR, D14, "descriptive (S32 4-anchor row, third remainder level, same m)")
        add("center_minus_drop_same_mac", CTR, D71, "descriptive (S32 4-anchor row, third remainder level, equal MAC of the mean arm)")
        add("a4_minus_drop_same_m", A4, D14, "reproduces S32 same_m_a4")
        add("a4_minus_drop_same_mac", A4, D71, "reproduces S32 primary_same_mac_a4")
        c = C["center_minus_a4"]
        rq = c["desc"]["rel_q"]
        for ep in ("E4", "E5"):
            judg[ep][MODEL[run]] = dict(
                rule=P.s34_rule(c[ep], [rq["lo"], rq["hi"]]),
                inputs=dict(center_minus_a4=dict(diff=c[ep]["diff"], ci95=c[ep]["ci95"], lb97_5=c[ep]["lb97_5"],
                                                 delta=c[ep]["delta"], tasks=c[ep]["tasks"]),
                            rel_q_diff=dict(diff=rq["diff"], ci95=[rq["lo"], rq["hi"]], a_mean=rq["a_mean"],
                                            b_mean=rq["b_mean"], rel_change=rq["rel_change"])))
        summ[run] = {arm: summarize_arm(units[arm], ex) for arm in (EXACT, A4, CTR, D14, D71)}
        stats[run] = R
    judgment = dict(
        registered="E4", function="code/round1/S18/prereg_analysis.py s34_rule(center_vs_a4=endpoint(ctr - a4, E4), "
                                  "relq_ci95=S08 pair() rel_q 95% CI of ctr - a4)",
        rule_text=("Table 2 row (S64) only if the rel_q paired-difference CI upper end < 0 AND the E4 one-sided 97.5% "
                   "lower bound of centred - @a4 > -delta (.05); otherwise App F as a negative result / side evidence; "
                   "never replaces the headline arm; descriptive, outside every correction family (17a 5.3)"),
        per_model=judg["E4"], E5_variant_for_app_F=judg["E5"],
        table2_row=bool(all(v["rule"]["table2_row"] for v in judg["E4"].values())),
        table2_row_per_model={m: v["rule"]["table2_row"] for m, v in judg["E4"].items()})
    return stats, judgment, valid, summ


# ------------------------------------------------------------------------------ rendering
def pts(x):
    return f"{100 * x:+.1f}"


def ci(e):
    return f"{pts(e['diff'])} [{pts(e['ci95'][0])}, {pts(e['ci95'][1])}]"


def render(stats, judg, valid, summ, reg, sens):
    L = ["# S34 tables (generated by code/round1/S34/s34_analysis.py)", "",
         "Points = 100 x score difference. E4 = {fwe, lb_2wikimqa, lb_hotpotqa, niah} (registered primary endpoint); "
         "E5 = five tasks. 95% CI: stratified paired bootstrap (seed 20260726, B = 2000); lb97.5 = one-sided 97.5% "
         "lower bound. same gen = identical generated text. rel_q = mean question-row relative error; rel_q diff = "
         "S08 pair() task-equal-weight paired difference with its 95% CI.", "",
         "## Comparisons", "",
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
    L += ["", "## 4-anchor row at m = N/4: three remainder levels (S32 table + S34)", "",
          "| model | remainder | arm | cost_frac | total (E5) | Δ vs exact E5 [95% CI] | rel_q |", "|---|---|---|---|---|---|---|"]
    lvl = [("drop, same m", D14), ("drop, equal MAC", D71), ("zero-order, k̄ (headline)", A4), ("zero-order, k̄_O (S34)", CTR)]
    for run in RUNS:
        for lab, arm in lvl:
            sm = summ[run][arm]
            v = sm["vs_exact_E5"]
            L.append(f"| {MODEL[run]} | {lab} | {arm} | {sm['cost_frac']:.4f} | {sm['total']:.4f} | "
                     f"{pts(v['diff'])} [{pts(v['lo'])}, {pts(v['hi'])}] | {sm['rel_q']:.4f} |")
    L += ["", "## Per task (E5 tasks): centred − @a4 and centred − exact", "",
          "| model | comparison | " + " | ".join(ALL5) + " |", "|---|---|" + "---|" * len(ALL5)]
    for run in RUNS:
        for name in ("center_minus_a4", "center_minus_exact", "a4_minus_exact"):
            c = stats[run]["comparisons"][name]
            cells = [f"{pts(c['E5']['per_task'][t]['diff'])} [{pts(c['E5']['per_task'][t]['ci95'][0])}, "
                     f"{pts(c['E5']['per_task'][t]['ci95'][1])}]" for t in ALL5]
            L.append(f"| {MODEL[run]} | {c['a']} − {c['b']} | " + " | ".join(cells) + " |")
    L += ["", "## rel_q per task: centred vs @a4", "", "| model | task | centred | @a4 | diff | centred lower on |",
          "|---|---|---|---|---|---|"]
    for run in RUNS:
        for t, r in stats[run]["comparisons"]["center_minus_a4"]["desc"]["rel_q_per_task"].items():
            L.append(f"| {MODEL[run]} | {t} | {r['a_mean']:.4f} | {r['b_mean']:.4f} | {r['diff']:+.4f} | {r['a_lower']}/{r['n']} |")
    L += ["", "## Per-arm summary", "", "| model | arm | n | " + " | ".join(ALL5) + " | total | cost_frac | rel_q |",
          "|---|---|---|" + "---|" * len(ALL5) + "---|---|---|"]
    for run in RUNS:
        for arm, sm in summ[run].items():
            L.append(f"| {MODEL[run]} | {arm} | {sm['n']} | " + " | ".join(f"{sm['per_task'][t]:.3f}" for t in ALL5)
                     + f" | {sm['total']:.4f} | {sm['cost_frac']:.4f} | "
                     + (f"{sm['rel_q']:.4f}" if sm["rel_q"] is not None else "–") + " |")
    L += ["", "## Registered judgment (prereg_analysis.s34_rule)", "", "```json", json.dumps(judg, indent=1, sort_keys=True),
          "```", "", "## Pod regression (archived arm with the r3 runner, 40 smoke inputs)", "", "```json",
          json.dumps({k: v for k, v in reg.items() if k != "units"}, indent=1, sort_keys=True), "```", "",
          "## T-form sensitivity (descriptive)", "", "```json",
          json.dumps({k: v for k, v in sens.items() if k != "units"}, indent=1, sort_keys=True), "```", "",
          "## Validation", "", "```json", json.dumps(valid, indent=1, sort_keys=True), "```", ""]
    return "\n".join(L)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "results", "round1", "S34"))
    ap.add_argument("--summary", default=None, help="default <center-root>/summary.json")
    ap.add_argument("--center-root", default=None, help="default results/e2e_r3_center (tests only)")
    ap.add_argument("--pod-root", default=None, help="default results/round1/S34/podcheck_units (tests only)")
    a = ap.parse_args()
    global CENTER_ROOT, POD_ROOT
    CENTER_ROOT = a.center_root or CENTER_ROOT
    POD_ROOT = a.pod_root or POD_ROOT
    a.summary = a.summary or os.path.join(CENTER_ROOT, "summary.json")
    os.makedirs(a.out, exist_ok=True)
    stats, judg, valid, summ = analyse()
    reg = regress_check()
    sens = sensitivity_check()
    dump(stats, os.path.join(a.out, "s34_stats.json"))
    dump(judg, os.path.join(a.out, "judgment.json"))
    dump(valid, os.path.join(a.out, "validation.json"))
    dump(reg, os.path.join(a.out, "regress.json"))
    dump(sens, os.path.join(a.out, "sensitivity.json"))
    dump(dict(note=("S34 per-arm summary (code/round1/S34/s34_analysis.py): task scores, equal-weight 5-task total, "
                    "mean cost_frac, mean rel_question_mean, arm - exact E5 (fd_anchor_stats.paired_bootstrap); "
                    "the S34 arm is fixed_mean_1/4_ctr@a4, the rest are reference arms"),
              runs=summ), a.summary)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(render(stats, judg, valid, summ, reg, sens))
    print(json.dumps(judg, indent=1, sort_keys=True))
    print(json.dumps({r: valid[r]["ok"] for r in RUNS}), "regress", reg["all_pass_S19_d"], reg["gen_ids_equal"], "/", reg["n"])


if __name__ == "__main__":
    main()
