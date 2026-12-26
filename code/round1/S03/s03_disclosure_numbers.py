"""S03: numbers behind the disclosure decision (decisions_round1.md section 2).

Read-only recomputation from archived files; writes only under --out.

  A. e2e_r2: the 8 arms of each model, re-derived from the unit JSONs with
     fd_anchor_stats (load_results/build_table) and checked field by field against
     the archived summary.json.
  B. same-m remainder-vs-drop pairs (arm a - arm b, per-input pairing on seq_id,
     task-equal weights, 2000 resamples of inputs within task, seed 20260726, tasks
     visited in sorted order, i.e. exactly fd_anchor_stats.paired_bootstrap with arm b
     in the role of the reference):
       e2e_r2      fixed_mean_1/8@a4  - fixed_drop_1/8@a4
       e2e_round1  fixed_mean_1/128   - fixed_drop_1/128
       e2e_round1  fixed_mean_1/32    - fixed_drop_1/32
     plus per-task deltas, one-sided 95% lower/upper bounds, share of identical
     generations, input_sha256 alignment and the anchor_gate.py sha of each arm.
     Cross-run check of the two exact arms (gen_text and score).
  C. tail-mass arms: fallback fraction as in summary.json (all blocks, including the
     blocks that every arm computes densely) and over gateable blocks only.
  D. preregistered predictions P1-P4 of research note 15, evaluated per task.
  E. holdout #7: the all_cheap ridge budget predictor of b4_aggregate.py used as a
     smallest-budget rule (fit on b4_dev2 seqs 0-3, evaluated on b4_test seqs 4-7),
     with attainment split into dense-fallback and non-dense windows.

S08's fd_anchor_pertask.py (not yet available when S03 ran) is the authoritative
source for the paired intervals; section B reproduces its specified method and its
preview values (S08 acceptance (e)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import fd_anchor_stats as fs  # noqa: E402
import b4_aggregate as b4  # noqa: E402

MODELS = {"llama": "fd_llama3b_16k", "qwen": "fd_qwen8b_16k"}
R2 = os.path.join(REPO, "results", "e2e_r2")
R1 = os.path.join(REPO, "results", "context", "e2e_round1")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_units(run_dir):
    """arm -> seq_id -> raw unit dict (only light fields kept)."""
    out = {}
    for name in sorted(os.listdir(run_dir)):
        if not name.endswith(".json") or name.startswith(("summary", "partial")):
            continue
        with open(os.path.join(run_dir, name), encoding="utf-8") as f:
            row = json.load(f)
        if "arm" not in row or "workload" not in row:
            continue
        light = {k: row.get(k) for k in ("seq_id", "workload", "arm", "correct", "partial", "gen_text",
                                          "cost_frac", "fallback_frac", "rel_question_mean", "N")}
        light["score"] = fs.metric(row)
        light["input_sha256"] = row["provenance"]["input_sha256"]
        light["anchor_gate_sha"] = row["provenance"]["source_sha256"]["anchor_gate.py"]
        light["fd_anchor_run_sha"] = row["provenance"]["source_sha256"]["fd_anchor_run.py"]
        pl = row.get("per_layer") or []
        dense = sum(p["frac_hist"]["dense"] for p in pl)
        forced = sum(p["forced_dense_blocks"] for p in pl)
        allb = sum(sum(p["frac_hist"].values()) for p in pl)
        light["blocks_all"] = allb
        light["blocks_dense"] = dense
        light["blocks_forced"] = forced
        light["frac_hist_total"] = {}
        for p in pl:
            for k, v in p["frac_hist"].items():
                light["frac_hist_total"][k] = light["frac_hist_total"].get(k, 0) + v
        out.setdefault(row["arm"], {})[row["seq_id"]] = light
    return out


def paired(a_rows, b_rows, b=fs.B_BOOT, seed=fs.BOOT_SEED):
    """fd_anchor_stats.paired_bootstrap (a - b) plus one-sided bounds and per-task deltas.

    RNG order is identical to fd_anchor_stats.paired_bootstrap: tasks sorted, one
    rng.integers(0, n, (b, n)) call per task.
    """
    a_t, b_t = fs.by_task(a_rows), fs.by_task(b_rows)
    tasks = sorted(set(a_t) & set(b_t))
    rng = np.random.default_rng(seed)
    diffs, boots, per_task = [], [], {}
    for task in tasks:
        ids = sorted(set(a_t[task]) & set(b_t[task]))
        d = np.array([a_t[task][i] - b_t[task][i] for i in ids], dtype=float)
        diffs.append(d.mean())
        idx = rng.integers(0, len(d), size=(b, len(d)))
        bt = d[idx].mean(axis=1)
        boots.append(bt)
        per_task[task] = dict(a=float(np.mean([a_t[task][i] for i in ids])),
                              b=float(np.mean([b_t[task][i] for i in ids])),
                              diff=float(d.mean()),
                              lo_unadj=float(np.percentile(bt, 2.5)), hi_unadj=float(np.percentile(bt, 97.5)),
                              n=len(ids), n_better=int((d > 0).sum()), n_worse=int((d < 0).sum()),
                              n_tied=int((d == 0).sum()))
    tb = np.mean(np.stack(boots), axis=0)
    lo, hi = np.percentile(tb, [2.5, 97.5])
    lo1, hi1 = np.percentile(tb, [5.0, 95.0])
    ref = fs.paired_bootstrap(a_rows, b_rows)
    assert abs(ref["diff"] - float(np.mean(diffs))) < 1e-15 and abs(ref["lo"] - lo) < 1e-15 and abs(ref["hi"] - hi) < 1e-15
    return dict(diff=float(np.mean(diffs)), lo=float(lo), hi=float(hi), lower95_one_sided=float(lo1),
                upper95_one_sided=float(hi1), n_pairs=ref["n_pairs"], per_task=per_task)


def score_rows(units):
    return {s: dict(workload=u["workload"], score=u["score"]) for s, u in units.items()}


def pair_block(units_a, units_b, label):
    ids = sorted(set(units_a) & set(units_b))
    sha_ok = all(units_a[i]["input_sha256"] == units_b[i]["input_sha256"] for i in ids)
    if not sha_ok:
        raise SystemExit(f"{label}: input_sha256 differs between arms")
    res = paired(score_rows(units_a), score_rows(units_b))
    same_text = float(np.mean([units_a[i]["gen_text"] == units_b[i]["gen_text"] for i in ids]))
    res.update(label=label, n_inputs=len(ids), identical_gen_text_share=same_text,
               input_sha256_aligned=sha_ok,
               input_sha256=sorted({units_a[i]["input_sha256"] for i in ids}),
               cost_a=float(np.mean([units_a[i]["cost_frac"] for i in ids])),
               cost_b=float(np.mean([units_b[i]["cost_frac"] for i in ids])),
               anchor_gate_sha_a=sorted({units_a[i]["anchor_gate_sha"][:8] for i in ids}),
               anchor_gate_sha_b=sorted({units_b[i]["anchor_gate_sha"][:8] for i in ids}))
    rq_a = [units_a[i]["rel_question_mean"] for i in ids]
    rq_b = [units_b[i]["rel_question_mean"] for i in ids]
    if all(x is not None for x in rq_a + rq_b):
        res["rel_q_a"] = float(np.mean(rq_a))
        res["rel_q_b"] = float(np.mean(rq_b))
        res["rel_q_paired_mean_diff"] = float(np.mean(np.array(rq_a) - np.array(rq_b)))
        res["rel_q_share_inputs_a_lower"] = float(np.mean(np.array(rq_a) < np.array(rq_b)))
    else:
        res["rel_q_a"] = res["rel_q_b"] = None
    return res


def section_a(out):
    """Re-derive summary.json rows (without the oracle rows) and compare."""
    rows = {}
    for m, run in MODELS.items():
        data, meta = fs.load_results(os.path.join(R2, run))
        table = fs.build_table(data, meta)
        with open(os.path.join(R2, run, "summary.json"), encoding="utf-8") as f:
            arch = {r["arm"]: r for r in json.load(f)}
        checks = {}
        for r in table:
            a = arch[r["arm"]]
            fields = ["total", "cost_frac", "fallback_frac", "rel_all", "rel_q", "diff", "lo", "hi"]
            checks[r["arm"]] = all((r.get(k) == a.get(k)) for k in fields) and r["per_task"] == a["per_task"]
        rows[m] = dict(arms=[dict(arm=r["arm"], total=r["total"], per_task=r["per_task"], cost_frac=r["cost_frac"],
                                  fallback_frac=r["fallback_frac"], rel_all=r["rel_all"], rel_q=r["rel_q"],
                                  diff=r.get("diff"), lo=r.get("lo"), hi=r.get("hi")) for r in table],
                       identical_to_summary_json=checks,
                       summary_json_sha256=sha256(os.path.join(R2, run, "summary.json")))
    out["A_e2e_r2_arms"] = rows


def section_b(out, u2, u1):
    res = {}
    for m in MODELS:
        res[f"r2.{m}.mean-drop@1/8a4"] = pair_block(u2[m]["fixed_mean_1/8@a4"], u2[m]["fixed_drop_1/8@a4"],
                                                    f"e2e_r2 {m} fixed_mean_1/8@a4 - fixed_drop_1/8@a4")
        for lv in ("1/128", "1/32"):
            res[f"r1.{m}.mean-drop@{lv}"] = pair_block(u1[m][f"fixed_mean_{lv}"], u1[m][f"fixed_drop_{lv}"],
                                                       f"e2e_round1 {m} fixed_mean_{lv} - fixed_drop_{lv}")
        # cross-run exact consistency
        e1, e2 = u1[m]["exact"], u2[m]["exact"]
        ids = sorted(set(e1) & set(e2))
        res[f"cross_run_exact.{m}"] = dict(
            n=len(ids),
            gen_text_differs=int(sum(e1[i]["gen_text"] != e2[i]["gen_text"] for i in ids)),
            score_differs=int(sum(e1[i]["score"] != e2[i]["score"] for i in ids)),
            differing_ids=[i for i in ids if e1[i]["gen_text"] != e2[i]["gen_text"]],
            input_sha256_same=all(e1[i]["input_sha256"] == e2[i]["input_sha256"] for i in ids),
            round1_total=fs.summarize(score_rows(e1) | {})["total"] if False else float(np.mean(
                [np.mean([e1[i]["score"] for i in ids if e1[i]["workload"] == t])
                 for t in sorted({e1[i]["workload"] for i in ids})])),
            round2_total=float(np.mean(
                [np.mean([e2[i]["score"] for i in ids if e2[i]["workload"] == t])
                 for t in sorted({e2[i]["workload"] for i in ids})])))
        res[f"r1.{m}.arms_present"] = sorted(u1[m])
        res[f"r1.{m}.anchor_gate_sha"] = sorted({x["anchor_gate_sha"] for a in u1[m].values() for x in a.values()})
        res[f"r2.{m}.anchor_gate_sha"] = sorted({x["anchor_gate_sha"] for a in u2[m].values() for x in a.values()})
    out["B_remainder_vs_drop"] = res


def section_c(out, u2):
    res = {}
    for m in MODELS:
        for arm in ("tail_mean_0.05@a4", "tail_mean_0.1@a4", "fixed_mean_1/4@a4"):
            units = u2[m][arm]
            fb_all = float(np.mean([u["fallback_frac"] for u in units.values()]))
            fb_gate = float(np.mean([(u["blocks_dense"] - u["blocks_forced"]) / (u["blocks_all"] - u["blocks_forced"])
                                     for u in units.values()]))
            forced_share = float(np.mean([u["blocks_forced"] / u["blocks_all"] for u in units.values()]))
            hist = {}
            for u in units.values():
                tot = u["blocks_all"] - u["blocks_forced"]
                for k, v in u["frac_hist_total"].items():
                    vv = v - (u["blocks_forced"] if k == "dense" else 0)
                    hist[k] = hist.get(k, 0.0) + vv / tot / len(units)
            res[f"{m}.{arm}"] = dict(fallback_frac_all_blocks=fb_all, fallback_frac_gateable_blocks=fb_gate,
                                     forced_dense_share=forced_share, budget_hist_gateable=hist,
                                     cost_frac=float(np.mean([u["cost_frac"] for u in units.values()])))
    res["semantics_check"] = (
        "code/anchor/anchor_gate.py gate_layer: selector 'tail' evaluates tail_at(m, conservative=True), i.e. "
        "for each budget m in FRACS=(1/128,...,1/4) of the history, the tail mass outside the union-ranked "
        "top-m set is computed under every anchor row and the MAXIMUM is compared with tau; the smallest "
        "budget with max-tail <= tau is chosen, otherwise the block is computed densely (m = s_b). "
        "The exact set is ranked by max_b p^(b)(j) over the four anchors; the remainder uses the block-first "
        "anchor. fallback_frac in summary.json counts all blocks, including the first block and a trailing "
        "partial block, which every arm computes densely.")
    res["anchor_gate_sha256_file"] = sha256(os.path.join(REPO, "code", "anchor", "anchor_gate.py"))
    out["C_tail_mass"] = res


def section_d(out):
    """Preregistered predictions of research note 15, evaluated literally."""
    res = {}
    arms = {}
    for m, run in MODELS.items():
        with open(os.path.join(R2, run, "summary.json"), encoding="utf-8") as f:
            arms[m] = {r["arm"]: r for r in json.load(f)}
    tasks = fs.TASK_ORDER
    for m in MODELS:
        a = arms[m]
        ex = a["exact"]["per_task"]
        res[f"P1.{m}"] = dict(rel_q_1anchor_1_4=a["fixed_mean_1/4"]["rel_q"], rel_q_4anchor_1_4=a["fixed_mean_1/4@a4"]["rel_q"],
                              ratio=a["fixed_mean_1/4"]["rel_q"] / a["fixed_mean_1/4@a4"]["rel_q"],
                              rel_all_1anchor=a["fixed_mean_1/4"]["rel_all"], rel_all_4anchor=a["fixed_mean_1/4@a4"]["rel_all"])
        for arm in ("fixed_mean_1/4@a4", "fixed_mean_1/8@a4"):
            pt = {t: a[arm]["per_task"][t] - ex[t] for t in tasks}
            res[f"P2.{m}.{arm}"] = dict(per_task_gap=pt, total_gap=a[arm]["diff"],
                                        tasks_beyond_3pts=[t for t in tasks if pt[t] < -0.03],
                                        total_within_3pts=a[arm]["diff"] >= -0.03)
        mean, drop = a["fixed_mean_1/8@a4"]["per_task"], a["fixed_drop_1/8@a4"]["per_task"]
        res[f"P3.{m}"] = dict(mean_minus_drop={t: mean[t] - drop[t] for t in tasks},
                              prediction="mean better on FWE, HotpotQA, 2WikiMQA; NIAH similar",
                              fwe_better=mean["fwe"] > drop["fwe"],
                              hotpot_better=mean["lb_hotpotqa"] > drop["lb_hotpotqa"],
                              wiki_better=mean["lb_2wikimqa"] > drop["lb_2wikimqa"],
                              niah_diff=mean["niah"] - drop["niah"],
                              total_diff=a["fixed_mean_1/8@a4"]["total"] - a["fixed_drop_1/8@a4"]["total"])
        t05 = a["tail_mean_0.05@a4"]
        res[f"P4.{m}"] = dict(note="preregistered for tau=.02, which was not run at full scale; tau=.05 shown",
                              tail05_total_gap=t05["diff"], tail05_cost=t05["cost_frac"],
                              oracle_cost_ceiling=a["oracle_0.03"]["cost_frac"],
                              within_3pts=t05["diff"] >= -0.03, cost_le_oracle=t05["cost_frac"] <= a["oracle_0.03"]["cost_frac"])
    out["D_predictions"] = res


def section_f(out, u2):
    """Supporting within-r2 pairs for the wording 'did worse at higher cost' and 'the budget matters'."""
    res = {}
    for m in MODELS:
        for a, b in (("tail_mean_0.05@a4", "fixed_mean_1/4@a4"), ("tail_mean_0.1@a4", "fixed_mean_1/8@a4"),
                     ("fixed_mean_1/8@a4", "fixed_mean_1/4@a4"), ("fixed_mean_1/32@a4", "fixed_mean_1/8@a4")):
            v = pair_block(u2[m][a], u2[m][b], f"e2e_r2 {m} {a} - {b}")
            v.pop("per_task")
            res[f"{m}.{a}-{b}"] = v
    out["F_supporting_pairs"] = res


def section_g(out):
    """Round-1 run (single block-first anchor): all arms, recomputed with fd_anchor_stats (no oracle rows)."""
    res = {}
    for m, run in MODELS.items():
        data, meta = fs.load_results(os.path.join(R1, run))
        table = fs.build_table(data, meta)
        res[m] = [dict(arm=r["arm"], n=r["n"], total=r["total"], per_task=r["per_task"], cost_frac=r["cost_frac"],
                       fallback_frac=r["fallback_frac"], diff=r.get("diff"), lo=r.get("lo"), hi=r.get("hi")) for r in table]
    out["G_round1_all_arms"] = res


def section_e(out):
    """holdout #7: b4_aggregate T4 (all_cheap) as a smallest-budget rule, split by dense/non-dense."""
    rows = b4.load(os.path.join(REPO, "results", "b4_dev2")) + b4.load(os.path.join(REPO, "results", "b4_test"))
    fit_seqs, eval_seqs = {0, 1, 2, 3}, {4, 5, 6, 7}
    with open(os.path.join(REPO, "results", "b4_test", "aggregate.json"), encoding="utf-8") as f:
        agg = json.load(f)
    arch = {(r[0], r[1]): r for r in agg["budget_predictor"]}
    res = {"aggregate_json_sha256": sha256(os.path.join(REPO, "results", "b4_test", "aggregate.json")),
           "windows_loaded": len(rows)}
    for m in ("llama", "qwen"):
        fit_rows = [r for r in rows if r["model"] == m and r["seq_index"] in fit_seqs]
        ev = [r for r in rows if r["model"] == m and r["seq_index"] in eval_seqs]
        fsn = b4.FEATURE_SETS["all_cheap"]
        xf = np.asarray([[b4.features(r, f)[k] for k in fsn] for r in fit_rows for f in b4.FRACS])
        yf = np.asarray([np.log(r["err_mean"][f"gate.anchor_mass.f{f:.6f}.anchor_only"] + 1e-4) for r in fit_rows for f in b4.FRACS])
        model = b4.ridge_fit(xf, yf)
        resid = yf - b4.ridge_predict(model, xf)
        margin = float(np.quantile(resid, 0.9))
        xe = np.asarray([[b4.features(r, f)[k] for k in fsn] for r in ev for f in b4.FRACS])
        ye = np.asarray([np.log(r["err_mean"][f"gate.anchor_mass.f{f:.6f}.anchor_only"] + 1e-4) for r in ev for f in b4.FRACS])
        pe = b4.ridge_predict(model, xe).reshape(len(ev), len(b4.FRACS))
        ye = ye.reshape(len(ev), len(b4.FRACS))
        r2 = 1 - np.sum((ye.ravel() - pe.ravel()) ** 2) / np.sum((ye.ravel() - ye.mean()) ** 2)
        per = {"n_fit_windows": len(fit_rows), "n_eval_windows": len(ev), "margin_q90_in_sample": margin,
               "R2_eval": float(r2)}
        for eps in b4.EPS:
            target = np.log(eps + 1e-4)
            chosen, ok, dense = [], [], []
            for i in range(len(ev)):
                sel = next((j for j in range(len(b4.FRACS)) if pe[i, j] + margin <= target), None)
                if sel is None:
                    chosen.append(1.0); ok.append(True); dense.append(True)
                else:
                    chosen.append(b4.FRACS[sel]); ok.append(bool(ye[i, sel] <= target)); dense.append(False)
            orc = np.asarray([next((b4.FRACS[j] for j in range(len(b4.FRACS)) if ye[i, j] <= target), 1.0) for i in range(len(ev))])
            chosen, ok, dense = np.asarray(chosen), np.asarray(ok), np.asarray(dense)
            nd = ~dense
            per[f"eps{eps}"] = dict(
                mean_frac_all=float(chosen.mean()), dense_share=float(dense.mean()), attain_all=float(ok.mean()),
                attain_nondense=float(ok[nd].mean()) if nd.any() else None,
                mean_frac_nondense=float(chosen[nd].mean()) if nd.any() else None,
                oracle_mean_frac=float(orc.mean()), oracle_dense_share=float((orc == 1).mean()),
                oracle_mean_frac_nondense=float(orc[orc < 1].mean()),
                ratio_rule_to_oracle=float(chosen.mean() / orc.mean()))
        a = arch[(m, "all_cheap")]
        per["matches_aggregate_json"] = (
            f"{per['eps0.01']['mean_frac_all']:.4f}" == a[4] and f"{per['eps0.01']['dense_share']:.3f}" == a[5]
            and f"{per['eps0.01']['attain_all']:.3f}" == a[6] and f"{per['eps0.01']['oracle_mean_frac']:.4f}" == a[7]
            and f"{per['eps0.01']['oracle_dense_share']:.3f}" == a[8]
            and f"{per['eps0.03']['mean_frac_all']:.4f}" == a[9] and f"{per['eps0.03']['dense_share']:.3f}" == a[10]
            and f"{per['eps0.03']['attain_all']:.3f}" == a[11] and f"{per['eps0.03']['oracle_mean_frac']:.4f}" == a[12]
            and f"{per['eps0.03']['oracle_dense_share']:.3f}" == a[13] and f"{r2:.3f}" == a[2]
            and abs(margin - agg["predictor_models"][f"{m}.all_cheap"]["margin"]) < 1e-12)
        per["aggregate_json_row"] = a
        res[m] = per
    out["E_holdout7_budget_rule"] = res


def fmt(x, nd=3, sign=False):
    if x is None:
        return "-"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def render_md(out):
    L = ["# S03 disclosure numbers (generated by code/round1/S03/s03_disclosure_numbers.py)", ""]
    L += ["## A. e2e_r2 arms (re-derived from unit JSONs; identical to summary.json: "
          + ", ".join(f"{m}={all(v['identical_to_summary_json'].values())}" for m, v in out["A_e2e_r2_arms"].items()) + ")", ""]
    L += ["| model | arm | total | Δ vs exact [95% CI] | cost | fallback | rel_q | NIAH | VT | FWE | HotpotQA | 2Wiki |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, v in out["A_e2e_r2_arms"].items():
        for r in v["arms"]:
            pt = r["per_task"]
            ci = f"{fmt(r['diff'], 3, True)} [{fmt(r['lo'], 3, True)}, {fmt(r['hi'], 3, True)}]" if r.get("diff") is not None else "-"
            L.append(f"| {m} | {r['arm']} | {fmt(r['total'])} | {ci} | {fmt(r['cost_frac'])} | {fmt(r['fallback_frac'])} | {fmt(r['rel_q'])} | "
                     + " | ".join(fmt(pt[t]) for t in ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")) + " |")
    L += ["", "## B. Same-m remainder vs drop (a − b; seed 20260726, sorted task order, 2000 resamples within task)", ""]
    L += ["| pair | Δ total | 95% CI | one-sided 95% lower | cost a / b | identical gen_text | rel_q a / b | gate sha a/b |", "|---|---|---|---|---|---|---|---|"]
    for k, v in out["B_remainder_vs_drop"].items():
        if not isinstance(v, dict) or "diff" not in v:
            continue
        L.append(f"| {v['label']} | {v['diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['lower95_one_sided']:+.4f} | "
                 f"{v['cost_a']:.3f} / {v['cost_b']:.3f} | {v['identical_gen_text_share']:.3f} | "
                 f"{fmt(v['rel_q_a'])} / {fmt(v['rel_q_b'])} | {'/'.join(v['anchor_gate_sha_a'])} / {'/'.join(v['anchor_gate_sha_b'])} |")
    L += ["", "Per task (a, b, Δ, unadjusted 95% CI, better/worse/tied inputs):", ""]
    for k, v in out["B_remainder_vs_drop"].items():
        if not isinstance(v, dict) or "per_task" not in v:
            continue
        L.append(f"- {v['label']}: " + "; ".join(
            f"{t} {p['a']:.3f}/{p['b']:.3f} Δ{p['diff']:+.3f} [{p['lo_unadj']:+.3f},{p['hi_unadj']:+.3f}] {p['n_better']}/{p['n_worse']}/{p['n_tied']}"
            for t, p in v["per_task"].items()))
    for m in MODELS:
        c = out["B_remainder_vs_drop"][f"cross_run_exact.{m}"]
        L.append(f"- cross-run exact {m}: gen_text differs {c['gen_text_differs']}/{c['n']}, score differs {c['score_differs']}/{c['n']} "
                 f"({', '.join(c['differing_ids'])}); totals round1 {c['round1_total']:.4f} vs round2 {c['round2_total']:.4f}; input sha same: {c['input_sha256_same']}")
    L += ["", "## C. Tail-mass arms", ""]
    L += ["| model.arm | fallback (all blocks, = summary.json) | fallback (gateable blocks) | forced-dense share | cost |", "|---|---|---|---|---|"]
    for k, v in out["C_tail_mass"].items():
        if isinstance(v, dict):
            L.append(f"| {k} | {v['fallback_frac_all_blocks']:.4f} | {v['fallback_frac_gateable_blocks']:.4f} | {v['forced_dense_share']:.4f} | {v['cost_frac']:.4f} |")
    L += ["", out["C_tail_mass"]["semantics_check"], ""]
    L += ["## D. Preregistered predictions (research note 15)", "", "```", json.dumps(out["D_predictions"], indent=1), "```", ""]
    L += ["## E. holdout #7: budget rule (all_cheap, fit dev 0-3, eval test 4-7)", ""]
    L += ["| model | ε | dense share | attain (all) | attain (non-dense) | mean frac (all) | mean frac (non-dense) | oracle mean frac | oracle dense | margin | matches aggregate.json |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("llama", "qwen"):
        v = out["E_holdout7_budget_rule"][m]
        for eps in ("eps0.01", "eps0.03"):
            e = v[eps]
            L.append(f"| {m} | {eps[3:]} | {e['dense_share']:.3f} | {e['attain_all']:.3f} | {e['attain_nondense']:.3f} | {e['mean_frac_all']:.4f} | "
                     f"{e['mean_frac_nondense']:.4f} | {e['oracle_mean_frac']:.4f} | {e['oracle_dense_share']:.3f} | {v['margin_q90_in_sample']:.4f} | {v['matches_aggregate_json']} |")
    L += ["", "## F. Supporting r2 pairs (a − b, same bootstrap)", ""]
    L += ["| pair | Δ total | 95% CI | cost a / b |", "|---|---|---|---|"]
    for k, v in out.get("F_supporting_pairs", {}).items():
        L.append(f"| {v['label']} | {v['diff']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['cost_a']:.3f} / {v['cost_b']:.3f} |")
    L += ["", "## G. Round-1 run (single block-first anchor; results/context/e2e_round1; anchor_gate 07d55da4, code lost)", ""]
    L += ["| model | arm | n | total | Δ vs exact [95% CI] | cost | fallback | NIAH | VT | FWE | HotpotQA | 2Wiki |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, rows in out.get("G_round1_all_arms", {}).items():
        for r in rows:
            pt = r["per_task"]
            ci = f"{fmt(r['diff'], 3, True)} [{fmt(r['lo'], 3, True)}, {fmt(r['hi'], 3, True)}]" if r.get("diff") is not None else "-"
            L.append(f"| {m} | {r['arm']} | {r['n']} | {fmt(r['total'])} | {ci} | {fmt(r['cost_frac'])} | {fmt(r['fallback_frac'])} | "
                     + " | ".join(fmt(pt[t]) for t in ("niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa")) + " |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    out = {"generator": "code/round1/S03/s03_disclosure_numbers.py",
           "generator_sha256": sha256(os.path.abspath(__file__)),
           "boot": dict(seed=fs.BOOT_SEED, resamples=fs.B_BOOT, task_order="sorted")}
    u2 = {m: load_units(os.path.join(R2, run)) for m, run in MODELS.items()}
    u1 = {m: load_units(os.path.join(R1, run)) for m, run in MODELS.items()}
    section_a(out)
    section_b(out, u2, u1)
    section_c(out, u2)
    section_d(out)
    section_e(out)
    section_f(out, u2)
    section_g(out)
    with open(os.path.join(args.out, "s03_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "s03_numbers.md"), "w", encoding="utf-8") as f:
        f.write(render_md(out))
    print(render_md(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
