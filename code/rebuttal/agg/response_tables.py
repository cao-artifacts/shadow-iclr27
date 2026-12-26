"""response_tables: the author-response tables T1-T5 (plain Markdown + a machine-readable JSON copy).

    PYTHONDONTWRITEBYTECODE=1 python3 code/rebuttal/agg/response_tables.py \
        --paper results/rebuttal/agg/acceptance/aggregate.json --fresh-dir results/rebuttal/agg/fresh_v2

(`agg_fresh.py run` calls build() at the end.) Inputs: the acceptance aggregate (archived test rows, the paper's 20
inputs), the fresh aggregate.json, and heads.json / predict.json of the same fresh directory. Numbers: 3 decimals for
closures, captures, shares and correlations; 4 for errors and error differences; 95% intervals in brackets.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse    # noqa: E402
import json        # noqa: E402
import re          # noqa: E402
from pathlib import Path   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agg_fresh as A   # noqa: E402

MODELS = ("llama", "qwen", "mistral")
NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}
COLS = (("paper", "paper", "all", "Paper (original 20 test inputs)"),
        ("setA", "setA", "all", "Set A all (80 inputs)"),
        ("setA_fi", "setA", "filler_independent", "Set A filler-independent (48 inputs)"),
        ("setB", "setB", "all", "Set B (48 inputs)"))
T1_ROWS = [  # label, headline key, digits, analyzer
    ("Fixed rank r=8, global -> local: change in diagnostic error", "a.g8_l8.dE_diag", 4, "h2lab"),
    ("Fixed rank r=8, global -> local: change in P2 error", "a.g8_l8.dE_P2", 4, "h2lab"),
    ("Ratio of the two changes (P2 / diagnostic)", "a.g8_l8.share_P2_of_diag", 3, "h2lab"),
    ("Restricted basis (top N/128): diagnostic error", "b.err.restricted", 4, "t6b"),
    ("Full-history local basis: diagnostic error", "b.err.local", 4, "t6b"),
    ("Frozen global basis: diagnostic error", "b.err.global", 4, "t6b"),
    ("Restricted - full-history (paired)", "b.restricted_minus_local", 4, "t6b"),
    ("Restricted - global (paired)", "b.restricted_minus_global", 4, "t6b"),
    ("Variance capture: median (IQR)", "capture", 3, "t6b"),
    ("Variance capture: share of windows >= .95", "b.capture.frac_ge_95_cluster", 3, "t6b"),
    ("P2 error (gap endpoint)", "c.err.p2", 4, "t6a"),
    ("Exact-exponential diagnostic error (gap endpoint)", "c.err.diag", 4, "t6a"),
    ("Exact-set gap closure (top N/128 exact, P2 elsewhere)", "c.g.gate128_p2", 3, "t6a"),
    ("Projected-only closure (e^t on the set, projection kept)", "d.g.projexact", 3, "t6a"),
    ("Sink-only closure (positions 0-3 exact)", "d.g.sink_only", 3, "t6a"),
    ("Support control closure: uniform set", "c.g.ctrl.unif", 3, "t6a"),
    ("Support control closure: next-ranked set", "c.g.ctrl.next", 3, "t6a"),
    ("Support control closure: mass-sampled set", "c.g.ctrl.pas", 3, "t6a"),
    ("Support control closure: per-row oracle", "c.g.ctrl.oracle", 3, "t6a"),
    ("Zero-order remainder: error", "c.err.gate128_zero", 4, "t6a"),
    ("Drop remainder: error", "c.err.drop", 4, "b4"),
    ("Exact-exponential remainder: error", "c.err.gate128_exactexp", 4, "t6a"),
]


def f(x, k):
    return "-" if x is None else f"{x:.{k}f}"


def vci(v, k):
    if not v or v.get("value") is None:
        return "-"
    s = f(v["value"], k)
    return s + (f" [{f(v['ci95'][0], k)}, {f(v['ci95'][1], k)}]" if v.get("ci95") else "")


def level(aggs, coll, lv, m):
    return A._level(aggs, coll, lv, m)


def pattern(files, m):
    p = re.sub(r"summary_shard\d+\.jsonl$", "summary_shard*.jsonl", files[0])
    return p.replace(f"/{m}/", "/{model}/")


def sources(aggs, coll, m):
    a = aggs.get(coll)
    r = a["collections"].get(coll, {}).get(m) if a else None
    if not r:
        return {}
    return {an: pattern(v["files"], m) for an, v in r["sources"].items() if an in ("t6a", "t6b", "h2lab", "b4")}


def cell(lv, key, k):
    H = lv["headline"]
    if key == "capture":
        q = [H.get(f"b.capture.{x}") for x in ("q50", "q25", "q75")]
        if not all(q):
            return "-", None
        return f"{f(q[0]['value'], k)} ({f(q[1]['value'], k)}-{f(q[2]['value'], k)})", dict(median=q[0]["value"], q25=q[1]["value"], q75=q[2]["value"])
    v = H.get(key)
    return vci(v, k), v


# ------------------------------------------------------------------ tables
def table1(aggs):
    L, J = ["## T1. Main quantities: paper vs fresh inputs", "",
            "Cluster means over inputs (an input = one sequence; windows averaged within input, inputs equal within task, "
            "tasks equal) with 95% task-stratified input bootstrap intervals (2000 resamples); ratios and closures resample "
            "inputs jointly for numerator and denominator. Capture median and IQR are over windows. Errors are L2/Vmax.", ""], {}
    for m in MODELS:
        cols = list(COLS)                                    # Mistral: paper column shown as "—"
        have = {c[0]: level(aggs, c[1], c[2], m) for c in cols}
        L += [f"### {NAMES[m]}", "", "| quantity | rows | " + " | ".join(c[3] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
        J[m] = dict(columns={}, rows=[])
        for c in cols:
            lv = have[c[0]]
            J[m]["columns"][c[0]] = None if lv is None else dict(
                label=c[3], inputs=lv["clusters"].get("t6a"), windows=lv["windows"], tasks=lv["tasks"], rows_files=sources(aggs, c[1], m))
        for lab, key, k, an in T1_ROWS:
            cells, vals = [], {}
            for c in cols:
                if have[c[0]] is None:
                    cells.append("—")
                    vals[c[0]] = None
                    continue
                s_, v = cell(have[c[0]], key, k)
                cells.append(s_)
                vals[c[0]] = v
            L.append(f"| {lab} | {an} | " + " | ".join(cells) + " |")
            J[m]["rows"].append(dict(label=lab, key=key, analyzer=an, digits=k, values=vals))
        info = [(c, J[m]["columns"][c[0]]) for c in cols if J[m]["columns"][c[0]]]
        L += ["", "n inputs / n windows per column: " + "; ".join(
            f"{c[3]}: {x['inputs']} inputs, " + ", ".join(f"{an} {n}" for an, n in x["windows"].items() if an in ("t6a", "t6b", "h2lab", "b4"))
            + " windows" for c, x in info) + ".", ""]
        if have["paper"] is None:
            L += [f"{NAMES[m]} has no paper value (—): it was not part of the submitted operator-level analysis.", ""]
        L += ["Rows files: " + "; ".join(f"{c[3]}: " + ", ".join(f"`{p}`" for p in x["rows_files"].values()) for c, x in info) + ".", ""]
    return L, J


def table2(aggs):
    L, J = ["## T2. Per-task breakdown", "",
            "Per task: variance-capture median over the task's windows; restricted - full-history paired difference and "
            "exact-set gap closure as cluster means over the task's inputs [95% input bootstrap].", ""], {}
    colls = (("paper", "paper", "Paper"), ("setA", "setA", "Set A"), ("setB", "setB", "Set B"))
    for m in MODELS:
        L += [f"### {NAMES[m]}", "", "| collection | task | inputs | windows (t6a / t6b) | capture median | restricted - full | "
              "exact-set closure | rows |", "|---|---|---|---|---|---|---|---|"]
        J[m] = []
        for key, coll, lab in colls:
            a = aggs.get(coll)
            r = a["collections"].get(coll, {}).get(m) if a else None
            if not r or not r.get("levels"):
                continue
            src = sources(aggs, coll, m)
            for name, lv in r["levels"].items():
                if not name.startswith("task:"):
                    continue
                H = lv["headline"]
                rec = dict(collection=key, task=name[5:], inputs=lv["clusters"].get("t6a"), windows=dict(lv["windows"]),
                           capture_median=H["b.capture.q50"]["value"], restricted_minus_full=H["b.restricted_minus_local"],
                           closure=H["c.g.gate128_p2"], rows_files=dict(t6a=src.get("t6a"), t6b=src.get("t6b")))
                J[m].append(rec)
                L.append(f"| {lab} | {name[5:]} | {rec['inputs']} | {lv['windows']['t6a']} / {lv['windows']['t6b']} | "
                         f"{f(rec['capture_median'], 3)} | {vci(rec['restricted_minus_full'], 4)} | {vci(rec['closure'], 3)} | t6a, t6b |")
        L += ["", "Rows files: " + "; ".join(f"{lab}: `{sources(aggs, coll, m).get('t6a')}`, `{sources(aggs, coll, m).get('t6b')}`"
                                             for _, coll, lab in colls if sources(aggs, coll, m)) + ".", ""]
    return L, J


def table3(aggs):
    L = ["## T3. Input-level effects", "",
         "Distribution over inputs of the per-input value (each input: mean over its windows; closure = ratio of the input's "
         "mean P2 - X and mean P2 - diagnostic errors; capture median = median over the input's windows). "
         "Level estimate = the task-equal cluster mean of T1.", ""]
    J = {}
    specs = (("closure.gate128_p2", "Exact-set gap closure per input", 3, "n_ge_0.75", "inputs with closure >= .75"),
             ("restricted_minus_local", "Restricted - full-history per input", 4, "n_le_0.003", "inputs with difference <= .003"),
             ("capture_median", "Variance-capture median per input", 3, "n_ge_0.95", "inputs with median >= .95"))
    for key, title, k, cnt, cntlab in specs:
        L += [f"### {title}", "", f"| model | collection | inputs | windows | min | q25 | median | q75 | max | level estimate | "
              f"{cntlab} |" + (" inputs where restricted beats global |" if key == "restricted_minus_local" else ""),
              "|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if key == "restricted_minus_local" else "")]
        for m in MODELS:
            for c in COLS:
                lv = level(aggs, c[1], c[2], m)
                if not lv or key not in lv["per_item"]:
                    continue
                s = lv["per_item"][key]["summary"]
                an = "t6a" if key.startswith("closure") else "t6b"
                row = dict(model=m, collection=c[0], inputs=s["n"], windows=lv["windows"][an], analyzer=an, **s)
                extra = ""
                if key == "restricted_minus_local":
                    g = lv["per_item"]["restricted_minus_global"]["summary"]
                    row["n_restricted_beats_global"] = g["n_lt_0"]
                    extra = f" {g['n_lt_0']} of {g['n']} |"
                J.setdefault(key, []).append(row)
                L.append(f"| {NAMES[m]} | {c[3]} | {s['n']} | {lv['windows'][an]} | {f(s['min'], k)} | {f(s['q25'], k)} | "
                         f"{f(s['median'], k)} | {f(s['q75'], k)} | {f(s['max'], k)} | {f(s['level_estimate'], k)} | "
                         f"{s[cnt]} of {s['n']} |" + extra)
        L.append("")
    L += ["Rows files: t6a (closure) and t6b (restricted - full, capture) of each collection, as listed under T1.", ""]
    return L, J


def table4(cmp_):
    vt = cmp_["verdicts"]
    L = ["## T4. Frozen decision rules: verdict per model x collection", "",
         "Every pre-registered rule and reading applied unchanged (rule texts: results/round2/T6/rules.frozen.json, "
         "results/round1/S69/A2_paired.json, results/round1/S21/prereg_rules.frozen.json, S36/S53 restricted-basis rule). "
         "Cell: verdict (the number it rests on [95% CI]). **Bold** = differs from the paper's verdict for that model "
         "(Mistral: from the common Llama/Qwen paper verdict). 'CI spans cut' = the interval contains a cut point of the "
         "rule. Inputs / windows per column as in T1 (paper 20 inputs; Set A 80; Set A filler-independent 48; Set B 48).", ""]
    cols = [("paper", "Paper"), ("setA", "Set A all"), ("setA_filler_indep", "Set A filler-indep."), ("setB", "Set B")]
    for m in MODELS:
        present = [c for c in cols if any(f"{m}.{c[0]}" in r["cells"] for r in vt["rows"])]
        L += [f"### {NAMES[m]}", "", "| rule | " + " | ".join(c[1] for c in present) + " |", "|---|" + "---|" * len(present)]
        for r in vt["rows"]:
            cells = []
            for c in present:
                x = r["cells"].get(f"{m}.{c[0]}")
                cells.append("-" if x is None else A._vcell(x, bool(x["differs_from_paper"])))
            L.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        L.append("")
    if vt["differences_from_paper"]:
        L += ["**Verdicts that differ from the paper's:**", ""]
        for d in vt["differences_from_paper"]:
            ci = f" [{f(d['ci95'][0], 3)}, {f(d['ci95'][1], 3)}]" if d.get("ci95") else ""
            L.append(f"- {d['rule']}, {d['column']}: {d['verdict']} (paper: {d['paper']}); value {f(d['value'], 3)}{ci}"
                     f"{' -- the 95% CI spans the cut point' if d.get('ci_spans_cut') else ''}.")
        L.append("")
    else:
        L += ["No verdict differs from the paper's.", ""]
    nd = {c: j["rules_not_same_across_models"] for c, j in cmp_["joint"].items()}
    L += ["Rules whose verdict is not the same on every model of a column: " +
          "; ".join(f"{c}: {', '.join(v) if v else 'none'}" for c, v in nd.items()) + ".", ""]
    return L, dict(rows=vt["rows"], differences_from_paper=vt["differences_from_paper"], not_same_across_models=nd)


T5_CORR = ("d_rf", "d_rg", "closure_gate128_p2", "closure_projexact", "capture_mean", "g8_l8.dE_diag", "mass_H")
T5_RULES = ("d_rf <= .003", "d_rg < 0", "both (d_rf <= .003 and d_rg < 0)", "closure_gate128_p2 >= .75", "capture_median >= .95")


def _m(x, k=3):
    return f(x, k)


def _flags(e):
    return "; ".join(e["flags"]) or "-"


def table5(heads, predict):
    L = ["## T5. Head-level stability and prediction (archived test inputs -> fresh inputs)", "",
         "Unit: pair = (layer, one of the two captured query heads per layer): Llama 56, Qwen 72, Mistral 64 pairs. Pair "
         "value = window mean per input, inputs equal within task, tasks equal; archived side 4 inputs per task (8 windows "
         "per task per pair), fresh side 16 inputs per task (32 windows per task per pair). Both sides use the same tasks. "
         "Correlation intervals: [inputs] = inputs resampled within task on both sides (attenuated: repeated inputs add "
         "noise to every pair value, so this interval sits below the point estimate and is a conservative lower range); "
         "[pairs] = pairs resampled. "
         "Rule transfer: the archived label of a pair predicts its fresh label. Predictor transfer: threshold fitted on "
         "archived pairs only, applied unchanged. base = fresh positive rate; const = agreement of the constant "
         "predictor; BA = balanced accuracy. Flags: < 5 positives or negatives; agreement not above the constant predictor.",
         ""]
    J = {}
    order = ("setB", "setA_filler_indep", "setA_all")
    for s in order:
        sd = heads["sides"][s]
        L += [f"### {s}: {sd['label']}", ""]
        J[s] = dict(label=sd["label"], independent=sd["independent"], models={})
        for m in ("llama", "qwen"):
            rec = sd["models"].get(m)
            if not rec or "correlations" not in rec:
                continue
            ar, fr = rec["archived"], rec["fresh"]
            L += [f"{NAMES[m]}: {ar['pairs']} pairs; archived {ar['inputs']} inputs ({ar['windows_per_pair']} windows per pair), "
                  f"fresh {fr['inputs']} inputs ({fr['windows_per_pair']} windows per pair).", "",
                  "| pair quantity | Spearman [inputs] [pairs] | Pearson [inputs] |", "|---|---|---|"]
            for q in T5_CORR:
                c = rec["correlations"].get(q)
                if not c:
                    continue
                L.append(f"| {q} | {_m(c['spearman'])} [{_m(c['spearman_ci95_inputs'][0])}, {_m(c['spearman_ci95_inputs'][1])}] "
                         f"[{_m(c['spearman_ci95_pairs'][0])}, {_m(c['spearman_ci95_pairs'][1])}] | {_m(c['pearson'])} "
                         f"[{_m(c['pearson_ci95_inputs'][0])}, {_m(c['pearson_ci95_inputs'][1])}] |")
            L += ["", "| rule transfer | archived share | base | precision | recall | specificity | BA | AUROC | agreement | const | flags |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in T5_RULES:
                t = rec["rule_transfer"].get(r)
                if not t:
                    continue
                e = t["transfer"]
                L.append(f"| {r} | {_m(t['archived_share'])} | {_m(e['base_rate'])} | {_m(e['precision'])} | {_m(e['recall'])} | "
                         f"{_m(e['specificity'])} | {_m(e['balanced_accuracy'])} | {_m(e['auroc'])} | {_m(e['agreement'])} | "
                         f"{_m(e['constant_baseline_agreement'])} | {_flags(e)} |")
            L += [""] + _pred_rows(predict["sides"].get(s, {}).get(m, []), f"{NAMES[m]}, predictor thresholds fitted on its archived pairs")
            J[s]["models"][m] = dict(archived=ar, fresh=fr, correlations={q: rec["correlations"][q] for q in T5_CORR if q in rec["correlations"]},
                                     rule_transfer={r: rec["rule_transfer"][r] for r in T5_RULES if r in rec["rule_transfer"]},
                                     predictor_transfer=predict["sides"].get(s, {}).get(m, []))
        cm = predict.get("cross_model", {}).get(s)
        if cm:
            L += [f"{NAMES['mistral']} (cross-model transfer, no archived Mistral rows): {cm['fresh']['pairs']} pairs, "
                  f"{cm['fresh']['inputs']} inputs ({cm['fresh']['windows_per_pair']} windows per pair); thresholds fitted on the "
                  "pooled Llama + Qwen archived pairs of the same tasks (128 pairs) and applied unchanged. Fresh pair shares: "
                  + ", ".join(f"{k} {_m(v)}" for k, v in cm["fresh_shares"].items()) + ".", ""]
            L += _pred_rows(cm["predictor_transfer"], "Mistral, thresholds from pooled Llama + Qwen archived pairs")
            J[s]["cross_model_mistral"] = cm
        L.append("")
    L += ["Rows files: t6a, t6b, h2lab and b4 rows of the archived test split and of each fresh collection, as listed under T1.", ""]
    return L, J


def _pred_rows(rows, title):
    if not rows:
        return []
    L = [f"{title}:", "", "| predictor -> outcome | threshold | fit BA (pos/neg) | base | precision | recall | specificity | BA | AUROC | "
         "agreement | const | flags |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "skipped" in r:
            L.append(f"| {r['predictor']} -> {r['outcome']} | - | - | - | - | - | - | - | - | - | - | {r['skipped']} |")
            continue
        e, ru = r["evaluated"], r["rule"]
        L.append(f"| {r['predictor']} -> {r['outcome']} | {'>=' if ru['direction'] == 'ge' else '<='} {ru['threshold']:.4g} | "
                 f"{_m(ru['balanced_accuracy_fit'])} ({e['fit_n_positive']}/{e['fit_n_negative']}) | {_m(e['base_rate'])} | "
                 f"{_m(e['precision'])} | {_m(e['recall'])} | {_m(e['specificity'])} | {_m(e['balanced_accuracy'])} | {_m(e['auroc'])} | "
                 f"{_m(e['agreement'])} | {_m(e['constant_baseline_agreement'])} | {_flags(e)} |")
    return L + [""]


def build(paper_agg, fresh_agg, out_dir):
    out_dir = Path(out_dir)
    aggs = {"paper": paper_agg, "setA": fresh_agg, "setB": fresh_agg}
    cmp_ = A.compare(paper_agg, fresh_agg, list(MODELS))
    L = ["# Response tables: operator-level analyses on fresh inputs", "",
         f"Generated by `code/rebuttal/agg/response_tables.py` from `{out_dir}/aggregate.json` (fresh rows: "
         "`results/rebuttal/fresh_struct/pod_run/out/<collection>/...`) and `results/rebuttal/agg/acceptance/aggregate.json` "
         "(archived test rows; reproduces every printed number of the paper's analyses). Inputs: paper = 20 archived test "
         "inputs (4 per task: niah, vt, fwe, lb_hotpotqa, lb_2wikimqa); Set A = 80 frozen fresh inputs (16 per task); Set A "
         "filler-independent = its 48 fwe/lb_hotpotqa/lb_2wikimqa inputs (fresh NIAH/VT reuse the development filler text); "
         "Set B = 48 synthetic inputs on books never used in development (16 per task: niah, vt, fwe). Each input "
         "contributes 2 windows per (layer, captured head): Llama 112, Qwen 144, Mistral 128 windows per input.", ""]
    J = {}
    for name, fn in (("T1", lambda: table1(aggs)), ("T2", lambda: table2(aggs)), ("T3", lambda: table3(aggs)),
                     ("T4", lambda: table4(cmp_))):
        lines, data = fn()
        L += lines
        J[name] = data
    hp, pp = out_dir / "heads.json", out_dir / "predict.json"
    if hp.exists() and pp.exists():
        lines, data = table5(A._jload(hp), A._jload(pp))
        L += lines
        J["T5"] = data
    else:
        L += ["## T5. Head-level stability and prediction", "", "Not available (heads.json / predict.json missing).", ""]
    (out_dir / "response_tables.md").write_text("\n".join(L) + "\n")
    A.jdump(dict(meta=dict(paper=paper_agg["meta"]["utc"], fresh=fresh_agg["meta"]["utc"]), **J), out_dir / "response_tables.json")
    return out_dir / "response_tables.md"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paper", default=str(A.S / "results" / "rebuttal" / "agg" / "acceptance" / "aggregate.json"))
    ap.add_argument("--fresh-dir", required=True)
    a = ap.parse_args()
    print(build(A._jload(a.paper), A._jload(Path(a.fresh_dir) / "aggregate.json"), a.fresh_dir))


if __name__ == "__main__":
    main()
