"""Markdown writers of the Experiment-1 aggregate (aggregate.md = working summary; response_tables.md = English
tables for the author response, every table naming model, inputs, sequences, pairs/windows and metric)."""
from __future__ import annotations

SUB_ORDER = ("all5", "filler_indep", "niah_vt")
SUB_NAME = {"all5": "all 5 tasks", "filler_indep": "FWE+HotpotQA+2Wiki (filler-independent)",
            "niah_vt": "NIAH+VT (filler shared with dev inputs)"}
TASK_NAME = {"niah": "NIAH", "vt": "VT", "fwe": "FWE", "lb_hotpotqa": "HotpotQA", "lb_2wikimqa": "2WikiMQA"}
TARGET_NAME = {"X": "pair meets both restricted-basis criteria", "A": "restricted - full <= .003",
               "close": "gap closure >= .75", "close_fitgap": "gap closure >= .75 (gap >= fit floor)"}


def f(x, k=3):
    return "-" if x is None else f"{x:.{k}f}"


def fci(x, c, k=3):
    if x is None:
        return "-"
    return f"{x:.{k}f}" if not c else f"{x:.{k}f} [{c[0]:.{k}f}, {c[1]:.{k}f}]"


def table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for r in rows:
        s += "| " + " | ".join("-" if v is None else str(v) for v in r) + " |\n"
    return s + "\n"


def label(agg):
    st = agg["status"]
    return "" if st == "COMPLETE" else f" **[{st.split(':')[0]}]**"


def inputs_label(agg):
    c = "+".join(agg["collections"])
    return f"fresh Set A ({c})" if not agg["dryrun"] else f"DRY RUN: {c}"


def models(agg):
    return [(m, v) for m, v in agg["models"].items() if not v.get("missing")]


def write_response_tables(agg, path):
    L = label(agg)
    inp = inputs_label(agg)
    s = "# Experiment 1: all query heads on fresh inputs - response tables\n\n"
    s += f"Status: **{agg['status']}**. Pre-registration sha256 `{agg['prereg']['sha256'][:16]}...`; aggregate code sha256 `{agg['code']['aggregate_allhead_sha256'][:16]}...`.\n"
    s += "Pair values: window error -> mean within input -> inputs equal within task -> tasks equal; 95% intervals: task-stratified cluster bootstrap over inputs (2000 resamples). Windows: two 32-query windows per input (quarter, late).\n\n"
    if agg["partial"]:
        s += "**PARTIAL: some registered inputs are missing; see the integrity section of aggregate.md. Every table below is computed on the complete inputs only.**\n\n"
    s += "Caveats:\n\n" + "".join(f"- {c}\n" for c in agg["caveats"]) + "\n"

    rows = []
    for m, v in models(agg):
        for sub in SUB_ORDER:
            b = v["subsets"][sub]
            c = b["criteria"]
            av = b.get("archived_vs_fresh", {}).get("label_X", {})
            rows.append([v["model"], f"{inp}, {SUB_NAME[sub]}", b["sequences"], b["pairs"], b["windows_per_pair"],
                         fci(c["A"], c["A_ci"]), fci(c["B"], c["B_ci"]), fci(c["X"], c["X_ci"]),
                         fci(c["fixed_heads"]["X"], c["fixed_heads"]["X_ci"]), f(av.get("archived_share")), c["s36_rule3_category"]])
    s += f"## Table 1. Share of head-layer pairs meeting the restricted-basis criteria{L}\n\n"
    s += "Metric: share of pairs with restricted - full-history diagnostic error <= .003 (A), restricted < global (B), both (X); m = N/128, r = 8. Last-but-one column: X on the archived test inputs (S36 rows, same tasks).\n\n"
    s += table(["Model", "Inputs", "Sequences", "Pairs", "Windows/pair", "A", "B", "X", "X (heads 0, Hq/2)", "X archived", "S36 category"], rows)

    rows = []
    for m, v in models(agg):
        for sub in SUB_ORDER:
            b = v["subsets"][sub]
            c = b["capture"]
            q = c["pair_median"] or {}
            rows.append([v["model"], f"{inp}, {SUB_NAME[sub]}", b["sequences"], c["pairs"], c["windows"], f(q.get("p50")),
                         f(q.get("p25")), f(q.get("p75")), f(c["pairs_cap_ge_095"]), f(c["pairs_cap_ge_090"]), f(c["window_median_all"])])
    s += f"## Table 2. Variance capture of the restricted basis per pair{L}\n\n"
    s += "Metric: tr(B_H' J B_H) / sum of the top-8 eigenvalues of J, B_H = top-8 basis of the anchor's top N/128 keys; per pair the median over its windows. Windows whose set has fewer than 8 keys are excluded.\n\n"
    s += table(["Model", "Inputs", "Sequences", "Pairs", "Windows", "Median", "Q1", "Q3", "Share >= .95", "Share >= .90", "Window median"], rows)

    rows = []
    for m, v in models(agg):
        for sub in SUB_ORDER:
            b = v["subsets"][sub]
            c = b["closure"]
            q = c["closure"] or {}
            ml = b["closure_model_level"]["all_pairs"]
            rows.append([v["model"], f"{inp}, {SUB_NAME[sub]}", b["sequences"], c["pairs"] - c["gap_le_0"], c["gap_le_0"],
                         f(q.get("p50")), f(q.get("p25")), f(q.get("p75")), f(c["share_ge_075"]), f(c["share_ge_095"]),
                         fci(ml["gate128_p2"]["g"], ml["gate128_p2"]["ci95"]), fci(ml["projected_only"]["g"], ml["projected_only"]["ci95"])])
    s += f"## Table 3. Gap closure per pair{L}\n\n"
    s += "Metric: g = (P2 - gate128_p2) / (P2 - diag) on the pair values (exact logits on the anchor's top N/128 keys, P2 elsewhere); pairs with P2 - diag <= 0 have no closure and are counted. Model level: every pair's windows pooled per input (T6 definition); projected-only = e^t on the same keys.\n\n"
    s += table(["Model", "Inputs", "Sequences", "Pairs with closure", "Pairs gap <= 0", "Median", "Q1", "Q3", "Share >= .75",
                "Share >= .95", "Model-level closure", "Projected-only (model level)"], rows)

    rows = []
    for m, v in models(agg):
        for sub in ("all5", "filler_indep"):
            b = v["subsets"][sub]
            for st in b["criteria"]["ess_strata"]:
                rows.append([v["model"], f"{inp}, {SUB_NAME[sub]}", b["sequences"], st["ess"], st["n"], f(st["A"]), f(st["B"]),
                             f(st["X"]), f(st["cap_p50"]), f(st["closure_p50"])])
    s += f"## Table 4. Criteria by anchor ESS stratum{L}\n\n"
    s += "Metric: share of pairs meeting A / B / X, and median per-pair capture and closure, by the pair's median anchor ESS over its windows.\n\n"
    s += table(["Model", "Inputs", "Sequences", "ESS stratum", "Pairs", "A", "B", "X", "Median capture", "Median closure"], rows)

    rows = []
    for m, v in models(agg):
        for t, b in v["per_task"].items():
            c, cl, ca = b["criteria"], b["closure"], b["capture"]
            rows.append([v["model"], f"{inp}, {TASK_NAME[t]}", b["sequences"], b["pairs"], f(c["A"]), f(c["B"]), f(c["X"]),
                         f((ca["pair_median"] or {}).get("p50")), f((cl["closure"] or {}).get("p50")), f(cl["share_ge_075"])])
    s += f"## Table 5. Per task{L}\n\n"
    s += "Metric: as Tables 1-3, one task at a time (4 inputs per task; descriptive).\n\n"
    s += table(["Model", "Inputs", "Sequences", "Pairs", "A", "B", "X", "Median capture", "Median closure", "Share closure >= .75"], rows)

    rows, rows2 = [], []
    for m, v in models(agg):
        for sub in ("filler_indep", "all5", "niah_vt"):
            av = v["subsets"][sub].get("archived_vs_fresh")
            if not av:
                continue
            for k in ("d_rf", "d_rg", "restr", "full", "glob", "pred_ess", "pred_mass128", "E128", "M128", "gate"):
                x = av["all_pairs"][k]
                rows.append([v["model"], SUB_NAME[sub], av["archived_clusters"], av["fresh_clusters"], av["common_pairs"],
                             x["label"], f(x["spearman"]), f(x["pearson"]), f(x["archived_median"], 4), f(x["fresh_median"], 4)])
            fp = av["fixed_pairs"]
            rows2.append([v["model"], SUB_NAME[sub], av["common_pairs"], f(av["label_X"]["agree"]), f(av["label_X"]["kappa"]),
                          fp["n"], f(fp["closure"]["spearman"]), f(fp["capture"]["spearman"]),
                          f(av.get("all_pairs_capture_closure", {}).get("closure", {}).get("spearman")),
                          f(av.get("all_pairs_capture_closure", {}).get("capture", {}).get("spearman"))])
    if rows:
        s += f"## Table 6. Archived test inputs vs fresh inputs, per pair (Llama-3.2-3B, Qwen3-8B-Base){L}\n\n"
        s += "Archived: items 4-7 of the development workload (S36 rows, every head); fresh: Set A. Correlations over head-layer pairs. Primary: filler-independent tasks.\n\n"
        s += table(["Model", "Tasks", "Archived inputs", "Fresh inputs", "Pairs", "Per-pair quantity", "Spearman", "Pearson",
                    "Archived median", "Fresh median"], rows)
        s += "Label agreement and the quantities available on archived inputs only for the two fixed heads (128 pairs):\n\n"
        s += table(["Model", "Tasks", "Pairs", "X labels agree", "Cohen kappa", "Fixed pairs", "Closure Spearman (fixed)",
                    "Capture Spearman (fixed)", "Closure Spearman (all pairs, archived_test run)", "Capture Spearman (all pairs)"], rows2)

    rows = []
    for m, v in models(agg):
        for sub in ("filler_indep", "all5", "niah_vt"):
            b = v["subsets"][sub]
            for tname, tb in b["prediction"].items():
                for rname, x in tb["rules"].items():
                    thr = x["rule"].get("threshold")
                    if thr is not None:
                        rtxt = f"{rname.split('.', 1)[1]} {'<=' if x['rule'].get('direction') == 'low' else '>='} {thr:.4g}"
                    else:
                        p1, p2 = x["rule"]["parts"]
                        rtxt = f"ess <= {p1['threshold']:.4g} and mass128 >= {p2['threshold']:.4g}"
                    rows.append([v["model"], SUB_NAME[sub], b["sequences"], TARGET_NAME[tname], f"{x['n']} ({x['n_pos']}/{x['n_neg']})",
                                 f(tb["base_rate"]), f"{rname.split('.', 1)[0]}: {rtxt}",
                                 fci(x["precision"], x["precision_ci"]) + f" (base {f(x['baseline']['always_positive']['precision'])})",
                                 fci(x["recall"], x["recall_ci"]) + " (1.0)", fci(x["balanced_accuracy"], x["balanced_accuracy_ci"]) + " (0.5)",
                                 fci(x["auroc"], x["auroc_ci"]) + (" (0.5)" if x["auroc"] is not None else ""),
                                 "LOW_N" if x["low_n"] else ""])
    s += f"## Table 7. Frozen-threshold prediction test{L}\n\n"
    s += ("Thresholds fit on archived data only (prereg_allhead.json), applied unchanged; pooled = one threshold for Llama+Qwen "
          "(the only option for Mistral), per-model = that model's own archived threshold. Population: pairs (pos/neg). "
          "In parentheses: the constant always-positive predictor (precision = base rate, recall 1.0, balanced accuracy .5) and chance AUROC .5. "
          "LOW_N: fewer than 5 positives or negatives. Primary version: filler-independent tasks.\n\n")
    s += table(["Model", "Tasks", "Sequences", "Target", "Pairs (pos/neg)", "Base rate", "Rule", "Precision", "Recall",
                "Balanced accuracy", "AUROC", "Flag"], rows)
    path.write_text(s)


def write_md(agg, path):
    s = f"# Experiment 1 aggregate ({agg['status']})\n\nprereg sha256 `{agg['prereg']['sha256']}`; code `{agg['code']}`\n\n"
    s += "## Integrity\n\n"
    for m, reps in agg["integrity"].items():
        for r in reps:
            e = r["expected"]
            s += (f"- {m}/{r['collection']}: {r.get('n_complete', 0)}/{len(e['seqs'])} sequences complete, per task "
                  f"{r.get('complete_sequences_per_task')}; missing {r['missing_sequences']}; incomplete {list(r['incomplete_sequences'])}; "
                  f"problems {r['problems']}; complete={r['complete']}\n")
            if "fingerprints_vs_archive" in r:
                s += f"  - fingerprints vs archived captures: {r['fingerprints_vs_archive']}\n"
    s += "\n## Caveats\n\n" + "".join(f"- {c}\n" for c in agg["caveats"])
    s += "\n## Summary\n\n"
    rows = []
    for m, v in models(agg):
        for sub in SUB_ORDER:
            b = v["subsets"][sub]
            c, cl = b["criteria"], b["closure_model_level"]["all_pairs"]["gate128_p2"]
            rows.append([v["model"], sub, b["sequences"], b["pairs"], fci(c["A"], c["A_ci"], 4), fci(c["X"], c["X_ci"], 4),
                         f(b["capture"]["window_median_all"], 4), f(b["closure"]["share_ge_075"], 4), fci(cl["g"], cl["ci95"], 4)])
        if "s36_reproduction_gpu" in v:
            s += f"- {v['model']}: archived_test reproduction of the S36 rows (GPU vs GPU): {v['s36_reproduction_gpu']}\n"
        s += f"- {v['model']}: capture windows excluded (m < 8): {v['capture_windows_excluded_m_lt_8']}\n"
    s += "\n" + table(["model", "subset", "sequences", "pairs", "A", "X", "capture (window median)", "closure share >= .75",
                       "model-level closure"], rows)
    path.write_text(s)
