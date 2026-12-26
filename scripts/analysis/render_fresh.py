#!/usr/bin/env python3
"""从完整冻结确认分析生成正文小表和附录，不重新选择任务或臂。"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/shadow_fresh"
GEN = ROOT / "tex/generated"
ORDER = ("llama", "qwen", "mistral")
NAMES = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}
TASKS = {"fwe": "FWE", "lb_2wikimqa": "2WikiMQA", "lb_hotpotqa": "HotpotQA", "niah": "NIAH", "trec": "TREC", "vt": "VT"}
ARMS = {"exact": "Exact", "fixed_mean_1/4@a4": "Four-anchor", "fixed_mean_1/4@prog4": "Progressive", "fixed_mean_1/4": "Single-anchor"}
MAIN = "fixed_mean_1/4@a4"
PROG = "fixed_mean_1/4@prog4"


def score(x):
    return f"{100*x:.1f}"


def delta(e, scale=100, digits=1):
    d, (lo, hi) = e["diff"], e["ci95"]
    return rf"${scale*d:+.{digits}f}\;[{scale*lo:+.{digits}f},\,{scale*hi:+.{digits}f}]$"


def table(caption, label, columns, header, rows):
    return [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
            f"\\begin{{tabular}}{{{columns}}}", r"\toprule", header + r" \\", r"\midrule", *rows,
            r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table}", ""]


def main():
    r = json.loads((OUT / "summary.json").read_text())
    assert r["all_validation_ok"] and r["shadow_validation"]["ok"]
    GEN.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in ORDER:
        o = r["models"][m]
        e = o["primary_main_vs_exact"]
        rows.append(f"{NAMES[m]} & {sum(e['n_per_task'].values())} & {delta(e)} & "
                    + ("Yes" if r["ni_holm"][o["label"]]["passes"] else "No") + r" \\")
    main_tex = table(
        r"Fresh-input evaluation of the four-anchor representation at $m=N/4$. "
        r"Differences are score points relative to exact, with paired 95\% bootstrap intervals. "
        r"NI tests the preregistered five-point margin with Holm correction across models. "
        r"Llama/Qwen average five frozen tasks; Mistral averages three (\cref{app:fresh}). "
        r"None meets the margin; task sets must not be conflated with development E4.",
        "tab:fresh_main", "lrcc", r"Model & $n$ & $\Delta$ [95\% CI] & NI", rows)
    (GEN / "fresh_main.tex").write_text("% 此文件由 scripts/analysis/render_fresh.py 生成。\n" + "\n".join(main_tex))

    details = [r"\subsection{Frozen design and completeness}",
        r"The confirmation evaluated fresh inputs on the two development models and on "
        r"Mistral-7B-v0.3, which was not used during development. The main arm was fixed before "
        r"confirmation as the four-anchor mean-remainder representation at $m=N/4$; the progressive "
        r"selector was secondary. A single-anchor arm was additionally evaluated on Mistral. "
        r"No drop-remainder arm was run, so this experiment does not isolate the value of the remainder.", "",
        r"The endpoint is the equal-weight average of per-task paired score differences on a "
        r"model-specific frozen task set, not an input-weighted average. NIAH, FWE, VT, and TREC use "
        r"binary correctness; HotpotQA and 2WikiMQA use answer F1. The task sets were fixed from "
        r"development exact scores or exact-only pilots using a .30 floor. Llama and Qwen use "
        r"FWE, 2WikiMQA, HotpotQA, NIAH, and TREC; Mistral uses HotpotQA, NIAH, and TREC. "
        r"The legacy analysis variable is named E4, but the fresh endpoint contains five or three "
        r"tasks and is distinct from the four-task development endpoint. Absolute averages across "
        r"different models are therefore not on identical task sets.", "",
        r"The confirmation sample sizes were frozen at 817, 818, and 398 inputs for Llama, Qwen, "
        r"and Mistral, respectively; 807, 808, and 368 enter their primary endpoints. "
        r"Each model has ten VT structural-check inputs. Mistral additionally has ten FWE and ten "
        r"2WikiMQA structural-check inputs. These were not promoted into the primary endpoint after "
        r"observing confirmation scores. In particular, Llama's fresh exact 2WikiMQA score falls "
        r"below .30 but remains included, whereas Mistral's rises above .30 but remains excluded.", "",
        r"Synthetic inputs use a new seed and disjoint targets, but retain the development filler "
        r"books; fresh inputs do not mean unseen filler corpora. LongBench questions exclude "
        r"development question IDs. The new TREC task was selected through exact-only pilot "
        r"calibration before confirmation, and pilot inputs were excluded. All arms of one input "
        r"ran in the same process and on the same GPU. Jobs were distributed over four H100 GPUs "
        r"and one H200. Approximation acts in 32-query prefill blocks; decoding is exact over each "
        r"arm's own prefill cache. Gold-answer teacher forcing is a secondary diagnostic, not the "
        r"generated-answer endpoint.", "",
        r"All 6,497 planned input--arm units were recovered: 2,451 Llama, 2,454 Qwen, and "
        r"1,592 Mistral. There were no missing, extra, duplicate, or failed units. Each unit passed "
        r"the runner's structural validation and matched the frozen input hash, source hashes, "
        r"two preregistration-document hashes, gold teacher-forcing setting, and shard assignment. "
        r"The copied CPU analysis code matches the hashes in the frozen binding. The reproducible "
        r"analysis and full per-input provenance are supplied with the supplementary artifacts.", "",
        r"\subsection{Primary endpoint and non-inferiority}",
        r"The registered margin is five score points. We use paired bootstrap resampling within "
        r"each task, 2,000 draws and seed 20260726, then average tasks with equal weights. "
        r"Intervals are percentile 95\% intervals; their lower endpoint is also the one-sided "
        r"97.5\% lower bound. The registered tail quantity is "
        r"$p_{\rm NI}=(1+\#\{b:\Delta_b\leq-0.05\})/2001$. Holm step-down correction is "
        r"applied across the three main model comparisons at one-sided $\alpha=.025$. "
        r"The secondary progressive comparison does not replace the frozen main arm.", ""]
    rows = []
    for m in ORDER:
        o = r["models"][m]
        e, h = o["primary_main_vs_exact"], r["ni_holm"][o["label"]]
        rows.append(f"{NAMES[m]} & {delta(e)} & {h['p_ni']:.4f} & {h['holm_threshold']:.4f} & "
                    + ("Pass" if h["passes"] else "Not met") + r" \\")
    details += table("Registered primary fresh-input comparison, in score points. Intervals and lower bounds "
                     "are unadjusted; the decision uses the registered Holm procedure. The step-down procedure "
                     "stops at its first failure, and all three models fail the five-point criterion.",
                     "tab:fresh_ni", "lcccc", r"Model & $\Delta$ [95\% CI] & $p_{\rm NI}$ & Holm threshold & Margin", rows)
    rows = []
    for m in ORDER:
        o = r["models"][m]
        for arm in o["task_scores"]:
            if arm == "exact":
                e = None
            elif arm == MAIN:
                e = o["primary_main_vs_exact"]
            elif arm == PROG:
                e = o["secondary_vs_exact"]
            else:
                e = o["descriptive"]["single_anchor_vs_exact"]
            rows.append(f"{NAMES[m]} & {ARMS[arm]} & {score(o['task_scores'][arm]['E4_score'])} & "
                        + ("---" if e is None else delta(e)) + r" \\")
    details += table("All evaluated arms on each model's frozen primary task set. Only the four-anchor "
                     "comparison is in the primary three-model non-inferiority family; other arms are secondary or descriptive.",
                     "tab:fresh_allarms", "llrc", r"Model & Arm & Score & $\Delta$ versus exact [95\% CI]", rows)
    gain = r["models"]["mistral"]["descriptive"]["main_minus_single_anchor"]
    details += [r"The confirmation does not establish task preservation: the four-anchor losses are "
                r"7.1, 8.9, and 20.3 points on Llama, Qwen, and Mistral. The new model nevertheless "
                r"retains a benefit from multirow selection: four anchors improve over one by "
                + delta(gain) + r" points on the same frozen three-task endpoint. This improvement "
                r"is descriptive and does not imply equivalence to exact attention or establish a causal "
                r"role for the remainder. It fixes $m$, not arithmetic: Mistral's pair-cost fraction "
                r"increases from .3001 for one anchor to .3934 for four. The progressive selector is not uniformly better than four "
                r"anchors, and neither is near-exact on these fresh inputs.", "",
                r"\subsection{All tasks and registered structural checks}",
                r"The following tables retain every evaluated task and arm. A dagger marks tasks "
                r"excluded from the primary endpoint before confirmation. Scores are on a 0--100 "
                r"scale; confidence intervals are paired differences in score points. Per-task "
                r"intervals are descriptive and do not themselves establish taskwise non-inferiority. "
                r"Each comparison uses the frozen stratified bootstrap; small percentile differences "
                r"between task-only tables and primary-endpoint tables can arise from the registered "
                r"task-order random-number draws.", ""]
    for m in ORDER:
        o = r["models"][m]
        pt = json.loads((OUT / "registered" / f"pertask_stats_{o['run']}.json").read_text())
        rows = []
        arms = [MAIN, PROG] + (["fixed_mean_1/4"] if m == "mistral" else [])
        for task in sorted(o["n_per_task"]):
            name = TASKS[task] + (r"$^\dagger$" if task in o["structure_only"] else "")
            for i, arm in enumerate(arms):
                e = pt["arms"][arm]["per_task"][task]
                de = {"diff": e["diff"], "ci95": [e["lo"], e["hi"]]}
                rows.append(f"{name if i == 0 else ''} & {o['n_per_task'][task] if i == 0 else ''} & "
                            f"{score(o['task_scores']['exact'][task]) if i == 0 else ''} & {ARMS[arm]} & "
                            f"{score(o['task_scores'][arm][task])} & {delta(de)}" + r" \\")
        details += table(f"{o['label']}: every evaluated task and approximate arm. "
                         r"$\dagger$ denotes a frozen structural-check task, not a primary-endpoint task.",
                         f"tab:fresh_tasks_{m}", "lrrlrc", r"Task & $n$ & Exact & Arm & Score & $\Delta$ [95\% CI]", rows)
    details += [r"\subsection{Secondary diagnostics}",
        r"Ceiling tasks were also frozen from the development scores or pilots: NIAH for Llama "
        r"and Mistral, and FWE plus NIAH for Qwen. Their separate secondary margin is ten points, "
        r"with Holm correction within each model. Passing one of these tests does not rescue the "
        r"failed five-point primary endpoint.", ""]
    rows = []
    for m in ORDER:
        o = r["models"][m]
        checks = o["ceiling_checks_main_vs_exact"]
        for task, e in checks["per_task"].items():
            h = checks["holm"][task]
            rows.append(f"{NAMES[m]} & {TASKS[task]} & {delta(e)} & {h['p_ni']:.4f} & "
                        + ("Pass" if h["passes"] else "Not met") + r" \\")
    details += table("Secondary ceiling-task comparisons of four anchors versus exact, with a ten-point margin.",
                     "tab:fresh_ceiling", "llccc", r"Model & Task & $\Delta$ [95\% CI] & $p_{\rm NI}$ & Margin", rows)
    rows = []
    for m in ORDER:
        o = r["models"][m]
        for arm, rel in o["rel_question_mean"].items():
            rows.append(f"{NAMES[m]} & {ARMS[arm]} & {rel:.4f} & {o['cost_frac_mean'][arm]:.4f} & "
                        f"{100*o['gen_identical_to_exact'][arm]:.1f}\\%" + r" \\")
    details += table("Descriptive diagnostics averaged over all evaluated inputs, including structural checks. "
                     r"$\mathrm{rel}_q$ compares approximate and exact attention on the approximate trajectory's "
                     "own states. Pair cost includes the registered key-pair accounting, not wall-clock runtime; "
                     "identical output means identical generated token IDs.",
                     "tab:fresh_diagnostics", "llrrr", r"Model & Arm & $\mathrm{rel}_q$ & Pair cost & Identical", rows)
    for metric, label in (("mean_logprob", "per-token mean"), ("sum_logprob", "answer sum")):
        rows = []
        for m in ORDER:
            o = r["models"][m]
            for arm in o["rel_question_mean"]:
                g = o["gold_loglik"][f"{arm}_minus_exact"]
                for task in ("niah", "vt"):
                    e = g[metric]["per_task"][task]
                    rows.append(f"{NAMES[m]} & {ARMS[arm]} & {TASKS[task]} & {delta(e, 1, 3)}" + r" \\")
        details += table("Gold-answer likelihood differences (arm minus exact), " + label + ". "
                         "Both tasks where teacher forcing was defined are retained. Values are "
                         "log-probabilities, not score points. These are secondary diagnostics and "
                         "were not substituted for generated-answer scores.",
                         f"tab:fresh_gold_{metric}", "lllc", r"Model & Arm & Task & $\Delta$ log-probability [95\% CI]", rows)
    details += [r"\paragraph{Reproduction.} Run \texttt{python3 scripts/analysis/analyze\_fresh.py} "
                r"from the root of the supplementary material with the per-input generation files in place "
                r"(they are omitted from the supplementary material for size; their SHA-256 values are listed "
                r"in its unit manifest). The wrapper validates the frozen unit set, copies units without "
                r"moving or altering sources, calls the hash-matched registered CPU implementation, and "
                r"regenerates these tables. It aborts on validation failure before exporting manuscript "
                r"numbers. No new model execution or GPU computation is involved.", ""]
    (GEN / "fresh_details.tex").write_text("% 此文件由 scripts/analysis/render_fresh.py 生成。\n" + "\n".join(details))


if __name__ == "__main__":
    main()
