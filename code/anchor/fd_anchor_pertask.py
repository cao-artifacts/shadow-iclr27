#!/usr/bin/env python3
"""Re-analysis of end-to-end unit JSONs (plan step S08; merges the former S17).

Reads the per-input unit JSONs written by fd_anchor_run.py (one file per input x arm) and never
touches a GPU or a model. Subcommands:

  pertask     per-task and task-averaged paired differences of one run against a reference arm
              (default `exact`): difference, two-sided 95% percentile interval, one-sided 95% and
              97.5% lower bounds, the smallest non-inferiority margin that would pass at the
              one-sided 2.5% and 5% levels, worse/better/tie counts, per-input SD of the paired
              difference, bootstrap p with Holm correction over the tasks (per-task intervals are
              unadjusted), exact McNemar + Clopper-Pearson for the binary tasks, the floor-task
              sensitivity row (tasks whose reference score is <= --floor removed) and the
              overlap split (--overlap-items, items shared with the operator-level captures).
  pair        arm-against-arm pairing across run directories (aligned by seq_id; the two sides must
              have the same provenance.input_sha256 for every input, otherwise an error): total and
              per-task difference, interval, one-sided bound, identical-gen_text fraction, rel_q
              paired difference when both sides have it, anchor_gate sha (first 8 hex).
  interaction generic 2x2 interaction contrast (a11 - a10) - (a01 - a00), per input, bootstrap
              within task (e.g. (a4 - a1) x (mean - drop)).
  failures    binary-task failure analysis: NIAH failures classified as another needle's number,
              1234567 or other, with a token-subsequence and text search of the predicted number in
              the frozen input (data/wl/<run>/<seq>.npy); FWE hit counts; VT right/wrong; the inputs
              where an arm and the reference disagree; rel_question_mean of failures vs successes
              (means + Mann-Whitney U, descriptive only).
  qrows       question-row error distribution from per_layer[].rel_report / rel_report_max (one value
              per layer and query head): (layer, head) means over inputs, (layer, head, input)
              question-row maxima, per-input rel_question_max; split of the question rows into
              gated rows and the exactly computed final partial block (N mod 32 rows).
  verify_rel  per model x arm min/median/max/count of per_layer[].verify_rel (fp32 dense path on the
              last full block vs bf16 SDPA, relative Frobenius norm).
  all         everything above with the repository defaults, written to --out.

Bootstrap convention (identical to fd_anchor_stats.paired_bootstrap and hence to the archived
summary.json): one numpy default_rng(BOOT_SEED = 20260726) per comparison, tasks visited in sorted
order, one rng.integers(0, n, (2000, n)) draw per task, total = equal-weight mean over tasks, 95%
percentile interval (numpy linear interpolation). Per-task intervals use the same draws as the total.
Every sub-population (floor-task sensitivity, overlap subsets, pairs) starts a fresh rng with the same
seed. Numbers are descriptive; nothing here was pre-registered.

Values in the unit JSONs were rounded to 5 significant digits by anchor_gate (per_layer fields).
Absolute errors and value-RMS-normalised errors cannot be computed from these files (||o_i|| was
not stored).

Usage (repository root; source code/env.sh first or run with python3 directly):
  python3 code/anchor/fd_anchor_pertask.py all --out results/round1/S08
  python3 code/anchor/fd_anchor_pertask.py pertask --run-dir results/e2e_r2/fd_qwen8b_16k \
      [--ref exact] [--arms 'fixed_mean_1/4@a4' ...] [--overlap-items 0-7] [--floor 0.05]
  python3 code/anchor/fd_anchor_pertask.py pair --a 'DIR:fixed_mean_1/8@a4' --b 'DIR:fixed_drop_1/8@a4'
Deterministic: a rerun of `all` is byte-identical.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fd_anchor_stats as S  # noqa: E402  (load_results, by_task, summarize, paired_bootstrap)

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BOOT_SEED = S.BOOT_SEED
B_BOOT = S.B_BOOT
ALPHA = S.ALPHA
PRIMARY = S.PRIMARY
BINARY_TASKS = ("fwe", "niah", "vt")
SYNTH_TASKS = ("fwe", "niah", "vt")
RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
MODEL_LABEL = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
FLOOR_DEFAULT = 0.05
NIAH_DECOY = "1234567"
ROUNDING_NOTE = ("per_layer values (rel_report, rel_report_max, verify_rel) were rounded to 5 "
                 "significant digits by anchor_gate before they were written")
NORM_NOTE = ("absolute errors and value-RMS-normalised errors cannot be computed end to end: the "
             "unit JSONs do not store ||o_i||; the operator-level versions come from the captures "
             "(plan steps S23/S24), the end-to-end version needs the r3 gate (S15) to log ||o_i|| "
             "on question rows in future runs")


# ============================================================================ loading
def arm_file_tag(arm):
    return arm.replace("/", "-").replace("@", "_")


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_units(run_dir, arms=None, keep_layers=False):
    """-> arm -> seq_id -> compact record (everything the analyses below need)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            row = json.load(fh)
        if "arm" not in row or "workload" not in row:
            continue
        arm = row["arm"]
        if arms is not None and arm not in arms:
            continue
        prov = row.get("provenance") or {}
        src = prov.get("source_sha256") or {}
        rec = dict(
            seq_id=row["seq_id"], workload=row["workload"], score=S.metric(row),
            correct=bool(row.get("correct")), partial=float(row.get("partial", 0.0)),
            pred=row.get("pred"), gold=row.get("gold"), gen_text=row.get("gen_text"),
            gen_ids=row.get("gen_ids"), N=row.get("N"), block=int(row.get("block", 32)),
            question_rows=row.get("question_rows"), cost_frac=row.get("cost_frac"),
            rel_q=row.get("rel_question_mean"), rel_q_max=row.get("rel_question_max"),
            input_sha256=prov.get("input_sha256"),
            gate_sha8=(src.get("anchor_gate.py") or "")[:8] or None,
            run_sha8=(src.get("fd_anchor_run.py") or "")[:8] or None,
        )
        if keep_layers:
            pl = row.get("per_layer") or []
            rec["verify_rel"] = [p.get("verify_rel") for p in pl]
            if pl and pl[0].get("rel_report"):
                rec["rel_report"] = np.array([p["rel_report"] for p in pl], dtype=float)
                rec["rel_report_max"] = np.array([p["rel_report_max"] for p in pl], dtype=float)
        out.setdefault(arm, {})[row["seq_id"]] = rec
    return out


def item_index(seq_id):
    m = re.search(r"_(\d+)$", seq_id)
    if not m:
        raise ValueError(f"seq_id without item index: {seq_id}")
    return int(m.group(1))


def parse_items(spec):
    """'0-7' or '0,1,5-7' -> set of ints."""
    items = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            items.update(range(int(a), int(b) + 1))
        else:
            items.add(int(part))
    return items


# ============================================================================ statistics
def boot_by_task(diff_by_task, b=B_BOOT, seed=BOOT_SEED):
    """diff_by_task: task -> 1-D float array (inputs in sorted seq_id order).
    One rng per call, tasks in sorted order (the summary.json convention).
    -> (tasks, per-task means list, per-task boot list, total point, total boot)."""
    rng = np.random.default_rng(seed)
    tasks, means, boots = [], [], []
    for t in sorted(diff_by_task):
        d = np.asarray(diff_by_task[t], dtype=float)
        if len(d) == 0:
            continue
        tasks.append(t)
        means.append(d.mean())
        idx = rng.integers(0, len(d), size=(b, len(d)))
        boots.append(d[idx].mean(axis=1))
    if not tasks:
        return [], [], [], float("nan"), None
    total_boot = np.mean(np.stack(boots, axis=0), axis=0)
    return tasks, means, boots, float(np.mean(means)), total_boot


def interval(point, boot):
    """Percentile interval, one-sided bounds, NI margins, zero flags, bootstrap p."""
    lo, hi = np.percentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    lb95 = float(np.percentile(boot, 100 * ALPHA))
    lo, hi = float(lo), float(hi)
    # two-sided percentile-bootstrap p with the (k + 1) / (B + 1) convention (never exactly 0)
    nb = len(boot)
    p_le = (float(np.sum(boot <= 0.0)) + 1.0) / (nb + 1.0)
    p_ge = (float(np.sum(boot >= 0.0)) + 1.0) / (nb + 1.0)
    return dict(
        diff=float(point), lo=lo, hi=hi,
        lb_one_sided_95=lb95, lb_one_sided_97_5=lo,
        # H0: diff <= -delta is rejected when the one-sided lower bound exceeds -delta, so every
        # margin strictly larger than this value passes (0 = any positive margin passes)
        ni_margin_min_alpha_2_5=max(0.0, -lo), ni_margin_min_alpha_5=max(0.0, -lb95),
        excludes_zero=bool(lo > 0 or hi < 0),
        endpoint_zero=bool(lo == 0.0 or hi == 0.0),
        p_boot=min(1.0, 2.0 * min(p_le, p_ge)),
    )


def holm(pvals):
    """dict key -> p  ->  dict key -> Holm-adjusted p (step-down, monotone)."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m, run, adj = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def binom_two_sided_half(k, n):
    """Exact two-sided binomial test at p = 1/2 (= exact McNemar on b, c with n = b + c)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def clopper_pearson(k, n, alpha=ALPHA):
    from scipy.stats import beta
    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def counts(d):
    d = np.asarray(d, dtype=float)
    return dict(n=int(len(d)), n_worse=int((d < 0).sum()), n_better=int((d > 0).sum()),
                n_tie=int((d == 0).sum()))


def sd(d):
    d = np.asarray(d, dtype=float)
    return float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")


def diffs_by_task(a_rows, b_rows, ids_filter=None):
    """Paired differences a - b per task (inputs in sorted seq_id order)."""
    a_tasks, b_tasks = S.by_task(a_rows), S.by_task(b_rows)
    out = {}
    for t in sorted(set(a_tasks) & set(b_tasks)):
        ids = sorted(set(a_tasks[t]) & set(b_tasks[t]))
        if ids_filter is not None:
            ids = [i for i in ids if ids_filter(i)]
        if ids:
            out[t] = (ids, np.array([a_tasks[t][i] - b_tasks[t][i] for i in ids], dtype=float))
    return out


def compare(a_rows, b_rows, ids_filter=None, tasks=None, per_task=True):
    """Total (task-equal-weight) and per-task paired comparison a - b."""
    dt = diffs_by_task(a_rows, b_rows, ids_filter)
    if tasks is not None:
        dt = {t: v for t, v in dt.items() if t in tasks}
    tlist, means, boots, total, total_boot = boot_by_task({t: v[1] for t, v in dt.items()})
    if not tlist:
        return None
    res = dict(tasks=tlist, total=interval(total, total_boot))
    alld = np.concatenate([dt[t][1] for t in tlist])
    res["total"].update(counts(alld))
    # SE of the equal-weight total from the per-task SDs (for power calculations)
    res["total"]["se_analytic"] = float(math.sqrt(sum(sd(dt[t][1]) ** 2 / len(dt[t][1])
                                                      for t in tlist)) / len(tlist))
    if per_task:
        rows = {}
        for t, m, bt in zip(tlist, means, boots):
            r = interval(m, bt)
            r.update(counts(dt[t][1]))
            r["sd"] = sd(dt[t][1])
            rows[t] = r
        adj = holm({t: rows[t]["p_boot"] for t in rows})
        for t in rows:
            rows[t]["p_boot_holm"] = adj[t]
            rows[t]["excludes_zero_holm_05"] = bool(adj[t] < ALPHA)
        res["per_task"] = rows
    return res


def mcnemar_block(arm_units, ref_units, task):
    ids = sorted(s for s, r in ref_units.items() if r["workload"] == task and s in arm_units)
    a = np.array([bool(arm_units[s]["correct"]) for s in ids])
    e = np.array([bool(ref_units[s]["correct"]) for s in ids])
    b = int((e & ~a).sum())   # reference right, arm wrong
    c = int((~e & a).sum())   # reference wrong, arm right
    n = len(ids)
    return dict(n=n, arm_correct=int(a.sum()), ref_correct=int(e.sum()),
                b_ref_only=b, c_arm_only=c, p_exact=binom_two_sided_half(b, b + c),
                cp_arm=clopper_pearson(int(a.sum()), n), cp_ref=clopper_pearson(int(e.sum()), n),
                cp_arm_only_share=clopper_pearson(c, b + c) if b + c else None)


# ============================================================================ pertask
def pertask(run_dir, ref="exact", arms=None, overlap_items=None, floor=FLOOR_DEFAULT,
            summary_path=None):
    data, meta = S.load_results(run_dir)
    units = load_units(run_dir)
    if ref not in data:
        raise SystemExit(f"reference arm {ref!r} not in {run_dir}")
    arms = [a for a in sorted(data, key=S.arm_sort_key) if a != ref] if not arms else list(arms)
    for a in arms:
        if a not in data:
            raise SystemExit(f"arm {a!r} not in {run_dir}")
    ref_sum = S.summarize(data[ref])
    floor_tasks = sorted(t for t, v in ref_sum["per_task"].items() if v <= floor)
    summ = None
    if summary_path is None and ref == "exact":
        cand = os.path.join(run_dir, "summary.json")
        summary_path = cand if os.path.isfile(cand) else None
    if summary_path:
        with open(summary_path, encoding="utf-8") as fh:
            summ = {r["arm"]: r for r in json.load(fh)}
    out = dict(run=os.path.basename(os.path.normpath(run_dir)), ref=ref,
               ref_per_task=ref_sum["per_task"], ref_total=ref_sum["total"],
               floor=floor, floor_tasks=floor_tasks,
               overlap_items=(f"{min(overlap_items)}-{max(overlap_items)}"
                              if overlap_items else None),
               arms={})
    checks = []
    for arm in arms:
        s = S.summarize(data[arm])
        res = compare(data[arm], data[ref])
        # bitwise check against fd_anchor_stats and (for ref == exact) the archived summary.json
        pb = S.paired_bootstrap(data[arm], data[ref])
        same_stats = all(pb[k] == res["total"][k] for k in ("diff", "lo", "hi"))
        chk = dict(arm=arm, fd_anchor_stats_bitwise=bool(same_stats))
        if summ is not None and arm in summ:
            sr = summ[arm]
            chk["summary_json_bitwise"] = bool(
                all(sr[k] == res["total"][k] for k in ("diff", "lo", "hi"))
                and sr["total"] == s["total"] and sr["per_task"] == s["per_task"])
        checks.append(chk)
        row = dict(arm_per_task=s["per_task"], arm_total=s["total"], n=s["n"],
                   selector=meta.get(arm, {}).get("selector"),
                   remainder=meta.get(arm, {}).get("remainder"),
                   level=meta.get(arm, {}).get("level"),
                   gate_sha8=sorted({u["gate_sha8"] for u in units[arm].values()} - {None}),
                   **res)
        row["mcnemar"] = {t: mcnemar_block(units[arm], units[ref], t)
                          for t in BINARY_TASKS if t in row["per_task"]}
        adj = holm({t: v["p_exact"] for t, v in row["mcnemar"].items()})
        for t in row["mcnemar"]:
            row["mcnemar"][t]["p_exact_holm_binary"] = adj[t]
        if floor_tasks:
            keep = [t for t in res["tasks"] if t not in floor_tasks]
            fs = compare(data[arm], data[ref], tasks=keep, per_task=False)
            row["floor_sensitivity"] = dict(dropped=floor_tasks, tasks=keep, **fs["total"])
        if overlap_items:
            inside = compare(data[arm], data[ref], per_task=True,
                             ids_filter=lambda i: item_index(i) in overlap_items)
            outside = compare(data[arm], data[ref], per_task=True,
                              ids_filter=lambda i: item_index(i) not in overlap_items)
            row["overlap_split"] = dict(
                inside=dict(total=inside["total"],
                            per_task={t: {k: v[k] for k in ("diff", "lo", "hi", "n")}
                                      for t, v in inside["per_task"].items()}),
                outside=dict(total=outside["total"],
                             per_task={t: {k: v[k] for k in ("diff", "lo", "hi", "n")}
                                       for t, v in outside["per_task"].items()}))
        out["arms"][arm] = row
    out["checks"] = checks
    return out


def _f(x, nd=4):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def _ci(r, nd=4):
    flag = ""
    if r.get("excludes_zero"):
        flag = " *"
    elif r.get("endpoint_zero"):
        flag = " (0)"
    return f"[{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]{flag}"


def render_pertask_md(results):
    L = ["# Per-task paired differences against exact attention (e2e_r2)", "",
         "Generated by `code/anchor/fd_anchor_pertask.py all` (plan step S08). Paired difference = "
         "arm - reference on the same input; 95% percentile interval from 2000 resamples of inputs "
         "within task, seed 20260726, tasks drawn in sorted order (identical to `summary.json`). "
         "`*` = interval excludes 0 (lo > 0 or hi < 0); `(0)` = an endpoint is exactly 0. Per-task "
         "intervals are **unadjusted**; `p_Holm` is the Holm adjustment over the five per-task "
         "bootstrap p values of that arm. LB95 = one-sided 95% lower bound (5th percentile); "
         "`NI 2.5%` / `NI 5%` = smallest non-inferiority margin that passes at the one-sided 2.5% / "
         "5% level (every larger margin passes). McNemar: b = exact right and arm wrong, c = the "
         "reverse, exact two-sided p (Holm over the three binary tasks in brackets). Descriptive only; "
         "no margin was fixed in advance.", ""]
    for run, res in results.items():
        L += [f"## {MODEL_LABEL.get(run, run)} (`{run}`)", "",
              "Exact reference: " + ", ".join(f"{t} {v:.3f}" for t, v in sorted(res['ref_per_task'].items()))
              + f"; total {res['ref_total']:.4f}. Floor tasks (exact <= {res['floor']}): "
              + (", ".join(res["floor_tasks"]) or "none") + ".", ""]
        for arm, row in res["arms"].items():
            L += [f"### `{arm}` (anchor_gate {', '.join(row['gate_sha8'])})", "",
                  "| task | n | exact | arm | diff | 95% CI | LB95 | NI 2.5% | NI 5% | worse/better/tie | SD | p_boot | p_Holm | McNemar b/c, p |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for t, r in row["per_task"].items():
                mc = row["mcnemar"].get(t)
                mcs = (f"{mc['b_ref_only']}/{mc['c_arm_only']}, {mc['p_exact']:.4g} "
                       f"[{mc['p_exact_holm_binary']:.4g}]") if mc else "-"
                L.append(f"| {t} | {r['n']} | {res['ref_per_task'][t]:.4f} | {row['arm_per_task'][t]:.4f} | "
                         f"{r['diff']:+.4f} | {_ci(r)} | {r['lb_one_sided_95']:+.4f} | "
                         f"{r['ni_margin_min_alpha_2_5']:.4f} | {r['ni_margin_min_alpha_5']:.4f} | "
                         f"{r['n_worse']}/{r['n_better']}/{r['n_tie']} | {r['sd']:.4f} | "
                         f"{r['p_boot']:.4g} | {r['p_boot_holm']:.4g} | {mcs} |")
            t = row["total"]
            L.append(f"| **total** | {t['n']} | {res['ref_total']:.4f} | {row['arm_total']:.4f} | "
                     f"**{t['diff']:+.5f}** | {_ci(t, 5)} | {t['lb_one_sided_95']:+.4f} | "
                     f"{t['ni_margin_min_alpha_2_5']:.4f} | {t['ni_margin_min_alpha_5']:.4f} | "
                     f"{t['n_worse']}/{t['n_better']}/{t['n_tie']} | se {t['se_analytic']:.4f} | "
                     f"{t['p_boot']:.4g} | - | - |")
            fs = row.get("floor_sensitivity")
            if fs:
                L.append(f"| total without {'+'.join(fs['dropped'])} | {fs['n']} | | | {fs['diff']:+.4f} | "
                         f"{_ci(fs)} | {fs['lb_one_sided_95']:+.4f} | {fs['ni_margin_min_alpha_2_5']:.4f} | "
                         f"{fs['ni_margin_min_alpha_5']:.4f} | {fs['n_worse']}/{fs['n_better']}/{fs['n_tie']} | "
                         f"se {fs['se_analytic']:.4f} | {fs['p_boot']:.4g} | - | - |")
            ov = row.get("overlap_split")
            if ov:
                for nm, lab in (("inside", f"items {res['overlap_items']}"), ("outside", "other items")):
                    o = ov[nm]["total"]
                    L.append(f"| total, {lab} | {o['n']} | | | {o['diff']:+.4f} | {_ci(o)} | "
                             f"{o['lb_one_sided_95']:+.4f} | {o['ni_margin_min_alpha_2_5']:.4f} | "
                             f"{o['ni_margin_min_alpha_5']:.4f} | {o['n_worse']}/{o['n_better']}/{o['n_tie']} | "
                             f"se {o['se_analytic']:.4f} | {o['p_boot']:.4g} | - | - |")
            cp = "; ".join(f"{tk}: arm {m['arm_correct']}/{m['n']} CP [{m['cp_arm'][0]:.3f}, {m['cp_arm'][1]:.3f}], "
                           f"exact {m['ref_correct']}/{m['n']} CP [{m['cp_ref'][0]:.3f}, {m['cp_ref'][1]:.3f}]"
                           for tk, m in row["mcnemar"].items())
            L += ["", f"Clopper-Pearson 95%: {cp}.", ""]
        L += ["Checks: " + "; ".join(
            f"{c['arm']} fd_anchor_stats {'==' if c['fd_anchor_stats_bitwise'] else '!='}"
            + (f", summary.json {'==' if c.get('summary_json_bitwise') else '!='}"
               if "summary_json_bitwise" in c else "") for c in res["checks"]) + " (bitwise).", ""]
    return "\n".join(L) + "\n"


# ============================================================================ pair
def pair(a_units, b_units, a_label="a", b_label="b", require_same_ids=True, rng_task_order=None):
    """Arm-against-arm pairing a - b by seq_id; input_sha256 must match for every input."""
    ids_a, ids_b = set(a_units), set(b_units)
    if require_same_ids and ids_a != ids_b:
        raise ValueError(f"seq_id sets differ: {len(ids_a - ids_b)} only in {a_label}, "
                         f"{len(ids_b - ids_a)} only in {b_label}")
    ids = sorted(ids_a & ids_b)
    bad = [s for s in ids if a_units[s]["input_sha256"] is None
           or a_units[s]["input_sha256"] != b_units[s]["input_sha256"]]
    if bad:
        raise ValueError(f"input_sha256 differs (or is missing) for {len(bad)} inputs, e.g. {bad[:3]}")
    wl_bad = [s for s in ids if a_units[s]["workload"] != b_units[s]["workload"]]
    if wl_bad:
        raise ValueError(f"workload differs for {wl_bad[:3]}")
    a_rows = {s: a_units[s] for s in ids}
    b_rows = {s: b_units[s] for s in ids}
    res = compare(a_rows, b_rows)
    same = [a_rows[s]["gen_text"] == b_rows[s]["gen_text"] for s in ids]
    res["same_gen_text"] = float(np.mean(same))
    res["same_gen_text_count"] = int(sum(same))
    res["same_gen_text_per_task"] = {
        t: float(np.mean([a_rows[s]["gen_text"] == b_rows[s]["gen_text"]
                          for s in ids if a_rows[s]["workload"] == t])) for t in res["tasks"]}
    res["n"] = len(ids)
    res["a"], res["b"] = a_label, b_label
    for side, rows in (("a", a_rows), ("b", b_rows)):
        cf = [rows[s].get("cost_frac") for s in ids]
        res[f"cost_frac_{side}"] = float(np.mean(cf)) if all(c is not None for c in cf) else None
    res["gate_sha8_a"] = sorted({a_rows[s]["gate_sha8"] for s in ids} - {None})
    res["gate_sha8_b"] = sorted({b_rows[s]["gate_sha8"] for s in ids} - {None})
    if all(a_rows[s]["rel_q"] is not None and b_rows[s]["rel_q"] is not None for s in ids):
        rq = {s: dict(workload=a_rows[s]["workload"], score=a_rows[s]["rel_q"]) for s in ids}
        rq_b = {s: dict(workload=b_rows[s]["workload"], score=b_rows[s]["rel_q"]) for s in ids}
        rc = compare(rq, rq_b, per_task=False)
        res["rel_q"] = dict(a_mean=float(np.mean([a_rows[s]["rel_q"] for s in ids])),
                            b_mean=float(np.mean([b_rows[s]["rel_q"] for s in ids])),
                            diff=rc["total"]["diff"], lo=rc["total"]["lo"], hi=rc["total"]["hi"],
                            note="task-equal-weight paired difference a - b of rel_question_mean")
    else:
        res["rel_q"] = None
    if rng_task_order:
        # the same bootstrap with the tasks drawn in another order (only to explain scratch numbers)
        dt = diffs_by_task(a_rows, b_rows)
        rng = np.random.default_rng(BOOT_SEED)
        boots = []
        for t in rng_task_order:
            if t in dt:
                d = dt[t][1]
                boots.append(d[rng.integers(0, len(d), size=(B_BOOT, len(d)))].mean(axis=1))
        tb = np.mean(np.stack(boots), axis=0)
        lo, hi = np.percentile(tb, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        res["alt_rng_order"] = dict(order=list(rng_task_order), lo=float(lo), hi=float(hi))
    return res


def identity_check(a_units, b_units):
    """Input-by-input comparison of two runs of the same arm (e.g. exact in two rounds)."""
    ids = sorted(set(a_units) & set(b_units))
    sha_same = all(a_units[s]["input_sha256"] == b_units[s]["input_sha256"] for s in ids)
    gen = [s for s in ids if a_units[s]["gen_text"] != b_units[s]["gen_text"]]
    sc = [s for s in ids if a_units[s]["score"] != b_units[s]["score"]]
    return dict(n=len(ids), input_sha256_identical=bool(sha_same),
                gen_text_differs=len(gen), gen_text_differs_ids=gen,
                score_differs=len(sc), score_differs_ids=sc,
                score_diffs={s: b_units[s]["score"] - a_units[s]["score"] for s in sc})


def interaction_2x2(a11, a10, a01, a00, require_same_sha=True):
    """(a11 - a10) - (a01 - a00) per input; task-internal bootstrap (summary convention).
    Each argument: seq_id -> dict(workload, score[, input_sha256]). E.g. a11 = mean@a4,
    a10 = mean@a1, a01 = drop@a4, a00 = drop@a1 gives (a4 - a1) x (mean - drop)."""
    ids = sorted(set(a11) & set(a10) & set(a01) & set(a00))
    if not ids or any(len(x) != len(ids) for x in (a11, a10, a01, a00)):
        raise ValueError("the four arms must cover the same seq_ids")
    if require_same_sha:
        for s in ids:
            shas = {x[s].get("input_sha256") for x in (a11, a10, a01, a00)}
            if len(shas) != 1 or None in shas:
                raise ValueError(f"input_sha256 differs or is missing for {s}")
    rows = {s: dict(workload=a11[s]["workload"],
                    score=(a11[s]["score"] - a10[s]["score"]) - (a01[s]["score"] - a00[s]["score"]))
            for s in ids}
    zero = {s: dict(workload=r["workload"], score=0.0) for s, r in rows.items()}
    return compare(rows, zero)


def seed_spread(a_rows, b_rows, n_seeds=100):
    """SD of the total-score interval endpoints over seeds BOOT_SEED+1 .. BOOT_SEED+n_seeds."""
    dt = {t: v[1] for t, v in diffs_by_task(a_rows, b_rows).items()}
    los, his = [], []
    for k in range(1, n_seeds + 1):
        _, _, _, _, tb = boot_by_task(dt, seed=BOOT_SEED + k)
        lo, hi = np.percentile(tb, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        los.append(lo)
        his.append(hi)
    los, his = np.array(los), np.array(his)
    return dict(n_seeds=n_seeds, lo_sd=float(np.std(los, ddof=1)), hi_sd=float(np.std(his, ddof=1)),
                lo_range=[float(los.min()), float(los.max())], hi_range=[float(his.min()), float(his.max())],
                share_excludes_zero=float(np.mean((los > 0) | (his < 0))))


def remainder_vs_drop(repo):
    groups = [
        ("e2e_round1", os.path.join(repo, "results", "context", "e2e_round1"),
         "fixed_mean_1/128", "fixed_drop_1/128", "1/128", "single block-first anchor"),
        ("e2e_round1", os.path.join(repo, "results", "context", "e2e_round1"),
         "fixed_mean_1/32", "fixed_drop_1/32", "1/32", "single block-first anchor"),
        ("e2e_r2", os.path.join(repo, "results", "e2e_r2"),
         "fixed_mean_1/8@a4", "fixed_drop_1/8@a4", "1/8@a4", "four anchors (rows 0, 10, 21, 31)"),
    ]
    out = dict(groups=[], exact_cross_round={}, notes=[
        "difference = mean (zero-order remainder kept) - drop (unselected keys dropped), same set, same m",
        "e2e_round1 was produced by anchor_gate 07d55da4 / fd_anchor_run dfb0bf80, a code version "
        "that is no longer available (outputs and hashes are archived in results/context/e2e_round1); "
        "its units have no rel_question_mean",
        "intervals use the formal RNG order (tasks sorted, as summary.json); alt_rng_order repeats "
        "the bootstrap with the tasks drawn in fd_anchor_stats.TASK_ORDER (the order of the "
        "review-1 scratch script); seed_spread gives the standard deviation of the interval "
        "endpoints over 100 other seeds (Monte Carlo error of a 2000-draw percentile interval)"])
    cache = {}
    for rnd, root, a, b, m, sel in groups:
        for run in RUNS:
            key = (root, run)
            if key not in cache:
                need = {"exact"} | {x for g in groups if g[1] == root for x in (g[2], g[3])}
                cache[key] = load_units(os.path.join(root, run), arms=need)
            U = cache[key]
            res = pair(U[a], U[b], a, b, rng_task_order=S.TASK_ORDER)
            res.update(round=rnd, run=run, model=MODEL_LABEL[run], m=m, selector=sel)
            res["seed_spread"] = seed_spread(U[a], U[b])
            out["groups"].append(res)
    for run in RUNS:
        r1 = cache[(groups[0][1], run)]["exact"]
        r2 = cache[(groups[2][1], run)]["exact"]
        out["exact_cross_round"][run] = identity_check(r1, r2)
    return out


def render_rvd_md(res):
    L = ["# Remainder against drop at the same m (same exact set)", "",
         "Generated by `code/anchor/fd_anchor_pertask.py all` (plan step S08). "
         "diff = total score with the zero-order remainder kept minus the total with the unselected keys "
         "dropped, paired by input (input_sha256 checked). 95% percentile interval, 2000 resamples within "
         "task, seed 20260726, tasks in sorted order; LB95 = one-sided 95% lower bound. `*` = interval "
         "excludes 0.", ""]
    for n in res["notes"]:
        L.append(f"- {n}")
    L += ["", "| round | anchor_gate | model | m | diff | 95% CI | LB95 | same gen_text | cost mean / drop | rel_q mean vs drop | TASK_ORDER CI | endpoint SD over 100 seeds; share of seeds whose CI excludes 0 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        t = g["total"]
        rq = g["rel_q"]
        rqs = (f"{rq['a_mean']:.4f} vs {rq['b_mean']:.4f} (diff {rq['diff']:+.4f} "
               f"[{rq['lo']:+.4f}, {rq['hi']:+.4f}])") if rq else "not logged"
        alt = g.get("alt_rng_order")
        L.append(f"| {g['round']} | {','.join(g['gate_sha8_a'])} | {g['model']} | {g['m']} | "
                 f"{t['diff']:+.4f} | {_ci(t)} | {t['lb_one_sided_95']:+.4f} | "
                 f"{g['same_gen_text']:.3f} ({g['same_gen_text_count']}/{g['n']}) | "
                 f"{g['cost_frac_a']:.4f} / {g['cost_frac_b']:.4f} | {rqs} | "
                 f"[{alt['lo']:+.4f}, {alt['hi']:+.4f}] | {g['seed_spread']['lo_sd']:.4f} / "
                 f"{g['seed_spread']['hi_sd']:.4f}; excludes 0 in {g['seed_spread']['share_excludes_zero']:.2f} |")
    L += ["", "Per task (diff [95% CI], unadjusted):", "",
          "| round | model | m | " + " | ".join(sorted(PRIMARY)) + " |",
          "|---|---|---|" + "---|" * len(PRIMARY)]
    for g in res["groups"]:
        cells = []
        for t in sorted(PRIMARY):
            r = g["per_task"].get(t)
            cells.append(f"{r['diff']:+.4f} {_ci(r)}" if r else "-")
        L.append(f"| {g['round']} | {g['model']} | {g['m']} | " + " | ".join(cells) + " |")
    L += ["", "## Exact arm, round 1 against round 2 (same inputs)", ""]
    for run, c in res["exact_cross_round"].items():
        L.append(f"- {MODEL_LABEL[run]}: input_sha256 identical {c['input_sha256_identical']}; "
                 f"gen_text differs {c['gen_text_differs']}/{c['n']} "
                 f"({', '.join(c['gen_text_differs_ids']) or '-'}); score differs {c['score_differs']}/{c['n']} "
                 f"({', '.join(f'{k} {v:+.3f}' for k, v in c['score_diffs'].items()) or '-'})")
    return "\n".join(L) + "\n"


# ============================================================================ failures
def find_tokenizer(run):
    """Local tokenizer.json with the model's vocabulary (verified against gen_ids afterwards)."""
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    pats = {"fd_qwen8b_16k": ["models--Qwen--Qwen3-8B-Base", "models--Qwen--Qwen3-8B",
                              "models--Qwen--Qwen3-*"],
            "fd_llama3b_16k": ["models--unsloth--Llama-3.2-3B", "models--meta-llama--Llama-3.2-3B",
                               "models--unsloth--Llama-3.2-*", "models--meta-llama--Llama-3.2-*"]}
    for pat in pats.get(run, []):
        for d in sorted(glob.glob(os.path.join(hub, pat))):
            for tj in sorted(glob.glob(os.path.join(d, "snapshots", "*", "tokenizer.json"))):
                return tj
    return None


def tokenizer_label(path):
    m = re.search(r"models--([^/]+)/snapshots/([0-9a-f]+)/", path or "")
    return f"{m.group(1).replace('--', '/')}@{m.group(2)[:12]}" if m else None


def _cleanup(s):
    """transformers' clean_up_tokenization (applied by the Llama-3 tokenizer on decode)."""
    return (s.replace(" .", ".").replace(" ?", "?").replace(" !", "!").replace(" ,", ",")
            .replace(" ' ", "'").replace(" n't", "n't").replace(" 'm", "'m").replace(" 's", "'s")
            .replace(" 've", "'ve").replace(" 're", "'re"))


def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)


def contains_subseq(hay, needle):
    hay = np.asarray(hay)
    needle = np.asarray(needle)
    n = len(needle)
    if n == 0 or n > len(hay):
        return False
    cand = np.nonzero(hay[: len(hay) - n + 1] == needle[0])[0]
    return any(np.array_equal(hay[i:i + n], needle) for i in cand)


def number_in_input(ids, number, encode=None, decode=None):
    """Is the digit string `number` in the input? Token-subsequence search of its encodings
    (with and without a leading space) and a digit-boundary text search of the decoded input."""
    res = dict(number=number, in_tokens=None, in_text=None)
    if encode is not None:
        cands = [encode(number), encode(" " + number)]
        res["in_tokens"] = bool(any(contains_subseq(ids, c) for c in cands if len(c)))
    if decode is not None:
        txt = decode(list(map(int, ids)))
        res["in_text"] = bool(re.search(r"(?<!\d)" + re.escape(number) + r"(?!\d)", txt))
    return res


def classify_niah(pred, meta_row):
    needles = {str(v) for v in (meta_row.get("needles") or {}).values()}
    gold = str(meta_row.get("answer"))
    if pred == gold:
        return "correct"
    if pred in needles:
        return "other_needle"
    if pred == NIAH_DECOY:
        return NIAH_DECOY
    return "other"


def mwu(x, y):
    from scipy.stats import mannwhitneyu
    if len(x) == 0 or len(y) == 0:
        return None
    r = mannwhitneyu(x, y, alternative="two-sided")
    return dict(U=float(r.statistic), p=float(r.pvalue))


def failures(run_dir, wl_dir, ref="exact", arms=None, tokenizer_path=None):
    units = load_units(run_dir)
    run = os.path.basename(os.path.normpath(run_dir))
    with open(os.path.join(wl_dir, "meta.json"), encoding="utf-8") as fh:
        meta = {m["seq_id"]: m for m in json.load(fh)}
    tok = load_tokenizer(tokenizer_path) if tokenizer_path else None
    tok_info = dict(label=tokenizer_label(tokenizer_path), verified=None)
    encode = decode = None
    if tok is not None:
        n_ok = n_all = 0
        for arm_units in units.values():
            for u in arm_units.values():
                if u["gen_ids"] is None:
                    continue
                n_all += 1
                d = tok.decode(u["gen_ids"], skip_special_tokens=True)
                n_ok += int(d == u["gen_text"] or _cleanup(d) == u["gen_text"])
        tok_info["verified"] = dict(gen_ids_decode_match=n_ok, units=n_all,
                                    rule="decode(gen_ids) == gen_text, raw or after transformers' "
                                         "clean_up_tokenization")
        encode = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
        decode = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731
    arms = [a for a in sorted(units, key=S.arm_sort_key)] if not arms else list(arms)
    ids_cache = {}

    def input_ids(seq):
        if seq not in ids_cache:
            path = os.path.join(wl_dir, seq + ".npy")
            ids_cache[seq] = (np.load(path), _sha_file(path))
        return ids_cache[seq]

    out = dict(run=run, ref=ref, tokenizer=tok_info, arms={},
               notes=["fail = the arm's answer is wrong; success = right; discordant = the arm and "
                      "the reference disagree", "Mann-Whitney U is descriptive only",
                      "FWE hits = round(3 * partial) = number of the three gold words in the answer; "
                      "correct additionally needs exactly those three distinct words"])
    for arm in arms:
        A = units[arm]
        R = units[ref]
        row = {}
        for task in BINARY_TASKS:
            ids = sorted(s for s, u in A.items() if u["workload"] == task)
            if not ids:
                continue
            fail = [s for s in ids if not A[s]["correct"]]
            succ = [s for s in ids if A[s]["correct"]]
            disc = [dict(seq_id=s, ref_correct=R[s]["correct"], arm_correct=A[s]["correct"],
                         ref_pred=R[s]["pred"], arm_pred=A[s]["pred"], gold=A[s]["gold"])
                    for s in ids if A[s]["correct"] != R[s]["correct"]]
            t = dict(n=len(ids), n_fail=len(fail), n_success=len(succ),
                     n_ref_right_arm_wrong=sum(1 for d in disc if d["ref_correct"]),
                     n_ref_wrong_arm_right=sum(1 for d in disc if d["arm_correct"]),
                     discordant=disc)
            if task == "niah":
                cls = []
                for s in fail:
                    pred = A[s]["pred"] or ""
                    c = classify_niah(pred, meta[s])
                    rec = dict(seq_id=s, pred=pred, gold=A[s]["gold"], cls=c,
                               ref_correct=R[s]["correct"])
                    ids_np, sha = input_ids(s)
                    rec["input_sha_matches_unit"] = bool(sha == A[s]["input_sha256"])
                    if re.fullmatch(r"\d+", pred):
                        rec.update(number_in_input(ids_np, pred, encode, decode))
                    dec = number_in_input(ids_np, NIAH_DECOY, encode, decode)
                    rec["decoy_in_tokens"], rec["decoy_in_text"] = dec["in_tokens"], dec["in_text"]
                    if c == "other" and pred:
                        nd = {str(v): k for k, v in meta[s]["needles"].items()}
                        pre = sorted(k for v, k in nd.items() if v.startswith(pred) and v != pred)
                        rec["proper_prefix_of"] = pre
                    if c == "other_needle":
                        rec["needle_of"] = sorted(k for k, v in meta[s]["needles"].items()
                                                  if str(v) == pred)
                    cls.append(rec)
                t["failures"] = cls
                t["decoy_in_any_failed_input"] = (
                    None if any(r["decoy_in_text"] is None for r in cls)
                    else bool(any(r["decoy_in_text"] or r["decoy_in_tokens"] for r in cls)))
                for scope, sel in (("all_failures", lambda r: True),
                                   ("ref_right_arm_wrong", lambda r: r["ref_correct"])):
                    t.setdefault("class_counts", {})[scope] = {
                        k: sum(1 for r in cls if sel(r) and r["cls"] == k)
                        for k in ("other_needle", NIAH_DECOY, "other")}
            if task == "fwe":
                hits = {s: int(round(3 * A[s]["partial"])) for s in ids}
                t["hits_hist_fail"] = {str(h): sum(1 for s in fail if hits[s] == h) for h in range(4)}
                t["hits_hist_all"] = {str(h): sum(1 for s in ids if hits[s] == h) for h in range(4)}
                t["wrong_with_all_three_words"] = [dict(seq_id=s, pred=A[s]["pred"]) for s in fail
                                                   if hits[s] == 3]
                for d in disc:
                    d["ref_hits"] = int(round(3 * R[d["seq_id"]]["partial"]))
                    d["arm_hits"] = hits[d["seq_id"]]
            if all(A[s]["rel_q"] is not None for s in ids):
                fq = [A[s]["rel_q"] for s in fail]
                sq = [A[s]["rel_q"] for s in succ]
                dq = [A[d["seq_id"]]["rel_q"] for d in disc if d["ref_correct"]]
                t["rel_q"] = dict(
                    fail_mean=float(np.mean(fq)) if fq else None,
                    success_mean=float(np.mean(sq)) if sq else None,
                    ref_right_arm_wrong_mean=float(np.mean(dq)) if dq else None,
                    mwu_fail_vs_success=mwu(fq, sq),
                    mwu_ref_right_arm_wrong_vs_success=mwu(dq, sq))
            row[task] = t
        out["arms"][arm] = row
    return out


def render_failures_md(results):
    L = ["# Binary-task failures (NIAH, FWE, VT)", "",
         "Generated by `code/anchor/fd_anchor_pertask.py all` (plan step S08). fail = the arm answers "
         "wrong; discordant = the arm and exact disagree. NIAH failures are classified as the number of "
         "another needle in the same input, the decoy-like 1234567, or other; `in input` = the predicted "
         "digit string occurs in the frozen input (token-subsequence search of its encodings, and a "
         "digit-boundary search of the decoded text). rel_q = rel_question_mean of the unit; "
         "Mann-Whitney U is descriptive only.", ""]
    for run, res in results.items():
        tk = res["tokenizer"]
        v = tk.get("verified") or {}
        L += [f"## {MODEL_LABEL.get(run, run)} (`{run}`)", "",
              f"Tokenizer: {tk.get('label') or 'not available (token search skipped)'}"
              + (f"; decode(gen_ids) reproduces gen_text for {v['gen_ids_decode_match']}/{v['units']} units."
                 if v else "."), "",
              "| arm | task | fail/n | exact right, arm wrong | exact wrong, arm right | NIAH classes (all fails; discordant) | rel_q fail vs success (MWU p) |",
              "|---|---|---|---|---|---|---|"]
        for arm, row in res["arms"].items():
            for task, t in row.items():
                cc = ""
                if task == "niah":
                    a, d = t["class_counts"]["all_failures"], t["class_counts"]["ref_right_arm_wrong"]
                    cc = (f"needle {a['other_needle']}, 1234567 {a[NIAH_DECOY]}, other {a['other']}; "
                          f"needle {d['other_needle']}, 1234567 {d[NIAH_DECOY]}, other {d['other']}")
                elif task == "fwe":
                    cc = ("hits of fails " + "/".join(str(t["hits_hist_fail"][str(h)]) for h in range(4))
                          + " (0/1/2/3 words); wrong with all 3 words: "
                          + str(len(t["wrong_with_all_three_words"])))
                rq = t.get("rel_q")
                rqs = "-"
                if rq and rq["fail_mean"] is not None and rq["success_mean"] is not None:
                    p = rq["mwu_fail_vs_success"]["p"] if rq["mwu_fail_vs_success"] else float("nan")
                    rqs = f"{rq['fail_mean']:.4f} vs {rq['success_mean']:.4f} (p {p:.3g})"
                L.append(f"| {arm} | {task} | {t['n_fail']}/{t['n']} | {t['n_ref_right_arm_wrong']} | "
                         f"{t['n_ref_wrong_arm_right']} | {cc} | {rqs} |")
        L += ["", "NIAH failures of the four-anchor arm at m = N/4 and of the single-anchor arm, one by one "
              "('in input: tokens' can be true for a short digit string that occurs inside a longer "
              "number; 'text' requires digit boundaries):", ""]
        for arm in ("fixed_mean_1/4@a4", "fixed_mean_1/4"):
            t = res["arms"].get(arm, {}).get("niah")
            if not t:
                continue
            L.append(f"- `{arm}`: 1234567 occurs in "
                     + ("none" if t["decoy_in_any_failed_input"] is False else "some or unknown")
                     + f" of the {len(t['failures'])} failed inputs")
            for r in t["failures"]:
                L.append(f"- `{arm}` {r['seq_id']}: pred {r['pred']} (gold {r['gold']}), {r['cls']}"
                         + (f" [{', '.join(r['needle_of'])}]" if r.get("needle_of") else "")
                         + (f"; proper prefix of the {'/'.join(r['proper_prefix_of'])} number"
                            if r.get("proper_prefix_of") else "")
                         + (f"; in input: tokens {r.get('in_tokens')}, text {r.get('in_text')}"
                            if "in_text" in r else "")
                         + f"; 1234567 in input: {r.get('decoy_in_text')}"
                         + ("" if r["ref_correct"] else ", exact also wrong"))
        L.append("")
    return "\n".join(L) + "\n"


# ============================================================================ qrows
def _pct(x, qs):
    x = np.asarray(x, dtype=float)
    return {f"p{q:g}": float(np.percentile(x, q)) for q in qs}


def question_row_split(u):
    """(n_q, n_exact, n_gated) of the question rows of one unit: rows of the first block and of
    the final partial block (N mod block rows) are computed with exact attention in every arm."""
    q0, n = int(u["question_rows"][0]), int(u["question_rows"][1])
    blk = int(u["block"])
    nb_full = n // blk
    rows = np.arange(q0, n)
    exact = (rows < blk) | (rows >= nb_full * blk)
    return len(rows), int(exact.sum()), int((~exact).sum())


def qrows(run_dir, arms=None):
    units = load_units(run_dir, keep_layers=True)
    run = os.path.basename(os.path.normpath(run_dir))
    arms = [a for a in sorted(units, key=S.arm_sort_key)
            if a != "exact" and any("rel_report" in u for u in units[a].values())] if not arms else arms
    out = dict(run=run, notes=[ROUNDING_NOTE, NORM_NOTE,
                               "rel = ||o_hat - o|| / max(||o||, 1e-9) per row against bf16 SDPA on the "
                               "layer's own inputs; rel_report = mean over the question rows, "
                               "rel_report_max = max over them, one value per (layer, query head)",
                               "question rows: from question_start (synthetic tasks) or the last 48 "
                               "tokens (LongBench); the final N mod 32 rows (LongBench only) are computed "
                               "with exact attention in both gated arms, so their error is the bf16 "
                               "floor. gated-row rel_q: 'upper' sets the exact rows' error to 0 "
                               "(rigorous upper bound on the gated-row mean), 'proxy' sets it to the "
                               "layer's verify_rel (same fp32 dense path on the last full block), "
                               "'lower' to the head's question-row maximum (rigorous lower bound)",
                               "the split is exact for fixed-selector arms; tail-selector arms can also "
                               "fall back to dense on gated blocks, which is not logged per block"],
               arms={})
    for arm in arms:
        U = [units[arm][s] for s in sorted(units[arm])]
        U = [u for u in U if "rel_report" in u]
        R = np.stack([u["rel_report"] for u in U])        # [inputs, layers, heads]
        M = np.stack([u["rel_report_max"] for u in U])
        n_in, n_l, n_h = R.shape
        lh_mean = R.mean(axis=0)
        per_in_max = np.array([u["rel_q_max"] for u in U], dtype=float)
        per_in_mean = np.array([u["rel_q"] for u in U], dtype=float)
        recomputed = R.mean(axis=2).mean(axis=1)
        row = dict(n_inputs=n_in, n_layers=n_l, n_heads=n_h,
                   rel_q_recomputed_max_abs_diff=float(np.max(np.abs(recomputed - per_in_mean))),
                   lh_mean=dict(**_pct(lh_mean.ravel(), (10, 50, 90)), max=float(lh_mean.max()),
                                min=float(lh_mean.min()), n=int(lh_mean.size)),
                   lhi_max=dict(**_pct(M.ravel(), (50, 90, 99)), max=float(M.max()), n=int(M.size),
                                share_above_1=float(np.mean(M > 1.0))),
                   input_rel_q_max=dict(**_pct(per_in_max, (10, 25, 50, 75, 90)), min=float(per_in_max.min()),
                                        max=float(per_in_max.max()), n_above_1=int((per_in_max > 1).sum()),
                                        n=int(len(per_in_max))),
                   rel_q_mean=float(np.mean(per_in_mean)))
        # hot spots: the (layer, head) pairs with the largest mean over inputs
        order = np.argsort(-lh_mean.ravel(), kind="stable")[:5]
        row["lh_mean_top5"] = [dict(layer=int(i // n_h), head=int(i % n_h), mean=float(lh_mean.ravel()[i]))
                               for i in order]
        groups = {}
        for gname, sel in (("synthetic", lambda u: u["workload"] in SYNTH_TASKS),
                           ("longbench", lambda u: u["workload"].startswith("lb_")),
                           ("all", lambda u: True)):
            idx = [i for i, u in enumerate(U) if sel(u)]
            if not idx:
                continue
            nq, ne, ng = zip(*[question_row_split(U[i]) for i in idx])
            nq, ne, ng = (np.array(v, dtype=float) for v in (nq, ne, ng))
            rq = per_in_mean[idx]
            vr = np.array([np.mean([v for v in U[i]["verify_rel"]]) for i in idx], dtype=float)
            mx = np.array([M[i].mean() for i in idx], dtype=float)
            upper = (nq * rq) / ng
            proxy = (nq * rq - ne * vr) / ng
            lower = np.array([np.clip((nq[j] * R[i] - ne[j] * M[i]) / ng[j], 0, None).mean()
                              for j, i in enumerate(idx)])
            groups[gname] = dict(
                n_inputs=len(idx), n_inputs_with_exact_rows=int((ne > 0).sum()),
                question_rows_mean=float(nq.mean()), exact_rows_mean=float(ne.mean()),
                rel_q_all_rows=float(rq.mean()),
                rel_q_gated_upper=float(upper.mean()), rel_q_gated_proxy=float(proxy.mean()),
                rel_q_gated_lower=float(lower.mean()),
                verify_rel_mean=float(vr.mean()), rel_q_max_mean_of_heads=float(mx.mean()),
                lh_mean=dict(**_pct(R[idx].mean(axis=0).ravel(), (50, 90)), max=float(R[idx].mean(axis=0).max())),
                input_rel_q_max_median=float(np.median(per_in_max[idx])),
                input_rel_q_max_n_above_1=int((per_in_max[idx] > 1).sum()))
        row["groups"] = groups
        out["arms"][arm] = row
    # ratio one anchor / four anchors at m = N/4, all rows and gated rows, per group
    a1, a4 = "fixed_mean_1/4", "fixed_mean_1/4@a4"
    if a1 in out["arms"] and a4 in out["arms"]:
        rat = {}
        for g in out["arms"][a4]["groups"]:
            x, y = out["arms"][a1]["groups"][g], out["arms"][a4]["groups"][g]
            rat[g] = {k: x[k] / y[k] for k in ("rel_q_all_rows", "rel_q_gated_upper", "rel_q_gated_proxy")}
            rat[g]["one_anchor"] = {k: x[k] for k in ("rel_q_all_rows", "rel_q_gated_upper", "rel_q_gated_proxy")}
            rat[g]["four_anchor"] = {k: y[k] for k in ("rel_q_all_rows", "rel_q_gated_upper", "rel_q_gated_proxy")}
        out["ratio_one_vs_four_anchor_quarter"] = rat
    return out


def render_qrows_md(results):
    L = ["# Question-row errors across layers and heads", "",
         "Generated by `code/anchor/fd_anchor_pertask.py all` (plan step S08). One value per layer and "
         "query head per input: rel_report = mean relative error over the question rows, rel_report_max = "
         "max over them (against bf16 SDPA on the layer's own inputs).", ""]
    first = next(iter(results.values()))
    L += [f"- {n}" for n in first["notes"]] + [""]
    for run, res in results.items():
        L += [f"## {MODEL_LABEL.get(run, run)} (`{run}`)", "",
              "| arm | rel_q | (layer, head) mean over inputs: p50 / p90 / max | (layer, head, input) question-row max: p50 / p90 / p99 / max, share > 1 | per-input rel_question_max: median [p10, p90], n > 1 |",
              "|---|---|---|---|---|"]
        for arm, r in res["arms"].items():
            lm, lx, im = r["lh_mean"], r["lhi_max"], r["input_rel_q_max"]
            L.append(f"| {arm} | {r['rel_q_mean']:.4f} | {lm['p50']:.4f} / {lm['p90']:.4f} / {lm['max']:.4f} | "
                     f"{lx['p50']:.4f} / {lx['p90']:.4f} / {lx['p99']:.4f} / {lx['max']:.3f}, "
                     f"{lx['share_above_1']:.4f} | "
                     f"{im['p50']:.3f} [{im['p10']:.3f}, {im['p90']:.3f}], {im['n_above_1']}/{im['n']} |")
        L += ["", "Gated rows against the exactly computed final partial block (per group):", "",
              "| arm | group | inputs (with exact rows) | mean exact rows / question rows | rel_q all rows | gated rows: upper / proxy / lower |",
              "|---|---|---|---|---|---|"]
        for arm, r in res["arms"].items():
            for g, x in r["groups"].items():
                L.append(f"| {arm} | {g} | {x['n_inputs']} ({x['n_inputs_with_exact_rows']}) | "
                         f"{x['exact_rows_mean']:.1f} / {x['question_rows_mean']:.1f} | {x['rel_q_all_rows']:.4f} | "
                         f"{x['rel_q_gated_upper']:.4f} / {x['rel_q_gated_proxy']:.4f} / {x['rel_q_gated_lower']:.4f} |")
        rat = res.get("ratio_one_vs_four_anchor_quarter")
        if rat:
            L += ["", "Ratio of question-row error, one anchor / four anchors at m = N/4:", "",
                  "| group | all rows | gated rows (upper) | gated rows (proxy) |", "|---|---|---|---|"]
            for g, x in rat.items():
                L.append(f"| {g} | {x['one_anchor']['rel_q_all_rows']:.4f}/{x['four_anchor']['rel_q_all_rows']:.4f} = "
                         f"{x['rel_q_all_rows']:.2f} | {x['one_anchor']['rel_q_gated_upper']:.4f}/"
                         f"{x['four_anchor']['rel_q_gated_upper']:.4f} = {x['rel_q_gated_upper']:.2f} | "
                         f"{x['one_anchor']['rel_q_gated_proxy']:.4f}/{x['four_anchor']['rel_q_gated_proxy']:.4f} = "
                         f"{x['rel_q_gated_proxy']:.2f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ============================================================================ verify_rel
VERIFY_ARMS = ("fixed_mean_1/4", "fixed_mean_1/4@a4")


def verify_rel(run_dirs, arms=VERIFY_ARMS):
    out = dict(definition="per_layer[].verify_rel: relative Frobenius difference between the fp32 "
                          "dense path of anchor_gate and bf16 SDPA on the last full block of each "
                          "layer (all query heads), for every input; it does not cover all of the "
                          "reference noise", rounding=ROUNDING_NOTE, models={})
    allv = []
    for rd in run_dirs:
        run = os.path.basename(os.path.normpath(rd))
        units = load_units(rd, arms=set(arms), keep_layers=True)
        mv = []
        m = dict(arms={})
        for arm in arms:
            v = [x for u in units[arm].values() for x in u["verify_rel"] if x is not None]
            m["arms"][arm] = dict(min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)),
                                  count=len(v), inputs=len(units[arm]))
            mv += v
        m.update(min=float(np.min(mv)), median=float(np.median(mv)), max=float(np.max(mv)), count=len(mv))
        out["models"][run] = m
        allv += mv
    out.update(min=float(np.min(allv)), median=float(np.median(allv)), max=float(np.max(allv)),
               count=len(allv))
    return out


def render_verify_md(res):
    L = ["# verify_rel (bf16 reference noise of the dense path)", "", res["definition"] + ".", "",
         "| model | arm | min | median | max | values (inputs) |", "|---|---|---|---|---|---|"]
    for run, m in res["models"].items():
        for arm, a in m["arms"].items():
            L.append(f"| {MODEL_LABEL.get(run, run)} | {arm} | {a['min']:.7f} | {a['median']:.7f} | "
                     f"{a['max']:.7f} | {a['count']} ({a['inputs']}) |")
        L.append(f"| {MODEL_LABEL.get(run, run)} | both | {m['min']:.7f} | {m['median']:.7f} | {m['max']:.7f} | {m['count']} |")
    L.append(f"| all | all | {res['min']:.7f} | {res['median']:.7f} | {res['max']:.7f} | {res['count']} |")
    L += ["", res["rounding"] + "."]
    return "\n".join(L) + "\n"


# ============================================================================ CLI
def dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, sort_keys=False)
        fh.write("\n")


def write_text(text, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def split_spec(spec):
    """'DIR:ARM' -> (DIR, ARM); the arm may itself contain no ':'."""
    d, _, arm = spec.rpartition(":")
    if not d or not arm:
        raise SystemExit(f"expected DIR:ARM, got {spec!r}")
    return d, arm


def cmd_all(args):
    repo = os.path.abspath(args.repo)
    out = args.out
    r2 = os.path.join(repo, "results", "e2e_r2")
    run_dirs = [os.path.join(r2, r) for r in RUNS]
    ov = parse_items(args.overlap_items)
    pt = {r: pertask(os.path.join(r2, r), overlap_items=ov, floor=args.floor) for r in RUNS}
    dump(pt, os.path.join(out, "pertask_stats.json"))
    write_text(render_pertask_md(pt), os.path.join(out, "pertask_stats.md"))
    rvd = remainder_vs_drop(repo)
    dump(rvd, os.path.join(out, "remainder_vs_drop.json"))
    write_text(render_rvd_md(rvd), os.path.join(out, "remainder_vs_drop.md"))
    fl = {r: failures(os.path.join(r2, r), os.path.join(repo, "data", "wl", r),
                      tokenizer_path=({"fd_llama3b_16k": args.tokenizer_llama,
                                       "fd_qwen8b_16k": args.tokenizer_qwen}.get(r)
                                      or find_tokenizer(r))) for r in RUNS}
    dump(fl, os.path.join(out, "failures.json"))
    write_text(render_failures_md(fl), os.path.join(out, "failures.md"))
    qr = {r: qrows(os.path.join(r2, r)) for r in RUNS}
    dump(qr, os.path.join(out, "qrows.json"))
    write_text(render_qrows_md(qr), os.path.join(out, "qrows.md"))
    vr = verify_rel(run_dirs)
    dump(vr, os.path.join(out, "verify_rel.json"))
    write_text(render_verify_md(vr), os.path.join(out, "verify_rel.md"))
    bad = [c for r in pt.values() for c in r["checks"]
           if not c["fd_anchor_stats_bitwise"] or c.get("summary_json_bitwise") is False]
    print(f"[pertask] wrote {out}; bitwise checks against summary.json: "
          f"{'PASS' if not bad else 'FAIL ' + str(bad)}")
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("all", help="every analysis with repository defaults")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--out", required=True)
    p.add_argument("--overlap-items", default="0-7")
    p.add_argument("--floor", type=float, default=FLOOR_DEFAULT)
    p.add_argument("--tokenizer-llama", dest="tokenizer_llama")
    p.add_argument("--tokenizer-qwen", dest="tokenizer_qwen")

    p = sub.add_parser("pertask", help="per-task paired differences of one run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--ref", default="exact")
    p.add_argument("--arms", nargs="*")
    p.add_argument("--overlap-items", help="e.g. 0-7 (use for e2e_r2: items shared with the captures)")
    p.add_argument("--floor", type=float, default=FLOOR_DEFAULT)
    p.add_argument("--summary", help="summary.json to check bitwise (default <run-dir>/summary.json)")
    p.add_argument("--json")
    p.add_argument("--md")

    p = sub.add_parser("pair", help="arm against arm across run directories")
    p.add_argument("--a", required=True, help="DIR:ARM (minuend)")
    p.add_argument("--b", required=True, help="DIR:ARM (subtrahend)")
    p.add_argument("--json")

    p = sub.add_parser("interaction", help="2x2 interaction (a11 - a10) - (a01 - a00)")
    for k in ("a11", "a10", "a01", "a00"):
        p.add_argument(f"--{k}", required=True, help="DIR:ARM")
    p.add_argument("--json")

    p = sub.add_parser("failures", help="binary-task failure analysis of one run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--wl-dir", required=True, help="data/wl/<run> (meta.json + <seq>.npy)")
    p.add_argument("--ref", default="exact")
    p.add_argument("--arms", nargs="*")
    p.add_argument("--tokenizer", help="tokenizer.json with the model's vocabulary (default: HF cache)")
    p.add_argument("--json")
    p.add_argument("--md")

    p = sub.add_parser("qrows", help="question-row error distribution of one run")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--arms", nargs="*")
    p.add_argument("--json")
    p.add_argument("--md")

    p = sub.add_parser("verify_rel", help="verify_rel summary over run directories")
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--arms", nargs="*", default=list(VERIFY_ARMS))
    p.add_argument("--json")

    args = ap.parse_args(argv)
    if args.cmd == "all":
        return cmd_all(args)
    if args.cmd == "pertask":
        res = pertask(args.run_dir, ref=args.ref, arms=args.arms,
                      overlap_items=parse_items(args.overlap_items) if args.overlap_items else None,
                      floor=args.floor, summary_path=args.summary)
        md = render_pertask_md({res["run"]: res})
        if args.json:
            dump(res, args.json)
        if args.md:
            write_text(md, args.md)
        print(md)
        return 0 if all(c["fd_anchor_stats_bitwise"] and c.get("summary_json_bitwise", True)
                        for c in res["checks"]) else 1
    if args.cmd == "pair":
        (da, aa), (db, ab) = split_spec(args.a), split_spec(args.b)
        A = load_units(da, arms={aa})
        B = load_units(db, arms={ab})
        if aa not in A or ab not in B:
            raise SystemExit("arm not found")
        try:
            res = pair(A[aa], B[ab], args.a, args.b)
        except ValueError as exc:
            raise SystemExit(f"pair refused: {exc}")
        if args.json:
            dump(res, args.json)
        t = res["total"]
        print(json.dumps(dict(a=args.a, b=args.b, diff=t["diff"], lo=t["lo"], hi=t["hi"],
                              lb_one_sided_95=t["lb_one_sided_95"], same_gen_text=res["same_gen_text"],
                              gate_sha8_a=res["gate_sha8_a"], gate_sha8_b=res["gate_sha8_b"]), indent=1))
        return 0
    if args.cmd == "interaction":
        arms = {}
        for k in ("a11", "a10", "a01", "a00"):
            d, arm = split_spec(getattr(args, k))
            arms[k] = load_units(d, arms={arm})[arm]
        try:
            res = interaction_2x2(arms["a11"], arms["a10"], arms["a01"], arms["a00"])
        except ValueError as exc:
            raise SystemExit(f"interaction refused: {exc}")
        if args.json:
            dump(res, args.json)
        print(json.dumps(res["total"], indent=1))
        return 0
    if args.cmd == "failures":
        run = os.path.basename(os.path.normpath(args.run_dir))
        res = failures(args.run_dir, args.wl_dir, ref=args.ref, arms=args.arms,
                       tokenizer_path=args.tokenizer or find_tokenizer(run))
        if args.json:
            dump(res, args.json)
        md = render_failures_md({run: res})
        if args.md:
            write_text(md, args.md)
        print(md)
        return 0
    if args.cmd == "qrows":
        res = qrows(args.run_dir, arms=args.arms)
        if args.json:
            dump(res, args.json)
        md = render_qrows_md({res["run"]: res})
        if args.md:
            write_text(md, args.md)
        print(md)
        return 0
    if args.cmd == "verify_rel":
        res = verify_rel(args.run_dirs, arms=tuple(args.arms))
        if args.json:
            dump(res, args.json)
        print(render_verify_md(res))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
