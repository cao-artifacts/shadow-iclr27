"""Tail-share / error correlations on the development split under two mass conventions (round-1 step S10).

The B2 mechanism scan (code/anchor/b2_mechanism.py) stores, per development window and per
budget m/N in {1/128, 1/64, 1/16}, the per-row vectors
  vec.<tag>.outside_share_true  = pi_i^hist  (remainder share of the history-conditional softmax)
  vec.<tag>.p_out_true          = pi_i       (remainder mass under the full causal softmax)
  vec.<tag>.log_amplification   = A_i
and the per-row error err.<tag>.gate_anchor_only.  pi_i = h_i * pi_i^hist, where h_i is the
full-softmax mass on the history (App. A, eq:amp-full).

This script reports, per model and budget, the Spearman correlation over windows between the
window mean output error and
  (1) the history-conditional statistic exactly as b2_aggregate.py computes it
      (spearman(log(T+1e-9) + amp_mean, log(err+1e-9)), T = anchor tail mass,
       amp_mean = window mean of A_i; read from summary.jsonl),
  (2) the same statistic from the per-row vectors: window mean of log pi_i^hist,
  (3) the full-causal-mass statistic: window mean of log pi_i,
together with the distribution of h_i (window means and rows).  It also recomputes the
review-1 prototype (h_check.py) to check that the numbers are unchanged.

Usage (from the repository root, after `source code/env.sh`):
  python3 code/anchor/diag/fullmass_corr_dev.py \
      --b2-root results/pod_results/b2 --out results/round1/S10/fullmass_corr_dev.json \
      --check-aggregate results/b2/aggregate.json --check-prototype results/round1/S10/prototype/h_check.json
Writes <out> (JSON) and <out with .md> (Markdown table).  Reads --b2-root and the two optional check files.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from b2_aggregate import spearman  # same rank correlation as the archived aggregate (ordinal ranks)
from rankstats import spearman as spearman_avg  # tie-aware average ranks (S07 convention); reported alongside

FRACS = (1 / 128, 1 / 64, 1 / 16)
MODELS = ("llama", "qwen")
TOL_SAME = 0.03  # S10 acceptance: the two conventions "agree" if they differ by <= .03


def tag_of(frac):
    return f"f{frac:.6f}"


def label_of(frac):
    return f"1/{int(round(1 / frac))}"


def q(x, p):
    return float(np.quantile(np.asarray(x, float), p))


def load_model(root, model):
    """Summary rows in file order (as b2_aggregate reads them) and the matching npz arrays."""
    with open(os.path.join(root, model, "summary.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    arrays = []
    for r in rows:
        path = os.path.join(root, model, f"{r['unit']}.{r['window']}.npz")
        z = np.load(path)
        keep = {}
        for frac in FRACS:
            t = tag_of(frac)
            for name in ("vec.%s.p_out_true", "vec.%s.outside_share_true", "vec.%s.log_amplification",
                         "err.%s.gate_anchor_only"):
                keep[name % t] = z[name % t]
        arrays.append(keep)
    return rows, arrays


def prototype(root, model):
    """Verbatim recomputation of the review-1 prototype h_check.py (sorted npz order)."""
    fs = sorted(glob.glob(f"{root}/{model}/*.npz"))
    out = {}
    rows = {t: dict(h=[], full=[], hist=[], err=[]) for t in ("f0.007812", "f0.015625", "f0.062500")}
    for f in fs:
        z = np.load(f)
        for t, d in rows.items():
            pf = z[f"vec.{t}.p_out_true"]
            ps = z[f"vec.{t}.outside_share_true"]
            h = pf / np.maximum(ps, 1e-30)
            d["h"].append(h.mean())
            d["full"].append(np.mean(np.log(np.maximum(pf, 1e-30))))
            d["hist"].append(np.mean(np.log(np.maximum(ps, 1e-30))))
            d["err"].append(z[f"err.{t}.gate_anchor_only"].mean())
    for t, d in rows.items():
        out[f"{model}.{t}"] = dict(windows=len(fs), median_window_mean_h=float(np.median(d["h"])),
                                   q10_h=float(np.quantile(d["h"], .1)),
                                   rho_err_logfull=spearman(d["full"], d["err"]),
                                   rho_err_loghist=spearman(d["hist"], d["err"]))
    return out


def analyze(root):
    report = dict(source=dict(b2_root=os.path.relpath(root), windows={}),
                  definitions=dict(
                      rho_hist_b2="spearman(log(T+1e-9)+mean_i A_i, log(err+1e-9)) over windows; T, A_i and err "
                                  "from summary.jsonl exactly as code/anchor/b2_aggregate.py (T3 last column)",
                      rho_hist_rows="spearman(mean_i log pi_i^hist, log(err+1e-9)); pi_i^hist = vec.outside_share_true",
                      rho_full="spearman(mean_i log pi_i, log(err+1e-9)); pi_i = vec.p_out_true (full causal mass)",
                      rho_logT="spearman(T, err) (b2_aggregate T3 rho(t,e))",
                      h="h_i = p_out_true / outside_share_true = full-softmax mass on the history (row i); "
                        "window statistic = mean over the 32 rows of a window",
                      err="window mean of err.gate_anchor_only (L2 / V_max)",
                      rows="all 32 rows of each window (row 0 = anchor query) enter the window means"),
                  results={}, h_distribution={}, prototype={})
    for model in MODELS:
        rows, arrays = load_model(root, model)
        report["source"]["windows"][model] = len(rows)
        # h_i does not depend on the budget; check that numerically
        hs = {}
        for frac in FRACS:
            t = tag_of(frac)
            hs[t] = [a[f"vec.{t}.p_out_true"] / np.maximum(a[f"vec.{t}.outside_share_true"], 1e-30) for a in arrays]
        h_rows = np.concatenate(hs[tag_of(FRACS[0])])
        h_dev = max(float(np.max(np.abs(np.concatenate(hs[tag_of(f)]) - h_rows))) for f in FRACS)
        h_win = np.asarray([h.mean() for h in hs[tag_of(FRACS[0])]])
        pos = np.asarray([r["window"] for r in rows])
        h_rows_excl0 = np.concatenate([h[1:] for h in hs[tag_of(FRACS[0])]])
        report["h_distribution"][model] = dict(
            windows=len(rows), rows=int(h_rows.size),
            max_abs_diff_across_budgets=h_dev,
            window_mean=dict(median=float(np.median(h_win)), q10=q(h_win, .1), q25=q(h_win, .25),
                             q75=q(h_win, .75), q90=q(h_win, .9), min=float(h_win.min()), max=float(h_win.max()),
                             mean=float(h_win.mean()),
                             median_quarter=float(np.median(h_win[pos == "quarter"])),
                             median_late=float(np.median(h_win[pos == "late"]))),
            row=dict(median=float(np.median(h_rows)), q10=q(h_rows, .1), q90=q(h_rows, .9), min=float(h_rows.min()),
                     frac_below_0p5=float(np.mean(h_rows < .5)),
                     median_anchor_row=float(np.median([h[0] for h in hs[tag_of(FRACS[0])]])),
                     median_rows_1_31=float(np.median(h_rows_excl0))))
        for frac in FRACS:
            t = tag_of(frac)
            # (1) b2_aggregate's own expression, same inputs, same order
            tail = np.asarray([r["scalars"][f"{t}.anchor_tail_mass"] for r in rows])
            amp_mean = np.asarray([r["vec_mean"][f"{t}.log_amplification"] for r in rows])
            err_ao = np.asarray([r["err_mean"][f"{t}.gate_anchor_only"] for r in rows])
            rho_hist_b2 = spearman(np.log(tail + 1e-9) + amp_mean, np.log(err_ao + 1e-9))
            rho_logT = spearman(tail, err_ao)
            # (2)/(3) per-row vectors
            err_npz = np.asarray([a[f"err.{t}.gate_anchor_only"].mean() for a in arrays])
            lhist = np.asarray([np.mean(np.log(np.maximum(a[f"vec.{t}.outside_share_true"], 1e-30))) for a in arrays])
            lfull = np.asarray([np.mean(np.log(np.maximum(a[f"vec.{t}.p_out_true"], 1e-30))) for a in arrays])
            rho_hist_rows = spearman(lhist, np.log(err_npz + 1e-9))
            rho_full = spearman(lfull, np.log(err_npz + 1e-9))
            # consistency of the two history-conditional statistics
            stat_gap = float(np.max(np.abs((np.log(tail + 1e-9) + amp_mean) - lhist)))
            err_gap = float(np.max(np.abs(err_npz - err_ao)))
            pi_mean = np.asarray([a[f"vec.{t}.p_out_true"].mean() for a in arrays])
            pih_mean = np.asarray([a[f"vec.{t}.outside_share_true"].mean() for a in arrays])
            # tie-aware (average-rank) values from rankstats (plan step S07 convention for new scripts)
            avg = dict(rho_hist_b2=spearman_avg(np.log(tail + 1e-9) + amp_mean, np.log(err_ao + 1e-9)),
                       rho_logT=spearman_avg(tail, err_ao),
                       rho_hist_rows=spearman_avg(lhist, np.log(err_npz + 1e-9)),
                       rho_full=spearman_avg(lfull, np.log(err_npz + 1e-9)))
            ordinal = dict(rho_hist_b2=rho_hist_b2, rho_logT=rho_logT, rho_hist_rows=rho_hist_rows, rho_full=rho_full)
            report["results"][f"{model}.{t}"] = dict(
                model=model, budget=label_of(frac), windows=len(rows),
                rho_hist_b2=rho_hist_b2, rho_hist_rows=rho_hist_rows, rho_full=rho_full,
                drop_hist_to_full=rho_hist_b2 - rho_full, rho_logT=rho_logT,
                average_rank=avg, max_abs_diff_average_vs_ordinal_rank=max(abs(avg[k] - ordinal[k]) for k in avg),
                max_abs_diff_hist_stat_b2_vs_rows=stat_gap, max_abs_diff_err_summary_vs_npz=err_gap,
                median_window_mean_pi=float(np.median(pi_mean)),
                median_window_mean_pi_hist=float(np.median(pih_mean)))
        report["prototype"].update(prototype(root, model))
    drops = [v["drop_hist_to_full"] for v in report["results"].values()]
    report["verdict"] = dict(max_drop=float(max(drops)), min_drop=float(min(drops)), tolerance=TOL_SAME,
                             within_tolerance=bool(max(abs(d) for d in drops) <= TOL_SAME))
    return report


def markdown(rep):
    r = rep["results"]
    out = ["# S10: tail-share correlations under the history-conditional and the full causal mass (dev)", "",
           f"Windows: llama {rep['source']['windows']['llama']}, qwen {rep['source']['windows']['qwen']}.  "
           "Spearman over windows with the window mean of err.gate_anchor_only.", "",
           "| model | m/N | rho(log T) | rho(hist, b2_aggregate) | rho(hist, rows) | rho(full mass) | hist - full | "
           "median mean pi_hist | median mean pi |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r.items():
        out.append(f"| {v['model']} | {v['budget']} | {v['rho_logT']:.3f} | {v['rho_hist_b2']:.3f} | {v['rho_hist_rows']:.3f} | "
                   f"{v['rho_full']:.3f} | {v['drop_hist_to_full']:.3f} | {v['median_window_mean_pi_hist']:.3f} | "
                   f"{v['median_window_mean_pi']:.3f} |")
    out += ["", "## h_i (full-softmax mass on the history)", "",
            "| model | windows | median window mean | q10 | q25 | q75 | q90 | min | median quarter | median late | "
            "row median | row q10 | row min | rows h<.5 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in rep["h_distribution"].items():
        w, rr = d["window_mean"], d["row"]
        out.append(f"| {m} | {d['windows']} | {w['median']:.3f} | {w['q10']:.3f} | {w['q25']:.3f} | {w['q75']:.3f} | "
                   f"{w['q90']:.3f} | {w['min']:.3f} | {w['median_quarter']:.3f} | {w['median_late']:.3f} | "
                   f"{rr['median']:.3f} | {rr['q10']:.3f} | {rr['min']:.3f} | {rr['frac_below_0p5']:.3f} |")
    v = rep["verdict"]
    out += ["", f"Largest drop hist -> full: {v['max_drop']:.4f} (tolerance {v['tolerance']}); "
                f"within tolerance: {v['within_tolerance']}.",
            "Tie-aware (average-rank, code/anchor/rankstats.py) minus ordinal-rank (b2_aggregate) rho, largest over all "
            f"cells and statistics: {max(x['max_abs_diff_average_vs_ordinal_rank'] for x in r.values()):.1e}."]
    c = rep.get("checks", {})
    if "b2_aggregate" in c:
        out.append(f"Archived {c['b2_aggregate']['source']} T3 (rho(log T + A, log err), rho(T, err), median share) "
                   f"reproduced to all printed digits: {c['b2_aggregate']['all_equal']}.")
    if "h_check" in c:
        out.append(f"Review-1 prototype {c['h_check']['source']}: max abs diff {c['h_check']['max_abs_diff']:.1e}, "
                   f"bitwise equal: {c['h_check']['bitwise_equal']}.")
    return "\n".join(out) + "\n"


def check_against(rep, aggregate=None, h_check=None):
    """Compare with the archived b2_aggregate table (3-decimal strings) and the review-1 prototype."""
    out = {}
    if aggregate:
        rows = {(r[0], r[1]): r for r in json.load(open(aggregate))["tail_amplification"]}
        cells = {}
        for v in rep["results"].values():
            r = rows[(v["model"], v["budget"])]
            cells[f"{v['model']} {v['budget']}"] = dict(
                rho_hist=[f"{v['rho_hist_b2']:.3f}", r[10]], rho_logT=[f"{v['rho_logT']:.3f}", r[8]],
                median_share=[f"{v['median_window_mean_pi_hist']:.3f}", r[6]])
        out["b2_aggregate"] = dict(source=os.path.relpath(aggregate), cells=cells,
                                   all_equal=all(a == b for c in cells.values() for a, b in c.values()))
    if h_check:
        ref = json.load(open(h_check))
        diffs = {k: max(abs(float(rep["prototype"][k][f]) - float(x)) for f, x in v.items()) for k, v in ref.items()}
        out["h_check"] = dict(source=os.path.relpath(h_check), max_abs_diff=max(diffs.values()),
                              bitwise_equal=all(float(rep["prototype"][k][f]) == float(x) for k, v in ref.items() for f, x in v.items()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--b2-root", required=True)
    ap.add_argument("--out", required=True, help="output JSON; a .md with the same stem is written next to it")
    ap.add_argument("--check-aggregate", help="archived b2 aggregate.json (T3 strings) to compare with")
    ap.add_argument("--check-prototype", help="review-1 prototype output h_check.json to compare with")
    args = ap.parse_args()
    rep = analyze(args.b2_root)
    rep["checks"] = check_against(rep, args.check_aggregate, args.check_prototype)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=1)
    md_path = os.path.splitext(args.out)[0] + ".md"
    with open(md_path, "w") as f:
        f.write(markdown(rep))
    print(markdown(rep))


if __name__ == "__main__":
    main()
