"""t6d_capture_closure: does geometry sufficiency predict where the realization gap closes? (round-2 Task 6d;
review.short.md D.7 Experiment E). A post hoc, descriptive analysis of existing per-window outputs; no sweep is run.

    source code/env.sh
    python3 code/round2/T6/t6d_capture_closure.py

Inputs (read only)
  results/round2/T6/t6a/<model>/summary.jsonl and <unit>.<window>.npz   sweep A (float64): per-window err_mean of p2, diag,
      gate128_p2 (C: full logits on H, P2 elsewhere) and gate128_p2_projexact (B: e^t on H, P2 elsewhere); mass_H; per-row
      anchor-weighted kernel errors of P2 (wk.p2.pH, wk.p2.dH, wk.p2.p)
  results/round2/T6/t6b/<model>/summary.jsonl                           sweep B (S22 precision): f0.007812.r8.cap = Cap_8(H)
Per window (test split; H = top max(1, round(N/128)) keys by anchor mass; both sweeps select the same H in every window):
  closure_X = (E[p2] - E[X]) / (E[p2] - E[diag]) with E the window's err_mean (32 rows), X in {C, B}
  M_H       = anchor mass of H
  Cap_8(H)  = tr(B_H^T J B_H) / sum_{l<=8} lambda_l(J), B_H the leading 8 eigenvectors of J_H (S22 restricted basis)
  Gamma_H   = mean over rows 1..31 of Gamma_i^H / M_i for P2, projected version: sum_{j in H} p_a(j)|P2(t_ij) - e^t_ij| / sum_j
              p_a(j) e^t_ij (the part of P2's weighted kernel error against the diagnostic that lies on H; prop:weighted)
  secondary: Gamma_H_dense (the same against e^{u^T w}); share_H = mean_rows(Gamma_i^H/M_i) / mean_rows(Gamma_i/M_i) (projected)
Window sets: primary = windows with a positive per-window gap E[p2] - E[diag] > 0 (the closure is undefined otherwise);
sensitivity = all windows (the literal definition) and windows with E[p2] - E[diag] >= .001.
Statistics (per model): Spearman with average ranks (code/anchor/rankstats.py); partial Spearman given M_H (Pearson correlation
of the average-rank residuals after an intercept and the rank of M_H; code/anchor/b7_covariation.partial_spearman, the S41
statistic); differences of |rho| between predictors. 95% intervals: clusters task:seq resampled within task, 2000 resamples,
seed 202609102 (code/anchor/b7_covariation.bootstrap_draws: the draws of b4_aggregate.cluster_bootstrap and of the S21
multi_cluster_boot), every statistic recomputed on the pooled windows of each resample (window sets filtered per window).
Output: results/round2/T6/t6d_capture_vs_closure.{json,md}.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

from b7_covariation import bootstrap_draws, ci, partial_spearman   # noqa: E402
from rankstats import spearman                                      # noqa: E402

T6 = os.path.join(REPO, "results", "round2", "T6")
MODELS = ("llama", "qwen")
NAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
TAG = "f0.007812"
ARMS = {"C": "gate128_p2", "B": "gate128_p2_projexact"}
PREDICTORS = ("M_H", "Cap8_H", "Gamma_H")
SECONDARY = ("Gamma_H_dense", "share_H")
SUBSETS = ("gap_pos", "all", "gap_ge_1e-3")
PAIRS = (("Cap8_H", "M_H"), ("Gamma_H", "M_H"), ("Gamma_H", "Cap8_H"))
LABEL = {"M_H": "M_H (anchor mass of H)", "Cap8_H": "Cap_8(H)", "Gamma_H": "Gamma_H/M (P2 on H, projected)",
         "Gamma_H_dense": "Gamma_H/M (P2 on H, dense)", "share_H": "share of P2's projected Gamma/M on H"}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rows(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[(r["unit"], r["window"])] = r
    return out


def load(model):
    A = rows(os.path.join(T6, "t6a", model, "summary.jsonl"))
    B = rows(os.path.join(T6, "t6b", model, "summary.jsonl"))
    keys = sorted(A)
    assert keys == sorted(B), "sweeps A and B must hold the same windows"
    t = {k: [] for k in ("cluster", "p2", "diag", "C", "B", "M_H", "M_H_B", "Cap8_H", "Gamma_H", "Gamma_H_dense", "share_H")}
    for key in keys:
        a, b = A[key], B[key]
        z = np.load(os.path.join(T6, "t6a", model, f"{key[0]}.{key[1]}.npz"))
        t["cluster"].append(a["cluster"])
        for k in ("p2", "diag"):
            t[k].append(a["err_mean"][k])
        for k, arm in ARMS.items():
            t[k].append(a["err_mean"][arm])
        t["M_H"].append(a["scalars"]["mass_H"])
        t["M_H_B"].append(b["scalars"][f"{TAG}.M"])
        t["Cap8_H"].append(b["scalars"][f"{TAG}.r8.cap"])
        gp = float(np.mean(z["vec.wk.p2.pH"][1:]))
        t["Gamma_H"].append(gp)
        t["Gamma_H_dense"].append(float(np.mean(z["vec.wk.p2.dH"][1:])))
        t["share_H"].append(gp / float(np.mean(z["vec.wk.p2.p"][1:])))
    out = {k: np.asarray(v, dtype=object if k == "cluster" else float) for k, v in t.items()}
    assert float(np.max(np.abs(out["M_H"] - out["M_H_B"]))) == 0.0, "sweeps A and B must select the same H"
    gap = out["p2"] - out["diag"]
    out["gap"] = gap
    for k in ARMS:
        out[f"closure_{k}"] = (out["p2"] - out[k]) / gap
    out["subset"] = {"gap_pos": gap > 0, "all": np.ones(gap.size, bool), "gap_ge_1e-3": gap >= 1e-3}
    return out


def statistics(t, idx):
    """Every reported statistic on the windows idx (one pooled sample)."""
    s = {}
    for arm in ARMS:
        y = t[f"closure_{arm}"][idx]
        rho = {p: spearman(t[p][idx], y) for p in PREDICTORS + SECONDARY}
        for p, v in rho.items():
            s[f"{arm}.rho.{p}"] = v
        mh = t["M_H"][idx]
        for p in ("Cap8_H", "Gamma_H"):
            s[f"{arm}.partial_M_H.{p}"] = partial_spearman(t[p][idx], y, [mh])
        for a, b in PAIRS:
            s[f"{arm}.absdiff.{a}-{b}"] = abs(rho[a]) - abs(rho[b])
    for a, b in PAIRS:
        s[f"predictors.rho.{a}~{b}"] = spearman(t[a][idx], t[b][idx])
    return s


def main():
    t0 = time.time()
    res, counts, summary = {}, {}, {}
    for model in MODELS:
        t = load(model)
        draws, tasks = bootstrap_draws(list(t["cluster"]))
        res[model] = {}
        gap = t["gap"]
        counts[model] = dict(windows=int(gap.size), gap_le_0=int((gap <= 0).sum()), gap_pos=int((gap > 0).sum()),
                             gap_ge_1e3=int((gap >= 1e-3).sum()), clusters=len(set(t["cluster"])), clusters_per_task=tasks,
                             closure_quantiles={arm: {q: float(np.quantile(t[f"closure_{arm}"][t["subset"]["gap_pos"]], q / 100))
                                                      for q in (1, 10, 50, 90, 99)} for arm in ARMS})
        for sub in SUBSETS:
            keep = t["subset"][sub]
            point = statistics(t, np.flatnonzero(keep))
            boots = {k: [] for k in point}
            for d in draws:
                bs = statistics(t, d[keep[d]])
                for k, v in bs.items():
                    boots[k].append(v)
            stat = {k: dict(est=float(v), ci95=ci(boots[k])) for k, v in point.items()}
            block = dict(windows=int(keep.sum()))
            for arm in ARMS:
                rho = {p: stat[f"{arm}.rho.{p}"] for p in PREDICTORS}
                best = max(PREDICTORS, key=lambda p: abs(rho[p]["est"]))
                lead = {}
                for a, b in PAIRS:
                    if best in (a, b):
                        other = b if best == a else a
                        d = stat[f"{arm}.absdiff.{a}-{b}"]
                        sign = 1 if best == a else -1
                        lo, hi = (sign * d["ci95"][0], sign * d["ci95"][1]) if sign == 1 else (sign * d["ci95"][1], sign * d["ci95"][0])
                        lead[other] = dict(abs_rho_lead=sign * d["est"], ci95=[lo, hi], ci_excludes_0=bool(lo > 0))
                block[arm] = dict(arm=ARMS[arm], rho=rho,
                                  partial_given_M_H={p: stat[f"{arm}.partial_M_H.{p}"] for p in ("Cap8_H", "Gamma_H")},
                                  abs_rho_differences={f"{a}-{b}": stat[f"{arm}.absdiff.{a}-{b}"] for a, b in PAIRS},
                                  largest_abs_rho=best, lead_of_largest=lead,
                                  secondary_rho={p: stat[f"{arm}.rho.{p}"] for p in SECONDARY})
            block["predictor_correlations"] = {f"{a}~{b}": stat[f"predictors.rho.{a}~{b}"] for a, b in PAIRS}
            res[model][sub] = block
        p = res[model]["gap_pos"]
        summary[model] = {arm: {pr: p[arm]["rho"][pr]["est"] for pr in PREDICTORS} for arm in ARMS}
    files = {f"results/round2/T6/{s}/{m}/summary.jsonl": sha(os.path.join(T6, s, m, "summary.jsonl")) for s in ("t6a", "t6b") for m in MODELS}
    line = "T6d (closure of gate128_p2, windows with a positive gap): " + " | ".join(
        f"{NAME[m]}: rho(M_H) {summary[m]['C']['M_H']:+.3f}, rho(Cap_8(H)) {summary[m]['C']['Cap8_H']:+.3f}, rho(Gamma_H/M) {summary[m]['C']['Gamma_H']:+.3f}"
        for m in MODELS)
    out = dict(task="T6d: Spearman correlation of Cap_8(H), M_H and P2's weighted kernel error on H with the per-window closure "
                    "(review.short.md D.7 Experiment E)",
               status="complete",
               note="Post hoc, descriptive analysis requested after the T6 acceptance; it is not covered by rules.frozen.json and reads "
                    "only existing per-window outputs of sweeps A and B (no sweep was run, no existing file was changed).",
               definitions=dict(
                   closure="(E[p2] - E[X]) / (E[p2] - E[diag]) per window; E = err_mean over the 32 rows against dense attention; "
                           "X = gate128_p2 (C, full logits on H) or gate128_p2_projexact (B, e^t on H); P2 on every other key",
                   M_H="anchor mass of H (t6a scalar mass_H; equal to t6b f0.007812.M in every window)",
                   Cap8_H="t6b scalar f0.007812.r8.cap (S22 restricted capture)",
                   Gamma_H="mean over rows 1..31 of wk.p2.pH (projected version of prop:weighted restricted to H)",
                   Gamma_H_dense="mean over rows 1..31 of wk.p2.dH (dense version restricted to H)",
                   share_H="mean_rows(wk.p2.pH) / mean_rows(wk.p2.p)",
                   window_sets=dict(gap_pos="E[p2] - E[diag] > 0 (primary)", all="all test windows (literal definition; the closure "
                                    "changes sign where the gap is negative)", **{"gap_ge_1e-3": "E[p2] - E[diag] >= .001"}),
                   spearman="average ranks (code/anchor/rankstats.spearman)",
                   partial="code/anchor/b7_covariation.partial_spearman with covariate M_H (Pearson correlation of rank residuals "
                           "after an intercept and the rank of M_H; the statistic of the paper's partial rank correlations)",
                   abs_rho_difference="|rho(a)| - |rho(b)| on the same windows and the same resamples"),
               bootstrap="clusters task:seq resampled with replacement within task, 2000 resamples, seed 202609102; draws of "
                         "code/anchor/b7_covariation.bootstrap_draws (identical to b4_aggregate.cluster_bootstrap and the S21 "
                         "multi_cluster_boot); statistics recomputed on the pooled windows of each resample; 95% interval = 2.5/97.5% "
                         "quantiles of the finite resample values",
               window_counts=counts, results=res, summary_line=line,
               inputs=files, code={"path": "code/round2/T6/t6d_capture_closure.py", "sha256": sha(os.path.abspath(__file__))},
               elapsed_s=round(time.time() - t0, 1))
    with open(os.path.join(T6, "t6d_capture_vs_closure.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    write_md(out)
    print(line)


def f(x, d=3, sign=True):
    if x is None or not np.isfinite(x):
        return "-"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("0.", ".", 1)


def fc(st, d=3):
    c = st["ci95"]
    return f"{f(st['est'], d)} [{f(c[0], d)}, {f(c[1], d)}]" if c else f(st["est"], d)


def write_md(out):
    R, C = out["results"], out["window_counts"]
    L = ["# T6d: does Cap_8(H) predict the per-window closure? (review.short.md D.7 Experiment E)", "",
         out["note"], "",
         "Per test window: closure of arm X = (E[p2] - E[X]) / (E[p2] - E[diag]) with X = C (`gate128_p2`, full logits on H, P2 "
         "elsewhere) or B (`gate128_p2_projexact`, e^t on H, P2 elsewhere); H = top N/128 keys by anchor mass. Predictors: M_H (anchor "
         "mass of H), Cap_8(H) (S22 restricted capture) and Gamma_H/M (the part of P2's anchor-weighted kernel error against the "
         "diagnostic that lies on H, rows 1-31). Spearman with average ranks; partial Spearman given M_H as in S41; 95% cluster-bootstrap "
         "intervals (task:seq clusters within task, 2000 resamples, seed 202609102, the S21 draws).", ""]
    L += ["## What the numbers say", ""]
    for m in MODELS:
        p = R[m]["gap_pos"]
        parts = []
        for arm, lab in (("C", "the full-logit arm C"), ("B", "the projected arm B")):
            b = p[arm]
            best = b["largest_abs_rho"]
            lead = ", ".join(f"by {f(v['abs_rho_lead'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}] over {LABEL[o]}" for o, v in b["lead_of_largest"].items())
            parts.append(f"for {lab}, {LABEL[best]} has the largest correlation with the closure ({f(b['rho'][best]['est'])}), ahead {lead}; "
                         f"Cap_8(H) gives {fc(b['rho']['Cap8_H'])} and {fc(b['partial_given_M_H']['Cap8_H'])} after controlling for M_H")
        L.append(f"- **{NAME[m]}** ({C[m]['gap_pos']} windows with a positive gap): " + "; ".join(parts) + ".")
    L += ["", "## Windows", "", "| model | windows | gap <= 0 | gap > 0 (primary) | gap >= .001 | closure C: q10 / q50 / q90 (primary) | closure B: q10 / q50 / q90 |",
          "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        c = C[m]
        q = lambda arm: " / ".join(f(c["closure_quantiles"][arm][k], 3, False) for k in (10, 50, 90))  # noqa: E731
        L.append(f"| {NAME[m]} | {c['windows']} | {c['gap_le_0']} | {c['gap_pos']} | {c['gap_ge_1e3']} | {q('C')} | {q('B')} |")
    L += ["", "## Primary: windows with a positive gap", ""]
    L += ["| model | predictor | rho with closure C [CI] | rho with closure B [CI] | partial rho given M_H, C | partial rho given M_H, B |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        p = R[m]["gap_pos"]
        for pr in ("M_H", "Cap8_H", "Gamma_H"):
            pc = fc(p["C"]["partial_given_M_H"][pr]) if pr != "M_H" else "-"
            pb = fc(p["B"]["partial_given_M_H"][pr]) if pr != "M_H" else "-"
            L.append(f"| {NAME[m]} | {LABEL[pr]} | {fc(p['C']['rho'][pr])} | {fc(p['B']['rho'][pr])} | {pc} | {pb} |")
    L += ["", "Which predictor tracks the closure most closely (largest abs(rho); its lead in abs(rho) over each other predictor, computed on "
          "the same resamples):", "",
          "| model | arm | predictor with the largest abs(rho) | lead in abs(rho) over the others [CI] |", "|---|---|---|---|"]
    for m in MODELS:
        for arm in ("C", "B"):
            b = R[m]["gap_pos"][arm]
            lead = "; ".join(f"{LABEL[o]}: {f(v['abs_rho_lead'])} [{f(v['ci95'][0])}, {f(v['ci95'][1])}]" for o, v in b["lead_of_largest"].items())
            L.append(f"| {NAME[m]} | {arm} | {LABEL[b['largest_abs_rho']]} | {lead} |")
    L += ["", "Correlations among the predictors (primary windows) and secondary predictors:", "",
          "| model | rho(Cap_8(H), M_H) | rho(Gamma_H, M_H) | rho(Gamma_H, Cap_8(H)) | rho(Gamma_H dense, closure C / B) | rho(share on H, closure C / B) |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        p = R[m]["gap_pos"]
        pc = p["predictor_correlations"]
        L.append(f"| {NAME[m]} | {fc(pc['Cap8_H~M_H'])} | {fc(pc['Gamma_H~M_H'])} | {fc(pc['Gamma_H~Cap8_H'])} | "
                 f"{f(p['C']['secondary_rho']['Gamma_H_dense']['est'])} / {f(p['B']['secondary_rho']['Gamma_H_dense']['est'])} | "
                 f"{f(p['C']['secondary_rho']['share_H']['est'])} / {f(p['B']['secondary_rho']['share_H']['est'])} |")
    L += ["", "## Sensitivity: window sets", "", "| model | windows | arm | rho M_H | rho Cap_8(H) | rho Gamma_H/M | partial Cap_8(H) given M_H |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for sub, lab in (("all", "all (literal definition)"), ("gap_ge_1e-3", "gap >= .001")):
            b = R[m][sub]
            for arm in ("C", "B"):
                L.append(f"| {NAME[m]} | {lab} ({b['windows']}) | {arm} | {fc(b[arm]['rho']['M_H'])} | {fc(b[arm]['rho']['Cap8_H'])} | "
                         f"{fc(b[arm]['rho']['Gamma_H'])} | {fc(b[arm]['partial_given_M_H']['Cap8_H'])} |")
    L += ["", "## Provenance", "", f"- Code: `{out['code']['path']}` (sha256 `{out['code']['sha256']}`); runtime {out['elapsed_s']} s, CPU.",
          "- Inputs (read only):"]
    L += [f"  - `{p}` sha256 `{h}`" for p, h in out["inputs"].items()]
    L += ["  - the per-window npz files next to the sweep A summaries (wk.p2.pH, wk.p2.dH, wk.p2.p)",
          "- Statistics code reused unchanged: `code/anchor/rankstats.py` (spearman), `code/anchor/b7_covariation.py` (partial_spearman, "
          "bootstrap_draws, ci).", "", f"Summary: {out['summary_line']}"]
    with open(os.path.join(T6, "t6d_capture_vs_closure.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
