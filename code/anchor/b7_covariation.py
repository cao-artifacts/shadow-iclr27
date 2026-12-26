"""b7_covariation: null-hypothesis controls for the error co-variation of Sec 5.2 (plan step S41, part 1 and 1b).

Section 5.2 reports that, across test windows, the Spearman correlation between the diagnostic error of the local
r=8 basis (local.r8.exactexp) and the error of the gated representation at m = N/64
(gate.anchor_mass.f0.015625.anchor_only) is .895 on Llama and .861 on Qwen. This script asks how much of that
pairing is carried by window statistics that could make a window hard for both approximations at once.

Inputs (read only)
  results/b4_test/{llama,qwen}/summary.jsonl                 archived per-window rows (errors, ESS, entropy, tail, ...)
  <norms>/{llama,qwen}/summary.jsonl                          capsweep rows of code/anchor/b7_covariation_norms.py
                                                              (part 1b: window-mean Vmax, errors under 4 normalizations)
Statistics (per model, over all test windows: 2240 Llama, 2880 Qwen)
  raw Spearman (average ranks, code/anchor/rankstats.py; must reproduce .895/.861 within .001)
  partial Spearman = Pearson correlation of the average-rank residuals after a least-squares fit on an intercept, the
  average ranks of the covariates and (group L) one dummy per layer. Covariate groups:
    C (concentration)  log ESS, anchor entropy, log tail mass T(N/64)
    D (difficulty)     window-mean whitened query displacement, remainder value dispersion (N/64), log window-mean Vmax
    L (layer)          layer fixed effects
    combined = C + D + L; also the round-1 sets (log ESS; log ESS + entropy) and the audit preview sets for comparison
  reference pairs (c): gate vs anchor_only.r0, gate vs global.r8.exactexp, gate vs local.r8.p2,
                       diagnostic vs gate.query_own_topk.f0.015625.drop (raw and combined partial)
  part 1b: raw and combined partial Spearman of the pair with the errors unnormalized (raw), divided by the value RMS
           (rms) and divided by ||o_i|| (onorm), plus the L2/Vmax errors recomputed from the captures (vmax, a check)
  (d) layer level: Spearman over layer medians (28 Llama + 36 Qwen = 64 layers), per model and pooled; partial on
      layer medians of the C and C+D covariates
95% intervals: the paper's cluster bootstrap (clusters = task:seq, resampled with replacement within each task,
2000 resamples, seed 202609102; the draws are generated in the same order as b4_aggregate.cluster_bootstrap, so they
are the resamples behind the paper's b4 CIs); every statistic is recomputed on the pooled windows of each resample.
The pre-registered reading of plan step S41 (reviews/round1_steps.md, review2 amendment) is evaluated at the end.

    python3 code/anchor/b7_covariation.py --norms results/round1/S41/norms_test \
        --out results/round1/S41/b7_covariation            # writes aggregate.json and aggregate.md
"""
from __future__ import annotations

import os

if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_var, "8")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from b4_aggregate import spearman as spearman_archived
from rankstats import average_ranks, spearman

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = ("llama", "qwen")
TAG = "f0.015625"
DIAG = "local.r8.exactexp"
GATE = f"gate.anchor_mass.{TAG}.anchor_only"
PAPER_RHO = {"llama": 0.895, "qwen": 0.861}
REPS, SEED = 2000, 202609102
REFERENCE_PAIRS = [                      # (name, x, y) with errors from results/b4_test err_mean
    ("gate~anchor_only.r0", GATE, "anchor_only.r0"),
    ("gate~global.r8.exactexp", GATE, "global.r8.exactexp"),
    ("gate~local.r8.p2", GATE, "local.r8.p2"),
    ("diag~gate.query_own_topk.drop", DIAG, f"gate.query_own_topk.{TAG}.drop"),
]
COV_C = ("log_ess", "entropy", "log_tail")
COV_D = ("qnorm", "disp", "log_vmax")
COVARIATE_SETS = {                      # name -> (continuous covariates, fixed effects: None | "layer" | "layer_head")
    "C": (COV_C, None),
    "D": (COV_D, None),
    "L": ((), "layer"),
    "combined": (COV_C + COV_D, "layer"),
    # robustness (not part of the pre-registered reading): one fixed effect per (layer, head) unit
    "combined_layer_head": (COV_C + COV_D, "layer_head"),
    # round-1 (b) and the audit preview (audit7/s41_partial_preview.json) sets, for comparison only
    "log_ess": (("log_ess",), None),
    "log_ess+entropy": (("log_ess", "entropy"), None),
    "log_tail": (("log_tail",), None),
    "D_without_vmax": (("qnorm", "disp"), None),
    "preview_all": (("log_ess", "log_tail", "qnorm", "disp"), None),
    "C+D": (COV_C + COV_D, None),
}
PREVIEW = {  # audit preview numbers quoted in reviews/round1_steps.md (S41, review2), not paper numbers; the preview's
    # "all controls" set was log ESS, log T, query displacement and value dispersion (identified by S41: .8486/.8573)
    "raw": (0.895, 0.861), "log_ess": (0.827, 0.833), "log_ess+entropy": (0.826, 0.840), "log_tail": (0.848, 0.859),
    "D_without_vmax": (0.915, 0.879), "preview_all": (0.849, 0.857), "L": (0.821, 0.811)}
NORMS = ("vmax", "raw", "rms", "onorm")
NORM_LABEL = {"vmax": "L2 / max_j||v_j|| (paper; recomputed from captures)", "raw": "unnormalized ||o_hat - o||",
              "rms": "L2 / value RMS", "onorm": "L2 / ||o_i||"}


# ------------------------------------------------------------------ data
def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_table(b4_rows, norm_rows):
    """Column arrays for one model, rows in the archived order; joins part-1b rows on (unit, window)."""
    nmap = {(r["unit"], r["window"]): r for r in norm_rows}
    missing = [(r["unit"], r["window"]) for r in b4_rows if (r["unit"], r["window"]) not in nmap]
    if missing:
        raise SystemExit(f"{len(missing)} b4 windows have no part-1b row, e.g. {missing[:3]}")
    t = defaultdict(list)
    for r in b4_rows:
        n = nmap[(r["unit"], r["window"])]
        if n["q_start"] != r["q_start"]:
            raise SystemExit(f"q_start differs for {r['unit']} {r['window']}")
        s, e = r["scalars"], r["err_mean"]
        t["cluster"].append(r["cluster"])
        t["task"].append(r["task"])
        t["layer"].append(r["layer"])
        t["layer_head"].append(1000 * r["layer"] + r["head"])
        t["log_ess"].append(np.log(s["ess"]))
        t["entropy"].append(s["anchor_entropy"])
        t["log_tail"].append(np.log(max(s[f"{TAG}.tail_mass"], 1e-9)))       # as b4_aggregate.features
        t["qnorm"].append(r["vec_mean"]["query_whitened_norm"])
        t["disp"].append(s[f"{TAG}.rem_value_dispersion"])
        t["log_vmax"].append(n["scalars"]["log_vmax_mean"])
        t["history"].append(s["history"])
        for key in {DIAG, GATE} | {y for _, _, y in REFERENCE_PAIRS}:
            t[f"b4.{key}"].append(e[key])
        for key, val in n["err_mean"].items():
            t[f"n.{key}"].append(val)
        t["check.vmax_first"].append(n["scalars"]["vmax_first"])
    out = {k: np.asarray(v) for k, v in t.items()}
    out["cluster"] = np.asarray(t["cluster"], dtype=object)
    out["task"] = np.asarray(t["task"], dtype=object)
    return out


# ------------------------------------------------------------------ statistics
def _orthonormal(z):
    q, r = np.linalg.qr(z)
    keep = np.abs(np.diag(r)) > 1e-9 * max(1.0, np.abs(np.diag(r)).max())
    return q[:, keep]


def design(ranks, covariates, fe_groups, n):
    """Orthonormal basis of [1, covariate ranks, one dummy per fixed-effect group (first dropped)]."""
    cols = [np.ones(n)] + [ranks[c] for c in covariates]
    if fe_groups is not None:
        levels = np.unique(fe_groups)
        cols += [(fe_groups == lv).astype(float) for lv in levels[1:]]
    return _orthonormal(np.column_stack(cols))


def resid_corr(q, rx, ry):
    ex = rx - q @ (q.T @ rx)
    ey = ry - q @ (q.T @ ry)
    den = np.sqrt(np.dot(ex, ex) * np.dot(ey, ey))
    return float(np.dot(ex, ey) / den) if den > 0 else float("nan")


def partial_spearman(x, y, covs=None, layer=None):
    """Partial Spearman of x and y given continuous covariates covs (dict or list of arrays) and, if layer is
    given, layer fixed effects. With no covariates it equals rankstats.spearman."""
    covs = list(covs.values()) if isinstance(covs, dict) else list(covs or [])
    ranks = {i: average_ranks(c) for i, c in enumerate(covs)}
    q = design(ranks, list(ranks), None if layer is None else np.asarray(layer), len(x))
    return resid_corr(q, average_ranks(x), average_ranks(y))


def partial_from_precision(x, y, covs):
    """Independent check: partial correlation of ranks from the inverse rank-correlation matrix."""
    r = np.corrcoef(np.vstack([average_ranks(v) for v in [x, y] + list(covs)]))
    p = np.linalg.inv(r)
    return float(-p[0, 1] / np.sqrt(p[0, 0] * p[1, 1]))


class Stats:
    """All window-level statistics of one model on one (re)sample of rows."""

    def __init__(self, t, idx):
        self.t, self.idx = t, idx
        self.groups = {"layer": t["layer"][idx], "layer_head": t["layer_head"][idx]}
        self._ranks = {}
        self._q = {}

    def rank(self, col):
        if col not in self._ranks:
            self._ranks[col] = average_ranks(self.t[col][self.idx])
        return self._ranks[col]

    def q(self, setname):
        if setname not in self._q:
            covs, fe = COVARIATE_SETS[setname] if setname != "none" else ((), None)
            self._q[setname] = design({c: self.rank(c) for c in covs}, covs, None if fe is None else self.groups[fe], len(self.idx))
        return self._q[setname]

    def corr(self, xcol, ycol, setname="none"):
        return resid_corr(self.q(setname), self.rank(xcol), self.rank(ycol))


def statistic_names():
    names = [("main", "none"), *[("main", s) for s in COVARIATE_SETS]]
    names += [(f"ref:{n}", s) for n, _, _ in REFERENCE_PAIRS for s in ("none", "combined")]
    names += [(f"norm:{nm}", s) for nm in NORMS for s in ("none", "combined")]
    names += [(f"norm_ref:{nm}:{n}", s) for nm in NORMS for n, _, _ in REFERENCE_PAIRS for s in ("none", "combined")]
    return names


def columns_of(stat):
    kind = stat.split(":")
    if kind[0] == "main":
        return f"b4.{DIAG}", f"b4.{GATE}"
    if kind[0] == "ref":
        _, x, y = next(p for p in REFERENCE_PAIRS if p[0] == kind[1])
        return f"b4.{x}", f"b4.{y}"
    if kind[0] == "norm":
        return f"n.{kind[1]}.{DIAG}", f"n.{kind[1]}.{GATE}"
    _, x, y = next(p for p in REFERENCE_PAIRS if p[0] == kind[2])
    return f"n.{kind[1]}.{x}", f"n.{kind[1]}.{y}"


def all_window_stats(t, idx):
    s = Stats(t, idx)
    return {f"{stat}|{cov}": s.corr(*columns_of(stat), cov) for stat, cov in statistic_names()}


LAYER_VARS = ("diag", "gate") + COV_C + COV_D


def layer_medians(t, idx, model_tag):
    lay = t["layer"][idx]
    order = np.argsort(lay, kind="stable")
    lay_s = lay[order]
    cuts = np.flatnonzero(np.diff(lay_s)) + 1
    groups = np.split(order, cuts)
    src = {"diag": t[f"b4.{DIAG}"], "gate": t[f"b4.{GATE}"], **{c: t[c] for c in COV_C + COV_D}}
    out = {v: np.array([np.median(src[v][idx][g]) for g in groups]) for v in LAYER_VARS}
    out["layer"] = lay_s[np.r_[0, cuts]]
    out["model"] = np.full(len(groups), model_tag)
    return out


def layer_stats(meds):
    """meds: {model: layer-median dict}; per-model and pooled (64 layers) raw and partial Spearman."""
    res = {}
    for model, m in meds.items():
        res[f"{model}|raw"] = spearman(m["diag"], m["gate"])
        res[f"{model}|C"] = partial_spearman(m["diag"], m["gate"], [m[c] for c in COV_C])
        res[f"{model}|C+D"] = partial_spearman(m["diag"], m["gate"], [m[c] for c in COV_C + COV_D])
    pooled = {v: np.concatenate([meds[m][v] for m in MODELS]) for v in LAYER_VARS}
    is_qwen = np.concatenate([np.full(len(meds[m]["diag"]), float(m == "qwen")) for m in MODELS])
    res["pooled64|raw"] = spearman(pooled["diag"], pooled["gate"])
    # model indicator enters as a covariate (its rank is a two-level step, i.e. a model fixed effect)
    res["pooled64|C"] = partial_spearman(pooled["diag"], pooled["gate"], [pooled[c] for c in COV_C] + [is_qwen])
    res["pooled64|C+D"] = partial_spearman(pooled["diag"], pooled["gate"], [pooled[c] for c in COV_C + COV_D] + [is_qwen])
    return res


def bootstrap_draws(clusters, reps=REPS, seed=SEED):
    """Row indices of each resample, drawing clusters within task exactly as b4_aggregate.cluster_bootstrap."""
    by_cluster = defaultdict(list)
    for i, c in enumerate(clusters):
        by_cluster[c].append(i)
    tasks = defaultdict(list)
    for c in sorted(by_cluster):
        tasks[c.split(":")[0]].append(c)
    rng = np.random.default_rng(seed)
    picks = []
    for task, cl in sorted(tasks.items()):
        idx = rng.integers(0, len(cl), size=(reps, len(cl)))
        picks.append([[cl[j] for j in row] for row in idx])
    draws = []
    for b in range(reps):
        rows = [i for part in picks for c in part[b] for i in by_cluster[c]]
        draws.append(np.asarray(rows, dtype=np.int64))
    return draws, {t: len(c) for t, c in sorted(tasks.items())}


def ci(samples):
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    return [float(v) for v in np.quantile(s, [0.025, 0.975])] if s.size else None


# ------------------------------------------------------------------ checks
def self_checks(t):
    """Implementation checks on the full data of one model (recorded in aggregate.json)."""
    x, y = t[f"b4.{DIAG}"], t[f"b4.{GATE}"]
    out = {}
    out["no_covariates_equals_rankstats"] = abs(partial_spearman(x, y) - spearman(x, y))
    covs = [t[c] for c in COV_C + COV_D]
    out["regression_vs_precision_matrix_CD"] = abs(partial_spearman(x, y, covs) - partial_from_precision(x, y, covs))
    # layer fixed effects = within-layer demeaning of the residualized ranks (Frisch-Waugh-Lovell)
    rx, ry = average_ranks(x), average_ranks(y)
    lay = t["layer"]
    dm = lambda r: r - np.array([r[lay == lv].mean() for lv in lay])  # noqa: E731
    ex, ey = dm(rx), dm(ry)
    out["layer_fe_vs_within_demeaning"] = abs(partial_spearman(x, y, layer=lay) - float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey))))
    out["pass"] = all(v < 1e-10 for v in out.values())
    return out


# ------------------------------------------------------------------ decision
def decide(res):
    """Pre-registered reading of S41 (review2 amendment of reviews/round1_steps.md)."""
    pt = lambda m, key: res[m]["window"][key]["estimate"]  # noqa: E731
    lo = lambda m, key: res[m]["window"][key]["ci95"][0]  # noqa: E731
    hi = lambda m, key: res[m]["window"][key]["ci95"][1]  # noqa: E731
    reproduce = {m: dict(rho=pt(m, "main|none"), paper=PAPER_RHO[m], within_001=abs(pt(m, "main|none") - PAPER_RHO[m]) <= 0.001)
                 for m in MODELS}
    a = {m: pt(m, "main|C") for m in MODELS}
    b = {m: pt(m, "main|D") for m in MODELS}
    comb = {m: pt(m, "main|combined") for m in MODELS}
    norms = {m: {nm: pt(m, f"norm:{nm}|combined") for nm in ("raw", "rms", "onorm")} for m in MODELS}
    ref_hi = {m: max(hi(m, f"ref:{n}|none") for n, _, _ in REFERENCE_PAIRS) for m in MODELS}
    ref_hi_partial = {m: max(hi(m, f"ref:{n}|combined") for n, _, _ in REFERENCE_PAIRS) for m in MODELS}
    cond_a = any(v < 0.5 for v in a.values())
    cond_b = any(v < 0.5 for v in b.values())
    c1 = all(v >= 0.7 for v in comb.values())
    c2 = all(v >= 0.7 for m in MODELS for v in norms[m].values())
    c3 = all(lo(m, "main|combined") > ref_hi[m] for m in MODELS)
    c3_partial = all(lo(m, "main|combined") > ref_hi_partial[m] for m in MODELS)
    # informational: the same CI separation with both sides measured under each alternative normalization
    sep_norm = {nm: {m: dict(main_ci_lower=lo(m, f"norm:{nm}|combined"),
                             ref_raw_ci_upper_max=max(hi(m, f"norm_ref:{nm}:{n}|none") for n, _, _ in REFERENCE_PAIRS),
                             ref_combined_ci_upper_max=max(hi(m, f"norm_ref:{nm}:{n}|combined") for n, _, _ in REFERENCE_PAIRS))
                     for m in MODELS} for nm in NORMS}
    if cond_a and cond_b:
        branch = "A+B"
    elif cond_a:
        branch = "A"
    elif cond_b:
        branch = "B"
    elif c1 and c2 and c3:
        branch = "C"
    else:
        branch = "D"
    return dict(branch=branch, reproduce_paper_rho=reproduce,
                A_partial_given_C=a, A_triggered=cond_a, B_partial_given_D=b, B_triggered=cond_b,
                C_combined_partial=comb, C_combined_ge_07=c1, C_normalizations_combined=norms, C_normalizations_ge_07=c2,
                C_ci_lower_combined={m: lo(m, "main|combined") for m in MODELS},
                C_reference_raw_ci_upper_max=ref_hi, C_ci_separation_raw_refs=c3,
                robustness_reference_combined_partial_ci_upper_max=ref_hi_partial,
                robustness_ci_separation_partial_refs=c3_partial, robustness_by_normalization=sep_norm)


# ------------------------------------------------------------------ main
def fmt(st, d=3):
    ci_ = f"[{st['ci95'][0]:.{d}f}, {st['ci95'][1]:.{d}f}]" if st.get("ci95") else "-"
    return f"{st['estimate']:.{d}f} {ci_}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--b4", default=str(REPO / "results" / "b4_test"))
    ap.add_argument("--norms", required=True, help="capsweep --out of b7_covariation_norms (part 1b)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--progress", type=int, default=0, help="print progress every N resamples (0 = off)")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    tables, report = {}, dict(step="S41", inputs={}, reps=args.reps, seed=args.seed, models={})
    for m in MODELS:
        b4p, np_ = (Path(args.b4) / m / "summary.jsonl").resolve(), (Path(args.norms) / m / "summary.jsonl").resolve()
        b4_rows, norm_rows = read_jsonl(b4p), read_jsonl(np_)
        tables[m] = build_table(b4_rows, norm_rows)
        rel = lambda p: str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)  # noqa: E731
        report["inputs"][m] = {"b4": dict(path=rel(b4p), sha256=sha256(b4p), rows=len(b4_rows)),
                               "norms": dict(path=rel(np_), sha256=sha256(np_), rows=len(norm_rows))}
    report["code_sha256"] = {p: sha256(HERE / p) for p in ("b7_covariation.py", "b7_covariation_norms.py", "rankstats.py", "b4_aggregate.py")}

    meds_full, layer_boot = {}, defaultdict(list)
    draws_all = {}
    for m in MODELS:
        t = tables[m]
        n = len(t["layer"])
        full_idx = np.arange(n)
        rec = dict(windows=n, clusters=len(set(t["cluster"])), layers=len(set(t["layer"])))
        # part-1b consistency: recomputed L2/Vmax errors against the archived err_mean
        chk = {}
        for _, x, y in [("main", DIAG, GATE)] + REFERENCE_PAIRS:
            for key in (x, y):
                d = np.abs(t[f"n.vmax.{key}"] - t[f"b4.{key}"])
                chk[key] = dict(max_abs=float(d.max()), n_le_1e6=int((d <= 1e-6).sum()), n=int(d.size))
        rec["vmax_recompute_vs_b4"] = chk
        rec["self_checks"] = self_checks(t)
        rec["archived_argsort_spearman_main"] = spearman_archived(t[f"b4.{DIAG}"], t[f"b4.{GATE}"])
        # covariate correlations (Spearman of each covariate with each error), for the reading of D
        rec["covariate_spearman"] = {c: dict(diag=spearman(t[c], t[f"b4.{DIAG}"]), gate=spearman(t[c], t[f"b4.{GATE}"]))
                                     for c in COV_C + COV_D}
        rec["covariate_intercorrelation"] = {f"{a}~{b}": spearman(t[a], t[b]) for i, a in enumerate(COV_C + COV_D)
                                             for b in (COV_C + COV_D)[i + 1:]}
        point = all_window_stats(t, full_idx)
        draws, per_task = bootstrap_draws(t["cluster"], args.reps, args.seed)
        draws_all[m] = draws
        rec["bootstrap"] = dict(clusters_per_task=per_task, reps=args.reps, seed=args.seed)
        boots = defaultdict(list)
        for b, idx in enumerate(draws, 1):
            for k, v in all_window_stats(t, idx).items():
                boots[k].append(v)
            if args.progress and b % args.progress == 0:
                print(json.dumps(dict(model=m, resamples=b, elapsed_s=round(time.time() - t0, 1))), flush=True)
        rec["window"] = {k: dict(estimate=v, ci95=ci(boots[k])) for k, v in point.items()}
        # paired contrasts inside the same resamples: combined partial of the pair minus each reference pair
        rec["paired_contrasts"] = {}
        for name, _, _ in REFERENCE_PAIRS:
            for ref_set in ("none", "combined"):
                key = f"ref:{name}|{ref_set}"
                diff = np.asarray(boots["main|combined"]) - np.asarray(boots[key])
                rec["paired_contrasts"][f"main|combined - {key}"] = dict(
                    estimate=point["main|combined"] - point[key], ci95=ci(diff))
        meds_full[m] = layer_medians(t, full_idx, m)
        report["models"][m] = rec
    # (d) layer level, with the same cluster resamples (drawn per model)
    layer_point = layer_stats(meds_full)
    for b in range(args.reps):
        meds = {m: layer_medians(tables[m], draws_all[m][b], m) for m in MODELS}
        for k, v in layer_stats(meds).items():
            layer_boot[k].append(v)
    report["layer_level"] = {k: dict(estimate=v, ci95=ci(layer_boot[k])) for k, v in layer_point.items()}
    report["layer_level_note"] = ("Spearman over per-layer medians of the window errors (80 windows per layer: 5 tasks x 4 test "
                                  "sequences x 2 heads x 2 windows); pooled64 pools the 28 Llama and 36 Qwen layers, and its "
                                  "partial versions add a model indicator")
    report["decision"] = decide(report["models"])
    report["preview_comparison"] = {k: dict(preview=v, now=[report["models"][m]["window"][f"main|{'none' if k == 'raw' else k}"]["estimate"] for m in MODELS])
                                    for k, v in PREVIEW.items()}
    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "aggregate.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    with open(os.path.join(args.out, "aggregate.md"), "w") as fh:
        fh.write(render_md(report))
    print(json.dumps(dict(branch=report["decision"]["branch"], elapsed_s=report["elapsed_s"],
                          raw=[report["models"][m]["window"]["main|none"]["estimate"] for m in MODELS],
                          combined=[report["models"][m]["window"]["main|combined"]["estimate"] for m in MODELS])))


def render_md(r):
    L = ["# S41 b7_covariation: null-hypothesis controls for the Sec 5.2 error co-variation", "",
         f"Pair: `{DIAG}` vs `{GATE}` (window err_mean, results/b4_test). Partial Spearman = correlation of average-rank "
         f"residuals; 95% CI = cluster bootstrap within task, {r['reps']} resamples, seed {r['seed']}.", ""]
    L += ["## Window level (per model)", "", "| statistic | covariates | Llama | Qwen |", "|---|---|---|---|"]
    lab = {"none": "none (raw Spearman)", "C": "C: log ESS, entropy, log T(N/64)", "D": "D: mean query disp., rem. value disp., log mean Vmax",
           "L": "L: layer fixed effects", "combined": "C + D + L (combined)", "log_ess": "log ESS (round 1)",
           "log_ess+entropy": "log ESS + entropy (round 1)", "log_tail": "log T(N/64)", "D_without_vmax": "D without log Vmax",
           "preview_all": "log ESS, log T, query disp., value disp. (audit preview 'all')", "C+D": "C + D (no layer FE)",
           "combined_layer_head": "C + D + (layer, head) fixed effects (robustness)"}
    for cov in ["none"] + list(COVARIATE_SETS):
        k = f"main|{cov}"
        L.append(f"| diag ~ gate | {lab[cov]} | " + " | ".join(fmt(r["models"][m]["window"][k]) for m in MODELS) + " |")
    for name, _, _ in REFERENCE_PAIRS:
        for cov in ("none", "combined"):
            k = f"ref:{name}|{cov}"
            L.append(f"| {name} | {lab[cov]} | " + " | ".join(fmt(r["models"][m]["window"][k]) for m in MODELS) + " |")
    L += ["", "## Part 1b: error normalizations (errors recomputed from the captures)", "",
          "| normalization | raw Spearman Llama | raw Qwen | combined partial Llama | combined partial Qwen |", "|---|---|---|---|---|"]
    for nm in NORMS:
        L.append(f"| {NORM_LABEL[nm]} | " + " | ".join(fmt(r["models"][m]["window"][f"norm:{nm}|{c}"]) for c in ("none", "combined") for m in MODELS) + " |")
    L += ["", "Reference pairs under each normalization (Llama / Qwen; raw Spearman, then combined partial):", ""]
    for nm in NORMS:
        for c in ("none", "combined"):
            L.append(f"- {nm}, {c}: " + "; ".join(f"{n} " + " / ".join(fmt(r['models'][m]['window'][f'norm_ref:{nm}:{n}|{c}']) for m in MODELS)
                                                  for n, _, _ in REFERENCE_PAIRS))
    L += ["", "## Paired contrasts (same resamples): combined partial of the pair minus a reference pair", "",
          "| contrast | Llama | Qwen |", "|---|---|---|"]
    for k in r["models"]["llama"]["paired_contrasts"]:
        L.append(f"| {k} | " + " | ".join(fmt(r["models"][m]["paired_contrasts"][k]) for m in MODELS) + " |")
    L += ["", "## Covariates: Spearman with each error", "", "| covariate | Llama diag | Llama gate | Qwen diag | Qwen gate |", "|---|---|---|---|---|"]
    for c in COV_C + COV_D:
        L.append(f"| {c} | " + " | ".join(f"{r['models'][m]['covariate_spearman'][c][e]:.3f}" for m in MODELS for e in ("diag", "gate")) + " |")
    L += ["", "## (d) Layer level (Spearman over layer medians)", "", "| set | raw | partial C | partial C+D |", "|---|---|---|---|"]
    for s in ("llama", "qwen", "pooled64"):
        L.append(f"| {s} | " + " | ".join(fmt(r["layer_level"][f"{s}|{c}"]) for c in ("raw", "C", "C+D")) + " |")
    d = r["decision"]
    L += ["", "## Pre-registered reading (reviews/round1_steps.md S41, review2)", "",
          f"- reproduce .895/.861 within .001: " + ", ".join(f"{m} {v['rho']:.4f} ({'ok' if v['within_001'] else 'FAIL'})" for m, v in d["reproduce_paper_rho"].items()),
          f"- (A) partial given C < .5 in either model: {d['A_triggered']} ({', '.join(f'{v:.3f}' for v in d['A_partial_given_C'].values())})",
          f"- (B) partial given D < .5 in either model: {d['B_triggered']} ({', '.join(f'{v:.3f}' for v in d['B_partial_given_D'].values())})",
          f"- (C) combined >= .7 both models: {d['C_combined_ge_07']} ({', '.join(f'{v:.3f}' for v in d['C_combined_partial'].values())}); "
          f"all three normalizations >= .7: {d['C_normalizations_ge_07']}; CI lower > every reference pair's raw CI upper: {d['C_ci_separation_raw_refs']} "
          f"(lower {', '.join(f'{v:.3f}' for v in d['C_ci_lower_combined'].values())} vs upper {', '.join(f'{v:.3f}' for v in d['C_reference_raw_ci_upper_max'].values())})",
          f"- robustness (not in the rule): CI lower > every reference pair's combined-partial CI upper: {d['robustness_ci_separation_partial_refs']} "
          f"(upper {', '.join(f'{v:.3f}' for v in d['robustness_reference_combined_partial_ci_upper_max'].values())})",
          f"- **branch: {d['branch']}**", "",
          "Informational, not in the rule: CI separation with both sides under the same normalization "
          "(main combined-partial CI lower vs max reference CI upper, raw refs / combined-partial refs):", ""]
    for nm, per in d["robustness_by_normalization"].items():
        L.append(f"- {nm}: " + "; ".join(f"{m} {v['main_ci_lower']:.3f} vs {v['ref_raw_ci_upper_max']:.3f} / {v['ref_combined_ci_upper_max']:.3f}"
                                           for m, v in per.items()))
    L += [""]
    L += ["## Checks", ""]
    for m in MODELS:
        rec = r["models"][m]
        worst = max(v["max_abs"] for v in rec["vmax_recompute_vs_b4"].values())
        L.append(f"- {m}: {rec['windows']} windows, {rec['clusters']} clusters, {rec['layers']} layers; recomputed L2/Vmax vs archived "
                 f"err_mean max |d| {worst:.1e}; self-checks pass: {rec['self_checks']['pass']}; archived argsort Spearman {rec['archived_argsort_spearman_main']:.4f}")
    L += ["", "Audit preview (reviews/round1_steps.md, not paper numbers) vs now (Llama, Qwen):", ""]
    for k, v in r["preview_comparison"].items():
        L.append(f"- {k}: preview {v['preview'][0]:.3f}/{v['preview'][1]:.3f}, now {v['now'][0]:.3f}/{v['now'][1]:.3f}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
