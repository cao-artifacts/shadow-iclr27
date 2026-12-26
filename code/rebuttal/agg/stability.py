"""stability: head-level stability and threshold-rule transfer between the archived test rows and fresh rows
(code review 1, F1/F5/F6). Imported by agg_fresh.py (`run`, `compare`, `predict`); not a script.

Unit. A *pair* is one (layer, captured query head) of a model: the two captured heads of every layer (Llama 28 x 2 = 56
pairs, Qwen 36 x 2 = 72, Mistral 32 x 2 = 64). A pair value is the S12 weighting of the per-window values
(code/round1/S36/s36_aggregate.py Grid.pair_value): window mean within each input (2 windows), inputs equal within a
task, tasks equal. A pair value therefore rests on (inputs x 2) windows: archived 4 inputs per task, fresh 16.
Closures are ratios of pair values, (P2 - X) / (P2 - diag). `capture_median` is the pooled median over the pair's windows
(not S12-weighted; with equal inputs per task it weighs the tasks equally).

Fresh sides (both sides restricted to the SAME tasks):
  setB               Set B (new books, per-item distinct filler; niah, vt, fwe) vs archived niah, vt, fwe
  setA_filler_indep  Set A fwe + lb_hotpotqa + lb_2wikimqa vs archived on the same three tasks
  setA_all           Set A all five tasks vs archived all five; NIAH/VT share filler text with the archived inputs
                     (8-gram overlap ~.99 / .92), so this side is NOT evidence from independent inputs.

Correlations. Spearman (average ranks) and Pearson of the archived vs fresh pair values. 95% intervals: (i) `inputs`:
inputs resampled within task, independently on the two sides (b4 / S36 draw scheme, 2000 resamples, seeds 202609102
archived and 202609103 fresh), pair values and the correlation recomputed; (ii) `pairs`: pairs resampled (seed
202609104), the uncertainty over which heads were captured. Caveat on (i): a resample repeats some inputs, which makes
every pair value noisier and attenuates the correlation, so the input-bootstrap distribution sits below the point
estimate (its median is reported); read the [inputs] interval as a conservative lower range, not as centred on the
estimate.

Rule transfer. A frozen pair rule (e.g. d_rf <= .003) evaluated on the archived pair values is the prediction of the same
rule on the fresh pair values. Predictor transfer: a threshold on a per-window predictor (pair value) is fitted on the
archived pairs only (balanced accuracy, agg_fresh.fit_threshold) and applied unchanged to the fresh pairs. Mistral has
no archived side: thresholds fitted on the pooled Llama + Qwen archived pairs (128) are applied unchanged to Mistral's
64 pairs (cross-model transfer). Every evaluation reports precision, recall, specificity, balanced accuracy, AUROC
(score fixed on the archived side), agreement, the fresh base rate and the constant-predictor agreement
max(base, 1 - base); metrics resting on fewer than 5 positives or negatives are flagged.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

import agg_fresh as A
import capagg

REPS = 2000
SEED_ARCH, SEED_FRESH, SEED_PAIRS = 202609102, 202609103, 202609104
MIN_CLASS = 5
TAG = A.TAG

SIDES = {
    "setB": dict(fresh="setB", tasks=("niah", "vt", "fwe"), independent=True,
                 label="Set B (new books, per-item distinct filler; niah, vt, fwe) vs archived test rows on niah, vt, fwe"),
    "setA_filler_indep": dict(fresh="setA", tasks=A.FILLER_INDEP, independent=True,
                              label="Set A filler-independent tasks (fwe, lb_hotpotqa, lb_2wikimqa) vs archived test rows on the same tasks"),
    "setA_all": dict(fresh="setA", tasks=A.TASKS5, independent=False,
                     label="Set A all five tasks vs archived all five tasks -- SHARES FILLER WITH THE ARCHIVED INPUTS ON NIAH/VT "
                           "(8-gram overlap ~.99 / .92); not evidence from independent inputs"),
}
CROSS_SIDES = ("setB", "setA_filler_indep")

COMP = {  # per-window components: (analyzer, field, key)
    "restricted": ("t6b", "err_mean", f"{TAG}.restricted.r8"), "local": ("t6b", "err_mean", "local.r8.exactexp"),
    "global": ("t6b", "err_mean", "global.r8.exactexp"), "hprime": ("t6b", "err_mean", f"{TAG}.hprime.r8"),
    "cap": ("t6b", "scalars", f"{TAG}.r8.cap"),
    "p2": ("t6a", "err_mean", "p2"), "diag": ("t6a", "err_mean", "diag"), "gate128_p2": ("t6a", "err_mean", "gate128_p2"),
    "projexact": ("t6a", "err_mean", "gate128_p2_projexact"), "sink_only": ("t6a", "err_mean", "sink_only_p2"),
    "mass_H": ("t6a", "scalars", "mass_H"), "mass_S": ("t6a", "scalars", "mass_S"),
    "l8ee": ("h2lab", "err_mean", "local.r8.exactexp"), "g8ee": ("h2lab", "err_mean", "global.r8.exactexp"),
    "l8p2": ("h2lab", "err_mean", "local.r8.p2"), "g8p2": ("h2lab", "err_mean", "global.r8.p2"),
    "ess": ("b4", "scalars", "ess"), "anchor_entropy": ("b4", "scalars", "anchor_entropy"),
    "tail_mass_128": ("b4", "scalars", f"{TAG}.tail_mass"),
}
QUANT = {  # pair quantity: (components, function of the component pair values)
    "d_rf": (("restricted", "local"), lambda c: c["restricted"] - c["local"]),
    "d_rg": (("restricted", "global"), lambda c: c["restricted"] - c["global"]),
    "d_hl": (("hprime", "local"), lambda c: c["hprime"] - c["local"]),
    "restricted": (("restricted",), lambda c: c["restricted"]), "local": (("local",), lambda c: c["local"]),
    "global": (("global",), lambda c: c["global"]),
    "capture_mean": (("cap",), lambda c: c["cap"]),
    "closure_gate128_p2": (("p2", "gate128_p2", "diag"), lambda c: (c["p2"] - c["gate128_p2"]) / (c["p2"] - c["diag"])),
    "closure_projexact": (("p2", "projexact", "diag"), lambda c: (c["p2"] - c["projexact"]) / (c["p2"] - c["diag"])),
    "closure_sink_only": (("p2", "sink_only", "diag"), lambda c: (c["p2"] - c["sink_only"]) / (c["p2"] - c["diag"])),
    "g8_l8.dE_diag": (("l8ee", "g8ee"), lambda c: c["l8ee"] - c["g8ee"]),
    "g8_l8.dE_P2": (("l8p2", "g8p2"), lambda c: c["l8p2"] - c["g8p2"]),
    "mass_H": (("mass_H",), lambda c: c["mass_H"]), "mass_S": (("mass_S",), lambda c: c["mass_S"]),
    "ess": (("ess",), lambda c: c["ess"]), "anchor_entropy": (("anchor_entropy",), lambda c: c["anchor_entropy"]),
    "tail_mass_128": (("tail_mass_128",), lambda c: c["tail_mass_128"]),
}
CORR_QUANTS = ("d_rf", "d_rg", "d_hl", "closure_gate128_p2", "closure_projexact", "closure_sink_only", "capture_mean",
               "capture_median", "g8_l8.dE_diag", "g8_l8.dE_P2", "restricted", "local", "global", "mass_H", "mass_S", "ess")
RULES = {  # pair rules: (quantity, op, threshold); "both" is d_rf <= .003 and d_rg < 0
    "d_rf <= .003": ("d_rf", "<=", A.THR_RF), "d_rg < 0": ("d_rg", "<", 0.0), "both (d_rf <= .003 and d_rg < 0)": None,
    "closure_gate128_p2 >= .75": ("closure_gate128_p2", ">=", A.THR_CLOSE),
    "closure_projexact >= .75": ("closure_projexact", ">=", A.THR_CLOSE),
    "capture_median >= .95": ("capture_median", ">=", A.CAP_HI), "d_hl <= .003": ("d_hl", "<=", A.THR_RF),
}
PREDICTORS = ("mass_H", "mass_S", "ess", "anchor_entropy")
OUTCOMES = ("d_rf <= .003", "d_rg < 0", "closure_gate128_p2 >= .75")
NEEDED = ("t6a", "t6b", "h2lab", "b4")


# ------------------------------------------------------------------ pair grid
class PairGrid:
    """Per-window components of one (collection, model, task subset) on a [pair, input, window] grid."""

    def __init__(self, rows_by_an, tasks, extra=None):
        tasks = set(tasks)
        rows = {an: [r for r in rs if r["task"] in tasks] for an, rs in rows_by_an.items() if an != "b6"}
        if not rows:
            raise A.AggError("no rows for the pair grid")
        ref = rows.get("t6b") or next(iter(rows.values()))
        self.pairs = sorted({(r["layer"], r["head"]) for r in ref})
        self.clusters = sorted({r["cluster"] for r in ref})
        self.tasks = sorted({A.task_of(c) for c in self.clusters})
        if set(self.tasks) != tasks:
            raise A.AggError(f"pair grid: tasks {self.tasks} != requested {sorted(tasks)}")
        pi = {p: i for i, p in enumerate(self.pairs)}
        ci = {c: i for i, c in enumerate(self.clusters)}
        wi = {w: i for i, w in enumerate(A.WINDOWS)}
        self.task_cols = {t: np.array([ci[c] for c in self.clusters if A.task_of(c) == t]) for t in self.tasks}
        shape = (len(self.pairs), len(self.clusters), len(A.WINDOWS))
        self.arr = {}
        comps = dict(COMP, **(extra or {}))
        for name, spec in comps.items():
            an, field, key = spec[:3]
            minus = spec[3] if len(spec) > 3 else None
            if an not in rows:
                continue
            a = np.full(shape, np.nan)
            for r in rows[an]:
                v = r[field][key] - (r[field][minus] if minus else 0.0)
                a[pi[(r["layer"], r["head"])], ci[r["cluster"]], wi[r["window"]]] = v
            if np.isnan(a).any():
                raise A.AggError(f"pair grid: component {name} incomplete ({int(np.isnan(a).sum())} empty cells)")
            self.arr[name] = a
        self.n_inputs = len(self.clusters)
        self.windows_per_pair = len(self.clusters) * len(A.WINDOWS)
        self.inputs_per_task = {t: int(len(v)) for t, v in self.task_cols.items()}

    def keys(self):
        return [f"L{p[0]}.h{p[1]}" for p in self.pairs]

    def draws(self, seed, reps=REPS):
        rng = np.random.default_rng(seed)
        return {t: rng.integers(0, len(self.task_cols[t]), size=(reps, len(self.task_cols[t]))) for t in self.tasks}

    def comp(self, name, draws=None):
        cm = self.arr[name].mean(axis=2)                             # [P, C]
        if draws is None:
            return np.mean([cm[:, self.task_cols[t]].mean(axis=1) for t in self.tasks], axis=0)
        out = 0.0
        for t in self.tasks:
            ct = cm[:, self.task_cols[t]]
            out = out + ct[:, draws[t]].mean(axis=2)                 # [P, reps]
        return out / len(self.tasks)

    def quant(self, q, draws=None):
        if q == "capture_median":
            a = self.arr["cap"]
            if draws is None:
                return np.median(a.reshape(a.shape[0], -1), axis=1)
            idx = np.concatenate([self.task_cols[t][draws[t]] for t in self.tasks], axis=1)   # [reps, C]
            b = a[:, idx, :]                                                                    # [P, reps, C, W]
            return np.median(b.reshape(b.shape[0], b.shape[1], -1), axis=2)
        comps, fn = QUANT[q] if q in QUANT else ((q,), lambda c, q=q: c[q])
        return fn({k: self.comp(k, draws) for k in comps})

    def has(self, q):
        if q == "capture_median":
            return "cap" in self.arr
        comps = QUANT[q][0] if q in QUANT else (q,)
        return all(k in self.arr for k in comps)

    def describe(self):
        return dict(pairs=len(self.pairs), inputs=self.n_inputs, inputs_per_task=self.inputs_per_task,
                    windows_per_pair=self.windows_per_pair, tasks=self.tasks)


# ------------------------------------------------------------------ statistics
def _corr_cols(x, y):
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    den = np.sqrt((xc ** 2).sum(axis=0) * (yc ** 2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (xc * yc).sum(axis=0) / den


def _ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [0.025, 0.975])] if v.size else None


def correlation(ga, gf, q, da, df, pair_idx):
    x, y = ga.quant(q), gf.quant(q)
    xb, yb = ga.quant(q, da), gf.quant(q, df)                        # [P, reps]
    rho_in = _corr_cols(rankdata(xb, axis=0), rankdata(yb, axis=0))
    r_in = _corr_cols(xb, yb)
    xs, ys = x[pair_idx].T, y[pair_idx].T                             # [P, reps]
    rho_p = _corr_cols(rankdata(xs, axis=0), rankdata(ys, axis=0))
    r_p = _corr_cols(xs, ys)
    return dict(pairs=len(x), spearman=capagg.spearman(x, y), spearman_ci95_inputs=_ci(rho_in), spearman_ci95_pairs=_ci(rho_p),
                spearman_boot_median_inputs=float(np.nanmedian(rho_in)),
                pearson=A.pearson(x, y), pearson_ci95_inputs=_ci(r_in), pearson_ci95_pairs=_ci(r_p),
                pearson_boot_median_inputs=float(np.nanmedian(r_in)),
                archived_median=float(np.median(x)), fresh_median=float(np.median(y)))


def auroc(score, act):
    score, act = np.asarray(score, float), np.asarray(act, bool)
    P, N = int(act.sum()), int((~act).sum())
    if P == 0 or N == 0:
        return None
    r = rankdata(score)
    return float((r[act].sum() - P * (P + 1) / 2) / (P * N))


def metrics(pred, score, act, fit_side=None):
    """Transfer metrics on the evaluated (fresh) side; `fit_side` = labels the rule/threshold was taken from."""
    act = np.asarray(act, bool)
    c = A.confusion(pred, act)
    P, N = int(act.sum()), int((~act).sum())
    base = P / len(act)
    const = max(base, 1 - base)
    c.update(n_positive=P, n_negative=N, base_rate=base, constant_baseline_agreement=const,
             constant_baseline_class="positive" if base >= 0.5 else "negative",
             agreement_minus_constant=c["agreement"] - const, auroc=auroc(score, act))
    flags = []
    if min(P, N) < MIN_CLASS:
        flags.append(f"uninformative: {P} positives / {N} negatives on the evaluated side (< {MIN_CLASS})")
    if fit_side is not None:
        fp, fn_ = int(np.sum(fit_side)), int(np.sum(~np.asarray(fit_side, bool)))
        c.update(fit_n_positive=fp, fit_n_negative=fn_)
        if min(fp, fn_) < MIN_CLASS:
            flags.append(f"fit side has {fp} positives / {fn_} negatives (< {MIN_CLASS})")
    if c["agreement"] < const - 1e-12:
        flags.append("agreement BELOW the constant predictor")
    elif abs(c["agreement"] - const) <= 1e-12:
        flags.append("agreement EQUALS the constant predictor")
    c["flags"] = flags
    return c


def rule_labels(g, rule):
    spec = RULES[rule]
    if spec is None:
        d_rf, d_rg = g.quant("d_rf"), g.quant("d_rg")
        return (d_rf <= A.THR_RF) & (d_rg < 0), np.minimum(A.THR_RF - d_rf, -d_rg)
    q, op, t = spec
    x = g.quant(q)
    lab = A._op(op, x, t)
    return lab, (-x if op in ("<", "<=") else x)          # score: larger = more likely positive


def rule_ok(g, rule):
    spec = RULES[rule]
    return g.has("d_rf") and g.has("d_rg") if spec is None else g.has(spec[0])


def rule_transfer(ga, gf, rule):
    la, sa = rule_labels(ga, rule)
    lf, _ = rule_labels(gf, rule)
    rec = dict(rule=rule, archived_share=float(la.mean()), fresh_share=float(lf.mean()),
               transfer=metrics(la, sa, lf, fit_side=la),
               failing_archived=[k for k, v in zip(ga.keys(), la) if not v], failing_fresh=[k for k, v in zip(gf.keys(), lf) if not v],
               prediction="the archived pair label; AUROC scores the fresh labels with the archived continuous value")
    return rec


def predictor_transfer(xa, la, xf, lf, predictor, outcome, fit_label):
    rule = A.fit_threshold(xa, la)
    rec = dict(predictor=predictor, outcome=outcome, fit_on=fit_label, n_fit_pairs=int(len(xa)), n_eval_pairs=int(len(xf)),
               rule=rule, fit_positive_rate=float(np.mean(la)), eval_positive_rate=float(np.mean(lf)))
    if rule is None:
        rec["skipped"] = "the fit side has only one class"
        return rec
    sgn = 1.0 if rule["direction"] == "ge" else -1.0
    rec["fit_in_sample"] = metrics(A.apply_threshold(rule, xa), sgn * np.asarray(xa), la)
    rec["evaluated"] = metrics(A.apply_threshold(rule, xf), sgn * np.asarray(xf), lf, fit_side=la)
    return rec


def _outcome_labels(g, outcome):
    lab, _ = rule_labels(g, outcome)
    return lab


# ------------------------------------------------------------------ one model
def model_job(job):
    """All sides of one model. Returns correlations, rule transfers, predictor transfers and the pair values needed for
    the pooled cross-model fit."""
    cfg, m = job["cfg"], job["model"]
    load = lambda coll: A.load_rows_for(cfg, coll, m, job["root"], job["layout"], job["overrides"], NEEDED,   # noqa: E731
                                        keep=("scalars", "err_mean"))
    arch = load("paper") if m in ("llama", "qwen") else {}
    fresh = {c: load(c) for c in ("setA", "setB")}
    out = dict(model=m, sides={}, pooled={})
    for side, sd in SIDES.items():
        rows_f = fresh.get(sd["fresh"]) or {}
        if not all(an in rows_f for an in NEEDED):
            out["sides"][side] = dict(skipped=f"{sd['fresh']} rows of {NEEDED} not all present")
            continue
        gf = PairGrid(rows_f, sd["tasks"])
        rec = dict(fresh=gf.describe(), fresh_shares={r: float(rule_labels(gf, r)[0].mean()) for r in RULES if rule_ok(gf, r)},
                   fresh_values={q: [float(v) for v in gf.quant(q)] for q in (*PREDICTORS, *[RULES[o][0] for o in OUTCOMES])},
                   fresh_labels={o: [bool(v) for v in _outcome_labels(gf, o)] for o in OUTCOMES}, pair_keys=gf.keys())
        if arch:
            ga = PairGrid(arch, sd["tasks"])
            if ga.keys() != gf.keys():
                raise A.AggError(f"{m} {side}: archived and fresh pairs differ")
            da, df = ga.draws(SEED_ARCH), gf.draws(SEED_FRESH)
            pair_idx = np.random.default_rng(SEED_PAIRS).integers(0, len(ga.pairs), size=(REPS, len(ga.pairs)))
            rec["archived"] = ga.describe()
            rec["correlations"] = {q: correlation(ga, gf, q, da, df, pair_idx) for q in CORR_QUANTS if ga.has(q) and gf.has(q)}
            rec["rule_transfer"] = {r: rule_transfer(ga, gf, r) for r in RULES if rule_ok(ga, r) and rule_ok(gf, r)}
            rec["predictor_transfer"] = []
            for p in PREDICTORS:
                for o in OUTCOMES:
                    rec["predictor_transfer"].append(predictor_transfer(
                        ga.quant(p), _outcome_labels(ga, o), gf.quant(p), _outcome_labels(gf, o), p, o,
                        f"{m} archived pairs ({ga.n_inputs} inputs, {ga.windows_per_pair} windows per pair)"))
            out["pooled"][side] = dict(values={p: [float(v) for v in ga.quant(p)] for p in PREDICTORS},
                                       labels={o: [bool(v) for v in _outcome_labels(ga, o)] for o in OUTCOMES},
                                       archived=ga.describe())
        out["sides"][side] = rec
    return out


def cross_model(results, target="mistral", sources=("llama", "qwen")):
    """Thresholds fitted on the pooled archived pairs of `sources`, applied unchanged to `target`'s fresh pairs."""
    out = {}
    by = {r["model"]: r for r in results}
    if target not in by or not all(s in by for s in sources):
        return out
    for side in CROSS_SIDES:
        tgt = by[target]["sides"].get(side, {})
        if "fresh_values" not in tgt or not all(side in by[s]["pooled"] for s in sources):
            continue
        rows = []
        for p in PREDICTORS:
            xa = np.concatenate([by[s]["pooled"][side]["values"][p] for s in sources])
            for o in OUTCOMES:
                la = np.concatenate([by[s]["pooled"][side]["labels"][o] for s in sources])
                rows.append(predictor_transfer(xa, la, np.asarray(tgt["fresh_values"][p]), np.asarray(tgt["fresh_labels"][o]), p, o,
                                               f"pooled {'+'.join(sources)} archived pairs ({len(xa)})"))
        out[side] = dict(label=f"{target} {SIDES[side]['label'].split(' vs ')[0]}, thresholds fitted on the archived "
                               f"{'+'.join(sources)} pairs of the same tasks", target=target, fresh=tgt["fresh"], fresh_shares=tgt["fresh_shares"], predictor_transfer=rows,
                         note="cross-model transfer: no Mistral archived rows exist; the thresholds were fitted on the pooled "
                              "Llama + Qwen archived pairs of the same tasks and applied unchanged")
    return out


def run(cfg, root, layout, overrides, models, workers):
    jobs = [dict(cfg=cfg, model=m, root=root, layout=layout, overrides=overrides) for m in models]
    w = max(1, min(int(workers), A.MAX_WORKERS, len(jobs)))
    if w == 1:
        results = [model_job(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=w) as ex:
            results = list(ex.map(model_job, jobs))
    heads = dict(definition=__doc__, reps=REPS, seeds=dict(archived=SEED_ARCH, fresh=SEED_FRESH, pairs=SEED_PAIRS),
                 sides={s: dict(label=SIDES[s]["label"], independent=SIDES[s]["independent"], tasks=list(SIDES[s]["tasks"]),
                                fresh_collection=SIDES[s]["fresh"], models={}) for s in SIDES})
    predict = dict(definition="threshold on a predictor pair value fitted on archived pairs only, applied unchanged",
                   sides={s: {} for s in SIDES})
    for r in results:
        for s, rec in r["sides"].items():
            heads["sides"][s]["models"][r["model"]] = {k: v for k, v in rec.items()
                                                       if k not in ("fresh_values", "fresh_labels", "predictor_transfer")}
            if "predictor_transfer" in rec:
                predict["sides"][s][r["model"]] = rec["predictor_transfer"]
    predict["cross_model"] = cross_model(results)
    heads["cross_model_shares"] = {s: v["fresh_shares"] for s, v in predict["cross_model"].items()}
    return heads, predict


# ------------------------------------------------------------------ markdown
def _f(x, k=3):
    return A.fmt(x, k)


def _civ(v, ci, k=3):
    return f"{_f(v, k)} [{_f(ci[0], k)}, {_f(ci[1], k)}]" if ci else _f(v, k)


def write_md(heads, predict, path):
    L = ["# Head-level stability and threshold transfer: archived test rows vs fresh rows", "",
         "Unit: pair = (layer, one of the two captured query heads); Llama 56, Qwen 72, Mistral 64 pairs. Pair value = S12 "
         "weighting (window mean per input, inputs equal within task, tasks equal); closures are ratios of pair values. "
         "Spearman/Pearson 95% intervals: [inputs] resample inputs within task on both sides independently; [pairs] resample "
         f"pairs ({REPS} resamples); the [inputs] interval is attenuated (resampled inputs add noise to every pair value), so "
         "it sits below the point estimate and is conservative on the low side. Rule thresholds are fitted on archived rows only. base = fresh positive rate; const = "
         "agreement of the constant predictor max(base, 1-base). Flags mark < 5 positives or negatives and agreement not above "
         "the constant predictor.", ""]
    for s, sd in heads["sides"].items():
        L += [f"## {s}: {sd['label']}", ""]
        for m, rec in sd["models"].items():
            if "skipped" in rec:
                L += [f"### {m}: skipped ({rec['skipped']})", ""]
                continue
            fr = rec["fresh"]
            if "archived" not in rec:
                L += [f"### {m} (no archived side; fresh {fr['inputs']} inputs, {fr['windows_per_pair']} windows per pair)", "",
                      "Fresh pair shares: " + ", ".join(f"{k}: {_f(v)}" for k, v in rec["fresh_shares"].items()), ""]
                continue
            ar = rec["archived"]
            L += [f"### {m}: {ar['pairs']} pairs; archived {ar['inputs']} inputs ({ar['windows_per_pair']} windows per pair), "
                  f"fresh {fr['inputs']} inputs ({fr['windows_per_pair']} windows per pair)", "",
                  "| quantity | Spearman [inputs] [pairs] | Pearson [inputs] | archived median | fresh median |", "|---|---|---|---|---|"]
            for q, c in rec["correlations"].items():
                L.append(f"| {q} | {_civ(c['spearman'], c['spearman_ci95_inputs'])} [{_f(c['spearman_ci95_pairs'][0])}, "
                         f"{_f(c['spearman_ci95_pairs'][1])}] | {_civ(c['pearson'], c['pearson_ci95_inputs'])} | "
                         f"{_f(c['archived_median'], 4)} | {_f(c['fresh_median'], 4)} |")
            L += ["", "| rule (archived label -> fresh label) | archived share | base | precision | recall | specificity | BA | AUROC | "
                      "agreement | const | flags |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r, t in rec["rule_transfer"].items():
                x = t["transfer"]
                L.append(f"| {r} | {_f(t['archived_share'])} | {_f(x['base_rate'])} | {_f(x['precision'])} | {_f(x['recall'])} | "
                         f"{_f(x['specificity'])} | {_f(x['balanced_accuracy'])} | {_f(x['auroc'])} | {_f(x['agreement'])} | "
                         f"{_f(x['constant_baseline_agreement'])} | {'; '.join(x['flags']) or '-'} |")
            L.append("")
            pr = predict["sides"].get(s, {}).get(m, [])
            if pr:
                L += _predict_table(pr, f"Predictor thresholds fitted on {m} archived pairs, applied to {m} fresh pairs")
    for s, cm in predict.get("cross_model", {}).items():
        L += [f"## Cross-model transfer to {cm['target']} ({s}): {cm['label']}", "", cm["note"] + f"; {cm['fresh']['pairs']} pairs, "
              f"{cm['fresh']['inputs']} inputs, {cm['fresh']['windows_per_pair']} windows per pair.", "",
              "Fresh pair shares: " + ", ".join(f"{k}: {_f(v)}" for k, v in cm["fresh_shares"].items()), ""]
        L += _predict_table(cm["predictor_transfer"], "Thresholds from pooled Llama + Qwen archived pairs")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def _predict_table(rows, title):
    L = [f"{title}:", "", "| predictor -> outcome | threshold | fit BA | fit pos/neg | base | precision | recall | specificity | BA | "
         "AUROC | agreement | const | flags |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "skipped" in r:
            L.append(f"| {r['predictor']} -> {r['outcome']} | - | - | - | - | - | - | - | - | - | - | - | {r['skipped']} |")
            continue
        e, ru = r["evaluated"], r["rule"]
        L.append(f"| {r['predictor']} -> {r['outcome']} | {'>=' if ru['direction'] == 'ge' else '<='} {ru['threshold']:.4g} | "
                 f"{_f(ru['balanced_accuracy_fit'])} | {e['fit_n_positive']}/{e['fit_n_negative']} | {_f(e['base_rate'])} | "
                 f"{_f(e['precision'])} | {_f(e['recall'])} | {_f(e['specificity'])} | {_f(e['balanced_accuracy'])} | {_f(e['auroc'])} | "
                 f"{_f(e['agreement'])} | {_f(e['constant_baseline_agreement'])} | {'; '.join(e['flags']) or '-'} |")
    return L + [""]
