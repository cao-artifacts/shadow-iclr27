#!/usr/bin/env python3
"""Freeze the Experiment-1 prediction thresholds on ARCHIVED data only, before any fresh all-head output exists.

What the archived rows contain (checked): results/round1/S36/allhead/<model>/summary.jsonl holds, per window and pair,
the S36 errors (restricted / full / global / P2 float32 / gate) and the anchor predictors `ess` (1/sum p_a^2),
`f0.007812.mass` (anchor mass of the top N/128 keys) and `sink.wa` (anchor mass on positions 0-3), for all 1,824
head-layer pairs.  They do NOT contain the T6a exact-set arms (no gate128_p2, so no closure) nor the T6b variance
capture.  Closure labels on archived data therefore exist only for the two fixed heads per layer (128 pairs), from
results/round2/T6/t6a/<model>/summary.jsonl; their predictors are taken from the S36 rows of the same pairs/windows.

Targets (pair level, test items 4-7, S12 weighting):
  X      restricted - full <= .003 AND restricted - global < 0   (S36 rule (3) 'both'; primary)
  A      restricted - full <= .003                               (secondary)
  close  closure g = (P2 - gate128_p2) / (P2 - diag) >= .75, pairs with P2 - diag > 0 (T6 CLOSE; fixed heads only)
Predictors (pair median over the 40 test windows): ess (direction fixed a priori: low -> positive; S36 found failing
pairs at high ESS), mass128 (a priori: high -> positive), sink4 (direction = the orientation with archived AUROC >= .5).
Rule: one threshold per predictor x target, maximising balanced accuracy on the POOLED archived pairs (Llama + Qwen);
per-model thresholds are fitted as a secondary set; plus a secondary conjunction 'ess <= t1 AND mass128 >= t2'.

    source code/env.sh; python3 code/rebuttal/allhead/fit_thresholds.py   # -> code/rebuttal/allhead/prereg_allhead.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
sys.path.insert(0, str(_HERE))
import ahstats as S  # noqa: E402

MODELS = ("llama", "qwen")
HQ = {"llama": 24, "qwen": 32}
TEST = (4, 5, 6, 7)
S36_ROWS = "results/round1/S36/allhead/{m}/summary.jsonl"
S36_PAIRS = "results/round1/S36/allhead/{m}/pairs.jsonl"
T6A_ROWS = "results/round2/T6/t6a/{m}/summary.jsonl"
A_PRIORI = {"ess": "low", "mass128": "high", "sink4": None}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def archived_tables(root):
    """Per model: S36 all-pair table (labels X/A + predictors) and the fixed-pair closure table."""
    out = {}
    for m in MODELS:
        rows = [x for x in S.read_jsonl([root / S36_ROWS.format(m=m)]) if x["split"] == "test" and x["seq_index"] in TEST]
        g = S.Grid(rows)
        assert g.shape[1:] == (20, 2), g.shape
        pt = S.pair_table(g)
        # reproduce the archived per-pair table
        arch = {(x["layer"], x["head"]): x for x in S.read_jsonl([root / S36_PAIRS.format(m=m)])}
        dmax = 0.0
        for i, p in enumerate(g.pairs):
            a = arch[p]
            dmax = max(dmax, abs(pt["d_rf"][i] - a["d_rf"]), abs(pt["d_rg"][i] - a["d_rg"]))
            assert bool(pt["ok_A"][i]) == a["ok_A"] and bool(pt["ok_B"][i]) == a["ok_B"], p
            assert abs(pt["pred_ess"][i] - a["ess_test_p50"]) <= 1e-4 * max(1, a["ess_test_p50"]), p
        # closure on the fixed heads (T6 t6a rows; rename the arms to the t6a.* keys of the new rows)
        t6 = []
        for x in S.read_jsonl([root / T6A_ROWS.format(m=m)]):
            if x["seq_index"] not in TEST:
                continue
            t6.append(dict(layer=x["layer"], head=x["head"], cluster=x["cluster"], window=x["window"],
                           err_mean={f"t6a.{k}": v for k, v in x["err_mean"].items()}, scalars={}))
        gt = S.Grid(t6)
        assert gt.shape[1:] == (20, 2), gt.shape
        pv = {k: gt.pair_value(gt.arr(S.KEYS[k])) for k in ("p2", "diag", "g128_p2", "g128_proj")}
        gap = pv["p2"] - pv["diag"]
        with np.errstate(divide="ignore", invalid="ignore"):
            clo = np.where(gap > 0, (pv["p2"] - pv["g128_p2"]) / gap, np.nan)
        idx = [g.pi[p] for p in gt.pairs]
        fixed = dict(pairs=gt.pairs, closure=clo, gap=gap, defined=gap > 0, ok_close=np.where(gap > 0, clo >= S.CLOSE, False),
                     **{f"pred_{k}": pt[f"pred_{k}"][idx] for k in S.PRED})
        out[m] = dict(grid=g, table=pt, fixed=fixed, max_abs_diff_vs_archived_pairs=dmax)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(_HERE / "prereg_allhead.json"))
    ap.add_argument("--force", action="store_true", help="overwrite an existing prereg (never after fresh rows exist)")
    a = ap.parse_args()
    root = Path(a.root)
    if Path(a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} exists; thresholds are frozen")
    T = archived_tables(root)
    targets = {"X": lambda t: t["ok_X"], "A": lambda t: t["ok_A"]}
    fitted, insample = {}, {}
    # pooled (primary) and per model (secondary) thresholds for X, A over all pairs
    for tname, lab in targets.items():
        for scope in ("pooled",) + MODELS:
            ms = MODELS if scope == "pooled" else (scope,)
            y = np.concatenate([lab(T[m]["table"]) for m in ms])
            for p in S.PRED:
                x = np.concatenate([T[m]["table"][f"pred_{p}"] for m in ms])
                d = A_PRIORI[p] or ("high" if S.auroc(x, y) >= 0.5 else "low")
                rule = S.fit_threshold(x, y, d)
                fitted.setdefault(tname, {}).setdefault(scope, {})[p] = rule
                insample.setdefault(tname, {}).setdefault(scope, {})[p] = S.evaluate_rule(x, y, rule)
            xe = np.concatenate([T[m]["table"]["pred_ess"] for m in ms])
            xm = np.concatenate([T[m]["table"]["pred_mass128"] for m in ms])
            conj = S.fit_conjunction(xe, xm, y)
            fitted[tname][scope]["ess_and_mass128"] = conj
            mt = S.confusion(S.apply_conjunction(xe, xm, conj), y)
            insample[tname][scope]["ess_and_mass128"] = {k: (S.r(v, 4) if isinstance(v, float) else v) for k, v in mt.items()}
    # closure >= .75 on the archived fixed pairs (only pairs with a positive gap)
    for scope in ("pooled",) + MODELS:
        ms = MODELS if scope == "pooled" else (scope,)
        dfd = np.concatenate([T[m]["fixed"]["defined"] for m in ms])
        y = np.concatenate([T[m]["fixed"]["ok_close"] for m in ms])[dfd]
        for p in S.PRED:
            x = np.concatenate([T[m]["fixed"][f"pred_{p}"] for m in ms])[dfd]
            d = A_PRIORI[p] or ("high" if S.auroc(x, y) >= 0.5 else "low")
            if y.all() or not y.any():
                rule = dict(direction=d, threshold=None, note="one class only on the archived fixed pairs; no threshold")
                fitted.setdefault("close", {}).setdefault(scope, {})[p] = rule
                insample.setdefault("close", {}).setdefault(scope, {})[p] = dict(prevalence=float(y.mean()), n=int(y.size))
                continue
            rule = S.fit_threshold(x, y, d)
            fitted.setdefault("close", {}).setdefault(scope, {})[p] = rule
            insample.setdefault("close", {}).setdefault(scope, {})[p] = S.evaluate_rule(x, y, rule)
    desc = {}
    for m in MODELS:
        t, f = T[m]["table"], T[m]["fixed"]
        desc[m] = dict(pairs=len(T[m]["grid"].pairs), A=S.r(t["ok_A"].mean(), 4), B=S.r(t["ok_B"].mean(), 4),
                       X=S.r(t["ok_X"].mean(), 4), max_abs_diff_d_rf_d_rg_vs_archived_pairs_jsonl=T[m]["max_abs_diff_vs_archived_pairs"],
                       fixed_pairs=len(f["pairs"]), fixed_gap_le_0=int((~f["defined"]).sum()),
                       fixed_closure=S.q5(f["closure"]), fixed_share_close=S.r(f["ok_close"][f["defined"]].mean(), 4),
                       pred_ess=S.q5(t["pred_ess"]), pred_mass128=S.q5(t["pred_mass128"]), pred_sink4=S.q5(t["pred_sink4"]))
    inputs = {}
    for m in MODELS:
        for tmpl in (S36_ROWS, S36_PAIRS, T6A_ROWS):
            p = tmpl.format(m=m)
            inputs[p] = sha(root / p)
    prereg = dict(
        schema="rebuttal-allhead-prereg-v1",
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        written_before="any all-head capture or analysis of Set A, Set A8, the Mistral training items or the archived "
                       "items with the extended analyser; the only extended-analyser numbers in existence are the CPU "
                       "validation on the ARCHIVED two-head captures (results/rebuttal/allhead/dryrun)",
        script="code/rebuttal/allhead/fit_thresholds.py", script_sha256=sha(Path(__file__)),
        ahstats_sha256=sha(_HERE / "ahstats.py"), inputs_sha256=inputs,
        archived_content_check=dict(
            s36_rows_have=["ess", "log_ess", "anchor_entropy", "f0.007812.mass", "f0.015625.mass", "f0.062500.mass",
                           "sink.wa", "sink.pi", "the S36 errors (restricted/full/global/P2 float32/gate)"],
            s36_rows_lack=["T6a arms (gate128_p2, gate128_zero, projected-only, float64 P2/diag) -> no closure",
                           "T6b variance capture f0.007812.r8.cap"],
            closure_labels_available="only the 128 fixed head-layer pairs (heads 0 / Hq/2) of results/round2/T6/t6a"),
        definitions=dict(
            pair_value="window -> cluster (task:item) mean -> clusters equal within task -> tasks equal (S36/S12)",
            pair_predictor="median over the pair's 40 windows (S36 ess_test_p50)",
            X="d_rf = restricted - full <= .003 and d_rg = restricted - global < 0",
            A="d_rf <= .003", B="d_rg < 0",
            closure="g = (P2 - gate128_p2) / (P2 - diag) on the pair values (T6 gap_block); defined only if P2 - diag > 0; "
                    "close = g >= .75 (T6 CLOSE); pairs with P2 - diag <= 0 are counted and excluded from the closure test",
            closure_robustness="also reported on pairs with P2 - diag >= .002",
            capture="t6b.f0.007812.r8.cap = tr(B_H' J B_H) / sum_{l<=8} lambda_l(J), pair median over windows (and S12 mean)",
            predictors=dict(ess="pred.ess = s36 ess", mass128="pred.mass128 = s36 f0.007812.mass",
                            sink4="pred.sink4 = s36 sink.wa (anchor mass on positions 0-3)"),
            threshold_fit="maximise balanced accuracy over midpoints between distinct archived values; ties -> middle candidate",
            directions=dict(ess="low -> positive (a priori)", mass128="high -> positive (a priori)",
                            sink4="orientation with archived AUROC >= .5 (fitted on archived data)")),
        thresholds=fitted,
        archived_in_sample=insample,
        archived_description=desc,
        evaluation=dict(
            sets="fresh Set A (items 1,2,4,5) for llama, qwen, mistral; thresholds applied UNCHANGED; primary = the pooled "
                 "thresholds on every model (the only option for Mistral); secondary = the per-model thresholds on the same model",
            metrics="precision and recall of the positive class, specificity, balanced accuracy, AUROC (Mann-Whitney, "
                    "orientation = the frozen direction), prevalence; 95% intervals from the task-stratified cluster bootstrap "
                    "(2000 resamples, seed 202609102), labels and predictors recomputed in every resample",
            reading="descriptive transfer test; no pass/fail threshold is registered for the prediction metrics"),
        s36_rule_3=dict(A="share d_rf <= .003", B="share d_rg < 0", categories="min(A,B) >= .80 all_heads; [.50,.80) most_heads; < .50 narrow",
                        source="results/round1/S36/prereg.json decision_rule_(3) (sha256 0abe4915...)"),
    )
    Path(a.out).write_text(json.dumps(prereg, indent=1, sort_keys=True) + "\n")
    Path(str(a.out) + ".sha256").write_text(f"{sha(Path(a.out))}  {Path(a.out).name}\n")
    print(json.dumps(dict(out=a.out, thresholds_X_pooled=fitted["X"]["pooled"], close_pooled=fitted["close"]["pooled"],
                          insample_X=insample["X"]["pooled"], desc={m: {k: desc[m][k] for k in ("A", "B", "X", "fixed_share_close", "fixed_gap_le_0")} for m in MODELS}),
                     indent=1, default=str))


if __name__ == "__main__":
    main()
