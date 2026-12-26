"""Aggregate the S47 b6_baselines sweep (test split) into results/round1/S47/aggregate.{json,md}.

Statistics follow capagg / b4_aggregate: window means are averaged within a cluster (task:seq), clusters weigh equally
within a task and tasks equally; 95% CIs are cluster bootstraps within task, 2000 resamples, seed 202609102; paired
differences are formed per window and averaged within a cluster before the bootstrap.

Sections of aggregate.json
  windows, clusters   counts per model
  regression          acceptance: per-window |diff| against results/b4_test (a1 drop / zero-order, per-query drop),
                      results/round1/S20 (per-query zero-order), results/round1/S24 (k-bar_O, tilted first moment,
                      4-anchor rows, equal-cost drop arms = the S24 (2) overlap), and the cluster-mean targets
  levels              model|<sel>.<tag>.<rem> -> cluster mean [CI] of the window-mean L2/Vmax error (every error key)
  costs               <sel>.<tag>.<rem> -> key pairs and tight MACs per block over dense, state numbers and the total
                      storage B, closed form at N = 16352 and N = 4096 (budget_map / cost_ledger of S72 / S09) and the
                      cluster-weighted mean over the test windows of each model (model|...)
  same_m              model|<cell>|vs_ours_zo   cell - our zero-order gate with the same number of anchor rows (a1 or a4)
                      model|<cell>|vs_ours_same_rem   cell - our selector (same n_a) with the same remainder
                      model|<cell>|vs_drop      cell - the same selector with the remainder dropped
  same_B              model|<cell> -> cell - our zero-order gate (same n_a) at the exact-set size m'_B with the same
                      total storage B = m_eff (d + d_v) + state; mean m'_B / m
  equal_cost          model|<sel>.<tag>.<rem>.<ledger> -> remainder cell - our drop arm (same selector) at the equal-cost
                      m' (key-pair and tight-MAC ledgers); mean m'/m; capped cells (m' reaches N) flagged
  quoka_ab            model|qa<n>-qb<n>.<tag>.<rem>: pure representative rows minus block-first + (n_a - 1) rows
  judgments           the specification's decision rules and fallback wording, the S60 conditional-arm trigger
                      (prereg_analysis.s60_best_remainder_trigger) and the S57 implementation gate
  s75_equal_B         S75's few-direction P2 remainder rows at equal storage (soft dependency; cited, not recomputed)
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))
sys.path.insert(0, str(REPO / "code" / "tools"))
sys.path.insert(0, str(REPO / "code" / "round1" / "S72"))
sys.path.insert(0, str(REPO / "code" / "round1" / "S18"))

import b6_baselines as bb  # noqa: E402
import budget_map as bm  # noqa: E402
import capagg  # noqa: E402
import cost_ledger as cl  # noqa: E402

MODELS = ("llama", "qwen")
ROOT = REPO / "results" / "round1" / "S47" / "b6_baselines"
OUT = REPO / "results" / "round1" / "S47"
FNAME = {"f0.007812": "1/128", "f0.015625": "1/64", "f0.062500": "1/16", "f0.250000": "1/4"}
SEL_LABEL = {"a1": "anchor-1 (ours)", "a4": "4-anchor (ours)", "qa1": "QuoKA-style, 1 row (pure)",
             "qb1": "QuoKA-style, 1 row (block-first)", "qa4": "QuoKA-style, 4 rows (pure)",
             "qb4": "QuoKA-style, 4 rows (block-first + 3)", "prev": "causal prev", "prevmean": "causal prevmean",
             "cobs1": "COBS-style, 1 row", "cobs4": "COBS-style, 4 rows",
             "cobsx1": "exact block-mass ranking, 1 row (diagnostic)", "cobsx4": "exact block-mass ranking, 4 rows (diagnostic)",
             "pq": "per-query top-k (oracle)"}
REM_LABEL = {"drop": "drop", "zo": "zero-order (ours)", "kbarO": "zero-order at k-bar_O (S24 (3))",
             "m1u": "MomentKV-style first order (untilted)", "m1t": "tilted first-order moment (ours, S24 (4))",
             "rk16": "ResKV-style r=16", "rk16off": "ResKV-style r=16, gate off", "rk4": "ResKV-style r=4",
             "rk4off": "ResKV-style r=4, gate off"}
TARGETS = {"a1.f0.007812.zo": (0.0272, 0.0338), "a1.f0.007812.drop": (0.0377, 0.0450),
           "pq.f0.007812.drop": (0.0239, 0.0254)}


def r6(x):
    return None if x is None else float(f"{x:.6g}")


def stat(values_by_cluster):
    st = capagg.cluster_bootstrap(values_by_cluster)
    return dict(estimate=st["estimate"], ci95=st["ci95"], clusters=st["clusters"])


def by_cluster(rows, fn):
    per = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None and np.isfinite(v):
            per[r["cluster"]].append(v)
    return {c: float(np.mean(v)) for c, v in per.items()}


def load(root):
    rows = defaultdict(list)
    for m in MODELS:
        with open(root / m / "summary.jsonl") as fh:
            rows[m] = [json.loads(line) for line in fh]
    return rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref_selector(sel):
    return "a4" if bb.N_ANCHOR[sel] == 4 else "a1"


# ------------------------------------------------------------------ regression
def regression(rows):
    import glob
    out, allpass = {}, True
    keys = {(r["unit"], r["window"]) for m in MODELS for r in rows[m]}

    def load_ref(pattern):
        ref = {}
        for f in sorted(glob.glob(str(REPO / pattern))):
            with open(f) as fh:
                for line in fh:
                    r = json.loads(line)
                    if (r["unit"], r["window"]) in keys:
                        ref[(r["unit"], r["window"])] = r
        return ref

    refs = {"b4": load_ref("results/b4_test/*/summary.jsonl"),
            "s20": load_ref("results/round1/S20/b0_test/*/summary_shard*.jsonl"),
            "s24": load_ref("results/round1/S24/b6_center/test/*/summary.jsonl")}
    pairs = []
    for t in bb.TAGS:
        pairs += [("b4", f"a1.{t}.drop", f"gate.anchor_mass.{t}.drop"),
                  ("b4", f"a1.{t}.zo", f"gate.anchor_mass.{t}.anchor_only"),
                  ("b4", f"pq.{t}.drop", f"gate.query_own_topk.{t}.drop"),
                  ("s20", f"pq.{t}.zo", f"gate.query_own_topk.{t}.anchor_only"),
                  ("s24", f"a1.{t}.drop", f"a1.{t}.drop"), ("s24", f"a1.{t}.zo", f"a1.{t}.kbar"),
                  ("s24", f"a1.{t}.kbarO", f"a1.{t}.kbarO"), ("s24", f"a1.{t}.m1t", f"a1.{t}.kbarO_m1")]
    for t in ("f0.062500", "f0.250000"):
        for rem, sk in (("drop", "drop"), ("zo", "kbar"), ("kbarO", "kbarO"), ("m1t", "kbarO_m1")):
            pairs.append(("s24", f"a4.{t}.{rem}", f"a4.{t}.{sk}"))
    eqc_pairs = []
    for sel, t in (("a1", "f0.007812"), ("a1", "f0.062500"), ("a4", "f0.062500")):
        eqc_pairs += [(f"eqc.{sel}.{t}.zo.pairs", f"{sel}.{t}.drop_kp", f"{sel}.{t}.m_kp"),
                      (f"eqc.{sel}.{t}.zo.macs", f"{sel}.{t}.drop_mac", f"{sel}.{t}.m_mac")]
    per_key = {}
    all_diffs = []
    for src, nk, rk in pairs + [("s24", a, b) for a, b, _ in eqc_pairs]:
        diffs = []
        for m in MODELS:
            for r in rows[m]:
                o = refs[src][(r["unit"], r["window"])]
                diffs.append(abs(r["err_mean"][nk] - o["err_mean"][rk]))
        diffs = np.asarray(diffs)
        per_key[f"{src}:{nk}<-{rk}"] = dict(windows=int(len(diffs)), max_abs=float(diffs.max()),
                                           frac_le_1e6=float(np.mean(diffs <= 1e-6)))
        all_diffs.append(diffs)
    m_equal = all(r["scalars"][f"{a}.m"] == refs["s24"][(r["unit"], r["window"])]["scalars"][mk]
                  for m in MODELS for r in rows[m] for a, _, mk in eqc_pairs)
    alld = np.concatenate(all_diffs)
    out["per_key"] = per_key
    out["max_abs_all"] = float(alld.max())
    out["frac_le_1e6_all"] = float(np.mean(alld <= 1e-6))
    out["windows_over_1e6"] = int(np.sum(alld > 1e-6))
    out["equal_cost_m_prime_equal_s24"] = bool(m_equal)
    tgt = {}
    for key, vals in TARGETS.items():
        got = []
        for m, want in zip(MODELS, vals):
            st = capagg.level_cluster_stat(rows[m], key)
            got.append(dict(model=m, estimate=st["estimate"], rounded=f"{st['estimate']:.4f}", target=f"{want:.4f}",
                            ok=f"{st['estimate']:.4f}" == f"{want:.4f}"))
        tgt[key] = got
    out["targets"] = tgt
    over = []
    for src, nk, rk in pairs + [("s24", a, b) for a, b, _ in eqc_pairs]:
        for m in MODELS:
            for r in rows[m]:
                o = refs[src][(r["unit"], r["window"])]
                d = abs(r["err_mean"][nk] - o["err_mean"][rk])
                if d > 1e-6:
                    over.append(dict(src=src, key=nk, unit=r["unit"], window=r["window"], abs_diff=d))
    out["over_1e6"] = over
    tie = OUT / "tie_diag.json"
    adjudicated = set()
    if tie.exists():
        for w in json.load(open(tie))["windows"]:
            if w.get("adjudicated"):
                adjudicated.add((w["key"].split(":", 1)[1].split("<-")[0], w["unit"], w["window"]))
    out["over_1e6_adjudicated_ties"] = [o for o in over if (o["key"], o["unit"], o["window"]) in adjudicated]
    targets_ok = all(g["ok"] for v in tgt.values() for g in v)
    out["pass_strict"] = bool(out["max_abs_all"] <= 1e-6 and m_equal and targets_ok)
    out["pass"] = bool(m_equal and targets_ok and all((o["key"], o["unit"], o["window"]) in adjudicated for o in over))
    out["pass_rule"] = ("every per-window |diff| <= 1e-6, except windows adjudicated in results/round1/S47/tie_diag.json "
                        "as an exact top-m tie whose alternative choice reproduces the archived (GPU) value within 1e-6; "
                        "cluster means equal to the targets at 4 decimals; equal-cost m' identical to S24")
    # float64 spot check of the sweep (16 random windows)
    sp = [json.loads(line) for line in open(ROOT / "f64_spotcheck.jsonl")] if (ROOT / "f64_spotcheck.jsonl").exists() else []
    if sp:
        per = defaultdict(float)
        for x in sp:
            for k, d in x["analyzers"]["b6_baselines"]["per_key"].items():
                per[k] = max(per[k], d["mean_abs"])
        rk = {k: v for k, v in per.items() if ".rk" in k}
        other = {k: v for k, v in per.items() if ".rk" not in k}
        out["f64_spotcheck"] = dict(windows=len(sp), max_mean_abs_non_reskv=max(other.values()),
                                    max_mean_abs_reskv=max(rk.values()),
                                    reskv_keys_over_1e6=sorted(k for k, v in rk.items() if v > 1e-6),
                                    note="ResKV-style rows: fp32 vs fp64 flips k-means assignments in a few windows")
    return out


# ------------------------------------------------------------------ costs
@functools.lru_cache(maxsize=None)
def cost_record(sel, rem, s, m, q0_in=False):
    me = bb.m_eff(sel, m, s)
    p = bb.cell_cost(sel, rem, s, m, "pairs", q0_in)
    c = bb.cell_cost(sel, rem, s, m, "macs", q0_in)
    st = bb.cell_state(sel, rem, s)
    return dict(pairs_over_dense=float(p / bb.dense_cost(s, "pairs")), macs_over_dense=float(c / bb.dense_cost(s, "macs")),
                state=int(st), B=int(me * (bb.D + bb.DV) + st), m=int(me))


def costs(rows):
    out = {}
    for sel, rem in bb.cells():
        for tag in bb.TAGS:
            ck = bb.cell_key(sel, tag, rem)
            rec = {}
            for N in (16352, 4096):
                rec[f"N={N}"] = cost_record(sel, rem, N, bb.budget_m(tag, N))
            for mdl in MODELS:
                pf = by_cluster(rows[mdl], lambda r: cost_record(sel, rem, r["scalars"]["history"], bb.budget_m(tag, r["scalars"]["history"]),
                                                              bool(r["scalars"].get(f"{sel}.q0_in_reps", 0)))["pairs_over_dense"])
                mf = by_cluster(rows[mdl], lambda r: cost_record(sel, rem, r["scalars"]["history"], bb.budget_m(tag, r["scalars"]["history"]),
                                                              bool(r["scalars"].get(f"{sel}.q0_in_reps", 0)))["macs_over_dense"])
                rec[mdl] = dict(pairs_over_dense=capagg.cluster_task_mean(pf), macs_over_dense=capagg.cluster_task_mean(mf))
            out[ck] = rec
    return out


# ------------------------------------------------------------------ comparisons
def paired(rows, fa, fb):
    return stat(by_cluster(rows, lambda r: fa(r) - fb(r)))


def em(key):
    return lambda r: r["err_mean"][key]


def comparisons(rows):
    levels, same_m, same_B, eqc, qab = {}, {}, {}, {}, {}
    for mdl in MODELS:
        R = rows[mdl]
        for key in sorted(R[0]["err_mean"]):
            levels[f"{mdl}|{key}"] = stat(by_cluster(R, em(key)))
        for sel, rem in bb.cells():
            refsel = ref_selector(sel)
            for tag in bb.TAGS:
                ck = bb.cell_key(sel, tag, rem)
                if not (sel == refsel and rem == "zo"):
                    same_m[f"{mdl}|{ck}|vs_ours_zo"] = paired(R, em(ck), em(f"{refsel}.{tag}.zo"))
                if sel not in ("a1", "a4"):
                    same_m[f"{mdl}|{ck}|vs_ours_same_rem"] = paired(R, em(ck), em(f"{refsel}.{tag}.{rem}"))
                if rem != "drop":
                    same_m[f"{mdl}|{ck}|vs_drop"] = paired(R, em(ck), em(f"{sel}.{tag}.drop"))
                d = paired(R, em(ck), lambda r, ck=ck: r["scalars"][f"eqB.{ck}.err"])
                ratio = by_cluster(R, lambda r, ck=ck, sel=sel: r["scalars"][f"eqB.{ck}.m"] / r["scalars"][f"{sel}.{tag}.m"])
                ref_lvl = stat(by_cluster(R, lambda r, ck=ck: r["scalars"][f"eqB.{ck}.err"]))
                same_B[f"{mdl}|{ck}"] = dict(diff=d, ref_selector=refsel, ref_level=ref_lvl,
                                             m_prime_over_m=capagg.cluster_task_mean(ratio))
        for sel in bb.EQC_SELECTORS:
            for tag in bb.EQC_TAGS:
                for ledger in bb.EQC_LEDGERS:
                    for rem in ("zo", "kbarO", "m1u", "m1t", "rk16", "rk4"):
                        rem_cost = "zo" if rem == "kbarO" else rem
                        base = f"eqc.{sel}.{tag}.{rem_cost}.{ledger}"
                        capped = float(np.mean([r["scalars"][base + ".capped"] for r in R]))
                        ratio = capagg.cluster_task_mean(by_cluster(R, lambda r, b=base: r["scalars"][b + ".m"] / r["scalars"][f"{sel}.{tag}.m"]))
                        rec = dict(capped_fraction=capped, m_prime_over_m=ratio,
                                   level=levels[f"{mdl}|{sel}.{tag}.{rem}"])
                        if capped == 0.0:
                            rec["drop_level"] = levels[f"{mdl}|{base}"]
                            rec["diff"] = paired(R, em(f"{sel}.{tag}.{rem}"), em(base))
                        eqc[f"{mdl}|{sel}.{tag}.{rem}.{ledger}"] = rec
        for n in ("1", "4"):
            for tag in bb.TAGS:
                for rem in bb.FULL_REMS:
                    qab[f"{mdl}|qa{n}-qb{n}.{tag}.{rem}"] = paired(R, em(f"qa{n}.{tag}.{rem}"), em(f"qb{n}.{tag}.{rem}"))
    return levels, same_m, same_B, eqc, qab


# ------------------------------------------------------------------ judgments
def ci_lt0(st):
    return st["ci95"] is not None and st["ci95"][1] < 0


def ci_gt0(st):
    return st["ci95"] is not None and st["ci95"][0] > 0


def judgments(levels, same_m, same_B, eqc):
    J = {}
    # (1) richer remainder summaries at equal total storage (a1 / a4 selectors, every budget)
    rich = []
    for sel in ("a1", "a4"):
        for rem in ("m1u", "m1t", "rk16", "rk16off", "rk4", "rk4off"):
            if rem.startswith("rk4") and sel not in bb.RK4_SELECTORS:
                continue
            for tag in bb.TAGS:
                ck = bb.cell_key(sel, tag, rem)
                d = {m: same_B[f"{m}|{ck}"]["diff"] for m in MODELS}
                rich.append(dict(cell=ck, better_both=all(ci_lt0(v) for v in d.values()),
                                 worse_both=all(ci_gt0(v) for v in d.values()),
                                 diff={m: [r6(v["estimate"])] + [r6(x) for x in v["ci95"]] for m, v in d.items()}))
    better = [x["cell"] for x in rich if x["better_both"]]
    better_ext = [c for c in better if c.split(".")[-1] in ("m1u", "rk16", "rk16off", "rk4", "rk4off")]
    J["richer_summary_equal_B"] = dict(
        rule="a cell 'beats the zero-order remainder at equal total storage' when the paired CI of (cell - zero-order "
             "gate at m'_B) lies below 0 on both models; the S47 fallback sentence applies if any MomentKV-, ResKV- or "
             "tilted-moment cell does",
        cells=rich, better_both=better, better_both_external_family=better_ext, fallback_applies=bool(better),
        fallback_sentence="the zero-order remainder is the simplest member of this family; richer summaries lower "
                          "the error at the same memory")
    # (2) QuoKA-style selector vs our selector with the same number of QK rows, same remainder
    qk = []
    for n, ref in (("4", "a4"), ("1", "a1")):
        for var in ("qa", "qb"):
            sel = f"{var}{n}"
            for rem in ("drop", "zo"):
                for tag in bb.TAGS:
                    ck = bb.cell_key(sel, tag, rem)
                    d = {m: same_m[f"{m}|{ck}|vs_ours_same_rem"] for m in MODELS}
                    qk.append(dict(cell=ck, reference=f"{ref}.{tag}.{rem}",
                                   not_worse_both=all(v["ci95"] is not None and v["ci95"][0] <= 0 for v in d.values()),
                                   better_both=all(ci_lt0(v) for v in d.values()),
                                   worse_both=all(ci_gt0(v) for v in d.values()),
                                   diff={m: [r6(v["estimate"])] + [r6(x) for x in v["ci95"]] for m, v in d.items()}))
    nw4 = [x["cell"] for x in qk if x["cell"][2] == "4" and x["not_worse_both"]]
    J["quoka_vs_anchor_same_rows"] = dict(
        rule="QuoKA-style (n_a rows) is 'not worse' than our selector with the same n_a and remainder when the lower end "
             "of the paired 95% CI (QuoKA - ours) is <= 0 on both models; the S47 fallback applies if a 4-row QuoKA-style "
             "cell is not worse than 4-anchor",
        cells=qk, not_worse_4rows=nw4, fallback_applies=bool(nw4),
        fallback_sentence="the selector is not our contribution; Section 5 explains why representative-query selection works")
    # (3) equal cost: zero-order (or k-bar_O) vs drop with more exact keys
    ec = []
    for sel in bb.EQC_SELECTORS:
        for tag in bb.EQC_TAGS:
            for ledger in bb.EQC_LEDGERS:
                for rem in ("zo", "kbarO"):
                    d = {m: eqc[f"{m}|{sel}.{tag}.{rem}.{ledger}"]["diff"] for m in MODELS}
                    ec.append(dict(cell=f"{sel}.{tag}.{rem}.{ledger}", wins_both=all(ci_lt0(v) for v in d.values()),
                                   loses_both=all(ci_gt0(v) for v in d.values()),
                                   wins={m: ci_lt0(v) for m, v in d.items()}, loses={m: ci_gt0(v) for m, v in d.items()},
                                   diff={m: [r6(v["estimate"])] + [r6(x) for x in v["ci95"]] for m, v in d.items()}))
    zo_cells = [x for x in ec if x["cell"].split(".")[3] == "zo"]
    none_wins = not any(any(x["wins"].values()) for x in zo_cells)
    all_win = all(x["wins_both"] for x in zo_cells)
    J["equal_cost_zero_order"] = dict(
        rule="zero-order - drop@m' (same selector, same cost) with CI < 0 = the remainder wins; the S47 review2 fallback "
             "('at a fixed exact-set size' only) applies if the zero-order remainder wins in no cell for both selectors",
        cells=ec, zero_order_wins_nowhere=none_wins, zero_order_wins_everywhere=all_win,
        fallback_applies=bool(none_wins), branch="none" if none_wins else "all" if all_win else "partial")
    return J


def s60_trigger(levels, same_m, costs_):
    import prereg_analysis as pa
    cost_zo = float(cl.keypair_prefill_frac(16384, 0.25, 4, "mean"))
    name = {"kbarO": "kbar_O", "m1u": "moment1_untilted", "m1t": "moment1_tilted", "rk16": "reskv_r16",
            "rk16off": "reskv_r16_gate_off", "rk4": "reskv_r4", "rk4off": "reskv_r4_gate_off"}
    method = {"kbarO": ("ours", "mean", {}), "m1u": ("momentkv_prefix", "moment1", {}),
              "m1t": ("momentkv_tilted", "moment1", {}), "rk16": ("reskv_scratch", "clusters", {"r": 16}),
              "rk16off": ("reskv_scratch", "clusters", {"r": 16}), "rk4": ("reskv_scratch", "clusters", {"r": 4}),
              "rk4off": ("reskv_scratch", "clusters", {"r": 4})}
    rows = {}
    for rem, nm in name.items():
        meth, rr, kw = method[rem]
        cf = float(bm.prefill_frac(meth, 16384, 0.25, n_a=4, remainder=rr, **kw))
        by = {}
        for mdl in MODELS:
            d = same_m[f"{mdl}|a4.f0.250000.{rem}|vs_ours_zo"]
            z = levels[f"{mdl}|a4.f0.250000.zo"]["estimate"]
            by[mdl] = dict(rel_improvement=-d["estimate"] / z, ci95_diff=d["ci95"], cost_frac=cf)
        rows[nm] = by
    res = pa.s60_best_remainder_trigger(rows, cost_zo)
    return dict(inputs=rows, cost_zero_order_a4_quarter=cost_zo, result=res,
                prereg_analysis_sha256=sha(REPO / "code" / "round1" / "S18" / "prereg_analysis.py"))


def s57_gate(same_m):
    out = {}
    for rem, lab in (("m1u", "moment1 (MomentKV-style)"), ("rk16", "cluster_r r=16"), ("rk4", "cluster_r r=4"),
                     ("rk16off", "cluster_r r=16 gate off"), ("rk4off", "cluster_r r=4 gate off")):
        rec = {}
        for mdl in MODELS:
            d = same_m[f"{mdl}|a4.f0.250000.{rem}|vs_ours_zo"]
            width = d["ci95"][1] - d["ci95"][0]
            rec[mdl] = dict(gap=d["estimate"], ci95=d["ci95"], ci_width=width, gap_below_width_or_better=bool(d["estimate"] < width))
        rec["implement"] = all(v["gap_below_width_or_better"] for v in rec.values() if isinstance(v, dict))
        out[lab] = rec
    rec = {}
    for mdl in MODELS:
        d = same_m[f"{mdl}|pq.f0.250000.drop|vs_ours_zo"]
        width = d["ci95"][1] - d["ci95"][0]
        rec[mdl] = dict(gap=d["estimate"], ci95=d["ci95"], ci_width=width, gap_below_width_or_better=bool(d["estimate"] < width))
    rec["implement"] = all(v["gap_below_width_or_better"] for v in rec.values() if isinstance(v, dict))
    rec["note"] = "own_topk is conditional on S48 (oracle row), not on this gate; reported for completeness"
    out["own_topk drop (per-query oracle) vs 4-anchor zero-order"] = rec
    out["rule"] = ("S57: implement a variant end to end only if its operator-level gap to the anchor arm (a4, m = N/4, "
                   "zero-order) is smaller than the width of its paired CI, or it is better; the QuoKA-style variant is "
                   "unconditional (decisions_round1 1.2)")
    return out


def diagnostics(rows):
    """Cluster means of per-window diagnostics: overlap of each selector's exact set with our set of the same n_a
    (|H_sel & H_ours| / m), the union of the per-query sets over m, and how often q_0 is a pure QuoKA-style row."""
    out = {}
    for mdl in MODELS:
        R = rows[mdl]
        for s in ("qa1", "qb1", "qa4", "qb4", "prev", "prevmean", "cobs1", "cobs4", "cobsx1", "cobsx4"):
            ref = "a4" if bb.N_ANCHOR[s] == 4 else "a1"
            for tag in bb.TAGS:
                k = f"{s}.{tag}.overlap_{ref}"
                out[f"{mdl}|{k}"] = capagg.cluster_task_mean(by_cluster(R, lambda r, k=k: r["scalars"][k]))
        for tag in bb.TAGS:
            out[f"{mdl}|pq.{tag}.union_over_m"] = capagg.cluster_task_mean(
                by_cluster(R, lambda r, t=tag: r["scalars"][f"pq.{t}.union"] / r["scalars"][f"pq.{t}.m"]))
        for s in ("qa1", "qa4"):
            out[f"{mdl}|{s}.q0_in_reps"] = float(np.mean([r["scalars"][f"{s}.q0_in_reps"] for r in R]))
    return out


def s75_rows():
    p = REPO / "results" / "round1" / "S75" / "aggregate.json"
    if not p.exists():
        return None
    a = json.load(open(p))
    out = {}
    for mdl in MODELS:
        for tag in ("f0.007812", "f0.062500", "f0.250000"):
            for b_ in ("H", "G"):
                for r in (1, 8):
                    k = f"{mdl}|eqB.a1.{tag}.{b_}.r{r}"
                    if k in a["matched"]:
                        x = a["matched"][k]
                        out[k] = dict(p2_level=x["p2_level"], matched_zero_order=x["matched_level"], diff=x["diff"],
                                      m_over_N=x.get("m_over_N"))
    return dict(source="results/round1/S75/aggregate.json (matched.<model>|eqB.a1.<tag>.<basis>.r<r>)",
                sha256=sha(p), rows=out)


# ------------------------------------------------------------------ markdown
def f4(st, sign=False):
    if st is None:
        return "-"
    e = st["estimate"]
    s = f"{e:+.4f}" if sign else f"{e:.4f}"
    if st.get("ci95"):
        lo, hi = st["ci95"]
        s += f" [{lo:+.4f},{hi:+.4f}]" if sign else f" [{lo:.4f},{hi:.4f}]"
    return s


def to_md(agg):
    L = ["# S47 operator-level baseline grid (test split) - generated by code/round1/S47/b6_baselines_aggregate.py", ""]
    L.append(f"Windows: {agg['windows']}; clusters: {agg['clusters']}. Error = window-mean L2/Vmax, cluster mean "
             "[95% cluster-bootstrap CI], seed 202609102. Costs are per block over dense (key-pair ledger of anchor_gate / "
             "tight MAC ledger of App. G; budget_map.py of S72 on cost_ledger.py of S09), cluster-weighted mean over the "
             "test windows of Llama; state = extra numbers per block; B = m_eff (d+d_v) + state.")
    rg = agg["regression"]
    L += ["", "## Regression", "",
          f"- pass: **{rg['pass']}**; max per-window |diff| over {len(rg['per_key'])} key pairs: {rg['max_abs_all']:.1e}; "
          f"share <= 1e-6: {rg['frac_le_1e6_all']:.4%}; equal-cost m' identical to S24: {rg['equal_cost_m_prime_equal_s24']}"]
    for k, v in rg["targets"].items():
        L.append(f"- {k}: " + ", ".join(f"{g['model']} {g['rounded']} (target {g['target']})" for g in v))
    lv, sm, sb, ec, costs_ = agg["levels"], agg["same_m"], agg["same_B"], agg["equal_cost"], agg["costs"]
    for tag in bb.TAGS:
        L += ["", f"## Same m, m = N x {FNAME[tag]}", "",
              "| selector | remainder | Llama | Qwen | Llama - ours zo (same n_a) | Qwen - ours zo | pairs/dense | MACs/dense | state |",
              "|---|---|---|---|---|---|---:|---:|---:|"]
        for sel, rem in bb.cells():
            ck = bb.cell_key(sel, tag, rem)
            c = costs_[ck]["llama"]
            dl = sm.get(f"llama|{ck}|vs_ours_zo")
            dq = sm.get(f"qwen|{ck}|vs_ours_zo")
            L.append(f"| {SEL_LABEL[sel]} | {REM_LABEL[rem]} | {f4(lv['llama|' + ck])} | {f4(lv['qwen|' + ck])} | "
                     f"{f4(dl, True) if dl else 'ref'} | {f4(dq, True) if dq else 'ref'} | {c['pairs_over_dense']:.4f} | "
                     f"{c['macs_over_dense']:.4f} | {costs_[ck]['N=16352']['state']} |")
    for tag in bb.TAGS:
        L += ["", f"## Same total storage B, m = N x {FNAME[tag]} (cell - ours zero-order at m'_B)", "",
              "| selector | remainder | m'_B/m (Llama) | Llama diff | Qwen diff |", "|---|---|---:|---|---|"]
        for sel, rem in bb.cells():
            ck = bb.cell_key(sel, tag, rem)
            L.append(f"| {SEL_LABEL[sel]} | {REM_LABEL[rem]} | {sb['llama|' + ck]['m_prime_over_m']:.2f} | "
                     f"{f4(sb['llama|' + ck]['diff'], True)} | {f4(sb['qwen|' + ck]['diff'], True)} |")
    L += ["", "## Equal cost (remainder cell - drop arm of the same selector at the equal-cost m')", "",
          "| cell | ledger | m'/m (Llama) | Llama | Qwen |", "|---|---|---:|---|---|"]
    for sel in bb.EQC_SELECTORS:
        for tag in bb.EQC_TAGS:
            for rem in ("zo", "kbarO", "m1u", "m1t", "rk16", "rk4"):
                for ledger in bb.EQC_LEDGERS:
                    rl, rq = ec[f"llama|{sel}.{tag}.{rem}.{ledger}"], ec[f"qwen|{sel}.{tag}.{rem}.{ledger}"]
                    if rl["capped_fraction"] > 0:
                        L.append(f"| {sel} {FNAME[tag]} {REM_LABEL[rem]} | {ledger} | dense ({rl['capped_fraction']:.0%} capped) | "
                                 "costs at least as much as exact attention | costs at least as much as exact attention |")
                    else:
                        L.append(f"| {sel} {FNAME[tag]} {REM_LABEL[rem]} | {ledger} | {rl['m_prime_over_m']:.2f} | "
                                 f"{f4(rl['diff'], True)} | {f4(rq['diff'], True)} |")
    L += ["", "## QuoKA-style: pure rows minus block-first + (n_a - 1) rows", "",
          "| n_a | budget | remainder | Llama | Qwen |", "|---|---|---|---|---|"]
    for n in ("1", "4"):
        for tag in bb.TAGS:
            for rem in ("drop", "zo"):
                k = f"qa{n}-qb{n}.{tag}.{rem}"
                L.append(f"| {n} | {FNAME[tag]} | {rem} | {f4(agg['quoka_ab']['llama|' + k], True)} | {f4(agg['quoka_ab']['qwen|' + k], True)} |")
    J = agg["judgments"]
    L += ["", "## Decision rules", ""]
    for k in ("richer_summary_equal_B", "quoka_vs_anchor_same_rows", "equal_cost_zero_order"):
        v = J[k]
        L.append(f"- **{k}**: {v['rule']}. fallback applies: **{v['fallback_applies']}**")
        if k == "richer_summary_equal_B":
            L.append(f"  - cells better on both models: {v['better_both'] or 'none'}")
        if k == "quoka_vs_anchor_same_rows":
            L.append(f"  - 4-row QuoKA-style cells not worse than 4-anchor on both models: {v['not_worse_4rows'] or 'none'}")
        if k == "equal_cost_zero_order":
            L.append(f"  - branch: {v['branch']}; " + "; ".join(
                f"{x['cell']}: wins {x['wins']}, loses {x['loses']}" for x in v["cells"]))
    s60 = J["s60_trigger"]["result"]
    L.append(f"- **S60 arm (3) trigger** (prereg_analysis.s60_best_remainder_trigger): run = {s60['run_arm_3']}, "
             f"remainder = {s60['remainder']}; per remainder {s60['per_remainder']}")
    L.append("- **S57 gate** (gap to a4 zero-order at N/4 below its CI width or better): " + "; ".join(
        f"{k}: {v['implement']}" for k, v in J["s57_gate"].items() if isinstance(v, dict)))
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    root, out = Path(a.root), Path(a.out)
    rows = load(root)
    agg = dict(step="S47", split="test", windows={m: len(rows[m]) for m in MODELS},
               clusters={m: len({r["cluster"] for r in rows[m]}) for m in MODELS})
    agg["regression"] = regression(rows)
    agg["costs"] = costs(rows)
    levels, same_m, same_B, eqc, qab = comparisons(rows)
    agg.update(levels=levels, same_m=same_m, same_B=same_B, equal_cost=eqc, quoka_ab=qab)
    J = judgments(levels, same_m, same_B, eqc)
    J["s60_trigger"] = s60_trigger(levels, same_m, agg["costs"])
    J["s57_gate"] = s57_gate(same_m)
    agg["judgments"] = J
    agg["s75_equal_B"] = s75_rows()
    agg["diagnostics"] = diagnostics(rows)
    agg["code_sha256"] = {p: sha(REPO / p) for p in ("code/anchor/b6_baselines.py", "code/round1/S47/b6_baselines_aggregate.py",
                                                      "code/round1/S72/budget_map.py", "code/tools/cost_ledger.py")}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "aggregate.json", "w") as fh:
        json.dump(agg, fh, indent=1, sort_keys=True, default=float)
        fh.write("\n")
    with open(out / "aggregate.md", "w") as fh:
        fh.write(to_md(agg))
    print(json.dumps(dict(regression_pass=agg["regression"]["pass"], max_abs=agg["regression"]["max_abs_all"],
                          richer=J["richer_summary_equal_B"]["fallback_applies"],
                          quoka=J["quoka_vs_anchor_same_rows"]["fallback_applies"],
                          equal_cost=J["equal_cost_zero_order"]["branch"], s60=J["s60_trigger"]["result"]["run_arm_3"])))


if __name__ == "__main__":
    main()
