"""Aggregate the T6 sweeps (rules: results/round2/T6/rules.frozen.json) into results/round2/T6/aggregate.{json,md}.

    source code/env.sh
    python3 code/round2/T6/aggregate.py

Inputs: results/round2/T6/t6a/<model>/{summary.jsonl, *.npz} (sweep A, t6a_projected, float64),
results/round2/T6/t6b/<model>/summary.jsonl (sweep B, t6b_basis, S22 precision), the reproduction checks
results/round2/T6/{pilot/repro_check.json, repro_full.json}, and for the aggregate-level reproduction
results/round1/S21/e3_kernels/aggregate.json and results/round1/S22/aggregate.json (read only).
Statistics follow code/round1/S21/aggregate.py and code/round1/S22/aggregate.py: b4 cluster means (task:seq clusters,
clusters equal within task, tasks equal), 95% cluster bootstrap within task (2000 resamples, seed 202609102, b4 RNG
scheme); ratios and paired differences resample clusters jointly (multi_cluster_boot, copied from S21); window
medians with numpy's linear quantile; test split only; every model separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))

import capagg                      # noqa: E402
import t6a_projected as A          # noqa: E402

MODELS = ("llama", "qwen")
REPS, SEED = 2000, 202609102
TEST_SEQS = (4, 5, 6, 7)
T6 = os.path.join(REPO, "results", "round2", "T6")
S21_AGG = os.path.join(REPO, "results", "round1", "S21", "e3_kernels", "aggregate.json")
S22_AGG = os.path.join(REPO, "results", "round1", "S22", "aggregate.json")
CTRL_BASE = ("unif", "next", "pas", "mm", "oracle")
SEEDED = {"unif": 3, "pas": 3, "mm": 3}
CLOSE, SHARE_MOST, SHARE_HALF, SINK_NEARLY_ALL, BASIS_MATCH = 0.75, 0.75, 0.50, 0.90, 0.003
TAGS = {"f0.007812": "N/128", "f0.015625": "N/64"}
BASES_B = ("local", "global", "restricted", "hprime", "hprime_rc", "notS", "notS_rc", "anchor_only")


# ------------------------------------------------------------------ bootstrap (verbatim from code/round1/S21/aggregate.py)
def multi_cluster_boot(per_cluster, fn, reps=REPS, seed=SEED):
    """per_cluster: {cluster: np.array(K)} window-averaged values of K quantities per cluster.
    Point estimate and 95% CI of fn(task-equal cluster means), resampling clusters within task jointly for all K
    (b4 RNG scheme: tasks sorted, one integers() draw per task). fn maps an (..., K) array to (...)."""
    tasks = defaultdict(list)
    for c, v in sorted(per_cluster.items()):
        tasks[c.split(":")[0]].append(np.asarray(v, float))
    rng = np.random.default_rng(seed)
    samples, means = [], []
    for task, data in sorted(tasks.items()):
        data = np.asarray(data)                               # (n, K)
        idx = rng.integers(0, len(data), size=(reps, len(data)))
        samples.append(data[idx].mean(axis=1))                # (reps, K)
        means.append(data.mean(axis=0))
    s = np.mean(samples, axis=0)
    est = fn(np.mean(means, axis=0))
    boot = fn(s)
    degenerate = any(len(d) < 2 for d in tasks.values())
    return dict(estimate=float(est), ci95=None if degenerate else [float(x) for x in np.nanquantile(boot, [.025, .975])],
                clusters=len(per_cluster))


def per_cluster(wins, fns):
    per = defaultdict(list)
    for w in wins:
        per[w["cluster"]].append([f(w) for f in fns])
    return {c: np.mean(v, axis=0) for c, v in per.items()}


def boot(wins, fns, fn):
    return multi_cluster_boot(per_cluster(wins, fns), fn)


def cmean(wins, f):
    """Cluster mean and CI of one per-window value (identical to capagg.level_cluster_stat)."""
    st = boot(wins, [f], lambda a: a[..., 0])
    return dict(mean=st["estimate"], ci95=st["ci95"], clusters=st["clusters"])


def paired(wins, fa, fb):
    st = boot(wins, [fa, fb], lambda a: a[..., 0] - a[..., 1])
    return dict(diff=st["estimate"], ci95=st["ci95"])


def ratio(wins, fns, fn):
    st = boot(wins, fns, fn)
    return dict(value=st["estimate"], ci95=st["ci95"])


def qs(vals, probs=(0.1, 0.5, 0.9)):
    v = np.asarray([x for x in vals if x is not None and math.isfinite(x)], dtype=float)
    return {f"q{int(round(p * 100))}": float(np.quantile(v, p)) for p in probs} if v.size else None


def E(key):
    return lambda w: w["err"][key]


def rd(x, k=4):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{k}f}"


def rci(ci, k=4):
    return "-" if not ci else f"[{ci[0]:.{k}f}, {ci[1]:.{k}f}]"


def sgn(x, k=4):
    return "-" if x is None else f"{x:+.{k}f}"


# ------------------------------------------------------------------ loading
def load_rows(path):
    seen = {}
    for line in open(path):
        r = json.loads(line)
        seen[(r["unit"], r["window"])] = r
    rows = [r for r in seen.values() if r["seq_index"] in TEST_SEQS]
    rows.sort(key=lambda r: (r["unit"], r["window"]))
    return rows


def load_A(model):
    root = os.path.join(T6, "t6a", model)
    wins = []
    for r in load_rows(os.path.join(root, "summary.jsonl")):
        z = np.load(os.path.join(root, f"{r['unit']}.{r['window']}.npz"))
        err = dict(r["err_mean"])
        noanc, le3 = {}, dict(r["err_le03"])
        for k in z.files:
            if k.startswith("err."):
                noanc[k[4:]] = float(np.mean(z[k][1:]))
        for c, n in SEEDED.items():
            for v in ("", "_projexact"):
                err[f"ctrl.{c}_p2{v}"] = float(np.mean([r["err_mean"][f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
                noanc[f"ctrl.{c}_p2{v}"] = float(np.mean([noanc[f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
                le3[f"ctrl.{c}_p2{v}"] = float(np.mean([r["err_le03"][f"ctrl.{c}{s}_p2{v}"] for s in range(n)]))
        wk = {}
        for X in A.MAIN_ARMS:
            for p in A.WK_PARTS:
                wk[f"{X}.{p}"] = float(np.mean(z[f"vec.wk.{X}.{p}"][1:]))
        sc = dict(r["scalars"])
        for c, n in SEEDED.items():
            for q in ("M", "size", "overlap"):
                sc[f"ctrl.{c}.{q}"] = float(np.mean([r["scalars"][f"ctrl.{c}{s}.{q}"] for s in range(n)]))
        rows_vec = {k: z[f"vec.{k}"] for k in ("pi_S", "pi_H", "pi_Hp", "wk.p2.d", "wk.p2.p")}
        wins.append(dict(cluster=r["cluster"], unit=r["unit"], window=r["window"], layer=r["layer"], err=err, noanc=noanc,
                         le3=le3, wk=wk, sc=sc, rowvec=rows_vec, wall=r["wall"]))
    return wins


def load_B(model):
    wins = []
    for r in load_rows(os.path.join(T6, "t6b", model, "summary.jsonl")):
        err = {}
        e = r["err_mean"]
        err["local"], err["global"], err["anchor_only"] = e["local.r8.exactexp"], e["global.r8.exactexp"], e["anchor_only.r0"]
        err["notS"], err["notS_rc"] = e["notS.r8"], e["notS_rc.r8"]
        for tag in TAGS:
            err[f"{tag}.restricted"] = e[f"{tag}.restricted.r8"]
            err[f"{tag}.hprime"] = e[f"{tag}.hprime.r8"]
            err[f"{tag}.hprime_rc"] = e[f"{tag}.hprime_rc.r8"]
        wins.append(dict(cluster=r["cluster"], unit=r["unit"], window=r["window"], err=err, sc=r["scalars"], wall=r["wall"]))
    return wins


# ------------------------------------------------------------------ blocks
def levels_block(WA):
    arms = list(A.MAIN_ARMS) + [f"ctrl.{c}_p2{v}" for c in CTRL_BASE for v in ("", "_projexact")]
    out = {}
    for arm in arms:
        rec = {}
        for m in MODELS:
            st = cmean(WA[m], E(arm))
            rec[m] = dict(mean=st["mean"], ci95=st["ci95"], clusters=st["clusters"],
                          le3=cmean(WA[m], lambda w, a=arm: w["le3"][a])["mean"],
                          mean_noanchor=cmean(WA[m], lambda w, a=arm: w["noanc"][a])["mean"])
            if arm in A.MAIN_ARMS:
                sv = cmean(WA[m], E(f"vsdiag.{arm}"))
                rec[m]["vsdiag_mean"], rec[m]["vsdiag_ci95"] = sv["mean"], sv["ci95"]
        out[arm] = rec
    return out


def gap_block(WA, levels):
    out = {}
    for arm in levels:
        if arm in ("p2", "diag"):
            continue
        rec = {}
        for m in MODELS:
            pc = per_cluster(WA[m], [E(arm), E("p2"), E("diag"), E("gate128_exactexp")])
            d = multi_cluster_boot(pc, lambda a: a[..., 0] - a[..., 1])
            g = multi_cluster_boot(pc, lambda a: (a[..., 1] - a[..., 0]) / (a[..., 1] - a[..., 2]))
            gee = multi_cluster_boot(pc, lambda a: (a[..., 1] - a[..., 0]) / (a[..., 1] - a[..., 3]))
            e_x, e_p, e_d = levels[arm][m]["mean"], levels["p2"][m]["mean"], levels["diag"][m]["mean"]
            rec[m] = dict(g=g["estimate"], g_ci95=g["ci95"], lo=g["ci95"][0], hi=g["ci95"][1],
                          paired_minus_p2=d["estimate"], paired_ci95=d["ci95"],
                          g_ee=gee["estimate"], g_ee_ci95=gee["ci95"],
                          threshold=e_d + 0.25 * (e_p - e_d), le_threshold=bool(e_x <= e_d + 0.25 * (e_p - e_d)),
                          closes_gap=bool(g["estimate"] >= CLOSE))
        rec["closes_gap_both_models"] = all(rec[m]["closes_gap"] for m in MODELS)
        out[arm] = rec
    return out


def kernel_block(WA):
    out = {}
    for X in A.MAIN_ARMS:
        rec = {}
        for m in MODELS:
            sub = {}
            for p in A.WK_PARTS:
                st = cmean(WA[m], lambda w, k=f"{X}.{p}": w["wk"][k])
                sub[p] = dict(mean=st["mean"], ci95=st["ci95"])
            rec[m] = sub
        out[X] = rec
    viol = {m: dict(dense=int(sum(w["sc"]["wkviol.dense"] for w in WA[m])), proj=int(sum(w["sc"]["wkviol.proj"] for w in WA[m])))
            for m in MODELS}
    pooled = {}
    for m in MODELS:
        d = np.concatenate([w["rowvec"]["wk.p2.d"][1:] for w in WA[m]])
        p = np.concatenate([w["rowvec"]["wk.p2.p"][1:] for w in WA[m]])
        pooled[m] = dict(p2_dense_row_median=float(np.median(d)), p2_proj_row_median=float(np.median(p)))
    return dict(arms=out, bound_violations=viol, bound_violations_total=int(sum(v["dense"] + v["proj"] for v in viol.values())),
                pooled_rows=pooled,
                definition="cluster mean (CI) over windows of the mean over rows 1..31 of Gamma_i/M_i (prop:weighted); d = dense "
                           "version (against e^{u^T w}), p = projected version (against e^t); dH, pH, dS, pS = parts over keys in H and in "
                           "S = positions 0..3")


def t6a_block(WA, levels, gap):
    B, C = "gate128_p2_projexact", "gate128_p2"
    out = {}
    for m in MODELS:
        w = WA[m]
        share = ratio(w, [E("p2"), E(B), E(C)], lambda a: (a[..., 0] - a[..., 1]) / (a[..., 0] - a[..., 2]))
        dbc = paired(w, E(B), E(C))
        vs = {k: dict(mean=levels[k][m]["vsdiag_mean"], ci95=levels[k][m]["vsdiag_ci95"])
              for k in ("p2", B, C, "gate128_exactexp", "gate128_zero")}
        paired_vs = paired(w, E(f"vsdiag.{B}"), E(f"vsdiag.{C}"))
        out[m] = dict(levels={k: dict(mean=levels[k][m]["mean"], ci95=levels[k][m]["ci95"], mean_noanchor=levels[k][m]["mean_noanchor"])
                              for k in ("p2", B, C, "diag", "gate128_exactexp", "gate128_zero")},
                      closure_B=dict(value=gap[B][m]["g"], ci95=gap[B][m]["g_ci95"]),
                      closure_C=dict(value=gap[C][m]["g"], ci95=gap[C][m]["g_ci95"]),
                      closure_ee_B=dict(value=gap[B][m]["g_ee"], ci95=gap[B][m]["g_ee_ci95"]),
                      closure_ee_C=dict(value=gap[C][m]["g_ee"], ci95=gap[C][m]["g_ee_ci95"]),
                      share_B_of_C=share, delta_BC=dbc, vsdiag=vs, delta_BC_vsdiag=paired_vs)
    return out


def t6b1_block(WA, levels, gap):
    versions = {"full": dict(S="sink_only_p2", H="gate128_p2", HS="gate128_or_sink_p2", HmS="gate128_minus_sink_p2", end="sink_only_exactexp"),
                "proj": dict(S="sink_only_p2_projexact", H="gate128_p2_projexact", HS="gate128_or_sink_p2_projexact",
                             HmS="gate128_minus_sink_p2_projexact", end="diag")}
    out = {}
    for m in MODELS:
        w = WA[m]
        rec = {}
        for ver, a in versions.items():
            cl = {k: dict(value=gap[a[k]][m]["g"], ci95=gap[a[k]][m]["g_ci95"]) for k in ("S", "H", "HS", "HmS")}
            dns = paired(w, E(a["S"]), E(a["HS"]))
            inc = ratio(w, [E("p2"), E("diag"), E(a["S"]), E(a["HS"])], lambda x: (x[..., 2] - x[..., 3]) / (x[..., 0] - x[..., 1]))
            surv = ratio(w, [E("p2"), E(a["H"]), E(a["S"]), E(a["HS"])], lambda x: (x[..., 2] - x[..., 3]) / (x[..., 0] - x[..., 1]))
            sshare = ratio(w, [E("p2"), E(a["H"]), E(a["S"])], lambda x: (x[..., 0] - x[..., 2]) / (x[..., 0] - x[..., 1]))
            den = paired(w, E(a["S"]), E(a["end"]))
            defined = den["ci95"] is not None and den["ci95"][0] > 0
            scc = ratio(w, [E(a["S"]), E(a["HS"]), E(a["end"])], lambda x: (x[..., 0] - x[..., 1]) / (x[..., 0] - x[..., 2]))
            rec[ver] = dict(arms=a, levels={k: dict(mean=levels[a[k]][m]["mean"], ci95=levels[a[k]][m]["ci95"]) for k in a},
                            closure=cl, delta_ns=dns, inc_closure_ns=inc, survival=surv, sink_share=sshare,
                            sink_controlled=dict(denominator=den, defined=bool(defined), closure=scc if defined else None),
                            paired_HS_minus_H=paired(w, E(a["HS"]), E(a["H"])),
                            paired_HmS_minus_H=paired(w, E(a["HmS"]), E(a["H"])))
        # set statistics (descriptive)
        sc = lambda k: [x["sc"][k] for x in w]  # noqa: E731
        nhs = np.asarray(sc("n_HandS"))
        sets = dict(n_HandS_fraction={str(k): float(np.mean(nhs == k)) for k in range(5)},
                    n_HandS_mean=float(nhs.mean()))
        for k in ("mass_S", "mass_H", "mass_HminusS", "mass_HorS", "mass_Hp", "mass_H64", "mass_Hp64"):
            sets[k] = dict(window_quantiles=qs(sc(k)), **cmean(w, lambda x, k=k: x["sc"][k]))
        share_S_in_H = [(x["sc"]["mass_H"] - x["sc"]["mass_HminusS"]) / x["sc"]["mass_H"] for x in w]
        sets["share_of_H_mass_on_S"] = dict(window_quantiles=qs(share_S_in_H))
        for k in ("pi_S", "pi_H", "pi_Hp"):
            allr = np.concatenate([x["rowvec"][k] for x in w])
            r1 = np.concatenate([x["rowvec"][k][1:] for x in w])
            sets[f"{k}_row_median"] = dict(rows_all=float(np.median(allr)), rows_1_31=float(np.median(r1)))
        rec["sets"] = sets
        out[m] = rec
    return out


def t6b2_block(WA, WB, gap):
    out = {}
    for m in MODELS:
        wb, wa = WB[m], WA[m]
        rec = dict(windows=len(wb))
        for tag, lab in TAGS.items():
            lv = {}
            for b in ("local", "global", "anchor_only", "notS", "notS_rc"):
                lv[b] = cmean(wb, E(b))
            for b in ("restricted", "hprime", "hprime_rc"):
                lv[b] = cmean(wb, E(f"{tag}.{b}"))
            pr = {}
            for a_, b_ in (("hprime", "local"), ("hprime", "global"), ("hprime", "restricted"), ("hprime_rc", "hprime"),
                           ("hprime_rc", "local"), ("hprime_rc", "global"), ("restricted", "local"), ("restricted", "global")):
                ka = f"{tag}.{a_}" if a_ in ("restricted", "hprime", "hprime_rc") else a_
                kb = f"{tag}.{b_}" if b_ in ("restricted", "hprime", "hprime_rc") else b_
                pr[f"{a_}-{b_}"] = paired(wb, E(ka), E(kb))
            cap = {}
            for b, key in (("restricted", f"{tag}.r8.cap"), ("hprime", f"{tag}.hprime.cap"), ("hprime_rc", f"{tag}.hprime_rc.cap"),
                           ("notS", "notS.cap"), ("notS_rc", "notS_rc.cap")):
                cap[b] = dict(window_quantiles=qs([x["sc"][key] for x in wb]), **cmean(wb, lambda x, k=key: x["sc"][k]))
            cap_paired = {"hprime-restricted": paired(wb, lambda x: x["sc"][f"{tag}.hprime.cap"], lambda x: x["sc"][f"{tag}.r8.cap"]),
                          "hprime_rc-hprime": paired(wb, lambda x: x["sc"][f"{tag}.hprime_rc.cap"], lambda x: x["sc"][f"{tag}.hprime.cap"])}
            capS = {b: qs([x["sc"][key] for x in wb]) for b, key in (("local", "capS.local"), ("restricted", f"{tag}.r8.capS"),
                                                                      ("hprime", f"{tag}.hprime.capS"), ("hprime_rc", f"{tag}.hprime_rc.capS"),
                                                                      ("notS", "notS.capS"))}
            mass = {"H": dict(window_quantiles=qs([x["sc"][f"{tag}.M"] for x in wb]), **cmean(wb, lambda x: x["sc"][f"{tag}.M"])),
                    "H_prime": dict(window_quantiles=qs([x["sc"][f"{tag}.hprime.M"] for x in wb]), **cmean(wb, lambda x: x["sc"][f"{tag}.hprime.M"])),
                    "S": dict(window_quantiles=qs([x["sc"]["mass_S"] for x in wb]))}
            ang = {b: dict(maxang=qs([x["sc"][f"{tag}.{k}.maxang"] for x in wb]),
                           frac_maxang_lt30=float(np.mean([x["sc"][f"{tag}.{k}.maxang"] < 30 for x in wb])))
                   for b, k in (("restricted", "r8"), ("hprime", "hprime"), ("hprime_rc", "hprime_rc"))}
            energy = dict(restricted=qs([x["sc"][f"{tag}.r8.E"] for x in wb]), hprime=qs([x["sc"][f"{tag}.hprime.E"] for x in wb]))
            rec[lab] = dict(levels=lv, paired=pr, capture=cap, capture_paired=cap_paired, capture_of_sink_excluded_J=capS,
                            anchor_mass=mass, angles=ang, energy_share=energy)
        # gate closures from sweep A
        rec["gate"] = {k: dict(closure=gap[k][m]["g"], ci95=gap[k][m]["g_ci95"], paired_minus_p2=gap[k][m]["paired_minus_p2"])
                       for k in ("hprime128_p2", "hprime128_p2_projexact", "hprime128_exactexp", "gate64_p2", "hprime64_p2")}
        rec["gate"]["hprime128_p2-gate128_p2"] = paired(wa, E("hprime128_p2"), E("gate128_p2"))
        rec["gate"]["hprime64_p2-gate64_p2"] = paired(wa, E("hprime64_p2"), E("gate64_p2"))
        out[m] = rec
    return out


def t6c_block(WA, levels, gap):
    out = {}
    for m in MODELS:
        w = WA[m]
        rec = {}
        for ver, top in (("full", "gate128_p2"), ("proj", "gate128_p2_projexact")):
            sub = {"top_m": dict(level=levels[top][m]["mean"], closure=gap[top][m]["g"], closure_ci95=gap[top][m]["g_ci95"])}
            v = "" if ver == "full" else "_projexact"
            for c in CTRL_BASE:
                arm = f"ctrl.{c}_p2{v}"
                pd = paired(w, E(top), E(arm))
                sub[c] = dict(level=levels[arm][m]["mean"], level_ci95=levels[arm][m]["ci95"], closure=gap[arm][m]["g"],
                              closure_ci95=gap[arm][m]["g_ci95"], top_minus_control=pd,
                              top_outperforms=bool(pd["ci95"] is not None and pd["ci95"][1] < 0))
            rec[ver] = sub
        rec["sets"] = {c: dict(mass=qs([x["sc"][f"ctrl.{c}.M"] for x in w]), size_over_m=qs([x["sc"][f"ctrl.{c}.size"] / x["sc"]["m128"] for x in w]),
                               overlap_over_m=qs([x["sc"][f"ctrl.{c}.overlap"] / x["sc"]["m128"] for x in w])) for c in CTRL_BASE}
        rec["sets"]["top_m"] = dict(mass=qs([x["sc"]["mass_H"] for x in w]))
        out[m] = rec
    return out


# ------------------------------------------------------------------ reproduction at aggregate level
def repro_block(levels, gap, t6b2):
    out = {}
    s21 = json.load(open(S21_AGG))
    lv = {}
    for k in ("p2", "diag", "gate128_p2", "gate128_exactexp", "gate128_zero"):
        for m in MODELS:
            a, b = levels[k][m]["mean"], s21["levels"][k][m]["mean"]
            ca, cb = levels[k][m]["ci95"], s21["levels"][k][m]["ci95"]
            lv[f"{k}.{m}"] = dict(new=a, s21=b, abs_diff=abs(a - b), ci_abs_diff=max(abs(ca[0] - cb[0]), abs(ca[1] - cb[1])),
                                  ok=abs(a - b) <= 1e-8 and max(abs(ca[0] - cb[0]), abs(ca[1] - cb[1])) <= 1e-8)
    for m in MODELS:
        a, b = gap["gate128_p2"][m]["g"], s21["gap"]["gate128_p2"][m]["g"]
        lv[f"closure.gate128_p2.{m}"] = dict(new=a, s21=b, abs_diff=abs(a - b), ok=abs(a - b) <= 1e-8,
                                             new_ci95=gap["gate128_p2"][m]["g_ci95"], s21_ci95=s21["gap"]["gate128_p2"][m]["g_ci95"])
    out["A_vs_S21_aggregate"] = dict(items=lv, passed=all(v["ok"] for v in lv.values()))
    s22 = json.load(open(S22_AGG))
    items = {}
    for m in MODELS:
        c = s22["controls"][f"test.{m}.1/128"]["levels"]
        new = t6b2[m]["N/128"]["levels"]
        for k in ("restricted", "local", "global", "anchor_only"):
            items[f"{k}.{m}"] = dict(new=new[k]["mean"], s22=c[k]["est"], new_4dp=f"{new[k]['mean']:.4f}", s22_4dp=f"{c[k]['est']:.4f}",
                                     ok=f"{new[k]['mean']:.4f}" == f"{c[k]['est']:.4f}" and abs(new[k]["mean"] - c[k]["est"]) < 1e-6)
        q = s22["angles"][f"test.{m}.1/128"]["capture"]["q50"]
        qn = t6b2[m]["N/128"]["capture"]["restricted"]["window_quantiles"]["q50"]
        items[f"capture_median.{m}"] = dict(new=qn, s22=q, ok=f"{qn:.3f}" == f"{q:.3f}" and abs(qn - q) < 1e-6)
    out["B_vs_S22_aggregate"] = dict(items=items, passed=all(v["ok"] for v in items.values()))
    for name, fn in (("pilot", os.path.join(T6, "pilot", "repro_check.json")), ("full", os.path.join(T6, "repro_full.json"))):
        if os.path.exists(fn):
            j = json.load(open(fn))
            out[f"{name}_windows"] = {k: dict(passed=v["passed"], **{m: dict(windows=v[m]["windows"], failing_windows=v[m]["failing_windows"],
                                                                             missing_in_archive=v[m]["missing_in_archive"],
                                                                             worst=v[m]["worst"]) for m in MODELS})
                                      for k, v in j.items()}
    return out


# ------------------------------------------------------------------ decisions (rules.frozen.json "decisions")
def decisions(gap, t6a, t6b1, t6b2, t6c):
    D = {}

    def per_model(fn):
        return {m: fn(m) for m in MODELS}

    r = per_model(lambda m: dict(closure=t6a[m]["closure_B"]["value"], ci95=t6a[m]["closure_B"]["ci95"],
                                 holds=bool(t6a[m]["closure_B"]["value"] >= CLOSE)))
    r["both_models"] = all(r[m]["holds"] for m in MODELS)
    D["T6a_1_polynomial_localization"] = r

    def omit(m):
        d = t6a[m]["delta_BC"]
        lo, hi = d["ci95"]
        return dict(delta_BC=d["diff"], ci95=d["ci95"],
                    reading="restoring the omitted directions on H lowers the error further" if lo > 0 else
                            "restoring the omitted directions on H raises the error" if hi < 0 else "no detectable difference")
    D["T6a_2_omitted_directions"] = per_model(omit)

    def share(m):
        s = t6a[m]["share_B_of_C"]
        v = s["value"]
        return dict(share_B_of_C=v, ci95=s["ci95"],
                    reading="the projected-only correction captures most of the full-logit correction" if v >= SHARE_MOST else
                            "the full-logit correction is much better than the projected-only correction" if v <= SHARE_HALF else
                            "both parts contribute")
    D["T6a_3_reading"] = per_model(share)
    D["T6a_4_reference_dependence"] = per_model(lambda m: dict(closure_B=t6a[m]["closure_B"], closure_C=t6a[m]["closure_C"],
                                                               closure_ee_B=t6a[m]["closure_ee_B"], closure_ee_C=t6a[m]["closure_ee_C"]))
    for ver in ("full", "proj"):
        sfx = "" if ver == "full" else ".proj"
        r = per_model(lambda m: dict(closure=t6b1[m][ver]["closure"]["S"]["value"], ci95=t6b1[m][ver]["closure"]["S"]["ci95"],
                                     holds=bool(t6b1[m][ver]["closure"]["S"]["value"] >= CLOSE)))
        r["both_models"] = all(r[m]["holds"] for m in MODELS)
        D[f"T6b1_1_sink_only{sfx}"] = r
        D[f"T6b1_2_nonsink_increment{sfx}"] = per_model(lambda m: dict(
            delta_ns=t6b1[m][ver]["delta_ns"]["diff"], ci95=t6b1[m][ver]["delta_ns"]["ci95"],
            holds=bool(t6b1[m][ver]["delta_ns"]["ci95"][0] > 0)))

        def sink_read(m, ver=ver):
            v = t6b1[m][ver]["sink_share"]["value"]
            return dict(sink_share=v, ci95=t6b1[m][ver]["sink_share"]["ci95"],
                        reading="sink-only correction captures nearly all of the gate's reduction" if v >= SINK_NEARLY_ALL else
                                "sinks account for at most half of the gate's reduction" if v <= SHARE_HALF else
                                "sinks account for more than half but not nearly all of the gate's reduction")
        D[f"T6b1_3_reading{sfx}"] = per_model(sink_read)
        r = per_model(lambda m: dict(closure=t6b1[m][ver]["closure"]["HmS"]["value"], ci95=t6b1[m][ver]["closure"]["HmS"]["ci95"],
                                     holds=bool(t6b1[m][ver]["closure"]["HmS"]["value"] >= CLOSE)))
        r["both_models"] = all(r[m]["holds"] for m in MODELS)
        D[f"T6b1_4_nonsink_alone{sfx}"] = r

        def scc(m, ver=ver):
            s = t6b1[m][ver]["sink_controlled"]
            if not s["defined"]:
                return dict(defined=False, denominator=s["denominator"], holds=None)
            return dict(defined=True, closure=s["closure"]["value"], ci95=s["closure"]["ci95"], holds=bool(s["closure"]["value"] >= CLOSE))
        D[f"T6b1_5_sink_controlled{sfx}"] = per_model(scc)
        D[f"T6b1_statement{sfx}"] = per_model(lambda m: dict(
            survival=t6b1[m][ver]["survival"]["value"], survival_ci95=t6b1[m][ver]["survival"]["ci95"],
            inc_closure_ns=t6b1[m][ver]["inc_closure_ns"]["value"], inc_closure_ns_ci95=t6b1[m][ver]["inc_closure_ns"]["ci95"],
            closure_H=t6b1[m][ver]["closure"]["H"]["value"]))
    r = per_model(lambda m: dict(diff=t6b2[m]["N/128"]["paired"]["hprime-local"]["diff"], ci95=t6b2[m]["N/128"]["paired"]["hprime-local"]["ci95"],
                                 holds=bool(t6b2[m]["N/128"]["paired"]["hprime-local"]["diff"] <= BASIS_MATCH)))
    r["both_models"] = all(r[m]["holds"] for m in MODELS)
    D["T6b2_1_match_full"] = r
    r = per_model(lambda m: dict(diff=t6b2[m]["N/128"]["paired"]["hprime-global"]["diff"], ci95=t6b2[m]["N/128"]["paired"]["hprime-global"]["ci95"],
                                 holds=bool(t6b2[m]["N/128"]["paired"]["hprime-global"]["ci95"][1] < 0)))
    r["both_models"] = all(r[m]["holds"] for m in MODELS)
    D["T6b2_2_beats_global"] = r
    r = per_model(lambda m: dict(closure=gap["hprime128_p2"][m]["g"], ci95=gap["hprime128_p2"][m]["g_ci95"],
                                 holds=bool(gap["hprime128_p2"][m]["g"] >= CLOSE)))
    r["both_models"] = all(r[m]["holds"] for m in MODELS)
    D["T6b2_3_gate_closure"] = r
    D["T6b2_secondary_rc"] = per_model(lambda m: dict(
        minus_local=t6b2[m]["N/128"]["paired"]["hprime_rc-local"], minus_global=t6b2[m]["N/128"]["paired"]["hprime_rc-global"],
        minus_hprime=t6b2[m]["N/128"]["paired"]["hprime_rc-hprime"], note="different question; no decision"))
    D["T6c_top_outperforms"] = per_model(lambda m: {ver: {c: t6c[m][ver][c]["top_outperforms"] for c in CTRL_BASE} for ver in ("full", "proj")})
    return D


# ------------------------------------------------------------------ markdown
def write_md(path, agg):
    L = ["# T6 aggregate (round-2 Task 6): projected-only correction, sink controls, sink-excluded basis", ""]
    L.append(f"Test split, per model; b4 cluster means [95% cluster bootstrap]. Windows: {agg['windows']}. "
             "closure g = (P2 - X)/(P2 - diag); g_ee uses gate128_exactexp as the endpoint. Rules: results/round2/T6/rules.frozen.json.")
    lv, gp = agg["levels"], agg["gap"]
    L += ["", "## Levels (error vs dense, error vs diagnostic) and closures", "",
          "| arm | Llama err [CI] | vs diag | g [CI] | g_ee | Qwen err [CI] | vs diag | g [CI] | g_ee |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in A.MAIN_ARMS:
        cells = []
        for m in MODELS:
            r = lv[arm][m]
            g = gp.get(arm, {}).get(m)
            cells.append(f"{rd(r['mean'])} {rci(r['ci95'])} | {rd(r.get('vsdiag_mean'))} | "
                         f"{rd(g['g'], 3) + ' ' + rci(g['g_ci95'], 3) if g else '-'} | {rd(g['g_ee'], 3) if g else '-'}")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    t6a = agg["t6a"]
    L += ["", "## T6a", "", "| model | closure B (e^t on H) | closure C (lh on H) | share B of C | E[B]-E[C] | g_ee B | g_ee C |", "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        t = t6a[m]
        L.append(f"| {m} | {rd(t['closure_B']['value'], 3)} {rci(t['closure_B']['ci95'], 3)} | {rd(t['closure_C']['value'], 3)} {rci(t['closure_C']['ci95'], 3)} | "
                 f"{rd(t['share_B_of_C']['value'], 3)} {rci(t['share_B_of_C']['ci95'], 3)} | {sgn(t['delta_BC']['diff'])} {rci(t['delta_BC']['ci95'])} | "
                 f"{rd(t['closure_ee_B']['value'], 3)} {rci(t['closure_ee_B']['ci95'], 3)} | {rd(t['closure_ee_C']['value'], 3)} {rci(t['closure_ee_C']['ci95'], 3)} |")
    L += ["", "## T6b-1", ""]
    for ver in ("full", "proj"):
        L += [f"### {ver}", "", "| model | g sink_only | g H | g H u S | g H minus S | E[S]-E[HuS] | inc closure | survival | sink share | sink-controlled closure |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            t = agg["t6b1"][m][ver]
            sc = t["sink_controlled"]
            L.append(f"| {m} | {rd(t['closure']['S']['value'], 3)} {rci(t['closure']['S']['ci95'], 3)} | {rd(t['closure']['H']['value'], 3)} | "
                     f"{rd(t['closure']['HS']['value'], 3)} | {rd(t['closure']['HmS']['value'], 3)} {rci(t['closure']['HmS']['ci95'], 3)} | "
                     f"{sgn(t['delta_ns']['diff'])} {rci(t['delta_ns']['ci95'])} | {rd(t['inc_closure_ns']['value'], 3)} {rci(t['inc_closure_ns']['ci95'], 3)} | "
                     f"{rd(t['survival']['value'], 3)} {rci(t['survival']['ci95'], 3)} | {rd(t['sink_share']['value'], 3)} {rci(t['sink_share']['ci95'], 3)} | "
                     f"{(rd(sc['closure']['value'], 3) + ' ' + rci(sc['closure']['ci95'], 3)) if sc['defined'] else 'undefined'} |")
        L.append("")
    L += ["### sets", "", f"```\n{json.dumps({m: agg['t6b1'][m]['sets'] for m in MODELS}, indent=1)}\n```", ""]
    L += ["## T6b-2 (sweep B bases; gate arms from sweep A)", ""]
    for lab in ("N/128", "N/64"):
        L += [f"### {lab}", "", "| model | local | global | restricted H | H' | H' rc | H'-local | H'-global | H'-H | cap H q50 | cap H' q50 | cap H' rc q50 | mass H' q50 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            t = agg["t6b2"][m][lab]
            lvb, pr, cp = t["levels"], t["paired"], t["capture"]
            L.append(f"| {m} | {rd(lvb['local']['mean'])} | {rd(lvb['global']['mean'])} | {rd(lvb['restricted']['mean'])} | "
                     f"{rd(lvb['hprime']['mean'])} {rci(lvb['hprime']['ci95'])} | {rd(lvb['hprime_rc']['mean'])} | "
                     f"{sgn(pr['hprime-local']['diff'])} {rci(pr['hprime-local']['ci95'])} | {sgn(pr['hprime-global']['diff'])} {rci(pr['hprime-global']['ci95'])} | "
                     f"{sgn(pr['hprime-restricted']['diff'])} {rci(pr['hprime-restricted']['ci95'])} | {rd(cp['restricted']['window_quantiles']['q50'], 3)} | "
                     f"{rd(cp['hprime']['window_quantiles']['q50'], 3)} | {rd(cp['hprime_rc']['window_quantiles']['q50'], 3)} | "
                     f"{rd(t['anchor_mass']['H_prime']['window_quantiles']['q50'], 3)} |")
        L.append("")
    L += ["| model | g hprime128_p2 [CI] | hprime128_p2 - gate128_p2 | g hprime128_p2_projexact | g gate64_p2 | g hprime64_p2 |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        gt = agg["t6b2"][m]["gate"]
        L.append(f"| {m} | {rd(gt['hprime128_p2']['closure'], 3)} {rci(gt['hprime128_p2']['ci95'], 3)} | {sgn(gt['hprime128_p2-gate128_p2']['diff'])} "
                 f"{rci(gt['hprime128_p2-gate128_p2']['ci95'])} | {rd(gt['hprime128_p2_projexact']['closure'], 3)} | {rd(gt['gate64_p2']['closure'], 3)} | "
                 f"{rd(gt['hprime64_p2']['closure'], 3)} |")
    L += ["", "## T6c (supplementary, descriptive): exact-set controls at m = N/128", "",
          "| model | version | top-m g | unif g | next g | pas g | mm g | oracle g | top minus unif / next / pas / mm / oracle |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for ver in ("full", "proj"):
            t = agg["t6c"][m][ver]
            L.append(f"| {m} | {ver} | {rd(t['top_m']['closure'], 3)} | " + " | ".join(rd(t[c]["closure"], 3) for c in CTRL_BASE) + " | " +
                     " / ".join(f"{sgn(t[c]['top_minus_control']['diff'])} {rci(t[c]['top_minus_control']['ci95'])}" for c in CTRL_BASE) + " |")
    L += ["", "## Kernel error (rows 1..31, cluster means)", "", "| arm | Llama d | p | dH | pH | dS | pS | Qwen d | p | dH | pH | dS | pS |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for X in A.MAIN_ARMS:
        k = agg["kernel_error"]["arms"][X]
        L.append(f"| {X} | " + " | ".join(" | ".join(rd(k[m][p]["mean"]) for p in A.WK_PARTS) for m in MODELS) + " |")
    L.append(f"\nBound violations (must be 0): {agg['kernel_error']['bound_violations']}\n")
    rp = agg["repro"]
    flags = {"A_vs_S21_aggregate": rp["A_vs_S21_aggregate"]["passed"], "B_vs_S22_aggregate": rp["B_vs_S22_aggregate"]["passed"]}
    for stage in ("pilot_windows", "full_windows"):
        for k, v in rp.get(stage, {}).items():
            flags[f"{stage}.{k}"] = dict(passed=v["passed"], **{m: f"{v[m]['windows']} windows, {v[m]['failing_windows']} failing" for m in MODELS})
    L += ["## Reproduction", "", f"```\n{json.dumps(flags, indent=1)}\n```", ""]
    L += ["## Decisions", "", f"```\n{json.dumps(agg['decisions'], indent=1)}\n```", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=T6)
    args = ap.parse_args()
    t0 = time.time()
    rules_path = os.path.join(T6, "rules.frozen.json")
    rules_sha = hashlib.sha256(open(rules_path, "rb").read()).hexdigest()
    WA = {m: load_A(m) for m in MODELS}
    WB = {m: load_B(m) for m in MODELS}
    for m in MODELS:
        assert len({w["cluster"] for w in WA[m]}) == 20 and len({w["cluster"] for w in WB[m]}) == 20
        assert [(w["unit"], w["window"]) for w in WA[m]] == [(w["unit"], w["window"]) for w in WB[m]]
    levels = levels_block(WA)
    gap = gap_block(WA, levels)
    t6a = t6a_block(WA, levels, gap)
    t6b1 = t6b1_block(WA, levels, gap)
    t6b2 = t6b2_block(WA, WB, gap)
    t6c = t6c_block(WA, levels, gap)
    kern = kernel_block(WA)
    # sweeps A (float64 weights) and B (float32 weights, S22) must select the same H and H' (compared through their masses)
    set_agree = {}
    for m in MODELS:
        dh = [abs(a["sc"]["mass_H"] - b["sc"]["f0.007812.M"]) for a, b in zip(WA[m], WB[m])]
        dp = [abs(a["sc"]["mass_Hp"] - b["sc"]["f0.007812.hprime.M"]) for a, b in zip(WA[m], WB[m])]
        set_agree[m] = dict(H_mass_max_abs_diff=float(max(dh)), H_prime_mass_max_abs_diff=float(max(dp)),
                            windows_differing=int(sum(x > 1e-12 for x in dh) + sum(x > 1e-12 for x in dp)))
    agg = dict(status="complete", rules_sha256=rules_sha, windows=sum(len(WA[m]) for m in MODELS),
               set_agreement_A_B=set_agree,
               windows_by_model={m: len(WA[m]) for m in MODELS}, clusters_by_model={m: len({w['cluster'] for w in WA[m]}) for m in MODELS},
               levels=levels, gap=gap, t6a=t6a, t6b1=t6b1, t6b2=t6b2, t6c=t6c, kernel_error=kern,
               repro=repro_block(levels, gap, t6b2),
               wall=dict(A_mean_s=float(np.mean([w["wall"] for m in MODELS for w in WA[m]])),
                         B_mean_s=float(np.mean([w["wall"] for m in MODELS for w in WB[m]]))))
    agg["decisions"] = decisions(gap, t6a, t6b1, t6b2, t6c)
    agg["elapsed_s"] = round(time.time() - t0, 1)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "aggregate.json"), "w") as fh:
        json.dump(agg, fh, indent=1)
    write_md(os.path.join(args.out_dir, "aggregate.md"), agg)
    rp = agg["repro"]
    flags = {k: rp[k]["passed"] for k in ("A_vs_S21_aggregate", "B_vs_S22_aggregate")}
    flags.update({f"{s}.{k}": v["passed"] for s in ("pilot_windows", "full_windows") for k, v in rp.get(s, {}).items()})
    print(json.dumps(dict(windows=agg["windows"], repro=flags, violations=kern["bound_violations_total"], elapsed=agg["elapsed_s"]), indent=1))


if __name__ == "__main__":
    main()
