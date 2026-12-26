"""Aggregate the S75 b6_lowrank sweep (capagg convention: windows averaged within a task:seq cluster, clusters equal
within a task, tasks equal; 95% interval = cluster bootstrap within task, 2000 resamples, seed 202609102).

Sections of aggregate.json
  regression      the four archived numbers (to 4 decimals) and per-window max |diff| against results/b4_test
                  (a1 zo / drop / p2L.r8 at 1/128, 1/16, 1/4 and solo.L.r8) and results/round1/S24/b6_center
                  (a1 and a4 zero-order and drop)
  levels          cluster mean [CI] and row share <= 3% of every error key
  same_m          paired P2_r - zero-order, P2_r - drop, zero-order - drop at the same exact-set size
  matched         paired P2_r(m) - zero-order(m') at equal storage B, equal tight MAC, MAC + 3d^3, key-pair
                  (gate cells) and standalone P2_r - zero-order gate(m') (a1 and a4 gates); with the level of the
                  matched arm and m'/N statistics (mean over windows, share of windows capped at m' = N or floored
                  at m' = 1)
  costs           per cell at N = 16352 (the tab:operator length of S09) and N = 4096: storage, exact keys, tight MAC,
                  MAC/dense, MAC3/dense, key-pair / exact block pairs, m' per axis; window-mean MAC/dense
  judgment        the pre-registered reading of the spec: (i) some P2_r cell has paired CI < 0 on both models at
                  equal B and at equal tight MAC; (ii) only at equal B; (iii) at neither; standalone P2 vs gate at
                  equal B ("not worse" = CI upper bound >= 0 is not required: not worse means the CI does not lie
                  entirely above 0)
Usage: source code/env.sh; python3 code/round1/S75/b6_lowrank_aggregate.py [--root results/round1/S75/b6_lowrank]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code" / "anchor"))
sys.path.insert(0, str(REPO / "code" / "tools"))

import b6_lowrank as bl  # noqa: E402
import capagg  # noqa: E402
import cost_ledger as cl  # noqa: E402

MODELS = ("llama", "qwen")
TARGETS = {  # spec acceptance: archived test numbers (Llama, Qwen)
    "a1.f0.007812.p2L.r8": ((.0228, .0290), "gate 1/128 + full-history local r=8 P2 remainder",
                            "gate.anchor_mass.f0.007812.local8_p2"),
    "a1.f0.007812.zo": ((.0272, .0338), "gate 1/128 + zero-order remainder", "gate.anchor_mass.f0.007812.anchor_only"),
    "a1.f0.007812.drop": ((.0377, .0450), "gate 1/128 + drop", "gate.anchor_mass.f0.007812.drop"),
    "solo.L.r8": ((.0695, .0653), "standalone local r=8 P2 summary", "local.r8.p2"),
}
B4_MAP = {}
for _tag in ("f0.007812", "f0.062500", "f0.250000"):
    for _mine, _theirs in (("zo", "anchor_only"), ("drop", "drop"), ("p2L.r8", "local8_p2")):
        B4_MAP[f"a1.{_tag}.{_mine}"] = f"gate.anchor_mass.{_tag}.{_theirs}"
B4_MAP["solo.L.r8"] = "local.r8.p2"
S24_MAP = {}
for _sel, _tags in (("a1", ("f0.007812", "f0.062500", "f0.250000")), ("a4", ("f0.062500", "f0.250000"))):
    for _tag in _tags:
        S24_MAP[f"{_sel}.{_tag}.zo"] = f"{_sel}.{_tag}.kbar"
        S24_MAP[f"{_sel}.{_tag}.drop"] = f"{_sel}.{_tag}.drop"
TAG_LABEL = {"f0.007812": "N/128", "f0.062500": "N/16", "f0.250000": "N/4", "m8": "8", "m16": "16", "m32": "32",
             "m64": "64"}
AXIS_LABEL = {"B": "equal storage", "MAC": "equal tight MAC", "MAC3": "equal tight MAC incl. 3d^3",
              "KP": "equal key-pair"}


def stat(rows, fn):
    per = defaultdict(list)
    for r in rows:
        per[r["cluster"]].append(fn(r))
    s = capagg.cluster_bootstrap({c: float(np.mean(v)) for c, v in per.items()})
    return dict(estimate=s["estimate"], ci95=s["ci95"], clusters=s["clusters"])


def f4(x):
    return f"{x:.4f}"


def fs(x):
    return f"{x:+.4f}"


def fmt(s, signed=False):
    f = fs if signed else f4
    if s.get("ci95"):
        return f"{f(s['estimate'])} [{f(s['ci95'][0])},{f(s['ci95'][1])}]"
    return f(s["estimate"])


def sign_of(s):
    if not s.get("ci95"):
        return "na"
    lo, hi = s["ci95"]
    return "<0" if hi < 0 else (">0" if lo > 0 else "ns")


def load_ref(root, keys):
    out = {}
    for model in MODELS:
        p = Path(root) / model / "summary.jsonl"
        if not p.exists():
            continue
        with open(p) as fh:
            for line in fh:
                r = json.loads(line)
                out[(r["unit"], r["window"])] = {k: r["err_mean"].get(k) for k in keys}
    return out


def regression(rows_by_model):
    out = {"targets": {}, "b4_windows": {}, "s24_windows": {}}
    for key, (vals, label, b4key) in TARGETS.items():
        ent = dict(label=label, b4_key=b4key)
        for model, want in zip(MODELS, vals):
            s = stat(rows_by_model[model], lambda r, k=key: r["err_mean"][k])
            ent[model] = dict(got=round(s["estimate"], 4), want=want, ok=round(s["estimate"], 4) == want,
                              estimate=s["estimate"], ci95=s["ci95"])
        out["targets"][key] = ent
    b4 = load_ref(REPO / "results" / "b4_test", set(B4_MAP.values()))
    s24 = load_ref(REPO / "results" / "round1" / "S24" / "b6_center" / "test", set(S24_MAP.values()))
    for name, ref, kmap in (("b4_windows", b4, B4_MAP), ("s24_windows", s24, S24_MAP)):
        diffs, missing, worst = [], 0, (0.0, None)
        for model in MODELS:
            for r in rows_by_model[model]:
                o = ref.get((r["unit"], r["window"]))
                if o is None:
                    missing += 1
                    continue
                d = max(abs(r["err_mean"][k] - o[v]) for k, v in kmap.items())
                diffs.append(d)
                if d > worst[0]:
                    worst = (d, f"{r['unit']} {r['window']}")
        diffs = np.asarray(diffs)
        out[name] = dict(windows=int(len(diffs)), missing=missing, keys=sorted(kmap), max_abs=float(diffs.max()) if len(diffs) else None,
                         worst_window=worst[1], share_le_1e6=float(np.mean(diffs <= 1e-6)) if len(diffs) else None,
                         n_gt_1e4=int(np.sum(diffs > 1e-4)))
    out["pass"] = (all(e[m]["ok"] for e in out["targets"].values() for m in MODELS)
                   and out["b4_windows"]["windows"] == 5120 and out["b4_windows"]["n_gt_1e4"] == 0)
    return out


def err_keys():
    keys = []
    for sel in bl.SELECTORS:
        for tag in bl.budget_tags():
            keys += [f"{sel}.{tag}.drop", f"{sel}.{tag}.zo"]
            keys += [f"{sel}.{tag}.p2{b}.r{r}" for b in bl.GATE_BASES for r in bl.RANKS]
    keys += [f"solo.{b}.r{r}" for b in bl.SOLO_BASES for r in bl.RANKS]
    return keys


def mprime_stats(rows, key):
    """m'/N mean, capped (raw > N - 1/2) and floored (raw < 1/2) shares over the windows of rows."""
    ratio, capped, floored = [], [], []
    for r in rows:
        N = r["scalars"]["history"]
        mp, raw = MM[N][key]
        ratio.append(mp / N)
        capped.append(raw > N - 0.5)
        floored.append(raw < 0.5)
    return dict(m_over_N=float(np.mean(ratio)), capped=float(np.mean(capped)), floored=float(np.mean(floored)))


MM = {}


def cost_row(N, cell):
    dense = cl.dense_block_macs(N)
    exact_pairs = LB * N + LB * (LB + 1) // 2
    c = bl.cell_cost(N, cell)
    if cell[0] == "solo":
        m = 0
        sels = bl.SELECTORS
    else:
        m = bl.budget_m(cell[1], N)
        sels = (cell[0],)
    out = dict(N=N, exact_keys=m, storage_numbers=c["B"], tight_macs=c["MAC"], mac_over_dense=c["MAC"] / dense,
               mac3_over_dense=c["MAC3"] / dense, key_pairs=c["KP"], kp_over_exact=c["KP"] / exact_pairs)
    for sel in sels:
        for axis in bl.cell_axes(cell[1] if cell[0] == "solo" else cell[2]):
            mp, raw = bl.solve_m(axis, c[axis], N, bl.n_anchor(sel))
            out[f"m_prime.{axis}.{sel}"] = mp
            out[f"m_prime_raw.{axis}.{sel}"] = raw
    return out


LB = bl.LBLK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "results" / "round1" / "S75" / "b6_lowrank"))
    ap.add_argument("--out", default=None, help="directory for aggregate.{json,md} (default: --root/..)")
    args = ap.parse_args()
    root = Path(args.root)
    outdir = Path(args.out) if args.out else root.parent
    rows_by_model = {}
    for model in MODELS:
        with open(root / model / "summary.jsonl") as fh:
            rows_by_model[model] = [json.loads(line) for line in fh]
    for model in MODELS:
        for r in rows_by_model[model]:
            N = r["scalars"]["history"]
            if N not in MM:
                MM[N] = bl.matched_m(N)
    agg = dict(convention=("capagg: window means averaged within task:seq clusters, clusters equal within task, "
                           "tasks equal; 95% CI = cluster bootstrap within task, 2000 resamples, seed 202609102; "
                           "split test (seqs 4-7), windows quarter and late"),
               windows={m: len(rows_by_model[m]) for m in MODELS},
               clusters={m: len({r["cluster"] for r in rows_by_model[m]}) for m in MODELS})
    agg["regression"] = regression(rows_by_model)

    # ---------------- levels
    levels = {}
    for model in MODELS:
        rows = rows_by_model[model]
        for key in err_keys():
            s = stat(rows, lambda r, k=key: r["err_mean"][k])
            s["le3"] = float(np.mean([r["err_le03"][key] for r in rows]))
            levels[f"{model}|{key}"] = s
    agg["levels"] = levels

    # ---------------- same m
    same_m = {}
    for model in MODELS:
        rows = rows_by_model[model]
        for sel in bl.SELECTORS:
            for tag in bl.budget_tags():
                p = f"{sel}.{tag}"
                same_m[f"{model}|{p}|zo-drop"] = stat(rows, lambda r: r["err_mean"][f"{p}.zo"] - r["err_mean"][f"{p}.drop"])
                for b in bl.GATE_BASES:
                    for rk in bl.RANKS:
                        k = f"{p}.p2{b}.r{rk}"
                        same_m[f"{model}|{k}-zo"] = stat(rows, lambda r, k=k: r["err_mean"][k] - r["err_mean"][f"{p}.zo"])
                        same_m[f"{model}|{k}-drop"] = stat(rows, lambda r, k=k: r["err_mean"][k] - r["err_mean"][f"{p}.drop"])
    agg["same_m"] = same_m

    # ---------------- matched
    matched = {}
    for model in MODELS:
        rows = rows_by_model[model]
        for key, cell, axis, sel in bl.matched_cells():
            if cell[0] == "solo":
                ek = f"solo.{cell[1]}.r{cell[2]}"
            else:
                ek = f"{cell[0]}.{cell[1]}.p2{cell[2]}.r{cell[3]}"
            d = stat(rows, lambda r, ek=ek, key=key: r["err_mean"][ek] - r["scalars"][key])
            lv = stat(rows, lambda r, key=key: r["scalars"][key])
            ent = dict(diff=d, matched_level=lv, p2_level={k: levels[f"{model}|{ek}"][k] for k in ("estimate", "ci95")},
                       cell=ek, axis=axis, gate_selector=sel)
            ent.update(mprime_stats(rows, key))
            matched[f"{model}|{key}"] = ent
    agg["matched"] = matched

    # ---------------- costs
    costs = {}
    cells = [(sel, tag, b, rk) for sel in bl.SELECTORS for tag in bl.budget_tags() for b in bl.GATE_BASES for rk in bl.RANKS]
    cells += [("solo", b, rk) for b in bl.SOLO_BASES for rk in bl.RANKS]
    for N in (4096, 16352):
        for cell in cells:
            name = (f"solo.{cell[1]}.r{cell[2]}" if cell[0] == "solo" else f"{cell[0]}.{cell[1]}.p2{cell[2]}.r{cell[3]}")
            costs[f"N={N}|{name}"] = cost_row(N, cell)
        for sel in bl.SELECTORS:
            for tag in bl.budget_tags():
                m = bl.budget_m(tag, N)
                for rem, c in (("zo", bl.cost_zo(N, m, bl.n_anchor(sel))), ("drop", bl.cost_drop(N, m, bl.n_anchor(sel)))):
                    costs[f"N={N}|{sel}.{tag}.{rem}"] = dict(N=N, exact_keys=m, storage_numbers=c["B"], tight_macs=c["MAC"],
                                                             mac_over_dense=c["MAC"] / cl.dense_block_macs(N), key_pairs=c["KP"],
                                                             kp_over_exact=c["KP"] / (LB * N + LB * (LB + 1) // 2))
    # window-mean MAC / dense per cell and model
    wmean = {}
    for model in MODELS:
        Ns = [r["scalars"]["history"] for r in rows_by_model[model]]
        for cell in cells:
            name = (f"solo.{cell[1]}.r{cell[2]}" if cell[0] == "solo" else f"{cell[0]}.{cell[1]}.p2{cell[2]}.r{cell[3]}")
            wmean[f"{model}|{name}"] = float(np.mean([bl.cell_cost(N, cell)["MAC"] / cl.dense_block_macs(N) for N in Ns]))
    costs["window_mean_mac_over_dense"] = wmean
    costs["convention"] = ("per block of L=32 queries over N history keys, d = d_v = 128. Storage B = exact KV (d+d_v) m + "
                           "zero-order state d+d_v+1 + (M_r-1)(d_v+1) P2 feature states + r d for a per-block basis (H, L); "
                           "the frozen global basis is per head and not charged. Tight MAC = cost_ledger.gate_terms (zero-order "
                           "gate) + basis covariance (H: d(d+1)/2 m, L: d(d+1)/2 N, G: 0) + projection r d (N-m) + feature "
                           "states (M_r-1)(d_v+1)(N-m) + per-query contraction L(r d + (M_r-1)(d_v+1)); standalone rows = "
                           "cost_ledger.operator_terms('local_r8_p2', r) (G without the covariance term). MAC3 adds 3 d^3 for a "
                           "per-block basis (S09's not_counted_O_d3 at unit eigensolver constant). Key pairs = anchor_gate.py's "
                           "account of the zero-order gate + extra tight MACs / 2d. Exact block pairs = L N + L(L+1)/2.")
    agg["costs"] = costs

    # ---------------- judgment
    def wins(model, key):
        return sign_of(matched[f"{model}|{key}"]["diff"]) == "<0"

    gate_cells = [(sel, tag, b, rk) for sel in bl.SELECTORS for tag in bl.budget_tags() for b in ("H", "G") for rk in bl.RANKS]
    table = {}
    for sel, tag, b, rk in gate_cells:
        base = f"{sel}.{tag}.{b}.r{rk}"
        ent = {}
        for axis in bl.cell_axes(b):
            ent[axis] = all(wins(m, f"eq{axis}.{base}") for m in MODELS)
        table[base] = ent
    both = sorted(k for k, e in table.items() if e["B"] and e["MAC"])
    only_b = sorted(k for k, e in table.items() if e["B"])
    only_mac = sorted(k for k, e in table.items() if e["MAC"])
    both_h = [k for k in both if ".H." in k]
    b_h = [k for k in only_b if ".H." in k]
    if both:
        verdict = "(i)"
    elif only_b:
        verdict = "(ii)"
    else:
        verdict = "(iii)"
    # standalone vs gate at equal B / MAC
    solo = {}
    for sel in bl.SELECTORS:
        for b in bl.SOLO_BASES:
            for rk in bl.RANKS:
                for axis in bl.cell_axes(b):
                    key = f"eq{axis}.{sel}.solo.{b}.r{rk}"
                    solo[key] = {m: sign_of(matched[f"{m}|{key}"]["diff"]) for m in MODELS}
    solo_not_worse_B = sorted(k for k, v in solo.items() if k.startswith("eqB.") and all(s != ">0" for s in v.values()))
    agg["judgment"] = dict(
        verdict=verdict,
        rule=("(i) some P2_r cell (same cell) has paired CI < 0 on both models at equal storage AND at equal tight MAC; "
              "(ii) only at equal storage; (iii) at neither. Cells: selectors a1/a4 x budgets N/128, N/16, N/4, 8, 16, 32, "
              "64 x bases H (exact set) and G (frozen global) x r in {1,2,4,8}; the full-history local basis L is a "
              "reference, not judged"),
        cells_winning_B_and_MAC=both, cells_winning_B=only_b, cells_winning_MAC=only_mac,
        cells_winning_B_and_MAC_basisH=both_h, cells_winning_B_basisH=b_h,
        cells_winning_MAC3=sorted(k for k, e in table.items() if e.get("MAC3")),
        cells_winning_KP=sorted(k for k, e in table.items() if e["KP"]),
        per_cell=table,
        standalone_vs_gate=solo,
        standalone_not_worse_at_equal_B=solo_not_worse_B,
        standalone_rule=("'not worse' = the paired CI of standalone P2_r minus the zero-order gate at equal storage does "
                         "not lie entirely above 0 on either model"),
    )
    code = {p: hashlib.sha256(open(REPO / p, "rb").read()).hexdigest() for p in
            ("code/anchor/b6_lowrank.py", "code/round1/S75/b6_lowrank_aggregate.py", "code/tools/cost_ledger.py")}
    agg["code_sha256"] = code
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "aggregate.json", "w") as fh:
        json.dump(agg, fh, indent=1, sort_keys=True)
    with open(outdir / "aggregate.md", "w") as fh:
        fh.write(render_md(agg))
    print(json.dumps(dict(verdict=verdict, regression_pass=agg["regression"]["pass"], both=len(both), only_b=len(only_b),
                          solo_not_worse_B=solo_not_worse_B)))


def render_md(agg):
    L = []
    w = L.append
    reg = agg["regression"]
    w("# S75 b6_lowrank aggregate (test split, seqs 4-7, quarter + late windows)\n")
    w(f"Windows: {agg['windows']}; clusters: {agg['clusters']}. {agg['convention']}.\n")
    w("## Regression\n")
    w("| key | label | Llama got/want | Qwen got/want | ok |")
    w("|---|---|---|---|---|")
    for k, e in reg["targets"].items():
        w(f"| {k} | {e['label']} | {e['llama']['got']:.4f} / {e['llama']['want']:.4f} | {e['qwen']['got']:.4f} / {e['qwen']['want']:.4f} | "
          f"{e['llama']['ok'] and e['qwen']['ok']} |")
    for name in ("b4_windows", "s24_windows"):
        e = reg[name]
        w(f"\n{name}: {e['windows']} windows (missing {e['missing']}), max |diff| {e['max_abs']:.2e} ({e['worst_window']}), "
          f"share <= 1e-6 {e['share_le_1e6']:.4f}, windows > 1e-4: {e['n_gt_1e4']}; keys {', '.join(e['keys'])}")
    w(f"\nregression pass: {reg['pass']}\n")
    lv = agg["levels"]
    sm = agg["same_m"]
    mt = agg["matched"]
    co = agg["costs"]
    for sel in bl.SELECTORS:
        w(f"## Selector {sel}: error by budget and remainder (cluster mean [95% CI])\n")
        for model in MODELS:
            w(f"### {model}\n")
            w("| m | drop | zero-order | " + " | ".join(f"P2 {b} r={r}" for b in ("H", "G", "L") for r in bl.RANKS) + " |")
            w("|---|---|---|" + "---|" * 12)
            for tag in bl.budget_tags():
                p = f"{sel}.{tag}"
                cells = [f4(lv[f"{model}|{p}.drop"]["estimate"]), f4(lv[f"{model}|{p}.zo"]["estimate"])]
                cells += [f4(lv[f"{model}|{p}.p2{b}.r{r}"]["estimate"]) for b in ("H", "G", "L") for r in bl.RANKS]
                w(f"| {TAG_LABEL[tag]} | " + " | ".join(cells) + " |")
            w("")
        w(f"## Selector {sel}: paired differences, P2 on the exact-set basis H and the global basis G\n")
        w("Each cell: P2_r minus the zero-order gate of the same selector; same m, then at the m' of equal storage (B), equal "
          "tight MAC, equal tight MAC incl. 3d^3 (H only) and equal key pairs. Sign: <0 = P2_r better (CI below 0).\n")
        for model in MODELS:
            w(f"### {model}\n")
            w("| m | basis | r | P2_r | same m | eq B (m'/N) | eq MAC (m'/N) | eq MAC3 | eq KP |")
            w("|---|---|---|---|---|---|---|---|---|")
            for tag in bl.budget_tags():
                for b in ("H", "G"):
                    for r in bl.RANKS:
                        k = f"{sel}.{tag}.p2{b}.r{r}"
                        base = f"{sel}.{tag}.{b}.r{r}"
                        eB = mt[f"{model}|eqB.{base}"]
                        eM = mt[f"{model}|eqMAC.{base}"]
                        e3 = mt.get(f"{model}|eqMAC3.{base}")
                        eK = mt[f"{model}|eqKP.{base}"]
                        w(f"| {TAG_LABEL[tag]} | {b} | {r} | {f4(lv[f'{model}|{k}']['estimate'])} | {fmt(sm[f'{model}|{k}-zo'], True)} | "
                          f"{fmt(eB['diff'], True)} ({eB['m_over_N']:.4f}) | {fmt(eM['diff'], True)} ({eM['m_over_N']:.3f}"
                          f"{', capped ' + format(eM['capped'], '.2f') if eM['capped'] > 0 else ''}) | "
                          f"{fmt(e3['diff'], True) if e3 else '-'} | {fmt(eK['diff'], True)} |")
            w("")
    w("## Standalone P2 (no exact set) against the zero-order gate at equal resources\n")
    w("| model | basis | r | standalone P2 | gate | eq B: gate level, diff (m'/N, floored) | eq MAC: gate level, diff (m'/N, capped) | eq KP diff |")
    w("|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for b in bl.SOLO_BASES:
            for r in bl.RANKS:
                for sel in bl.SELECTORS:
                    base = f"{sel}.solo.{b}.r{r}"
                    eB, eM, eK = mt[f"{model}|eqB.{base}"], mt[f"{model}|eqMAC.{base}"], mt[f"{model}|eqKP.{base}"]
                    w(f"| {model} | {b} | {r} | {f4(lv[f'{model}|solo.{b}.r{r}']['estimate'])} | {sel} | "
                      f"{f4(eB['matched_level']['estimate'])}, {fmt(eB['diff'], True)} ({eB['m_over_N']:.4f}, {eB['floored']:.2f}) | "
                      f"{f4(eM['matched_level']['estimate'])}, {fmt(eM['diff'], True)} ({eM['m_over_N']:.3f}, {eM['capped']:.2f}) | "
                      f"{fmt(eK['diff'], True)} |")
    w("")
    w("## Costs per block at N = 16352 (d = d_v = 128, L = 32; dense = %d MACs)\n" % cl.dense_block_macs(16352))
    w("| cell | exact keys | storage B | MAC/dense | MAC3/dense | key pairs / exact | m' eq B | m' eq MAC |")
    w("|---|---|---|---|---|---|---|---|")
    for sel in ("a1",):
        for tag in ("f0.007812", "f0.062500", "f0.250000", "m32"):
            for rem in ("drop", "zo"):
                c = co[f"N=16352|{sel}.{tag}.{rem}"]
                w(f"| {sel} {TAG_LABEL[tag]} {rem} | {c['exact_keys']} | {c['storage_numbers']} | {c['mac_over_dense']:.3f} | - | "
                  f"{c['kp_over_exact']:.3f} | - | - |")
            for b in ("H", "G"):
                for r in bl.RANKS:
                    c = co[f"N=16352|{sel}.{tag}.p2{b}.r{r}"]
                    w(f"| {sel} {TAG_LABEL[tag]} P2 {b} r={r} | {c['exact_keys']} | {c['storage_numbers']} | {c['mac_over_dense']:.3f} | "
                      f"{c['mac3_over_dense']:.3f} | {c['kp_over_exact']:.3f} | {c[f'm_prime.B.{sel}']} | {c[f'm_prime.MAC.{sel}']} |")
    for b in bl.SOLO_BASES:
        for r in bl.RANKS:
            c = co[f"N=16352|solo.{b}.r{r}"]
            w(f"| standalone P2 {b} r={r} | 0 | {c['storage_numbers']} | {c['mac_over_dense']:.3f} | {c['mac3_over_dense']:.3f} | "
              f"{c['kp_over_exact']:.3f} | {c['m_prime.B.a1']} | {c['m_prime.MAC.a1']} |")
    w("")
    j = agg["judgment"]
    w("## Judgment\n")
    w(f"verdict: **{j['verdict']}**  ({j['rule']})\n")
    w(f"- cells winning at equal B and equal MAC on both models: {j['cells_winning_B_and_MAC'] or 'none'}")
    w(f"- cells winning at equal B on both models ({len(j['cells_winning_B'])}): {', '.join(j['cells_winning_B']) or 'none'}")
    w(f"- cells winning at equal MAC on both models: {', '.join(j['cells_winning_MAC']) or 'none'}")
    w(f"- cells winning at equal MAC incl. 3d^3: {', '.join(j['cells_winning_MAC3']) or 'none'}")
    w(f"- cells winning at equal key pairs: {', '.join(j['cells_winning_KP']) or 'none'}")
    w(f"- standalone P2 not worse than the gate at equal storage on both models: {', '.join(j['standalone_not_worse_at_equal_B']) or 'none'}")
    w("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
