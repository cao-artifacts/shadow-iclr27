#!/usr/bin/env python3
"""Assemble results/efficiency/microbench.json from the raw microbench records and compare every
measured component with the Proposition E roofline (round-1 plan step S45, steps 1-2; CPU only).

Inputs
  --records   records.jsonl written by code/efficiency/microbench.py on the pod
  --env       env_*.json written by microbench.py (GPU, driver, torch, ...)
  --probe     probe.json (ncu / FA3 probe results, written by hand from the pod log)
The roofline side is recomputed from code/tools/cost_propE.py (S30), the model behind
results/efficiency/roofline.json, at the grid points of the measurement.

Step 2 (acceptance 3): for every (model, N, L, n_a, m) row and every component (anchor rows,
selection, gather, remainder, exact-set attention, dense prefix) the ratio measured / roofline, with
the roofline of the S30 two-pass design (per_block_selection) evaluated at the executed grouping
(G = gated blocks per group), no L2 reuse, H100 SXM5 constants of S30, summed over the 8 KV heads.
Two ends are given: best (P = 2, gathered union u = m) and worst (P = 4, u = min(N, g m)); a
component is flagged implementation_limited when measured / worst-end roofline > 2 (so the flag holds
against either end).  bytes_source = "analytic" (ncu was refused: ERR_NVGPUCTRPERM).

Acceptance 5: break-even estimates of a fused implementation for L = 32 and L = 128 (the m/N at which
the fused design's time equals dense), (a) S30 asymptotic closed form (N -> inf, efficiency parity:
both kernels at their roofline), (b) finite N at the measured N with efficiency parity calibrated on
the measured best dense kernel, (c) optimistic: the fused design at its roofline vs the measured
best dense time.

Outputs: results/efficiency/microbench.json; with --tex a LaTeX table fragment for S54 (App. G).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "tools"))
import cost_propE as cp  # noqa: E402

MODELS = {"llama": dict(name="Llama-3.2-3B", Hq=24, Hkv=8, g=3), "qwen": dict(name="Qwen3-8B-Base", Hq=32, Hkv=8, g=4)}
M_SPECS = {"N/4": dict(frac=0.25), "N/8": dict(frac=0.125), "1024": dict(m_abs=1024), "4096": dict(m_abs=4096)}
COMP_ITEMS = {
    "anchor": dict(mac=("anchor_qk",), bytes_kv=("kv_stream",), bytes_other=("q_anchor", "scores_write"), exp=("anchor_exp",)),
    "selection": dict(bytes_other=("sel_combine_read", "sel_combine_write", "sel_pass_read", "index_write")),
    "gather": dict(bytes_kv=("kv_gather",), bytes_other=("index_read",)),
    "remainder": dict(mac=("kbar", "states_all_keys", "per_query_tilt", "remainder_merge"),
                      bytes_other=("state_write", "state_read", "reuse_score_read")),
    "attention": dict(mac=("exact_qk", "exact_av", "causal_qk", "causal_av", "reuse_saving"), bytes_kv=("kv_inblock",),
                      bytes_other=("q_block", "o_write"), exp=("block_exp", "row_normalization")),
    "dense_prefix": dict(mac=("dense_qk", "dense_av"), bytes_kv=("dense_kv",), bytes_other=("dense_q", "dense_o"),
                         exp=("dense_exp", "dense_row_normalization")),
}
MEASURED_OF = {"anchor": ("anchor",), "selection": ("combine", "select_topk"), "gather": ("gather",),
               "remainder": ("remainder",), "attention": ("attention",), "dense_prefix": ("dense_prefix",)}
HW = cp.HARDWARE


def load(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["key"]] = r
    return recs


def bound(flops, byts, exps):
    tc, tm, te = flops / HW["peak_flops_per_s"], byts / HW["hbm_bytes_per_s"], exps / HW["mufu_per_s"]
    t = max(tc, tm, te)
    return dict(flops=flops, bytes=byts, exps=exps, t_bound_ms=t * 1e3, binding=("compute", "memory", "mufu")[(tc, tm, te).index(t)])


def design_components(N, L, n_a, mspec, g, Hkv, G, P, union):
    """S30 design counts split into components, whole layer (x Hkv KV heads)."""
    spec = M_SPECS[mspec]
    c = cp.Cfg(L=L, n_a=n_a, g=g, P=P)
    tot = cp.prefill_counts(N, c, frac=spec.get("frac"), m_abs=spec.get("m_abs"), G=max(1, G), union=union)
    used = set()
    out = {}
    for comp, items in COMP_ITEMS.items():
        F_ = 2 * sum(tot["mac"].get(k, 0) for k in items.get("mac", ()))
        B_ = sum(tot["bytes_kv"].get(k, 0) for k in items.get("bytes_kv", ())) + \
            sum(tot["bytes_other"].get(k, 0) for k in items.get("bytes_other", ()))
        E_ = sum(tot["exp"].get(k, 0) for k in items.get("exp", ()))
        for sec in ("mac", "bytes_kv", "bytes_other", "exp"):
            used.update(k for k in items.get(sec, ()) if k in tot[sec])
        out[comp] = bound(Hkv * F_, Hkv * B_, Hkv * E_)
    allk = set(tot["mac"]) | set(tot["bytes_kv"]) | set(tot["bytes_other"]) | set(tot["exp"])
    missing = allk - used
    assert not missing, missing
    F_ = 2 * sum(tot["mac"].values())
    B_ = sum(tot["bytes_kv"].values()) + sum(tot["bytes_other"].values())
    E_ = sum(tot["exp"].values())
    out["total_fused_design"] = bound(Hkv * F_, Hkv * B_, Hkv * E_)
    return out


def dense_design(N, g, Hkv):
    t = cp.dense_reference(N, cp.Cfg(g=g))
    F_ = 2 * sum(t["mac"].values())
    B_ = sum(t["bytes_kv"].values()) + sum(t["bytes_other"].values())
    E_ = sum(t["exp"].values())
    return bound(Hkv * F_, Hkv * B_, Hkv * E_)


def med(x):
    return None if x is None else x["median"]


def dense_best(recs, mk, N):
    rows = {}
    for b in ("flash", "cudnn", "efficient", "fa3", "flex"):
        r = recs.get(f"dense|{mk}|{N}|{b}")
        if r and "ms" in r:
            rows[b] = dict(ms=r["ms"], tflops=r.get("tflops"), gqa_mode=r.get("gqa_mode"), n_reps=r.get("n_reps"),
                           temp_bytes=r.get("temp_bytes"), kernel=r.get("kernel"), compile_s=r.get("compile_s"))
        elif r:
            rows[b] = dict(error=r.get("error"))
    for var in ("enable_gqa", "repeat_kv"):
        r = recs.get(f"dense|{mk}|{N}|sdpa_default_{var}")
        if r and "ms" in r:
            rows[f"sdpa_default_{var}"] = dict(ms=r["ms"], tflops=r.get("tflops"), gqa_mode=var, n_reps=r.get("n_reps"),
                                               fused_sdp_choice=r.get("fused_sdp_choice"))
    ok = {b: v for b, v in rows.items() if "ms" in v and not b.startswith("sdpa_default")}
    best = min(ok, key=lambda b: ok[b]["ms"]["median"]) if ok else None
    sdpa = {b: v for b, v in ok.items() if b in ("flash", "cudnn")}
    best_sdpa = min(sdpa, key=lambda b: sdpa[b]["ms"]["median"]) if sdpa else None
    return rows, best, best_sdpa


def frac_breakeven(fn, lo=1 / 4096, hi=1.0, iters=40):
    """Smallest-root search of fn(f) = ratio - 1 on [lo, hi] assuming ratio increasing in f."""
    rlo, rhi = fn(lo), fn(hi)
    if rlo >= 1:
        return dict(f_star=None, verdict="no break-even: ratio >= 1 even at m/N = %.2g" % lo, ratio_at_lo=rlo, ratio_at_1=rhi)
    if rhi < 1:
        return dict(f_star=1.0, verdict="below dense for every m/N <= 1", ratio_at_lo=rlo, ratio_at_1=rhi)
    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if fn(math.exp(mid)) < 1:
            a = mid
        else:
            b = mid
    return dict(f_star=math.exp(0.5 * (a + b)), verdict="break-even", ratio_at_lo=rlo, ratio_at_1=rhi)


def asymptotic_breakeven():
    out = {}
    for L in (32, 128):
        for G in (1, 16, 10 ** 9):
            for n_a in (1, 4):
                for g in (3, 4):
                    for P in (2, 4):
                        for rho_tag, rho in (("1/g", 1.0 / g), ("1", 1.0)):
                            key = f"L={L},G={'inf' if G == 10 ** 9 else G},n_a={n_a},g={g},P={P},rho={rho_tag}"
                            fn = lambda f, L=L, G=G, n_a=n_a, g=g, P=P, rho=rho: cp.asymptotic(
                                f, L, G, n_a, g, P, rho, "per_block_selection")["time_ratio"]
                            be = frac_breakeven(fn)
                            be["time_ratio_at_m=N/4"] = fn(0.25)
                            be["time_ratio_at_m=N/8"] = fn(0.125)
                            out[key] = be
    return out


def finite_breakeven(N, L, n_a, g, Hkv, G, P, union, t_dense_ms_measured, t_dense_roof_ms):
    """m/N (frac budget) at which the fused design equals dense: parity (fused reaches the same
    fraction of its roofline as the measured dense kernel) and optimistic (fused at its roofline)."""
    eff = t_dense_roof_ms / t_dense_ms_measured

    def roof(f):
        c = cp.Cfg(L=L, n_a=n_a, g=g, P=P)
        tot = cp.prefill_counts(N, c, frac=f, G=G, union=union)
        F_ = 2 * sum(tot["mac"].values())
        B_ = sum(tot["bytes_kv"].values()) + sum(tot["bytes_other"].values())
        E_ = sum(tot["exp"].values())
        return bound(Hkv * F_, Hkv * B_, Hkv * E_)["t_bound_ms"]
    par = frac_breakeven(lambda f: roof(f) / eff / t_dense_ms_measured, iters=18)
    opt = frac_breakeven(lambda f: roof(f) / t_dense_ms_measured, iters=18)
    return dict(dense_efficiency_vs_roofline=eff, parity=par, optimistic=opt,
                fused_roofline_ms_at_m=N_4(roof), dense_measured_ms=t_dense_ms_measured)


def N_4(roof):
    return dict(frac_0_25=roof(0.25), frac_0_125=roof(0.125))


def build(records_path, env_paths, probe_path, finite=True):
    recs = load(records_path)
    env = [json.load(open(p)) for p in env_paths]
    probe = json.load(open(probe_path)) if probe_path and os.path.exists(probe_path) else {}
    Ns = sorted({r["N"] for r in recs.values() if r.get("kind") == "gated" and "ms_components" in r})
    dense = {}
    for mk in MODELS:
        for N in sorted({r["N"] for r in recs.values() if r.get("kind") == "dense" and r.get("model") == mk}):
            rows, best, best_sdpa = dense_best(recs, mk, N)
            dd = dense_design(N, MODELS[mk]["g"], MODELS[mk]["Hkv"])
            dense[f"{mk}|{N}"] = dict(model=MODELS[mk]["name"], N=N, backends=rows, best=best, best_sdpa=best_sdpa,
                                      roofline=dd,
                                      best_over_roofline=(rows[best]["ms"]["median"] / dd["t_bound_ms"]) if best else None)
    rows_out = []
    for r in sorted((r for r in recs.values() if r.get("kind") == "gated"), key=lambda r: (r["model"], r["N"], r["L"], r["m"], r["variant"])):
        mk, N, L, ms, var = r["model"], r["N"], r["L"], r["m"], r["variant"]
        base = dict(model=MODELS[mk]["name"], model_key=mk, N=N, L=L, m=ms, variant=var)
        if "error" in r:
            rows_out.append(dict(base, error=r["error"]))
            continue
        dk = f"{mk}|{N}"
        dbest = dense.get(dk, {}).get("best")
        dsdpa = dense.get(dk, {}).get("best_sdpa")
        t_dense = dense[dk]["backends"][dbest]["ms"]["median"] if dbest else None
        t_dense_sdpa = dense[dk]["backends"][dsdpa]["ms"]["median"] if dsdpa else None
        comps = r["ms_components"]
        km = r.get("kernel_ms") or {}
        a1 = recs.get(f"gated|{mk}|{N}|{L}|{ms}|a1")
        sel = {}
        src = r if var == "a1" else a1
        if src and "ms_components" in src:
            for meth in ("topk", "sort", "kthvalue", "hist2"):
                own = meth == "topk"        # every record times its own top-k (prog4: four of them, summed)
                c = (r if own else src)["ms_components"].get("select_" + meth)
                if c is None:
                    continue
                e = dict(ms=c, frac_of_dense_best=(c["median"] / t_dense) if t_dense else None,
                         frac_of_dense_sdpa=(c["median"] / t_dense_sdpa) if t_dense_sdpa else None,
                         kernel_ms=((r if own else src).get("kernel_ms") or {}).get("select_" + meth),
                         source="this record" if (own or var == "a1") else "n_a = 1 record of the same (N, L, m)")
                cc = src["ms_components"].get("compact_" + meth)
                if cc is not None:
                    e["compaction_ms"] = cc
                    e["with_compaction_frac_of_dense_best"] = ((c["median"] + cc["median"]) / t_dense) if t_dense else None
                    e["count_over_M"] = (src.get("sel_count_ratio") or {}).get(meth)
                sel[meth] = e
            if var != "a1":
                sel["_note"] = ("topk timed in this row (progressive: the sum of its four top-k calls); sort/kthvalue/hist2 taken "
                                "from the n_a = 1 row of the same (N, L, m): one selection there has the same input shape "
                                "[heads, blocks, history]")
        n_a = len(r["anchors"])
        g, Hkv = MODELS[mk]["g"], MODELS[mk]["Hkv"]
        ps = r["plan"]
        G_exec = max(1, round(ps["n_gated_blocks"] / max(ps["n_groups"], 1)))
        roof = {}
        if var != "prog4":
            best_end = design_components(N, L, n_a, ms, g, Hkv, G_exec, 2, "lo")
            worst_end = design_components(N, L, n_a, ms, g, Hkv, G_exec, 4, "hi")
        else:   # progressive: 4 selections and 4 gathers per block (extension of the S30 model)
            best_end = design_components(N, L, 4, ms, g, Hkv, G_exec, 2, "lo")
            worst_end = design_components(N, L, 4, ms, g, Hkv, G_exec, 4, "hi")
            for dct in (best_end, worst_end):
                for comp in ("selection", "gather"):
                    x = dct[comp]
                    dct[comp] = bound(x["flops"] * 4, x["bytes"] * 4, x["exps"] * 4)
        comp_rows = {}
        for comp, mnames in MEASURED_OF.items():
            vals = [comps[m]["median"] for m in mnames if m in comps]
            if not vals:
                continue
            meas = sum(vals)
            kmeas = sum(km.get(m, 0.0) for m in mnames) if isinstance(km, dict) and "error" not in km else None
            be, we = best_end[comp]["t_bound_ms"], worst_end[comp]["t_bound_ms"]
            comp_rows[comp] = dict(
                measured_ms=meas, measured_iqr_ms=sum(comps[m]["iqr"] for m in mnames if m in comps),
                kernel_sum_ms=kmeas, roofline_best_ms=be, roofline_worst_ms=we,
                ratio_to_best=(meas / be) if be > 0 else None, ratio_to_worst=(meas / we) if we > 0 else None,
                implementation_limited=(meas / we > 2) if we > 0 else None,
                design_bytes_best=best_end[comp]["bytes"], design_bytes_worst=worst_end[comp]["bytes"],
                binding_worst=worst_end[comp]["binding"],
                achieved_GBps_vs_worst_bytes=(worst_end[comp]["bytes"] / (meas * 1e-3) / 1e9) if meas > 0 else None,
                temp_bytes=(r.get("temp_bytes_by_component") or {}).get(mnames[-1]),
                frac_of_dense_best=(meas / t_dense) if t_dense else None)
        total = r["ms_total"]["median"]
        kt = sum(v for v in km.values()) if isinstance(km, dict) and km and "error" not in km else None
        dd = dense.get(dk, {}).get("roofline")
        gath_bytes = dict(best_over_dense_design_bytes=(best_end["gather"]["bytes"] / dd["bytes"]) if dd else None,
                          worst_over_dense_design_bytes=(worst_end["gather"]["bytes"] / dd["bytes"]) if dd else None,
                          note=("design bytes: best end u = m (per-KV-head union equal to one head's set), worst end "
                                "u = min(N, g m) = the rows this implementation gathers (one set per query head, no dedup); "
                                "dense = nominal FlashAttention-style kernel (S30 dense_reference), same GQA packing"))
        row = dict(base, n_a=n_a, anchors=r["anchors"], progressive=r["progressive"], precision=r["precision"],
                   causality=r["causality"], same_shape_note=r.get("same_shape_note"), n_reps=r["n_reps"],
                   reps_note=r.get("note"), plan=ps, executed_G=G_exec,
                   components_ms={k: v for k, v in comps.items()},
                   kernel_ms=km, temp_bytes_by_component=r.get("temp_bytes_by_component"),
                   temp_bytes_total_peak=r.get("temp_bytes_total_peak"),
                   total_ms=r["ms_total"], total_kernel_sum_ms=kt,
                   launch_gap_factor=(total / kt) if kt else None,
                   dense_best_backend=dbest, dense_best_ms=t_dense, dense_sdpa_backend=dsdpa, dense_sdpa_ms=t_dense_sdpa,
                   total_over_dense_best=(total / t_dense) if t_dense else None,
                   selection=sel, roofline_components=comp_rows, gathered_bytes_vs_dense=gath_bytes,
                   fused_design_total_best_ms=best_end["total_fused_design"]["t_bound_ms"],
                   fused_design_total_worst_ms=worst_end["total_fused_design"]["t_bound_ms"])
        if var == "a1":
            # the a1 record times all four selection methods in one pass: its total includes all of them
            row["total_note"] = ("total_ms of the n_a = 1 record includes the four selection methods and two compactions; "
                                 "use pipeline_ms_topk for the layer with top-k selection")
            row["pipeline_ms_topk"] = sum(comps[k]["median"] for k in comps if not k.startswith(("select_", "compact_"))) \
                + comps["select_topk"]["median"]
        else:
            row["pipeline_ms_topk"] = total
        row["pipeline_over_dense_best"] = (row["pipeline_ms_topk"] / t_dense) if t_dense else None
        for comp, cr in comp_rows.items():
            cr["share_of_pipeline"] = cr["measured_ms"] / row["pipeline_ms_topk"]
            cr["negligible"] = cr["share_of_pipeline"] < 0.01
        rows_out.append(row)
    refs = []
    for r in sorted((r for r in recs.values() if r.get("kind") == "ref"), key=lambda r: (r["model"], r["N"], r["L"], r["m"], r["variant"])):
        dk = f"{r['model']}|{r['N']}"
        dbest = dense.get(dk, {}).get("best")
        t_dense = dense[dk]["backends"][dbest]["ms"]["median"] if dbest else None
        e = {k: r.get(k) for k in ("model", "N", "L", "m", "variant", "anchors", "progressive", "ms", "n_reps", "temp_bytes",
                                   "precision", "causality", "note", "error")}
        if "ms" in r and t_dense:
            e["over_dense_best"] = r["ms"]["median"] / t_dense
            pipe = recs.get(f"gated|{r['model']}|{r['N']}|{r['L']}|{r['m']}|{r['variant']}")
            if pipe and "ms_total" in pipe:
                e["over_unfused_bf16_pipeline"] = r["ms"]["median"] / (pipe["ms_total"]["median"] if r["variant"] != "a1" else
                                                                       next(x["pipeline_ms_topk"] for x in rows_out if x.get("model_key") == r["model"] and x["N"] == r["N"] and x["L"] == r["L"] and x["m"] == r["m"] and x["variant"] == "a1"))
        refs.append(e)
    real = [dict(file=r["file"], N=r["N"], heads=r["heads"], L=r["L"], m=r["m"], n_a=r["n_a"], ms=r["ms"],
                 real_over_random=r["real_over_random"]) for r in recs.values() if r.get("kind") == "real"]
    rr = [v for x in real for k, v in x["real_over_random"].items() if k.startswith("select_")]
    real_summary = dict(n=len(rr), min=min(rr) if rr else None, max=max(rr) if rr else None,
                        median=statistics.median(rr) if rr else None,
                        by_method={m: dict(min=min(vs), max=max(vs), median=statistics.median(vs)) for m in ("topk", "sort", "kthvalue", "hist2")
                                   for vs in [[x["real_over_random"]["select_" + m] for x in real if "select_" + m in x["real_over_random"]]] if vs})
    val = [dict(model=r["model"], N=r["N"], L=r["L"], m=r["m"], variant=r["variant"], result=r.get("result"), error=r.get("error"))
           for r in recs.values() if r.get("kind") == "validate"]
    vs = [v["result"] for v in val if v.get("result")]
    val_summary = dict(
        n=len(vs),
        fp32_pipeline_rel_fro_max=max(x["fp32_manual"]["rel_fro"] for x in vs) if vs else None,
        bf16_pipeline_rel_fro_max=max(x["bf16_flash"]["rel_fro"] for x in vs) if vs else None,
        bf16_pipeline_rel_fro_median=statistics.median(x["bf16_flash"]["rel_fro"] for x in vs) if vs else None,
        yardstick_bf16_sdpa_rel_fro=statistics.median(x["yardstick_bf16_sdpa_vs_fp32_dense"]["rel_fro"] for x in vs) if vs else None,
        timed_plan_abs_budget_rel_fro_max=max((x["bf16_flash_timed_plan"]["rel_fro"] for v, x in zip([v for v in val if v.get("result")], vs)
                                               if v["m"] in ("1024", "4096")), default=None),
        note=("fp32 pipeline = the timed code path with fp32 tensors and bmm attention vs anchor_gate_r3.gate_layer (fp32) on the "
              "same inputs, one block per group (exact per-block m); bf16 = the timed bf16 path (flash) vs the same reference; "
              "yardstick = bf16 flash SDPA vs fp32 dense on the same inputs. Timed plans with frac budgets use the group-maximum "
              "M_g (superset exact sets, pad_factor <= ~1.06), a slightly different operator: their deviation from gate_layer "
              "is the operator difference, not an error; timed plans with absolute budgets are exact."))
    head = headline(rows_out, dense)
    share = attention_share(dense)
    be = {"asymptotic": asymptotic_breakeven()}
    if finite:
        fin = {}
        for mk, mc in MODELS.items():
            for N in [n for n in (16384, 131072) if f"{mk}|{n}" in dense and dense[f"{mk}|{n}"]["best"]]:
                dd = dense[f"{mk}|{N}"]
                tdm = dd["backends"][dd["best"]]["ms"]["median"]
                tdr = dd["roofline"]["t_bound_ms"]
                for L in (32, 128):
                    for n_a in (1, 4):
                        for G in (1, 16):
                            for P, union in ((2, "lo"), (4, "hi")):
                                fin[f"{mk}|N={N}|L={L}|n_a={n_a}|G={G}|P={P}|u={union}"] = finite_breakeven(
                                    N, L, n_a, mc["g"], mc["Hkv"], G, P, union, tdm, tdr)
        be["finite_N"] = fin
    return dict(
        schema="s45-microbench-v1", generated_by="code/efficiency/microbench_report.py",
        producer="code/efficiency/microbench.py (GPU) -> records.jsonl (results/round1/S45/raw/)",
        env=env, probe=probe, bytes_source="analytic",
        bytes_source_note=("ncu is installed in the image but the container has no access to GPU performance counters "
                           "(ERR_NVGPUCTRPERM, see probe); bytes are the analytic counts of the S30 design (code/tools/cost_propE.py)"),
        hardware_constants=HW,
        method=dict(
            shapes="one attention layer, batch 1, Llama-3.2-3B 24 q / 8 kv heads, Qwen3-8B-Base 32 q / 8 kv heads, d = d_v = 128, bf16 random N(0,1) Q/K/V",
            timing="CUDA events per component summed over the groups of one pass; 2 warm-up passes; median and IQR over n_reps passes (20 unless reps_note); kernel_ms = summed kernel time per component from one profiled pass (no launch gaps)",
            grouping="all heads at once; consecutive gated blocks in groups (target 16, fewer blocks when memory budgets 16 GB or M_g <= s_first bind); frac budgets use the group-maximum M_g (pad_factor)",
            m_specs="N/4, N/8: m_b = round(frac s_b) per block (the paper's fixed-fraction operator); 1024, 4096: m = min(M, s_b), blocks with s_b <= M dense (prefix)",
            components="anchor = anchor-row GEMM + mask + logsumexp + softmax (fp32 scores written); selection = combine (max over anchors) + topk; gather = one index_select of [K|V] rows; remainder = full-history state GEMM + exact-set part + T, mu_out, log S0, tilt; attention = flash over the gathered set + in-block causal part + remainder-key merge + output write; dense_prefix = rows before the first gated block",
            roofline="S30 design (per_block_selection, no L2 reuse) at the executed grouping G; best end P=2, u=m; worst end P=4, u=min(N, g m); implementation_limited = measured / worst-end roofline > 2",
            not_a_speed=("the unfused reference is not a deployable kernel; none of these numbers is a TTFT or a speedup"),
            prev4="@prev4 (anchors [0,-1,-11,-22]) has the @a4 shapes (4 anchor rows per block, one selection): not timed separately"),
        headline=head, attention_share_of_prefill=share, dense=dense, rows=rows_out, gate_layer_reference=refs, real_data_selection=real,
        real_data_selection_summary=real_summary, validation=val, validation_summary=val_summary,
        breakeven=be)


def headline(rows, dense):
    """Numbers for the paper text: L = 32, m = N/4 (the paper's operating point), per model and N."""
    out = {}
    for r in rows:
        if r.get("error") or r["m"] != "N/4":
            continue
        k = f"{r['model_key']}|N={r['N']}|L={r['L']}|{r['variant']}"
        cr = r["roofline_components"]
        e = dict(dense_best=f"{r['dense_best_backend']} {r['dense_best_ms']:.3f} ms",
                 pipeline_over_dense=r["pipeline_over_dense_best"],
                 selection_over_dense=cr["selection"]["frac_of_dense_best"],
                 topk_alone_over_dense=(r["selection"].get("topk") or {}).get("frac_of_dense_best"),
                 gather_over_dense=cr["gather"]["frac_of_dense_best"],
                 anchor_over_dense=cr["anchor"]["frac_of_dense_best"],
                 remainder_over_dense=cr["remainder"]["frac_of_dense_best"],
                 attention_over_dense=cr["attention"]["frac_of_dense_best"],
                 gathered_bytes_over_dense_bytes_best=r["gathered_bytes_vs_dense"]["best_over_dense_design_bytes"],
                 gathered_bytes_over_dense_bytes_executed=r["gathered_bytes_vs_dense"]["worst_over_dense_design_bytes"],
                 implementation_limited=[c for c, v in cr.items() if v["implementation_limited"] and not v["negligible"]])
        if r["variant"] == "a1":
            e["selection_methods_over_dense"] = {m: v["frac_of_dense_best"] for m, v in r["selection"].items() if not m.startswith("_")}
        out[k] = e
    return out


def attention_share(dense, e2e_path=os.path.join(REPO, "results", "efficiency", "e2e_timing.json")):
    """Share of the e2e exact-arm prefill spent in dense attention (estimate) and the Amdahl bound.
    f = n_layers x (one-layer causal SDPA time, torch default backend as the exact arm calls it:
    enable_gqa, is_causal, measured here on random tensors) / exact-arm prefill_s (H100 jobs, N = 16,384
    inputs, median).  Amdahl: prefill time with attention cost c times dense >= (1 - f) + f c;
    c = 0 gives the bound 1 / (1 - f) on any prefill-time reduction from attention alone."""
    if not os.path.exists(e2e_path):
        return None
    e2e = json.load(open(e2e_path))
    layers = {"llama": 28, "qwen": 36}
    out = dict(definition=attention_share.__doc__.strip(), rows={})
    for mk, mc in MODELS.items():
        d = dense.get(f"{mk}|16384")
        if not d:
            continue
        sd = d["backends"].get("sdpa_default_enable_gqa")
        ex = [r for r in e2e["rows"] if r["model"] == mc["name"] and r["arm"] == "exact" and r["gpu"] == "H100" and r["subset"] == "N16384"]
        if not sd or not ex:
            continue
        t_layer = sd["ms"]["median"] * 1e-3
        pre = ex[0]["prefill_s"]["median"]
        f = layers[mk] * t_layer / pre
        out["rows"][mc["name"]] = dict(
            n_layers=layers[mk], sdpa_default_ms_per_layer=sd["ms"]["median"], fused_sdp_choice=sd.get("fused_sdp_choice"),
            exact_prefill_s_H100_N16384_median=pre, n_units=ex[0]["n_units"], attention_share=f,
            amdahl_bound_if_attention_free=1.0 / (1.0 - f),
            prefill_time_ratio_if_attention_cost_c={f"c={c}": (1 - f) + f * c for c in (0.0, 0.25, 0.392, 0.5, 1.0, 2.0, 12.0)},
            caveat=("estimate: microbenchmark SDPA time on random tensors vs the wall-clock prefill of the model (which also "
                    "contains projections, MLPs, norms, RoPE and launch overhead); same GPU type, not the same run"))
    return out


def tex_table(res, Ns=(16384, 131072), L=32, m="N/4"):
    """Appendix-table draft for S54: one row per (model, N, variant) at L = 32, m = N/4."""
    lab = {"a1": "1 anchor (causal)", "a4": "4 anchors (@a4)", "prog4": "progressive (@prog4)"}
    lines = ["% generated by code/efficiency/microbench_report.py (S45); source results/efficiency/microbench.json",
             "% unfused PyTorch reference on one H100 SXM, one layer, batch 1, bf16; not a TTFT, not a speedup",
             "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
             "Model & Selector & $N$ & dense & anchor & select & gather & remainder & exact attn. & total / dense\\\\",
             "\\midrule"]
    for r in res["rows"]:
        if r.get("error") or r["L"] != L or r["m"] != m or r["N"] not in Ns:
            continue
        cr = r["roofline_components"]
        f = lambda k: f"{cr[k]['measured_ms']:.1f}" if k in cr else "--"
        lines.append(f"{r['model'].split('-')[0]} & {lab[r['variant']]} & {r['N'] // 1024}K & {r['dense_best_ms']:.1f} & "
                     f"{f('anchor')} & {f('selection')} & {f('gather')} & {f('remainder')} & {f('attention')} & "
                     f"{r['pipeline_over_dense_best']:.1f}$\\times$\\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=os.path.join(REPO, "results", "round1", "S45", "raw", "records.jsonl"))
    ap.add_argument("--env", default=os.path.join(REPO, "results", "round1", "S45", "raw", "env_*.json"))
    ap.add_argument("--probe", default=os.path.join(REPO, "results", "round1", "S45", "probe.json"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "efficiency", "microbench.json"))
    ap.add_argument("--tex", default=os.path.join(REPO, "results", "round1", "S45", "microbench_table.tex"))
    ap.add_argument("--no-finite", action="store_true")
    args = ap.parse_args()
    res = build(args.records, sorted(glob.glob(args.env)), args.probe, finite=not args.no_finite)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    if args.tex:
        open(args.tex, "w").write(tex_table(res))
    print(f"rows {len(res['rows'])}, dense {len(res['dense'])}, ref {len(res['gate_layer_reference'])}, "
          f"real {len(res['real_data_selection'])}, validate {len(res['validation'])} -> {args.out}")


if __name__ == "__main__":
    main()
