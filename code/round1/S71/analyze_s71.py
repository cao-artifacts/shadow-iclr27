#!/usr/bin/env python3
"""S71 analysis: question-offset input variants, Llama-3.2-3B, rows 0 and 25, NIAH + FWE.

  python3 code/round1/S71/analyze_s71.py [--out-dir results/round1/S71] [--offset-root results/e2e_r3_offset]

Reads the S71 units (results/e2e_r3_offset/fd_llama3b_16k_off{0,25}/), the variant meta
(data/wl/fd_llama3b_16k_off{0,25}/meta.json), the original-input units of the same arms
(results/e2e_r2/fd_llama3b_16k: exact, fixed_mean_1/4@a4, fixed_mean_1/4; results/e2e_r3/fd_llama3b_16k:
fixed_mean_1/4@prog4 from S33) and writes
  <out-dir>/structure_checks.json    acceptance (a)-(c): N, question row, validation, forced_dense_blocks = Hq
                                     in every layer, question_block, cost_frac vs the original same-name arm
  <out-dir>/s71_analysis.json        registered endpoints (prereg_analysis.endpoint, 17a interval) of every
                                     arm vs the same-variant exact, per task (niah, fwe); rel_q; exact-change
                                     check; prereg_analysis.s71_judgment (Llama only, 17c_S71_addendum sec. 3);
                                     descriptive comparison with the original inputs
  <out-dir>/summary.md               tables
  <offset-root>/pertask_stats_<run>.json   S08 pertask (fd_anchor_pertask.pertask, ref exact)
  <offset-root>/summary.json         the per-variant table (copy of the core of s71_analysis.json)
All decisions come from code/round1/S18/prereg_analysis.py; nothing here re-implements a decision rule.
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code", "round1", "S18"))
sys.path.insert(0, os.path.join(REPO, "code", "anchor"))
import prereg_analysis as P  # noqa: E402
import fd_anchor_pertask as T  # noqa: E402

MODEL = "llama"
VARIANTS = {"off0": ("fd_llama3b_16k_off0", 0), "off25": ("fd_llama3b_16k_off25", 25)}
ARMS = {"off0": ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4", "fixed_mean_1/4"],
        "off25": ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4@prog4"]}
TASKS = ["niah", "fwe"]
ORIG_RUN = "fd_llama3b_16k"
ORIG_DIR = {"exact": "results/e2e_r2", "fixed_mean_1/4@a4": "results/e2e_r2", "fixed_mean_1/4": "results/e2e_r2",
            "fixed_mean_1/4@prog4": "results/e2e_r3"}
COST_TOL = 0.005
EXACT_DROP = -0.10
SEED, B = P.SEED, P.B


def rd(x, nd=4):
    return None if x is None else round(float(x), nd)


def load_full(run_dir, arm):
    tag = T.arm_file_tag(arm)
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, f"*.{tag}.json"))):
        u = json.load(open(p))
        if u.get("arm") == arm:
            out[u["seq_id"]] = u
    return out


def only_tasks(units, tasks=TASKS):
    return {s: r for s, r in units.items() if r["workload"] in tasks}


def ep(a, b, task):
    """registered endpoint on one task (17a interval); a, b: seq_id -> record (all tasks allowed)."""
    ids = sorted(s for s in a if a[s]["workload"] == task)
    aa, bb = {s: a[s] for s in ids}, {s: b[s] for s in ids}
    r = P.endpoint(aa, bb, [task])
    return dict(diff=r["diff"], ci95=r["ci95"], n=r["n_per_task"][task])


def boot_mean(x, seed=SEED, b=B):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (b, len(x)))
    bm = x[idx].mean(axis=1)
    return dict(mean=float(x.mean()), ci95=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], n=int(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(REPO, "results", "round1", "S71"))
    ap.add_argument("--offset-root", default=os.path.join(REPO, "results", "e2e_r3_offset"))
    ap.add_argument("--no-write-offset-root", action="store_true", help="repro hook: write only under --out-dir")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    man = json.load(open(os.path.join(REPO, "data", "wl", ORIG_RUN, "model_manifest.json")))
    Hq = int(man["config"]["num_attention_heads"])
    orig_meta = {m["seq_id"]: m for m in json.load(open(os.path.join(REPO, "data", "wl", ORIG_RUN, "meta.json")))}

    # ---------------------------------------------------------------- originals (same arms, same items)
    orig_rec = {arm: P.load_arm(os.path.join(REPO, d, ORIG_RUN), arm) for arm, d in ORIG_DIR.items()}
    orig_full = {arm: load_full(os.path.join(REPO, d, ORIG_RUN), arm) for arm, d in ORIG_DIR.items()}

    struct = dict(Hq=Hq, cost_tol=COST_TOL, variants={})
    ana = dict(model="Llama-3.2-3B", scope="rows 0 and 25; NIAH + FWE; 40 inputs per task (17c_S71_addendum)",
               interval="prereg_analysis.endpoint: stratified paired bootstrap, seed 20260726, B=2000, 95% percentile",
               variants={}, original={})
    # original-input rows (descriptive reference)
    for arm in ARMS["off0"]:
        if arm == "exact":
            continue
        ana["original"][arm] = {t: dict(**ep(orig_rec[arm], orig_rec["exact"], t),
                                        level=rd(np.mean([orig_rec[arm][s]["score"] for s in orig_rec[arm]
                                                          if orig_rec[arm][s]["workload"] == t]), 4),
                                        rel_q=rd(np.mean([orig_rec[arm][s]["rel_q"] for s in orig_rec[arm]
                                                          if orig_rec[arm][s]["workload"] == t]), 5))
                                for t in TASKS}
    ana["original"]["exact"] = {t: dict(level=rd(np.mean([r["score"] for r in orig_rec["exact"].values()
                                                          if r["workload"] == t]), 4)) for t in TASKS}

    for v, (run, row) in VARIANTS.items():
        vdir = os.path.join(a.offset_root, run)
        vmeta = {m["seq_id"]: m for m in json.load(open(os.path.join(REPO, "data", "wl", run, "meta.json")))}
        rec = {arm: P.load_arm(vdir, arm) for arm in ARMS[v]}
        full = {arm: load_full(vdir, arm) for arm in ARMS[v]}
        # ---------------- structure (acceptance a-c)
        sv = dict(run=run, target_row=row, inputs=len(vmeta))
        sv["a_inputs"] = dict(
            N_16384=all(m["N"] == 16384 for m in vmeta.values()),
            question_row_is_target=all(m["question_start"] % 32 == row for m in vmeta.values()),
            builder_checks_pass=all(all(m["offset_variant"]["checks"].values()) for m in vmeta.values()),
            n_niah=sum(m["workload"] == "niah" for m in vmeta.values()),
            n_fwe=sum(m["workload"] == "fwe" for m in vmeta.values()))
        per_arm = {}
        for arm in ARMS[v]:
            units = full[arm]
            val = all((u.get("validation") or {}).get("passed") is True for u in units.values())
            fdb = [(s, [pl.get("forced_dense_blocks") for pl in (u.get("per_layer") or [])]) for s, u in units.items()]
            gated = arm != "exact"
            fdb_ok = all(len(x) == man["config"]["num_hidden_layers"] and all(b == Hq for b in x) for _, x in fdb) \
                if gated else None
            qb = [u.get("question_block") for u in units.values()]
            qb_first = sorted({(q or {}).get("first_row", {}).get("pos_in_block") for q in qb if q}) if gated else None
            qb_kind = sorted({str((q or {}).get("first_row", {}).get("kind")) for q in qb if q}) if gated else None
            qrows_ok = all(u["question_rows"][0] == vmeta[s]["question_start"] and u["question_rows"][1] == 16384
                           for s, u in units.items())
            sha_ok = all(u["provenance"]["input_sha256"] for u in units.values())
            dcost = [abs(units[s]["cost_frac"] - orig_full[arm][s]["cost_frac"]) for s in units]
            per_arm[arm] = dict(
                n_units=len(units), expected=80, validation_passed_all=bool(val),
                forced_dense_blocks_eq_Hq_every_layer=fdb_ok, question_block_first_row_pos=qb_first,
                question_block_first_row_kind=qb_kind, question_rows_match_meta=bool(qrows_ok),
                input_sha_recorded=bool(sha_ok),
                cost_frac_mean=rd(np.mean([u["cost_frac"] for u in units.values()]), 6),
                max_abs_cost_frac_diff_vs_original=rd(max(dcost), 8), cost_ok=bool(max(dcost) < COST_TOL),
                gate_version=sorted({str(u.get("gate_version")) for u in units.values()}),
                source_sha256=sorted({json.dumps(u["provenance"]["source_sha256"], sort_keys=True)
                                      for u in units.values()}),
                gpu_seconds=rd(sum(u["timing"]["total_s"] for u in units.values()), 1),
                failed_files=len(glob.glob(os.path.join(vdir, f"*.{T.arm_file_tag(arm)}.failed"))))
        sv["arms"] = per_arm
        sv["all_ok"] = bool(all(sv["a_inputs"][k] for k in ("N_16384", "question_row_is_target", "builder_checks_pass"))
                            and all(x["n_units"] == 80 and x["validation_passed_all"] and x["cost_ok"]
                                    and x["question_rows_match_meta"] and x["failed_files"] == 0
                                    and (x["forced_dense_blocks_eq_Hq_every_layer"] in (True, None))
                                    for x in per_arm.values()))
        struct["variants"][v] = sv
        # ---------------- endpoints vs same-variant exact
        av = dict(run=run, target_row=row, exact={}, arms={})
        for t in TASKS:
            lv = np.mean([r["score"] for r in rec["exact"].values() if r["workload"] == t])
            ol = ana["original"]["exact"][t]["level"]
            av["exact"][t] = dict(level=rd(lv), original_level=ol, change_vs_original=rd(lv - ol),
                                  descriptive_only=bool(lv - ol < EXACT_DROP),
                                  partial_level=rd(np.mean([r["partial"] for r in rec["exact"].values() if r["workload"] == t])),
                                  original_partial_level=rd(np.mean([r["partial"] for r in orig_rec["exact"].values()
                                                                     if r["workload"] == t])))
        for arm in ARMS[v]:
            if arm == "exact":
                continue
            per = {}
            for t in TASKS:
                e = ep(rec[arm], rec["exact"], t)
                sids = sorted(s for s in rec[arm] if rec[arm][s]["workload"] == t)
                lvl = np.mean([rec[arm][s]["score"] for s in sids])
                relq = [rec[arm][s]["rel_q"] for s in sids]
                o = ana["original"][arm][t]
                # descriptive (not registered): change of the paired difference vs the original inputs, by seq_id
                dd = [(rec[arm][s]["score"] - rec["exact"][s]["score"])
                      - (orig_rec[arm][s]["score"] - orig_rec["exact"][s]["score"]) for s in sids]
                drel = [rec[arm][s]["rel_q"] - orig_rec[arm][s]["rel_q"] for s in sids]
                # descriptive (not registered): mean `partial` (FWE: recall of the three gold words; NIAH: = correct)
                pdiff = [rec[arm][s]["partial"] - rec["exact"][s]["partial"] for s in sids]
                per[t] = dict(level=rd(lvl), diff_vs_exact=rd(e["diff"]), ci95=[rd(x) for x in e["ci95"]], n=e["n"],
                              partial_level=rd(np.mean([rec[arm][s]["partial"] for s in sids])),
                              partial_diff_vs_exact=dict((k, (rd(x) if not isinstance(x, list) else [rd(y) for y in x]))
                                                         for k, x in boot_mean(pdiff).items()),
                              original_partial_level=rd(np.mean([orig_rec[arm][s]["partial"] for s in sids])),
                              rel_q_mean=rd(np.mean(relq), 5), rel_q_median=rd(np.median(relq), 5),
                              original=dict(level=o["level"], diff_vs_exact=rd(o["diff"]),
                                            ci95=[rd(x) for x in o["ci95"]], rel_q_mean=o["rel_q"]),
                              ci_overlap_with_original=bool(e["ci95"][0] <= o["ci95"][1] and o["ci95"][0] <= e["ci95"][1]),
                              dd_vs_original_by_seq=dict((k, (rd(x) if not isinstance(x, list) else [rd(y) for y in x]))
                                                         for k, x in boot_mean(dd).items()),
                              rel_q_change_vs_original_by_seq=dict((k, (rd(x, 5) if not isinstance(x, list) else [rd(y, 5) for y in x]))
                                                                   for k, x in boot_mean(drel).items()))
            av["arms"][arm] = per
        ana["variants"][v] = av

    # ---------------- registered judgment (Llama only; 17c_S71_addendum sec. 3)
    v0 = {MODEL: P.endpoint(only_tasks(P.load_arm(os.path.join(a.offset_root, VARIANTS["off0"][0]), "fixed_mean_1/4"), ["niah"]),
                            only_tasks(P.load_arm(os.path.join(a.offset_root, VARIANTS["off0"][0]), "exact"), ["niah"]),
                            ["niah"])}
    o4 = {MODEL: P.endpoint(only_tasks(orig_rec["fixed_mean_1/4@a4"], ["niah"]), only_tasks(orig_rec["exact"], ["niah"]),
                            ["niah"])}
    v25 = {MODEL: P.endpoint(only_tasks(P.load_arm(os.path.join(a.offset_root, VARIANTS["off25"][0]), "fixed_mean_1/4@a4"), ["niah"]),
                             only_tasks(P.load_arm(os.path.join(a.offset_root, VARIANTS["off25"][0]), "exact"), ["niah"]),
                             ["niah"])}
    drop = {(MODEL, v, t): ana["variants"][v]["exact"][t]["change_vs_original"] for v in VARIANTS for t in TASKS}
    j = P.s71_judgment(v0, o4, v25, drop)
    ana["judgment"] = dict(
        inputs=dict(v0_single_niah={MODEL: {k: v0[MODEL][k] for k in ("diff", "ci95")}},
                    orig_four_niah={MODEL: {k: o4[MODEL][k] for k in ("diff", "ci95")}},
                    v25_four_niah={MODEL: {k: v25[MODEL][k] for k in ("diff", "ci95")}},
                    exact_drop={f"{m}|{v}|{t}": x for (m, v, t), x in drop.items()}),
        s71_judgment=dict(i_per_model=j["i_per_model"], ii_per_model=j["ii_per_model"],
                          descriptive_only={f"{m}|{v}|{t}": x for (m, v, t), x in j["descriptive_only"].items()},
                          sentences=j["sentences"]))
    struct["all_ok"] = bool(all(x["all_ok"] for x in struct["variants"].values()))

    json.dump(struct, open(os.path.join(a.out_dir, "structure_checks.json"), "w"), indent=1, sort_keys=True)
    json.dump(ana, open(os.path.join(a.out_dir, "s71_analysis.json"), "w"), indent=1, sort_keys=True)
    # ---------------- summary.md
    L = ["# S71 summary (Llama-3.2-3B, NIAH + FWE, 40 inputs per task)", "",
         "Differences are arm - exact on the same variant (registered 17a interval: stratified paired bootstrap, "
         "seed 20260726, B = 2000, 95%). `orig` = the same arm on the original inputs (e2e_r2; @prog4 from S33). "
         "rel_q = question-row relative error (layer mean of per-head means over question rows).", "",
         "`partial` (descriptive, not registered) = FWE recall of the three gold words (NIAH: = correct).", "",
         "| variant | exact level (orig) | arm | task | level | d vs exact [95% CI] | orig d [95% CI] | rel_q (orig) "
         "| partial: exact / arm (orig exact / arm) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v, av in ana["variants"].items():
        for arm, per in av["arms"].items():
            for t, x in per.items():
                ex = av["exact"][t]
                L.append(f"| {v} | {ex['level']:.3f} ({ex['original_level']:.3f}) | {arm} | {t} | {x['level']:.3f} | "
                         f"{x['diff_vs_exact']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] | "
                         f"{x['original']['diff_vs_exact']:+.3f} [{x['original']['ci95'][0]:+.3f}, {x['original']['ci95'][1]:+.3f}] | "
                         f"{x['rel_q_mean']:.4f} ({x['original']['rel_q_mean']:.4f}) | "
                         f"{ex['partial_level']:.3f} / {x['partial_level']:.3f} "
                         f"({ex['original_partial_level']:.3f} / {x['original_partial_level']:.3f}) |")
    L += ["", "## Registered judgment (prereg_analysis.s71_judgment, Llama only)", "",
          "```json", json.dumps(ana["judgment"], indent=1), "```", "",
          "## Structure checks", "", f"all_ok = {struct['all_ok']}", ""]
    for v, sv in struct["variants"].items():
        L.append(f"- {v}: inputs {sv['a_inputs']}")
        for arm, x in sv["arms"].items():
            L.append(f"  - {arm}: n={x['n_units']}, validation={x['validation_passed_all']}, "
                     f"forced_dense=Hq every layer: {x['forced_dense_blocks_eq_Hq_every_layer']}, "
                     f"question first row pos {x['question_block_first_row_pos']} kind {x['question_block_first_row_kind']}, "
                     f"max|d cost_frac| vs orig {x['max_abs_cost_frac_diff_vs_original']}, GPU s {x['gpu_seconds']}")
    open(os.path.join(a.out_dir, "summary.md"), "w").write("\n".join(L) + "\n")
    if not a.no_write_offset_root:
        for v, (run, _) in VARIANTS.items():
            pt = T.pertask(os.path.join(a.offset_root, run), ref="exact")
            T.dump(pt, os.path.join(a.offset_root, f"pertask_stats_{run}.json"))
        json.dump(dict(note="S71 per-variant table; full analysis in results/round1/S71/s71_analysis.json",
                       variants=ana["variants"], original=ana["original"], judgment=ana["judgment"]),
                  open(os.path.join(a.offset_root, "summary.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(structure_all_ok=struct["all_ok"], judgment=ana["judgment"]["s71_judgment"]), indent=1))


if __name__ == "__main__":
    main()
