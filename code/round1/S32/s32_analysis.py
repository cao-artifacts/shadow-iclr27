#!/usr/bin/env python3
"""Plan step S32: analysis of the drop-control arms (17a sec. 5.1; decisions only through the
registered code/round1/S18/prereg_analysis.py).

Reads the new units in results/e2e_r3/<run>/*.fixed_drop_*.json and the archived reference units in
results/e2e_r2/<run>/ (exact, fixed_mean_1/4@a4, fixed_mean_1/4, and the m = N/8 pair
fixed_mean_1/8@a4 / fixed_drop_1/8@a4), pairs them by seq_id (input_sha256 must match), and writes

  <out>/validation.json        unit counts, validation.passed, .failed files, input_sha256 match, cost check
  <out>/s32_stats.json         every comparison: registered endpoint() on E4 and E5 (point, ci95, lb97_5,
                               per task), S08 pair() (identical gen_text share, rel_q paired difference,
                               S08 intervals, worse/better/tie), contrasts (2x2 interaction) via contrast.py
  <out>/judgment.json          prereg_analysis.s32_judgment on E4 (paper) and on E5 (App F), the (2')
                               trigger, and the pasted function output
  <out>/summary.json           per-arm task scores, total, cost_frac, rel_q, arm - exact (fd_anchor_stats)
  <out>/summary.md             the comparison table (markdown) for the report
  <out>/relq_per_input.json    per mean-vs-drop pair: inputs where the mean arm has lower / higher rel_q

  python3 code/round1/S32/s32_analysis.py --out results/round1/S32
  python3 code/round1/S32/s32_analysis.py --with-s34 --out <S34 dir>   # adds the S34 centred arm (descriptive)
Deterministic (seed 20260726, B = 2000); a rerun is byte-identical.
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import contrast as K     # noqa: E402
import cost_check as CC  # noqa: E402
T, P = K.T, K.P
S = T.S                  # fd_anchor_stats

RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
MODEL = {"fd_llama3b_16k": "Llama-3.2-3B", "fd_qwen8b_16k": "Qwen3-8B-Base"}
NEW_ARMS = ["fixed_drop_1/4@a4", "fixed_drop_71/256@a4", "fixed_drop_1/4", "fixed_drop_17/64@a4",
            "fixed_drop_71/256"]
REF_ARMS = ["exact", "fixed_mean_1/4@a4", "fixed_mean_1/4", "fixed_mean_1/8@a4", "fixed_drop_1/8@a4"]
S34_ARM = "fixed_mean_1/4_ctr@a4"        # S34 centred remainder (descriptive third level, if present)
ALL5 = ["fwe", "lb_2wikimqa", "lb_hotpotqa", "niah", "vt"]


def rel(p):
    return os.path.relpath(p, REPO)


def load_all(new_root, ref_root, run, with_s34=False):
    units, src = {}, {}
    for arm in REF_ARMS:
        units[arm] = P.load_arm(os.path.join(ref_root, run), arm)
        src[arm] = rel(os.path.join(ref_root, run))
    for arm in NEW_ARMS + ([S34_ARM] if with_s34 else []):
        d = os.path.join(new_root, run)
        tag = T.arm_file_tag(arm)
        if glob.glob(os.path.join(d, f"*.{tag}.json")):
            units[arm] = P.load_arm(d, arm)
            src[arm] = rel(d)
    return units, src


def validate(new_root, ref_root, units, run):
    out = {}
    ex = units["exact"]
    for arm in NEW_ARMS + [S34_ARM]:
        if arm not in units:
            continue
        tag = T.arm_file_tag(arm)
        d = os.path.join(new_root, run)
        files = sorted(glob.glob(os.path.join(d, f"*.{tag}.json")))
        failed = sorted(glob.glob(os.path.join(d, f"*.{tag}.failed")))
        passed = 0
        prov = set()
        for f in files:
            u = json.load(open(f))
            passed += int(bool((u.get("validation") or {}).get("passed")))
            src = (u.get("provenance") or {}).get("source_sha256") or {}
            prov.add((src.get("fd_anchor_run.py", "")[:8], src.get("anchor_gate.py", "")[:8],
                      u.get("versions", {}).get("torch"), u.get("versions", {}).get("transformers")))
        u = units[arm]
        sha_ok = sum(1 for s in u if s in ex and u[s]["input_sha256"] == ex[s]["input_sha256"])
        out[arm] = dict(n_json=len(files), n_passed=passed, n_failed_files=len(failed),
                        n_input_sha_match_e2e_r2=sha_ok, seq_ids_equal_e2e_r2=bool(set(u) == set(ex)),
                        provenance=sorted(list(map(list, prov))),
                        ok=bool(len(files) == 200 and passed == 200 and not failed and sha_ok == 200))
    return out


def ep_both(a, b, e4):
    return dict(E4=P.endpoint(a, b, e4), E5=P.endpoint(a, b, ALL5))


def pair_desc(a, b, la, lb):
    p = T.pair(a, b, la, lb)
    keep = {k: p[k] for k in ("same_gen_text", "same_gen_text_count", "same_gen_text_per_task", "n",
                              "cost_frac_a", "cost_frac_b", "gate_sha8_a", "gate_sha8_b", "rel_q")}
    keep["s08_total"] = p["total"]
    keep["s08_per_task"] = p["per_task"]
    if keep["rel_q"] is not None:
        ids = sorted(a)
        keep["rel_q_per_input"] = dict(a_lower=sum(a[s]["rel_q"] < b[s]["rel_q"] for s in ids),
                                       a_higher=sum(a[s]["rel_q"] > b[s]["rel_q"] for s in ids), n=len(ids))
    return keep


def summarize_arm(u, ex):
    rows = {s: dict(workload=r["workload"], score=r["score"], cost_frac=r["cost_frac"] or 0.0,
                    fallback_frac=0.0, rel_q=r["rel_q"]) for s, r in u.items()}
    sm = S.summarize(rows)
    sm.pop("fallback_frac", None)
    sm.pop("rel_all", None)
    pb = S.paired_bootstrap({s: dict(workload=r["workload"], score=r["score"]) for s, r in u.items()},
                            {s: dict(workload=r["workload"], score=r["score"]) for s, r in ex.items()})
    sm["vs_exact_E5"] = pb
    return sm


def analyse(new_root, ref_root, with_s34=False):
    stats, judg_in, valid, summ = {}, {"E4": {}, "E5": {}}, {}, {}
    same_m_in = {"E4": {}, "E5": {}}
    inter_in = {"E4": {}, "E5": {}}
    trigger = {}
    for run in RUNS:
        units, src = load_all(new_root, ref_root, run, with_s34)
        e4 = P.PRIMARY_TASKS_DEV[run]
        valid[run] = validate(new_root, ref_root, units, run)
        ex, m4, m1 = units["exact"], units["fixed_mean_1/4@a4"], units["fixed_mean_1/4"]
        R = dict(sources=src, E4_tasks=e4, E5_tasks=ALL5, comparisons={}, contrasts={})
        C = R["comparisons"]

        def add(name, a_arm, b_arm, role):
            if a_arm in units and b_arm in units:
                C[name] = dict(a=a_arm, b=b_arm, role=role, **ep_both(units[a_arm], units[b_arm], e4),
                               desc=pair_desc(units[a_arm], units[b_arm], a_arm, b_arm))

        add("primary_same_mac_a4", "fixed_mean_1/4@a4", "fixed_drop_71/256@a4", "primary (17a 5.1)")
        add("same_m_a4", "fixed_mean_1/4@a4", "fixed_drop_1/4@a4", "secondary (17a 5.1)")
        add("same_keypair_a4", "fixed_mean_1/4@a4", "fixed_drop_17/64@a4", "descriptive (P1 conditional arm 2')")
        add("same_m_a1", "fixed_mean_1/4", "fixed_drop_1/4", "descriptive (arm 3)")
        add("same_mac_a1", "fixed_mean_1/4", "fixed_drop_71/256", "descriptive (arm 4)")
        add("same_m_a4_1_8", "fixed_mean_1/8@a4", "fixed_drop_1/8@a4", "descriptive (existing e2e_r2 pair)")
        add("centred_minus_drop_a4", S34_ARM, "fixed_drop_1/4@a4", "descriptive (S34 arm, third remainder level)")
        add("drop_1_4_a4_vs_71_256_a4", "fixed_drop_71/256@a4", "fixed_drop_1/4@a4", "descriptive (more exact keys)")
        for arm in NEW_ARMS + [S34_ARM, "fixed_mean_1/4@a4", "fixed_mean_1/4", "fixed_drop_1/8@a4",
                               "fixed_mean_1/8@a4"]:
            add(f"{arm}__minus_exact", arm, "exact", "descriptive (arm - exact)")
        if all(a in units for a in ("fixed_drop_1/4@a4", "fixed_drop_1/4")):
            arms = {"mean_a4": m4, "mean_a1": m1, "drop_a4": units["fixed_drop_1/4@a4"],
                    "drop_a1": units["fixed_drop_1/4"]}
            w = {"mean_a4": 1, "mean_a1": -1, "drop_a4": -1, "drop_a1": 1}
            R["contrasts"]["interaction_same_m"] = dict(
                definition="(a4 - a1) x (mean - drop) at m = N/4 = mean@a4 - mean@a1 - drop@a4 + drop@a1",
                E4=K.contrast(arms, w, e4), E5=K.contrast(arms, w, None))
            inter_in["E4"][MODEL[run]] = R["contrasts"]["interaction_same_m"]["E4"]["endpoint"]
            inter_in["E5"][MODEL[run]] = R["contrasts"]["interaction_same_m"]["E5"]["endpoint"]
        if all(a in units for a in ("fixed_drop_71/256@a4", "fixed_drop_71/256")):
            arms = {"mean_a4": m4, "mean_a1": m1, "drop_a4": units["fixed_drop_71/256@a4"],
                    "drop_a1": units["fixed_drop_71/256"]}
            w = {"mean_a4": 1, "mean_a1": -1, "drop_a4": -1, "drop_a1": 1}
            R["contrasts"]["interaction_same_mac"] = dict(
                definition="(a4 - a1) x (mean - drop) at equal MAC = mean@a4 - mean@a1 - drop71/256@a4 + drop71/256@a1",
                E4=K.contrast(arms, w, e4), E5=K.contrast(arms, w, None))
        for ep in ("E4", "E5"):
            if "primary_same_mac_a4" in C:
                judg_in[ep][MODEL[run]] = C["primary_same_mac_a4"][ep]
            if "same_m_a4" in C:
                same_m_in[ep][MODEL[run]] = C["same_m_a4"][ep]
        if "primary_same_mac_a4" in C and "same_m_a4" in C:
            s1 = C["same_m_a4"]["E4"]["excludes_zero"]
            s2 = C["primary_same_mac_a4"]["E4"]["excludes_zero"]
            trigger[MODEL[run]] = dict(same_m_E4=s1, same_mac_E4=s2, differ=bool(s1 != s2))
        summ[run] = {arm: summarize_arm(units[arm], ex) for arm in units}
        stats[run] = R
    judgment = {}
    for ep in ("E4", "E5"):
        if judg_in[ep] and len(judg_in[ep]) == len(RUNS) and len(same_m_in[ep]) == len(RUNS):
            judgment[ep] = P.s32_judgment(judg_in[ep], same_m_in[ep], inter_in[ep] or None)
    trig = dict(per_model=trigger, run_2prime=bool(any(v["differ"] for v in trigger.values())),
                rule="(2') fixed_drop_17/64@a4 runs only if the E4 judgment categories of (1) same m and "
                     "(2) same MAC differ on either model (17a 5.1)")
    return stats, dict(judgment=judgment, trigger_2prime=trig,
                       paper_uses="E4 (17a 5.1: if E5 differs in category, App F reports E5 as well)"), valid, summ


def f3(x):
    return ("+" if x >= 0 else "−") + f"{abs(x):.3f}".lstrip("0") if abs(x) < 1 else f"{x:+.3f}"


def ci(e):
    return f"{f3(e['diff'])} [{f3(e['ci95'][0])}, {f3(e['ci95'][1])}]"


def render(stats, judg, valid, summ):
    L = ["# S32 comparison table (generated by code/round1/S32/s32_analysis.py)", "",
         "Differences on the 0-1 score scale (x100 = points). E4 = {fwe, lb_2wikimqa, lb_hotpotqa, niah} "
         "(registered primary endpoint, VT floor task removed); E5 = all five tasks. Interval: two-sided 95% "
         "stratified paired bootstrap (seed 20260726, B = 2000); lb97.5 = one-sided 97.5% lower bound. "
         "same gen = identical generated text (descriptive). rel_q = paired difference of rel_question_mean.", ""]
    L += ["| model | comparison | role | E4 diff [95% CI] | E4 lb97.5 | E5 diff [95% CI] | same gen | rel_q a | rel_q b | rel_q diff [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for run in RUNS:
        for name, c in stats[run]["comparisons"].items():
            d = c["desc"]
            rq = d["rel_q"]
            rqs = (f"{rq['a_mean']:.4f} | {rq['b_mean']:.4f} | {rq['diff']:+.4f} [{rq['lo']:+.4f}, {rq['hi']:+.4f}]"
                   if rq else "– | – | –")
            L.append(f"| {MODEL[run]} | {c['a']} − {c['b']} | {c['role']} | {ci(c['E4'])} | {f3(c['E4']['lb97_5'])} | "
                     f"{ci(c['E5'])} | {d['same_gen_text_count']}/{d['n']} | {rqs} |")
        for name, c in stats[run]["contrasts"].items():
            L.append(f"| {MODEL[run]} | {name}: {c['definition']} | descriptive contrast | {ci(c['E4']['endpoint'])} | "
                     f"{f3(c['E4']['endpoint']['lb97_5'])} | {ci(c['E5']['endpoint'])} | – | – | – | "
                     + (f"{c['E4']['rel_q']['diff']:+.4f} [{c['E4']['rel_q']['lo']:+.4f}, {c['E4']['rel_q']['hi']:+.4f}]"
                        if c['E4']['rel_q'] else "–") + " |")
    L += ["", "## Per-task (E5 tasks) for the main comparisons", "",
          "| model | comparison | " + " | ".join(ALL5) + " |", "|---|---|" + "---|" * len(ALL5)]
    for run in RUNS:
        for name in ("primary_same_mac_a4", "same_m_a4", "same_m_a1", "same_m_a4_1_8", "same_keypair_a4", "same_mac_a1"):
            c = stats[run]["comparisons"].get(name)
            if not c:
                continue
            cells = []
            for t in ALL5:
                pt = c["E5"]["per_task"][t]
                cells.append(f"{f3(pt['diff'])} [{f3(pt['ci95'][0])}, {f3(pt['ci95'][1])}]")
            L.append(f"| {MODEL[run]} | {c['a']} − {c['b']} | " + " | ".join(cells) + " |")
    L += ["", "## Per-arm summary (task scores; total = equal-weight mean of 5 tasks; vs exact E5)", "",
          "| model | arm | n | " + " | ".join(ALL5) + " | total | cost_frac | rel_q | arm − exact [95% CI] |",
          "|---|---|---|" + "---|" * len(ALL5) + "---|---|---|---|"]
    for run in RUNS:
        for arm, sm in summ[run].items():
            v = sm["vs_exact_E5"]
            L.append(f"| {MODEL[run]} | {arm} | {sm['n']} | " + " | ".join(f"{sm['per_task'][t]:.3f}" for t in ALL5)
                     + f" | {sm['total']:.4f} | {sm['cost_frac']:.4f} | "
                     + (f"{sm['rel_q']:.4f}" if sm["rel_q"] is not None else "–")
                     + f" | {f3(v['diff'])} [{f3(v['lo'])}, {f3(v['hi'])}] |")
    L += ["", "## Registered judgment (prereg_analysis.s32_judgment)", "", "```json",
          json.dumps(judg, indent=1), "```", "", "## Validation", "", "```json", json.dumps(valid, indent=1), "```", ""]
    return "\n".join(L)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=float)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-root", default=os.path.join(REPO, "results", "e2e_r3"))
    ap.add_argument("--ref-root", default=os.path.join(REPO, "results", "e2e_r2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-cost", action="store_true")
    ap.add_argument("--with-s34", action="store_true",
                    help="also load the S34 arm fixed_mean_1/4_ctr@a4 from --new-root (third remainder level, "
                         "descriptive; for S34's merged table, written to its own --out)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stats, judg, valid, summ = analyse(a.new_root, a.ref_root, a.with_s34)
    if not a.skip_cost:
        valid["cost_check"] = CC.units(a.new_root, os.path.join(a.out, "cost_check.json"))
    dump(stats, os.path.join(a.out, "s32_stats.json"))
    dump(judg, os.path.join(a.out, "judgment.json"))
    dump(valid, os.path.join(a.out, "validation.json"))
    dump(summ, os.path.join(a.out, "summary.json"))
    rq = {run: {f"{c['a']} vs {c['b']}": dict(mean_lower=c["desc"]["rel_q_per_input"]["a_lower"],
                                              mean_higher=c["desc"]["rel_q_per_input"]["a_higher"],
                                              n=c["desc"]["rel_q_per_input"]["n"])
                for c in stats[run]["comparisons"].values()
                if c["a"].startswith("fixed_mean") and c["b"].startswith("fixed_drop") and "rel_q_per_input" in c["desc"]}
          for run in RUNS}
    dump(rq, os.path.join(a.out, "relq_per_input.json"))
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(render(stats, judg, valid, summ))
    print(json.dumps(judg, indent=1))
    print(json.dumps({r: {k: v["ok"] for k, v in valid[r].items()} for r in RUNS}, indent=1))


if __name__ == "__main__":
    main()
