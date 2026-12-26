"""S03: consistency checks for the disclosure decision (decisions_round1.md section 2).

Read-only. Verifies that

  1. the input files recorded in results/round1/S03/decisions_S03.json (two e2e_r2 summary.json,
     b4_test/aggregate.json, anchor_gate.py, research note 15, holdout_negative_results.md) and the
     generator script still have the recorded sha256;
  2. docs/planning/decisions_round1.md section 2 exists, is dated 2026-09-25, carries the delegation
     note, and section 0 row #4 is marked decided;
  3. every number quoted in section 2 (the 2.1 arm table, sentences A1-A4, F1, F3, F4, the 2.4
     holdout #7 table and sentence, the 2.6 ledger) equals the value in
     results/round1/S03/s03_numbers.json rounded to the quoted precision, i.e. the prose is derived
     from the archived numbers and not from the plan's preview values;
  4. the four wording requirements of the S03 acceptance criteria are present in the candidate
     sentences (same m with different cost; dense windows meet the target by construction; the
     margin is in-sample; the error is the window-mean caliber) and no English candidate sentence
     quotes the retracted context/b3 figures (97%/94%) or the all-window attainment (.967/.943);
  5. the preregistration verdicts (P1-P4) in section 2.5 agree with section D of the numbers file;
  6. if results/round1/S08/remainder_vs_drop.json exists (S08's authoritative paired intervals),
     the six same-m pairs in section B agree with it to 1e-9.

Usage: python3 check_decisions_numbers.py --repo REPO [--numbers JSON] [--report OUT.json]
Exit 0 iff every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def t3(x):
    """.414 style (3 decimals, no leading zero, no sign)."""
    s = f"{abs(x):.3f}"
    return s[1:] if s.startswith("0") else s


def s3(x):
    """+.007 / -.062 style (signed, 3 decimals, no leading zero)."""
    return ("+" if x >= 0 else "-") + t3(x)


def ci3(d, lo, hi):
    return f"{s3(d)} [{s3(lo)}, {s3(hi)}]"


def pct0(x):
    return f"{round(x * 100):d}%"


def pct1(x):
    return f"{x * 100:.1f}%"


def normalize(text):
    """Make LaTeX/markdown numerals comparable: unicode minus -> '-', drop '$', '\\%' -> '%'."""
    return (text.replace("−", "-").replace("$", "").replace("\\%", "%")
            .replace(" ", " "))


class Checker:
    def __init__(self):
        self.rows = []
        self.ok = True

    def check(self, name, cond, detail=""):
        self.rows.append({"check": name, "pass": bool(cond), "detail": detail})
        if not cond:
            self.ok = False
        print(f"S03: {'OK  ' if cond else 'FAIL'} {name}" + (f" ({detail})" if detail and not cond else ""))

    def contains(self, name, haystack, needle):
        self.check(name, needle in haystack, f"expected substring not found: {needle!r}")


def section(text, start_pat, end_pat):
    m = re.search(start_pat, text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    e = re.search(end_pat, rest, re.M)
    return rest[: e.start()] if e else rest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--numbers", default=None, help="s03_numbers.json (default: results/round1/S03/)")
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    repo = os.path.abspath(args.repo)
    C = Checker()

    dec_path = os.path.join(repo, "docs", "planning", "decisions_round1.md")
    meta_path = os.path.join(repo, "results", "round1", "S03", "decisions_S03.json")
    num_path = args.numbers or os.path.join(repo, "results", "round1", "S03", "s03_numbers.json")
    for p in (dec_path, meta_path, num_path):
        if not os.path.exists(p):
            print(f"S03: FAIL missing {os.path.relpath(p, repo)}")
            return 1
    meta = json.load(open(meta_path, encoding="utf-8"))
    J = json.load(open(num_path, encoding="utf-8"))
    dec = open(dec_path, encoding="utf-8").read()

    # 1. inputs unchanged -------------------------------------------------------------------------
    for rel, h in meta["inputs_sha256"].items():
        p = os.path.join(repo, rel)
        C.check(f"input unchanged: {rel}", os.path.exists(p) and sha256(p) == h, "sha256 differs from decisions_S03.json")
    gen = os.path.join(repo, "code", "round1", "S03", "s03_disclosure_numbers.py")
    C.check("generator unchanged (sha256 in decisions_S03.json)", sha256(gen) == meta["generator_sha256"])
    C.check("numbers file was produced by the recorded generator", J.get("generator_sha256") == meta["generator_sha256"])

    # 2. section 2 present, dated, delegated; section 0 row #4 decided ----------------------------
    sec2_raw = section(dec, r"^## 第 2 节 ", r"^## 第 3 节 ")
    C.check("section 2 exists", bool(sec2_raw.strip()))
    C.contains("section 2 dated 2026-09-25", sec2_raw, "日期：2026-09-25")
    C.contains("section 2 carries the delegation note", sec2_raw, "confirmed by the author delegation of 2026-09-25")
    sec0 = section(dec, r"^## 第 0 节 ", r"^## 第 1 节 ")
    row4 = [ln for ln in sec0.splitlines() if ln.startswith("| 4 |")]
    C.check("section 0 row #4 marked decided by S03", bool(row4) and "已定" in row4[0] and "S03" in row4[0])
    sec2 = normalize(sec2_raw)

    # helpers over the numbers file ----------------------------------------------------------------
    def arm(model, name):
        for a in J["A_e2e_r2_arms"][model]["arms"]:
            if a["arm"] == name:
                return a
        raise KeyError(name)

    def r1arm(model, name):
        for a in J["G_round1_all_arms"][model]:
            if a["arm"] == name:
                return a
        raise KeyError(name)

    B = J["B_remainder_vs_drop"]
    F = J["F_supporting_pairs"]
    E = J["E_holdout7_budget_rule"]
    D = J["D_predictions"]
    for model in ("llama", "qwen"):
        C.check(f"section A identical to summary.json ({model})",
                all(J["A_e2e_r2_arms"][model]["identical_to_summary_json"].values()))
        C.check(f"holdout #7 recomputation matches aggregate.json ({model})", E[model]["matches_aggregate_json"])

    # 3a. the 2.1 arm table -------------------------------------------------------------------------
    table_rows = {}
    for ln in sec2.splitlines():
        m = re.match(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|", ln)
        if m:
            table_rows[m.group(1)] = (m.group(2), m.group(3))
    arms8 = ["exact", "fixed_mean_1/4（1 anchor）", "fixed_mean_1/4@a4", "fixed_mean_1/8@a4", "fixed_drop_1/8@a4",
             "fixed_mean_1/32@a4", "tail_mean_0.05@a4", "tail_mean_0.1@a4"]
    for label in arms8:
        name = "fixed_mean_1/4" if label.startswith("fixed_mean_1/4（") else label
        C.check(f"2.1 table lists arm {name}", label in table_rows, "row missing")
        if label not in table_rows:
            continue
        for mi, model in enumerate(("llama", "qwen")):
            a = arm(model, name)
            cell = table_rows[label][mi]
            if name == "exact":
                exp = f"{t3(a['total'])} / 1.00"
            else:
                exp = f"{t3(a['total'])} / {t3(a['cost_frac'])} / {ci3(a['diff'], a['lo'], a['hi'])}"
                if name.startswith("tail"):
                    exp += f"；回退 {t3(J['C_tail_mass'][f'{model}.{name}']['fallback_frac_all_blocks'])}"
            C.check(f"2.1 row {name} ({model}) = {exp}", cell.strip() == exp, f"cell is {cell.strip()!r}")

    # 3b. sentences A1, A2, A4 ----------------------------------------------------------------------
    l8, q8 = arm("llama", "fixed_mean_1/8@a4"), arm("qwen", "fixed_mean_1/8@a4")
    l32, q32 = arm("llama", "fixed_mean_1/32@a4"), arm("qwen", "fixed_mean_1/32@a4")
    ld, qd = arm("llama", "fixed_drop_1/8@a4"), arm("qwen", "fixed_drop_1/8@a4")
    C.contains("A1 totals at N/8", sec2,
               f"lowers the total score to {t3(l8['total'])} on Llama-3.2-3B and {t3(q8['total'])} on Qwen3-8B-Base")
    C.contains("A1 paired differences vs exact at N/8", sec2,
               f"{ci3(l8['diff'], l8['lo'], l8['hi'])} and {ci3(q8['diff'], q8['lo'], q8['hi'])} against exact attention")
    C.contains("A1 costs at N/8", sec2, f"key-pair cost {t3(l8['cost_frac'])} and {t3(q8['cost_frac'])}")
    C.check("A1 N/32 costs round to the same value on both models", t3(l32["cost_frac"]) == t3(q32["cost_frac"]))
    C.contains("A1 N/32 clause", sec2,
               f"m = N/32 lowers it to {t3(l32['total'])} and {t3(q32['total'])} at cost {t3(l32['cost_frac'])}")
    bl, bq = B["r2.llama.mean-drop@1/8a4"], B["r2.qwen.mean-drop@1/8a4"]
    C.check("A2 drop costs round to the same value on both models", t3(ld["cost_frac"]) == t3(qd["cost_frac"]))
    C.contains("A2 drop totals vs remainder totals", sec2,
               f"It scores {t3(ld['total'])} and {t3(qd['total'])}, against {t3(l8['total'])} and {t3(q8['total'])} with the zero-order remainder")
    C.contains("A2 paired mean-drop intervals (S08 caliber)", sec2,
               f"a paired difference of {ci3(bl['diff'], bl['lo'], bl['hi'])} on Llama-3.2-3B and {ci3(bq['diff'], bq['lo'], bq['hi'])} on Qwen3-8B-Base")
    C.contains("A2 same m, different cost", sec2,
               f"at key-pair cost {t3(ld['cost_frac'])} against {t3(l8['cost_frac'])} and {t3(q8['cost_frac'])}")
    C.contains("A2 question-row error", sec2,
               f"lowers the question-row error from {t3(ld['rel_q'])} to {t3(l8['rel_q'])} and from {t3(qd['rel_q'])} to {t3(q8['rel_q'])}")
    C.check("A2 remainder lowers rel_q on every input (claimed as optional fact)",
            bl.get("rel_q_share_inputs_a_lower") == 1.0 and bq.get("rel_q_share_inputs_a_lower") == 1.0)
    C.contains("A4 conclusion clause (points)", sec2,
               f"the loss grows to {abs(l8['diff']) * 100:.1f} and {abs(q8['diff']) * 100:.1f} points")
    C.contains("A3 N/8 totals in points", sec2,
               f"at N/8 the total falls {abs(l8['diff']) * 100:.1f} and {abs(q8['diff']) * 100:.1f} points below exact attention")
    q4 = D["P2.qwen.fixed_mean_1/4@a4"]["per_task_gap"]
    C.contains("A3 Qwen N/4 NIAH and HotpotQA gaps", sec2,
               f"NIAH falls {abs(q4['niah']) * 100:.0f} points and HotpotQA {abs(q4['lb_hotpotqa']) * 100:.1f} points")

    # 3c. F1 (tail-mass arms) --------------------------------------------------------------------
    lt5, qt5 = arm("llama", "tail_mean_0.05@a4"), arm("qwen", "tail_mean_0.05@a4")
    lt1, qt1 = arm("llama", "tail_mean_0.1@a4"), arm("qwen", "tail_mean_0.1@a4")
    fl, fq = F["llama.tail_mean_0.05@a4-fixed_mean_1/4@a4"], F["qwen.tail_mean_0.05@a4-fixed_mean_1/4@a4"]
    C.contains("F1 tau=.05 totals and costs", sec2,
               f"it scores {t3(lt5['total'])} and {t3(qt5['total'])} at cost {t3(lt5['cost_frac'])} and {t3(qt5['cost_frac'])}")
    C.contains("F1 tau=.05 paired difference vs N/4", sec2,
               f"{ci3(fl['diff'], fl['lo'], fl['hi'])} and {ci3(fq['diff'], fq['lo'], fq['hi'])} against m = N/4")
    C.contains("F1 tau=.05 dense share (all blocks, summary.json caliber)", sec2,
               f"with {pct0(lt5['fallback_frac'])} and {pct0(qt5['fallback_frac'])} of all blocks computed densely")
    C.contains("F1 tau=.1 totals and costs", sec2,
               f"it scores {t3(lt1['total'])} and {t3(qt1['total'])} at cost {t3(lt1['cost_frac'])} and {t3(qt1['cost_frac'])}")
    C.check("F1 wording: Llama tau=.05 interval contains 0, so 'scored lower' not 'did worse'",
            fl["lo"] < 0 < fl["hi"] and "scored lower" in sec2 and "did worse at higher cost" not in "".join(re.findall(r"`([^`]*)`", sec2)))

    # 3d. F3 (round-1 same-m pairs) and F4 (round-1 other arms) ----------------------------------
    r = {k: B[k] for k in ("r1.llama.mean-drop@1/128", "r1.llama.mean-drop@1/32", "r1.qwen.mean-drop@1/128", "r1.qwen.mean-drop@1/32")}
    a, b, c, d = (r["r1.llama.mean-drop@1/128"], r["r1.llama.mean-drop@1/32"], r["r1.qwen.mean-drop@1/128"], r["r1.qwen.mean-drop@1/32"])
    C.contains("F3 Llama intervals", sec2,
               f"changes the total score by {ci3(a['diff'], a['lo'], a['hi'])} at m = N/128 and {ci3(b['diff'], b['lo'], b['hi'])} at m = N/32 on Llama-3.2-3B")
    C.contains("F3 Qwen intervals", sec2,
               f"and by {ci3(c['diff'], c['lo'], c['hi'])} and {ci3(d['diff'], d['lo'], d['hi'])} on Qwen3-8B-Base")
    C.check("F3 round-1 costs round to the same value on both models",
            t3(a["cost_a"]) == t3(c["cost_a"]) and t3(b["cost_a"]) == t3(d["cost_a"]) and t3(a["cost_b"]) == t3(c["cost_b"]) and t3(b["cost_b"]) == t3(d["cost_b"]))
    C.contains("F3 round-1 costs", sec2,
               f"at key-pair cost {t3(a['cost_a'])} and {t3(b['cost_a'])} against {t3(a['cost_b'])} and {t3(b['cost_b'])} for dropping")
    C.check("F3 preview-rounding correction recorded (+.001, +.118)", s3(a["lo"]) == "+.001" and s3(b["diff"]) == "+.118"
            and "+.001" in sec2 and "+.118" in sec2)
    worst = max(x["diff"] for m in ("llama", "qwen") for x in J["G_round1_all_arms"][m]
                if x["arm"] in ("fixed_mean_1/128", "fixed_drop_1/128", "fixed_mean_1/32", "fixed_drop_1/32"))
    C.check("F3 'more than 23 points below exact' holds for the four same-m arms", worst < -0.23, f"max diff {worst:.4f}")
    xr = B["cross_run_exact.llama"]
    C.check("F3 cross-run exact: Llama 2 generations differ, 1 score differs; Qwen none",
            xr["gen_text_differs"] == 2 and xr["score_differs"] == 1 and B["cross_run_exact.qwen"]["gen_text_differs"] == 0
            and "two of the 200 Llama-3.2-3B generations" in sec2)
    pl, pq = r1arm("llama", "pred_eps0.01"), r1arm("qwen", "pred_eps0.01")
    xl, xq = r1arm("llama", "exact"), r1arm("qwen", "exact")
    C.contains("F4 predictor eps=1% scores vs round-1 exact", sec2,
               f"scored {t3(pl['total'])} and {t3(pq['total'])} against {t3(xl['total'])} and {t3(xq['total'])}")
    C.contains("F4 predictor eps=1% dense share and cost", sec2,
               f"computed {pct0(pl['fallback_frac'])} and {pct0(pq['fallback_frac'])} of the blocks densely, at cost {t3(pl['cost_frac'])} and {t3(pq['cost_frac'])}")
    others = max(x["diff"] for m in ("llama", "qwen") for x in J["G_round1_all_arms"][m] if x["arm"] not in ("exact", "pred_eps0.01"))
    C.check("F4 'at least 15 points below exact' holds for every other round-1 arm", others <= -0.15, f"max diff {others:.4f}")

    # 3e. holdout #7 (2.4) --------------------------------------------------------------------------
    el, eq = E["llama"], E["qwen"]
    e3l, e3q, e1l, e1q = el["eps0.03"], eq["eps0.03"], el["eps0.01"], eq["eps0.01"]
    C.contains("2.4 dense share at 3%", sec2, f"{pct0(e3l['dense_share'])} and {pct0(e3q['dense_share'])} of the test windows fall back to dense attention")
    C.contains("2.4 non-dense attainment at 3% (not the all-window .967/.943)", sec2,
               f"{pct1(e3l['attain_nondense'])} and {pct1(e3q['attain_nondense'])} of the other windows meet the target")
    C.contains("2.4 mean exact fraction (dense counted as 1)", sec2,
               f"keeps on average {t3(e3l['mean_frac_all'])} and {t3(e3q['mean_frac_all'])} of the history exactly")
    C.contains("2.4 hindsight oracle fraction", sec2, f"against {t3(e3l['oracle_mean_frac'])} and {t3(e3q['oracle_mean_frac'])} for the smallest budget")
    C.contains("2.4 hindsight oracle's own dense share", sec2,
               f"dense attention for {pct1(e3l['oracle_dense_share'])} and {pct1(e3q['oracle_dense_share'])} of the windows")
    C.contains("2.4 dense share at 1%", sec2, f"{pct0(e1l['dense_share'])} and {pct0(e1q['dense_share'])} of the windows fall back to dense attention")
    ratio = (e3l["mean_frac_all"] / e3l["oracle_mean_frac"], e3q["mean_frac_all"] / e3q["oracle_mean_frac"])
    C.check("2.4 'more than twice as conservative' holds", min(ratio) > 2, f"ratios {ratio[0]:.2f}/{ratio[1]:.2f}")
    C.contains("2.4 table margin values", sec2, f"| {el['margin_q90_in_sample']:.3f} | {eq['margin_q90_in_sample']:.3f} |")
    C.contains("2.4 table non-dense exact fraction", sec2, f"| {t3(e3l['mean_frac_nondense'])} | {t3(e3q['mean_frac_nondense'])} |")

    # 4. wording requirements and forbidden figures (English candidate sentences only) ------------
    sentences = "\n".join(re.findall(r"`([^`]*)`", sec2))
    C.contains("wording: dense windows meet the target by construction", sentences, "meets the target by construction")
    C.contains("wording: margin is in-sample", sentences, "in-sample fit residuals")
    C.contains("wording: window-mean error caliber", sentences, "window-mean L2/Vmax")
    C.contains("wording: same m, different cost (A2)", sentences, f"at key-pair cost {t3(ld['cost_frac'])} against {t3(l8['cost_frac'])} and {t3(q8['cost_frac'])}")
    C.contains("wording: not proposed as a deployment rule", sentences, "we do not propose it as a deployment rule")
    for bad in ("97%", "94%", ".967", ".943", "97 %", "94 %"):
        C.check(f"no candidate sentence quotes {bad!r} (context/b3 or all-window attainment)", bad not in sentences)
    C.check("no candidate sentence quotes the unarchived 63% smoke-test share", "63%" not in sentences)
    C.check("no candidate sentence calls the drop arm a QuoKA-style selector", "QuoKA" not in sentences)

    # 5. preregistration verdicts vs section D ----------------------------------------------------
    sec25 = section(sec2_raw, r"^### 2\.5 ", r"^### 2\.6 ")
    p_rows = {m.group(1): m.group(0) for m in re.finditer(r"^\| (P[1-4]) \|.*$", sec25, re.M)}
    C.check("2.5 lists P1-P4", set(p_rows) == {"P1", "P2", "P3", "P4"})
    p1 = D["P1.llama"]["rel_q_4anchor_1_4"] < D["P1.llama"]["rel_q_1anchor_1_4"] / 2 and D["P1.qwen"]["rel_q_4anchor_1_4"] < D["P1.qwen"]["rel_q_1anchor_1_4"] / 2
    C.check("P1 verdict 成立 consistent with D (ratio > 2 on both models)", p1 and "成立" in p_rows.get("P1", "") and "不成立" not in p_rows.get("P1", ""))
    p2 = (D["P2.llama.fixed_mean_1/4@a4"]["tasks_beyond_3pts"] == [] and D["P2.qwen.fixed_mean_1/4@a4"]["tasks_beyond_3pts"] != []
          and D["P2.llama.fixed_mean_1/8@a4"]["tasks_beyond_3pts"] != [] and D["P2.qwen.fixed_mean_1/8@a4"]["tasks_beyond_3pts"] != [])
    C.check("P2 verdict '只在 Llama N/4 成立' consistent with D", p2 and "只在 Llama" in p_rows.get("P2", ""))
    p3 = (not D["P3.llama"]["fwe_better"]) and (not D["P3.qwen"]["fwe_better"])
    C.check("P3 verdict 不成立 consistent with D (FWE lower with remainder on both models)", p3 and "不成立" in p_rows.get("P3", ""))
    p4 = (not D["P4.llama"]["within_3pts"]) and (not D["P4.qwen"]["within_3pts"]) and (not D["P4.llama"]["cost_le_oracle"])
    C.check("P4 verdict 未检验 consistent with D (tau=.02 not run; tau=.05 fails both parts)", p4 and "未检验" in p_rows.get("P4", ""))

    # 6. S08 authoritative intervals ----------------------------------------------------------------
    s08_path = os.path.join(repo, "results", "round1", "S08", "remainder_vs_drop.json")
    if os.path.exists(s08_path):
        s08 = json.load(open(s08_path, encoding="utf-8"))
        keymap = {("e2e_r2", "fd_llama3b_16k", "fixed_mean_1/8@a4"): "r2.llama.mean-drop@1/8a4",
                  ("e2e_r2", "fd_qwen8b_16k", "fixed_mean_1/8@a4"): "r2.qwen.mean-drop@1/8a4",
                  ("e2e_round1", "fd_llama3b_16k", "fixed_mean_1/128"): "r1.llama.mean-drop@1/128",
                  ("e2e_round1", "fd_qwen8b_16k", "fixed_mean_1/128"): "r1.qwen.mean-drop@1/128",
                  ("e2e_round1", "fd_llama3b_16k", "fixed_mean_1/32"): "r1.llama.mean-drop@1/32",
                  ("e2e_round1", "fd_qwen8b_16k", "fixed_mean_1/32"): "r1.qwen.mean-drop@1/32"}
        seen = 0
        for g in s08.get("groups", []):
            k = keymap.get((g.get("round"), g.get("run"), g.get("a")))
            if k is None or not str(g.get("b", "")).startswith("fixed_drop_"):
                continue
            seen += 1
            bb, tt = B[k], g["total"]
            dev = max(abs(bb["diff"] - tt["diff"]), abs(bb["lo"] - tt["lo"]), abs(bb["hi"] - tt["hi"]),
                      abs(bb["lower95_one_sided"] - tt["lb_one_sided_95"]), abs(bb["cost_a"] - g["cost_frac_a"]),
                      abs(bb["cost_b"] - g["cost_frac_b"]), abs(bb["identical_gen_text_share"] - g["same_gen_text"]))
            C.check(f"S08 authoritative pair agrees: {k}", dev < 1e-9, f"max deviation {dev:.2e}")
        C.check("S08 remainder_vs_drop.json covers all six same-m pairs", seen == 6, f"{seen} matched")
        xs = s08.get("exact_cross_round", {})
        C.check("S08 cross-run exact agrees (Llama 2/1, Qwen 0/0)",
                xs.get("fd_llama3b_16k", {}).get("gen_text_differs") == 2 and xs.get("fd_llama3b_16k", {}).get("score_differs") == 1
                and xs.get("fd_qwen8b_16k", {}).get("gen_text_differs") == 0)
    else:
        C.rows.append({"check": "S08 remainder_vs_drop.json", "pass": True, "detail": "not present; skipped"})
        print("S03: SKIP S08 remainder_vs_drop.json not present (S08 not run yet); section B is the preview")

    n_pass = sum(r["pass"] for r in C.rows)
    print(f"S03: {n_pass}/{len(C.rows)} checks passed -> {'PASS' if C.ok else 'FAIL'}")
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({"pass": C.ok, "n_pass": n_pass, "n_checks": len(C.rows), "checks": C.rows}, f, ensure_ascii=False, indent=1)
    return 0 if C.ok else 1


if __name__ == "__main__":
    sys.exit(main())
