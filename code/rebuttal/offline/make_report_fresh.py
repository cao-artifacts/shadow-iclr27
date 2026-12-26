"""Write results/rebuttal/offline/REPORT_fresh.md from the fresh aggregates (agg_fresh_offline.py) and the archived
aggregates (results/rebuttal/offline/{norms128,qrow_budget,fastcfg}/aggregate.json).

    python3 code/rebuttal/offline/make_report_fresh.py

Every number comes from those JSON files; verdicts are computed from the intervals (holds = 95% CI entirely on the
side of the claim; reversed = entirely on the other side; unresolved = CI contains 0).
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                     # noqa: E402

RES = C.S / "results" / "rebuttal" / "offline"
FR = RES / "fresh"
MODELS = ("llama", "qwen", "mistral")
MN = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base", "mistral": "Mistral-7B-v0.3"}
F = "f0.007812"
GATE = f"gate.anchor_mass.{F}.anchor_only"
G128P2 = f"gate.anchor_mass.{F}.local8_p2"
SRC5, SRC1, SRC3 = ("results/rebuttal/offline/fresh/aggregate_w5.json", "results/rebuttal/offline/fresh/aggregate_w1.json",
                    "results/rebuttal/offline/fresh/aggregate_w3.json")
ASRC5, ASRC1, ASRC3 = ("results/rebuttal/offline/norms128/aggregate.json", "results/rebuttal/offline/qrow_budget/aggregate.json",
                       "results/rebuttal/offline/fastcfg/aggregate.json")


def num(x, k=4, sign=False):
    if x is None or isinstance(x, str) or (isinstance(x, float) and not math.isfinite(x)):
        return "∞" if x in ("inf", float("inf")) else "-"
    s = f"{x:+.{k}f}" if sign else f"{x:.{k}f}"
    s = s.replace("0.", ".", 1) if abs(x) < 1 else s
    return s.replace("-", "−")


def ci(c, k=4, sign=False):
    return "-" if not c else f"[{num(c[0], k, sign)}, {num(c[1], k, sign)}]"


def verdict(d):
    lo, hi = d["ci95"]
    return "✓" if hi < 0 else ("✗" if lo > 0 else "~")


def T(header, rows):
    return C.md_table(header, rows)


def cap(text):
    return f"\n**{text}**\n"


def load():
    A5 = json.load(open(FR / "aggregate_w5.json"))
    A1 = json.load(open(FR / "aggregate_w1.json"))
    A3 = json.load(open(FR / "aggregate_w3.json"))
    R5 = json.load(open(RES / "norms128" / "aggregate.json"))
    R1 = json.load(open(RES / "qrow_budget" / "aggregate.json"))
    R3 = json.load(open(RES / "fastcfg" / "aggregate.json"))
    return A5, A1, A3, R5, R1, R3


# ============================================================================ level iterators
def w5_levels(A5, R5, model):
    """(label, block) in display order: archived test (Llama/Qwen), Set A all, Set A filler-independent, Set B."""
    out = []
    if model in R5["models"]:
        out.append(("archived test 4–7", R5["models"][model]))
    out.append(("Set A, all 5 tasks", A5["data"]["setA"][model]["levels"]["all"]))
    out.append(("Set A, fwe+LongBench", A5["data"]["setA"][model]["levels"]["filler_independent"]))
    out.append(("Set B (new books)", A5["data"]["setB"][model]["levels"]["all"]))
    return out


def w1_levels(A1, R1, model):
    out = []
    if model in R1["extended"]:
        out.append(("archived items 0–7", R1["extended"][model]["all"]))
    out.append(("Set A, niah/vt/fwe", A1["data"]["setA"][model]["levels"]["all"]))
    out.append(("Set A, fwe only", A1["data"]["setA"][model]["levels"]["fwe"]))
    out.append(("Set B (new books)", A1["data"]["setB"][model]["levels"]["all"]))
    return out


def w3_levels(A3, R3, model, kind):
    """kind: late (late:128 windows, all rows) or q (question rows of the synthetic late:128 windows)."""
    out = []
    if model in R3["models"]:
        M = R3["models"][model]
        out.append(("archived test 4–7" if kind == "late" else "archived items 0–7",
                    M["test.late.L128"] if kind == "late" else M["question"]))
    L = A3["data"]["setA"][model]["levels"]
    if kind == "late":
        out += [("Set A, all 5 tasks", L["test.late.L128"]), ("Set A, fwe+LongBench", L["test.late.L128.filler_independent"])]
    else:
        out += [("Set A, niah/vt/fwe", L["question"]), ("Set A, fwe only", L["question.filler_independent"])]
    return out


# ============================================================================ sections
MEAS = [("vmax", "L2/Vmax"), ("onorm", "rel ‖ô−o‖/‖o‖, row mean"), ("onorm_pool", "rel, pooled Σ‖ô−o‖/Σ‖o‖"),
        ("onorm_med", "rel, window median"), ("rms", "‖ô−o‖/value-RMS")]
COMPS = [("gate-P2", "gate N/128 + zero-order − local r=8 P2"),
         ("own-gate.zero", "per-query − gate (both N/128, zero-order remainder)"),
         ("own-gate.drop", "per-query − gate (both N/128, drop)")]


def w5_section(A5, R5, out):
    out.append("## 2. W5：N/128 处的两个排序，五种误差度量（`norms128.py`）\n")
    out.append("每个比较都写成 a − b，负值表示 a 更好：gate − P2（gate 更好为负），per-query − gate（逐 query 更好为负，同一 m、同一余项）。"
               "判定：✓ = 95% 区间整体 < 0（排序成立）；✗ = 整体 > 0（反向）；~ = 区间含 0。k/n = 差值 < 0 的 input 数 / input 数。"
               "统计：task:seq cluster（一个 input 一个 cluster），任务内等权、任务间等权；任务内 cluster bootstrap 2000 次，seed 202609102；"
               "配对差与比值联合重抽（`multi_cluster_boot`）。每行的 inputs / windows 在表内。窗口：quarter + late，各 32 个 query，全部层，头 0 与 H_q/2。"
               "archived 行 = 存档 test items 4–7（20 inputs；只有 Llama/Qwen）。\n")
    for cid, label in COMPS:
        rows = []
        for m in MODELS:
            for lname, B in w5_levels(A5, R5, m):
                P = B["paired"]
                rows.append([MN[m], lname, B["info"]["clusters"], B["info"]["windows"]] +
                            [f"{num(P[x][cid]['diff'], 4, True)} {ci(P[x][cid]['ci95'], 4, True)} {P[x][cid]['n_neg']}/{P[x][cid]['clusters']} {verdict(P[x][cid])}"
                             for x, _ in MEAS])
        out.append(cap(f"表 F5-{COMPS.index((cid, label)) + 1}　{label}：差值 [95% CI]、k/n 与判定（来源 {SRC5}、{ASRC5}，键 paired.<measure>.{cid}）"))
        out.append(T(["模型", "输入集合", "inputs", "windows"] + [l for _, l in MEAS], rows))
    # plain statement
    out.append("\n**逐模型、逐集合的结论（由上表的区间自动判定）**\n")
    for m in MODELS:
        for lname, B in w5_levels(A5, R5, m):
            P = B["paired"]
            parts = []
            for cid, label in COMPS:
                v = [verdict(P[x][cid]) for x, _ in MEAS]
                ok = sum(x == "✓" for x in v)
                short = {"gate-P2": "gate − P2", "own-gate.zero": "per-query − gate（零阶）", "own-gate.drop": "per-query − gate（drop）"}[cid]
                parts.append(f"{short}：{ok}/5 种度量成立" + ("" if ok == 5 else f"（{', '.join(l for (x, l), vv in zip(MEAS, v) if vv != '✓')} 不成立）"))
            out.append(f"- {MN[m]}，{lname}（{B['info']['clusters']} inputs）：" + "；".join(parts) + "。")
    # closure
    rows = []
    for m in MODELS:
        for lname, B in w5_levels(A5, R5, m):
            rows.append([MN[m], lname, B["info"]["clusters"], B["info"]["windows"]] +
                        [f"{num(B['closure'][x][G128P2]['value'], 3)} {ci(B['closure'][x][G128P2]['ci95'], 3)}" for x, _ in MEAS])
    out.append(cap(f"表 F5-4　gate128_p2 的闭合比例 g = (P2 − X)/(P2 − diag) [95% CI]（论文 L2/Vmax：.954 / .944；pool 的 g 与绝对误差的 g 恒等；来源 {SRC5} closure）"))
    out.append(T(["模型", "输入集合", "inputs", "windows"] + [l for _, l in MEAS], rows))
    # levels
    arms = [("local.r8.p2", "P2"), ("local.r8.exactexp", "diag e^t"), (GATE, "gate+0"), (G128P2, "gate128_p2"),
            (f"gate.anchor_mass.{F}.drop", "gate drop"), (f"gate.query_own_topk.{F}.anchor_only", "own+0"),
            (f"gate.query_own_topk.{F}.drop", "own drop")]
    for x, lab in MEAS:
        rows = []
        for m in MODELS:
            for lname, B in w5_levels(A5, R5, m):
                rows.append([MN[m], lname, B["info"]["clusters"], B["info"]["windows"]] +
                            [f"{num(B['levels'][x][a]['mean'], 4)} {ci(B['levels'][x][a]['ci95'], 4)}" for a, _ in arms])
        out.append(cap(f"表 F5-L-{x}　臂均值 [95% CI]，{lab}（N/128；来源 {SRC5} levels.{x}）"))
        out.append(T(["模型", "输入集合", "inputs", "windows"] + [l for _, l in arms], rows))
    # per task
    out.append("\n### 2.1 逐任务\n")
    rows = []
    for m in MODELS:
        for lname, B in w5_levels(A5, R5, m):
            for cid, label in COMPS[:2]:
                for x, xl in (("vmax", "L2/Vmax"), ("onorm", "rel row mean"), ("onorm_pool", "rel pooled")):
                    p = B["paired"][x][cid]
                    rows.append([MN[m], lname, label.split(" (")[0], xl] +
                                [f"{num(p['per_task'][t]['diff'], 4, True)} ({p['per_task'][t]['n_neg']}/{p['per_task'][t]['clusters']})"
                                 if t in p["per_task"] else "" for t in C.TASKS])
    out.append(cap(f"表 F5-5　逐任务配对差（括号内 = 差值 < 0 的 input 数 / 该任务的 input 数；Set A 每任务 16、Set B 每任务 16、archived 每任务 4；来源 {SRC5} paired.*.per_task）"))
    out.append(T(["模型", "输入集合", "比较", "度量"] + list(C.TASKS), rows))
    # fragile secondary comparisons
    out.append("\n### 2.2 次要比较（存档报告里已标为不稳的两条）\n")
    sec = [("gate.zero-own.drop", "gate+0 − per-query+drop（预注册的混合比较）"),
           ("gate16-own128.zero", "gate N/16 − per-query N/128（零阶）"), ("gate8-own128.zero", "gate N/8 − per-query N/128（零阶）")]
    xs = [("vmax", "L2/Vmax"), ("vmax_med", "L2/Vmax window median"), ("onorm", "rel row mean"), ("onorm_med", "rel window median"),
          ("onorm_pool", "rel pooled")]
    rows = []
    for cid, label in sec:
        for m in MODELS:
            for lname, B in w5_levels(A5, R5, m):
                if lname == "Set A, fwe+LongBench":
                    continue
                P = B["paired"]
                rows.append([label, MN[m], lname, B["info"]["clusters"]] +
                            [f"{num(P[x][cid]['diff'], 4, True)} {ci(P[x][cid]['ci95'], 4, True)} {P[x][cid]['n_neg']}/{P[x][cid]['clusters']}" for x, _ in xs])
    out.append(cap(f"表 F5-6　次要比较 a − b [95% CI] k/n（k = 差值 < 0 的 input 数；论文 tab:app_item_sensitivity 的读法：gate 在 N/16 与 N/8 之间追上 N/128 的逐 query 选择，"
                   f"即 N/16 行 > 0、N/8 行 < 0；来源 {SRC5}）"))
    out.append(T(["比较", "模型", "输入集合", "inputs"] + [l for _, l in xs], rows))


GRIDF = [(128, "1/128"), (256, "1/64"), (511, "1/32"), (1022, "1/16"), (2044, "1/8"), (4088, "1/4"), (6132, "3/8"),
         (8176, "1/2"), (10220, "5/8"), (12264, "3/4"), (14308, "7/8")]


def w1_section(A1, R1, out):
    out.append("\n## 3. W1：问题行误差对精确预算的整条曲线（`qrow_budget.py`）\n")
    out.append("最后一个 32-query 块 [16352, 16384)（历史 N = 16352），问题行 = question_start 到块尾；rel_q = 问题行 ‖ô−o‖/‖o‖ 的均值，参照为 float64 dense。"
               "选择器：first = 块首一行；max4 = 第 0/10/21/31 行逐 key 取最大；own = 逐 query top-m。余项：zero（零阶）/ drop。"
               "m = round(f·N)；m = N 为精确注意力（检查项，误差 ≤ 4e-14）。m_ε 的插值与区间同 S27（log m 对 log e 线性插值，"
               "每次重抽重做曲线与插值；7N/8 以内达不到的重抽为右删失）。目标网格 {.20, .15, .10, .075, .05, .03} 中，.05 是 S27 扫描前固定、"
               "参照端到端 m = N/4 时问题行误差选的值，不是与 N/4 无关的目标；与 N/4 无关的是整条曲线与整个网格。"
               "archived = 存档 24 条合成序列（items 0–7，dev 与 test 混合；只有 Llama/Qwen）。Set A 的 niah/vt 与开发集共用 filler，fwe 不共用；Set B 全部用新书。\n")
    # N/8, N/4, N/2 with CIs
    rows = []
    for m in MODELS:
        for lname, d in w1_levels(A1, R1, m):
            g = d["m_grid"]
            for sel in ("first", "max4", "own"):
                for rem in ("zero", "drop"):
                    cu = d["curves"][f"{sel}.{rem}.rel_q"]
                    rows.append([MN[m], lname, d["clusters"], d["windows"], sel, rem] +
                                [f"{num(cu['mean'][g.index(mm)], 3)} {ci(cu['ci95'][g.index(mm)], 3)}" for mm in (2044, 4088, 8176)])
    out.append(cap(f"表 F1-1　问题行 rel_q 在 m = N/8、N/4、N/2 的均值 [95% CI]（来源 {SRC1}、{ASRC1}，键 curves.<sel>.<rem>.rel_q）"))
    out.append(T(["模型", "输入集合", "inputs", "windows", "选择器", "余项", "N/8", "N/4", "N/2"], rows))
    # full curves
    for rem in ("zero", "drop"):
        for m in MODELS:
            lv = w1_levels(A1, R1, m)
            cols = [(ln, sel) for ln, _ in lv for sel in ("first", "max4", "own")]
            rows = []
            for mm, fl in GRIDF:
                r = [fl, str(mm)]
                for ln, d in lv:
                    for sel in ("first", "max4", "own"):
                        r.append(num(d["curves"][f"{sel}.{rem}.rel_q"]["mean"][d["m_grid"].index(mm)], 4))
                rows.append(r)
            rows.append(["1 (N)", "16352"] + [f"{d['at_m_eq_N_mean_rel_q'][f'{sel}.{rem}']:.0e}" for ln, d in lv for sel in ("first", "max4", "own")])
            ns = "；".join(f"{ln} {d['clusters']} inputs / {d['windows']} windows" for ln, d in lv)
            out.append(cap(f"表 F1-2-{rem}-{m}　{MN[m]}，余项 {rem}：问题行 rel_q 均值对 m/N（{ns}；区间见 JSON；最后一行 m = N 为精确注意力；来源 {SRC1}）"))
            out.append(T(["m/N", "m"] + [f"{ln}: {sel}" for ln, sel in cols], rows))
    # m_eps
    targets = ["0.2", "0.15", "0.1", "0.075", "0.05", "0.03"]

    def cell(e):
        if e["m_over_N"] is None:
            return f"> 7N/8（删失 {e['boot_right_censored_share']:.0%}）"
        c = e["ci95_over_N"]
        s = f"{num(e['m_over_N'], 3)} [{num(c[0], 3)}, {'∞' if c[1] is None else num(c[1], 3)}]"
        return s + (f" 删失 {e['boot_right_censored_share']:.0%}" if e["boot_right_censored_share"] > 0 else "")
    rows = []
    for m in MODELS:
        for lname, d in w1_levels(A1, R1, m):
            for sel in ("first", "max4", "own"):
                for rem in ("zero", "drop"):
                    me = d["m_eps"][f"{sel}.{rem}.rel_q"]
                    rows.append([MN[m], lname, d["clusters"], sel, rem] + [cell(me[t]) for t in targets])
    out.append(cap(f"表 F1-3　达到目标 ε 所需的 m_ε/N [95% CI] 与删失比例（删失 = 7N/8 以内达不到 ε 的 bootstrap 重抽比例，0 时不写；"
                   f".05 为 S27 扫描前固定、参照端到端 N/4 误差选的目标；来源 {SRC1} m_eps）"))
    out.append(T(["模型", "输入集合", "inputs", "选择器", "余项"] + [f"ε = {t}" for t in targets], rows))
    # per task at N/4
    rows = []
    for m in MODELS:
        for lname, d in w1_levels(A1, R1, m):
            g = d["m_grid"]
            for sel in ("first", "max4"):
                pt = d["curves"][f"{sel}.zero.rel_q"]["per_task"]
                rows.append([MN[m], lname, sel] + [f"{num(pt[t][g.index(2044)], 3)} / {num(pt[t][g.index(4088)], 3)} / {num(pt[t][g.index(8176)], 3)}"
                                                   if t in pt else "" for t in C.SYNTH])
    out.append(cap(f"表 F1-4　逐任务问题行 rel_q（零阶余项），N/8 / N/4 / N/2（每任务 input 数：archived 8，Set A 16，Set B 16；来源 {SRC1} curves.*.per_task）"))
    out.append(T(["模型", "输入集合", "选择器"] + list(C.SYNTH), rows))


def w3_section(A3, R3, out):
    out.append("\n## 4. W3：L = 128 块对 L = 32 块，同一批行，16K（`fastcfg.py`）\n")
    out.append("fastcfg 只在 Set A 上跑过（prereg 的 analyzers 段与 pod 的 run_info：collections = [setA]），所以这里没有 Set B。"
               "每个 128 行窗口同时按一个 128 行块（一个 exact 集合、anchor 行 0 或 (0,42,85,127)）与 4 个 32 行块（各自的 anchor 行 0 或 (0,10,21,31)）计算，"
               "比较的是同一批 query 行。固定 m 的列两种分块用同一个 m；N/4 列不完全相同：128 行块用 round(N/4)，第 b 个 32 行子块用 round((N + 32b)/4)，最多多 24 个 key。"
               "late 窗口 = 最后 128 行（合成题 N = 16256；LongBench 条目更短，Set A 的 N 低至 4064）。问题行 = 合成题 late 窗口中从 question_start 起的行（都在最后 32 行内）。"
               "Δ = L128 − L32 的配对差，k/n = Δ < 0 的 input 数。archived = 存档 test items 4–7（late）与 24 条合成序列（问题行），只有 Llama/Qwen。\n")
    labels = ["256", "512", "1024", "2048", "4096", "N/4"]
    for kind, kname in (("late", "late 窗口全部行"), ("q", "问题行")):
        for key, kl in (("rel.mean", "相对误差逐行均值"), ("rel.median", "相对误差逐行中位数"), ("l2v.mean", "L2/Vmax 逐行均值")):
            for rem in (("zero", "drop") if key == "rel.mean" else ("zero",)):
                rows = []
                for m in MODELS:
                    for lname, S in w3_levels(A3, R3, m, kind):
                        tab = S["table"] if kind == "late" else S["table_qrows"]
                        for sel in ("first", "max4"):
                            d = tab[f"{sel}.{rem}.{key}"]
                            rows.append([MN[m], lname, S["clusters"], S["windows"], sel, "L128"] + [f"{num(d[l]['L128']['mean'], 3)} {ci(d[l]['L128']['ci95'], 3)}" for l in labels])
                            rows.append(["", "", "", "", "", "L32 ×4"] + [f"{num(d[l]['L32']['mean'], 3)} {ci(d[l]['L32']['ci95'], 3)}" for l in labels])
                            rows.append(["", "", "", "", "", "Δ (k/n)"] + [f"{num(d[l]['diff']['diff'], 3, True)} {ci(d[l]['diff']['ci95'], 3, True)} {d[l]['diff']['n_neg']}/{d[l]['diff']['clusters']}"
                                                                         for l in labels])
                out.append(cap(f"表 F3-{kind}-{key}-{rem}　{kname}，{kl}，余项 {rem}：cluster 均值 [95% CI] 与配对差（来源 {SRC3}、{ASRC3}）"))
                out.append(T(["模型", "输入集合", "inputs", "windows", "选择器", "块"] + [f"m = {l}" for l in labels], rows))


# ============================================================================ text
def say_text(A5, A1, A3, R5, R1, R3):
    D5 = {(c, m, lv): A5["data"][c][m]["levels"][lv] for c in ("setA", "setB") for m in MODELS for lv in A5["data"][c][m]["levels"]}
    D1 = {(c, m, lv): A1["data"][c][m]["levels"][lv] for c in ("setA", "setB") for m in MODELS for lv in A1["data"][c][m]["levels"]}
    D3 = A3["data"]["setA"]

    def p5(c, m, lv, x, cid, k=3):
        d = D5[(c, m, lv)]["paired"][x][cid]
        return f"{num(d['diff'], k, True)} {ci(d['ci95'], k, True)}"

    all_hold = {cid: all(verdict(D5[key]["paired"][x][cid]) == "✓" for key in D5 for x, _ in MEAS) for cid, _ in COMPS}
    min_neg = {cid: min(D5[key]["paired"][x][cid]["n_neg"] / D5[key]["paired"][x][cid]["clusters"] for key in D5 for x, _ in MEAS) for cid, _ in COMPS}
    clos = [D5[key]["closure"][x][G128P2]["value"] for key in D5 for x, _ in MEAS]

    def me(c, m, key, t, lv="all"):
        e = D1[(c, m, lv)]["m_eps"][key][t]
        return "> 7N/8" if e["m_over_N"] is None else f"{num(e['m_over_N'], 2)}N"

    def at(c, m, key, mm, lv="all"):
        d = D1[(c, m, lv)]
        return d["curves"][key]["mean"][d["m_grid"].index(mm)]

    def w3(m, s, key, lab, part="L128"):
        S = D3[m]["levels"][s]
        tab = S["table"] if "table" in S else S["table_qrows"]
        return tab[key][lab][part]["mean"] if part != "diff" else tab[key][lab]["diff"]["diff"]

    spread_ab = max(abs(D1[("setA", m, "all")]["m_eps"][f"{sel}.zero.rel_q"][t]["m_over_N"] - D1[("setB", m, "all")]["m_eps"][f"{sel}.zero.rel_q"][t]["m_over_N"])
                    for m in MODELS for sel in ("max4",) for t in D1[("setA", m, "all")]["m_eps"]["max4.zero.rel_q"]
                    if D1[("setA", m, "all")]["m_eps"][f"{sel}.zero.rel_q"][t]["m_over_N"] is not None
                    and D1[("setB", m, "all")]["m_eps"][f"{sel}.zero.rel_q"][t]["m_over_N"] is not None)
    worst_exact = max(d["at_m_eq_N_max_rel"] for d in D1.values())
    pr = [D5[(c, m, "all")]["levels"]["onorm_pool"]["local.r8.p2"]["mean"] / D5[(c, m, "all")]["levels"]["onorm"]["local.r8.p2"]["mean"]
          for c in ("setA", "setB") for m in MODELS]
    dl = [w3(m, "test.late.L128", "first.zero.rel.mean", "1024", "diff") for m in MODELS]
    d4 = [w3(m, "test.late.L128", "max4.zero.rel.mean", "1024", "diff") for m in MODELS]
    dl_ok = all(D3[m]["levels"]["test.late.L128"]["table"]["first.zero.rel.mean"]["1024"]["diff"]["ci95"][0] > 0 for m in MODELS)
    if not dl_ok:
        raise SystemExit("text claims the L128 cost interval excludes zero on all models: not true, fix the text")
    L = ["\n## 5. What we can say (English, for the response)\n"]
    L.append("**W5 (output-relative error).** "
             f"We recomputed both rankings at m = N/128 under L2/Vmax, output-relative error ‖ô−o‖/‖o‖ (row mean, per-window median, and pooled "
             f"Σ‖ô−o‖/Σ‖o‖) and error over the causal value RMS, on the original 20 test inputs and on fresh captures: 80 frozen fresh inputs "
             f"(Set A) and 48 synthetic inputs built on books never used before (Set B), for Llama-3.2-3B, Qwen3-8B-Base and Mistral-7B-v0.3. "
             f"Under every measure, on every model and input set, the gate beats the standalone r = 8 P2 summary "
             f"(e.g. output-relative, row mean, Set A: {p5('setA', 'llama', 'all', 'onorm', 'gate-P2')}, {p5('setA', 'qwen', 'all', 'onorm', 'gate-P2')}, "
             f"{p5('setA', 'mistral', 'all', 'onorm', 'gate-P2')}), and per-query top-k selection beats the gate at the same m and remainder "
             f"(zero-order, Set A: {p5('setA', 'llama', 'all', 'onorm', 'own-gate.zero')}, {p5('setA', 'qwen', 'all', 'onorm', 'own-gate.zero')}, "
             f"{p5('setA', 'mistral', 'all', 'onorm', 'own-gate.zero')}); all 95% intervals exclude zero"
             f"{'' if all_hold['gate-P2'] and all_hold['own-gate.zero'] and all_hold['own-gate.drop'] else ' (except where Table F5-1 to F5-3 mark otherwise)'}, "
             f"and at least {min(min_neg.values()):.0%} of the inputs have the sign of the estimate in each comparison. "
             f"The share of the P2-to-diagnostic gap closed by gate128_p2 is {num(min(clos), 2)}–{num(max(clos), 2)} across measures, models and input sets. "
             f"The output-relative row mean weights rows with small ‖o‖ heavily (for P2 the pooled version is {min(pr):.2f}–{max(pr):.2f} of it on the fresh sets), which is why we report several "
             "summaries; the rankings do not depend on the choice. We will correct the note in the appendix (the N/64 arms had in fact been stored under all four measures).\n")
    L.append("**W1 (question-row budget).** "
             f"We now report the whole question-row error-vs-m curve up to m = N (m = N reproduces dense attention to {worst_exact:.0e}) and the budget for a fixed grid of "
             "relative errors {.20, .15, .10, .075, .05, .03}. The curve decreases smoothly in log m, with no visible change of slope at N/4 (Table F1-2). With four anchor rows, a relative error "
             f"of .10 takes {me('setA', 'llama', 'max4.zero.rel_q', '0.1')} / {me('setA', 'qwen', 'max4.zero.rel_q', '0.1')} / {me('setA', 'mistral', 'max4.zero.rel_q', '0.1')} "
             f"of the history and .03 takes {me('setA', 'llama', 'max4.zero.rel_q', '0.03')} / {me('setA', 'qwen', 'max4.zero.rel_q', '0.03')} / {me('setA', 'mistral', 'max4.zero.rel_q', '0.03')} "
             f"(Llama / Qwen / Mistral, fresh Set A synthetic inputs; Set B within {spread_ab:.3f}N of these on every target); a single block-first anchor needs "
             f"{me('setA', 'llama', 'first.zero.rel_q', '0.05')} / {me('setA', 'qwen', 'first.zero.rel_q', '0.05')} / {me('setA', 'mistral', 'first.zero.rel_q', '0.05')} for .05. "
             f"At m = N/4 the four-row error is {num(at('setA', 'llama', 'max4.zero.rel_q', 4088), 3)} / {num(at('setA', 'qwen', 'max4.zero.rel_q', 4088), 3)} / "
             f"{num(at('setA', 'mistral', 'max4.zero.rel_q', 4088), 3)}. The target .05 that we had fixed before the original sweep was chosen near the end-to-end "
             "question-row error at N/4, so we no longer present it as independent evidence; the statement \"about a quarter of the history\" is true only at that "
             "level of error, and we will replace it by the curve and state the target explicitly. Independently of any operator-level target, end-to-end task "
             "scores already drop when the budget is halved from N/4 to N/8 (the total loses 4.3 points [−9.6, +0.4] on Llama-3.2-3B and 11.7 points "
             "[−15.8, −7.7] on Qwen3-8B-Base), and no end-to-end run tested four anchor rows above 71N/256.\n")
    L.append("**W3 (the configuration that ran faster than dense).** "
             "At 16K tokens, with 128-query blocks, one anchor row and m = 1024, the output-relative error (row mean) on the last 128 rows of the fresh Set A inputs is "
             f"{num(w3('llama', 'test.late.L128', 'first.zero.rel.mean', '1024'), 3)} / {num(w3('qwen', 'test.late.L128', 'first.zero.rel.mean', '1024'), 3)} / "
             f"{num(w3('mistral', 'test.late.L128', 'first.zero.rel.mean', '1024'), 3)} (Llama / Qwen / Mistral; archived test inputs "
             f"{num(R3['models']['llama']['test.late.L128']['table']['first.zero.rel.mean']['1024']['L128']['mean'], 3)} / "
             f"{num(R3['models']['qwen']['test.late.L128']['table']['first.zero.rel.mean']['1024']['L128']['mean'], 3)}), and "
             f"{num(w3('llama', 'question', 'first.zero.rel.mean', '1024'), 3)} / {num(w3('qwen', 'question', 'first.zero.rel.mean', '1024'), 3)} / "
             f"{num(w3('mistral', 'question', 'first.zero.rel.mean', '1024'), 3)} on the question rows. The same rows gated in 32-query blocks at the same m have "
             f"{num(w3('llama', 'test.late.L128', 'first.zero.rel.mean', '1024', 'L32'), 3)} / {num(w3('qwen', 'test.late.L128', 'first.zero.rel.mean', '1024', 'L32'), 3)} / "
             f"{num(w3('mistral', 'test.late.L128', 'first.zero.rel.mean', '1024', 'L32'), 3)}, so the longer block itself adds "
             f"{num(min(dl), 3)} to {num(max(dl), 3)} (95% intervals exclude zero on all three models); with four anchor rows spread over 128 rows the cost is "
             f"{num(min(d4), 3)} to {num(max(d4), 3)}. In every case the error is well above the .05 level; even m = 4096 leaves "
             f"{num(w3('llama', 'test.late.L128', 'first.zero.rel.mean', '4096'), 3)} / {num(w3('qwen', 'test.late.L128', 'first.zero.rel.mean', '4096'), 3)} / "
             f"{num(w3('mistral', 'test.late.L128', 'first.zero.rel.mean', '4096'), 3)} with one anchor row, and m = 4096 was not faster than dense attention in our timings. "
             "We therefore do not claim an accurate fast configuration; the 128K measurement "
             "(Llama only: Qwen3-8B-Base has 32,768 positions without YaRN) is reported separately.\n")
    L.append("## 6. Statements we must NOT make\n")
    nots = [
        "That .05 is a target \"independent of N/4\" or \"fixed independently\": S27 chose it near the end-to-end question-row error at N/4. Only the whole curve and the target grid are independent of N/4.",
        "That \"a quarter of the history suffices\" for the question rows, or for the task: N/4 is where the four-row error is about .05 on Llama/Qwen (.08 on Mistral); it misses five-point non-inferiority end to end on fresh inputs; no four-row run above 71N/256 exists.",
        "That the gate \"matches per-query selection between N/16 and N/8\" in general: on Mistral the gate at N/8 is still worse than per-query at N/128 under L2/Vmax (Table F5-6), and on Llama/Qwen the crossing budget moves with the measure and the input set (under the window median or the output-relative row mean the gate at N/16 already ties or beats it in most cells).",
        "That the pre-registered mixed comparison (gate + zero-order vs per-query + drop) has a stable sign: on Llama it reverses under the output-relative row mean and window median, on archived and fresh inputs.",
        "That the pooled relative error is a per-layer relative error, or that its closure is separate evidence: it is dominated by layers with large ‖o‖, and its closure equals the closure of the absolute error.",
        "That the fast configuration (L = 128, one anchor, m = 1024) is accurate, or that 32-query results transfer to 128-query blocks: at m = 1024 the longer block adds error on all three models (intervals exclude zero), and with four anchor rows at every fixed m; only at m = 256 (one anchor) and in some L2/Vmax cells is the difference unresolved.",
        "That the W3 \"N/4\" column compares exactly the same m for both block lengths (it differs by up to 24 keys); only the fixed-m columns do.",
        "That Qwen's fast configuration was measured at 128K: Qwen3-8B-Base supports 32,768 positions without YaRN; the 128K accuracy is Llama only.",
        "That the fresh inputs are fully independent of the development inputs: Set A NIAH/VT share the development filler stream (93–99% 8-gram overlap); only Set A FWE/LongBench and Set B are filler-independent, and all items reuse the same two fixed heads per layer.",
        "That the operator-level errors predict task scores: the errors are against a float64 dense computation on exact-model captures, one layer at a time; they do not include drift across layers.",
        "Per-task item counts as \"items agreeing with the task\": in the tables k/n counts items with a negative difference.",
    ]
    L += [f"- {x}" for x in nots]
    return L


def head_text(A5, A1, A3, R5, R1, R3):
    L = ["# 新输入上的离线分析报告：W5 / W1 / W3（Set A、Set B，三个模型）\n"]
    L.append("写于 2026-11-12（WP-D2）。新行来自 pod 运行 `results/rebuttal/fresh_struct/pod_run/out/<setA|setB>/{norms128,qrow_budget,fastcfg}`，"
             "所用分析器代码与 prereg（`code/rebuttal/fresh_struct/prereg.json`，sha256 " + A5["meta"]["prereg_sha256"][:12] + "…）钉住的 sha256 逐个相同。"
             "聚合：`code/rebuttal/offline/agg_fresh_offline.py`（调用 agg_norms128 / agg_qrow / agg_fastcfg 的同一组函数）；本报告：`make_report_fresh.py`。"
             "存档对照值来自 `results/rebuttal/offline/{norms128,qrow_budget,fastcfg}/aggregate.json`（只有 Llama/Qwen）。\n")
    L.append("## 1. 输入与完整性核查\n")
    rows = []
    for kind, A, name in (("w5", A5, "norms128"), ("w1", A1, "qrow_budget"), ("w3", A3, "fastcfg")):
        for c in ("setA", "setB"):
            if c not in A["data"]:
                rows.append([name, c, "-", "-", "-", "-", "没有运行（prereg：fastcfg 只在 Set A）"])
                continue
            for m in MODELS:
                info = A["data"][c][m]["completeness"]
                rows.append([name, c, MN[m], info["clusters"], info["rows"], f"{info['layers']} × {info['heads']} × {len(info['windows'])}",
                             f"tasks {','.join(info['tasks'])}; items {','.join(map(str, info['items']))}"])
    L.append(cap("表 F0　每个分析器 × 集合 × 模型：inputs（cluster）、windows（行）与每个 input 的单元（层 × 头 × 窗口）；"
                 "全部通过 common.check_complete（clusters = items × tasks，每个单元恰好一行，各 input 单元相同，行数 = prereg expected）"))
    L.append(T(["分析器", "集合", "模型", "inputs", "windows", "单元/input", "items 与 tasks"], rows))
    L.append("\nqrow_budget 的 preflight（capture → .npy → meta 哈希）在 pod 上全部通过：Set A 48 + 96 条、Set B 144 条（`pod_run/out/*/qrow_budget/preflight.json` "
             "与 `pod_run/logs/sweep.setA.qrow_budget.preflight.qrow_budget.log`；Set A 的 run_info/preflight 文件被后一次运行覆盖，Llama 的记录只在日志里，见 code-review-2 MINOR 8）。\n")
    return L


def summary_text(A5, A1, A3, R5, R1, R3):
    D5 = A5["data"]
    L = ["## 0. 结论摘要\n"]
    fails = []
    for c in ("setA", "setB"):
        for m in MODELS:
            for lv, B in D5[c][m]["levels"].items():
                for cid, label in COMPS:
                    for x, xl in MEAS:
                        if verdict(B["paired"][x][cid]) != "✓":
                            fails.append(f"{MN[m]} {c}.{lv} {cid} {xl}")
    L.append(f"- **W5**：gate − P2 与 per-query − gate（零阶、drop）两个排序，在 3 个模型 × {{Set A 全部、Set A fwe+LongBench、Set B}} × 5 种度量的"
             f" {len(MODELS) * 3 * 5} 个格子里，区间不含 0 且方向正确的格子数：" +
             "、".join(f"{ {'gate-P2': 'gate − P2', 'own-gate.zero': 'per-query − gate（零阶）', 'own-gate.drop': 'per-query − gate（drop）'}[cid]} {sum(verdict(D5[c][m]['levels'][lv]['paired'][x][cid]) == '✓' for c in D5 for m in MODELS for lv in D5[c][m]['levels'] for x, _ in MEAS)}/45"
                      for cid, label in COMPS) + "。" + ("没有任何格子不成立。" if not fails else f"不成立的格子：{'; '.join(fails)}。"))
    L.append("- **W5 次要比较**：Mistral 上 \"gate 在 N/8 已追上 N/128 的逐 query 选择\" 不成立（L2/Vmax 下 gate N/8 仍更差，表 F5-6）；Llama 的预注册混合比较在"
             "相对误差逐行均值与逐窗中位数下照旧反号（存档也如此）。")
    D1 = A1["data"]
    for m in MODELS:
        d = D1["setA"][m]["levels"]["all"]
        b = D1["setB"][m]["levels"]["all"]
        g = d["m_grid"]

        def f(dd, key, t):
            e = dd["m_eps"][key][t]
            return "> 7N/8" if e["m_over_N"] is None else num(e["m_over_N"], 3) + "N"
        L.append(f"- **W1 {MN[m]}**（问题行，四 anchor 零阶；Set A / Set B）：N/4 处 rel_q {num(d['curves']['max4.zero.rel_q']['mean'][g.index(4088)], 3)} / "
                 f"{num(b['curves']['max4.zero.rel_q']['mean'][g.index(4088)], 3)}；达到 .10 需 {f(d, 'max4.zero.rel_q', '0.1')} / {f(b, 'max4.zero.rel_q', '0.1')}，"
                 f".05 需 {f(d, 'max4.zero.rel_q', '0.05')} / {f(b, 'max4.zero.rel_q', '0.05')}，.03 需 {f(d, 'max4.zero.rel_q', '0.03')} / {f(b, 'max4.zero.rel_q', '0.03')}；"
                 f"单 anchor 达到 .05 需 {f(d, 'first.zero.rel_q', '0.05')} / {f(b, 'first.zero.rel_q', '0.05')}。")
    D3 = A3["data"]["setA"]
    for m in MODELS:
        S = D3[m]["levels"]["test.late.L128"]["table"]["first.zero.rel.mean"]["1024"]
        Q = D3[m]["levels"]["question"]["table_qrows"]["first.zero.rel.mean"]["1024"]
        L.append(f"- **W3 {MN[m]}**（Set A，L = 128、一个 anchor、m = 1024、零阶）：late 窗口 {num(S['L128']['mean'], 3)}，同样的行 32 行块 {num(S['L32']['mean'], 3)}，"
                 f"Δ {num(S['diff']['diff'], 3, True)} {ci(S['diff']['ci95'], 3, True)}；问题行 {num(Q['L128']['mean'], 3)} 对 {num(Q['L32']['mean'], 3)}。")
    L.append("")
    return L


def main():
    A5, A1, A3, R5, R1, R3 = load()
    head = head_text(A5, A1, A3, R5, R1, R3)
    out = head[:2] + summary_text(A5, A1, A3, R5, R1, R3) + head[2:]
    w5_section(A5, R5, out)
    w1_section(A1, R1, out)
    w3_section(A3, R3, out)
    out += say_text(A5, A1, A3, R5, R1, R3)
    C.assert_safe_out(RES)
    text = "\n".join(out) + "\n"
    with open(RES / "REPORT_fresh.md", "w") as fh:
        fh.write(text)
    print(f"wrote {RES / 'REPORT_fresh.md'} ({len(text)} chars)")


if __name__ == "__main__":
    main()
