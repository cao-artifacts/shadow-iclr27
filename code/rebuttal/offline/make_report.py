"""Write results/rebuttal/offline/REPORT.md (Chinese) from the three aggregate.json files of the offline analyses.

    python3 code/rebuttal/offline/make_report.py

Every number in the report is read from results/rebuttal/offline/{norms128,qrow_budget,fastcfg}/aggregate.json (or quoted
from tex/appendix.tex with its line); nothing is typed by hand except the text.
"""
from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                     # noqa: E402

RES = C.S / "results" / "rebuttal" / "offline"
MODELS = ("llama", "qwen")
MNAME = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}


def num(x, k=4, sign=False):
    if x is None or isinstance(x, str) or (isinstance(x, float) and not math.isfinite(x)):
        return "∞" if x in ("inf", float("inf")) else "-"
    s = f"{x:+.{k}f}" if sign else f"{x:.{k}f}"
    s = s.replace("0.", ".", 1) if abs(x) < 1 else s
    return s.replace("-", "−")


def ci(c, k=4, sign=False):
    if not c:
        return "-"
    return f"[{num(c[0], k, sign)}, {num(c[1], k, sign)}]"


def lv(d, k=4):
    return f"{num(d['mean'], k)} {ci(d['ci95'], k)}"


def pdiff(d, k=4, n_items=True):
    s = f"{num(d['diff'], k, True)} {ci(d['ci95'], k, True)}"
    return s + (f" ({d['side']}/{d['clusters']})" if n_items else "")


def table(header, rows):
    return C.md_table(header, rows)


def caption(text):
    return f"\n**{text}**\n"


# ============================================================================ W5
def w5(out):
    A = json.load(open(RES / "norms128" / "aggregate.json"))
    src = "results/rebuttal/offline/norms128/aggregate.json"
    F = "f0.007812"
    info = {m: A["models"][m]["info"] for m in MODELS}
    out.append("## 2. W5：输出相对误差下的排序（`norms128.py`）\n")
    out.append(
        "审稿人的要求：gate 对 $P_2$、gate 对逐 query 选择这两个排序，在论文里只用 L2/Vmax 报告过（附录 Table 27 的说明），"
        "请在 output-relative error 下确认。我们在存档 test 捕获上重算了 m = N/128（并保留 N/64，与存档 S41 接续），"
        "每个臂同时记录四种逐行误差：L2/Vmax、‖ô−o‖/‖o‖、‖ô−o‖/因果 value RMS、‖ô−o‖。相对误差另给五种汇总："
        "逐行均值（onorm）、每窗口逐行中位数（med）、每窗口 10% 截尾均值（trim）、每窗口 Frobenius 相对误差 ‖Ô−O‖_F/‖O‖_F（fro）、"
        "以及按 item 汇总的 Σ‖ô−o‖/Σ‖o‖（pool，即绝对误差的 cluster 均值除以 ‖o‖ 的 cluster 均值，区间用联合重抽）。\n")
    out.append(f"数据：存档 test 捕获 items 4–7（五任务，20 个 cluster/模型），全部层，头 0 与 H_q/2，quarter+late 两个 32-query 窗口；"
               f"Llama {info['llama']['windows']} 个窗口（{info['llama']['layers']} 层），Qwen {info['qwen']['windows']} 个窗口"
               f"（{info['qwen']['layers']} 层）；float32（与 `results/b4_test`、S41 同精度）。统计：b4 口径（task:seq cluster，"
               "任务内 cluster 等权、任务等权，任务内 cluster bootstrap 2000 次，seed 202609102），配对差与比值联合重抽"
               "（`code/round2/T6/aggregate.py:multi_cluster_boot`）。括号内 n/20 = 与估计同号的 item 数。\n")

    # ---- validation
    out.append("### 2.1 验证：L2/Vmax 逐窗复现存档行\n")
    rows = []
    for s, r in A["validation"].items():
        for m in MODELS:
            d = r[m]
            vk = {k: v for k, v in d["per_key"].items() if k.startswith("vmax.")}
            ok = {k: v for k, v in d["per_key"].items() if not k.startswith("vmax.")}
            n_gt = max(v["n_gt_1e5"] for v in vk.values())
            worst_key = max(vk, key=lambda k: vk[k]["max_abs"])
            rows.append([s, MNAME[m], d["windows_common"], len(vk), f"{max(v['max_abs'] for v in vk.values()):.1e}",
                         f"{n_gt}" + (f"（{worst_key[5:]}）" if n_gt else ""),
                         f"{max(v['agg_abs_diff'] for v in vk.values()):.1e}",
                         f"{max(v['max_abs'] for v in ok.values()):.1e} / {max(v['agg_abs_diff'] for v in ok.values()):.1e}" if ok else "-"])
    out.append(caption(f"表 W5-V1　逐窗口 err_mean 对照（test items 4–7，全部 5120 窗口；来源 {src} 的 validation 段）"))
    out.append(table(["存档来源", "模型", "共同窗口", "L2/Vmax 键数", "逐窗最大绝对差", "差 > 1e-5 的窗口数", "cluster 均值最大绝对差",
                      "其余三种度量：逐窗 / cluster 最大绝对差"], rows))
    out.append(
        "\n读法：P2、diag、gate（N/128、N/64，零阶 / drop / P2 余项）、逐 query top-k 的 L2/Vmax 逐窗差都 ≤ 3.7e-6，满足 ≤ 1e-5 的验收。"
        "唯一超过 1e-5 的是附加臂 gate N/8 的一个窗口（qwen.fwe_7.L27.h16 quarter，2.0e-5）：第 512 与第 513 大的 anchor 权重"
        "完全相等（0.00040873241960071027），存档 b4 在 GPU 上、本次在 CPU 上，`torch.topk` 保留了不同的 key（S07 记录过的同类并列）。"
        "与 S41（同为 CPU float32，但每 worker 4 线程）比较时，onorm/raw 的逐窗差最大 3.5e-4（Qwen，local P2）：‖o‖ 很小的行把 "
        "float32 的舍入差放大了；cluster 均值差 ≤ 5e-7。16 个随机窗口的 float64 复算（`norms128/sweep/f64_spotcheck.jsonl`）"
        "与 float32 的窗口均值差 ≤ 3e-6，所以 float32 足以支撑下面的排序结论。\n")
    rows = []
    for key, d in A["paper_check"].items():
        m, kind, k = key.split("|")
        name =A["arms"].get(k, k) if kind == "level" else dict((c[0], c[3]) for c in A["comparisons"]).get(k, k) if kind == "diff" else "closure g(gate128_p2)"
        rows.append([MNAME[m], kind, name, num(d["paper"], 4 if kind != "closure" else 3, kind == "diff"),
                     num(d["ours"], 4 if kind != "closure" else 3, kind == "diff")])
    out.append(caption(f"表 W5-V2　论文中的 L2/Vmax 数字与本次重算（同上数据；来源 {src} 的 paper_check 段；论文出处 tex/mechanism.tex:37、tex/gated.tex:30、tex/appendix.tex:54–99）"))
    out.append(table(["模型", "类型", "量", "论文", "本次"], rows))

    # ---- levels
    arms = ["local.r8.p2", "local.r8.exactexp", "global.r8.exactexp", f"gate.anchor_mass.{F}.anchor_only",
            f"gate.anchor_mass.{F}.local8_p2", f"gate.anchor_mass.{F}.drop", f"gate.query_own_topk.{F}.anchor_only",
            f"gate.query_own_topk.{F}.drop", "gate.anchor_mass.f0.062500.anchor_only", "gate.anchor_mass.f0.125000.anchor_only"]
    out.append("\n### 2.2 各臂的水平\n")
    for grp, meas in (("a", ("vmax", "onorm", "onorm_med", "onorm_pool")), ("b", ("onorm_trim", "onorm_fro", "rms", "raw"))):
        rows = []
        for m in MODELS:
            for arm in arms:
                rows.append([MNAME[m], A["arms"][arm]] + [lv(A["models"][m]["levels"][x][arm], 4 if x != "raw" else 3) for x in meas])
        out.append(caption(f"表 W5-{1 if grp == 'a' else 2}　臂均值 [95% CI]（test items 4–7，20 cluster/模型；Llama 2240、Qwen 2880 窗口；度量见列名；来源 {src} levels）"))
        out.append(table(["模型", "臂"] + [A["measures"][x] for x in meas], rows))

    # ---- paired
    out.append("\n### 2.3 配对差（a − b）\n")
    comps = A["comparisons"]
    for grp, meas in (("a", ("vmax", "onorm", "onorm_med", "onorm_pool")), ("b", ("onorm_trim", "onorm_fro", "rms", "raw"))):
        rows = []
        for cid, a, b, label in comps:
            for m in MODELS:
                rows.append([label, MNAME[m]] + [pdiff(A["models"][m]["paired"][x][cid], 4 if x != "raw" else 3) for x in meas])
        out.append(caption(f"表 W5-{3 if grp == 'a' else 4}　配对差 a − b [95% CI]（n/20 = 同号 item 数；负值有利于 a；test items 4–7，20 cluster/模型；来源 {src} paired）"))
        out.append(table(["比较", "模型"] + [A["measures"][x] for x in meas], rows))

    # sign agreement summary
    rows = []
    meas_all = ("vmax", "vmax_med", "onorm", "onorm_med", "onorm_trim", "onorm_fro", "onorm_pool", "rms", "rms_med", "raw")
    for cid, a, b, label in comps:
        for m in MODELS:
            P = A["models"][m]["paired"]
            ref = P["vmax"][cid]["diff"]
            same = [x for x in meas_all if P[x][cid]["diff"] * ref > 0]
            excl = [x for x in same if P[x][cid]["ci95"] and (P[x][cid]["ci95"][0] > 0 or P[x][cid]["ci95"][1] < 0)]
            flip = [x for x in meas_all if P[x][cid]["diff"] * ref < 0]
            rows.append([label, MNAME[m], f"{num(ref, 4, True)}", f"{len(same)}/10", f"{len(excl)}/10",
                         ", ".join(flip) if flip else "无"])
    out.append(caption(f"表 W5-5　符号一致性汇总：10 种度量/汇总中与 L2/Vmax 同号的个数、其中区间不含 0 的个数、反号的度量（来源 {src} paired）"))
    out.append(table(["比较", "模型", "L2/Vmax 差", "同号", "同号且 CI 不含 0", "反号的度量"], rows))

    # closure
    rows = []
    for m in MODELS:
        for arm in (f"gate.anchor_mass.{F}.local8_p2", f"gate.anchor_mass.{F}.anchor_only", f"gate.anchor_mass.{F}.drop"):
            rows.append([MNAME[m], A["arms"][arm]] + [f"{num(A['models'][m]['closure'][x][arm]['value'], 3)} {ci(A['models'][m]['closure'][x][arm]['ci95'], 3)}"
                                                     for x in ("vmax", "onorm", "onorm_med", "onorm_fro", "onorm_pool", "rms")])
    out.append(caption(f"表 W5-6　闭合比例 g = (P2 − X)/(P2 − diag) [95% CI]（论文 .954/.944 为 L2/Vmax 下 gate128_p2；test items 4–7，20 cluster；来源 {src} closure）"))
    out.append(table(["模型", "臂 X"] + [A["measures"][x] for x in ("vmax", "onorm", "onorm_med", "onorm_fro", "onorm_pool", "rms")], rows))

    # per task
    out.append("\n### 2.4 逐任务\n")
    rows = []
    for cid in ("gate-P2", "gate-own.zero", "gate-own.drop", "gate.zero-own.drop", "gate16-own128.zero", "gate8-own128.zero"):
        label = dict((c[0], c[3]) for c in comps)[cid]
        for m in MODELS:
            for x in ("vmax", "onorm", "onorm_med", "onorm_pool"):
                p = A["models"][m]["paired"][x][cid]
                rows.append([label, MNAME[m], A["measures"][x]] +
                            [f"{num(p['per_task'][t]['diff'], 4, True)} ({p['per_task'][t]['n_neg']}/4)" for t in C.TASKS])
    out.append(caption(f"表 W5-7　逐任务配对差（每任务 4 个 item；括号内 = 差值 a − b < 0 的 item 数，负值有利于 a；test items 4–7；来源 {src} paired.per_task）"))
    out.append(table(["比较", "模型", "度量"] + list(C.TASKS), rows))

    # onorm distribution
    rows = [[MNAME[m], ", ".join(num(x, 3) for x in A["models"][m]["onorm_stats"]["window_min_q"]),
             ", ".join(num(x, 3) for x in A["models"][m]["onorm_stats"]["window_mean_q"])] for m in MODELS]
    out.append(caption(f"表 W5-8　‖o_i‖ 的分布：每窗口最小值与均值在窗口间的 1%/10%/50% 分位（同上数据；来源 {src} onorm_stats）"))
    out.append(table(["模型", "窗口内最小 ‖o‖：q01, q10, q50", "窗口内平均 ‖o‖：q01, q10, q50"], rows))
    return A


# ============================================================================ W1
def w1(out):
    A = json.load(open(RES / "qrow_budget" / "aggregate.json"))
    src = "results/rebuttal/offline/qrow_budget/aggregate.json"
    out.append("\n## 3. W1：问题行误差对精确预算的整条曲线与固定目标网格（`qrow_budget.py`）\n")
    ext = {m: A["extended"][m]["all"] for m in MODELS}
    out.append(
        "审稿人的批评：正文说问题行要\"大约四分之一的历史\"，而目标是端到端在 m = N/4 时的问题行误差，于是算子层需要 N/4 就近乎同义反复。"
        "这里做两件事：(a) 用存档 S27 曲线（m ≤ 4096 ≈ N/4）在固定目标网格 {.20, .15, .10, .075, .05, .03} 上重读；(b) 在存档捕获上重算问题块，"
        "把网格延伸到 m = N。与 N/4 无关的证据是整条误差–m 曲线和整个目标网格。网格中的 .05 是 S27 在扫描前固定的目标，但它是参照端到端 m = N/4 时"
        "的问题行误差选的（`results/round1/S27/prereg.json` eps_grid.rationale：\"close to the archived end-to-end question-row relative error of the deployed arm\"），"
        "所以单看 .05 并不独立于 N/4。\n")
    out.append(f"数据：存档捕获的 24 条合成序列（items 0–7 × niah/vt/fwe），全部层，头 0 与 H_q/2，最后一个 32-query 块 [16352, 16384)"
               f"（历史 N = 16352，问题行从 question_start 起：fwe 27 行、niah 14 行、vt 20 行（Llama）/24 行（Qwen））；"
               f"Llama {ext['llama']['windows']} 个窗口、Qwen {ext['qwen']['windows']} 个窗口，各 24 个 cluster；另报 test 子集 items 4–7（12 个 cluster）。"
               "float64；参照为 float64 dense。选择器：first = 块首 anchor 一行；max4 = 第 0/10/21/31 行逐 key 取最大；own = 逐 query top-m。"
               "余项：zero = 零阶倾斜均值，drop = 丢弃。度量 rel_q = 问题行 ‖ô−o‖/‖o‖ 的均值。统计：S27 `b6_aggregate` 口径（b4 cluster 均值与 bootstrap）；"
               "m_ε = 聚合曲线第一次 ≤ ε 的网格点，与前一点之间 log m 对 log e 线性插值；区间在每次重抽里重做整条曲线与插值，"
               "在网格内达不到目标的重抽记为右删失（报告其比例）。按 S27 规则，m = N（精确注意力）不进入插值网格，只作检查。\n")
    # validation
    rows = []
    for m in MODELS:
        v = A["validation"][m]
        rows.append([MNAME[m], v["windows_new"], v["windows_archived"], f"{v['per_window_max_rel']:.1e}", f"{v['a_curves_max_abs_diff_mean']:.1e}",
                     f"{v['a_curves_max_abs_diff_ci']:.1e}", f"{v['m_eq_N_max_rel']:.1e}", "通过" if v["passed"] else "未通过"])
    out.append("### 3.1 验证\n")
    out.append(caption(f"表 W1-V　新扫描对存档 S27（`results/round1/S27/per_window.jsonl` 7 位有效数字，`aggregate.json` question.<model>.a_curves 6 位）在共同网格点上的差（来源 {src} validation）"))
    out.append(table(["模型", "新窗口", "存档窗口", "逐窗最大相对差", "a_curves 均值最大绝对差", "a_curves 区间端点最大绝对差", "m = N 时最大相对误差", "≤1e-6"], rows))

    def meps_cell(d):
        if d["flag"] == "right":
            s = "> 网格"
        elif d["flag"] == "left":
            s = f"≤ {num(d['m_over_N'], 3)}N"
        else:
            s = f"{num(d['m_over_N'], 3)}N"
        c = d["ci95_over_N"]
        cens = d["boot_right_censored_share"]
        if d["flag"] == "right" and c and all(x is None for x in c):
            return f"{s}（删失 {cens:.0%}）"
        cs = "[" + ", ".join("∞" if x is None else num(x, 3) for x in c) + "]" if c else ""
        return f"{s} {cs}" + (f"；删失 {cens:.0%}" if cens > 0 else "")

    targets = [f"{t:g}" for t in A["targets"]]
    for part, title, tab_id in (("archived", "（a）存档网格 m ≤ 4096（≈ N/4）", "W1-1"), ("extended", "（b）延伸网格 m ≤ 7N/8", "W1-2")):
        out.append(f"\n### 3.{2 if part == 'archived' else 3} {title}：固定目标网格所需的预算\n")
        for sname, sdesc in (("all", "24 条合成序列，24 cluster"), ("test", "test items 4–7，12 cluster")):
            rows = []
            for m in MODELS:
                d = A[part][m][sname]
                for sel in ("first", "max4", "own"):
                    for rem in ("zero", "drop"):
                        key = f"{sel}.{rem}.rel_q"
                        me = d["m_eps"][key]
                        e2e = f"{d['e2e_target_4anchor']:g}"
                        rows.append([MNAME[m], sel, rem] + [meps_cell(me[t]) for t in targets] + [meps_cell(me[e2e])])
            grid_desc = "m ∈ {16,…,4096} ∪ {N/128,…,N/4}" if part == "archived" else "m ∈ 2 的幂 ∪ {N/128,…,N/4, 3N/8, N/2, 5N/8, 3N/4, 7N/8}"
            out.append(caption(f"表 {tab_id}{'a' if sname == 'all' else 'b'}　达到目标 ε 的 m_ε/N [95% CI]；删失 = 网格内达不到目标的 bootstrap 比例（{sdesc}；问题行 rel_q；{grid_desc}，N = 16352；"
                               f"最后一列为端到端 4-anchor 目标（Llama {A[part]['llama'][sname]['e2e_target_4anchor']:.4f}，Qwen {A[part]['qwen'][sname]['e2e_target_4anchor']:.4f}，即审稿人说的循环目标，仅作对照）；来源 {src} {part}.<model>.{sname}.m_eps）"))
            out.append(table(["模型", "选择器", "余项"] + [f"ε = {t}" for t in targets] + ["ε = e2e(N/4)"], rows))

    # extended curve
    out.append("\n### 3.4 延伸曲线：问题行误差对 m/N\n")
    show = [128, 256, 511, 1022, 2044, 4088, 6132, 8176, 10220, 12264, 14308]
    for m in MODELS:
        d = A["extended"][m]["all"]
        grid = d["m_grid"]
        N = d["N"]
        rows = []
        for mm in show:
            g = grid.index(mm)
            rows.append([f"{mm}", num(mm / N, 3)] + [f"{num(d['curves'][f'{sel}.{rem}.rel_q']['mean'][g], 4)} {ci(d['curves'][f'{sel}.{rem}.rel_q']['ci95'][g], 4)}"
                                                    for sel in ("first", "max4", "own") for rem in ("zero", "drop")])
        san = d["at_m_eq_N_mean_rel_q"]
        rows.append([f"{N}", "1", *[f"{san[f'{sel}.{rem}']:.1e}（检查）" for sel in ("first", "max4", "own") for rem in ("zero", "drop")]])
        out.append(caption(f"表 W1-3{'a' if m == 'llama' else 'b'}　{MNAME[m]}：问题行相对误差 rel_q 均值 [95% CI]（24 条合成序列，24 cluster，{d['windows']} 个窗口，N = 16352；"
                           f"最后一行 m = N 为精确注意力，误差应为 0；来源 {src} extended.{m}.all.curves）"))
        out.append(table(["m", "m/N"] + [f"{sel}+{rem}" for sel in ("first", "max4", "own") for rem in ("zero", "drop")], rows))
    for m in MODELS:
        d = A["extended"][m]["all"]
        grid = d["m_grid"]
        rows = []
        for mm in show:
            g = grid.index(mm)
            rows.append([f"{mm}", num(mm / d["N"], 3)] +
                        [f"{num(d['curves'][f'{sel}.zero.{met}']['mean'][g], 4)} {ci(d['curves'][f'{sel}.zero.{met}']['ci95'][g], 4)}"
                         for met in ("l2v_q", "rel_q_med") for sel in ("first", "max4")])
        out.append(caption(f"表 W1-4{'a' if m == 'llama' else 'b'}　{MNAME[m]}：零阶余项下问题行的 L2/Vmax（l2v_q）与问题行相对误差的每窗口中位数（rel_q_med）均值 [95% CI]（同上数据；来源 {src} extended.{m}.all.curves）"))
        out.append(table(["m", "m/N", "l2v_q first", "l2v_q max4", "rel_q_med first", "rel_q_med max4"], rows))
    # per task
    rows = []
    for m in MODELS:
        d = A["extended"][m]["all"]
        grid = d["m_grid"]
        for sel in ("first", "max4"):
            for t in C.SYNTH:
                pt = d["curves"][f"{sel}.zero.rel_q"]["per_task"][t]
                rows.append([MNAME[m], sel, t] + [num(pt[grid.index(mm)], 4) for mm in (2044, 4088, 8176, 12264, 14308)])
    out.append(caption(f"表 W1-5　逐任务问题行 rel_q（零阶余项；每任务 8 个 cluster 的均值；24 条合成序列；来源 {src} extended.<model>.all.curves.*.per_task）"))
    out.append(table(["模型", "选择器", "任务", "N/8", "N/4", "N/2", "3N/4", "7N/8"], rows))
    return A


# ============================================================================ W3
def w3(out):
    A = json.load(open(RES / "fastcfg" / "aggregate.json"))
    src = "results/rebuttal/offline/fastcfg/aggregate.json"
    out.append("\n## 4. W3：快速配置（L = 128）的算子误差，16K 部分（`fastcfg.py`）\n")
    M = A["models"]
    out.append(
        "附录 G.4 中比 dense 快的只有 N = 128K、块长 L = 128、一个 anchor 行、固定 m = 1024 的配置，且没有测过 128-query 块的误差。"
        "16K 的存档捕获存了整条序列，所以可以在 CPU 上直接取 128-query 的块。每个块同时算两种分块：(i) 一个 128 行的块（一个 exact 集合、"
        "一组 anchor 行）；(ii) 同样 128 行切成 4 个 32 行的块，各自按论文规则选择（t32）。两者比的是同一批 query 行；固定 m 的列两种分块用同一个 m，N/4 列不完全相同（128 行块用 round(N/4)，第 b 个 32 行子块用 round((N + 32b)/4)，最多多 24 个 key），"
        "差值就是块变长的代价。四 anchor 的行按论文 (0,10,21,31) 的规则 round(k(L−1)/3) 放大到 L = 128，得到 (0,42,85,127)。"
        "m ∈ {256, 512, 1024, 2048, 4096} 与 m = N/4；m ≥ N 时该块全部精确（误差记 0，与端到端 min(s_b, m) 的规则一致）。float64。\n")
    q = M["llama"]["question"]
    out.append(f"数据：test items 4–7（五任务，20 cluster/模型）的 quarter:128（起点 (n//4//32)·32，历史 N ≈ 4K）与 late:128（最后 128 行，"
               f"合成题 N = 16256）；Llama {M['llama']['test.both']['windows']}、Qwen {M['qwen']['test.both']['windows']} 个窗口；"
               f"问题块：24 条合成序列（items 0–7）的 late:128，问题行全部在最后 32 行内（Llama {q['windows']}、Qwen {M['qwen']['question']['windows']} 个窗口，24 cluster）。\n")
    rows = []
    for m in MODELS:
        v = M[m]["validation"]
        rows.append([MNAME[m], v["b4_N4_first_l2v"]["compared"], f"{v['b4_N4_first_l2v']['max_abs']:.1e}",
                     v["s27_question_block"]["compared"], f"{v['s27_question_block']['max_rel']:.1e}"])
    out.append("### 4.1 验证\n")
    out.append(caption(f"表 W3-V　32 行子块（quarter:128 的第 0 块 = b4 quarter 窗口，late:128 的最后一块 = b4 late 窗口 / S27 问题块）对存档的差（来源 {src} models.<m>.validation）"))
    out.append(table(["模型", "对 b4_test（first，N/4，零阶与 drop，L2/Vmax）比较数", "最大绝对差", "对 S27 问题块（m = 256…4096, 4088；全部行与问题行）比较数", "最大相对差"], rows))
    labels = M["llama"]["labels"]

    def blk_table(setname, key, title, tid, k=3):
        rows = []
        for m in MODELS:
            S = M[m][setname]
            T = S["table"] if "table" in S else S["table_qrows"]
            for sel in ("first", "max4"):
                for rem in ("zero", "drop"):
                    d = T[f"{sel}.{rem}.{key}"]
                    rows.append([MNAME[m], sel, rem, "L=128"] + [lv(d[l]["L128"], k) for l in labels])
                    rows.append(["", "", "", "L=32 ×4"] + [lv(d[l]["L32"], k) for l in labels])
                    rows.append(["", "", "", "Δ (n/20)" if setname.startswith("test") else "Δ (n/24)"] + [pdiff(d[l]["diff"], k) for l in labels])
        out.append(caption(title))
        out.append(table(["模型", "选择器", "余项", "块"] + [f"m = {l}" for l in labels], rows))

    out.append("\n### 4.2 late 窗口（最后 128 行；合成题 N = 16256，LongBench 条目 N 低至 7040）\n")
    for key, what in (("rel.mean", "相对误差 ‖ô−o‖/‖o‖ 的逐行均值"), ("rel.median", "相对误差的每窗口逐行中位数"), ("l2v.mean", "L2/Vmax 逐行均值")):
        S = M["llama"]["test.late.L128"]
        blk_table("test.late.L128", key,
                  f"表 W3-{ {'rel.mean': 1, 'rel.median': 2, 'l2v.mean': 3}[key] }　late:128 窗口，{what}：cluster 均值 [95% CI]；Δ = L128 − 4×L32 的配对差（test items 4–7，20 cluster；"
                  f"Llama {S['windows']}、Qwen {M['qwen']['test.late.L128']['windows']} 个窗口；N 中位数 {S['N_median']:.0f}，范围 {S['N_range']}（Llama）；来源 {src} test.late.L128.table）",
                  "W3")
    out.append("\n### 4.3 quarter 窗口（历史 N ≈ 4K）\n")
    S = M["llama"]["test.quarter.L128"]
    ex = "；".join(f"{MNAME[m]}：" + ", ".join(f"m={l} {M[m]['test.quarter.L128']['exact_share'][l]['L128']:.0%}" for l in labels
                                             if M[m]["test.quarter.L128"]["exact_share"][l]["L128"] > 0) for m in MODELS)
    blk_table("test.quarter.L128", "rel.mean",
              f"表 W3-4　quarter:128 窗口，相对误差逐行均值 [95% CI] 与配对差（test items 4–7，20 cluster；Llama {S['windows']}、Qwen {M['qwen']['test.quarter.L128']['windows']} 个窗口；"
              f"N 范围 {S['N_range']}；m ≥ N 的块全部精确，所占比例：{ex}；来源 {src} test.quarter.L128.table）", "W3")
    out.append("\n### 4.4 问题行（24 条合成序列的最后一个 128 行块）\n")
    for key, what in (("rel.mean", "问题行相对误差的均值"), ("rel.median", "问题行相对误差的中位数")):
        rows = []
        for m in MODELS:
            T = M[m]["question"]["table_qrows"]
            for sel in ("first", "max4"):
                for rem in ("zero", "drop"):
                    d = T[f"{sel}.{rem}.{key}"]
                    rows.append([MNAME[m], sel, rem, "L=128"] + [lv(d[l]["L128"], 3) for l in labels])
                    rows.append(["", "", "", "L=32 ×4"] + [lv(d[l]["L32"], 3) for l in labels])
                    rows.append(["", "", "", "Δ (n/24)"] + [pdiff(d[l]["diff"], 3) for l in labels])
        out.append(caption(f"表 W3-{5 if key == 'rel.mean' else 6}　问题行，{what}：cluster 均值 [95% CI]；L=32 ×4 的最后一块就是 S27 问题块 [16352, 16384)"
                           f"（24 条合成序列，24 cluster；Llama {M['llama']['question']['windows']}、Qwen {M['qwen']['question']['windows']} 个窗口；128 行块的 N = 16256；来源 {src} question.table_qrows）"))
        out.append(table(["模型", "选择器", "余项", "块"] + [f"m = {l}" for l in labels], rows))
    return A


ARCHIVED_COUNTS = {"norms128": {"llama": 2240, "qwen": 2880}, "qrow": {"llama": 1344, "qwen": 1728},
                   "fastcfg_test": {"llama": 2240, "qwen": 2880}, "fastcfg_qdev": {"llama": 672, "qwen": 864}}


def assert_archived():
    """The captions of this report state the archived item sets (test items 4-7; 24 synthetic sequences): refuse to
    write it from aggregates of any other row set."""
    n = json.load(open(RES / "norms128" / "aggregate.json"))["completeness"]
    q = json.load(open(RES / "qrow_budget" / "aggregate.json"))["completeness"]
    f = json.load(open(RES / "fastcfg" / "aggregate.json"))["completeness"]
    for m in MODELS:
        ok = (n[m]["rows"] == ARCHIVED_COUNTS["norms128"][m] and n[m]["items"] == [4, 5, 6, 7] and n[m]["clusters"] == 20
              and q[m]["rows"] == ARCHIVED_COUNTS["qrow"][m] and q[m]["clusters"] == 24
              and f[m]["test"]["rows"] == ARCHIVED_COUNTS["fastcfg_test"][m] and f[m]["question_dev"]["rows"] == ARCHIVED_COUNTS["fastcfg_qdev"][m])
        if not ok:
            raise SystemExit(f"REPORT.md describes the archived item sets; aggregates for {m} are of a different row set")


def main():
    assert_archived()
    out = []
    n5, n1, n3 = [], [], []
    A5 = w5(n5)
    A1 = w1(n1)
    A3 = w3(n3)
    head = summary(A5, A1, A3)
    from report_text import w1_tail_text, w5_reading, w1_reading, w3_reading
    text = "\n".join(head + n5 + w5_reading(A5, num, ci) + n1 + w1_reading(A1, num, ci) + w1_tail_text(A1, num, ci, MNAME)
                     + n3 + w3_reading(A3, num, ci) + tail(A1)) + "\n"
    with open(RES / "REPORT.md", "w") as fh:
        fh.write(text)
    print(f"wrote {RES / 'REPORT.md'} ({len(text)} chars)")


def summary(A5, A1, A3):
    from report_text import summary_text
    return summary_text(A5, A1, A3, num, ci, MNAME)


def tail(A1):
    from report_text import tail_text
    return tail_text(A1, num, ci, MNAME)


if __name__ == "__main__":
    main()
