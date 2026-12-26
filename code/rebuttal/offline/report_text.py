"""Chinese text of REPORT.md (summary at the top; e2e evidence, commands, runtime and limits at the end).
Numbers are read from the aggregate JSON passed in; quotations from the paper give tex/appendix.tex line numbers."""
from __future__ import annotations

import json

import common as C

F = "f0.007812"
GATE = f"gate.anchor_mass.{F}.anchor_only"


def summary_text(A5, A1, A3, num, ci, MNAME):
    P = {m: A5["models"][m]["paired"] for m in ("llama", "qwen")}
    Lv = {m: A5["models"][m]["levels"] for m in ("llama", "qwen")}
    Cl = {m: A5["models"][m]["closure"] for m in ("llama", "qwen")}

    def pd(m, meas, cid, k=4):
        d = P[m][meas][cid]
        return f"{num(d['diff'], k, True)} {ci(d['ci95'], k, True)}（{d['side']}/20）"

    def me(part, m, key, t, s="all"):
        d = A1[part][m][s]["m_eps"][key][t]
        if d["m_over_N"] is None:
            return "网格内达不到"
        c = d["ci95_over_N"]
        return f"{num(d['m_over_N'], 3)}N [{num(c[0], 3)}, {'∞' if c[1] is None else num(c[1], 3)}]"

    M3 = A3["models"]

    def f3(m, setname, key, lab, part="L128", k=3):
        T = M3[m][setname]["table"] if "table" in M3[m][setname] else M3[m][setname]["table_qrows"]
        d = T[key][lab][part]
        return f"{num(d['mean'], k)} {ci(d['ci95'], k)}"

    def f3d(m, setname, key, lab, k=3):
        T = M3[m][setname]["table"] if "table" in M3[m][setname] else M3[m][setname]["table_qrows"]
        d = T[key][lab]["diff"]
        return f"{num(d['diff'], k, True)} {ci(d['ci95'], k, True)}（{d['side']}/{d['clusters']}）"

    MEAS10 = ("vmax", "vmax_med", "onorm", "onorm_med", "onorm_trim", "onorm_fro", "onorm_pool", "rms", "rms_med", "raw")

    def holds(cid):
        """(measures with the L2/Vmax sign and CI excluding 0, of 10; min items on that side; min tasks 4/4 count)."""
        out = []
        for m in ("llama", "qwen"):
            ref = P[m]["vmax"][cid]["diff"]
            ok = [x for x in MEAS10 if P[m][x][cid]["diff"] * ref > 0 and (P[m][x][cid]["ci95"][0] > 0 or P[m][x][cid]["ci95"][1] < 0)]
            side = min(P[m][x][cid]["side"] for x in MEAS10)
            task_all = all(t["side"] == t["clusters"] for x in MEAS10 for t in P[m][x][cid]["per_task"].values())
            out.append((len(ok), side, task_all))
        return out

    def drange(m, setname, key, tab="table"):
        T = M3[m][setname][tab][key]
        ex = M3[m]["test.late.L128"]["exact_share"] if setname.startswith("test") else None
        vals = [T[l]["diff"]["diff"] for l in T if not (setname.startswith("test") and M3[m][setname]["exact_share"][l]["L128"] > 0)]
        return f"{num(min(vals), 3, True)} 到 {num(max(vals), 3, True)}"

    v5 = A5["validation"]
    max_b4 = max(max(v["max_abs"] for k, v in v5[s][m]["per_key"].items() if k.startswith("vmax.") and ("f0.125" not in k))
                 for s in v5 for m in ("llama", "qwen"))
    L = []
    L.append("# 离线分析报告：YQb5 W5 / W1 / W3（存档捕获，CPU）\n")
    L.append("写于 2026-11-12。只读存档捕获 `iclr.rank/data/captures/{llama,qwen}`、存档元数据与结果行；新代码在 `code/rebuttal/offline/`，"
             "结果在 `results/rebuttal/offline/`。没有用 GPU，没有修改或在原处运行任何存档脚本。所有表格由 `code/rebuttal/offline/make_report.py` "
             "从三个 `aggregate.json` 生成。\n")
    L.append("## 0. 结论摘要\n")
    L.append("**W5（output-relative error 下的排序）**")
    L.append(f"- 验证：全部 L2/Vmax 键（P2、diag、global、zero-order tilt、gate N/128 与 N/64 的零阶 / drop / P2 余项、逐 query top-k、gate N/16）逐窗与存档 `results/b4_test`、`results/round2/T6/t6a`、"
             f"`results/round1/S41/norms_test`、`results/round1/S20/b0_test` 的差 ≤ {max_b4:.1e}（要求 ≤ 1e-5；附加臂 gate N/8 有 1 个窗口因第 512/513 个 anchor 权重精确相等而差 2.0e-5）；论文里的 L2/Vmax 数字全部按四位小数复现"
             f"（gate+零阶 − P2：{pd('llama', 'vmax', 'gate-P2')} / {pd('qwen', 'vmax', 'gate-P2')}；闭合 g = {num(Cl['llama']['vmax'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)} / "
             f"{num(Cl['qwen']['vmax'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)}）。")
    h = holds("gate-P2")
    L.append(f"- **gate 对 P2：10 种度量/汇总中同号且区间不含 0 的个数 Llama {h[0][0]}/10、Qwen {h[1][0]}/10；同号 item 数最少 {h[0][1]}/20、{h[1][1]}/20；"
             f"五个任务在所有度量下都是 4/4：{'是' if h[0][2] and h[1][2] else '否'}。** 相对误差（逐行均值）："
             f"Llama {pd('llama', 'onorm', 'gate-P2')}，Qwen {pd('qwen', 'onorm', 'gate-P2')}；pool 版本 {pd('llama', 'onorm_pool', 'gate-P2')} / "
             f"{pd('qwen', 'onorm_pool', 'gate-P2')}。gate128_p2 的闭合比例在相对误差下为 {num(Cl['llama']['onorm'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)} / "
             f"{num(Cl['qwen']['onorm'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)}（pool {num(Cl['llama']['onorm_pool'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)} / "
             f"{num(Cl['qwen']['onorm_pool'][f'gate.anchor_mass.{F}.local8_p2']['value'], 3)}）。")
    hz, hd = holds("gate-own.zero"), holds("gate-own.drop")
    L.append(f"- **gate 对逐 query 选择（同一 m、同一余项）：逐 query 更好。同号且区间不含 0 的度量数：零阶 {hz[0][0]}/10、{hz[1][0]}/10，drop {hd[0][0]}/10、{hd[1][0]}/10；"
             f"同号 item 最少 {min(hz[0][1], hz[1][1], hd[0][1], hd[1][1])}/20；所有任务 4/4：{'是' if all(x[2] for x in hz + hd) else '否'}。** 零阶余项、N/128，相对误差："
             f"{pd('llama', 'onorm', 'gate-own.zero')} / {pd('qwen', 'onorm', 'gate-own.zero')}；drop：{pd('llama', 'onorm', 'gate-own.drop')} / "
             f"{pd('qwen', 'onorm', 'gate-own.drop')}。")
    L.append(f"- **不稳的地方（必须如实说）：** (1) 预注册的混合比较 gate+零阶 − 逐 query+drop（正文已不引用）在 Llama 上**变号**：L2/Vmax {pd('llama', 'vmax', 'gate.zero-own.drop')}，"
             f"相对误差逐行均值 {pd('llama', 'onorm', 'gate.zero-own.drop')}、逐窗中位数 {pd('llama', 'onorm_med', 'gate.zero-own.drop')}、截尾 {pd('llama', 'onorm_trim', 'gate.zero-own.drop')}，"
             f"即在相对误差下 gate+零阶反而略好；pool {pd('llama', 'onorm_pool', 'gate.zero-own.drop')} 与 Frobenius 版本不变号；L2/Vmax 的逐窗中位数也只是打平（{pd('llama', 'vmax_med', 'gate.zero-own.drop')}），说明 L2/Vmax 均值上的差来自误差大的尾部行。FWE 推动了变号（表 W5-7）。Qwen 在所有版本下不变号。"
             f"N/64（与 S41 相同）下 Llama 逐行均值为 {pd('llama', 'onorm', 'gate64.zero-own64.drop')}，区间含 0。"
             f" (2) \"gate 在 N/16 与 N/8 之间追上 N/128 的逐 query 选择\"依赖汇总方式：按逐行均值（L2/Vmax、RMS、绝对误差）与 pool 成立；按逐窗中位数，即使是 L2/Vmax，N/16 处也已打平"
             f"（{pd('llama', 'vmax_med', 'gate16-own128.zero')} / {pd('qwen', 'vmax_med', 'gate16-own128.zero')}）；相对误差逐行均值下 Llama 的 gate 在 N/16 已更好"
             f"（{pd('llama', 'onorm', 'gate16-own128.zero')}），Qwen 也略好（{pd('qwen', 'onorm', 'gate16-own128.zero')}）；Frobenius 版本下 Qwen 在 N/8 仍打平"
             f"（{pd('qwen', 'onorm_fro', 'gate8-own128.zero')}）。")
    L.append("- 哪个相对误差版本更可信：见 2.5 节。简述：对\"输出改变了多少\"，pool（Σ‖ô−o‖/Σ‖o‖）最贴切；逐窗中位数是\"典型一行\"的稳健概括；"
             "逐行均值把 ‖o‖ 小的行权重拉高。本数据里 10% 截尾均值只比逐行均值低 4–11%（表 W5-9），所以不是少数极端行在支配，而是 ‖o‖ 小的行普遍误差大"
             f"（P2 的逐行均值比 pool 高 {Lv['llama']['onorm']['local.r8.p2']['mean'] / Lv['llama']['onorm_pool']['local.r8.p2']['mean'] - 1:.0%} / "
             f"{Lv['qwen']['onorm']['local.r8.p2']['mean'] / Lv['qwen']['onorm_pool']['local.r8.p2']['mean'] - 1:.0%}，gate 只高 "
             f"{Lv['llama']['onorm'][GATE]['mean'] / Lv['llama']['onorm_pool'][GATE]['mean'] - 1:.0%} / {Lv['qwen']['onorm'][GATE]['mean'] / Lv['qwen']['onorm_pool'][GATE]['mean'] - 1:.0%}）。"
             "回复里只陈述在所有版本下都成立的排序。")
    L.append("- 附录 Table 27（`tex/appendix.tex:1503`）的说明\"the other operators were stored in L2/Vmax only\"与存档不符：S41 早已在 N/64 存了 gate、P2、逐 query top-k 的 onorm/rms/raw。修订稿应改为引用本次 N/128 的结果。\n")
    L.append("**W1（问题行误差对预算的整条曲线；固定目标网格）**")
    L.append(f"- 验证：在存档网格点上，新扫描与 S27 `per_window.jsonl` 的逐窗最大相对差 {A1['validation']['llama']['per_window_max_rel']:.1e} / {A1['validation']['qwen']['per_window_max_rel']:.1e}，"
             f"与 `a_curves` 的均值最大差 {A1['validation']['llama']['a_curves_max_abs_diff_mean']:.1e} / {A1['validation']['qwen']['a_curves_max_abs_diff_mean']:.1e}（都是存档 6–7 位有效数字的舍入，≤ 1e-6）；"
             f"m = N 时误差最大 {A1['validation']['llama']['m_eq_N_max_rel']:.0e}（精确）。")
    L.append(f"- 注意目标的来源：S27 在扫描前固定的 .05 是参照端到端 m = N/4 时的问题行误差选的（`results/round1/S27/prereg.json` eps_grid.rationale），"
             "所以 .05 **不是**与 N/4 无关的目标；与 N/4 无关的证据是整条误差–m 曲线和整个固定目标网格 {.20, .15, .10, .075, .05, .03}。")
    L.append(f"- 存档网格（m ≤ N/4）上，S27 扫描前固定的目标 .05（按端到端问题行误差选定）：四 anchor（max4）零阶在 Llama 上**网格内达不到**（N/4 处 .058），Qwen {me('archived', 'qwen', 'max4.zero.rel_q', '0.05')}；"
             "单 anchor 在两模型上都达不到。固定网格 .20/.15/.10/.075/.05/.03 的完整结果见表 W1-1。")
    L.append(f"- 延伸到 m = 7N/8 后（零阶，24 条序列）：max4 达到 .10 / .075 / .05 / .03 分别要 Llama {me('extended', 'llama', 'max4.zero.rel_q', '0.1')}、"
             f"{me('extended', 'llama', 'max4.zero.rel_q', '0.075')}、{me('extended', 'llama', 'max4.zero.rel_q', '0.05')}、{me('extended', 'llama', 'max4.zero.rel_q', '0.03')}；"
             f"Qwen {me('extended', 'qwen', 'max4.zero.rel_q', '0.1')}、{me('extended', 'qwen', 'max4.zero.rel_q', '0.075')}、{me('extended', 'qwen', 'max4.zero.rel_q', '0.05')}、"
             f"{me('extended', 'qwen', 'max4.zero.rel_q', '0.03')}。单 anchor（first）达到 .05 要 Llama {me('extended', 'llama', 'first.zero.rel_q', '0.05')}、Qwen {me('extended', 'qwen', 'first.zero.rel_q', '0.05')}，"
             "即一半以上的历史。所有点的 bootstrap 删失比例为 0。")
    L.append("- 读法：问题行误差随 log m 平滑下降，在 N/4 处没有拐点；所需预算完全由目标决定（.10 约 N/10，.05 约 .23–.29N，.03 约 .36–.43N，四 anchor）。"
             "\"大约四分之一的历史\"只在目标取 .05 左右（恰好接近端到端 N/4 时的误差）时成立；建议改写为曲线加\"在相对误差 .05 处\"的限定，并给出单 anchor 需要 > N/2。")
    L.append("- 端到端证据（不依赖算子层目标）：把四 anchor 的预算从 N/4 减到 N/8，总分掉 4.3 分 [−9.6, +0.4]（Llama）与 11.7 分 [−15.8, −7.7]（Qwen）（`tex/appendix.tex:1588`），"
             "NIAH 从 .950/.850 掉到 .750/.425；N/32 再降到 .200/.050。高于 N/4 的只有 drop 臂 71N/256 与单 anchor 因果臂 11N/32，后者在 Qwen 上仍掉 25.7 分（E4）。"
             "没有任何端到端运行检验过四 anchor、m > 71N/256 的预算。详见 3.5 节。\n")
    L.append("**W3（快速配置 L = 128 的精度，16K 部分）**")
    lab = "1024"
    L.append(f"- 验证：32 行子块与存档 b4（N/4，first，L2/Vmax）最大差 {M3['llama']['validation']['b4_N4_first_l2v']['max_abs']:.1e} / {M3['qwen']['validation']['b4_N4_first_l2v']['max_abs']:.1e}；"
             f"与 S27 问题块的最大相对差 {M3['llama']['validation']['s27_question_block']['max_rel']:.1e} / {M3['qwen']['validation']['s27_question_block']['max_rel']:.1e}（舍入）。")
    L.append(f"- 计时中比 dense 快的配置（L = 128、一个 anchor 行、m = 1024、零阶余项）在 16K 的 late 窗口上（最后 128 行；合成题 N = 16256，LongBench 条目 N 低至 7040），相对误差逐行均值为 "
             f"Llama {f3('llama', 'test.late.L128', 'first.zero.rel.mean', lab)}、Qwen {f3('qwen', 'test.late.L128', 'first.zero.rel.mean', lab)}；"
             f"同样的行用 32 行块为 {f3('llama', 'test.late.L128', 'first.zero.rel.mean', lab, 'L32')} / {f3('qwen', 'test.late.L128', 'first.zero.rel.mean', lab, 'L32')}；"
             f"块变长的代价 Δ = {f3d('llama', 'test.late.L128', 'first.zero.rel.mean', lab)} / {f3d('qwen', 'test.late.L128', 'first.zero.rel.mean', lab)}。"
             f"中位数 {f3('llama', 'test.late.L128', 'first.zero.rel.median', lab)} / {f3('qwen', 'test.late.L128', 'first.zero.rel.median', lab)}；"
             f"L2/Vmax {f3('llama', 'test.late.L128', 'first.zero.l2v.mean', lab)} / {f3('qwen', 'test.late.L128', 'first.zero.l2v.mean', lab)}。")
    L.append(f"- 问题行（24 条合成序列）：同一配置 {f3('llama', 'question', 'first.zero.rel.mean', lab)} / {f3('qwen', 'question', 'first.zero.rel.mean', lab)}，32 行块 "
             f"{f3('llama', 'question', 'first.zero.rel.mean', lab, 'L32')} / {f3('qwen', 'question', 'first.zero.rel.mean', lab, 'L32')}。四 anchor 行放大到 (0,42,85,127) 后，"
             f"128 行块的代价更大：late 窗口 Δ = {f3d('llama', 'test.late.L128', 'max4.zero.rel.mean', lab)} / {f3d('qwen', 'test.late.L128', 'max4.zero.rel.mean', lab)}，"
             f"问题行 Δ = {f3d('llama', 'question', 'max4.zero.rel.mean', lab)} / {f3d('qwen', 'question', 'max4.zero.rel.mean', lab)}。")
    L.append(f"- 读法：在 16K，快配置的误差约 .14，是 .05 目标的近 3 倍。块变长的代价 Δ（L128 − 32 行块，相对误差均值，跨 m）在 late 窗口：单 anchor 零阶 "
             f"Llama {drange('llama', 'test.late.L128', 'first.zero.rel.mean')}、Qwen {drange('qwen', 'test.late.L128', 'first.zero.rel.mean')}；四 anchor "
             f"{drange('llama', 'test.late.L128', 'max4.zero.rel.mean')}、{drange('qwen', 'test.late.L128', 'max4.zero.rel.mean')}。问题行：单 anchor "
             f"{drange('llama', 'question', 'first.zero.rel.mean', 'table_qrows')}、{drange('qwen', 'question', 'first.zero.rel.mean', 'table_qrows')}（Qwen 上几乎无差别），四 anchor "
             f"{drange('llama', 'question', 'max4.zero.rel.mean', 'table_qrows')}、{drange('qwen', 'question', 'max4.zero.rel.mean', 'table_qrows')}。"
             f"m = 4096 时单 anchor（late 窗口）仍为 {f3('llama', 'test.late.L128', 'first.zero.rel.mean', '4096')} / {f3('qwen', 'test.late.L128', 'first.zero.rel.mean', '4096')}。"
             "128K 部分需要 GPU（另一个 agent 负责），`fastcfg.py` 在长捕获上不改代码即可运行。\n")
    L.append("## 1. 共同设定\n")
    L.append("- 捕获：`<archive>/data/captures/{llama,qwen}/<task>_<seq>.L<layer>.pt`（post-RoPE Q/K/V，bf16，整条序列，头 0 与 H_q/2）；"
             "几何（只有 W5 需要）：`iclr.rank/data/geometry_compact.npz`；问题起点（W1、W3）：`QROW_META=llama=iclr.rank/data/wl/fd_llama3b_16k/meta.json,"
             "qwen=iclr.rank/data/wl/fd_qwen8b_16k/meta.json`，扫描前 `qrow_budget.py preflight` 逐条核对 capture → .npy → meta 的哈希（48/48 通过）。")
    L.append("- 驱动：`code/anchor/capsweep.py sweep`（只 import，不改），每个分析是一个 capsweep 分析器；`nice -n 10`，6 个单线程 worker。")
    L.append("- 统计：capagg（b4）口径与 `multi_cluster_boot`；W1 的 m_ε 用 S27 `b6_aggregate.m_eps_batch`（import）。区间都是任务内 cluster bootstrap，"
             "每任务只有 4（test）或 8 个 item，论文附录 A 已说明这类区间宜看作描述性的。")
    L.append("- 单元测试 `code/rebuttal/offline/tests_offline.py`：norms128 与 `b4_confirm.analyze`、`b7_covariation_norms.analyze` 在同一窗口上逐位相等；"
             "`gatecore.gate_outputs` 与存档 `b6_budget_scaling.gate_outputs` 逐位相等，与直接掩码 softmax 差 ≤ 3e-15（含 m = N、L = 128、分块 gather）。\n")
    return L


def w1_tail_text(A1, num, ci, MNAME):
    L = []
    L.append("\n### 3.5 端到端任务分数：N/4 以外的预算（存档结果，原文位置）\n")
    rows = [
        ["4 anchors, m = N/8（零阶）", "−.062 [−.123, −.005]；NIAH .750", "−.147 [−.189, −.107]；NIAH .425", "E5 对 exact；rel_q .101 / .083",
         "tab:app_e2e_breakdown，`tex/appendix.tex:1617,1627`（逐任务 1650, 1664）；`results/e2e_r2/fd_{llama3b,qwen8b}_16k/summary.md`"],
        ["同上，对 4 anchors N/4", "掉 4.3 分 [−9.6, +0.4]", "掉 11.7 分 [−15.8, −7.7]", "E5，配对（区间为差值 N/8 − N/4）", "`tex/appendix.tex:1588`（Budget and remainder 段）"],
        ["4 anchors, drop, m = N/8", "−.069 [−.131, −.009]", "−.134 [−.174, −.092]", "E5 对 exact", "`tex/appendix.tex:1618,1628`；同上 summary.md"],
        ["4 anchors, m = N/32", "−.213 [−.273, −.155]；NIAH .200", "−.276 [−.323, −.228]；NIAH .050", "E5 对 exact；rel_q .197 / .183", "`tex/appendix.tex:1619,1629`"],
        ["4 anchors, tail τ = .05（自适应，成本 .423 / .431）", "−.047 [−.097, +.002]", "−.088 [−.134, −.039]", "E5；比 N/4 差且更贵", "`tex/appendix.tex:1620,1630,1590`"],
        ["早期单 anchor 运行：m = N/128, N/32（零阶与 drop）, N/8", "全部比 exact 低 23 分以上", "同左", "总分", "`tex/appendix.tex:1592`，tab:app_e2e_same_m `1685–1689`；`results/context/e2e_round1/`"],
        ["4 anchors, drop, m = 71N/256（≈ .277N）", "E4 −.038 [−.096, +.021]", "E4 −.044 [−.084, −.009]", "E4 对 exact", "tab:app_e2e_r3 `tex/appendix.tex:1715,1730`；`results/e2e_r3/fd_*/`"],
        ["1 anchor（因果）, m = 11N/32（≈ .344N）", "E4 −.061 [−.130, +.005]", "E4 −.257 [−.307, −.208]", "E4 对 exact", "`tex/appendix.tex:1721,1736`"],
        ["8-query 块（因果）, m = 13N/64", "E4 −.070 [−.137, −.006]", "E4 −.193 [−.248, −.136]", "E4 对 exact", "`tex/appendix.tex:1722,1737`"],
        ["32K/64K：固定 m = 4096 对 N/4", "32K：−6.2 对 −6.2；64K：−30.0 对 −20.0", "32K：−50.0 对 −50.0（截断混杂）", "NIAH/FWE 两任务，分", "tab:app_longcontext `tex/appendix.tex:1840–1846`；`results/e2e_long/`"],
    ]
    L.append(C.md_table(["臂与预算", "Llama-3.2-3B", "Qwen3-8B-Base", "端点", "出处"], rows))
    L.append("\n读法：这些分数与算子层目标无关。它们说明预算从 N/4 降到 N/8 时任务分数明显下降（Qwen 的区间不含 0），N/32 更差；"
             "N/4 本身在开发集上 E5 为 −1.8 / −3.0 分，在新输入上 −7.1 / −8.9 / −20.3 分（tab:e2e(b)，`tex/e2e.tex:43–45`），没有达到 5 分非劣效。"
             "高于 N/4 的端到端证据只有 71N/256（drop）与单 anchor 的 11N/32；没有四 anchor、m ≥ 3N/8 的运行，所以\"多大的预算能保住任务分数\"在端到端上没有答案。"
             "回复可以说：算子层曲线没有在 N/4 处的拐点，端到端上 N/8 明显不够，N/4 是测过的最小的、在开发集上接近 exact 的预算，但不是充分预算。\n")
    L.append("### 3.6 对正文措辞的建议（供作者决定）\n")
    L.append("- 摘要与 §6 的\"about a quarter of the history\"改为：问题行误差随 m 平滑下降（附录新表）；四 anchor 达到相对误差 .10 / .05 / .03 分别约需 N/10、N/4、0.4N，"
             "单 anchor 达到 .05 需要一半以上的历史；端到端上把 N/4 减半会掉分。附录 G.5 的比值 1.00 / 0.97 保留，但说明它是校准而不是独立目标。")
    L.append("- 注意：表 W1-1/W1-2 最后一列（端到端目标）与论文 G.5 的 4064 / 3955 一致（Llama 删失比例 14%，论文为 16%：论文的 d_m_to_target 同时重抽目标，这里固定目标）。\n")
    return L


def tail_text(A1, num, ci, MNAME):
    L = []
    L.append("\n## 5. 在新捕获上运行（给 pod agent）\n")
    L.append("```bash\nS=/path/to/iclr.shadow; cd $S; source code/env.sh; export PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0\n"
             "CAP=/runpod-volume/fs/captures\n"
             "META=llama=$S/data/wl_fresh/fd_llama3b_16k_fresh/meta.json,qwen=$S/data/wl_fresh/fd_qwen8b_16k_fresh/meta.json,mistral=$S/data/wl_fresh/fd_mistral7b_16k_fresh/meta.json\n"
             "OUT=/runpod-volume/fs/out/offline\n"
             "# W5（float32，需要含 Mistral 键的几何）\n"
             "CAPTURES=$CAP GEOMETRY=/runpod-volume/fs/geometry_fresh.npz MODELS=llama,qwen,mistral SEQS=1,2,4,5,6,8,9,11 OUT=$OUT/norms128 WORKERS=8 bash code/rebuttal/offline/run_norms128.sh\n"
             "# W1（float64；preflight 不通过会直接退出）\n"
             "CAPTURES=$CAP QROW_META=$META MODELS=llama,qwen,mistral SEQS=1,2,4,5,6,8,9,11 OUT=$OUT/qrow WORKERS=8 bash code/rebuttal/offline/run_qrow.sh\n"
             "# W3，16K\n"
             "CAPTURES=$CAP QROW_META=$META MODELS=llama,qwen,mistral SEQS=1,2,4,5,6,8,9,11 PART=test OUT_ROOT=$OUT/fastcfg WORKERS=8 bash code/rebuttal/offline/run_fastcfg.sh\n"
             "# W3，128K（Llama，合成 NIAH/VT/FWE；同一个分析器）\n"
             "CAPTURES=$CAP128 QROW_META=llama=/path/to/data/wl/fd_llama3b_128k/meta.json MODELS=llama SEQS=0,1,2,3,4,5,6,7 TASKS=fwe,niah,vt PART=test OUT_ROOT=$OUT/fastcfg128k WORKERS=4 bash code/rebuttal/offline/run_fastcfg.sh\n"
             "# 聚合\n"
             "# 聚合：条目集合从不默认，必须给 prereg（或 --items/--tasks/--expect）；不完整就报错退出\n"
             "P=code/rebuttal/fresh_struct/prereg.json\n"
             "python3 code/rebuttal/offline/agg_norms128.py --prereg $P --collection setA --models llama,qwen,mistral --sweep $OUT/norms128 --out $OUT/norms128.agg\n"
             "python3 code/rebuttal/offline/agg_qrow.py --prereg $P --collection setA --models llama,qwen,mistral --sweep $OUT/qrow --out $OUT/qrow.agg\n"
             "python3 code/rebuttal/offline/agg_fastcfg.py --prereg $P --collection setA --models llama,qwen,mistral --root $OUT/fastcfg --out $OUT/fastcfg.agg\n"
             "# 或一次做完三项、两个集合：agg_fresh_offline.py --root <pod out> --prereg $P --out <dir>\n```\n")
    L.append("等价的裸命令：`python3 code/anchor/capsweep.py sweep --analyzer fastcfg=code/rebuttal/offline/fastcfg.py:analyze --captures $CAP --geometry none "
             "--models llama --seqs 0,...,7 --tasks fwe,niah,vt --windows quarter:128,late:128 --dtype float64 --out <新目录>`（W1 换成 `qrow=…/qrow_budget.py:analyze --windows late`，"
             "W5 换成 `norms128=…/norms128.py:analyze --geometry <npz> --dtype float32 --windows quarter,late`）。GPU 上加 `DEVICE=cuda WORKERS=1`。"
             "新条目与开发条目同名（niah_1 等），必须用独立的 captures 根目录，并让 QROW_META 指向对应的 wl_fresh meta；preflight 会拦下张冠李戴（已测）。"
             "fastcfg 在 128K 上需要 QROW_META 才有问题行指标；没有也能跑（只有全部行的指标）。\n")
    L.append("## 6. 运行时间（本机 16 线程共享 CPU，6 个 worker，nice 10）\n")
    L.append(C.md_table(["扫描", "窗口", "墙钟", "每 1000 窗口"],
                        [["norms128（float32，test，quarter+late）", "5120", "138 s", "27 s"],
                         ["fastcfg test（float64，quarter:128+late:128）", "5120", "177 s", "35 s"],
                         ["fastcfg 问题块 dev（float64，late:128，N ≈ 16K）", "1536", "207 s", "135 s"],
                         ["qrow_budget（float64，late，网格到 m = N，含逐 query 排序）", "3072", "661 s", "215 s"]]))
    L.append("\n单线程每窗口：norms128 0.09 s，fastcfg 0.16 s，qrow_budget 0.85 s。128K 时 fastcfg 每窗口的开销约按 N 线性增长。\n")
    L.append("## 7. 局限\n")
    L.append("- 全部是存档的 20 个 test item（W5、W3）或 24 条合成序列（W1、W3 问题块），两个固定头，NIAH/VT 的 filler 高度重合（审稿人 W4）；区间只描述这些 item 的重抽。")
    L.append("- W5 用 float32（与论文同精度）。onorm 在 ‖o‖ 很小的行上会放大舍入差（与 S41 逐窗最大差 3.5e-4），16 个窗口的 float64 复算显示窗口均值差 ≤ 3e-6，"
             "cluster 均值上的 float32 差 ≤ 5e-7，比离 0 最近的区间端点（Llama 混合比较逐行均值的上端 −.0002）小约 400 倍，不影响任何符号判断。")
    L.append("- W1、W3 的误差是算子层、对 float64 dense 的误差，不含各层误差在残差流中的累积；端到端的问题行误差是对各层自身（已被扰动的）输入。")
    L.append("- W3 只覆盖 16K；论文的快配置在 128K，误差随历史长度变化（附录 G.5：m = 1024 时 128K 的 filler 误差是 16K 的 1.27 倍），16K 的数字不能直接外推。\n")
    return L


def w5_reading(A5, num, ci):
    Lv = {m: A5["models"][m]["levels"] for m in ("llama", "qwen")}
    P = {m: A5["models"][m]["paired"] for m in ("llama", "qwen")}
    MN = {"llama": "Llama-3.2-3B", "qwen": "Qwen3-8B-Base"}
    arms = [("local.r8.p2", "local r8 P2"), (GATE, "gate N/128 + 零阶"), (f"gate.anchor_mass.{F}.local8_p2", "gate128_p2"),
            (f"gate.query_own_topk.{F}.drop", "逐 query N/128 + drop"), (f"gate.query_own_topk.{F}.anchor_only", "逐 query N/128 + 零阶")]
    rows = []
    for m in ("llama", "qwen"):
        for a, lab in arms:
            base = Lv[m]["onorm"][a]["mean"]
            rows.append([MN[m], lab, num(base, 3)] + [f"{num(Lv[m][x][a]['mean'], 3)}（{Lv[m][x][a]['mean'] / base:.2f}）"
                                                     for x in ("onorm_med", "onorm_trim", "onorm_fro", "onorm_pool")])
    L = ["\n### 2.5 哪种相对误差版本更可信\n"]
    L.append("**表 W5-9　相对误差的五种汇总（括号内为对逐行均值的比值；test items 4–7，20 cluster；来源 results/rebuttal/offline/norms128/aggregate.json levels）**\n")
    L.append(C.md_table(["模型", "臂", "逐行均值", "逐窗中位数", "10% 截尾", "Frobenius", "pool Σ‖ô−o‖/Σ‖o‖"], rows))
    tr = [1 - Lv[m]["onorm_trim"][a]["mean"] / Lv[m]["onorm"][a]["mean"] for m in ("llama", "qwen") for a, _ in arms]
    pl = [Lv[m]["onorm_pool"]["local.r8.p2"]["mean"] / Lv[m]["onorm"]["local.r8.p2"]["mean"] for m in ("llama", "qwen")]
    L.append(f"\n- 10% 截尾均值只比逐行均值低 {min(tr):.0%}–{max(tr):.0%}，所以逐行均值并不是被少数几行 ‖o‖≈0 的极端行支配；但它系统地偏向 ‖o‖ 小的行："
             f"这些行（输出向量接近相消）的相对误差普遍更大。P2 受影响最大（pool 是逐行均值的 {pl[0]:.2f} / {pl[1]:.2f}），gate 与逐 query 选择受影响小得多。")
    L.append("- 对\"近似把这一层的输出改变了多少\"，pool 最贴切：它就是绝对误差 ‖ô−o‖ 除以该 item 的平均输出范数，行按 ‖o‖ 加权，不会被近乎相消的行放大；"
             "Frobenius 版本含义相同但先在窗口内平方加权。但要注意：pool 跨层、跨 head 合并后按 task-equal 的 cluster 均值相除，所以由 ‖o‖ 大的层主导（Qwen 窗口平均 ‖o‖ 的 q10 为 .254、中位数 1.97），"
             "不是逐层的相对误差；pool 的闭合比例与绝对误差的闭合比例恒等（归一化在比值里约掉），不算一条独立证据。逐窗中位数是\"典型一行\"的稳健概括。逐行均值与端到端 rel_q 的定义一致，便于对照，但不宜单独用来排序。")
    cl = [A5["models"][m]["closure"][x][f"gate.anchor_mass.{F}.local8_p2"]["value"] for m in ("llama", "qwen")
          for x in ("vmax", "onorm", "onorm_med", "onorm_fro", "onorm_pool", "rms")]
    L.append(f"- 结论按\"在所有版本下都成立\"陈述最安全：gate < P2、逐 query < gate（同 m、同余项）、gate128_p2 闭合 {num(min(cl), 3)}–{num(max(cl), 3)}，满足这一条（表 W5-5、W5-6）。"
             "只在部分版本成立的两条（预注册的混合比较、gate 追上逐 query 的预算）要么不写，要么按度量分别写；"
             "注意这两条连 L2/Vmax 的逐窗中位数也不支持（表 W5-5 的 vmax_med），所以它们不是\"换了归一化\"才不稳，而是取决于是否计入误差大的尾部行。\n")
    L.append("### 2.6 回复可用的要点（W5）\n")
    L.append(f"- 在 m = N/128 的 20 个 test item 上，gate 对 P2、逐 query 对 gate 这两个排序在 L2/Vmax、output-relative（逐行均值、逐窗中位数、截尾、Frobenius、pool）、"
             f"value-RMS 与绝对误差下全部成立，每个比较都是 20/20 个 item、五个任务各 4/4。例如 output-relative（逐行均值）下 gate − P2 = "
             f"{num(P['llama']['onorm']['gate-P2']['diff'], 3, True)} / {num(P['qwen']['onorm']['gate-P2']['diff'], 3, True)}，逐 query 比 gate 低 "
             f"{num(P['llama']['onorm']['gate-own.zero']['diff'], 3)} / {num(P['qwen']['onorm']['gate-own.zero']['diff'], 3)}（零阶余项）。")
    L.append("- 如实说明：output-relative 的逐行均值偏向 ‖o‖ 小的行；在这一汇总下，混合比较（gate+零阶 对 逐 query+drop）在 Llama 上反号，"
             "gate 追上逐 query 所需的预算降到 N/16 或以下；按 pool 汇总则与 L2/Vmax 均值一致；按逐窗中位数（含 L2/Vmax 中位数）两者在 N/16 打平。")
    L.append("- 修订附录 Table 27 的说明（`tex/appendix.tex:1503`）。\n")
    return L


def w1_reading(A1, num, ci):
    E = {m: A1["extended"][m]["all"] for m in ("llama", "qwen")}

    def at(m, key, mm):
        d = E[m]
        return d["curves"][key]["mean"][d["m_grid"].index(mm)]
    L = ["\n**读法（W1 曲线）**\n"]
    L.append(f"- 四 anchor 零阶的问题行误差从 N/8 的 {num(at('llama', 'max4.zero.rel_q', 2044), 3)} / {num(at('qwen', 'max4.zero.rel_q', 2044), 3)}，"
             f"到 N/4 的 {num(at('llama', 'max4.zero.rel_q', 4088), 3)} / {num(at('qwen', 'max4.zero.rel_q', 4088), 3)}、N/2 的 {num(at('llama', 'max4.zero.rel_q', 8176), 3)} / "
             f"{num(at('qwen', 'max4.zero.rel_q', 8176), 3)}、7N/8 的 {num(at('llama', 'max4.zero.rel_q', 14308), 3)} / {num(at('qwen', 'max4.zero.rel_q', 14308), 3)}，"
             "在 log m 上近似直线下降，N/4 不是拐点。单 anchor 在每个 m 上都高得多（N/2 处 "
             f"{num(at('llama', 'first.zero.rel_q', 8176), 3)} / {num(at('qwen', 'first.zero.rel_q', 8176), 3)}）。m = N 时六条曲线都是 1e-15 量级（精确）。")
    L.append(f"- 逐 query 选择在大 m 上 drop 比零阶余项好（Llama N/4：drop {num(at('llama', 'own.drop.rel_q', 4088), 3)} 对 零阶 {num(at('llama', 'own.zero.rel_q', 4088), 3)}）："
             "零阶余项用的是块首 anchor 的倾斜，而问题行的注意力分布与块首行不同；这在 S27 的 N/4 以内已可见，延伸后更明显。")
    diffs = []
    for m in ("llama", "qwen"):
        for key, d in A1["extended"][m]["all"]["m_eps"].items():
            for t, x in d.items():
                y = A1["extended"][m]["test"]["m_eps"][key][t]
                if x["m_over_N"] is not None and y["m_over_N"] is not None:
                    diffs.append(abs(x["m_over_N"] - y["m_over_N"]))
    L.append(f"- test 子集（items 4–7，12 cluster）给出的 m_ε/N 与 24 条序列最多相差 {max(diffs):.3f}（延伸网格，全部选择器、余项、度量与目标；表 W1-2b），结论不依赖 dev/test 的混合。\n")
    return L


def w3_reading(A3, num, ci):
    M = A3["models"]

    def v(m, s, key, lab, part="L128"):
        T = M[m][s]["table"] if "table" in M[m][s] else M[m][s]["table_qrows"]
        return T[key][lab][part]["mean"]

    def dd(m, s, key="first.zero.rel.mean", lab="1024"):
        T = M[m][s]["table"] if "table" in M[m][s] else M[m][s]["table_qrows"]
        return T[key][lab]["diff"]["diff"]
    L = ["\n### 4.5 读法（W3）\n"]
    L.append(f"- 16K 上，计时中快于 dense 的配置（L = 128，一个 anchor，m = 1024）的算子误差为相对误差 {num(v('llama', 'test.late.L128', 'first.zero.rel.mean', '1024'), 3)} / "
             f"{num(v('qwen', 'test.late.L128', 'first.zero.rel.mean', '1024'), 3)}（late 窗口），问题行 {num(v('llama', 'question', 'first.zero.rel.mean', '1024'), 3)} / "
             f"{num(v('qwen', 'question', 'first.zero.rel.mean', '1024'), 3)}。"
             f"同样的行用 32 行块（m = 1024 时两种分块用同一个 m），late 窗口低 {num(dd('llama', 'test.late.L128'), 3)} / {num(dd('qwen', 'test.late.L128'), 3)}，"
             f"问题行低 {num(dd('llama', 'question'), 3)} / {num(dd('qwen', 'question'), 3)}（Qwen 的问题行几乎不受块长影响）；两种分块都远高于 .05 的目标；要接近 .05，单 anchor 在 late 窗口需要 m ≥ 4096"
             f"（{num(v('llama', 'test.late.L128', 'first.zero.rel.mean', '4096'), 3)} / {num(v('qwen', 'test.late.L128', 'first.zero.rel.mean', '4096'), 3)}），"
             "而 m = 4096 在计时里比 dense 慢（附录 G.4）。")
    L.append("- 四 anchor 行在 128 行块里更稀疏（相隔 42 行而不是 10 行），L = 128 对四 anchor 的伤害更大（+.02–.04）。单 anchor 在 Qwen 的问题行上几乎不受块长影响；"
             "一个可能的原因（未单独检验）是两种分块下块首行都落在 filler 上，都看不到问题。")
    L.append("- quarter 窗口的历史只有约 4K：m = 4096 时整块精确（误差 0），m = 2048 时 15% 的块（LongBench 短条目）精确；这些窗口不能代表 128K 的情形。"
             "能直接回答审稿人的是：在我们能离线测的 16K 上，快配置的误差已经很大；128K 的数字需要 GPU 重跑（同一个 `fastcfg.py`），"
             "附录 G.5（`tex/appendix.tex:1346`）显示 32 行块、单 anchor、m = 1024 时 128K filler 窗口的误差是 16K 的 1.27 倍，按这个经验 128K 上的数字预计不会更好。")
    L.append("- 建议回复：承认快配置未达到精度目标，报告 16K 的这些数字，并把\"快于 dense\"的计时与\"精度达标\"的配置明确分开陈述。\n")
    return L
