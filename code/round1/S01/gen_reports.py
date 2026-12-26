"""Render the S01 coverage table and number ledger (docs/planning/round1/S01_coverage.md,
docs/planning/round1/S01_number_ledger.md) from results/round1/S01/{coverage,number_ledger}.json."""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s01lib import REPO, OUT

DOC = os.path.join(REPO, "docs/planning/round1")


def esc(s, n=200):
    s = " ".join(str(s).split())
    s = s if len(s) <= n else s[:n - 1] + "…"
    return s.replace("|", "\\|")


def coverage():
    cov = json.load(open(os.path.join(OUT, "coverage.json")))
    L = ["# S01 条目覆盖表（review1 + review2）", "",
         "由 `code/round1/S01/coverage.py` 从 `reviews/round1_dispositions.md` 第 1、2 节生成，"
         "`code/round1/S01/gen_reports.py` 渲染；机器可读版 `results/round1/S01/coverage.json`。",
         "编辑编号 `r1:文件[k]`/`r2:文件[k]` 指 `results/round1/S01/inputs/review{1,2}_edits.json` 中该文件的第 k 条"
         "（与 round1_dispositions.md 第 3.2、4.2 节编号一致）。“并入”列给出重复条目所随的 id 及其编辑；"
         "“步骤”列是处置表“位置或步骤”列中出现的步骤；“不改”列是处置表给出的理由。", ""]
    for rnd in ("review1", "review2"):
        c = cov[rnd]
        L.append("## %s（%d 个 id，%d 条编辑；有去向 %d，缺失 %d）" % (rnd, c["n_rows"], c["n_edits"], c["n_ok"],
                                                          c["n_rows"] - c["n_ok"]))
        L.append("")
        if c["edit_ids_not_in_table"]:
            L.append("编辑集中不属于审稿条目的 id（harmonize 阶段的合并标签，见 round1_dispositions.md 3.2）：" +
                     "；".join("%s → %s" % (k, ", ".join(v)) for k, v in c["edit_ids_not_in_table"].items()) + "。")
            L.append("")
        if rnd == "review1":
            L.append("S01 规格点名须补写对应关系的 11 个 id：")
            L.append("")
            for r in c["rows"]:
                if r["id"] in ("D1.1-pi-normalization", "D1.1-root", "E4", "F4-floor", "F4-inescapable", "Q1", "Q2",
                               "Q8", "Q12", "Q16", "W4"):
                    if r["edits"]:
                        L.append("- %s：自身编辑 %s；步骤 %s" % (r["id"], "、".join(r["edits"]), "、".join(r["steps"]) or "无"))
                    else:
                        L.append("- %s：%s，随 %s 的编辑 %s；步骤 %s" % (r["id"], r["disposition"], "、".join(r["via"]),
                                                                  "、".join(r["via_edits"]), "、".join(r["steps"]) or "无"))
            L.append("")
        L.append("| # | id | 处置 | 编辑 | 并入（→ 编辑） | 步骤 | 不改理由 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in c["rows"]:
            via = ""
            if r["via"]:
                via = "%s → %s" % ("、".join(r["via"]), "、".join(r["via_edits"]) or "（计划）")
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                r["n"], r["id"], esc(r["disposition"], 40), "、".join(r["edits"]), esc(via, 160),
                "、".join(r["steps"]), esc(r["reason"], 90) if r["reason"] else ""))
        L.append("")
    open(os.path.join(DOC, "S01_coverage.md"), "w").write("\n".join(L))


def ledger():
    d = json.load(open(os.path.join(OUT, "number_ledger.json")))
    s = d["summary"]
    L = ["# S01 数字台账（review1 + review2 + 收尾修改引入的数字）", "",
         "由 `code/round1/S01/number_ledger.py` 生成（机器可读版 `results/round1/S01/number_ledger.json`），"
         "`gen_reports.py` 渲染。每条从 `results/`（data）、`data/` 的冻结输入与配置（input）或论文写出的闭式（closed）"
         "重新计算，按论文的精度格式化后与 tex 字符串比较，并确认该字符串出现在所列 tex 文件中。", "",
         "覆盖：`texnums.py` 以 `docs/archive/pre_review1_tex` 为基准做忽略换行的逐词比较，找出两轮修订新引入的"
         "全部数字出现（小数、百分数、三位以上整数、正文中的数），每处须被某条台账（同文件、同字符串）或一条结构性规则"
         "（块长 32、预算分数 N/128、行号与序号、95% 区间等约定）认领。", "",
         "| 项目 | 数量 |", "|---|---|",
         "| 台账条目 | %d（一致 %d，不一致 %d） |" % (s["n_entries"], s["n_ok"], s["n_failed"]),
         "| 按类型 | %s |" % "，".join("%s %d" % kv for kv in sorted(s["by_kind"].items())),
         "| 新引入的数字出现 | %d |" % s["n_new_sourced_occurrences"],
         "| 其中由台账认领 / 结构性 / 未认领 | %d / %d / %d |" % (s["n_claimed_by_ledger"], s["n_structural"], s["n_unclaimed"]),
         "", "## 规格验收 (i) 点名的三个 round-2 数字（全精度）", ""]
    si = d["spec_i"]
    L.append("- App A 浮点残差：`results/b0/{llama,qwen}/summary*.jsonl` 的 `scalars.identity_gap` 最大值 "
             "%.4e（Llama）、%.4e（Qwen）→ 论文 2.0e-4、4.8e-5。" % (si["identity_gap_max"]["llama"], si["identity_gap_max"]["qwen"]))
    hm = si["history_min"]
    L.append("- App H “at least 1,568 history keys”：各结果集 `scalars.history` 最小值 " +
             "，".join("%s %d" % (k, v) for k, v in hm.items()) + "；全局最小 1568（Llama 开发集），test 最小 1792。")
    ph = si["p_out_hat_median_window_mean_1_128"]
    L.append("- §5.4/App E “.037”：b2 逐窗口 `vec_mean.f0.007812.p_out_hat` 的中位数 %.4f（Llama）、%.4f（Qwen）；"
             "它是近似算子分配给余项的完整因果质量，不是尾质量 T。" % (ph["llama"], ph["qwen"]))
    L.append("")
    L.append("## 台账")
    L.append("")
    L.append("| id | tex 文件 | 论文 | 重算 | 一致 | 类型 | 来源 |")
    L.append("|---|---|---|---|---|---|---|")
    for e in d["entries"]:
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            e["id"], ", ".join(e["files"]), esc(" ".join(e["paper"]), 120), esc(" ".join(map(str, e["computed"])), 120),
            "是" if e["ok"] else "**否**", e["kind"], esc(e["source"], 260)))
    L.append("")
    L.append("## 结构性数字（不需要数据来源）")
    L.append("")
    c = collections.Counter(o["structural"] for o in d["occurrences"] if o["structural"] and not o["ledger"])
    L.append("| 规则 | 出现次数 |")
    L.append("|---|---|")
    for k, v in c.most_common():
        L.append("| %s | %d |" % (esc(k, 160), v))
    L.append("")
    L.append("## 说明")
    L.append("")
    L.append("- 原规格要求“只能由 scratch 脚本得到的数字标明由哪个步骤补脚本”（表 8 的 key-pair 列由 S09、verify_rel 范围由 S08）。"
             "本台账已直接给出两者的可执行来源：表 8 两个 MAC 列按 eq:app_cost_ours 闭式重算，key-pair 列按 "
             "`code/anchor/anchor_gate.py` 的 key-pair 账逐块累加（首块 dense，$m_b=\\min(s_b,\\max(1,\\mathrm{round}(s_b/4)))$），"
             "全部 30 格与 tex 一致；verify_rel 直接取自 800 个 gated 单元 JSON 的 `per_layer[*].verify_rel`（0.00161–0.00225）。"
             "S09 的 `code/tools/cost_ledger.py` 与 S08 的汇总产出后，是这两类数字的正式来源；本台账作交叉核对。")
    L.append("- 没有数字只能由 scratch 脚本得出，因此没有触发“改写为不带数字的句子”的退路。")
    L.append("- 台账只覆盖两轮审稿修订与收尾修改新引入的数字；2026-09-24 审计修正的数字由 `code/tools/verify_numbers.py` 与 "
             "`docs/planning/audit/` 覆盖，不在此重复。")
    open(os.path.join(DOC, "S01_number_ledger.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    coverage()
    ledger()
    print("wrote", os.path.join(DOC, "S01_coverage.md"), os.path.join(DOC, "S01_number_ledger.md"))
