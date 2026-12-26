"""S01 method 4 / review2 method 1: generate the per-edit register of the two review rounds in
docs/provenance/modifications.md (between the S01-REGISTER markers; idempotent), from the frozen
harmonized edit sets and the residual classification.

Inputs: results/round1/S01/inputs/review{1,2}_edits.json, results/round1/S01/residuals.json
(classify_residuals.py), results/round1/S01/lint.json (lint_checks.py, for pages),
docs/archive/pre_review2_tex (line numbers after round 1) and tex/ (current line numbers).
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s01lib import REPO, OUT, read_tree, load_edits, locate

MOD = os.path.join(REPO, "docs/provenance/modifications.md")
BEGIN, END = "<!-- S01-REGISTER:BEGIN -->", "<!-- S01-REGISTER:END -->"


def cell(s, n):
    s = " ".join(s.split())
    s = s if len(s) <= n else s[:n - 1] + "…"
    return s.replace("|", "\\|").replace("`", "'")


def fl(f, span):
    if not span:
        return "—"
    return "%d" % span[0] if span[0] == span[1] else "%d-%d" % tuple(span)


CAT = {"verify-fix": "验证修正", "glossary": "glossary 跟进", "consistency": "一致性通读",
       "closing": "收尾 DIRECT", "s01-found": "S01 补登"}


def main():
    pre2 = read_tree(os.path.join(REPO, "docs/archive/pre_review2_tex"))
    cur = read_tree(os.path.join(REPO, "tex"))
    resid = json.load(open(os.path.join(OUT, "residuals.json")))
    lint = json.load(open(os.path.join(OUT, "lint.json")))
    ledger = json.load(open(os.path.join(OUT, "number_ledger.json")))
    cov = json.load(open(os.path.join(OUT, "coverage.json")))
    L = []
    b = lint["build"]
    L.append("### 3.1 逐条登记（S01，2026-09-25；由 `code/round1/S01/gen_modifications.py` 生成，勿手改）")
    L.append("")
    L.append("- 来源：两轮 harmonize 合并后的编辑集，冻结在 `results/round1/S01/inputs/review1_edits.json`（111 条）"
             "与 `review2_edits.json`（141 条；按文件顺序的等价版本 `review2_edits_by_file.json`）。原件在会话 scratch 的 "
             "`review{1,2}/harmonize/edits.json`，逐字节相同。编号 `r1:文件[k]`、`r2:文件[k]` 与 "
             "`reviews/round1_dispositions.md` 第 3.2、4.2 节的逐文件编号一致。")
    L.append("- 重放：`python3 code/round1/S01/replay_edits.py` 在 `docs/archive/pre_review1_tex` 上按序应用 review1 "
             "的 111 条（每条 old 恰好出现 1 次，0 失败），在 `pre_review2_tex` 上应用 review2 的 141 条（0 失败），"
             "结果与 scratch 中原 harmonize 的产物逐文件相同。")
    L.append("- 落地后差异：`python3 code/round1/S01/classify_residuals.py` 把重放结果与下一个仓库状态做忽略换行的逐词比较，"
             "共 %d 组差异，全部能对上文档（%s），未解释 %d 组。明细见 3.3、3.5 与 `results/round1/S01/residuals.json`。"
             % (resid["n_groups"], "、".join("%s %d" % (k, v) for k, v in sorted(resid["by_category"].items())),
                resid["n_unexplained"]))
    L.append("- 条目覆盖表：review1 %d 个 id、review2 %d 个 id 全部有去向（`docs/planning/round1/S01_coverage.md`）；"
             "数字台账：%d 条，全部由脚本从 results/、data/ 或闭式重算一致，新出现的 %d 处数字全部有归属"
             "（`docs/planning/round1/S01_number_ledger.md`）。"
             % (cov["review1"]["n_rows"], cov["review2"]["n_rows"], ledger["summary"]["n_entries"],
                ledger["summary"]["n_new_sourced_occurrences"]))
    L.append("- 编译（S01 登记时，`make -B`）：%d 页，undefined %d、multiply defined %d，PDF 中无 \"??\"；Conclusion 与 "
             "References 标题都在第 %d 页，正文约 %.1f 页。"
             % (b["pages"], b["undefined"], b["multiply_defined"], b["references_page"], b["body_pages_approx"]))
    L.append("- 登记时的 tex 快照：`results/round1/S01/tex_at_S01/`（与登记时的 `tex/` 逐字节相同）。此后各步骤对 tex 的修改"
             "追加登记在 3.6。")
    L.append("")
    for rnd, tag, sec in (("review1", "r1", "3.2"), ("review2", "r2", "3.4")):
        E = load_edits(rnd)
        L.append("### %s %s 编辑逐条（%d 条）" % (sec, rnd, len(E)))
        L.append("")
        if rnd == "review1":
            L.append("行号：“round 1 后”为 `docs/archive/pre_review2_tex/` 中的行；“现在”为当前 `tex/` 中的行，"
                     "“—”表示该段已被 review2 或后续修正改写（整段 new 文本不再原样出现）。")
            L.append("")
            L.append("| 编号 | 行（round 1 后 / 现在） | 审稿 id | old → new 摘要 |")
        else:
            L.append("行号为当前 `tex/` 中 new 文本所在行；“—”表示该段在验证、一致性或收尾修改中又被改写（见 3.5）。")
            L.append("")
            L.append("| 编号 | 行（现在） | 审稿 id | old → new 摘要 |")
        L.append("|---|---|---|---|")
        for e in E:
            f = e["file"]
            now = fl(f, locate(cur[f], e["new"]))
            ids = ", ".join(e["ids"])
            summ = "%s → %s" % (cell(e["old"], 60), cell(e["new"], 90))
            if rnd == "review1":
                after = fl(f, locate(pre2[f], e["new"]))
                L.append("| %s | %s / %s | %s | %s |" % (e["label"], after, now, cell(ids, 60), summ))
            else:
                L.append("| %s | %s | %s | %s |" % (e["label"], now, cell(ids, 60), summ))
        L.append("")
        st = 1 if rnd == "review1" else 2
        gs = [g for g in resid["groups"] if g["stage"] == st]
        sec2 = "3.3" if rnd == "review1" else "3.5"
        target = "`docs/archive/pre_review2_tex`" if rnd == "review1" else "当前 `tex/`"
        L.append("### %s %s 落地后的修改（重放结果 → %s，%d 组）" % (sec2, rnd, target, len(gs)))
        L.append("")
        L.append("| 文件:行 | 类别 | 改动（old → new，忽略换行） | 依据 |")
        L.append("|---|---|---|---|")
        for g in gs:
            fn = g["file"].split("/")[1]
            L.append("| %s:%d | %s | %s → %s | %s |" % (fn, g["line_new"], CAT.get(g["category"], g["category"]),
                                                       cell(g["old"] or "（无）", 70), cell(g["new"] or "（删除）", 110),
                                                       cell(g["source"], 150)))
        L.append("")
    L.append("### 3.6 S01 之后的 tex 修改（追加登记）")
    L.append("")
    L.append("S01 之后由 S68 等步骤引起的 tex 修改，按“步骤、文件:行、old → new 摘要、依据（results 文件或脚本）”追加在本节；"
             "对照基准为 `results/round1/S01/tex_at_S01/`（`python3 code/round1/S01/classify_residuals.py --tree "
             "results/round1/S01/tex_at_S01` 应仍为 0 组未解释）。")
    L.append("")
    L.append("| 步骤 | 文件:行 | old → new 摘要 | 依据 |")
    L.append("|---|---|---|---|")
    txt = open(MOD).read()
    if BEGIN in txt:  # keep rows that later steps appended to 3.6
        old_block = txt.split(BEGIN, 1)[1].split(END, 1)[0]
        tail = old_block.split("### 3.6", 1)[1] if "### 3.6" in old_block else ""
        rows, seen_sep = [], False
        for line in tail.splitlines():
            if line.startswith("|---"):
                seen_sep = True
                continue
            if seen_sep and line.startswith("|"):
                rows.append(line)
        L += rows
    L.append("")
    block = BEGIN + "\n" + "\n".join(L) + END + "\n"
    if BEGIN in txt:
        pre, rest = txt.split(BEGIN, 1)
        post = rest.split(END, 1)[1].lstrip("\n")
        txt = pre + block + "\n" + post
    else:
        anchor = "## diff：非 tex 文件"
        i = txt.index(anchor)
        txt = txt[:i] + block + "\n" + txt[i:]
    open(MOD, "w").write(txt)
    print("wrote register:", len(L), "lines")


if __name__ == "__main__":
    main()
