#!/usr/bin/env python3
"""S67: register the S67 tex edits in docs/provenance/modifications.md (idempotent).

Adds (1) a '### S67' decision subsection before '<!-- S01-REGISTER:BEGIN -->' and (2) one row per edit of
code/round1/S67/apply_edits.py at the end of table 3.6 (before '<!-- S01-REGISTER:END -->'); a rerun first
removes the rows starting with '| S67 | ' and the S67 section markers, so it is idempotent.  Line numbers are those of the current tex.
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import apply_edits  # noqa: E402

MOD = os.path.join(REPO, "docs/provenance/modifications.md")

SECTION = """<!-- S67:SECTION:BEGIN -->
### S67：投稿版主张终审（2026-09-25）

- 工具（S65 沿用并扩充，不另起一套）：`code/tools/claims_lint.py`（词表 `code/tools/claims_lint_words.txt`、逐处白名单 `code/tools/claims_lint_whitelist.tsv`；先剥 \\label/\\ref/\\cref/\\Cref/\\eqref/\\cite*/\\includegraphics/\\input 的参数；扫描 tex/*.tex、main.tex 的 \\title 与 figures/*.py 的图内标题和轴标签；em dash 与 '--' 规则；budget 比较性用法须写单位）；`code/tools/claims_check.py`（按"文件 + 引用串"定位、从 results/ 读值、按论文精度比对头条数字的每一处出现，另用上下文正则找分叉的副本）；台账生成 `code/round1/S67/claims_ledger.py` → `docs/planning/claims_ledger.md` v1。
- 编辑全部由 `code/round1/S67/apply_edits.py` 执行（52 处，只改措辞、范围限定语与两个标题，外加 S06 交付的 5 句方法描述、S41 分支 (C) 的共变段、S07 的 ρ 更正），逐处依据写在脚本里，diff 存 `results/round1/S67/tex_edits.diff`，改前快照 `results/round1/S67/pre_S67/`。
- 决定：(1) 标题按 decisions_round1.md 3.4（分支 I 的落地位置在 S67）落地 6' 与无条件 §5 标题；(2) 逐点框架句按第 6 节第 7 项弱化为"对每个 key 施加同一个替代核"；(3) S38 的 key 身份退路与 S62 动词规则：归因动词（'can be traced to'、'two views of'）改为能量类（'is carried by'），'the whole block shares' 改为 'the queries of a block largely share'（S39：捕获质量中位 .89/.77）；(4) S43/S75 的负分支：P2 余项的 "lowers the error further" 类句加 'at the same exact-set size'；(5) setup 补 budget 定义，比较性 budget 用法补单位；(6) §5.2 共变段按 S41 预注册的分支 (C) 模板替换（.808/.809，去共同分母 .815/.799，参照对 .286–.709），App C 对应句同步；(7) e2e 节标题 'Validation' → 'Evaluation'（未确立非劣效）。
- 为保持生成块与生成器一致，同步改了 S43 生成器 `code/round1/S43/s43_numbers.py` 的 5 句措辞（不涉数字）并更新 `results/round1/S43/tex/{app_e_ablations,centering_last,sec6_resources}.tex`；S53 的两条 claim 片段（`code/round1/S53/s53_allhead.py`）与 `results/round1/S53/numbers.json` 中对应的两条 snippet 同步（改前副本在 `results/round1/S67/pre_S67/`）。两步的钩子重跑 PASS。
<!-- S67:SECTION:END -->
"""


def main():
    t = open(MOD, encoding="utf-8").read()
    t = re.sub(r"<!-- S67:SECTION:BEGIN -->.*?<!-- S67:SECTION:END -->\n", "", t, flags=re.S)
    t = "\n".join(ln for ln in t.split("\n") if not ln.startswith("| S67 | "))
    t = t.replace("<!-- S01-REGISTER:BEGIN -->", SECTION + "<!-- S01-REGISTER:BEGIN -->", 1)
    rows = []
    for e in apply_edits.E:
        p = os.path.join(REPO, e["file"])
        txt = open(p, encoding="utf-8").read()
        m = apply_edits.wsre(e["new"]).search(txt)
        ln = txt[:m.start()].count("\n") + 1 if m else 0
        old = re.sub(r"\s+", " ", e["old"])
        new = re.sub(r"\s+", " ", e["new"])
        if len(old) > 150:
            old = old[:147] + "..."
        if len(new) > 150:
            new = new[:147] + "..."
        esc = lambda s: s.replace("|", "\\|")  # noqa: E731
        rows.append("| S67 | %s:%d（%s） | \"%s\" → \"%s\" | %s |" % (e["file"], ln, e["id"], esc(old), esc(new), esc(e["basis"])))
    t = t.replace("\n<!-- S01-REGISTER:END -->", "\n" + "\n".join(rows) + "\n<!-- S01-REGISTER:END -->", 1)
    open(MOD, "w", encoding="utf-8").write(t)
    print("registered %d rows" % len(rows))


if __name__ == "__main__":
    main()
