"""S06: fill docs/planning/baseline_specs.md from the template and the tables built by build_tables.py."""
import json, os, sys
from collections import Counter

repo = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(repo, "results", "round1", "S06")
tpl = open(os.path.join(here, "baseline_specs.template.md"), encoding="utf-8").read()
table = open(os.path.join(res, "comparison_table.md"), encoding="utf-8").read().strip()
audit_md = open(os.path.join(res, "sentence_audit.md"), encoding="utf-8").read().strip()
tj = json.load(open(os.path.join(res, "comparison_table.json"), encoding="utf-8"))
aj = json.load(open(os.path.join(res, "sentence_audit.json"), encoding="utf-8"))
s70 = "\n".join(f"- **{x['method']}**：{x['why']}" for x in tj["s70_naming"])
cnt = Counter(r["verdict"] for r in aj["rows"])
need = [f'{r["file"].split("/")[-1]}:{r["lines"].split("-")[0]}' for r in aj["rows"] if r["verdict"] == "需改"]
stats = (f'统计：{len(aj["rows"])} 行（{aj["n_cited_sentences"]} 句带引用 + {len(aj["rows"]) - aj["n_cited_sentences"]} 句描述句）中，'
         f'"需改" {cnt["需改"]} 句（{"；".join(need)}），"准确（可选补充）" {cnt["准确（可选补充）"]} 句，"准确" {cnt["准确"]} 句。')
out = tpl.replace("<!--TABLE-->", '<div style="overflow-x:auto">\n\n' + table + "\n\n</div>") \
         .replace("<!--S70-->", s70).replace("<!--AUDIT-->", audit_md).replace("<!--STATS-->", stats)
assert "<!--" not in out.replace("<!-- ", ""), "unfilled placeholder"
open(os.path.join(repo, "docs", "planning", "baseline_specs.md"), "w", encoding="utf-8").write(out)
print(stats)
