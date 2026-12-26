#!/usr/bin/env python3
"""导出仅含正文的阅读副本；完整投稿 PDF 保持不变。"""
from pathlib import Path
import re
import fitz

root = Path(__file__).resolve().parents[1]
aux = (root / 'build/main.aux').read_text()
match = re.search(r'\\newlabel\{page:main-end\}\{\{[^}]*\}\{(\d+)\}', aux)
if not match:
    raise SystemExit('未找到正文结束标签。')
count = int(match.group(1))
with fitz.open(root / 'build/main.pdf') as source:
    target = fitz.open()
    target.insert_pdf(source, from_page=0, to_page=count - 1)
    target.set_metadata({'title': 'The Shadow of a Few Keys — Main Text', 'author': 'Anonymous authors', 'subject': '仅正文审阅副本，不是完整投稿文件'})
    target.save(root / 'build/main_text.pdf', garbage=4, deflate=True)
    target.close()
print(f'已导出 {count} 页正文阅读副本：build/main_text.pdf')
