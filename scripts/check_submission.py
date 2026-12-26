#!/usr/bin/env python3
"""只读检查投稿稿与源目录隔离；所有结果写在本项目 build/。"""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import fitz

ROOT = Path(__file__).resolve().parents[1]

def label_page(aux, label):
    """读取实际编译标签所在页，而不是根据文件名推测页数。"""
    match = re.search(r'\\newlabel\{' + re.escape(label) + r'\}\{\{[^}]*\}\{(\d+)\}', aux)
    return int(match.group(1)) if match else None

def inspect_pdfs(build, main_pages):
    """核对阅读版与完整版前九页的文字、尺寸及实际渲染。"""
    report = {'full_pdf_pages': None, 'reading_pdf_pages': None,
              'reading_copy_matches': False, 'page_mismatches': []}
    if not (build / 'main_text.pdf').is_file() or main_pages is None:
        return report
    with fitz.open(build / 'main.pdf') as full, fitz.open(build / 'main_text.pdf') as reading:
        report['full_pdf_pages'] = len(full)
        report['reading_pdf_pages'] = len(reading)
        if len(reading) != main_pages or len(full) <= main_pages:
            return report
        for i in range(main_pages):
            a, b = full[i], reading[i]
            equal = (a.rect == b.rect and a.get_text() == b.get_text()
                     and a.get_pixmap().samples == b.get_pixmap().samples)
            if not equal:
                report['page_mismatches'].append(i + 1)
        report['reading_copy_matches'] = not report['page_mismatches']
    return report

def main():
    build = ROOT / 'build'
    aux = (build / 'main.aux').read_text(errors='replace')
    log = (build / 'main.log').read_text(errors='replace')
    pages = label_page(aux, 'page:main-end')
    warnings = [line for line in log.splitlines() if any(x in line for x in ['undefined', 'multiply defined', 'Overfull \\hbox', 'Overfull \\vbox'])]
    text = subprocess.check_output(['pdftotext', str(build / 'main.pdf'), '-'], text=True)
    placeholders = sorted(set(re.findall(r'TODO(?:-verify)?|PLACEHOLDER|Missing figure', text)))
    baseline = json.loads((ROOT / 'docs/provenance/source_baseline.json').read_text())['files']
    changed = [name for name, sha in baseline.items() if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha]
    linked = []
    manifest = json.loads((ROOT / 'docs/provenance/result_copy_manifest.json').read_text())
    for row in manifest['files']:
        p = ROOT / row['copy']
        s = Path(row['source'])
        if p.is_symlink() or (p.stat().st_dev, p.stat().st_ino) == (s.stat().st_dev, s.stat().st_ino):
            linked.append(str(p.relative_to(ROOT)))
    pdfs = inspect_pdfs(build, pages)
    appendix_labels = ['app:protocol', 'app:derivations', 'app:kernel', 'app:geometry',
                       'app:covariation', 'app:sharing', 'app:resource', 'app:remainder',
                       'app:e2e', 'app:longcontext', 'app:fresh', 'app:related_table']
    appendix_pages = {label: label_page(aux, label) for label in appendix_labels}
    appendix_after_main = pages is not None and all(
        page is not None and page > pages for page in appendix_pages.values())
    dependencies = [ROOT / 'main.tex', ROOT / 'bib/references.bib',
                    ROOT / 'iclr2027_conference.sty', ROOT / 'iclr2027_conference.bst']
    dependencies += list((ROOT / 'tex').rglob('*.tex')) + list((ROOT / 'figures').glob('*.pdf'))
    pdf_time = (build / 'main.pdf').stat().st_mtime_ns
    newer_sources = [str(p.relative_to(ROOT)) for p in dependencies if p.stat().st_mtime_ns > pdf_time]
    report = {
        'main_text_end_page': pages,
        'within_nine_pages': pages is not None and pages <= 9,
        'exactly_nine_pages': pages == 9,
        **pdfs,
        'appendix_pages': appendix_pages,
        'appendix_after_main': appendix_after_main,
        'document_sources_newer_than_pdf': newer_sources,
        'latex_warnings': warnings,
        'visible_placeholders': placeholders,
        'source_files_changed_since_copy': changed,
        'shared_or_symbolic_result_files': linked,
        'copied_result_files_checked': len(manifest['files']),
        'note': '源文件若发生变化须核查其他会话；本程序不写源目录。作者视觉确认与投稿授权不由此检查代替。',
    }
    (build / 'submission_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    passed = (report['exactly_nine_pages'] and report['reading_copy_matches']
              and appendix_after_main and not newer_sources and not warnings
              and not placeholders and not linked and not changed)
    raise SystemExit(0 if passed else 1)

if __name__ == '__main__':
    main()
