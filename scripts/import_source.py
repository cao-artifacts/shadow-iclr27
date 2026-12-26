#!/usr/bin/env python3
"""将写作所需结果复制到独立工作区，记录来源与哈希，不触碰源文件。"""
from pathlib import Path
import hashlib
import json
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('<archive>')
ALLOWED = {'.json', '.jsonl', '.md', '.csv', '.tsv', '.tex', '.pdf', '.png', '.txt', '.sha256', '.log', '.out', '.status', '.done', '.alldone'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    records = []
    start = time.time()
    paths = sorted(p for p in (SOURCE / 'results').rglob('*') if p.is_file() and p.suffix in ALLOWED)
    for i, src in enumerate(paths):
        relative = src.relative_to(SOURCE)
        dst = ROOT / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise RuntimeError(f'拒绝覆盖已有副本：{dst}')
        shutil.copy2(src, dst)
        source_hash = digest(src)
        copied_hash = digest(dst)
        if source_hash != copied_hash:
            raise RuntimeError(f'复制期间来源变化或校验失败：{src}')
        if (src.stat().st_dev, src.stat().st_ino) == (dst.stat().st_dev, dst.stat().st_ino):
            raise RuntimeError(f'禁止共享 inode：{dst}')
        records.append({'source': str(src), 'copy': str(relative), 'bytes': dst.stat().st_size, 'sha256': copied_hash})
        if i % 5000 == 0:
            print(f'已复制并验证 {i + 1}/{len(paths)} 个结果文件', flush=True)
    out = ROOT / 'docs/provenance/result_copy_manifest.json'
    out.write_text(json.dumps({'source': str(SOURCE), 'copy_method': 'shutil.copy2（独立 inode）', 'excluded': '大型原始 QKV captures、npz/pt/npy 与压缩包；本工作区用于已有结果重分析和写作，不宣称完整 GPU 复现包。', 'files': records}, ensure_ascii=False, indent=2))
    print(f'结果导入完成：{len(records)} 文件，{sum(r["bytes"] for r in records):,} 字节，{time.time()-start:.1f} 秒', flush=True)

if __name__ == '__main__':
    main()
